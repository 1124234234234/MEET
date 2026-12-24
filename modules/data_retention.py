# -*- coding: utf-8 -*-
"""
会议数据保存周期（需求「数据保存周期可自定义」）。

按天数清理超过保存周期的会议：
  - 数据库：meeting / transcription / compliance_report 记录
  - 磁盘：records/<年月>/<日期_标题_id>/ 纪要目录、uploads/ 里的原始与预处理音频

安全约束：
  - 只清理 date 早于「现在 - 天数」的会议；
  - 只删除位于 records 根目录或 uploads 目录内的路径，防止数据异常时误删其它文件；
  - 默认 dry_run=True：只统计，不动任何数据。

用法（脚本入口见 prune_meetings.py）：
    from modules.data_retention import prune_meetings
    prune_meetings(days=90, dry_run=False)   # 需在 Flask 应用上下文内调用
"""
import os
import shutil
from datetime import datetime, timedelta


def _default_roots():
    from config import Config
    from modules import minutes_writer
    return minutes_writer.DEFAULT_ROOT, Config.UPLOAD_FOLDER


def _inside(root, path):
    """path 是否位于 root 目录内（含相等）。"""
    if not root or not path:
        return False
    try:
        root_real = os.path.realpath(root)
        path_real = os.path.realpath(path)
    except OSError:
        return False
    return path_real == root_real or path_real.startswith(root_real + os.sep)


def _remove_path(path, allowed_roots, deleted, errors):
    if not path:
        return
    if not any(_inside(root, path) for root in allowed_roots):
        errors.append(f'路径超出允许范围，跳过删除: {path}')
        return
    try:
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)
        deleted.append(path)
    except OSError as exc:
        errors.append(f'删除失败 {path}: {exc}')


def list_expired_meetings(days, now=None):
    """返回超过保存周期的会议（date 早于截止时间，按时间升序）。"""
    if not days or days <= 0:
        return []
    from models import Meeting
    cutoff = (now or datetime.now()) - timedelta(days=days)
    return Meeting.query.filter(Meeting.date < cutoff).order_by(Meeting.date).all()


def prune_meetings(days=None, dry_run=True, roots=None, now=None):
    """
    清理超过保存周期的会议。

    days：保存天数；None 时读取 config.DATA_RETENTION_DAYS；<=0 表示永久保存、不清理。
    roots：(records_root, uploads_root) 可显式指定（测试用）；默认取项目配置。
    """
    from config import Config
    from database import db
    from models import ComplianceReport, Meeting, Transcription

    if days is None:
        try:
            from modules import migrations

            days = migrations.default_retention_days(Config.DATA_RETENTION_DAYS)
        except Exception:
            days = Config.DATA_RETENTION_DAYS

    if not days or days <= 0:
        return {'mode': 'disabled', 'days': days, 'dry_run': dry_run,
                'expired': 0, 'removed': 0, 'files_deleted': [], 'errors': []}

    records_root, uploads_root = roots if roots else _default_roots()
    allowed_roots = [root for root in (records_root, uploads_root) if root]

    meetings = list_expired_meetings(days, now=now)
    summary = {
        'mode': 'prune',
        'days': days,
        'dry_run': dry_run,
        'expired': len(meetings),
        'removed': 0,
        'files_deleted': [],
        'errors': [],
    }
    if dry_run:
        return summary

    for meeting in meetings:
        _delete_meeting(meeting, allowed_roots, summary)

    db.session.commit()
    return summary


def _delete_meeting(meeting, allowed_roots, summary):
    """删除一场会议的磁盘文件与数据库记录（不 commit）。"""
    from database import db
    from models import ComplianceReport, Transcription

    # 磁盘文件：纪要目录 + 上传音频 + 预处理音频
    _remove_path(meeting.documents_dir, allowed_roots,
                 summary['files_deleted'], summary['errors'])
    _remove_path(meeting.audio_path, allowed_roots,
                 summary['files_deleted'], summary['errors'])
    if meeting.audio_path:
        base, ext = os.path.splitext(meeting.audio_path)
        if ext:
            _remove_path(base + '_processed.wav', allowed_roots,
                         summary['files_deleted'], summary['errors'])
        # 上传链路对原始音频的文件名带 _original，处理器产物按去后缀命名
        if base.endswith('_original'):
            processed = base[:-len('_original')] + '_processed.wav'
            _remove_path(processed, allowed_roots,
                         summary['files_deleted'], summary['errors'])

    # 数据库记录
    Transcription.query.filter_by(meeting_id=meeting.id).delete()
    ComplianceReport.query.filter_by(meeting_id=meeting.id).delete()
    try:
        from modules import db_sync

        db_sync.delete_meeting_children(meeting.id)
    except Exception as exc:
        summary['errors'].append(f'清理子表失败 meeting {meeting.id}: {exc}')
    db.session.delete(meeting)
    summary['removed'] += 1


def list_cleanup_meetings(ids=None, patterns=None):
    """
    按会议 ID 或标题关键字列出待清理的会议（两者取并集；都为空返回空列表）。

    用于清理误入正式库的测试会议（例如「并发实测」「真实长会议实测」）。
    """
    from models import Meeting

    id_list = []
    for value in ids or []:
        try:
            id_list.append(int(value))
        except (TypeError, ValueError):
            continue
    pat_list = [str(p).strip() for p in (patterns or []) if str(p).strip()]
    if not id_list and not pat_list:
        return []

    from sqlalchemy import or_

    conditions = []
    if id_list:
        conditions.append(Meeting.id.in_(id_list))
    for pattern in pat_list:
        conditions.append(Meeting.title.contains(pattern, autoescape=True))
    return Meeting.query.filter(or_(*conditions)).order_by(Meeting.id).all()


def cleanup_meetings(ids=None, patterns=None, dry_run=True, roots=None):
    """
    清理指定 ID / 标题关键字的会议（如测试场次）。

    与按保存周期清理使用同一套删除逻辑与路径安全约束；默认 dry_run=True。
    """
    from database import db

    records_root, uploads_root = roots if roots else _default_roots()
    allowed_roots = [root for root in (records_root, uploads_root) if root]
    meetings = list_cleanup_meetings(ids=ids, patterns=patterns)
    summary = {
        'mode': 'cleanup',
        'dry_run': dry_run,
        'matched': len(meetings),
        'matched_ids': [meeting.id for meeting in meetings],
        'removed': 0,
        'files_deleted': [],
        'errors': [],
    }
    if dry_run or not meetings:
        return summary
    for meeting in meetings:
        _delete_meeting(meeting, allowed_roots, summary)
    db.session.commit()
    return summary
