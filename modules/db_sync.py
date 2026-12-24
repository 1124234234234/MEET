"""
数据库后端 v2：会议 JSON 字段 → 关系子表的同步工具（2026-12-24）

设计要点：
- 现有 `meeting` 表仍是事实来源（decisions / action_items / risk_time_markers
  都是 JSON）；本模块把其中的内容同步到结构化子表（meeting_speaker /
  structured_item / compliance_risk），让"按负责人查待办""按部门统计风险"
  这类查询可以走 SQL 完成。
- 同步是幂等的：先删该会议下的旧行再按当前 JSON 重建；不在本模块 commit，
  由调用方统一提交（避免半同步状态）。
- 所有函数都要求调用方已处于 Flask app context（测试里用 app.app_context()）。
"""
import json
from datetime import datetime

from database import db


def _parse_json(raw, default):
    """把可能是 JSON 文本 / 已是对象的值统一成 Python 对象。"""
    if raw is None:
        return default
    if isinstance(raw, (list, dict)):
        return raw if isinstance(raw, type(default)) else default
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return default
        try:
            value = json.loads(text)
        except (ValueError, TypeError):
            return default
        return value if isinstance(value, type(default)) else default
    return default


def _to_seconds(value):
    """把 'mm:ss' / 'hh:mm:ss' / 数字 统一成秒（float），解析不了返回 None。"""
    if value is None or value == '':
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip().replace('：', ':')
    if not text:
        return None
    parts = text.split(':')
    try:
        if len(parts) == 1:
            return float(parts[0])
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except (ValueError, TypeError):
        return None
    return None


def _speaker_label(value, fallback='SPEAKER_00'):
    label = str(value or '').strip() or fallback
    return label[:50]


# ---------------------------------------------------------------------------
# 说话人
# ---------------------------------------------------------------------------

def sync_meeting_speakers(meeting, commit=False):
    """
    按 transcription 表汇总说话人写入 meeting_speaker，并回填
    meeting.participant_count（声纹检测到的说话人数）。
    人工改名（meeting.speaker_names）与"是否实到（is_present）"会被保留。
    """
    from models import MeetingSpeaker, Transcription

    segments = Transcription.query.filter_by(meeting_id=meeting.id).all()
    stats = {}
    for seg in segments:
        label = _speaker_label(seg.speaker)
        row = stats.setdefault(label, {'talk': 0.0, 'count': 0, 'first': None, 'last': None})
        start = float(seg.start_time or 0)
        end = float(seg.end_time or 0)
        row['talk'] += max(0.0, end - start)
        row['count'] += 1
        row['first'] = start if row['first'] is None else min(row['first'], start)
        row['last'] = end if row['last'] is None else max(row['last'], end)

    names = _parse_json(meeting.speaker_names, {})
    existing = {s.label: s for s in MeetingSpeaker.query.filter_by(meeting_id=meeting.id).all()}
    seen = set()
    for label, row in stats.items():
        speaker = existing.get(label)
        if speaker is None:
            speaker = MeetingSpeaker(meeting_id=meeting.id, label=label, is_present=True)
            db.session.add(speaker)
        seen.add(label)
        custom = names.get(label) if isinstance(names, dict) else None
        speaker.display_name = (str(custom).strip()[:128] if custom else '')
        speaker.talk_seconds = round(row['talk'], 2)
        speaker.segment_count = row['count']
        speaker.first_start = row['first']
        speaker.last_end = row['last']
    for label, speaker in existing.items():
        if label not in seen:
            db.session.delete(speaker)

    meeting.participant_count = len(stats) if stats else None
    if meeting.attendance_count is None and stats:
        # 首次同步时用检测到的说话人数作为"实到人数"的初始值，之后以人工确认为准
        meeting.attendance_count = len(stats)
    if commit:
        db.session.commit()
    return len(stats)


# ---------------------------------------------------------------------------
# 结构化要点（会议决定 / 会议要求）
# ---------------------------------------------------------------------------

def sync_meeting_items(meeting, commit=False):
    """
    把 meeting.decisions / meeting.action_items 同步到 structured_item。
    已有的来源字段（source/human_edited）保留；缺失时按 qwen / rule 记录。
    """
    from models import StructuredItem

    decisions = _parse_json(meeting.decisions, [])
    actions = _parse_json(meeting.action_items, [])
    confirmed = meeting.minutes_confirmed_at is not None

    StructuredItem.query.filter_by(meeting_id=meeting.id).delete(synchronize_session=False)
    for index, item in enumerate(decisions or []):
        if not isinstance(item, dict):
            item = {'text': str(item)}
        content = (item.get('text') or item.get('content') or '').strip()
        if not content:
            continue
        evidence_text = item.get('evidence')
        if isinstance(evidence_text, dict):
            evidence_text = evidence_text.get('text') or ''
        db.session.add(StructuredItem(
            meeting_id=meeting.id,
            item_type='decision',
            content=content,
            owner=(item.get('owner') or '')[:128],
            owner_source=(item.get('owner_source') or '')[:20],
            deadline=(item.get('deadline') or '')[:60],
            speaker=(item.get('speaker') or '')[:50],
            evidence=str(evidence_text or ''),
            evidence_time=_to_seconds(item.get('time', item.get('evidence_time'))),
            source=(item.get('source') or ('manual' if item.get('human_edited') else 'qwen'))[:20],
            status='confirmed' if confirmed else 'pending',
            sort_order=index,
        ))
    for index, item in enumerate(actions or []):
        if not isinstance(item, dict):
            item = {'task': str(item)}
        content = (item.get('task') or item.get('content') or '').strip()
        if not content:
            continue
        evidence_text = item.get('evidence')
        if isinstance(evidence_text, dict):
            evidence_text = evidence_text.get('text') or ''
        db.session.add(StructuredItem(
            meeting_id=meeting.id,
            item_type='action',
            content=content,
            owner=(item.get('owner') or '')[:128],
            owner_source=(item.get('owner_source') or '')[:20],
            deadline=(item.get('deadline') or '')[:60],
            speaker=(item.get('speaker') or '')[:50],
            evidence=str(evidence_text or ''),
            evidence_time=_to_seconds(item.get('time', item.get('evidence_time'))),
            source=(item.get('source') or ('manual' if item.get('human_edited') else 'qwen'))[:20],
            status='confirmed' if confirmed else 'pending',
            sort_order=index,
        ))
    if commit:
        db.session.commit()


# ---------------------------------------------------------------------------
# 合规风险明细
# ---------------------------------------------------------------------------

def sync_compliance_risks(meeting, report=None, commit=False):
    """把合规报告的 risk_time_markers 同步到 compliance_risk（可检索、可统计）。"""
    from models import ComplianceReport, ComplianceRisk

    if report is None:
        report = ComplianceReport.query.filter_by(meeting_id=meeting.id).first()
    ComplianceRisk.query.filter_by(meeting_id=meeting.id).delete(synchronize_session=False)
    if report is None:
        if commit:
            db.session.commit()
        return 0
    markers = _parse_json(report.risk_time_markers, [])
    count = 0
    for marker in markers or []:
        if not isinstance(marker, dict):
            continue
        category = (marker.get('category') or '')[:50]
        # 只有“偏离主题”属于仅提示（advisory，不参与扣分）的风险；风险词汇表 /
        # 表述不当等必须参与扣分。旧报告里多数 marker 没有 advisory 字段，
        # 不能再用“缺省为 True”的老逻辑，否则所有风险都会被当成仅提示。
        advisory = category == '偏离主题'
        item = ComplianceRisk(
            meeting_id=meeting.id,
            report_id=getattr(report, 'id', None),
            category=category,
            keyword=(marker.get('keyword') or '')[:255],
            text=str(marker.get('text') or ''),
            start_time=_to_seconds(marker.get('start_time', marker.get('start'))),
            end_time=_to_seconds(marker.get('end_time', marker.get('end'))),
            severity=(marker.get('severity') or '')[:20],
            source=(marker.get('source') or '')[:20],
            advisory=advisory,
        )
        db.session.add(item)
        count += 1
    if commit:
        db.session.commit()
    return count


# ---------------------------------------------------------------------------
# 便捷同步 / 清理
# ---------------------------------------------------------------------------

def sync_meeting_children(meeting, commit=False):
    """把一场会议的说话人、要点、风险明细全部同步一遍。返回统计字典。"""
    speakers = sync_meeting_speakers(meeting, commit=False)
    sync_meeting_items(meeting, commit=False)
    risks = sync_compliance_risks(meeting, commit=False)
    if commit:
        db.session.commit()
    return {'speakers': speakers, 'risks': risks}


def delete_meeting_children(meeting_id):
    """删除会议相关的子表记录（会议删除 / 重新分析前调用）。不 commit。"""
    from models import AnalysisJob, ComplianceRisk, MeetingSpeaker, StructuredItem

    for model in (MeetingSpeaker, StructuredItem, ComplianceRisk, AnalysisJob):
        model.query.filter_by(meeting_id=meeting_id).delete(synchronize_session=False)


# ---------------------------------------------------------------------------
# 任务流水
# ---------------------------------------------------------------------------

def create_analysis_job(meeting_id, job_type='analysis'):
    """新建一条排队中的任务流水记录，返回 job.id（失败返回 None）。"""
    from models import AnalysisJob

    try:
        job = AnalysisJob(meeting_id=meeting_id, job_type=job_type, status='queued',
                          message='排队等待分析')
        db.session.add(job)
        db.session.commit()
        return job.id
    except Exception as exc:
        db.session.rollback()
        print(f'[数据库] 创建任务流水失败（不影响分析）: {exc}')
        return None


def set_job_status(meeting_id, status, progress=None, message=None, error=None):
    """更新该会议最近一条任务流水的状态（失败只记日志）。"""
    from models import AnalysisJob

    try:
        job = (AnalysisJob.query.filter_by(meeting_id=meeting_id)
               .order_by(AnalysisJob.id.desc()).first())
        if job is None:
            return None
        job.status = status
        if progress is not None:
            job.progress = int(progress)
        if message is not None:
            job.message = str(message)[:255]
        if error is not None:
            job.error = str(error)[:2000]
        now = datetime.now()
        if status == 'running' and job.started_at is None:
            job.started_at = now
        if status in ('done', 'failed'):
            job.finished_at = now
        db.session.commit()
        return job.id
    except Exception as exc:
        db.session.rollback()
        print(f'[数据库] 更新任务流水失败（不影响分析）: {exc}')
        return None


# ---------------------------------------------------------------------------
# 周期报表存档
# ---------------------------------------------------------------------------

def archive_periodic_report(period_type, period_label, title, stats, html,
                            created_by=''):
    """保存 / 覆盖一份周期报表存档，返回存档记录。"""
    from models import PeriodicReport

    report = PeriodicReport.query.filter_by(
        period_type=period_type, period_label=period_label).first()
    if report is None:
        report = PeriodicReport(period_type=period_type, period_label=period_label)
        db.session.add(report)
    report.title = (title or '')[:255]
    report.stats = json.dumps(stats or {}, ensure_ascii=False)
    report.html = html or ''
    report.created_by = created_by or ''
    db.session.commit()
    return report


# ---------------------------------------------------------------------------
# 审计日志
# ---------------------------------------------------------------------------

def record_audit(action, target_type='', target_id='', detail=None, user=None,
                 ip=None):
    """
    记录一条操作审计（任何失败都只打印，不影响业务请求）。

    user 为空时自动取 Flask g.current_user / request.remote_addr。
    """
    from models import AuditLog

    try:
        username = ''
        user_id = None
        if user is not None:
            user_id = getattr(user, 'id', None)
            username = getattr(user, 'username', '') or ''
        else:
            try:
                from flask import g, has_request_context, request

                if has_request_context():
                    current = getattr(g, 'current_user', None)
                    if current is not None:
                        user_id = getattr(current, 'id', None)
                        username = getattr(current, 'username', '') or ''
                    if ip is None:
                        ip = getattr(request, 'remote_addr', None)
            except Exception:
                pass
        if detail is not None and not isinstance(detail, str):
            detail = json.dumps(detail, ensure_ascii=False, default=str)
        db.session.add(AuditLog(
            user_id=user_id, username=username, action=action,
            target_type=target_type or '', target_id=str(target_id or ''),
            detail=(detail or '')[:2000], ip=(ip or '')[:64] or None,
        ))
        db.session.commit()
    except Exception as exc:
        try:
            db.session.rollback()
        except Exception:
            pass
        print(f'[审计] 记录失败（不影响业务）: {exc}')
