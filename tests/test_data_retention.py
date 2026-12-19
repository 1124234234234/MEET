# -*- coding: utf-8 -*-
"""
会议数据保存周期测试（data_retention.prune_meetings）。

覆盖：
  1. 天数 <= 0 表示永久保存，不清理；
  2. dry_run 只统计不删除；
  3. 正式清理：过期会议的纪要目录、上传音频、预处理音频、数据库记录被删除；
  4. 未过期会议不受影响；
  5. 位于允许目录之外的路径被跳过删除并记录错误（防止误删）。

运行：python tests/test_data_retention.py
"""
import os
import shutil
import sys
import tempfile
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

_TMP = tempfile.mkdtemp(prefix='data_retention_test_')
os.environ['DATABASE_URL'] = 'sqlite:///' + os.path.join(_TMP, 'test.db').replace('\\', '/')
os.environ['RECORDS_ROOT'] = os.path.join(_TMP, 'records')
os.environ.setdefault('ENABLE_TEXT_MODELS', 'false')

from app import app                    # noqa: E402
from database import db                # noqa: E402
from models import ComplianceReport, Meeting, Transcription  # noqa: E402
from modules.data_retention import list_expired_meetings, prune_meetings  # noqa: E402

RECORDS_ROOT = os.environ['RECORDS_ROOT']
UPLOADS_ROOT = os.path.join(_TMP, 'uploads')
OUTSIDE = os.path.join(_TMP, 'outside')
for path in (RECORDS_ROOT, UPLOADS_ROOT, OUTSIDE):
    os.makedirs(path, exist_ok=True)

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


NOW = datetime(2026, 6, 1, 12, 0, 0)
OLD_DATE = datetime(2026, 1, 10, 10, 0, 0)
NEW_DATE = datetime(2026, 5, 20, 10, 0, 0)


def _make_meeting(title, date, documents_dir, audio_path):
    meeting = Meeting(title=title, date=date, status='finished', duration=60,
                      documents_dir=documents_dir, audio_path=audio_path,
                      summary='测试会议')
    db.session.add(meeting)
    db.session.commit()
    db.session.add(Transcription(meeting_id=meeting.id, speaker='SPEAKER_00',
                                 text='测试转写内容。', start_time=0.0, end_time=5.0,
                                 confidence=1.0, language='zh'))
    db.session.add(ComplianceReport(meeting_id=meeting.id, total_score=90.0,
                                    score_level='优秀', detailed_scores='{}',
                                    missing_points='[]', risk_keywords='[]',
                                    risk_time_markers='[]', point_time_markers='[]',
                                    matched_keywords='[]', suggestions='[]'))
    db.session.commit()
    return meeting


def _seed():
    old_dir = os.path.join(RECORDS_ROOT, '2026-01', '2026-01-10_旧会议_1')
    os.makedirs(old_dir, exist_ok=True)
    open(os.path.join(old_dir, '会议纪要.md'), 'w', encoding='utf-8').close()
    old_audio = os.path.join(UPLOADS_ROOT, 'old_audio.wav')
    open(old_audio, 'wb').write(b'\x00' * 32)
    open(old_audio.rsplit('.', 1)[0] + '_processed.wav', 'wb').write(b'\x00' * 32)

    new_dir = os.path.join(RECORDS_ROOT, '2026-05', '2026-05-20_新会议_2')
    os.makedirs(new_dir, exist_ok=True)
    open(os.path.join(new_dir, '会议纪要.md'), 'w', encoding='utf-8').close()

    outside_audio = os.path.join(OUTSIDE, 'outside.wav')
    open(outside_audio, 'wb').write(b'\x00' * 16)

    outside_dir = os.path.join(RECORDS_ROOT, '2026-01', '2026-01-11_越界会议_3')
    os.makedirs(outside_dir, exist_ok=True)
    open(os.path.join(outside_dir, '会议纪要.md'), 'w', encoding='utf-8').close()

    with app.app_context():
        old_id = _make_meeting('旧会议', OLD_DATE, old_dir, old_audio).id
        new_id = _make_meeting('新会议', NEW_DATE, new_dir, None).id
        out_id = _make_meeting('越界会议', OLD_DATE, outside_dir, outside_audio).id
    return old_id, new_id, out_id, old_audio, outside_audio


def _reset_db():
    with app.app_context():
        db.drop_all()
        db.create_all()


def test_disabled_days():
    print('\n[1] 保存周期 <= 0 表示永久保存')
    with app.app_context():
        summary = prune_meetings(days=0, roots=(RECORDS_ROOT, UPLOADS_ROOT), now=NOW)
        record('days=0 不清理', summary['mode'] == 'disabled' and summary['removed'] == 0,
               str(summary['mode']))


def test_list_and_dry_run():
    print('\n[2] 列出过期会议与 dry-run')
    _reset_db()
    old_id, new_id, out_id, old_audio, outside_audio = _seed()
    with app.app_context():
        expired = list_expired_meetings(90, now=NOW)
        record('过期会议识别正确', {m.id for m in expired} == {old_id, out_id},
               f'过期 {[m.id for m in expired]}')
        summary = prune_meetings(days=90, dry_run=True,
                                 roots=(RECORDS_ROOT, UPLOADS_ROOT), now=NOW)
        record('dry-run 统计 2 场', summary['expired'] == 2 and summary['removed'] == 0,
               f'expired={summary["expired"]}')
        kept = [m.id for m in Meeting.query.order_by(Meeting.id).all()]
        record('dry-run 不删除记录', set(kept) == {old_id, new_id, out_id}, str(kept))
        record('dry-run 不删除文件',
               os.path.exists(old_audio) and os.path.exists(outside_audio))


def test_prune():
    print('\n[3] 正式清理过期会议')
    _reset_db()
    old_id, new_id, out_id, old_audio, outside_audio = _seed()
    with app.app_context():
        summary = prune_meetings(days=90, dry_run=False,
                                 roots=(RECORDS_ROOT, UPLOADS_ROOT), now=NOW)
        remaining = [m.id for m in Meeting.query.order_by(Meeting.id).all()]
        record('过期会议已删除，新会议保留', remaining == [new_id], str(remaining))
        record('转写记录一并删除',
               Transcription.query.filter_by(meeting_id=old_id).count() == 0
               and Transcription.query.filter_by(meeting_id=new_id).count() == 1)
        record('合规报告一并删除',
               ComplianceReport.query.filter_by(meeting_id=old_id).count() == 0)
        record('纪要目录与音频已删除', not os.path.exists(old_audio)
               and not os.path.exists(old_audio.rsplit('.', 1)[0] + '_processed.wav')
               and not os.path.exists(os.path.join(RECORDS_ROOT, '2026-01',
                                                   '2026-01-10_旧会议_1')))
        record('越界路径跳过且文件保留',
               os.path.exists(outside_audio)
               and any('路径超出允许范围' in e for e in summary['errors']),
               str(summary['errors']))


def main():
    print('=' * 68)
    print('会议数据保存周期测试')
    print('=' * 68)
    for func in (test_disabled_days, test_list_and_dry_run, test_prune):
        try:
            func()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            record(func.__name__, False, f'异常: {exc}')
    shutil.rmtree(_TMP, ignore_errors=True)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print('\n' + '=' * 68)
    print(f'结果: {passed}/{len(RESULTS)} 通过')
    print('=' * 68)
    return 0 if passed == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
