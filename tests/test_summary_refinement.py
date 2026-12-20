# -*- coding: utf-8 -*-
"""
实时会议后台摘要优化测试（meeting_store.schedule_summary_refinement）。

覆盖：
  1. 会议入库时摘要为占位/抽取式时，后台线程会用大模型（或 ENABLE_TEXT_MODELS=false
     时的抽取式）重写摘要并更新数据库；
  2. 摘要变化后会议文档（会议纪要/会议记录概要）被刷新；
  3. 会议不存在时安全返回、不抛异常；
  4. 摘要优化结束后 pending 标记被清除（前端据此把「正在生成」占位替换为正式梗概）；
  5. 纪要改写线程会等待摘要优化先结束（梗概约 1 分钟先出，不被纪要改写挤到后面）。

运行：python tests/test_summary_refinement.py
"""
import os
import sys
import tempfile
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

_TMP = tempfile.mkdtemp(prefix='summary_refine_test_')
os.environ['DATABASE_URL'] = 'sqlite:///' + os.path.join(_TMP, 'test.db').replace('\\', '/')
os.environ['RECORDS_ROOT'] = os.path.join(_TMP, 'records')
os.environ['ENABLE_TEXT_MODELS'] = 'false'

from app import app                    # noqa: E402
from database import db                # noqa: E402
from models import Meeting, Transcription  # noqa: E402
from modules import meeting_store      # noqa: E402

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


def _seed():
    with app.app_context():
        meeting = Meeting(
            title='后台摘要测试会议',
            status='finished',
            duration=30,
            summary='占位摘要（等待后台优化）',
            keywords='[{"word":"车位","frequency":2,"score":0.2}]',
            topics='[{"topic":"项目讨论","score":0.5}]',
            decisions='[]',
            action_items='[]',
            minutes_body='["测试纪要条目"]',
        )
        db.session.add(meeting)
        db.session.commit()
        db.session.add(Transcription(
            meeting_id=meeting.id, speaker='SPEAKER_00',
            text='本次会议讨论小区车位信息化管理，并安排下周做市场调研。',
            start_time=0.0, end_time=6.0, confidence=1.0, language='zh'))
        db.session.commit()
        return meeting.id


def test_background_summary():
    print('\n[1] 后台摘要优化')
    meeting_id = _seed()
    with app.app_context():
        before = Meeting.query.get(meeting_id).summary
        ok = meeting_store.schedule_summary_refinement(meeting_id)
        record('后台任务已排入', ok is True)

        deadline = time.time() + 60
        changed = False
        meeting = None
        while time.time() < deadline:
            db.session.expire_all()
            meeting = Meeting.query.get(meeting_id)
            if meeting and (meeting.summary or '') != before and meeting.summary:
                changed = True
                break
            time.sleep(0.5)
        record('摘要被后台重写', changed,
               f'{(meeting.summary or "")[:40] if meeting else ""}')
        record('摘要非空', bool(meeting and (meeting.summary or '').strip()))
        record('会议文档已生成', bool(meeting and meeting.documents_dir
                                      and os.path.isdir(meeting.documents_dir)),
               str(meeting.documents_dir if meeting else ''))
        deadline = time.time() + 30
        while time.time() < deadline and meeting_store.is_summary_pending(meeting_id):
            time.sleep(0.2)
        record('摘要完成后 pending 标记已清除', not meeting_store.is_summary_pending(meeting_id))


def test_missing_meeting():
    print('\n[2] 会议不存在时安全返回')
    ok = meeting_store.schedule_summary_refinement(999999)
    record('不存在会议不抛异常', ok in (True, False))
    time.sleep(1.0)


def test_minutes_waits_for_summary():
    """纪要改写的后台线程应先等摘要优化结束（Qwen 串行，梗概优先）。"""
    print('\n[3] 纪要改写等待摘要优化先完成')
    from modules import minutes_writer, meeting_store as ms
    import modules.text_analyzer as ta

    meeting_id = _seed()
    calls = []
    original = ta.distill_minutes

    def fake_distill(*args, **kwargs):
        calls.append(time.time())
        return ['测试纪要正文（改写版）']

    ta.distill_minutes = fake_distill
    # 模拟摘要线程仍在后台生成：手动把该会议标为 pending
    with ms._pending_summary_lock:
        ms._pending_summary_ids.add(int(meeting_id))
    try:
        ok = minutes_writer.schedule_refinement(meeting_id)
        record('纪要改写任务已排入', ok is True)
        time.sleep(2.0)
        record('摘要未完成时纪要改写不启动', len(calls) == 0,
               f'已启动 {len(calls)} 次')
        with ms._pending_summary_lock:
            ms._pending_summary_ids.discard(int(meeting_id))
        deadline = time.time() + 15
        while time.time() < deadline and not calls:
            time.sleep(0.2)
        record('摘要完成后纪要改写开始', len(calls) == 1, f'已启动 {len(calls)} 次')
        time.sleep(1.0)
    finally:
        ta.distill_minutes = original
        with ms._pending_summary_lock:
            ms._pending_summary_ids.discard(int(meeting_id))


def main():
    print('=' * 68)
    print('实时会议后台摘要优化测试')
    print('=' * 68)
    for func in (test_background_summary, test_missing_meeting, test_minutes_waits_for_summary):
        try:
            func()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            record(func.__name__, False, f'异常: {exc}')
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print('\n' + '=' * 68)
    print(f'结果: {passed}/{len(RESULTS)} 通过')
    print('=' * 68)
    return 0 if passed == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
