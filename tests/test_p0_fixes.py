# -*- coding: utf-8 -*-
"""
P0 修复回归测试：
  1) 合规风险“仅提示”标记（advisory）同步默认值修正 + v7 迁移回填 + 风险接口筛选；
  2) 测试会议清理（dry-run / 删除 / 路径安全 / 按 ID 与标题模式并集）；
  3) 历史会议列表服务端分页与多条件筛选（后端接口 + 前端控件静态检查）。

运行：python tests/test_p0_fixes.py
说明：使用临时 SQLite 与临时 records/uploads 目录，不会碰生产数据。
"""
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

_TMP = tempfile.mkdtemp(prefix='p0_fixes_test_')
os.environ['DATABASE_URL'] = 'sqlite:///' + os.path.join(_TMP, 'test.db').replace('\\', '/')
os.environ['RECORDS_ROOT'] = os.path.join(_TMP, 'records')
os.environ['ENABLE_TEXT_MODELS'] = 'false'
os.environ['AUTH_REQUIRED'] = 'false'

from sqlalchemy import text                              # noqa: E402

from app import app                                      # noqa: E402
from database import db                                  # noqa: E402
from models import (                                     # noqa: E402
    ComplianceReport, ComplianceRisk, Meeting, Transcription,
)
from modules import data_retention, db_sync, migrations  # noqa: E402

RESULTS = []
client = app.test_client()


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


def _js(resp):
    return resp.get_json(silent=True) or {}


def _reset():
    with app.app_context():
        db.session.remove()
        db.drop_all()
        db.session.execute(text('DROP TABLE IF EXISTS schema_migration'))
        db.session.commit()
        db.create_all()
        migrations.run_migrations(verbose=False)
    app.config['AUTH_REQUIRED'] = False
    app.config['DATA_RETENTION_DAYS'] = 0


def _new_meeting(title, date=None, **kw):
    with app.app_context():
        meeting = Meeting(title=title, date=date or datetime(2026, 12, 20, 10, 0),
                          status=kw.pop('status', 'finished'), duration=60, **kw)
        db.session.add(meeting)
        db.session.commit()
        return meeting.id


_MARKERS = [
    {'keyword': '偏离主题', 'category': '偏离主题', 'start_time': 10.0, 'end_time': 20.0,
     'text': '说远了', 'severity': 'medium', 'advisory': True},
    {'keyword': '保本保收益', 'category': '表述不当', 'start_time': 30.0, 'end_time': 34.0,
     'text': '这个产品保本保收益。', 'severity': 'high'},
    # 旧脏数据：风险词汇表被错误地显式标成 True，仍应按类别归为参与扣分
    {'keyword': '不行', 'category': '风险词汇表', 'start_time': 40.0, 'end_time': 42.0,
     'text': '这不行。', 'severity': 'medium', 'advisory': True},
]


def _add_report(meeting_id, markers=None):
    with app.app_context():
        report = ComplianceReport(
            meeting_id=meeting_id, total_score=60.0, score_level='合格',
            detailed_scores='{}', missing_points='[]', risk_keywords='[]',
            risk_time_markers=json.dumps(markers if markers is not None else _MARKERS,
                                         ensure_ascii=False),
            point_time_markers='[]', matched_keywords='[]', suggestions='[]')
        db.session.add(report)
        db.session.commit()
        return report.id


def test_risk_advisory_sync():
    print('\n[1] 风险“仅提示”标记同步与风险接口筛选')
    _reset()
    mid = _new_meeting('风险标记测试')
    report_id = _add_report(mid)
    with app.app_context():
        meeting = db.session.get(Meeting, mid)
        report = db.session.get(ComplianceReport, report_id)
        count = db_sync.sync_compliance_risks(meeting, report, commit=True)
        rows = {r.category: bool(r.advisory)
                for r in ComplianceRisk.query.filter_by(meeting_id=mid).all()}
    record('同步 3 条风险', count == 3, str(count))
    record('只有偏离主题为仅提示，其余参与扣分',
           rows == {'偏离主题': True, '表述不当': False, '风险词汇表': False}, str(rows))

    j = _js(client.get(f'/api/risks?meeting_id={mid}&advisory=1&page_size=50'))
    cats = sorted(item['category'] for item in (j.get('data') or []))
    record('advisory=1 只返回仅提示风险', j.get('code') == 200 and cats == ['偏离主题'], str(cats))
    j = _js(client.get(f'/api/risks?meeting_id={mid}&advisory=0&page_size=50'))
    cats = sorted(item['category'] for item in (j.get('data') or []))
    record('advisory=0 只返回需扣分风险',
           j.get('code') == 200 and cats == ['表述不当', '风险词汇表'], str(cats))
    j = _js(client.get(f'/api/risks?meeting_id={mid}&page_size=50'))
    record('不传 advisory 返回全部风险', len(j.get('data') or []) == 3, str(len(j.get('data') or [])))

    # 会议级风险列表走同一个同步函数
    j = _js(client.get(f'/api/meetings/{mid}/risks'))
    advisory = {item['category']: item['advisory'] for item in (j.get('data') or [])}
    record('会议风险接口返回正确 advisory',
           advisory.get('偏离主题') is True and advisory.get('表述不当') is False
           and advisory.get('风险词汇表') is False, str(advisory))


def test_advisory_migration_v7():
    print('\n[2] v7 迁移回填历史 compliance_risk.advisory')
    _reset()
    mid = _new_meeting('迁移修正测试')
    report_id = _add_report(mid, markers=[])
    with app.app_context():
        for cat in ('偏离主题', '表述不当', '风险词汇表'):
            db.session.add(ComplianceRisk(meeting_id=mid, report_id=report_id,
                                          category=cat, keyword=cat, advisory=True))
        db.session.commit()
        db.session.execute(text('DELETE FROM schema_migration WHERE version = 7'))
        db.session.commit()
        result = migrations.run_migrations(verbose=False)
        rows = {r.category: bool(r.advisory)
                for r in ComplianceRisk.query.filter_by(meeting_id=mid).all()}
        applied_versions = migrations.get_applied_versions()
    record('v7 已记录并执行', 7 in result.get('applied', [])
           and 7 in applied_versions, str(result))
    record('v7 回填：仅偏离主题为仅提示',
           rows == {'偏离主题': True, '表述不当': False, '风险词汇表': False}, str(rows))
    with app.app_context():
        again = migrations.run_migrations(verbose=False)
    record('迁移幂等（再次执行 v7 跳过）', again.get('applied') == [] and 7 in again.get('skipped', []),
           str(again))


def test_cleanup_test_meetings():
    print('\n[3] 测试会议清理（dry-run / 删除 / 路径安全 / ids 与标题并集）')
    _reset()
    records_root = os.path.join(_TMP, 'records')
    uploads_root = os.path.join(_TMP, 'uploads')
    os.makedirs(records_root, exist_ok=True)
    os.makedirs(uploads_root, exist_ok=True)

    ids = {
        'test1': _new_meeting('并发实测-single-gt_meeting'),
        'test2': _new_meeting('真实长会议实测-长江电力业绩说明会（58分钟）'),
        'normal': _new_meeting('季度经营例会'),
    }
    files = {}
    for key, mid in ids.items():
        doc_dir = os.path.join(records_root, '2026-12', f'{mid}_{key}')
        os.makedirs(doc_dir, exist_ok=True)
        with open(os.path.join(doc_dir, '会议纪要.md'), 'w', encoding='utf-8') as fh:
            fh.write('纪要')
        audio_orig = os.path.join(uploads_root, f'{key}_original.m4a')
        audio_proc = os.path.join(uploads_root, f'{key}_processed.wav')
        for path in (audio_orig, audio_proc):
            with open(path, 'w', encoding='utf-8') as fh:
                fh.write('audio')
        files[key] = (doc_dir, audio_orig, audio_proc)
        with app.app_context():
            meeting = db.session.get(Meeting, mid)
            meeting.documents_dir = doc_dir
            meeting.audio_path = audio_orig
            db.session.add(Transcription(meeting_id=mid, speaker='SPEAKER_00', text='测试转写',
                                         start_time=0.0, end_time=1.0, confidence=1.0,
                                         language='zh'))
            db.session.add(ComplianceReport(
                meeting_id=mid, total_score=50.0, score_level='不合格', detailed_scores='{}',
                missing_points='[]', risk_keywords='[]', risk_time_markers='[]',
                point_time_markers='[]', matched_keywords='[]', suggestions='[]'))
            db.session.commit()

    with app.app_context():
        found = data_retention.list_cleanup_meetings(patterns=['并发实测', '真实长会议实测'])
        found_ids = sorted(m.id for m in found)
        record('内置测试标题匹配到 2 场，正常会议不匹配',
               found_ids == sorted([ids['test1'], ids['test2']]), str(found_ids))
        record('无 ids/pattern 时不匹配任何会议', data_retention.list_cleanup_meetings() == [])
        record('标题通配符按字面匹配（% 不匹配全部）',
               data_retention.list_cleanup_meetings(patterns=['%']) == [])

        summary = data_retention.cleanup_meetings(
            patterns=['并发实测', '真实长会议实测'], dry_run=True, roots=(records_root, uploads_root))
        record('dry-run 匹配 2 场且不删除',
               summary.get('matched') == 2 and summary.get('removed') == 0
               and db.session.get(Meeting, ids['test1']) is not None
               and os.path.exists(files['test1'][0]), str(summary.get('matched_ids')))

        summary = data_retention.cleanup_meetings(
            patterns=['并发实测', '真实长会议实测'], dry_run=False, roots=(records_root, uploads_root))
        record('apply 删除 2 场，保留正常会议',
               summary.get('removed') == 2
               and db.session.get(Meeting, ids['test1']) is None
               and db.session.get(Meeting, ids['test2']) is None
               and db.session.get(Meeting, ids['normal']) is not None, str(summary.get('removed')))
        record('转写与合规报告级联清理',
               Transcription.query.filter_by(meeting_id=ids['test1']).count() == 0
               and ComplianceReport.query.filter_by(meeting_id=ids['test2']).count() == 0)
        record('纪要目录与原始/预处理音频已删除',
               not os.path.exists(files['test1'][0]) and not os.path.exists(files['test1'][1])
               and not os.path.exists(files['test1'][2]) and not os.path.exists(files['test2'][0]))
        record('正常会议的文件与记录保留',
               os.path.exists(files['normal'][0]) and os.path.exists(files['normal'][1])
               and db.session.get(Meeting, ids['normal']) is not None)

        # ids 与标题模式取并集
        extra_test = _new_meeting('并发实测-union')
        extra_normal = _new_meeting('临时会议-union')
        union = data_retention.list_cleanup_meetings(
            ids=[extra_normal], patterns=['并发实测'])
        record('ids 与标题模式取并集',
               sorted(m.id for m in union) == sorted([extra_test, extra_normal]),
               str([m.id for m in union]))

        # 路径越界：只删记录与安全范围内的文件，越界文件保留并记录错误
        outside = os.path.join(_TMP, 'outside_meeting')
        os.makedirs(outside, exist_ok=True)
        with open(os.path.join(outside, 'keep.txt'), 'w', encoding='utf-8') as fh:
            fh.write('keep')
        unsafe_id = _new_meeting('并发实测-越界')
        with app.app_context():
            meeting = db.session.get(Meeting, unsafe_id)
            meeting.documents_dir = outside
            db.session.commit()
        summary = data_retention.cleanup_meetings(
            ids=[unsafe_id], dry_run=False, roots=(records_root, uploads_root))
        record('越界路径不删文件并记录错误',
               os.path.exists(os.path.join(outside, 'keep.txt'))
               and any('超出允许范围' in err for err in summary.get('errors', []))
               and summary.get('removed') == 1, str(summary.get('errors')))
        db.session.commit()


def test_meeting_list_pagination_filters():
    print('\n[4] 历史会议列表：服务端分页与多条件筛选')
    _reset()
    created = []
    base = datetime(2026, 12, 1, 10, 0)
    for i in range(25):
        created.append(_new_meeting(f'项目周会-{i:02d}', date=base + timedelta(days=i),
                                    total_score=40 + i * 2))
    created.append(_new_meeting('市场部专题-预算', date=datetime(2026, 12, 10, 10, 0),
                                total_score=90))
    created.append(_new_meeting('失败测试', date=datetime(2026, 12, 11, 10, 0),
                                status='failed'))
    total_all = len(created)

    j = _js(client.get('/api/meetings?page=1&page_size=10'))
    record('首页 10 条且 total 正确',
           j.get('total') == total_all and j.get('page') == 1 and j.get('page_size') == 10
           and len(j.get('data') or []) == 10, f"{j.get('total')}/{j.get('page')}")
    j2 = _js(client.get('/api/meetings?page=2&page_size=10'))
    ids1 = {m['id'] for m in j.get('data') or []}
    ids2 = {m['id'] for m in j2.get('data') or []}
    record('第 2 页返回 10 条且与第 1 页不重复',
           len(j2.get('data') or []) == 10 and not (ids1 & ids2)
           and j2.get('page') == 2 and j2.get('total') == total_all)
    j3 = _js(client.get('/api/meetings?page=3&page_size=10'))
    ids3 = {m['id'] for m in j3.get('data') or []}
    record('末页返回剩余条数且三页并集等于全部',
           len(j3.get('data') or []) == total_all - 20 and len(ids1 | ids2 | ids3) == total_all)

    j = _js(client.get('/api/meetings?keyword=预算&page_size=10'))
    record('标题关键词筛选', j.get('total') == 1
           and (j.get('data') or [{}])[0].get('title') == '市场部专题-预算',
           str(j.get('total')))
    j = _js(client.get('/api/meetings?status=failed&page_size=10'))
    record('状态筛选', j.get('total') == 1 and (j.get('data') or [{}])[0].get('title') == '失败测试')
    j = _js(client.get('/api/meetings?min_score=80&max_score=100&page_size=50'))
    scores = [m['total_score'] for m in j.get('data') or []]
    record('最低分/最高分筛选', j.get('total') == 6
           and all(80 <= s <= 100 for s in scores), f"total={j.get('total')} {scores}")
    j = _js(client.get('/api/meetings?start_date=2026-12-10&end_date=2026-12-12&page_size=50'))
    record('日期范围筛选（含起止当天）', j.get('total') == 5, str(j.get('total')))
    resp = client.get('/api/meetings?start_date=2026-13-99')
    record('非法日期返回 400', resp.status_code == 400, str(resp.status_code))

    j = _js(client.get('/api/meetings?page_size=500'))
    record('每页条数上限 100', j.get('page_size') == 100, str(j.get('page_size')))

    # 部门 + 会议室组合筛选
    dept_id = _js(client.post('/api/departments', json={'name': '财务部'}))['data']['id']
    room_id = _js(client.post('/api/rooms', json={'name': '三号会议室', 'capacity': 8}))
    room_id = room_id['data']['id']
    dept_meeting = _new_meeting('财务部专题', date=datetime(2026, 12, 20, 10, 0),
                                department_id=dept_id, room_id=room_id)
    j = _js(client.get(f'/api/meetings?department_id={dept_id}&room_id={room_id}&page_size=10'))
    record('部门 + 会议室组合筛选', j.get('total') == 1
           and (j.get('data') or [{}])[0].get('id') == dept_meeting)


def test_frontend_controls():
    print('\n[5] 历史列表前端：分页与筛选控件 / 请求参数')
    html_path = os.path.join(BASE_DIR, 'templates', 'index.html')
    with open(html_path, encoding='utf-8') as fh:
        html = fh.read()
    needed = ['meeting-filter-keyword', 'meeting-filter-status', 'meeting-filter-department',
              'meeting-filter-room', 'meeting-filter-start', 'meeting-filter-end',
              'meeting-filter-min-score', 'meeting-filter-max-score',
              'meeting-filter-page-size', 'meeting-page-info', 'meeting-prev-btn',
              'meeting-next-btn', 'meeting-filter-error']
    missing = [i for i in needed if f'id="{i}"' not in html]
    record('历史列表包含筛选与分页控件', not missing, str(missing))
    start = html.index('async function loadMeetingList()')
    end = html.index('function applyMeetingFilters()', start)
    body = html[start:end]
    params = ["params.set('page'", "params.set('page_size'", "params.set('keyword'",
              "params.set('status'", "params.set('department_id'", "params.set('room_id'",
              "params.set('start_date'", "params.set('end_date'", "params.set('min_score'",
              "params.set('max_score'"]
    missing_params = [p for p in params if p not in body]
    record('列表请求带上分页与全部筛选参数', not missing_params, str(missing_params))
    record('列表请求不再固定 page_size=100', 'page_size=100' not in body)
    record('具备按当前条件刷新 / 重置 / 翻页函数',
           'function applyMeetingFilters()' in html and 'function resetMeetingFilters()' in html
           and 'function goMeetingPage(' in html and 'function loadMeetingFilterOptions()' in html)
    record('切换部门/会议室选项加载接口', '/departments?page_size=100' in html
           and '/rooms?page_size=100' in html)
    try:
        from cleanup_test_meetings import DEFAULT_PATTERNS
    except Exception as exc:                              # pragma: no cover
        DEFAULT_PATTERNS = None
        record('导入清理脚本默认模式', False, str(exc))
    record('默认清理模式只含「并发实测」，真实长会议实测类默认保留',
           tuple(DEFAULT_PATTERNS or ()) == ('并发实测',), str(DEFAULT_PATTERNS))


def main():
    tests = [test_risk_advisory_sync, test_advisory_migration_v7,
             test_cleanup_test_meetings, test_meeting_list_pagination_filters,
             test_frontend_controls]
    try:
        for func in tests:
            try:
                func()
            except Exception as exc:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                record(f'{func.__name__} 未抛异常', False, str(exc))
    finally:
        try:
            with app.app_context():
                db.session.remove()
                db.engine.dispose()
        except Exception:
            pass
        shutil.rmtree(_TMP, ignore_errors=True)

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f'\n结果: {passed}/{len(RESULTS)} 通过')
    failed = [name for name, ok, _ in RESULTS if not ok]
    if failed:
        print('失败项: ' + '；'.join(failed))
    return 0 if passed == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
