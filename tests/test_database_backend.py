# -*- coding: utf-8 -*-
"""
数据库后端 v2 测试（组织 / 用户 / 说话人 / 要点 / 风险 / 设置 / 审计 / 任务流水 / 周期报表存档）。

运行：python tests/test_database_backend.py
说明：使用临时 SQLite 数据库与临时 records 目录，不会碰生产数据。
"""
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

_TMP = tempfile.mkdtemp(prefix='db_backend_test_')
os.environ['DATABASE_URL'] = 'sqlite:///' + os.path.join(_TMP, 'test.db').replace('\\', '/')
os.environ['RECORDS_ROOT'] = os.path.join(_TMP, 'records')
os.environ['ENABLE_TEXT_MODELS'] = 'false'
os.environ['AUTH_REQUIRED'] = 'false'

from app import app                                        # noqa: E402
from database import db                                    # noqa: E402
from models import (                                       # noqa: E402
    AnalysisJob, AppUser, AuditLog, ComplianceReport, ComplianceRisk, Department,
    Meeting, MeetingRoom, MeetingSpeaker, PeriodicReport, StructuredItem,
    SystemSetting, Transcription, UserSession,
)
from modules import db_sync, migrations                    # noqa: E402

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
        from sqlalchemy import text
        db.session.execute(text('DROP TABLE IF EXISTS schema_migration'))
        db.session.commit()
        db.create_all()
        migrations.run_migrations(verbose=False)
    app.config['AUTH_REQUIRED'] = False
    app.config['DATA_RETENTION_DAYS'] = 0
    app.config['ANALYSIS_MAX_CONCURRENT'] = 1


def _new_meeting(title='季度例会', date=None, department_id=None, room_id=None, **kw):
    with app.app_context():
        meeting = Meeting(title=title, date=date or datetime(2026, 12, 1, 10, 0),
                          status='finished', duration=60,
                          department_id=department_id, room_id=room_id, **kw)
        db.session.add(meeting)
        db.session.commit()
        return meeting.id


def _seed_org():
    dept = _js(client.post('/api/departments', json={'name': '技术部', 'code': 'TECH'}))
    room = _js(client.post('/api/rooms', json={'name': '一号会议室', 'capacity': 12,
                                               'location': '3楼'}))
    return dept['data']['id'], room['data']['id']


# ---------------------------------------------------------------------------


def test_schema_and_migrations():
    print('\n[1] 新表 / 新列 / 迁移幂等')
    with app.app_context():
        from sqlalchemy import inspect
        insp = inspect(db.engine)
        tables = set(insp.get_table_names())
        expected = {'department', 'meeting_room', 'app_user', 'user_session',
                    'meeting_speaker', 'structured_item', 'compliance_risk',
                    'periodic_report', 'system_setting', 'analysis_job', 'audit_log'}
        record('新表全部创建', expected <= tables, str(sorted(expected - tables)))
        cols = {c['name'] for c in insp.get_columns('meeting')}
        record('meeting 新增 4 列',
               {'department_id', 'room_id', 'participant_count', 'attendance_count'} <= cols)
        versions = migrations.get_applied_versions()
        record('迁移版本 1~6 已记录', set(range(1, 7)) <= versions, str(sorted(versions)))
        again = migrations.run_migrations(verbose=False)
        record('重复执行迁移幂等', again['applied'] == [] and not again['failed'], str(again))


def test_org_and_meeting_filters():
    print('\n[2] 部门 / 会议室 CRUD 与会议多条件筛选')
    _reset()
    dept1, room1 = _seed_org()
    dept2 = _js(client.post('/api/departments', json={'name': '市场部'}))['data']['id']
    resp = client.post('/api/departments', json={'name': '技术部'})
    record('部门重名 409', resp.status_code == 409, str(resp.status_code))
    room2 = _js(client.post('/api/rooms', json={'name': '二号会议室', 'capacity': 6}))
    record('会议室创建成功', room2.get('code') == 200 and room2['data']['capacity'] == 6)

    m1 = _new_meeting('季度例会', datetime(2026, 12, 1, 10), dept1, room1)
    m2 = _new_meeting('专题讨论', datetime(2026, 12, 5, 10), dept2, None)
    m3 = _new_meeting('季度例会-二组', datetime(2026, 12, 10, 10), None, None)

    ids = lambda url: {m['id'] for m in (_js(client.get(url)).get('data') or [])}  # noqa: E731
    record('部门筛选', ids(f'/api/meetings?department_id={dept1}&page_size=50') == {m1})
    record('会议室筛选', ids(f'/api/meetings?room_id={room1}&page_size=50') == {m1})
    record('标题关键词筛选', ids('/api/meetings?keyword=季度&page_size=50') == {m1, m3})
    record('日期范围筛选', ids('/api/meetings?start_date=2026-12-02&end_date=2026-12-05&page_size=50') == {m2})
    record('组合筛选（部门+关键词）', ids(f'/api/meetings?department_id={dept1}&keyword=专题&page_size=50') == set())
    record('部门 count 统计', _js(client.get('/api/departments'))['data'][0].get('meeting_count') == 1)
    resp = client.delete(f'/api/departments/{dept1}')
    record('部门下有会议时禁止删除（409）', resp.status_code == 409, str(resp.status_code))

    detail = _js(client.get(f'/api/meetings/{m1}'))['data']
    record('详情带 speakers / items', 'speakers' in detail and 'items' in detail)
    j = _js(client.put(f'/api/departments/{dept2}', json={'name': '市场一部', 'description': '改'}))
    record('部门更新生效', j.get('code') == 200 and j['data']['name'] == '市场一部')
    j = _js(client.put(f'/api/rooms/{room2["data"]["id"]}', json={'capacity': 8}))
    record('会议室更新生效', j.get('code') == 200 and j['data']['capacity'] == 8)
    j = _js(client.delete(f'/api/rooms/{room2["data"]["id"]}'))
    record('无会议的会议室可删除', j.get('code') == 200)


def test_speakers_and_attendance():
    print('\n[3] 说话人 / 参会人 / 实到人数')
    _reset()
    dept, room = _seed_org()
    m1 = _new_meeting('说话人测试', department_id=dept, room_id=room)
    with app.app_context():
        db.session.add_all([
            Transcription(meeting_id=m1, speaker='SPEAKER_00', text='大家好，现在开会。',
                          start_time=0.0, end_time=3.0, confidence=1.0, language='zh'),
            Transcription(meeting_id=m1, speaker='SPEAKER_00', text='先同步一下进度。',
                          start_time=3.0, end_time=6.0, confidence=1.0, language='zh'),
            Transcription(meeting_id=m1, speaker='SPEAKER_01', text='我这边有个问题。',
                          start_time=8.0, end_time=11.0, confidence=1.0, language='zh'),
        ])
        db.session.commit()

    j = _js(client.get(f'/api/meetings/{m1}/speakers'))
    speakers = j['data']['speakers']
    record('首次查询自动汇总说话人', j['code'] == 200 and len(speakers) == 2,
           str([s['label'] for s in speakers]))
    record('说话时长与发言人次统计',
           next(s for s in speakers if s['label'] == 'SPEAKER_00')['talk_seconds'] == 6.0
           and next(s for s in speakers if s['label'] == 'SPEAKER_00')['segment_count'] == 2)
    record('参会人数默认等于识别出的说话人数', j['data']['participant_count'] == 2)

    j = _js(client.put(f'/api/meetings/{m1}/speakers', json={'speakers': [
        {'label': 'SPEAKER_00', 'display_name': '张三', 'is_present': True},
        {'label': 'SPEAKER_01', 'display_name': '李四', 'is_present': False},
        {'label': 'SPEAKER_99', 'display_name': '不存在'},
    ]}))
    data = j['data']
    record('人工改名 + 实到人数统计',
           j['code'] == 200 and data['attendance_count'] == 1
           and data['speakers'][0]['display_name'] == '张三')
    record('未知说话人标签被忽略并返回', data.get('ignored_labels') == ['SPEAKER_99'])
    with app.app_context():
        names = json.loads(db.session.get(Meeting, m1).speaker_names)
        record('speaker_names 写回会议表', names == {'SPEAKER_00': '张三', 'SPEAKER_01': '李四'})
    detail = _js(client.get(f'/api/meetings/{m1}'))['data']
    record('会议详情包含说话人子表', [s['display_name'] for s in detail['speakers']] == ['张三', '李四'])

    j = _js(client.put(f'/api/meetings/{m1}', json={'attendance_count': 5}))
    record('会议可改实到人数', j['code'] == 200 and j['data']['attendance_count'] == 5)
    resp = client.put(f'/api/meetings/{m1}', json={'attendance_count': 5000})
    record('实到人数越界 400', resp.status_code == 400, str(resp.status_code))
    resp = client.put(f'/api/meetings/{m1}', json={'department_id': 9999})
    record('不存在的部门 400', resp.status_code == 400, str(resp.status_code))


def test_structured_items():
    print('\n[4] 结构化要点（决定 / 要求）全流程')
    _reset()
    dept, room = _seed_org()
    m1 = _new_meeting('要点测试', department_id=dept, room_id=room)
    with app.app_context():
        mt = db.session.get(Meeting, m1)
        mt.decisions = json.dumps([{'text': '决定采购新服务器', 'speaker': 'SPEAKER_00',
                                     'time': 65.0, 'evidence': '决定采购新服务器。',
                                     'source': 'qwen', 'human_edited': False}],
                                   ensure_ascii=False)
        mt.action_items = json.dumps([{'task': '整理需求清单', 'owner': '张三',
                                        'owner_source': 'explicit', 'deadline': '12月31日',
                                        'speaker': 'SPEAKER_01', 'time': 90.0,
                                        'evidence': '张三整理需求清单。'}],
                                      ensure_ascii=False)
        db.session.commit()

    j = _js(client.get(f'/api/meetings/{m1}/items'))
    items = j['data']
    record('首次查询自动同步要点子表', j['code'] == 200 and len(items) == 2, str(len(items)))
    action = next(i for i in items if i['item_type'] == 'action')
    decision = next(i for i in items if i['item_type'] == 'decision')
    record('要点字段完整（负责人 / 截止 / 来源 / 状态）',
           action['owner'] == '张三' and action['deadline'] == '12月31日'
           and action['source'] == 'qwen' and action['status'] == 'pending')
    record('决定内容与时间保留', decision['content'] == '决定采购新服务器'
           and abs((decision['evidence_time'] or 0) - 65.0) < 0.01, str(decision))

    j = _js(client.post(f'/api/meetings/{m1}/items', json={
        'item_type': 'action', 'content': '补充测试用例', 'owner': '李四',
        'deadline': '下周五', 'evidence': '李四补充测试用例。'}))
    record('新增人工要求', j['code'] == 200 and j['data'].get('owner') == '李四')
    with app.app_context():
        acts = json.loads(db.session.get(Meeting, m1).action_items)
        record('新增要点写回会议 JSON', len(acts) == 2 and acts[1].get('source') == 'manual'
               and acts[1].get('human_edited') is True)

    j = _js(client.get('/api/items?type=action&owner=李四'))
    record('要点全局查询（按负责人）', j.get('code') == 200 and len(j['data']) == 1
           and j['data'][0]['meeting_title'] == '要点测试', str(j)[:200])
    j = _js(client.get(f'/api/items?department_id={dept}'))
    record('要点全局查询（按部门关联会议）', len(j['data']) == 3, str(len(j['data'])))

    new_item_id = _js(client.get('/api/items?type=action&owner=李四'))['data'][0]['id']
    j = _js(client.put(f'/api/items/{new_item_id}', json={
        'content': '补充接口测试用例', 'owner': '王五', 'status': 'confirmed'}))
    record('编辑要点内容 / 负责人 / 确认', j['code'] == 200 and j['data']['content'] == '补充接口测试用例'
           and j['data']['owner'] == '王五' and j['data']['status'] == 'confirmed'
           and j['data']['source'] == 'manual')
    with app.app_context():
        mt = db.session.get(Meeting, m1)
        record('确认要点会写纪要确认时间', mt.minutes_confirmed_at is not None)
        record('编辑要点回写会议 JSON', json.loads(mt.action_items)[1]['task'] == '补充接口测试用例')

    j = _js(client.put(f'/api/meetings/{m1}', json={'minutes_confirmed': False}))
    j = _js(client.get(f'/api/meetings/{m1}/items'))
    record('取消纪要确认后要点状态回到 pending',
           j['code'] == 200 and all(i['status'] == 'pending' for i in j['data']))

    j = _js(client.delete(f'/api/items/{new_item_id}'))
    record('删除要点', j.get('code') == 200 and len(_js(client.get(f'/api/meetings/{m1}/items'))['data']) == 2)


def test_compliance_risks():
    print('\n[5] 合规风险明细子表')
    _reset()
    dept, room = _seed_org()
    m1 = _new_meeting('风险测试', department_id=dept)
    with app.app_context():
        db.session.add(ComplianceReport(
            meeting_id=m1, total_score=60.0, score_level='合格',
            detailed_scores=json.dumps({'semantic': 30}), missing_points='[]',
            risk_keywords=json.dumps(['保本保收益'], ensure_ascii=False),
            risk_time_markers=json.dumps([{
                'keyword': '保本保收益', 'category': '表述不当', 'start_time': 30.0,
                'end_time': 34.0, 'text': '这个产品保本保收益。', 'severity': 'high',
            }], ensure_ascii=False),
            point_time_markers='[]', matched_keywords='[]', suggestions='[]'))
        db.session.commit()

    j = _js(client.get(f'/api/meetings/{m1}/risks'))
    record('查询自动同步风险子表', j.get('code') == 200 and len(j['data']) == 1,
           str(j)[:200])
    risk = j['data'][0]
    record('风险字段完整（类别 / 时间 / 需复核）',
           risk['category'] == '表述不当' and risk['severity'] == 'high'
           and abs((risk['start_time'] or 0) - 30.0) < 0.01 and risk.get('advisory') in (False, 0))
    j = _js(client.get('/api/risks?keyword=保本&severity=high'))
    record('风险按关键词 / 严重程度筛选', j.get('code') == 200 and len(j['data']) == 1
           and j['data'][0]['meeting_title'] == '风险测试')
    j = _js(client.get(f'/api/risks?department_id={dept}&start_date=2026-12-01&end_date=2026-12-02'))
    record('风险按部门与日期筛选', j.get('code') == 200 and len(j['data']) == 1, str(j)[:200])


def test_settings():
    print('\n[6] 系统设置（保存周期 / 并发上限）')
    _reset()
    j = _js(client.get('/api/settings'))
    keys = {s['key'] for s in j['data']['settings']}
    record('读取设置含保留期与并发上限',
           j.get('code') == 200 and {'data_retention_days', 'analysis_max_concurrent'} <= keys,
           str(keys))
    j = _js(client.put('/api/settings', json={'settings': {
        'data_retention_days': 90, 'analysis_max_concurrent': 2}}))
    record('保存设置成功并刷新运行值',
           j.get('code') == 200 and app.config['DATA_RETENTION_DAYS'] == 90
           and app.config['ANALYSIS_MAX_CONCURRENT'] == 2,
           str(app.config.get('DATA_RETENTION_DAYS')))
    with app.app_context():
        record('设置写入 system_setting 表',
               db.session.get(SystemSetting, 'data_retention_days').value == '90'
               and db.session.get(SystemSetting, 'analysis_max_concurrent').value == '2')
        record('默认保留期读取系统设置', migrations.default_retention_days(0) == 90)
        from modules import data_retention
        summary = data_retention.prune_meetings(days=None, dry_run=True)
        record('保留期清理未传 days 时读系统设置', summary['days'] == 90, str(summary.get('days')))
    for bad in ({'data_retention_days': -1}, {'analysis_max_concurrent': 99},
                {'data_retention_days': 'abc'}):
        resp = client.put('/api/settings', json={'settings': bad})
        record(f'非法设置被拒绝 {bad}', resp.status_code == 400, str(resp.status_code))


def test_users_and_auth():
    print('\n[7] 用户 / 角色 / 登录鉴权')
    _reset()
    j = _js(client.post('/api/users', json={'username': 'admin', 'password': 'admin123',
                                             'role': 'admin', 'display_name': '管理员'}))
    record('创建管理员', j.get('code') == 200 and j['data']['role'] == 'admin', str(j)[:160])
    j2 = _js(client.post('/api/users', json={'username': 'mgr', 'password': 'mgr12345',
                                              'role': 'manager'}))
    j3 = _js(client.post('/api/users', json={'username': 'view', 'password': 'view1234',
                                              'role': 'viewer'}))
    record('创建 manager / viewer', j2.get('code') == 200 and j3.get('code') == 200)
    resp = client.post('/api/users', json={'username': 'admin', 'password': 'admin123', 'role': 'admin'})
    record('用户名重复 409', resp.status_code == 409, str(resp.status_code))
    resp = client.post('/api/users', json={'username': 'x', 'password': '123456', 'role': 'admin'})
    record('非法用户名 400', resp.status_code == 400, str(resp.status_code))
    resp = client.post('/api/users', json={'username': 'shortpwd', 'password': '123', 'role': 'viewer'})
    record('密码过短 400', resp.status_code == 400, str(resp.status_code))
    resp = client.post('/api/users', json={'username': 'badrole', 'password': '123456', 'role': 'root'})
    record('非法角色 400', resp.status_code == 400, str(resp.status_code))
    j = _js(client.get('/api/users?role=admin'))
    record('用户列表按角色筛选', j.get('code') == 200 and j.get('total') == 1, str(j.get('total')))

    # 打开登录开关
    app.config['AUTH_REQUIRED'] = True
    try:
        resp = client.get('/api/meetings')
        record('未登录访问受保护接口 401', resp.status_code == 401, str(resp.status_code))
        resp = client.get('/api/health')
        record('登录开启时健康检查仍公开', resp.status_code == 200 and _js(resp).get('status') == 'ok')

        resp = client.post('/api/auth/login', json={'username': 'admin', 'password': 'wrong'})
        record('密码错误 401', resp.status_code == 401, str(resp.status_code))

        def login(username, password):
            j = _js(client.post('/api/auth/login', json={'username': username, 'password': password}))
            return j.get('code'), (j.get('data') or {}).get('token'), j

        code, admin_token, j = login('admin', 'admin123')
        record('管理员登录成功返回令牌', code == 200 and bool(admin_token)
               and j['data']['user']['username'] == 'admin')
        admin_h = {'Authorization': f'Bearer {admin_token}'}
        record('登录后 /api/auth/me 返回当前用户',
               _js(client.get('/api/auth/me', headers=admin_h))['data']['user']['username'] == 'admin')

        code, mgr_token, _ = login('mgr', 'mgr12345')
        code2, view_token, _ = login('view', 'view1234')
        record('manager / viewer 登录成功', code == 200 and code2 == 200)
        mgr_h = {'Authorization': f'Bearer {mgr_token}'}
        view_h = {'Authorization': f'Bearer {view_token}'}

        j = _js(client.post('/api/departments', json={'name': '测试部门'}, headers=admin_h))
        record('admin 可写', j.get('code') == 200)
        resp = client.post('/api/departments', json={'name': '测试部门2'}, headers=view_h)
        record('viewer 写操作 403', resp.status_code == 403, str(resp.status_code))
        resp = client.get('/api/meetings', headers=view_h)
        record('viewer 可读会议列表', resp.status_code == 200)
        j = _js(client.post('/api/departments', json={'name': '测试部门2'}, headers=mgr_h))
        record('manager 可写业务数据', j.get('code') == 200)
        resp = client.post('/api/users', json={'username': 'mgrnew', 'password': 'abcdef',
                                               'role': 'viewer'}, headers=mgr_h)
        record('manager 不能管理用户（403）', resp.status_code == 403, str(resp.status_code))
        resp = client.get('/api/users', headers=mgr_h)
        record('manager 不能查看用户列表（403）', resp.status_code == 403, str(resp.status_code))

        # 登出使令牌失效
        j = _js(client.post('/api/auth/logout', headers=mgr_h))
        record('登出成功', j.get('code') == 200)
        resp = client.get('/api/meetings', headers=mgr_h)
        record('登出后令牌失效 401', resp.status_code == 401, str(resp.status_code))

        # 修改密码：旧密码失效，当前令牌保留
        j = _js(client.post('/api/auth/change-password', headers=view_h, json={
            'old_password': 'view1234', 'new_password': 'view5678'}))
        record('修改自己的密码', j.get('code') == 200 and j['data'].get('changed') is True)
        resp = client.post('/api/auth/login', json={'username': 'view', 'password': 'view1234'})
        record('旧密码不能再登录 401', resp.status_code == 401)
        code, view_token2, _ = login('view', 'view5678')
        record('新密码可登录', code == 200 and bool(view_token2))
        resp = client.get('/api/meetings', headers=view_h)
        record('改密后当前令牌仍有效', resp.status_code == 200)

        # 停用账号使令牌失效
        view_id = _js(client.get('/api/users?keyword=view', headers=admin_h))['data'][0]['id']
        j = _js(client.put(f'/api/users/{view_id}', json={'is_active': False}, headers=admin_h))
        record('管理员停用账号', j.get('code') == 200)
        resp = client.get('/api/meetings', headers={'Authorization': f'Bearer {view_token2}'})
        record('停用后令牌失效 401', resp.status_code == 401, str(resp.status_code))
        resp = client.post('/api/auth/login', json={'username': 'view', 'password': 'view5678'})
        record('停用账号不能登录 403', resp.status_code == 403, str(resp.status_code))

        # 管理员不能停用自己 / 不能删掉最后一个管理员
        admin_id = _js(client.get('/api/auth/me', headers=admin_h))['data']['user']['id']
        resp = client.put(f'/api/users/{admin_id}', json={'is_active': False}, headers=admin_h)
        record('不能停用当前登录账号 400', resp.status_code == 400, str(resp.status_code))
        resp = client.put(f'/api/users/{admin_id}', json={'role': 'manager'}, headers=admin_h)
        record('不能降级最后一名管理员 400', resp.status_code == 400, str(resp.status_code))
        resp = client.delete(f'/api/users/{admin_id}', headers=admin_h)
        record('不能删除当前账号 400', resp.status_code == 400, str(resp.status_code))
    finally:
        app.config['AUTH_REQUIRED'] = False


def test_jobs_audit_archive_and_cascade():
    print('\n[8] 任务流水 / 审计 / 周期报表存档 / 删除级联')
    _reset()
    dept, room = _seed_org()
    m1 = _new_meeting('流水测试', department_id=dept, room_id=room)
    with app.app_context():
        job_id = db_sync.create_analysis_job(m1, 'reanalyze')
        db_sync.set_job_status(m1, 'running', progress=30, message='识别中')
        db_sync.set_job_status(m1, 'done', progress=100, message='分析完成')
        job = db.session.get(AnalysisJob, job_id)
        record('任务流水状态更新', job.job_type == 'reanalyze' and job.status == 'done'
               and job.progress == 100 and job.started_at is not None and job.finished_at is not None)
    j = _js(client.get(f'/api/jobs?meeting_id={m1}'))
    record('任务流水接口查询', j.get('code') == 200 and len(j['data']) == 1
           and j['data'][0]['status'] == 'done' and j['data'][0]['meeting_title'] == '流水测试')

    with app.app_context():
        db_sync.archive_periodic_report('week', '2026-12-01~2026-12-07', '周报 2026-12-01~2026-12-07',
                                        {'total_meetings': 2}, '<html>v1</html>', created_by='admin')
        db_sync.archive_periodic_report('week', '2026-12-01~2026-12-07', '周报 2026-12-01~2026-12-07',
                                        {'total_meetings': 3}, '<html>v2</html>', created_by='admin')
    j = _js(client.get('/api/reports/periodic/saved?period=week'))
    record('周期报表按周期 upsert（不重复）', j.get('code') == 200 and len(j['data']) == 1
           and j['data'][0]['title'].startswith('周报'), str(j)[:200])
    rid = j['data'][0]['id']
    j = _js(client.get(f'/api/reports/periodic/saved/{rid}?with_html=1'))
    record('周期报表存档可取 HTML', j.get('code') == 200 and 'v2' in (j['data'].get('html') or '')
           and j['data']['stats'].get('total_meetings') == 3)
    j = _js(client.delete(f'/api/reports/periodic/saved/{rid}'))
    record('周期报表存档可删除', j.get('code') == 200
           and len(_js(client.get('/api/reports/periodic/saved?period=week'))['data']) == 0)

    j = _js(client.get('/api/audit-logs?action=create_department'))
    record('审计日志记录并可按动作筛选', j.get('code') == 200 and int(j.get('total') or 0) >= 1, str(j)[:200])
    with app.app_context():
        record('审计日志落库', AuditLog.query.count() > 0)

    # 删除会议级联清理子表
    with app.app_context():
        db.session.add(Transcription(meeting_id=m1, speaker='SPEAKER_00', text='测试。',
                                     start_time=0.0, end_time=2.0, confidence=1.0, language='zh'))
        mt = db.session.get(Meeting, m1)
        mt.decisions = json.dumps([{'text': '决定事项', 'time': 3.0, 'evidence': '决定事项。'}],
                                  ensure_ascii=False)
        mt.action_items = json.dumps([{'task': '行动事项', 'owner': '张三', 'deadline': '',
                                       'time': 5.0, 'evidence': '张三行动事项。'}],
                                     ensure_ascii=False)
        db.session.add(ComplianceReport(
            meeting_id=m1, total_score=70.0, score_level='合格', detailed_scores='{}',
            missing_points='[]', risk_keywords='[]',
            risk_time_markers=json.dumps([{'keyword': '风险词', 'category': '表述不当',
                                           'start_time': 3.0, 'end_time': 4.0,
                                           'text': '风险词', 'severity': 'high'}],
                                         ensure_ascii=False),
            point_time_markers='[]', matched_keywords='[]', suggestions='[]'))
        db.session.commit()
        db_sync.sync_meeting_children(mt, commit=True)
    record('同步后子表有数据',
           _js(client.get(f'/api/meetings/{m1}/speakers'))['data']['speakers'] != []
           and len(_js(client.get(f'/api/meetings/{m1}/items'))['data']) == 2
           and len(_js(client.get(f'/api/meetings/{m1}/risks'))['data']) == 1)
    j = _js(client.delete(f'/api/meetings/{m1}'))
    record('删除会议成功', j.get('code') == 200)
    with app.app_context():
        record('删除会议级联清理子表',
               Meeting.query.get(m1) is None
               and MeetingSpeaker.query.filter_by(meeting_id=m1).count() == 0
               and StructuredItem.query.filter_by(meeting_id=m1).count() == 0
               and ComplianceRisk.query.filter_by(meeting_id=m1).count() == 0
               and AnalysisJob.query.filter_by(meeting_id=m1).count() == 0)


def test_password_hash_and_token_storage():
    print('\n[9] 密码与会话安全')
    from modules.auth import hash_password, verify_password, create_session, revoke_token, validate_token
    _reset()
    hashed = hash_password('secret123')
    record('密码为加盐哈希而非明文', hashed != 'secret123' and hashed.startswith('pbkdf2_sha256$')
           and 'secret123' not in hashed)
    record('密码校验正确 / 错误', verify_password('secret123', hashed) is True
           and verify_password('wrong', hashed) is False)
    with app.app_context():
        user = AppUser(username='tok', password_hash=hashed, role='viewer', is_active=True)
        db.session.add(user)
        db.session.commit()
        token, session = create_session(user)
        record('会话只存令牌摘要', session.token_hash != token and len(session.token_hash) == 64)
        record('有效令牌可解析为用户', validate_token(token) is not None
               and validate_token(token).id == user.id)
        revoke_token(token)
        record('吊销后令牌失效', validate_token(token) is None)


def main():
    print('=' * 70)
    print('数据库后端 v2 测试')
    print('=' * 70)
    for func in (test_schema_and_migrations, test_org_and_meeting_filters,
                 test_speakers_and_attendance, test_structured_items, test_compliance_risks,
                 test_settings, test_users_and_auth, test_jobs_audit_archive_and_cascade,
                 test_password_hash_and_token_storage):
        try:
            func()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            record(func.__name__, False, f'异常: {exc}')
    shutil.rmtree(_TMP, ignore_errors=True)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print('\n' + '=' * 70)
    print(f'结果: {passed}/{len(RESULTS)} 通过')
    print('=' * 70)
    return 0 if passed == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
