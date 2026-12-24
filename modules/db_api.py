"""
数据库后端 v2 接口（Blueprint）：组织 / 用户 / 参会人 / 结构化要点 /
风险明细 / 设置 / 审计 / 任务流水 / 周期报表存档（2026-12-24）

约定与现有接口一致：返回 {'code': 200, 'data': ...}；分页返回 total/page/page_size。
鉴权：由 modules.auth.init_auth 统一拦截（AUTH_REQUIRED=true 时才强制）；
管理类接口用 @require_roles('admin') 限定角色（未启用登录时不拦）。
"""
import json
import re
from datetime import datetime, timedelta

from flask import Blueprint, g, jsonify, request

from database import db
from models import (
    AnalysisJob, AppUser, AuditLog, ComplianceReport, ComplianceRisk, Department, Meeting,
    MeetingRoom, MeetingSpeaker, PeriodicReport, StructuredItem, SystemSetting,
    UserSession,
)
from modules import db_sync
from modules.auth import (
    ROLE_LABEL_MAP, ROLE_LEVEL, TOKEN_COOKIE, auth_enabled, change_own_password,
    create_session, current_user, extract_token, require_roles, revoke_token,
    revoke_user_sessions, validate_token, verify_password, hash_password,
)

db_bp = Blueprint('db_api', __name__)

_USERNAME_RE = re.compile(r'^[A-Za-z0-9_.\-]{3,32}$')
_ROLES = ('viewer', 'manager', 'admin')
_SETTINGS_KEYS = {'data_retention_days', 'analysis_max_concurrent'}


def _ok(data=None, **extra):
    payload = {'code': 200, 'data': data}
    payload.update(extra)
    return jsonify(payload)


def _err(message, code=400):
    return jsonify({'code': code, 'message': message}), code


def _json_body():
    return request.get_json(silent=True) or {}


def _page_args(default_size=20, max_size=100):
    page = max(1, request.args.get('page', 1, type=int) or 1)
    page_size = request.args.get('page_size', default_size, type=int) or default_size
    page_size = max(1, min(max_size, page_size))
    return page, page_size


def _paginate(query, page, page_size, serializer):
    total = query.count()
    rows = query.offset((page - 1) * page_size).limit(page_size).all()
    return {
        'data': [serializer(row) for row in rows],
        'total': total, 'page': page, 'page_size': page_size,
    }


def _parse_date(value):
    try:
        return datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None


# ===========================================================================
# 认证
# ===========================================================================

@db_bp.route('/api/auth/login', methods=['POST'])
def api_login():
    data = _json_body()
    username = (data.get('username') or request.form.get('username') or '').strip()
    password = data.get('password') or request.form.get('password') or ''
    if not username or not password:
        return _err('请输入用户名和密码', 400)
    user = AppUser.query.filter_by(username=username).first()
    if user is None or not verify_password(password, user.password_hash):
        return _err('用户名或密码错误', 401)
    if not user.is_active:
        return _err('账号已停用，请联系管理员', 403)
    token, session = create_session(user, ip=request.remote_addr or '',
                                    user_agent=request.headers.get('User-Agent', ''))
    user.last_login_at = datetime.now()
    db.session.commit()
    db_sync.record_audit('login', 'user', user.id, {'username': user.username}, user=user)
    response = jsonify({
        'code': 200,
        'data': {
            'token': token,
            'expires_at': session.expires_at.isoformat(),
            'user': user.to_dict(),
            'auth_required': auth_enabled(),
        },
    })
    response.set_cookie(TOKEN_COOKIE, token, httponly=True, samesite='Lax',
                        max_age=int(max(1, (session.expires_at - datetime.now()).total_seconds())))
    return response


@db_bp.route('/api/auth/logout', methods=['POST'])
def api_logout():
    token = extract_token()
    user = current_user()
    if token:
        revoke_token(token)
    if user is not None:
        db_sync.record_audit('logout', 'user', user.id, {'username': user.username}, user=user)
    response = jsonify({'code': 200, 'data': {'logged_out': True}})
    response.delete_cookie(TOKEN_COOKIE)
    return response


@db_bp.route('/api/auth/me', methods=['GET'])
def api_me():
    user = current_user()
    return _ok({
        'auth_required': auth_enabled(),
        'user': user.to_dict() if user is not None else None,
        'roles': [{'value': key, 'label': ROLE_LABEL_MAP.get(key, key)}
                  for key in _ROLES],
    })


@db_bp.route('/api/auth/change-password', methods=['POST'])
def api_change_password():
    user = current_user()
    if user is None:
        return _err('请先登录后再修改密码', 401)
    data = _json_body()
    error = change_own_password(user, data.get('old_password', ''),
                                data.get('new_password', ''))
    if error:
        return _err(error, 400)
    token = extract_token()
    # 改密后其它设备上的会话全部失效，仅保留当前这个
    revoked = revoke_user_sessions(user.id, keep_token=token)
    db_sync.record_audit('change_password', 'user', user.id, {'revoked_sessions': revoked})
    return _ok({'changed': True, 'revoked_sessions': revoked})


# ===========================================================================
# 用户管理（admin）
# ===========================================================================

@db_bp.route('/api/users', methods=['GET'])
@require_roles('admin')
def api_list_users():
    keyword = (request.args.get('keyword') or '').strip()
    role = (request.args.get('role') or '').strip()
    query = AppUser.query
    if keyword:
        like = f'%{keyword}%'
        query = query.filter(db.or_(AppUser.username.ilike(like),
                                    AppUser.display_name.ilike(like)))
    if role:
        query = query.filter(AppUser.role == role)
    query = query.order_by(AppUser.id.asc())
    page, page_size = _page_args()
    result = _paginate(query, page, page_size, lambda u: u.to_dict())
    return _ok(result['data'], total=result['total'], page=page, page_size=page_size)


@db_bp.route('/api/users', methods=['POST'])
@require_roles('admin')
def api_create_user():
    data = _json_body()
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''
    role = (data.get('role') or 'viewer').strip()
    if not _USERNAME_RE.match(username):
        return _err('用户名需为 3~32 位字母、数字、下划线、点或短横线', 400)
    if len(password) < 6:
        return _err('密码至少 6 位', 400)
    if role not in _ROLES:
        return _err('角色只能是 viewer / manager / admin', 400)
    if AppUser.query.filter_by(username=username).first() is not None:
        return _err('用户名已存在', 409)
    department_id = data.get('department_id')
    if department_id not in (None, ''):
        if db.session.get(Department, int(department_id)) is None:
            return _err('所属部门不存在', 400)
        department_id = int(department_id)
    else:
        department_id = None
    user = AppUser(
        username=username,
        display_name=(data.get('display_name') or username).strip()[:128],
        password_hash=hash_password(password),
        role=role, department_id=department_id,
        is_active=bool(data.get('is_active', True)),
    )
    db.session.add(user)
    db.session.commit()
    db_sync.record_audit('create_user', 'user', user.id,
                         {'username': username, 'role': role})
    return _ok(user.to_dict())


@db_bp.route('/api/users/<int:user_id>', methods=['PUT'])
@require_roles('admin')
def api_update_user(user_id):
    user = db.session.get(AppUser, user_id)
    if user is None:
        return _err('用户不存在', 404)
    data = _json_body()
    me = current_user()
    if 'display_name' in data:
        user.display_name = (data.get('display_name') or '').strip()[:128] or user.username
    if 'role' in data:
        if data['role'] not in _ROLES:
            return _err('角色只能是 viewer / manager / admin', 400)
        if user.role == 'admin' and data['role'] != 'admin':
            admins = AppUser.query.filter_by(role='admin', is_active=True).count()
            if admins <= 1:
                return _err('系统至少需要保留一名启用状态的管理员', 400)
        user.role = data['role']
    if 'department_id' in data:
        department_id = data.get('department_id')
        if department_id in (None, ''):
            user.department_id = None
        else:
            if db.session.get(Department, int(department_id)) is None:
                return _err('所属部门不存在', 400)
            user.department_id = int(department_id)
    if 'is_active' in data:
        active = bool(data['is_active'])
        if me is not None and me.id == user.id and not active:
            return _err('不能停用当前登录的账号', 400)
        if user.role == 'admin' and not active:
            admins = AppUser.query.filter_by(role='admin', is_active=True).count()
            if admins <= 1:
                return _err('系统至少需要保留一名启用状态的管理员', 400)
        user.is_active = active
    password_changed = False
    if data.get('password'):
        if len(data['password']) < 6:
            return _err('密码至少 6 位', 400)
        user.password_hash = hash_password(data['password'])
        password_changed = True
    db.session.commit()
    if password_changed or not user.is_active:
        revoke_user_sessions(user.id)
    db_sync.record_audit('update_user', 'user', user.id,
                         {k: data[k] for k in ('role', 'is_active', 'department_id') if k in data})
    return _ok(user.to_dict())


@db_bp.route('/api/users/<int:user_id>', methods=['DELETE'])
@require_roles('admin')
def api_delete_user(user_id):
    user = db.session.get(AppUser, user_id)
    if user is None:
        return _err('用户不存在', 404)
    me = current_user()
    if me is not None and me.id == user.id:
        return _err('不能删除当前登录的账号', 400)
    if user.role == 'admin':
        admins = AppUser.query.filter_by(role='admin', is_active=True).count()
        if admins <= 1:
            return _err('系统至少需要保留一名启用状态的管理员', 400)
    UserSession.query.filter_by(user_id=user.id).delete(synchronize_session=False)
    db.session.delete(user)
    db.session.commit()
    db_sync.record_audit('delete_user', 'user', user_id, {'username': user.username})
    return _ok({'deleted': True})


# ===========================================================================
# 部门 / 会议室
# ===========================================================================

@db_bp.route('/api/departments', methods=['GET'])
def api_list_departments():
    keyword = (request.args.get('keyword') or '').strip()
    query = Department.query
    if keyword:
        query = query.filter(Department.name.ilike(f'%{keyword}%'))
    if request.args.get('active_only') in ('1', 'true', 'True'):
        query = query.filter(Department.is_active.is_(True))
    query = query.order_by(Department.id.asc())
    page, page_size = _page_args(default_size=50)
    result = _paginate(query, page, page_size, lambda d: d.to_dict())
    meeting_counts = dict(db.session.query(
        Meeting.department_id, db.func.count(Meeting.id)
    ).filter(Meeting.department_id.isnot(None)).group_by(Meeting.department_id).all())
    for item in result['data']:
        item['meeting_count'] = int(meeting_counts.get(item['id'], 0))
    return _ok(result['data'], total=result['total'], page=page, page_size=page_size)


@db_bp.route('/api/departments', methods=['POST'])
def api_create_department():
    data = _json_body()
    name = (data.get('name') or '').strip()
    if not name:
        return _err('部门名称不能为空', 400)
    if len(name) > 128:
        return _err('部门名称不能超过 128 字', 400)
    if Department.query.filter_by(name=name).first() is not None:
        return _err('部门名称已存在', 409)
    department = Department(
        name=name,
        code=(data.get('code') or '').strip()[:64] or None,
        description=(data.get('description') or '').strip()[:255] or None,
    )
    db.session.add(department)
    db.session.commit()
    db_sync.record_audit('create_department', 'department', department.id, {'name': name})
    return _ok(department.to_dict())


@db_bp.route('/api/departments/<int:department_id>', methods=['PUT'])
def api_update_department(department_id):
    department = db.session.get(Department, department_id)
    if department is None:
        return _err('部门不存在', 404)
    data = _json_body()
    if 'name' in data:
        name = (data.get('name') or '').strip()
        if not name:
            return _err('部门名称不能为空', 400)
        other = Department.query.filter(Department.name == name,
                                        Department.id != department_id).first()
        if other is not None:
            return _err('部门名称已存在', 409)
        department.name = name
    if 'code' in data:
        department.code = (data.get('code') or '').strip()[:64] or None
    if 'description' in data:
        department.description = (data.get('description') or '').strip()[:255] or None
    if 'is_active' in data:
        department.is_active = bool(data['is_active'])
    db.session.commit()
    db_sync.record_audit('update_department', 'department', department.id, data)
    return _ok(department.to_dict())


@db_bp.route('/api/departments/<int:department_id>', methods=['DELETE'])
@require_roles('admin')
def api_delete_department(department_id):
    department = db.session.get(Department, department_id)
    if department is None:
        return _err('部门不存在', 404)
    if Meeting.query.filter_by(department_id=department_id).first() is not None:
        return _err('该部门下还有会议记录，请先把会议改到其它部门或删除会议', 409)
    if AppUser.query.filter_by(department_id=department_id).first() is not None:
        return _err('该部门下还有用户，请先调整用户所属部门', 409)
    db.session.delete(department)
    db.session.commit()
    db_sync.record_audit('delete_department', 'department', department_id,
                         {'name': department.name})
    return _ok({'deleted': True})


@db_bp.route('/api/rooms', methods=['GET'])
def api_list_rooms():
    keyword = (request.args.get('keyword') or '').strip()
    query = MeetingRoom.query
    if keyword:
        query = query.filter(MeetingRoom.name.ilike(f'%{keyword}%'))
    query = query.order_by(MeetingRoom.id.asc())
    page, page_size = _page_args(default_size=50)
    result = _paginate(query, page, page_size, lambda r: r.to_dict())
    meeting_counts = dict(db.session.query(
        Meeting.room_id, db.func.count(Meeting.id)
    ).filter(Meeting.room_id.isnot(None)).group_by(Meeting.room_id).all())
    for item in result['data']:
        item['meeting_count'] = int(meeting_counts.get(item['id'], 0))
    return _ok(result['data'], total=result['total'], page=page, page_size=page_size)


@db_bp.route('/api/rooms', methods=['POST'])
def api_create_room():
    data = _json_body()
    name = (data.get('name') or '').strip()
    if not name:
        return _err('会议室名称不能为空', 400)
    if MeetingRoom.query.filter_by(name=name).first() is not None:
        return _err('会议室名称已存在', 409)
    capacity = data.get('capacity')
    if capacity not in (None, ''):
        try:
            capacity = max(0, int(capacity))
        except (TypeError, ValueError):
            return _err('容纳人数必须是数字', 400)
    else:
        capacity = None
    room = MeetingRoom(
        name=name[:128],
        location=(data.get('location') or '').strip()[:255] or None,
        capacity=capacity,
        description=(data.get('description') or '').strip()[:255] or None,
    )
    db.session.add(room)
    db.session.commit()
    db_sync.record_audit('create_room', 'room', room.id, {'name': name})
    return _ok(room.to_dict())


@db_bp.route('/api/rooms/<int:room_id>', methods=['PUT'])
def api_update_room(room_id):
    room = db.session.get(MeetingRoom, room_id)
    if room is None:
        return _err('会议室不存在', 404)
    data = _json_body()
    if 'name' in data:
        name = (data.get('name') or '').strip()
        if not name:
            return _err('会议室名称不能为空', 400)
        other = MeetingRoom.query.filter(MeetingRoom.name == name,
                                         MeetingRoom.id != room_id).first()
        if other is not None:
            return _err('会议室名称已存在', 409)
        room.name = name[:128]
    if 'location' in data:
        room.location = (data.get('location') or '').strip()[:255] or None
    if 'capacity' in data:
        capacity = data.get('capacity')
        if capacity in (None, ''):
            room.capacity = None
        else:
            try:
                room.capacity = max(0, int(capacity))
            except (TypeError, ValueError):
                return _err('容纳人数必须是数字', 400)
    if 'description' in data:
        room.description = (data.get('description') or '').strip()[:255] or None
    if 'is_active' in data:
        room.is_active = bool(data['is_active'])
    db.session.commit()
    db_sync.record_audit('update_room', 'room', room.id, data)
    return _ok(room.to_dict())


@db_bp.route('/api/rooms/<int:room_id>', methods=['DELETE'])
@require_roles('admin')
def api_delete_room(room_id):
    room = db.session.get(MeetingRoom, room_id)
    if room is None:
        return _err('会议室不存在', 404)
    if Meeting.query.filter_by(room_id=room_id).first() is not None:
        return _err('该会议室下还有会议记录，请先调整会议所属会议室', 409)
    db.session.delete(room)
    db.session.commit()
    db_sync.record_audit('delete_room', 'room', room_id, {'name': room.name})
    return _ok({'deleted': True})


# ===========================================================================
# 会议说话人（参会人）
# ===========================================================================

def _sync_speakers_if_empty(meeting):
    count = MeetingSpeaker.query.filter_by(meeting_id=meeting.id).count()
    if count == 0:
        from models import Transcription
        if Transcription.query.filter_by(meeting_id=meeting.id).first() is not None:
            db_sync.sync_meeting_speakers(meeting, commit=True)


@db_bp.route('/api/meetings/<int:meeting_id>/speakers', methods=['GET'])
def api_get_speakers(meeting_id):
    meeting = db.session.get(Meeting, meeting_id)
    if meeting is None:
        return _err('会议不存在', 404)
    _sync_speakers_if_empty(meeting)
    speakers = (MeetingSpeaker.query.filter_by(meeting_id=meeting_id)
                .order_by(MeetingSpeaker.first_start.asc().nulls_last()).all())
    return _ok({
        'meeting_id': meeting_id,
        'participant_count': meeting.participant_count,
        'attendance_count': meeting.attendance_count,
        'speakers': [s.to_dict() for s in speakers],
    })


@db_bp.route('/api/meetings/<int:meeting_id>/speakers', methods=['PUT'])
def api_update_speakers(meeting_id):
    meeting = db.session.get(Meeting, meeting_id)
    if meeting is None:
        return _err('会议不存在', 404)
    data = _json_body()
    speakers = data.get('speakers')
    if not isinstance(speakers, list) or not speakers:
        return _err('请提交 speakers 列表（含 label 与 display_name / is_present）', 400)
    _sync_speakers_if_empty(meeting)
    rows = {s.label: s for s in MeetingSpeaker.query.filter_by(meeting_id=meeting_id).all()}
    names = {}
    try:
        names = json.loads(meeting.speaker_names) if meeting.speaker_names else {}
        if not isinstance(names, dict):
            names = {}
    except (ValueError, TypeError):
        names = {}
    present_flags = []
    unknown = []
    for entry in speakers:
        if not isinstance(entry, dict):
            continue
        label = str(entry.get('label') or '').strip()
        if not label:
            continue
        row = rows.get(label)
        if row is None:
            unknown.append(label)
            continue
        if 'display_name' in entry:
            custom = str(entry.get('display_name') or '').strip()[:30]
            row.display_name = custom
            if custom:
                names[label] = custom
            else:
                names.pop(label, None)
        if 'is_present' in entry:
            row.is_present = bool(entry.get('is_present'))
        present_flags.append(row.is_present)
    meeting.speaker_names = json.dumps(names, ensure_ascii=False) if names else None
    if present_flags:
        meeting.attendance_count = sum(1 for flag in present_flags if flag)
    db.session.commit()
    db_sync.record_audit('update_speakers', 'meeting', meeting_id,
                         {'labels': [str(x.get('label')) for x in speakers if isinstance(x, dict)]})
    fresh = (MeetingSpeaker.query.filter_by(meeting_id=meeting_id)
             .order_by(MeetingSpeaker.first_start.asc().nulls_last()).all())
    return _ok({
        'meeting_id': meeting_id,
        'participant_count': meeting.participant_count,
        'attendance_count': meeting.attendance_count,
        'speakers': [s.to_dict() for s in fresh],
        'ignored_labels': unknown,
    })


# ===========================================================================
# 结构化要点（决定 / 要求）
# ===========================================================================

def _item_json_lists(meeting):
    try:
        decisions = json.loads(meeting.decisions) if meeting.decisions else []
        if not isinstance(decisions, list):
            decisions = []
    except (ValueError, TypeError):
        decisions = []
    try:
        actions = json.loads(meeting.action_items) if meeting.action_items else []
        if not isinstance(actions, list):
            actions = []
    except (ValueError, TypeError):
        actions = []
    return decisions, actions


def _save_item_lists(meeting, decisions, actions):
    meeting.decisions = json.dumps(decisions, ensure_ascii=False)
    meeting.action_items = json.dumps(actions, ensure_ascii=False)


@db_bp.route('/api/meetings/<int:meeting_id>/items', methods=['GET'])
def api_get_meeting_items(meeting_id):
    meeting = db.session.get(Meeting, meeting_id)
    if meeting is None:
        return _err('会议不存在', 404)
    if StructuredItem.query.filter_by(meeting_id=meeting_id).count() == 0:
        decisions, actions = _item_json_lists(meeting)
        if decisions or actions:
            db_sync.sync_meeting_items(meeting, commit=True)
    item_type = (request.args.get('type') or '').strip()
    query = StructuredItem.query.filter_by(meeting_id=meeting_id)
    if item_type:
        query = query.filter(StructuredItem.item_type == item_type)
    rows = query.order_by(StructuredItem.item_type.asc(),
                          StructuredItem.sort_order.asc()).all()
    return _ok([row.to_dict() for row in rows], meeting_id=meeting_id)


@db_bp.route('/api/items', methods=['GET'])
def api_list_items():
    query = db.session.query(StructuredItem, Meeting.title).join(
        Meeting, StructuredItem.meeting_id == Meeting.id)
    item_type = (request.args.get('type') or '').strip()
    owner = (request.args.get('owner') or '').strip()
    status = (request.args.get('status') or '').strip()
    source = (request.args.get('source') or '').strip()
    meeting_id = request.args.get('meeting_id', type=int)
    department_id = request.args.get('department_id', type=int)
    if item_type:
        query = query.filter(StructuredItem.item_type == item_type)
    if owner:
        query = query.filter(StructuredItem.owner.ilike(f'%{owner}%'))
    if status:
        query = query.filter(StructuredItem.status == status)
    if source:
        query = query.filter(StructuredItem.source == source)
    if meeting_id:
        query = query.filter(StructuredItem.meeting_id == meeting_id)
    if department_id:
        query = query.filter(Meeting.department_id == department_id)
    start_date = _parse_date(request.args.get('start_date') or '')
    end_date = _parse_date(request.args.get('end_date') or '')
    if start_date:
        query = query.filter(Meeting.date >= start_date)
    if end_date:
        query = query.filter(Meeting.date < end_date + timedelta(days=1))
    query = query.order_by(StructuredItem.meeting_id.desc(),
                           StructuredItem.sort_order.asc())
    page, page_size = _page_args()
    total = query.count()
    rows = query.offset((page - 1) * page_size).limit(page_size).all()
    data = []
    for item, meeting_title in rows:
        payload = item.to_dict()
        payload['meeting_title'] = meeting_title
        data.append(payload)
    return _ok(data, total=total, page=page, page_size=page_size)


@db_bp.route('/api/meetings/<int:meeting_id>/items', methods=['POST'])
def api_create_item(meeting_id):
    meeting = db.session.get(Meeting, meeting_id)
    if meeting is None:
        return _err('会议不存在', 404)
    data = _json_body()
    item_type = (data.get('item_type') or '').strip()
    content = (data.get('content') or '').strip()
    if item_type not in ('action', 'decision'):
        return _err('item_type 只能是 action（要求/待办）或 decision（决定）', 400)
    if not content:
        return _err('内容不能为空', 400)
    decisions, actions = _item_json_lists(meeting)
    target = actions if item_type == 'action' else decisions
    entry = {
        'task' if item_type == 'action' else 'text': content,
        'speaker': (data.get('speaker') or '').strip()[:50],
        'time': data.get('time'),
        'evidence': (data.get('evidence') or '').strip(),
        'human_edited': True,
        'source': 'manual',
    }
    if item_type == 'action':
        entry['owner'] = (data.get('owner') or '').strip()[:128]
        entry['owner_source'] = 'explicit' if entry['owner'] else ''
        entry['deadline'] = (data.get('deadline') or '').strip()[:60]
    target.append(entry)
    _save_item_lists(meeting, decisions, actions)
    db.session.commit()
    db_sync.sync_meeting_items(meeting, commit=True)
    row = (StructuredItem.query.filter_by(meeting_id=meeting_id, item_type=item_type)
           .order_by(StructuredItem.sort_order.desc()).first())
    db_sync.record_audit('create_item', 'meeting', meeting_id,
                         {'item_type': item_type, 'content': content[:200]})
    return _ok(row.to_dict() if row else entry)


@db_bp.route('/api/items/<int:item_id>', methods=['PUT'])
def api_update_item(item_id):
    row = db.session.get(StructuredItem, item_id)
    if row is None:
        return _err('要点不存在', 404)
    meeting = db.session.get(Meeting, row.meeting_id)
    if meeting is None:
        return _err('会议不存在', 404)
    data = _json_body()
    decisions, actions = _item_json_lists(meeting)
    target = actions if row.item_type == 'action' else decisions
    index = int(row.sort_order or 0)
    if index >= len(target) or not isinstance(target[index], dict):
        return _err('要点与会议原文不一致，请刷新后重试', 409)
    entry = target[index]
    if 'content' in data:
        content = (data.get('content') or '').strip()
        if not content:
            return _err('内容不能为空', 400)
        row.content = content
        entry['task' if row.item_type == 'action' else 'text'] = content
        entry['human_edited'] = True
        entry['source'] = 'manual'
        row.source = 'manual'
    if row.item_type == 'action':
        if 'owner' in data:
            row.owner = (data.get('owner') or '').strip()[:128]
            entry['owner'] = row.owner
            entry['owner_source'] = 'explicit' if row.owner else ''
            row.owner_source = entry['owner_source']
        if 'deadline' in data:
            row.deadline = (data.get('deadline') or '').strip()[:60]
            entry['deadline'] = row.deadline
    if 'status' in data:
        status = str(data.get('status') or '').strip()
        if status not in ('pending', 'confirmed'):
            return _err('status 只能是 pending 或 confirmed', 400)
        row.status = status
        if status == 'confirmed' and meeting.minutes_confirmed_at is None:
            meeting.minutes_confirmed_at = datetime.now()
    _save_item_lists(meeting, decisions, actions)
    db.session.commit()
    db_sync.record_audit('update_item', 'item', row.id, data)
    return _ok(row.to_dict())


@db_bp.route('/api/items/<int:item_id>', methods=['DELETE'])
def api_delete_item(item_id):
    row = db.session.get(StructuredItem, item_id)
    if row is None:
        return _err('要点不存在', 404)
    meeting = db.session.get(Meeting, row.meeting_id)
    if meeting is None:
        return _err('会议不存在', 404)
    decisions, actions = _item_json_lists(meeting)
    target = actions if row.item_type == 'action' else decisions
    index = int(row.sort_order or 0)
    if 0 <= index < len(target):
        target.pop(index)
    _save_item_lists(meeting, decisions, actions)
    deleted_content = (row.content or '')[:200]
    db.session.commit()
    db_sync.sync_meeting_items(meeting, commit=True)
    db_sync.record_audit('delete_item', 'item', item_id,
                         {'meeting_id': meeting.id, 'content': deleted_content})
    return _ok({'deleted': True})


# ===========================================================================
# 合规风险明细
# ===========================================================================

@db_bp.route('/api/meetings/<int:meeting_id>/risks', methods=['GET'])
def api_get_meeting_risks(meeting_id):
    meeting = db.session.get(Meeting, meeting_id)
    if meeting is None:
        return _err('会议不存在', 404)
    if ComplianceRisk.query.filter_by(meeting_id=meeting_id).count() == 0:
        report = ComplianceReport.query.filter_by(meeting_id=meeting_id).first()
        if report is not None and report.risk_time_markers:
            db_sync.sync_compliance_risks(meeting, report, commit=True)
    rows = (ComplianceRisk.query.filter_by(meeting_id=meeting_id)
            .order_by(ComplianceRisk.start_time.asc().nulls_last(),
                      ComplianceRisk.id.asc()).all())
    return _ok([row.to_dict() for row in rows], meeting_id=meeting_id)


@db_bp.route('/api/risks', methods=['GET'])
def api_list_risks():
    query = db.session.query(ComplianceRisk, Meeting.title).join(
        Meeting, ComplianceRisk.meeting_id == Meeting.id)
    category = (request.args.get('category') or '').strip()
    keyword = (request.args.get('keyword') or '').strip()
    severity = (request.args.get('severity') or '').strip()
    meeting_id = request.args.get('meeting_id', type=int)
    department_id = request.args.get('department_id', type=int)
    advisory = (request.args.get('advisory') or '').strip().lower()
    if category:
        query = query.filter(ComplianceRisk.category.ilike(f'%{category}%'))
    if keyword:
        query = query.filter(ComplianceRisk.keyword.ilike(f'%{keyword}%'))
    if severity:
        query = query.filter(ComplianceRisk.severity == severity)
    if meeting_id:
        query = query.filter(ComplianceRisk.meeting_id == meeting_id)
    if department_id:
        query = query.filter(Meeting.department_id == department_id)
    if advisory in ('1', 'true', 'yes', 'on'):
        query = query.filter(ComplianceRisk.advisory.is_(True))
    elif advisory in ('0', 'false', 'no', 'off'):
        query = query.filter(ComplianceRisk.advisory.is_(False))
    start_date = _parse_date(request.args.get('start_date') or '')
    end_date = _parse_date(request.args.get('end_date') or '')
    if start_date:
        query = query.filter(Meeting.date >= start_date)
    if end_date:
        query = query.filter(Meeting.date < end_date + timedelta(days=1))
    query = query.order_by(ComplianceRisk.id.desc())
    page, page_size = _page_args()
    total = query.count()
    rows = query.offset((page - 1) * page_size).limit(page_size).all()
    data = []
    for row, meeting_title in rows:
        payload = row.to_dict()
        payload['meeting_title'] = meeting_title
        data.append(payload)
    return _ok(data, total=total, page=page, page_size=page_size)


# ===========================================================================
# 系统设置
# ===========================================================================

@db_bp.route('/api/settings', methods=['GET'])
def api_get_settings():
    rows = SystemSetting.query.order_by(SystemSetting.key.asc()).all()
    data = [row.to_dict() for row in rows]
    values = {}
    try:
        from flask import current_app
        from modules.migrations import default_retention_days
        values['data_retention_days'] = default_retention_days(
            current_app.config.get('DATA_RETENTION_DAYS', 0))
        values['analysis_max_concurrent'] = int(
            current_app.config.get('ANALYSIS_MAX_CONCURRENT', 1) or 1)
    except Exception:
        pass
    return _ok({'settings': data, 'effective': values})


@db_bp.route('/api/settings', methods=['PUT'])
@require_roles('admin')
def api_update_settings():
    data = _json_body()
    incoming = data.get('settings') if isinstance(data.get('settings'), dict) else data
    if not isinstance(incoming, dict) or not incoming:
        return _err('请提交要修改的设置项', 400)
    unknown = [key for key in incoming if key not in _SETTINGS_KEYS]
    if unknown:
        return _err(f'不支持的设置项: {", ".join(unknown)}', 400)
    changed = {}
    for key, raw in incoming.items():
        if key == 'data_retention_days':
            try:
                value = int(raw)
            except (TypeError, ValueError):
                return _err('数据保存天数必须是整数', 400)
            if value < 0 or value > 3650:
                return _err('数据保存天数范围 0~3650（0 表示不清理）', 400)
            row = db.session.get(SystemSetting, key)
            if row is None:
                row = SystemSetting(key=key, description='会议数据保存天数，0 表示不自动清理')
                db.session.add(row)
            row.value = str(value)
            changed[key] = value
            try:
                from flask import current_app
                current_app.config['DATA_RETENTION_DAYS'] = value
            except Exception:
                pass
        elif key == 'analysis_max_concurrent':
            try:
                value = int(raw)
            except (TypeError, ValueError):
                return _err('并发上限必须是整数', 400)
            if value < 1 or value > 16:
                return _err('并发上限范围 1~16（需重启生效）', 400)
            row = db.session.get(SystemSetting, key)
            if row is None:
                row = SystemSetting(key=key, description='整场分析并发上限（需重启生效）')
                db.session.add(row)
            row.value = str(value)
            changed[key] = value
            try:
                from flask import current_app
                # 运行值立即可见；后台分析队列在下次启动时按该值初始化
                current_app.config['ANALYSIS_MAX_CONCURRENT'] = value
            except Exception:
                pass
    db.session.commit()
    db_sync.record_audit('update_settings', 'settings', '', changed)
    return _ok({'changed': changed})


# ===========================================================================
# 审计日志 / 任务流水
# ===========================================================================

@db_bp.route('/api/audit-logs', methods=['GET'])
@require_roles('admin')
def api_list_audit_logs():
    query = AuditLog.query
    action = (request.args.get('action') or '').strip()
    username = (request.args.get('username') or '').strip()
    target_type = (request.args.get('target_type') or '').strip()
    if action:
        query = query.filter(AuditLog.action == action)
    if username:
        query = query.filter(AuditLog.username.ilike(f'%{username}%'))
    if target_type:
        query = query.filter(AuditLog.target_type == target_type)
    start_date = _parse_date(request.args.get('start_date') or '')
    end_date = _parse_date(request.args.get('end_date') or '')
    if start_date:
        query = query.filter(AuditLog.created_at >= start_date)
    if end_date:
        query = query.filter(AuditLog.created_at < end_date + timedelta(days=1))
    query = query.order_by(AuditLog.id.desc())
    page, page_size = _page_args(default_size=30)
    result = _paginate(query, page, page_size, lambda row: row.to_dict())
    return _ok(result['data'], total=result['total'], page=page, page_size=page_size)


@db_bp.route('/api/jobs', methods=['GET'])
def api_list_jobs():
    query = db.session.query(AnalysisJob, Meeting.title).outerjoin(
        Meeting, AnalysisJob.meeting_id == Meeting.id)
    status = (request.args.get('status') or '').strip()
    meeting_id = request.args.get('meeting_id', type=int)
    if status:
        query = query.filter(AnalysisJob.status == status)
    if meeting_id:
        query = query.filter(AnalysisJob.meeting_id == meeting_id)
    query = query.order_by(AnalysisJob.id.desc())
    page, page_size = _page_args()
    total = query.count()
    rows = query.offset((page - 1) * page_size).limit(page_size).all()
    data = []
    for job, meeting_title in rows:
        payload = job.to_dict()
        payload['meeting_title'] = meeting_title or ''
        data.append(payload)
    return _ok(data, total=total, page=page, page_size=page_size)


# ===========================================================================
# 周期报表存档
# ===========================================================================

@db_bp.route('/api/reports/periodic/saved', methods=['GET'])
def api_list_periodic_reports():
    query = PeriodicReport.query
    period_type = (request.args.get('period') or '').strip()
    if period_type:
        query = query.filter_by(period_type=period_type)
    query = query.order_by(PeriodicReport.updated_at.desc(), PeriodicReport.id.desc())
    page, page_size = _page_args()
    result = _paginate(query, page, page_size, lambda row: row.to_dict())
    return _ok(result['data'], total=result['total'], page=page, page_size=page_size)


@db_bp.route('/api/reports/periodic/saved/<int:report_id>', methods=['GET'])
def api_get_periodic_report(report_id):
    report = db.session.get(PeriodicReport, report_id)
    if report is None:
        return _err('报表存档不存在', 404)
    return _ok(report.to_dict(with_html=True))


@db_bp.route('/api/reports/periodic/saved/<int:report_id>', methods=['DELETE'])
def api_delete_periodic_report(report_id):
    report = db.session.get(PeriodicReport, report_id)
    if report is None:
        return _err('报表存档不存在', 404)
    db.session.delete(report)
    db.session.commit()
    db_sync.record_audit('delete_periodic_report', 'periodic_report', report_id,
                         {'period_type': report.period_type, 'period_label': report.period_label})
    return _ok({'deleted': True})
