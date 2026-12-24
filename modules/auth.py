"""
账号认证与角色权限（数据库后端 v2，2026-12-24）

定位：
- 需求文档要求"统一授权登录"。默认 `AUTH_REQUIRED=false`，老部署行为不变
  （所有接口开放）；把环境变量 AUTH_REQUIRED 设为 true 后，除
  /api/health、/api/auth/login 之外的全部 /api/* 接口都需要登录。
- 角色三层：viewer（只读）/ manager（可执行分析、编辑、删除等写操作）/
  admin（用户、设置、审计等系统管理）。
- 密码：PBKDF2-HMAC-SHA256（12 万轮 + 16 字节随机盐），库中不存明文；
  登录令牌只存 SHA-256 摘要，泄露数据库也拿不到可用令牌。
- 令牌传递：`Authorization: Bearer <token>`、`X-Auth-Token` 或 Cookie
  `voice_reco_token`（浏览器刷新页面用 Cookie 即可连续使用）。

用法（app.py）：
    from modules.auth import init_auth
    init_auth(app)
路由里做角色限制：
    from modules.auth import require_roles
    @app.route(...)
    @require_roles('admin')
    def ...
"""
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta
from functools import wraps

from flask import current_app, g, jsonify, request
from sqlalchemy import text

from database import db

ROLE_LEVEL = {'viewer': 1, 'manager': 2, 'admin': 3}
ROLE_LABELS = {'viewer': '只读', 'manager': '管理', 'admin': '管理员'}
ROLE_LABEL_MAP = ROLE_LABELS
_PBKDF2_ITERATIONS = 120000
TOKEN_COOKIE = 'voice_reco_token'

# 不需要登录也能访问的接口（白名单）
_PUBLIC_API = {'/api/health', '/api/auth/login'}

# 所有登录用户都可以调用的写接口（改自己密码、登出）
_SELF_SERVICE_WRITE = {'/api/auth/logout', '/api/auth/change-password'}


def auth_enabled():
    try:
        return bool(current_app.config.get('AUTH_REQUIRED', False))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 密码与令牌
# ---------------------------------------------------------------------------

def hash_password(password):
    """生成 PBKDF2-HMAC-SHA256 密码摘要：pbkdf2_sha256$轮数$盐$哈希。"""
    if not password:
        raise ValueError('密码不能为空')
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt,
                                 _PBKDF2_ITERATIONS)
    return f'pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt.hex()}${digest.hex()}'


def verify_password(password, stored):
    """校验密码（常量时间比较）；任何异常都按失败处理。"""
    try:
        if not stored or not password:
            return False
        algorithm, iterations, salt_hex, digest_hex = stored.split('$')
        if algorithm != 'pbkdf2_sha256':
            return False
        digest = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'),
                                     bytes.fromhex(salt_hex), int(iterations))
        return hmac.compare_digest(digest.hex(), digest_hex)
    except Exception:
        return False


def _hash_token(token):
    return hashlib.sha256((token or '').encode('utf-8')).hexdigest()


def extract_token():
    """从请求头 / Cookie 中取登录令牌。"""
    header = request.headers.get('Authorization', '')
    if header.lower().startswith('bearer '):
        token = header[7:].strip()
        if token:
            return token
    token = (request.headers.get('X-Auth-Token') or '').strip()
    if token:
        return token
    return (request.cookies.get(TOKEN_COOKIE) or '').strip() or None


def create_session(user, ttl_hours=None, ip='', user_agent=''):
    """为用户新建登录会话，返回明文 token（库里只存摘要）。"""
    from models import UserSession

    if ttl_hours is None:
        ttl_hours = float(current_app.config.get('AUTH_SESSION_HOURS', 12) or 12)
    token = secrets.token_urlsafe(32)
    session = UserSession(
        user_id=user.id,
        token_hash=_hash_token(token),
        expires_at=datetime.now() + timedelta(hours=float(ttl_hours)),
        ip=(ip or '')[:64],
        user_agent=(user_agent or '')[:255],
    )
    db.session.add(session)
    db.session.commit()
    return token, session


def validate_token(token):
    """校验 token 并返回用户；无效 / 过期 / 已吊销 / 用户停用一律返回 None。"""
    from models import AppUser, UserSession

    if not token:
        return None
    session = UserSession.query.filter_by(token_hash=_hash_token(token)).first()
    if session is None:
        return None
    now = datetime.now()
    if session.revoked_at is not None or session.expires_at <= now:
        return None
    user = db.session.get(AppUser, session.user_id)
    if user is None or not user.is_active:
        return None
    session.last_used_at = now
    db.session.commit()
    return user


def revoke_token(token):
    from models import UserSession

    if not token:
        return False
    session = UserSession.query.filter_by(token_hash=_hash_token(token)).first()
    if session is None or session.revoked_at is not None:
        return False
    session.revoked_at = datetime.now()
    db.session.commit()
    return True


def revoke_user_sessions(user_id, keep_token=None):
    """吊销某用户的全部会话（可保留当前这一个）。"""
    from models import UserSession

    now = datetime.now()
    query = UserSession.query.filter_by(user_id=user_id, revoked_at=None)
    keep_hash = _hash_token(keep_token) if keep_token else None
    count = 0
    for session in query.all():
        if keep_hash and session.token_hash == keep_hash:
            continue
        session.revoked_at = now
        count += 1
    db.session.commit()
    return count


def change_own_password(user, old_password, new_password):
    """用户自助修改密码；成功返回 None，失败返回错误提示文本。"""
    if user is None:
        return '请先登录'
    if not verify_password(old_password, user.password_hash):
        return '原密码不正确'
    if not new_password or len(new_password) < 6:
        return '新密码至少 6 位'
    if new_password == old_password:
        return '新密码不能与原密码相同'
    user.password_hash = hash_password(new_password)
    db.session.commit()
    return None


# ---------------------------------------------------------------------------
# 权限装饰器 / 全局拦截
# ---------------------------------------------------------------------------

def current_user():
    return getattr(g, 'current_user', None)


def require_roles(*roles):
    """
    要求当前登录用户属于给定角色（admin 默认拥有全部权限）。
    当 AUTH_REQUIRED=false（未启用登录）时不拦截，保持老部署兼容。
    """
    allowed = set(roles)

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if not auth_enabled():
                return func(*args, **kwargs)
            user = current_user()
            if user is None:
                return jsonify({'code': 401, 'message': '未登录，请先登录'}), 401
            if allowed and user.role not in allowed:
                return jsonify({
                    'code': 403,
                    'message': '当前账号角色（%s）无权执行该操作' % ROLE_LABELS.get(user.role, user.role),
                }), 403
            return func(*args, **kwargs)

        return wrapper

    return decorator


def init_auth(app):
    """注册全局登录 / 角色拦截。必须在 blueprint 注册前后均可（按请求生效）。"""

    @app.before_request
    def _auth_gate():
        g.current_user = None
        path = request.path or ''
        if not path.startswith('/api/'):
            return None
        # 数据库还没迁移好的极端情况：不让鉴权把健康检查拖死
        token = extract_token()
        user = None
        if token:
            try:
                user = validate_token(token)
            except Exception as exc:
                try:
                    db.session.rollback()
                except Exception:
                    pass
                print(f'[认证] 校验登录状态失败: {exc}')
        g.current_user = user

        if not auth_enabled():
            return None
        if request.method == 'OPTIONS':
            return None
        if path in _PUBLIC_API:
            return None
        if user is None:
            return jsonify({'code': 401, 'message': '未登录或登录已过期，请先登录'}), 401
        if request.method in ('POST', 'PUT', 'PATCH', 'DELETE') and path not in _SELF_SERVICE_WRITE:
            if ROLE_LEVEL.get(user.role, 0) < ROLE_LEVEL['manager']:
                return jsonify({
                    'code': 403,
                    'message': '当前账号为只读角色（viewer），无权限执行写操作',
                }), 403
        return None

    # 给业务模块（如 app.py 写接口）一个便捷引用
    app.extensions['voice_reco_auth'] = {
        'hash_password': hash_password,
        'verify_password': verify_password,
        'require_roles': require_roles,
    }
    return app
