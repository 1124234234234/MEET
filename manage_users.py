# -*- coding: utf-8 -*-
"""
用户管理命令行工具（数据库后端 v2）。

用途：
  - 开启 AUTH_REQUIRED=true 之前，先在本机初始化管理员账号（网页/接口没有默认账号）；
  - 忘记密码时由管理员在服务器上重置；
  - 查看已有用户。

用法：
  python manage_users.py create-admin admin 你的密码 [--display-name 管理员] [--dept 技术部]
  python manage_users.py reset-password admin 新密码
  python manage_users.py list

说明：需要在项目根目录执行，使用与 app.py 相同的数据库（DATABASE_URL / data/meeting_analysis.db）。
"""
import argparse
import sys

from app import app
from database import db
from models import AppUser, Department
from modules.auth import hash_password, revoke_user_sessions


def _create_admin(args):
    username = args.username.strip()
    password = args.password
    if len(username) < 3:
        return 2
    if len(password) < 6:
        print('密码至少 6 位')
        return 2
    with app.app_context():
        existing = AppUser.query.filter_by(username=username).first()
        if existing is not None:
            print(f'用户名 {username} 已存在；如忘记密码请用 reset-password')
            return 1
        department_id = None
        if args.dept:
            dept = Department.query.filter_by(name=args.dept).first()
            if dept is None:
                print(f'部门不存在: {args.dept}')
                return 1
            department_id = dept.id
        user = AppUser(username=username, password_hash=hash_password(password),
                       display_name=(args.display_name or username).strip()[:128],
                       role='admin', is_active=True, department_id=department_id)
        db.session.add(user)
        db.session.commit()
        print(f'已创建管理员: {username} (id={user.id})')
        print('现在可设置环境变量 AUTH_REQUIRED=true 启动服务，并用该账号登录:')
        print('  POST /api/auth/login  {"username": "..."} {"password": "..."}')
        return 0


def _reset_password(args):
    with app.app_context():
        user = AppUser.query.filter_by(username=args.username.strip()).first()
        if user is None:
            print(f'用户不存在: {args.username}')
            return 1
        if len(args.password) < 6:
            print('密码至少 6 位')
            return 2
        user.password_hash = hash_password(args.password)
        db.session.commit()
        revoked = revoke_user_sessions(user.id)
        print(f'已重置 {user.username} 的密码，并吊销 {revoked} 个旧会话')
        return 0


def _list_users(_args):
    with app.app_context():
        users = AppUser.query.order_by(AppUser.id.asc()).all()
        if not users:
            print('（暂无用户）')
            return 0
        print(f'{"ID":>4}  {"用户名":<20} {"角色":<8} {"启用":<4} 显示名')
        for u in users:
            print(f'{u.id:>4}  {u.username:<20} {u.role:<8} {str(u.is_active):<4} {u.display_name or ""}')
        return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description='会议合规分析系统 - 用户管理')
    sub = parser.add_subparsers(dest='command', required=True)
    p1 = sub.add_parser('create-admin', help='创建管理员账号')
    p1.add_argument('username')
    p1.add_argument('password')
    p1.add_argument('--display-name', default='')
    p1.add_argument('--dept', default='')
    p1.set_defaults(func=_create_admin)
    p2 = sub.add_parser('reset-password', help='重置指定用户密码')
    p2.add_argument('username')
    p2.add_argument('password')
    p2.set_defaults(func=_reset_password)
    p3 = sub.add_parser('list', help='列出用户')
    p3.set_defaults(func=_list_users)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    with app.app_context():
        # 导入 app 时已经执行了建表与迁移；这里只要确认数据库可访问
        pass
    sys.exit(main())
