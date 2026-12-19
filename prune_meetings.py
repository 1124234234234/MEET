# -*- coding: utf-8 -*-
"""
会议数据保存周期清理脚本（数据管理需求「数据保存周期可自定义」）。

用法：
    python prune_meetings.py --days 90            # 删除 90 天以前的会议记录与文件
    python prune_meetings.py --dry-run            # 只统计会清理多少，不删除
    python prune_meetings.py --list               # 列出过期会议（不删除）

说明：
    - 清理范围：过期会议的纪要目录（records/）、上传与预处理音频（uploads/）、
      数据库里的会议/转写/合规报告记录；
    - 只删除 records 与 uploads 目录内的路径，其它路径会被跳过并记录；
    - 天数缺省读环境变量 DATA_RETENTION_DAYS（0/负数 = 永久保存，不清理）。
"""
import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)


def main():
    parser = argparse.ArgumentParser(description='按保存周期清理过期会议数据')
    parser.add_argument('--days', type=int, default=None,
                        help='保存天数；缺省读 DATA_RETENTION_DAYS（0=永久）')
    parser.add_argument('--dry-run', action='store_true', help='只统计，不删除')
    parser.add_argument('--list', action='store_true', help='列出过期会议')
    args = parser.parse_args()

    from app import app
    from modules import data_retention

    with app.app_context():
        days = args.days
        if days is None:
            days = app.config.get('DATA_RETENTION_DAYS', 0)
        if args.list:
            meetings = data_retention.list_expired_meetings(days)
            print(f'保存周期 {days} 天，过期会议 {len(meetings)} 场：')
            for meeting in meetings:
                print(f'  #{meeting.id} {meeting.date} {meeting.title}'
                      f'（{meeting.documents_dir or "无纪要目录"}）')
            return 0
        summary = data_retention.prune_meetings(days=days, dry_run=args.dry_run)
        print('清理结果：')
        for key, value in summary.items():
            if key == 'files_deleted':
                print(f'  files_deleted: {len(value)} 个文件/目录')
            else:
                print(f'  {key}: {value}')
        if summary.get('errors'):
            print('  跳过/失败路径：')
            for error in summary['errors']:
                print(f'    - {error}')
        return 0


if __name__ == '__main__':
    sys.exit(main())
