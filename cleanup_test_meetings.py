# -*- coding: utf-8 -*-
"""
测试会议清理脚本：把误入正式库的测试场次连记录删掉（数据库 + 纪要目录 + 音频）。

用法：
    python cleanup_test_meetings.py                  # 默认：按内置测试标题列出，只预览不删除
    python cleanup_test_meetings.py --apply          # 按内置测试标题真正清理
    python cleanup_test_meetings.py --pattern 并发实测 --pattern 冒烟测试
    python cleanup_test_meetings.py --ids 115,116,117 --apply

说明：
    - 默认 dry-run（只列出匹配到的会议），必须加 --apply 才会删除；
    - 内置标题关键字：只含「并发实测」（标题包含即匹配）；「真实长会议实测」类
      （如给老师演示的 58 分钟长会议）默认保留，需要清理时显式 --pattern / --ids 指定；
    - 显式传 --pattern / --ids 后以内置模式不再生效（两者同时传则取并集）；
    - 删除范围与本系统的“数据保存周期”一致：会议/转写/合规报告/说话人/要点/
      风险/任务流水记录，纪要目录（records/）、原始与预处理音频（uploads/）。
"""
import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

DEFAULT_PATTERNS = ('并发实测',)


def main():
    parser = argparse.ArgumentParser(description='清理误入正式库的测试会议')
    parser.add_argument('--pattern', action='append', default=None,
                        help='会议标题关键字（可多次指定）')
    parser.add_argument('--ids', default=None, help='会议 ID 列表，逗号分隔')
    parser.add_argument('--apply', action='store_true',
                        help='真正删除（不加则只预览）')
    args = parser.parse_args()

    ids = [part.strip() for part in (args.ids or '').split(',') if part.strip()]
    patterns = args.pattern if args.pattern else (None if ids else list(DEFAULT_PATTERNS))
    if ids and args.pattern:
        patterns = args.pattern
    if not ids and not patterns:
        print('未指定清理条件（--pattern 或 --ids）')
        return 2

    from app import app
    from modules import data_retention

    with app.app_context():
        meetings = data_retention.list_cleanup_meetings(ids=ids or None,
                                                        patterns=patterns or None)
        print(f'匹配到 {len(meetings)} 场会议' +
              ('' if args.apply else '（预览模式，不会删除；加 --apply 才执行）'))
        for meeting in meetings:
            print(f'  #{meeting.id} [{meeting.status}] {meeting.date} {meeting.title}'
                  f'（{meeting.documents_dir or "无纪要目录"}）')
        if not meetings:
            return 0
        summary = data_retention.cleanup_meetings(ids=ids or None,
                                                  patterns=patterns or None,
                                                  dry_run=not args.apply)
        print('清理结果：')
        for key, value in summary.items():
            if key == 'files_deleted':
                print(f'  files_deleted: {len(value)} 个文件/目录')
            elif key == 'matched_ids':
                print(f'  matched_ids: {value}')
            else:
                print(f'  {key}: {value}')
        if summary.get('errors'):
            print('  跳过/失败路径：')
            for error in summary['errors']:
                print(f'    - {error}')
        return 0


if __name__ == '__main__':
    sys.exit(main())
