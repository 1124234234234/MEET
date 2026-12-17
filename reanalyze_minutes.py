# -*- coding: utf-8 -*-
"""
用新的统一纪要结构回填历史会议（不重新识别音频、不加载语音模型）。

做什么：
  1. 从数据库已有的转写分句（带 speaker / start_time）重新抽取
     决议、待办（负责人/截止时间）与讨论要点；
  2. 更新 meeting.action_items / decisions / minutes_body；
  3. 重新写出会议纪要 / 概要 / 全文三份文档。

可选 --fix-summaries：若现有摘要的数字/单位与转写原文不一致（如「七天」变成
「七周」），用同一份结构化结果重新生成一个**抽取式**摘要（不加载大模型）。

用法：
    python reanalyze_minutes.py                 # 全部会议（只更新结构化结果与文档）
    python reanalyze_minutes.py 104 105         # 指定会议
    python reanalyze_minutes.py --dry-run       # 只看会变化多少，不写库/不写文件
    python reanalyze_minutes.py --fix-summaries # 同时修正数字不一致的旧摘要
    python reanalyze_minutes.py --distill       # 额外用大模型改写字句（慢）
"""
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)

from app import app                                    # noqa: E402
from database import db                                # noqa: E402
from models import ComplianceReport, Meeting, Transcription  # noqa: E402
from modules import minutes_writer                     # noqa: E402
from modules.text_analyzer import (                    # noqa: E402
    audit_numeric_consistency, distill_minutes, extract_meeting_insights,
    generate_summary,
)


def _parse_json(raw):
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return value if isinstance(value, list) else []


def _compliance_payload(meeting_id):
    report = ComplianceReport.query.filter_by(meeting_id=meeting_id).first()
    if not report:
        return None
    raw = report.to_dict()
    return {
        'total_score': raw.get('total_score', 0),
        'score_level': raw.get('score_level', ''),
        'components': raw.get('detailed_scores') or {},
        'missing_points': raw.get('missing_points') or [],
        'risk_keywords': raw.get('risk_keywords') or [],
        'risk_time_markers': raw.get('risk_time_markers') or [],
        'suggestions': raw.get('suggestions') or [],
    }


def main():
    args = sys.argv[1:]
    dry_run = '--dry-run' in args
    fix_summaries = '--fix-summaries' in args
    distill = '--distill' in args
    ids = []
    for arg in args:
        if arg.isdigit():
            ids.append(int(arg))

    with app.app_context():
        query = Meeting.query
        if ids:
            query = query.filter(Meeting.id.in_(ids))
        meetings = query.order_by(Meeting.date, Meeting.id).all()

        stats = {
            'total': 0, 'updated': 0, 'skipped': 0,
            'decisions_before': 0, 'decisions_after': 0,
            'actions_before': 0, 'actions_after': 0,
            'summaries_checked': 0, 'summaries_fixed': 0,
        }
        for meeting in meetings:
            segments = [t.to_dict() for t in
                        Transcription.query.filter_by(meeting_id=meeting.id)
                        .order_by(Transcription.start_time).all()]
            if not segments:
                stats['skipped'] += 1
                continue
            stats['total'] += 1
            full_text = ''.join(segment.get('text') or '' for segment in segments)
            old_actions = _parse_json(meeting.action_items)
            old_decisions = _parse_json(meeting.decisions)
            stats['actions_before'] += len(old_actions)
            stats['decisions_before'] += len(old_decisions)

            insights = extract_meeting_insights(segments)
            new_actions = insights.get('actions') or []
            new_decisions = insights.get('decisions') or []
            keywords = _parse_json(meeting.keywords)
            topics = _parse_json(meeting.topics)

            body = distill_minutes(
                full_text, decisions=new_decisions, actions=new_actions,
                keywords=keywords, use_model=distill, insights=insights,
            )

            summary = meeting.summary or ''
            new_summary = summary
            summary_fixed = False
            if fix_summaries and summary:
                stats['summaries_checked'] += 1
                audit = audit_numeric_consistency(summary, full_text)
                if not audit['ok']:
                    fixed = generate_summary(
                        full_text, max_length=300, keywords=keywords, topics=topics,
                        use_model=False, insights=insights,
                    )
                    if fixed and audit_numeric_consistency(fixed, full_text)['ok']:
                        new_summary = fixed
                        summary_fixed = True
                        stats['summaries_fixed'] += 1
                    else:
                        print(f'    [警告] 会议 {meeting.id} 摘要数字仍不一致，保留原摘要')

            stats['actions_after'] += len(new_actions)
            stats['decisions_after'] += len(new_decisions)
            print(f'  会议 {meeting.id}《{meeting.title}》：决议 {len(old_decisions)}→{len(new_decisions)}，'
                  f'待办 {len(old_actions)}→{len(new_actions)}'
                  + (f'，摘要已按原文重建' if summary_fixed else ''))

            if dry_run:
                stats['updated'] += 1
                continue

            meeting.action_items = json.dumps(new_actions, ensure_ascii=False)
            meeting.decisions = json.dumps(new_decisions, ensure_ascii=False)
            meeting.minutes_body = json.dumps(body, ensure_ascii=False) if body else None
            if summary_fixed:
                meeting.summary = new_summary
            stored = minutes_writer.write_documents(
                meeting, segments, compliance=_compliance_payload(meeting.id), body=body)
            meeting.documents_dir = stored['directory']
            db.session.commit()
            stats['updated'] += 1

        print('\n===== 回填汇总 =====')
        print(f"会议: {stats['total']} 场（跳过无转写 {stats['skipped']} 场）")
        print(f"决议: {stats['decisions_before']} → {stats['decisions_after']} 条")
        print(f"待办: {stats['actions_before']} → {stats['actions_after']} 条")
        if fix_summaries:
            print(f"检查摘要 {stats['summaries_checked']} 条，修正数字不一致 {stats['summaries_fixed']} 条")
        if dry_run:
            print(f"（dry-run）将更新 {stats['updated']} 场，未写库/未写文件")
        else:
            print(f"已更新 {stats['updated']} 场，文档已重新写出")
    return 0


if __name__ == '__main__':
    sys.exit(main())
