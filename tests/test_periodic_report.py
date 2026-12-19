# -*- coding: utf-8 -*-
"""
周期报表（日报/周报/月报）单元测试。

覆盖：
  1. 按 day/week/month 正确分桶与排序；
  2. 统计字段（会议数、平均分、平均时长、风险项、遗漏要点、发言人数）正确；
  3. 非法 period 回退到 week；无数据返回 None；
  4. HTML 输出包含周期标签与明细行。

运行：python tests/test_periodic_report.py
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from modules.report_generator import generate_periodic_report, generate_report_html  # noqa: E402

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


def _meeting(iso_date, score, title, risk=0, missing=0, speakers=None):
    return {
        'title': title,
        'date': iso_date,
        'duration': 60,
        'total_score': score,
        'score_level': '优秀' if score >= 90 else '合格',
        'compliance_report': {
            'risk_keywords': ['风险词'] * risk,
            'missing_points': ['遗漏要点'] * missing,
        },
        'transcriptions': [{'speaker': sp} for sp in (speakers or ['SPEAKER_00'])],
    }


def test_period_grouping():
    print('\n[1] 周期分桶与统计')
    meetings = [
        _meeting('2026-05-01T10:00:00', 90, 'A'),
        _meeting('2026-05-01T14:00:00', 80, 'B'),
        _meeting('2026-05-08T10:00:00', 70, 'C'),
        _meeting('2026-06-03T10:00:00', 60, 'D'),
    ]

    day = generate_periodic_report(meetings, 'day')
    record('日报分桶正确', day is not None and len(day['period_data']) == 3,
           f'{len(day["period_data"] if day else [])} 桶')
    week = generate_periodic_report(meetings, 'week')
    record('周报分桶正确', week is not None and len(week['period_data']) == 3,
           f'{len(week["period_data"] if week else [])} 桶')
    month = generate_periodic_report(meetings, 'month')
    record('月报分桶正确', month is not None and len(month['period_data']) == 2,
           f'{len(month["period_data"] if month else [])} 桶')

    first = day['period_data'][0]
    record('首日统计正确', first['meetings'] == 2 and first['avg_score'] == 85.0
           and first['avg_duration'] == 60, str(first))
    record('总体统计正确', day['statistics']['total_meetings'] == 4
           and day['statistics']['avg_score'] == 75.0, str(day['statistics']))


def test_risk_and_speakers():
    print('\n[2] 风险/遗漏/发言人数统计')
    meetings = [
        _meeting('2026-05-01T10:00:00', 90, 'A', risk=2, missing=1,
                 speakers=['SPEAKER_00', 'SPEAKER_01']),
        _meeting('2026-05-02T10:00:00', 80, 'B', risk=0, missing=3,
                 speakers=['SPEAKER_00']),
    ]
    report = generate_periodic_report(meetings, 'day')
    row0 = report['period_data'][0]
    row1 = report['period_data'][1]
    record('风险与遗漏按场累计', row0['risk_items'] == 2 and row0['missing_points'] == 1
           and row1['risk_items'] == 0 and row1['missing_points'] == 3,
           f'{row0} / {row1}')
    record('发言人数按场去重累计', row0['speakers'] == 2 and row1['speakers'] == 1,
           f'{row0["speakers"]}/{row1["speakers"]}')
    record('建议生成', bool(report['recommendations']), str(report['recommendations']))


def test_html_and_fallbacks():
    print('\n[3] HTML 输出与兜底')
    meetings = [_meeting('2026-05-01T10:00:00', 90, 'A')]
    report = generate_periodic_report(meetings, 'week')
    html = generate_report_html('periodic', report)
    record('HTML 含周报标题与明细', '周报' in html and '分周期明细' in html
           and '2026-04-27~2026-05-03' in html)
    record('HTML 标注发言人数说明', '发言人数' in html)

    invalid = generate_periodic_report(meetings, 'quarter')
    record('非法周期回退到 week', invalid is not None and invalid['period'] == 'week',
           invalid and invalid['period'])
    record('无数据返回 None', generate_periodic_report([], 'day') is None)


def main():
    print('=' * 68)
    print('周期报表测试')
    print('=' * 68)
    for func in (test_period_grouping, test_risk_and_speakers, test_html_and_fallbacks):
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
