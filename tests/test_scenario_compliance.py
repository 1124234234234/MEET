# -*- coding: utf-8 -*-
"""场景识别 / 发布会说话人上限与角色 / 合规评分「不适用」门控 测试。

覆盖三项改动中的第②③项（纯函数与轻量对象测试，不加载声纹/句向量模型、不写库）：
  1. 场景识别：新闻发布会/记者会 vs 企业产品发布会 vs 金融保险 vs 通用会议；
  2. 发布会说话人上限（SPEAKER_MAX_SPEAKERS_PRESS=12）与问答结构 → 提问记者N；
  3. 合规评分在发布会场景返回「不适用」（applicable=False、total_score=None），
     普通/金融场景行为不变；纪要、趋势报表、页面数据结构对 None 分数安全。

运行：python tests/test_scenario_compliance.py
"""
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from modules import compliance_checker as cc
from modules import minutes_writer, report_generator, scenario, speaker_roles

passed = 0
failed = 0


def record(name, condition, detail=''):
    global passed, failed
    if condition:
        passed += 1
        print(f'  [PASS] {name}' + (f' — {detail}' if detail else ''))
    else:
        failed += 1
        print(f'  [FAIL] {name}' + (f' — {detail}' if detail else ''))


class FakeItem:
    def __init__(self, **kwargs):
        self.status = 'active'
        self.item_type = 'policy'
        self.title = '合规政策'
        self.content = '会议应如实说明产品规则，不得夸大收益或隐瞒免责条款。'
        self.keywords = '[]'
        self.required_points = '[]'
        self.__dict__.update(kwargs)


def _no_model():
    """把会加载 bge 句向量模型的函数替换成可预测的桩。"""
    cc.compute_semantic_similarity = lambda *a, **k: 0.62
    cc.detect_semantic_risks = lambda *a, **k: []
    cc.detect_topic_drift = lambda *a, **k: []


def test_scenario_detection():
    print('\n[1] 场景识别')
    press_title = '国务院新闻办介绍中国加入世贸组织25周年新闻发布会（73分钟）'
    record('新闻办发布会标题 → press',
           scenario.detect_scenario(press_title, '') == 'press')
    record('产品发布会不会被当成记者会',
           scenario.detect_scenario('鑫享福年金保险产品发布会', '') != 'press')
    record('产品发布会按话术识别为金融保险',
           scenario.detect_scenario('鑫享福年金保险产品发布会',
                                    '保险 保额 理赔 理财 基金 风险测评') == 'finance')
    body = '下面进入提问环节，各位记者朋友请提问。请记者提问，媒体朋友们好。'
    record('正文发布会线索 ≥3 → press',
           scenario.detect_scenario('项目周例会', body) == 'press')
    record('保险话术 → finance',
           scenario.detect_scenario('周例会', '保单 保额 理赔 重疾险') == 'finance')
    record('普通会议 → general',
           scenario.detect_scenario('项目周例会', '今天讨论下季度排期和分工。') == 'general')
    record('场景标签', scenario.scenario_label('press') == '新闻发布会/记者会'
           and scenario.scenario_label('finance') == '金融保险销售'
           and scenario.scenario_label(None) == '通用会议')


def test_speaker_limit():
    print('\n[2] 说话人数上限')
    record('配置存在 SPEAKER_MAX_SPEAKERS_PRESS 且默认 12',
           int(getattr(Config, 'SPEAKER_MAX_SPEAKERS_PRESS', 0)) == 12)
    record('普通会议沿用 SPEAKER_MAX_SPEAKERS',
           scenario.speaker_limit('项目周例会', '') == int(Config.SPEAKER_MAX_SPEAKERS))
    record('发布会使用更大的上限',
           scenario.speaker_limit('国务院新闻办新闻发布会', '')
           == max(int(Config.SPEAKER_MAX_SPEAKERS), int(Config.SPEAKER_MAX_SPEAKERS_PRESS)))
    record('产品发布会不享受发布会上限',
           scenario.speaker_limit('保险产品发布会', '这次会议主要介绍保险产品')
           == int(Config.SPEAKER_MAX_SPEAKERS))


def test_press_qa_roles():
    print('\n[3] 发布会问答结构 → 提问记者N')
    segments = [
        {'start_time': 0.2, 'end_time': 0.8, 'speaker': 'SPEAKER_01', 'text': '开场白'},
        {'start_time': 2.5, 'end_time': 5.5, 'speaker': 'SPEAKER_01', 'text': '请问关税政策有哪些进展？'},
        {'start_time': 7.0, 'end_time': 10.0, 'speaker': 'SPEAKER_00', 'text': '谢谢提问，下面我来回答。'},
        {'start_time': 12.0, 'end_time': 14.0, 'speaker': 'SPEAKER_01', 'text': '第二个问题：就业形势怎么看？'},
        {'start_time': 16.5, 'end_time': 19.0, 'speaker': 'SPEAKER_02', 'text': '就业保持总体稳定。'},
    ]
    original = [dict(s) for s in segments]
    outline = {'qa': [
        {'question_start_time': 2.5, 'ask_time': 2.5, 'answer_time': 8.0, 'answers': []},
        {'question_start_time': 12.0, 'ask_time': 12.0, 'answer_time': 16.0, 'answers': []},
    ], 'qa_start': 2.0}
    out, info = speaker_roles.apply_press_qa_roles(
        segments, title='国务院新闻办新闻发布会', outline=outline)
    record('识别到 2 个问答对并生效', info.get('applied') is True and info.get('pairs') == 2,
           str(info))
    record('两句提问改标 提问记者1 / 提问记者2',
           out[1]['speaker'] == '提问记者1' and out[3]['speaker'] == '提问记者2',
           f"{out[1]['speaker']} / {out[3]['speaker']}")
    record('回答句保持声纹说话人',
           out[2]['speaker'] == 'SPEAKER_00' and out[4]['speaker'] == 'SPEAKER_02')
    record('未改动入参（返回新列表）', segments == original
           and all(a is not b for a, b in zip(out, original)))
    record('重标计数为 2', info.get('relabeled') == 2)

    fallback_outline = {'qa': [{'ask_time': 10.0, 'answer_time': 20.0}], 'qa_start': 9.0}
    one = [{'start_time': 9.4, 'end_time': 11.0, 'speaker': 'SPEAKER_00', 'text': '问：…'},
           {'start_time': 21.0, 'end_time': 24.0, 'speaker': 'SPEAKER_00', 'text': '答：…'}]
    out2, info2 = speaker_roles.apply_press_qa_roles(
        one, title='新闻发布会', outline=fallback_outline)
    record('缺少 question_start_time 时按 ask_time-0.6 兜底',
           out2[0]['speaker'] == '提问记者1' and out2[1]['speaker'] == 'SPEAKER_00',
           f"{out2[0]['speaker']} / {out2[1]['speaker']}")

    non_press = [{'start_time': 1.0, 'end_time': 3.0, 'speaker': 'SPEAKER_00', 'text': '开会'},
                 {'start_time': 4.0, 'end_time': 6.0, 'speaker': 'SPEAKER_01', 'text': '讨论'}]
    out3, info3 = speaker_roles.apply_press_qa_roles(
        non_press, title='项目周例会', text='今天讨论下季度排期', outline=None)
    record('非发布会场景不生效', info3.get('applied') is False
           and [s['speaker'] for s in out3] == ['SPEAKER_00', 'SPEAKER_01'], str(info3))
    out4, info4 = speaker_roles.apply_press_qa_roles([], title='新闻发布会', outline=outline)
    record('空分句列表安全返回', out4 == [] and info4.get('applied') is False)


def test_compliance_gate():
    print('\n[4] 合规评分场景门控')
    _no_model()
    items = [FakeItem(item_type='policy', title='理财销售合规政策',
                      content='销售人员应如实揭示产品风险等级与费用，不得承诺保本保收益。',
                      keywords='["风险等级","保本","保收益"]')]
    press_title = '国务院新闻办介绍中国加入世贸组织25周年新闻发布会（73分钟）'
    r = cc.calculate_compliance_score(
        '本次发布会介绍中国加入世贸组织25周年的相关情况。', items,
        transcription_segments=[{'start_time': 0, 'end_time': 5, 'text': '发布会内容'}],
        meeting_title=press_title)
    record('发布会场景 applicable=False', r.get('applicable') is False)
    record('发布会场景 total_score=None', r.get('total_score') is None)
    record('发布会场景 score_level=不适用', r.get('score_level') == '不适用')
    record('发布会场景 scenario=press / 标签',
           r.get('scenario') == 'press' and r.get('scenario_label') == '新闻发布会/记者会')
    record('发布会场景不套用要点模板', r.get('point_template') is None
           and r.get('missing_points') == [] and r.get('components') == {})
    record('说明建议解释不适用原因', any('不适用' in s for s in r.get('suggestions', [])))
    record('get_score_level(None) → 不适用', cc.get_score_level(None) == '不适用')
    record('get_score_level(95) → 优秀', cc.get_score_level(95) == '优秀')

    normal = cc.calculate_compliance_score(
        '本次例会讨论了风险等级说明和季度排期。', items,
        transcription_segments=[{'start_time': 0, 'end_time': 5, 'text': '例会内容'}],
        meeting_title='项目周例会')
    record('普通会议仍正常评分', normal.get('applicable') is True
           and isinstance(normal.get('total_score'), (int, float)), str(normal.get('total_score')))
    record('普通会议带 scenario 字段', normal.get('scenario') in ('general', 'finance', 'press')
           and normal.get('scenario') != 'press')
    fin = cc.calculate_compliance_score(
        '我们这款保险产品保额高，理赔快，也可以搭配理财产品。', items,
        meeting_title='保险产品发布会', transcription_segments=[])
    record('企业产品发布会不被判为 press（仍评分）',
           fin.get('applicable') is True and fin.get('scenario') == 'finance'
           and fin.get('total_score') is not None, f"{fin.get('scenario')} / {fin.get('total_score')}")


def test_inapplicable_consumers():
    print('\n[5] 不适用结果在纪要/报表/模型层的兼容')
    comp = {'applicable': False, 'scenario': 'press', 'scenario_label': '新闻发布会/记者会',
            'score_level': '不适用', 'total_score': None, 'components': {},
            'suggestions': ['本次会议识别为「新闻发布会/记者会」，当前合规知识库面向金融/保险销售场景，不适用于本次会议，未进行合规评分。']}
    record('_compliance_inapplicable 判定不适用', minutes_writer._compliance_inapplicable(comp) is True)
    record('常规评分结果不判为不适用',
           minutes_writer._compliance_inapplicable({'total_score': 80, 'score_level': '良好'}) is False)
    lines = '\n'.join(minutes_writer._compliance_lines(comp))
    record('纪要附录写「未进行合规评分（不适用）」',
           '未进行合规评分' in lines and '不适用' in lines, lines[:80])
    record('纪要附录不再输出 0.0/其他分数', '分**' not in lines and '0.0' not in lines)
    normal_lines = '\n'.join(minutes_writer._compliance_lines(
        {'total_score': 82.0, 'score_level': '良好', 'components': {'semantic_similarity': 40.0},
         'suggestions': ['继续保持']}))
    record('常规纪要仍输出得分', '82.0 分' in normal_lines and '分项得分' in normal_lines)

    html = report_generator._get_score_html(comp)
    record('单场合规报表显示 不适用、不标红色不合格',
           '不适用' in html and 'score-fail' not in html)
    normal_html = report_generator._get_score_html({'total_score': 82.0, 'score_level': '良好'})
    record('常规单场报表仍为 良好', 'score-good' in normal_html and '82.0' in normal_html)

    meetings = [
        {'date': '2026-12-25T09:00:00', 'duration': 60, 'total_score': 82.0, 'score_level': '良好'},
        {'date': '2026-12-25T11:00:00', 'duration': 3600, 'total_score': None, 'score_level': '不适用'},
    ]
    report = report_generator.generate_compliance_trend_report(meetings)
    stats = report['statistics']
    record('趋势报表平均分不计入不适用场次', stats['avg_score'] == 82.0, str(stats['avg_score']))
    record('趋势报表统计有评分/不适用场次',
           stats.get('scored_meetings') == 1 and stats.get('inapplicable_meetings') == 1)
    dist = stats['score_distribution']
    record('不适用不计入不合格', dist['good'] == 1 and dist['fail'] == 0 and dist.get('inapplicable') == 1,
           str(dist))
    record('全是未评分时不出现「评分偏低」建议',
           '偏低' not in ' '.join(report_generator.generate_compliance_trend_report([
               {'date': '2026-12-25T11:00:00', 'total_score': None, 'score_level': '不适用'}])['recommendations']))
    trend_html = report_generator.generate_report_html('compliance_trend', report)
    record('趋势报表 HTML 含不适用分布', '不适用' in trend_html and '82.0' in trend_html)

    from models import ComplianceReport
    record('ComplianceReport.total_score 允许为空（模型定义）',
           ComplianceReport.__table__.c.total_score.nullable is True)
    row = ComplianceReport(meeting_id=1, total_score=None, score_level='不适用',
                           created_at=datetime.now())
    record('ComplianceReport.to_dict() 对空分数返回 None',
           row.to_dict()['total_score'] is None and row.to_dict()['score_level'] == '不适用')


def test_diarization_timeout_hooked():
    """上传分析入口必须使用全局超时配置（曾误用函数默认 180s，73 分钟发布会声纹分离被取消）。"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    record('全局说话人分离超时 ≥ 300s（容纳长会议粗聚类+精修）',
           int(getattr(Config, 'SPEAKER_DIARIZATION_TIMEOUT', 0) or 0) >= 480,
           str(getattr(Config, 'SPEAKER_DIARIZATION_TIMEOUT', None)))
    src = open(os.path.join(root, 'app.py'), encoding='utf-8').read()
    record('app.py 调用 speaker_diarization_simple 时传入配置超时',
           'timeout=_diar_timeout' in src and 'SPEAKER_DIARIZATION_TIMEOUT' in src)
    pipe = open(os.path.join(root, 'modules', 'analysis_pipeline.py'), encoding='utf-8').read()
    record('analysis_pipeline 同样使用 SPEAKER_DIARIZATION_TIMEOUT',
           'timeout=diarization_timeout' in pipe and 'SPEAKER_DIARIZATION_TIMEOUT' in pipe)
    from modules import speaker_diarization as sd
    record('speaker_diarization_simple 支持 title + timeout 形参',
           'title' in sd.speaker_diarization_simple.__code__.co_varnames
           and 'timeout' in sd.speaker_diarization_simple.__code__.co_varnames)


if __name__ == '__main__':
    test_scenario_detection()
    test_speaker_limit()
    test_press_qa_roles()
    test_compliance_gate()
    test_inapplicable_consumers()
    test_diarization_timeout_hooked()
    print(f'\n结果: {passed}/{passed + failed} 通过')
    sys.exit(0 if failed == 0 else 1)
