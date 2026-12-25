# -*- coding: utf-8 -*-
"""
纪要质量回归测试：说话人/时间戳、统一结构、待办/决议召回、数字校验、兼容旧格式。

不加载任何语音/大模型，纯规则与文档渲染，几秒内跑完：
    python tests/test_minutes_quality.py
"""
import json
import os
import shutil
import sys
import tempfile

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


SEGMENTS = [
    {'speaker': 'SPEAKER_01', 'start_time': 0.0, 'end_time': 5.0,
     'text': '那我们定一下下一步的行动计划。'},
    {'speaker': 'SPEAKER_01', 'start_time': 5.0, 'end_time': 12.0,
     'text': '第一，知识库自动入库分两期，基础版两周内完成，保证十二月十五日上线。'},
    {'speaker': 'SPEAKER_00', 'start_time': 12.0, 'end_time': 18.0,
     'text': '第二，三个新增需求并行开发，两周内交付。'},
    {'speaker': 'SPEAKER_01', 'start_time': 18.0, 'end_time': 25.0,
     'text': '第三，下周一开始做全链路联调，十一月三十日前完成测试。'},
    {'speaker': 'SPEAKER_02', 'start_time': 25.0, 'end_time': 30.0,
     'text': '我这边周五可以出一个可演示的版本。'},
    {'speaker': 'SPEAKER_01', 'start_time': 30.0, 'end_time': 34.0,
     'text': '好，那就这么定了。'},
    {'speaker': 'SPEAKER_01', 'start_time': 34.0, 'end_time': 40.0,
     'text': '下周三的评审由王经理负责对接演示版本。'},
    {'speaker': 'SPEAKER_02', 'start_time': 40.0, 'end_time': 45.0,
     'text': '请理工介绍一下技术这边的情况。'},
    {'speaker': 'SPEAKER_00', 'start_time': 45.0, 'end_time': 50.0,
     'text': '企业文档自动入库目前只完成了百分之四十，可能需要延期两周。'},
    {'speaker': 'SPEAKER_00', 'start_time': 50.0, 'end_time': 55.0,
     'text': '目前项目整体开发进度达到了百分之六十五。'},
]


def find_action(actions, keyword):
    for action in actions:
        task = action.get('task') or ''
        if keyword in task:
            return action
    return None


def test_unified_insights():
    print('\n[1] 统一结构化：说话人/时间/待办/决议/要点')
    from modules.text_analyzer import extract_meeting_insights

    insights = extract_meeting_insights(SEGMENTS)
    decisions = insights.get('decisions') or []
    actions = insights.get('actions') or []
    points = insights.get('points') or []

    decision_text = '\n'.join(d.get('text', '') for d in decisions)
    record('决议不再为空（枚举工作计划被拆成独立决议）', len(decisions) >= 3,
           f'{len(decisions)} 条')
    record('决议包含「分两期 / 新增需求 / 联调」',
           all(kw in decision_text for kw in ('分两期', '新增需求', '联调')),
           decision_text[:100])
    record('决议带说话人和时间',
           all(d.get('speaker') and d.get('time') is not None for d in decisions))

    first_person = next(
        (a for a in actions if a.get('owner_source') == 'speaker'
         and '演示' in (a.get('task') or '')), None)
    record('第一人称承诺成为待办', first_person is not None, str(actions)[:160])
    record('第一人称待办负责人=说话人',
           first_person and first_person.get('owner') == 'SPEAKER_02',
           str(first_person))
    record('第一人称待办带截止时间「周五」',
           first_person and '周五' in (first_person.get('deadline') or ''),
           str(first_person))
    review = find_action(actions, '对接演示版本')
    record('显式「由王经理负责」成为待办且负责人正确',
           review is not None and review.get('owner') == '王经理', str(review))
    record('显式待办截止时间「下周三」',
           review and '下周三' in (review.get('deadline') or ''), str(review))
    record('提问「请理工介绍一下」不被当成待办',
           all('介绍一下' not in (a.get('task') or '') for a in actions))
    record('状态汇报「完成了百分之四十」不被当成待办',
           all('百分之四十' not in (a.get('task') or '') for a in actions))
    record('每条待办都有说话人和时间',
           all(a.get('speaker') and a.get('time') is not None for a in actions))
    record('要点数量与来源可用', len(points) >= 1 and bool(points[0].get('text')),
           f'{len(points)} 条')

    # 说话人/时间进入讨论要点
    from modules.text_analyzer import distill_minutes
    body = distill_minutes(
        ''.join(s['text'] for s in SEGMENTS),
        decisions=decisions, actions=actions, insights=insights, use_model=False)
    record('讨论要点附（说话人，时间）来源',
           bool(body) and ('SPEAKER_' in body[0] and ':' in body[0]), str(body[:1]))
    record('讨论要点不与决议/待办简单重复',
           all('分两期' not in b for b in (body or [])) or len(body) <= 2,
           str(body))


def test_numeric_consistency():
    print('\n[2] 数字/单位一致性校验')
    from modules.text_analyzer import audit_numeric_consistency

    source = '满意度看板需要7天，微信小程序接入需要10天，并发500时响应1.2秒，准确率92.3%。'
    bad = audit_numeric_consistency('满意度看板预计7周内完成，微信小程序预计10周内完成。', source)
    record('七天→七周 / 十天→十周 被拦住', bad['ok'] is False and '7周' in bad['missing'],
           str(bad['missing']))
    good = audit_numeric_consistency('看板需要7天，小程序需要10天，响应1.2秒，准确率92.3%。', source)
    record('同义数字/单位（7天、7周）不误杀', good['ok'] is True, str(good['missing']))
    # 中文数字与阿拉伯数字、百分比写法等价
    source2 = '准确率达到百分之九十二点三，并发五百时响应一点二秒。'
    good2 = audit_numeric_consistency('准确率92.3%，并发500时响应1.2秒。', source2)
    record('中文数字/百分比与阿拉伯写法等价', good2['ok'] is True, str(good2['missing']))


def test_structured_minutes_document():
    print('\n[3] 纪要/概要渲染结构化待办与决议（含时间来源）')
    from modules import minutes_writer

    class FakeMeeting:
        id = 901
        title = '纪要结构测试会'
        date = None
        created_at = None
        duration = 600
        summary = '会议明确了分两期上线方案。第二句说明交付安排。第三句是详细细节。'
        keywords = json.dumps([{'word': '入库', 'frequency': 3}], ensure_ascii=False)
        topics = json.dumps(['技术方案'], ensure_ascii=False)
        sentiment = '{}'
        action_items = json.dumps([{
            'task': '输出可演示版本', 'owner': '王经理', 'owner_source': 'explicit',
            'deadline': '周五', 'speaker': 'SPEAKER_02', 'time': 256,
        }], ensure_ascii=False)
        decisions = json.dumps([{
            'text': '知识库自动入库分两期', 'speaker': 'SPEAKER_01', 'time': 212,
        }], ensure_ascii=False)
        total_score = None
        score_level = ''
        location = None
        host = None
        recorder = None
        audio_path = None
        documents_dir = None

    root = tempfile.mkdtemp(prefix='minutes_quality_')
    try:
        stored = minutes_writer.write_documents(FakeMeeting(), [], root=root)
        minutes = open(stored['minutes'], encoding='utf-8-sig').read()
        summary = open(stored['summary'], encoding='utf-8-sig').read()
        record('待办表包含任务/负责人/截止时间',
               '输出可演示版本 | 王经理 | 周五' in minutes, minutes[:0])
        record('决议以正式“会议决定”章节呈现',
               '## 二、会议决定' in minutes and '知识库自动入库分两期' in minutes)
        record('决议带原文依据行（时间/发言人，不混在结论句里）',
               '   - 依据：' in minutes and '[03:32] 发言人2' in minutes
               and 'SPEAKER_01' not in minutes)
        record('概要也显示结构化待办负责人/时间',
               '输出可演示版本（王经理，周五）' in summary)
        record('概要的发言人也显示为发言人N',
               'SPEAKER_' not in summary and '发言人2' in summary)
        record('纪要保留完整摘要',
               '第三句是详细细节' in minutes)
        record('概要只保留前两句速览摘要',
               '第二句说明交付安排' in summary and '第三句是详细细节' not in summary)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_communication_template():
    print('\n[3b] 短通话/客户沟通使用“客户沟通纪要”模板')
    from modules import minutes_writer

    class CallMeeting:
        id = 902
        title = '未命名会议'
        date = None
        created_at = None
        duration = 36
        summary = '小王受王总推荐与李总联系，就家庭保险事宜沟通，并提出提供免费家庭保单体检服务。'
        keywords = json.dumps(['李总', '王总'], ensure_ascii=False)
        topics = json.dumps(['客户沟通', '产品介绍'], ensure_ascii=False)
        sentiment = '{}'
        action_items = '[]'
        decisions = '[]'
        total_score = 52.5
        score_level = '不合格'
        location = None
        host = None
        recorder = None
        audio_path = None
        documents_dir = None

    segments = [{'speaker': 'SPEAKER_00', 'text': '你好李总，我是中国人寿的小王。',
                 'start_time': 1.0, 'end_time': 4.0}]
    root = tempfile.mkdtemp(prefix='minutes_communication_')
    try:
        stored = minutes_writer.write_documents(
            CallMeeting(), segments,
            compliance={'total_score': 52.5, 'score_level': '不合格'},
            root=root)
        minutes = open(stored['minutes'], encoding='utf-8-sig').read()
        record('短通话标题改为“客户沟通纪要”', '# 客户沟通纪要' in minutes)
        record('正文以摘要作为沟通内容', '## 一、沟通内容' in minutes
               and '小王受王总推荐与李总联系' in minutes)
        record('不把逐句转写/讨论要点放进正文',
               '## 二、讨论要点' not in minutes and 'SPEAKER_00' not in minutes)
        record('没有决议时不出现决议章节', '决议事项' not in minutes and '、沟通结论' not in minutes)
        record('合规评分移出沟通纪要正文', '合规得分' not in minutes)
        record('没有后续事项时不保留空章节',
               '## 二、后续事项' not in minutes and '未形成明确的后续事项' not in minutes)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_internal_training_stays_meeting():
    print('\n[3c] 内部销售培训不误判为客户沟通')
    from modules import minutes_writer

    class TrainingMeeting:
        id = 903
        title = '测试会议'
        date = None
        created_at = None
        duration = 83
        summary = '本次会议围绕理财产品销售方案展开讨论。'
        keywords = json.dumps([], ensure_ascii=False)
        topics = json.dumps(['市场营销', '客户服务', '产品设计'], ensure_ascii=False)
        sentiment = '{}'
        action_items = '[]'
        decisions = '[]'
        total_score = None
        score_level = ''
        location = None
        host = None
        recorder = None
        audio_path = None
        documents_dir = None

    segments = [{'speaker': 'SPEAKER_00', 'text': '各位同事大家好，今天我们来讨论一下新推出的理财产品销售方案。'
                 '请客户经理小王来介绍一下产品情况。好的，谢谢大家。',
                 'start_time': 0.0, 'end_time': 20.0}]
    root = tempfile.mkdtemp(prefix='minutes_training_')
    try:
        stored = minutes_writer.write_documents(TrainingMeeting(), segments, root=root)
        minutes = open(stored['minutes'], encoding='utf-8-sig').read()
        record('“各位同事/今天我们来讨论”仍用会议纪要模板',
               '# 测试会议 · 会议纪要' in minutes and '# 客户沟通纪要' not in minutes)
        record('正式会议没有决议/要求时不保留空章节',
               '## 一、会议摘要' in minutes
               and '## 二、会议决定' not in minutes
               and '## 三、会议要求' not in minutes
               and '未形成明确决定' not in minutes
               and '未提出明确要求' not in minutes)
        record('讨论要点与合规检查结果放在附录',
               '## 附：讨论要点' in minutes and '## 附：合规检查结果' in minutes)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_press_conference_stays_meeting():
    print('\n[3c2] 长时间两人发布会不按“客户沟通纪要”简版')
    from modules import minutes_writer

    class PressMeeting:
        id = 904
        title = '政府发布会实测-介绍中国加入世贸组织25周年'
        date = None
        created_at = None
        duration = 3478
        summary = '发布会介绍了入世25周年情况，并回答记者提问。'
        keywords = json.dumps([], ensure_ascii=False)
        topics = json.dumps(['客户服务', '工作汇报'], ensure_ascii=False)
        sentiment = '{}'
        action_items = '[]'
        decisions = '[]'
        total_score = 40.0
        score_level = '不合格'
        location = '北京'
        host = '国务院新闻办公室'
        recorder = None
        audio_path = None
        documents_dir = None

    segments = [
        {'speaker': 'SPEAKER_00', 'text': '各位记者朋友，大家好，欢迎出席国务院新闻办新闻发布会。',
         'start_time': 0.0, 'end_time': 5.0},
        {'speaker': 'SPEAKER_01', 'text': '谢谢主持人，您好，我是总台记者，请问今年外贸情况如何？',
         'start_time': 5.0, 'end_time': 10.0},
    ]
    root = tempfile.mkdtemp(prefix='minutes_press_')
    try:
        stored = minutes_writer.write_documents(PressMeeting(), segments, root=root)
        minutes = open(stored['minutes'], encoding='utf-8-sig').read()
        record('长时间发布会用会议纪要模板而非客户沟通纪要',
               '# 政府发布会实测-介绍中国加入世贸组织25周年 · 会议纪要' in minutes
               and '客户沟通纪要' not in minutes)
        record('发布会不出现“沟通时间/沟通内容”',
               '沟通时间' not in minutes and '沟通内容' not in minutes)
        record('正式会议字段保留（会议时间/会议摘要）',
               '会议时间' in minutes and '会议摘要' in minutes)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    record('短时客户通话判断不受影响（仍为客户沟通纪要）',
           minutes_writer._meeting_kind(
               {'SPEAKER_00': {'count': 1}}, 36, ['客户沟通'],
               '您好，我是小王，给您介绍一下保单', title='未命名会议') == 'communication')
    record('标题含“发布会”时即使很短也按正式会议',
           minutes_writer._meeting_kind(
               {'SPEAKER_00': {'count': 1}}, 20, [], '您好', title='某新闻发布会') == 'meeting')


def test_training_requirements_section():
    print('\n[3e] 培训会议增加“培训要求”，不把要求当待办')
    from modules import minutes_writer

    class TrainingMeeting:
        id = 904
        title = '合规培训'
        date = None
        created_at = None
        duration = 600
        summary = '本次培训围绕合规销售要求展开，强调风险测评和统一宣传。'
        keywords = json.dumps([], ensure_ascii=False)
        topics = json.dumps(['培训学习', '合规审查'], ensure_ascii=False)
        sentiment = '{}'
        action_items = '[]'
        decisions = '[]'
        total_score = 90.0
        score_level = '优秀'
        location = None
        host = None
        recorder = None
        audio_path = None
        documents_dir = None

    segments = [{'speaker': 'SPEAKER_00',
                 'text': '今天的合规培训强调风险测评和统一宣传要求，所有销售人员必须遵守。',
                 'start_time': 0.0, 'end_time': 10.0}]
    body = [
        '合规确实是第1位的，我方必须严格遵守各项规定（SPEAKER_00，00:05）',
        '我方非常重视这次培训，希望能够更好地理解合规要求（SPEAKER_00，00:10）',
        '根据监管要求，我方必须在销售前对客户进行风险测评（SPEAKER_00，00:15）',
        '最后，请大家务必遵守公司的合规要求，确保每一笔销售都合规合法（SPEAKER_00，00:20）',
        '绝对安全，大家可以放心推荐给客户，必须提醒客户（SPEAKER_00，00:30）',
        '第一，必须如实告知客户投资风险第二，不得使用任何误导性表述（SPEAKER_00，00:35）',
    ]
    root = tempfile.mkdtemp(prefix='minutes_training_requirements_')
    try:
        stored = minutes_writer.write_documents(TrainingMeeting(), segments, body=body, root=root)
        minutes = open(stored['minutes'], encoding='utf-8-sig').read()
        summary = open(stored['summary'], encoding='utf-8-sig').read()
        record('培训会议正文增加“培训要求”章节',
               '## 二、培训要求' in minutes and '风险测评' in minutes and '务必' in minutes,
               minutes[:240])
        section = minutes.split('## 二、培训要求')[1].split('## 附：')[0]
        record('培训要求只收必须/禁止类，不收“非常重视/希望”表态',
               '非常重视' not in section)
        record('培训要求不收错误销售话术与多段拼接',
               '绝对安全' not in section and '第二' not in section)
        record('培训要求不冒充待办（不输出会议要求表格）',
               '## 三、会议要求' not in minutes and '| 事项 | 负责人 | 截止时间 |' not in minutes)
        record('概要与纪要的功能说明区分',
               '完整纪要与培训/会议要点见同目录《会议纪要》' in summary)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_training_chatter_is_not_action():
    print('\n[3d] 培训客套/条件规则不进入待办')
    from modules.text_analyzer import extract_meeting_insights

    chatter = [
        {'speaker': 'SPEAKER_00', 'start_time': 0.0, 'end_time': 5.0,
         'text': '是的,我们非常重视这次培训,希望能够更好地理解合规要求。'},
        {'speaker': 'SPEAKER_00', 'start_time': 5.0, 'end_time': 10.0,
         'text': '如果客户坚持购买,我们需要进行特别风险提示,并要求客户签署书面确认。'},
        {'speaker': 'SPEAKER_00', 'start_time': 10.0, 'end_time': 15.0,
         'text': '感谢主持人的讲解,我们会认真落实这些要求。'},
        {'speaker': 'SPEAKER_00', 'start_time': 15.0, 'end_time': 20.0,
         'text': '各位同事大家好,今天我们来讨论新推出的理财产品销售方案。'},
        {'speaker': 'SPEAKER_00', 'start_time': 20.0, 'end_time': 25.0,
         'text': '我们明确禁止承诺保本保收益,也禁止夸大产品收益。'},
        {'speaker': 'SPEAKER_00', 'start_time': 25.0, 'end_time': 30.0,
         'text': '我们要求大家如实告知客户投资风险。'},
    ]
    insights = extract_meeting_insights(chatter)
    actions = insights['actions']
    record('培训客套、条件规则不被当成待办', not actions, str(actions[:2]))
    record('培训中的“我们要求/明确禁止”不被当成会议决定',
           not insights['decisions'], str(insights['decisions'][:2]))

    from modules.text_analyzer import _condense
    record('应答词截断后不留下“的，/了，”碎片',
           _condense('是的,我们非常重视这次培训。', normalize_person=False, max_chars=120).startswith('我们')
           and _condense('明白了,不能隐瞒风险。', normalize_person=False, max_chars=120).startswith('不能'),
           _condense('是的,我们非常重视这次培训。', normalize_person=False, max_chars=120))

    commitment = [{'speaker': 'SPEAKER_00', 'start_time': 0.0, 'end_time': 5.0,
                   'text': '人力的问题我来协调。'}]
    valid = extract_meeting_insights(commitment)['actions']
    record('明确的第一人称承诺仍然保留',
           any('协调' in (a.get('task') or '') for a in valid), str(valid))


def test_legacy_strings_still_work():
    print('\n[4] 旧字符串条目兼容')
    from modules.text_analyzer import distill_minutes

    spoken = ('唉，李总你好，我是中国人寿的小王。现在之前王总啊给我推荐联系您啊，'
              '他之前在我这边配置了那个全家医疗险和重疾险，觉得咱们这个方案还是比较实在的。'
              '我也想跟您简单对接一下，给您做一份免费的家庭保单体检，给咱们保障啊。')
    body = distill_minutes(spoken, use_model=False)
    record('旧纯文本路径仍能归纳', bool(body) and len(body) >= 2, f'{len(body or [])} 条')
    record('旧文本路径依旧保留「我方/对方」兼容行为',
           any(('我方' in b or '对方' in b) for b in (body or [])))


def main():
    print('=' * 72)
    print('会议纪要质量回归测试')
    print('=' * 72)
    test_unified_insights()
    test_numeric_consistency()
    test_structured_minutes_document()
    test_communication_template()
    test_internal_training_stays_meeting()
    test_press_conference_stays_meeting()
    test_training_requirements_section()
    test_training_chatter_is_not_action()
    test_legacy_strings_still_work()
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print('\n' + '=' * 72)
    print(f'汇总: {passed}/{total} 通过')
    for name, ok, detail in RESULTS:
        if not ok:
            print(f'  FAIL: {name} — {detail}')
    print('=' * 72)
    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())
