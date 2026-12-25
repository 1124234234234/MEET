# -*- coding: utf-8 -*-
"""
纪要要点受约束抽取（modules/minutes_extractor.py）与人工编辑接口测试。

覆盖：
  1. 转写编号（保留原始下标/时间/说话人）、线索分块、模型输出 JSON 解析；
  2. 结论/要求逐条落回原文依据：数字被改、内容编造、疑问句、行号越界一律丢弃；
  3. 负责人/截止时间校验：模型给的不在原文就按规则兜底，第一人称归该句发言人；
  4. 合并保护：规则条目保留、人工改过（human_edited）不被覆盖、上限/去重；
  5. 后台抽取 run_extraction：合并落库并刷新纪要文档，人工确认后跳过；
  6. HTTP 接口：GET 带 extract_pending / speaker_names，PUT 编辑+确认+校验，POST /extract。

不加载任何语音/大模型（Qwen 输出用假函数注入）：
    python tests/test_minutes_extraction.py
"""
import json
import os
import re
import shutil
import sys
import tempfile
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

_TMP = tempfile.mkdtemp(prefix='minutes_extraction_test_')
os.environ['DATABASE_URL'] = 'sqlite:///' + os.path.join(_TMP, 'test.db').replace('\\', '/')
os.environ['RECORDS_ROOT'] = os.path.join(_TMP, 'records')
os.environ['ENABLE_TEXT_MODELS'] = 'false'

from app import app                      # noqa: E402
from database import db                  # noqa: E402
from models import Meeting, Transcription  # noqa: E402
from modules import minutes_extractor, minutes_writer  # noqa: E402
from modules import text_analyzer        # noqa: E402

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


SENTENCES = [
    {'speaker': 'SPEAKER_00', 'start_time': 12.0, 'end_time': 16.0,
     'text': '好，那我们今天定一下，满意度看板这个需求分两期上线。'},
    {'speaker': 'SPEAKER_01', 'start_time': 25.0, 'end_time': 31.0,
     'text': '我这边周五可以出一个可演示的版本，本版先上线查询功能。'},
    {'speaker': 'SPEAKER_00', 'start_time': 34.0, 'end_time': 41.0,
     'text': '下周三的评审由王经理负责对接演示版本，测评人由李四牵头。'},
    {'speaker': 'SPEAKER_00', 'start_time': 45.0, 'end_time': 49.0,
     'text': '企业文档自动入库目前只完成了40%，可能需要延期2周。'},
    {'speaker': 'SPEAKER_00', 'start_time': 50.0, 'end_time': 54.0,
     'text': '我们就按7天来排，月底前必须把验收报告提交上去。'},
]


# ------------------------------------------------------------------ 1. 编号 / 分块 / JSON

def test_numbering_chunks_json():
    print('\n[1] 转写编号、线索分块、模型输出解析')
    lines = minutes_extractor.build_numbered_lines(SENTENCES)
    record('每句带原始下标+时间+说话人',
           len(lines) == 5 and lines[0].startswith('[0] [00:12] SPEAKER_00: ')
           and lines[4].startswith('[4] [00:50] SPEAKER_00: '),
           lines[0][:30] if lines else '')
    record('空文本不产生行', len(minutes_extractor.build_numbered_lines(
        [{'speaker': 'A', 'text': '   '}, {'speaker': 'B', 'text': ''}])) == 0)

    plain = [f'[{i}] [00:{i:02d}] SPEAKER_00: 普通寒暄内容填充' + '啊' * 14
             for i in range(30)]
    plain[22] = '[22] [00:22] SPEAKER_00: 这件事就这样定了，下周三之前必须提交验收报告，由王经理负责。'
    chunks = minutes_extractor.select_chunks(plain, max_chars=200, max_chunks=2)
    flat = [line for chunk in chunks for line in chunk]
    numbers = [int(re.match(r'\[(\d+)\]', line).group(1)) for line in flat]
    record('转写太长时分块数封顶', 1 <= len(chunks) <= 2 and len(flat) < len(plain),
           f'{len(chunks)} 块 / {len(flat)} 行')
    record('线索密度高的块必被选中', plain[22] in flat)
    record('选中行保持原有顺序', numbers == sorted(numbers))

    prompt = minutes_extractor.build_extraction_prompt(lines)
    record('提示词包含行号、原文与 JSON 约束',
           '[0] [00:12] SPEAKER_00' in prompt and '只输出 JSON' in prompt and '"source":行号' in prompt)

    record('解析：去掉 ```json 围栏',
           minutes_extractor.parse_model_json('```json\n{"decisions": [], "actions": []}\n```')
           == {'decisions': [], 'actions': []})
    record('解析：容忍前后解释文字',
           (minutes_extractor.parse_model_json(
               '好的，结果如下：{"decisions":[{"text":"分两期上线","source":0}]} 以上供参考')
            or {}).get('decisions', [{}])[0].get('source') == 0)
    record('解析：容忍尾逗号',
           (minutes_extractor.parse_model_json('{"decisions":[{"text":"x","source":0},],}')
            or {}).get('decisions', [{}])[0].get('text') == 'x')
    record('解析：非 JSON 返回 None',
           minutes_extractor.parse_model_json('抱歉，这段内容里没有明确的决定。') is None
           and minutes_extractor.parse_model_json('') is None)


# ------------------------------------------------------------------ 2. 结论落原文

def test_decision_grounding():
    print('\n[2] 会议决定：必须有原文行号与依据')
    item = minutes_extractor._ground_decision(
        {'text': '满意度看板这个需求分两期上线', 'source': 0}, SENTENCES)
    record('合法决定保留并带说话人/时间/原文',
           bool(item) and item['speaker'] == 'SPEAKER_00' and item['time'] == 12.0
           and item['source'] == 'qwen' and '分两期上线' in item['evidence'],
           str(item)[:80] if item else 'None')
    record('去掉模型自加的前缀（会议决定：…）',
           (minutes_extractor._ground_decision(
               {'text': '会议决定：满意度看板这个需求分两期上线', 'source': 0}, SENTENCES)
            or {}).get('text') == '满意度看板这个需求分两期上线')
    record('数字被改（40%→60%）直接丢弃',
           minutes_extractor._ground_decision(
               {'text': '企业文档自动入库目前只完成了60%', 'source': 3}, SENTENCES) is None)
    record('编造原文没有的内容丢弃',
           minutes_extractor._ground_decision(
               {'text': '所有人周末去团建爬山', 'source': 0}, SENTENCES) is None)
    record('疑问句不算决定',
           minutes_extractor._ground_decision(
               {'text': '满意度看板这个需求是否分两期上线？', 'source': 0}, SENTENCES) is None)
    record('带疑问口气的“有没有办法…”不算决定',
           minutes_extractor._ground_decision(
               {'text': '有没有办法把自动入库功能拆成两期', 'source': 0}, SENTENCES) is None)
    record('把“下周三”写成“下周五”一律丢弃（中文时间说法也要对得上原文）',
           minutes_extractor._ground_decision(
               {'text': '下周五的评审由王经理负责对接演示版本', 'source': 2}, SENTENCES) is None
           and minutes_extractor._ground_decision(
               {'text': '下周三的评审由王经理负责对接演示版本', 'source': 2}, SENTENCES) is not None)
    located = minutes_extractor._ground_decision(
        {'text': '满意度看板分两期上线', 'source': 9}, SENTENCES)
    record('行号越界/缺失但内容对得上原文时，自动定位回原句',
           bool(located) and located['time'] == 12.0
           and located['speaker'] == 'SPEAKER_00',
           str(located and located['time']))
    record('行号越界且内容对不上原文 / 非对象 → 丢弃',
           minutes_extractor._ground_decision({'text': '所有人周末去团建爬山', 'source': 9}, SENTENCES) is None
           and minutes_extractor._ground_decision('满意度看板分两期上线', SENTENCES) is None)

    data = {'decisions': [
        {'text': '满意度看板这个需求分两期上线', 'source': 0},
        {'text': '满意度看板这个需求分两期上线', 'source': 0},
        {'text': '满意度看板的需求分为两期上线', 'source': 0},
    ], 'actions': []}
    out = minutes_extractor.validate_and_ground(data, SENTENCES)
    record('同一件事重复输出只留一条', len(out['decisions']) <= 1, f'{len(out["decisions"])} 条')

    many = [{'text': f'满意度看板第{i}期需求分两期上线', 'source': 0} for i in range(30)]
    many = [{'text': '满意度看板这个需求分两期上线', 'source': 0}] * 30
    out = minutes_extractor.validate_and_ground({'decisions': many, 'actions': []}, SENTENCES)
    record('决定条数不超过上限', len(out['decisions']) <= minutes_extractor.MAX_DECISIONS)


# ------------------------------------------------------------------ 3. 要求 / 负责人 / 截止时间

def test_action_grounding():
    print('\n[3] 会议要求：负责人与截止时间必须有依据')
    item = minutes_extractor._ground_action(
        {'task': '周五可以出一个可演示的版本', 'owner': '', 'deadline': '周五', 'source': 1}, SENTENCES)
    record('第一人称“我这边”归到该句发言人',
           bool(item) and item['owner'] == 'SPEAKER_01' and item['owner_source'] == 'speaker'
           and item['time'] == 25.0, str(item and item.get('owner')))
    record('原文写明的截止时间保留', bool(item) and item['deadline'] == '周五',
           item and item.get('deadline'))

    item = minutes_extractor._ground_action(
        {'task': '下周三的评审由王经理负责对接演示版本', 'owner': '赵铁柱',
         'deadline': '下周三', 'source': 2}, SENTENCES)
    record('模型编造的负责人被原文里的“由王经理负责”替换',
           bool(item) and item['owner'] == '王经理' and item['owner_source'] == 'explicit',
           str(item and item.get('owner')))
    record('显式人名负责人+截止时间', bool(item) and item['deadline'] == '下周三')

    item = minutes_extractor._ground_action(
        {'task': '月底前必须把验收报告提交上去', 'owner': '', 'deadline': '本周四', 'source': 4}, SENTENCES)
    record('模型编造的截止时间被原文规则值替换',
           bool(item) and item['deadline'] and item['deadline'] != '本周四'
           and '月底前' in item['deadline'] and '本周四' not in item['deadline'],
           str(item and item.get('deadline')))

    item = minutes_extractor._ground_action(
        {'task': '周五可以出一个可演示的版本', 'owner': '我', 'deadline': '', 'source': 1}, SENTENCES)
    record('owner=“我”不被当成人名，归该句发言人',
           bool(item) and item['owner'] == 'SPEAKER_01' and item['owner_source'] == 'speaker',
           str(item and item.get('owner')))

    item = minutes_extractor._ground_action(
        {'task': '周五可以出一个可演示的版本', 'owner': '发言人2', 'deadline': '', 'source': 1}, SENTENCES)
    record('“发言人N”归一成 SPEAKER_{N-1}',
           bool(item) and item['owner'] == 'SPEAKER_01' and item['owner_source'] == 'speaker',
           str(item and item.get('owner')))

    record('要求里的数字被改/编造内容/行号越界丢弃',
           minutes_extractor._ground_action(
               {'task': '按9天来排并把验收报告提交上去', 'source': 4}, SENTENCES) is None
           and minutes_extractor._ground_action(
               {'task': '所有人周末去团建爬山', 'source': 0}, SENTENCES) is None
           and minutes_extractor._ground_action({'task': '按9天来排并把验收报告提交上去', 'source': 99},
                                                SENTENCES) is None)
    record('要求里的中文数量被改（7天→五天）丢弃',
           minutes_extractor._ground_action(
               {'task': '按五天来排并把验收报告提交上去', 'source': 4}, SENTENCES) is None)
    record('带疑问口气的“是否有办法…”不算要求',
           minutes_extractor._ground_action(
               {'task': '立工是否有办法把自动入库功能拆成两期', 'source': 0}, SENTENCES) is None)
    record('动作里的中文时间被改（下周三→下周五）丢弃',
           minutes_extractor._ground_action(
               {'task': '下周五的评审由王经理负责对接演示版本', 'source': 2}, SENTENCES) is None)

    located = minutes_extractor._ground_action(
        {'task': '周五可以出一个可演示的版本', 'owner': 'SPEAKER_01', 'deadline': '周五'}, SENTENCES)
    record('模型漏写 source 时，按原文定位回原句并保留负责人/截止时间',
           bool(located) and located['time'] == 25.0 and located['owner'] == 'SPEAKER_01'
           and located['deadline'] == '周五',
           str(located and (located['time'], located['owner'], located['deadline'])))

    data = {'decisions': [], 'actions': [
        {'task': '月底前必须把验收报告提交上去', 'owner': '', 'deadline': '月底', 'source': 4},
        {'task': '月底前必须把验收报告提交上去', 'source': 4},
    ]}
    out = minutes_extractor.validate_and_ground(data, SENTENCES)
    record('同一件要求重复输出只留一条', len(out['actions']) == 1
           and out['actions'][0]['deadline'] in ('月底', '月底前'),
           str([a.get('deadline') for a in out['actions']]))


# 真实失败样本（115 场业绩说明会，离线 Qwen 抽取）：把业绩汇报、政策解读、问答串场
# 当成了"会议决定"或"会议要求"，导致纪要表格整页都是错的。这些句子即使逐字引用
# 原文、负责人与截止时间都能定位，也不应进入决定/要求。
_REAL115_EVIDENCE = [
    '二零二五年，长江电力顺利完成闭炉盛家旺山水电站的接机、发电和初期受托运管工作。',
    '二零二五年，泸州市公司实现利润总额两点九八亿美元，较收购初期增长百分之四十三。',
    '二零二五年，公司荣获省部行业学会科学技术奖项。',
    '目前的话呢，公司这边已经系统的组织开展了香加坝和葛洲坝扩机的前期的一个技术论证。',
    '公司呢也就把这两个扩基项目的话，也给国家能源局进行了一个专题的汇报，积极的争取纳入国家的相关规划等纳入国家规划之后，公司将可以有序的推进可言。',
    '关于这个容量调整，公司在目前正在推的主要是这个西罗渡和限街坝电站的这个容量调整。',
    '这葛洲坝扩机的总工期是六十个月，其中施工准备是九个月，主体工程四十二个月，工程完成七十九个月啊，这是扩基的一个整体的一个节奏和布局。',
    '然后这个政策也明确了，是在六三六三三号文出台之后开工的抽蓄电站呃，是由省级价格主管部门按照一审一价的原则去制定统一的一个容量电价。',
    '下面我来回答第二个问题，幺幺四号文在六三三号文的基础上，分类完善了抽血容量和价格的电价规则，增量项目，由一场议价改为一审议价，各地按照弥补同期新开工电站平均成本的原则，制定省内统一的容量电价、阴道投资主体，强化成本控制，抽取项目，通过参与电能量交易和辅助服务等获得市场收益。',
    '这个呃国网公司和南网公司签订的这个长期的供收电合同。',
    '嗯，您关注到二五年的，我们折旧费用减少，确实都是三峡有部分机组到期，它的机器设备呃相应的这个折旧减少。',
    '好，我来回答折旧的问题。',
]


def test_real_meeting_rejects_reports_and_qa():
    print('\n[3.1] 真实误抽样本：汇报/政策/问答串场不得当成决定或要求')
    sents = [{'speaker': 'SPEAKER_00', 'start_time': float(i), 'text': text}
             for i, text in enumerate(_REAL115_EVIDENCE)]
    bad_decisions, bad_actions = [], []
    for i, text in enumerate(_REAL115_EVIDENCE):
        decision = minutes_extractor._ground_decision({'text': text, 'source': i}, sents)
        action = minutes_extractor._ground_action(
            {'task': text, 'owner': '', 'deadline': '', 'source': i}, sents)
        if decision:
            bad_decisions.append(i)
        if action:
            bad_actions.append(i)
    record('业绩数据/已开展工作/政策解读：6 条全部不算会议决定', not bad_decisions, str(bad_decisions))
    record('工期/政策主体/问答串场/事实改写：6 条全部不算会议要求', not bad_actions, str(bad_actions))
    record('“我来回答…问题”串场句不算要求',
           not minutes_extractor._looks_like_action_sentence('下面我来回答第二个问题，幺幺四号文在六三三号文的基础上。'))
    record('真决定/真承诺/明确分派仍能通过语义门',
           minutes_extractor._looks_like_decision_sentence('好，那我们今天定一下，满意度看板这个需求分两期上线。')
           and minutes_extractor._looks_like_action_sentence('我这边周五可以出一个可演示的版本，本版先上线查询功能。')
           and minutes_extractor._looks_like_action_sentence('王经理负责对接演示版本'))
    item = minutes_extractor._ground_action(
        {'task': '周五可以出一个可演示的版本', 'owner': 'SPEAKER_03', 'deadline': '周五', 'source': 1}, SENTENCES)
    record('不是本句发言人的 SPEAKER 编号不能当负责人；来自本人承诺的才保留',
           bool(item) and item['owner'] == 'SPEAKER_01' and item['owner_source'] == 'speaker',
           str(item and (item.get('owner'), item.get('owner_source'))))

    # 第二轮重跑 115 时仍漏过的 2 句：全句散落着“我/我们 + 争取/尽快”，但都不是承诺
    round2 = [
        '三峡水库来水总量不低于四千八百亿立方米情况下，且年内来水分布有利于发电的情况下，'
        '六座电站争取完成三千零六十亿千瓦时的发电目标，我实际为股东创造稳定回报具体的举措。',
        '那么还有部分的电站呢还在协商的过程中，我们也在积极的推进，尽量的争取去把这个长期的合同尽快的签订下来。',
    ]
    sents2 = [{'speaker': 'SPEAKER_03', 'start_time': float(i), 'text': text}
              for i, text in enumerate(round2)]
    leaked = []
    for i, text in enumerate(round2):
        decision = minutes_extractor._ground_decision({'text': text, 'source': i}, sents2)
        action = minutes_extractor._ground_action(
            {'task': text, 'owner': '', 'deadline': '尽快', 'source': i}, sents2)
        if decision or action:
            leaked.append(i)
    record('重跑仍漏过的 2 句业绩展望/进行时陈述也不再算决定或要求', not leaked, str(leaked))
    record('“发电目标/我们也在积极推进…尽快签订”语义门直接拒绝',
           not minutes_extractor._looks_like_action_sentence(round2[0])
           and not minutes_extractor._looks_like_action_sentence(round2[1]))
    record('同一小句内“我+可以/会/尽快/认领动作”仍算承诺，全句散落不算',
           minutes_extractor._looks_like_action_sentence('我这边周五可以出一个可演示的版本。')
           and minutes_extractor._looks_like_action_sentence('大家尽快完成验收。')
           and minutes_extractor._looks_like_action_sentence('我明天提交报告。')
           and not minutes_extractor._looks_like_action_sentence('我们也在积极的推进，争取尽快完成。'))

    # 第三轮（116 场国新办发布会实跑）：把“奠定了坚实的基础”里的“定了”当成拍板，
    # 把过去时政策陈述当成会议决定。
    round3 = ('二零二四年，中国出台了官法当最惠国待遇、贸易救济措施等世贸规则等有条规定'
              '提升为法律定中国关税，以世贸规则同盟共振，为高水开放奠定了坚实的基础。')
    record('“奠定了”里的“定了”不算拍板；过去时政策陈述不算会议决定',
           not minutes_extractor._looks_like_decision_sentence(round3)
           and not minutes_extractor._looks_like_action_sentence(round3))
    record('“规定了/未同意/未批准”不算决定；“会议定了/同意/批准”仍算',
           not minutes_extractor._looks_like_decision_sentence('新规规定了报销标准。')
           and not minutes_extractor._looks_like_decision_sentence('对方未同意这个方案。')
           and not minutes_extractor._looks_like_decision_sentence('该事项尚未批准。')
           and minutes_extractor._looks_like_decision_sentence('会议定了，就这么办。')
           and minutes_extractor._looks_like_decision_sentence('会议同意按新方案执行。')
           and minutes_extractor._looks_like_decision_sentence('会议批准了预算调整。'))


# ------------------------------------------------------------------ 4. 合并保护

def test_merge_and_coerce():
    print('\n[4] 合并：规则条目保留、人工修改不被覆盖')
    existing = ['满意度看板这个需求分两期上线', {'text': '旧规则结论'}]
    incoming = [{'text': '满意度看板这个需求分两期上线', 'speaker': 'SPEAKER_00', 'time': 12.0,
                 'evidence': SENTENCES[0]['text'], 'source': 'qwen'},
                {'text': '月底前必须把验收报告提交上去', 'speaker': 'SPEAKER_00', 'time': 50.0,
                 'evidence': SENTENCES[4]['text'], 'source': 'qwen'}]
    merged, added = minutes_extractor.merge_items(existing, incoming, 'decisions')
    first = merged[0]
    record('旧字符串条目转成对象且只补依据字段',
           isinstance(first, dict) and first.get('text') == '满意度看板这个需求分两期上线'
           and first.get('evidence') == SENTENCES[0]['text'] and first.get('time') == 12.0,
           str(first)[:80])
    record('新增条目计数正确并带 human_edited=False',
           added == 1 and merged[2].get('human_edited') is False, f'added={added}')
    record('原文的旧条目原样保留', merged[1] == {'text': '旧规则结论'})

    existing = [{'text': '人工改写后的决定', 'human_edited': True, 'time': 5.0}]
    merged, added = minutes_extractor.merge_items(
        existing, [{'text': '人工改写后的决定（模型版本）', 'speaker': 'SPEAKER_00', 'time': 12.0}], 'decisions')
    record('人工改过的条目文本不被覆盖，只补缺失字段',
           merged[0]['text'] == '人工改写后的决定' and merged[0].get('speaker') == 'SPEAKER_00'
           and merged[0]['time'] == 5.0 and added == 0, str(merged[0])[:80])

    existing = [{'task': '月底前必须把验收报告提交上去', 'owner': '王经理', 'deadline': '月底'}]
    merged, added = minutes_extractor.merge_items(
        existing, [{'task': '把验收报告提交上去', 'owner': '李四', 'owner_source': 'explicit',
                    'deadline': '本周四', 'evidence': '原文'}], 'actions')
    record('旧要求已有的负责人/截止时间不被模型覆盖',
           merged[0]['owner'] == '王经理' and merged[0]['deadline'] == '月底' and added == 0,
           str(merged[0])[:90])

    words = ['采购', '盘点', '培训', '巡检', '部署', '归档', '评审', '回访', '调度', '签署',
             '排班', '报销', '招聘', '加固', '迁移', '清理', '编译', '联调', '翻译', '校对',
             '复核', '入库', '出库', '识别', '备份']
    many = [{'task': f'{w}事项{i}号{words[(i + 13) % len(words)]}核对', 'source': 'qwen'}
            for i, w in enumerate(words)]
    merged, added = minutes_extractor.merge_items([], many, 'actions')
    record('要求合并后不超过上限', len(merged) == minutes_extractor.MAX_ACTIONS and added == 10,
           f'{len(merged)} 条')
    record('判断人工修改', minutes_extractor._has_human_edits([{'text': 'a'}]) is False
           and minutes_extractor._has_human_edits([{'text': 'a', 'human_edited': True}]) is True)


# ------------------------------------------------------------------ 5. 抽取（假模型注入）

def test_extract_with_fake_model():
    print('\n[5] extract_structured_items：模型输出校验与降级')
    record('空转写直接返回空结果',
           minutes_extractor.extract_structured_items([], use_model=True)
           == {'decisions': [], 'actions': [], 'dropped': 0, 'chunks': 0})
    record('use_model=False 返回 None（调用方保留规则版）',
           minutes_extractor.extract_structured_items(SENTENCES, use_model=False) is None)

    raw = ('```json\n{"decisions":[{"text":"满意度看板这个需求分两期上线","source":0},'
           '{"text":"所有人都去团建爬山","source":0}],'
           '"actions":[{"task":"周五可以出一个可演示的版本","owner":"","deadline":"周五","source":1},'
           '{"task":"按9天来排并提交验收报告","owner":"","deadline":"9天","source":4}]}\n```')
    orig = (minutes_extractor._generate_json, text_analyzer._segment_sentences,
            text_analyzer.get_qwen_model, text_analyzer.text_models_enabled)
    try:
        minutes_extractor._generate_json = lambda model, tokenizer, prompt: raw
        text_analyzer._segment_sentences = lambda segments: list(segments)
        text_analyzer.get_qwen_model = lambda: (object(), object())
        text_analyzer.text_models_enabled = lambda: True
        out = minutes_extractor.extract_structured_items(SENTENCES, use_model=True)
    finally:
        (minutes_extractor._generate_json, text_analyzer._segment_sentences,
         text_analyzer.get_qwen_model, text_analyzer.text_models_enabled) = orig

    record('模型输出经校验：保留 1 决定 1 要求，丢弃 2 条',
           bool(out) and len(out['decisions']) == 1 and len(out['actions']) == 1
           and out['dropped'] == 2 and out['chunks'] >= 1, str(out and {k: out[k] for k in ('dropped', 'chunks')}))
    gl = '9天' if out and out['actions'] and out['actions'][0].get('text') == '按9天来排并提交验收报告' else ''
    record('要求里的 9天 被丢弃（原文是 7天）', bool(out) and not gl)

    record('模型不可用时返回 None（不抛异常）',
           minutes_extractor.extract_structured_items(SENTENCES, use_model=True) is None)


# ------------------------------------------------------------------ 6. 数据库与接口

def _seed():
    with app.app_context():
        db.create_all()
        meeting = Meeting(title='纪要要点抽取测试', date=datetime.now(), duration=80,
                          status='finished', summary='测试摘要', keywords='[]', topics='[]',
                          decisions=json.dumps(['旧规则决定：满意度看板这个需求分两期上线']),
                          action_items=json.dumps([{'task': '月底前必须把验收报告提交上去',
                                                    'owner': '', 'deadline': ''}]))
        db.session.add(meeting)
        db.session.commit()
        meeting_id = meeting.id
        for seg in SENTENCES:
            db.session.add(Transcription(meeting_id=meeting_id, speaker=seg['speaker'],
                                         text=seg['text'], start_time=seg['start_time'],
                                         end_time=seg['end_time'], language='zh'))
        db.session.commit()
        return meeting_id


def test_run_extraction(meeting_id):
    print('\n[6] run_extraction：以校验后的模型结果为准 + 刷新文档 + 人工确认保护')
    fake = {'decisions': [
                {'text': '满意度看板这个需求分两期上线', 'speaker': 'SPEAKER_00', 'time': 12.0,
                 'evidence': SENTENCES[0]['text'], 'source': 'qwen'},
            ], 'actions': [
                {'task': '周五可以出一个可演示的版本', 'owner': 'SPEAKER_01', 'owner_source': 'speaker',
                 'deadline': '周五', 'speaker': 'SPEAKER_01', 'time': 25.0,
                 'evidence': SENTENCES[1]['text'], 'source': 'qwen'},
                {'task': '月底前必须把验收报告提交上去', 'owner': '', 'owner_source': '',
                 'deadline': '月底前', 'speaker': 'SPEAKER_00', 'time': 50.0,
                 'evidence': SENTENCES[4]['text'], 'source': 'qwen'},
            ], 'dropped': 1, 'chunks': 1}
    orig = minutes_extractor.extract_structured_items
    try:
        minutes_extractor.extract_structured_items = lambda segments, use_model=True: fake
        stats = minutes_extractor.run_extraction(meeting_id, use_model=True)
    finally:
        minutes_extractor.extract_structured_items = orig

    with app.app_context():
        meeting = db.session.get(Meeting, meeting_id)
        decisions = json.loads(meeting.decisions or '[]')
        actions = json.loads(meeting.action_items or '[]')
        docs_dir = meeting.documents_dir
    record('run_extraction 成功返回统计（结果以模型校验后为准）',
           bool(stats) and stats.get('changed') is True and stats['decisions']['added'] == 1
           and stats['actions']['added'] == 2 and stats['dropped'] == 1, str(stats))
    record('规则版决定被模型校验后的决定替换，带原文依据',
           len(decisions) == 1 and isinstance(decisions[0], dict)
           and decisions[0].get('evidence') == SENTENCES[0]['text']
           and decisions[0].get('source') == 'qwen', str(decisions[0])[:80])
    record('新要求带负责人/截止时间/依据',
           any(a.get('owner') == 'SPEAKER_01' and a.get('deadline') == '周五'
               and a.get('evidence') == SENTENCES[1]['text'] for a in actions if isinstance(a, dict)))
    record('要求以模型校验结果为准：旧的规则条目被替换，不再混入',
           len(actions) == 2 and all(a.get('source') == 'qwen' for a in actions if isinstance(a, dict))
           and any(a.get('task') == '月底前必须把验收报告提交上去' and a.get('deadline') == '月底前'
                   for a in actions if isinstance(a, dict)),
           str([a.get('task') for a in actions])[:80])

    minutes_path = os.path.join(docs_dir or '', minutes_writer.MINUTES_NAME)
    minutes_text = open(minutes_path, encoding='utf-8').read() if os.path.exists(minutes_path) else ''
    record('抽取后重新生成纪要文档，带“依据”与负责人',
           '依据：' in minutes_text and 'SPEAKER_01' not in minutes_text
           and '发言人2' in minutes_text and '周五' in minutes_text,
           f'{minutes_path} exists={os.path.exists(minutes_path)}')

    # 模型输出全部无法解析：保留现有要点，不清空
    orig = minutes_extractor.extract_structured_items
    try:
        minutes_extractor.extract_structured_items = lambda segments, use_model=True: {
            'decisions': [], 'actions': [], 'dropped': 2, 'chunks': 2, 'invalid_chunks': 2}
        failed = minutes_extractor.run_extraction(meeting_id, use_model=True)
    finally:
        minutes_extractor.extract_structured_items = orig
    with app.app_context():
        kept = json.loads(db.session.get(Meeting, meeting_id).action_items or '[]')
    record('模型全部解析失败时保留原要点，不清空', failed is None and len(kept) == 2, str(failed))

    # 模型有效返回空结果：旧的机器条目被清掉（“宁可漏也不误记”）
    orig = minutes_extractor.extract_structured_items
    try:
        minutes_extractor.extract_structured_items = lambda segments, use_model=True: {
            'decisions': [], 'actions': [], 'dropped': 0, 'chunks': 1}
        emptied = minutes_extractor.run_extraction(meeting_id, use_model=True)
    finally:
        minutes_extractor.extract_structured_items = orig
    with app.app_context():
        meeting = db.session.get(Meeting, meeting_id)
        empty_dec = json.loads(meeting.decisions or '[]')
        empty_act = json.loads(meeting.action_items or '[]')
    record('模型确认没有决定/要求时清掉旧的机器条目',
           bool(emptied) and emptied.get('changed') is True and empty_dec == [] and empty_act == [],
           str(emptied))

    # 人工确认后，后台抽取应跳过（不覆盖）
    with app.app_context():
        meeting = db.session.get(Meeting, meeting_id)
        meeting.minutes_confirmed_at = datetime.now()
        db.session.commit()
    orig = minutes_extractor.extract_structured_items
    called = {'n': 0}

    def _should_not_run(segments, use_model=True):
        called['n'] += 1
        return fake

    try:
        minutes_extractor.extract_structured_items = _should_not_run
        skipped = minutes_extractor.run_extraction(meeting_id, use_model=True)
    finally:
        minutes_extractor.extract_structured_items = orig
    record('人工确认后 run_extraction 跳过且不改动',
           skipped == {'skipped': 'confirmed'} and called['n'] == 0, str(skipped))


def test_candidates_and_strict_fields():
    print('\n[8] 长会议候选句、负责人/截止时间收紧、候选全覆盖')
    lines = [f'[{i}] [00:{i:02d}] SPEAKER_00: 这是一句普通陈述内容{i}' for i in range(0, 30)]
    lines[10] = '[10] [00:10] SPEAKER_00: 会上决定了满意度看板分两期上线'
    lines[11] = '[11] [00:11] SPEAKER_01: 好的我来跟进这件事'
    lines[12] = '[12] [00:12] SPEAKER_01: 下周三之前完成初版'
    lines[20] = '[20] [00:20] SPEAKER_02: 随便聊聊天气'
    cand = minutes_extractor.select_candidate_lines(lines)
    joined_cand = '\n'.join(cand)
    record('候选句保留线索句与前后各一句上下文，无关句不入选',
           all(tag in joined_cand for tag in ('[9] ', '[10] ', '[11] ', '[12] ', '[13] ')) and '[20]' not in joined_cand,
           f'{len(cand)} lines')
    record('候选按原顺序排列', [l.split(']')[0] + ']' for l in cand] ==
           sorted([l.split(']')[0] + ']' for l in cand], key=lambda s: int(s.strip('[]'))))
    chunks = minutes_extractor.select_chunks(lines, max_chars=200, max_chunks=1)
    record('候选分块超出预算时仍只取 max_chunks 块', len(chunks) == 1, f'{len(chunks)} chunks')

    many = [f'[{i}] [03:{i % 60:02d}] SPEAKER_00: 第{i}项，我负责在{i % 29}号前完成销售数据核对与报告提交工作安排'
            for i in range(0, 240)]
    chunks = minutes_extractor.select_chunks(many, max_chars=1800, max_chunks=12)
    flat = '\n'.join('\n'.join(c) for c in chunks)
    record('长会议候选句在预算内全覆盖、不丢弃候选',
           all(f'[{i}] ' in flat for i in range(0, 240, 3)) and len(chunks) <= 12,
           f'{len(chunks)} chunks / 240 lines')
    record('候选分块保留原行号', '[239] ' in flat and '[0] ' in flat)

    # extract_structured_items 按 Config 预算调用模型（>4 块时不再是固定挑 4 块）
    from modules import text_analyzer
    from config import Config
    sents = [{'speaker': 'SPEAKER_00', 'start_time': i * 3.0, 'end_time': i * 3.0 + 2.0,
              'text': f'第{i}项，我负责在{i % 29}号前完成销售数据核对与报告提交工作安排'} for i in range(0, 160)]
    calls = {'n': 0}
    orig = (text_analyzer._segment_sentences, text_analyzer.get_qwen_model,
            text_analyzer.text_models_enabled, minutes_extractor._generate_json)
    try:
        text_analyzer._segment_sentences = lambda segs: sents
        text_analyzer.get_qwen_model = lambda: (object(), object())
        text_analyzer.text_models_enabled = lambda: True

        def _fake_gen(model, tokenizer, prompt):
            calls['n'] += 1
            return '{"decisions":[],"actions":[]}'

        minutes_extractor._generate_json = _fake_gen
        out = minutes_extractor.extract_structured_items([{'text': 'x'}], use_model=True)
    finally:
        (text_analyzer._segment_sentences, text_analyzer.get_qwen_model,
         text_analyzer.text_models_enabled, minutes_extractor._generate_json) = orig
    expected = len(minutes_extractor.select_chunks(
        minutes_extractor.build_numbered_lines(sents),
        max_chars=Config.EXTRACT_CHUNK_CHARS, max_chunks=Config.EXTRACT_MAX_CHUNKS))
    record('所有候选分块都送模型（不是只挑线索最密的前 4 块）',
           bool(out) and out.get('chunks') == expected and calls['n'] == expected and expected > 4,
           f'chunks={out and out.get("chunks")} calls={calls["n"]} expected={expected}')

    # 负责人：只认说话人编号或处于指派语境的人名，不认机构泛称/普通词
    policy_sentence = ('然后这个政策也明确了，是在六三六三三号文出台之后开工的抽蓄电站，'
                       '是由省级价格主管部门按照一审一价的原则去制定统一的一个容量电价。')
    schedule_sentence = '这葛洲坝扩机的总工期是六十个月，其中施工准备是九个月，主体工程四十二个月。'
    fake_sents = [{'speaker': 'SPEAKER_00', 'text': policy_sentence},
                  {'speaker': 'SPEAKER_00', 'text': schedule_sentence}]
    owner, src = minutes_extractor._resolve_owner('省级价格主管部门', policy_sentence, 'SPEAKER_00', fake_sents)
    record('机构泛称（省级价格主管部门）不当负责人', owner == '' and src == '', f'{owner}/{src}')
    owner, src = minutes_extractor._resolve_owner('其中施工', schedule_sentence, 'SPEAKER_00', fake_sents)
    record('普通词（其中施工）不当负责人', owner == '' and src == '', f'{owner}/{src}')
    owner, src = minutes_extractor._resolve_owner(
        '赵铁柱', '下周三的评审由王经理负责对接演示版本', 'SPEAKER_01', fake_sents)
    record('原文“由王经理负责”里的人名被采用', owner == '王经理' and src == 'explicit', f'{owner}/{src}')
    owner, src = minutes_extractor._resolve_owner('', '王经理负责把方案改好', 'SPEAKER_01', fake_sents)
    record('模型没给负责人时能从“王经理负责”里识别', owner == '王经理' and src == 'explicit', f'{owner}/{src}')
    owner, src = minutes_extractor._resolve_owner('', policy_sentence, 'SPEAKER_00', fake_sents)
    record('机构作主语的句子不会硬安负责人', owner == '' and src == '', f'{owner}/{src}')

    # 截止时间：只认原文明确说出的时间；纯工期/时长不算
    record('规则兜底只留“月底前”，丢掉“7天”工期',
           minutes_extractor._resolve_deadline('本周四', '我们就按7天来排，月底前必须把验收报告提交上去。') == '月底前')
    record('纯工期（60个月、9个月）不当截止时间',
           minutes_extractor._resolve_deadline('60个月、9个月', schedule_sentence) == '',
           repr(minutes_extractor._resolve_deadline('60个月、9个月', schedule_sentence)))
    record('原文没有的时间编不出来',
           minutes_extractor._resolve_deadline('下周五', '周五交报告就行') == '周五',
           repr(minutes_extractor._resolve_deadline('下周五', '周五交报告就行')))
    record('“3月15日”这类日期保留',
           minutes_extractor._resolve_deadline('3月15日', '请在3月15日之前提交材料') == '3月15日')
    record('真实例句里编造的“60个月、9个月”被清空',
           minutes_extractor._resolve_deadline('', schedule_sentence) == '',
           repr(minutes_extractor._resolve_deadline('', schedule_sentence)))


def test_http_api(meeting_id):
    print('\n[7] HTTP 接口：编辑/确认/说话人改名/重新抽取')
    client = app.test_client()

    resp = client.get(f'/api/meetings/{meeting_id}')
    data = resp.get_json() or {}
    detail = data.get('data') or {}
    record('GET 详情带 extract_pending 与 speaker_names',
           resp.status_code == 200 and detail.get('extract_pending') is False
           and detail.get('speaker_names') == {}, str({k: detail.get(k) for k in ('extract_pending', 'speaker_names')}))

    payload = {
        'decisions': [
            {'text': '满意度看板这个需求分两期上线', 'time': 12.0, 'speaker': 'SPEAKER_00',
             'evidence': SENTENCES[0]['text'], 'source': 'qwen'},
            '月底前必须把验收报告提交上去',
        ],
        'action_items': [
            {'task': '周五可以出一个可演示的版本', 'owner': 'SPEAKER_01', 'owner_source': 'speaker',
             'deadline': '周五', 'speaker': 'SPEAKER_01', 'time': 25.0, 'evidence': SENTENCES[1]['text']},
        ],
        'speaker_names': {'SPEAKER_00': ' 张经理 ', 'SPEAKER_01': '李工', 'SPEAKER_09': ''},
    }
    resp = client.put(f'/api/meetings/{meeting_id}', json=payload)
    body = resp.get_json() or {}
    saved = body.get('data') or {}
    record('PUT 保存编辑成功且人工条目标记 human_edited',
           resp.status_code == 200 and len(saved.get('decisions') or []) == 2
           and isinstance(saved['decisions'][1], dict)
           and saved['decisions'][1].get('human_edited') is True
           and saved['decisions'][0].get('time') == 12.0,
           str([d.get('text') if isinstance(d, dict) else d for d in saved.get('decisions', [])])[:70])
    record('说话人改名去空白、空值忽略',
           saved.get('speaker_names') == {'SPEAKER_00': '张经理', 'SPEAKER_01': '李工'},
           str(saved.get('speaker_names')))
    record('修改要点后自动取消此前的确认', saved.get('minutes_confirmed_at') is None)

    docs_dir = saved.get('documents_dir') or ''
    minutes_path = os.path.join(docs_dir, minutes_writer.MINUTES_NAME)
    minutes_text = open(minutes_path, encoding='utf-8').read() if os.path.exists(minutes_path) else ''
    record('保存后文档刷新：用改名后的发言人并带原文依据',
           '张经理' in minutes_text and '李工' in minutes_text and '依据：' in minutes_text
           and '[00:12] 张经理' in minutes_text, f'{len(minutes_text)} 字')

    resp = client.put(f'/api/meetings/{meeting_id}', json={'minutes_confirmed': True})
    saved = (resp.get_json() or {}).get('data') or {}
    record('PT 确认成功写入 minutes_confirmed_at',
           resp.status_code == 200 and bool(saved.get('minutes_confirmed_at')),
           str(saved.get('minutes_confirmed_at')))
    resp = client.put(f'/api/meetings/{meeting_id}', json={'title': '只改标题'})
    saved = (resp.get_json() or {}).get('data') or {}
    record('只改标题不会丢说话人改名或取消确认',
           resp.status_code == 200 and saved.get('speaker_names') == {'SPEAKER_00': '张经理', 'SPEAKER_01': '李工'}
           and bool(saved.get('minutes_confirmed_at')))

    resp = client.post(f'/api/meetings/{meeting_id}/extract')
    record('已人工确认的会议拒绝重新抽取（409）',
           resp.status_code == 409 and '确认' in (resp.get_json() or {}).get('message', ''),
           str((resp.get_json() or {}).get('message')))

    record('非法 speaker_names 键返回 400',
           client.put(f'/api/meetings/{meeting_id}', json={'speaker_names': {'张三': '张经理'}}).status_code == 400)
    record('decision 非数组返回 400',
           client.put(f'/api/meetings/{meeting_id}', json={'decisions': '不是数组'}).status_code == 400)
    record('action_items 超过 30 条返回 400',
           client.put(f'/api/meetings/{meeting_id}', json={'action_items': [{'task': '做'}] * 31}).status_code == 400)
    record('空任务被忽略（不写成空条目）',
           (client.put(f'/api/meetings/{meeting_id}', json={'action_items': [{'task': '  '}]})
            .get_json() or {}).get('data', {}).get('action_items') == [])
    record('非对象请求体返回 400',
           client.put(f'/api/meetings/{meeting_id}', data='[]', content_type='application/json').status_code == 400)

    # 取消确认后用假调度器验证 POST /extract 入口
    with app.app_context():
        meeting = db.session.get(Meeting, meeting_id)
        record('人工确认后 PUT decisions 仍可保存（human_edited）',
               bool(meeting and json.loads(meeting.decisions or '[]')[0].get('human_edited')) is True)
    resp = client.put(f'/api/meetings/{meeting_id}', json={'minutes_confirmed': False})
    record('取消确认可成功', resp.status_code == 200
           and ((resp.get_json() or {}).get('data') or {}).get('minutes_confirmed_at') is None)

    orig_schedule = minutes_extractor.schedule_extraction
    orig_pending = minutes_extractor.is_extraction_pending
    calls = {}

    def _fake_schedule(mid, wait_for_refinement=True, delay=0.0, use_model=True):
        calls['args'] = (mid, wait_for_refinement)
        return True

    try:
        minutes_extractor.schedule_extraction = _fake_schedule
        minutes_extractor.is_extraction_pending = lambda mid: True
        resp = client.post(f'/api/meetings/{meeting_id}/extract')
        body = resp.get_json() or {}
        record('POST /extract 排入后台抽取并返回待抽取状态',
               resp.status_code == 200 and body.get('data', {}).get('extract_pending') is True
               and calls.get('args') == (meeting_id, False), str(body.get('message')))
        detail = (client.get(f'/api/meetings/{meeting_id}').get_json() or {}).get('data') or {}
        record('抽取进行中 GET 详情 extract_pending=True', detail.get('extract_pending') is True)
    finally:
        minutes_extractor.schedule_extraction = orig_schedule
        minutes_extractor.is_extraction_pending = orig_pending

    resp = client.post('/api/meetings/999999/extract')
    record('不存在的会议返回 404', resp.status_code == 404)


def main():
    print('=' * 72)
    print('纪要要点受约束抽取 / 人工编辑接口 测试')
    print('=' * 72)
    for func in (test_numbering_chunks_json, test_decision_grounding, test_action_grounding,
                 test_real_meeting_rejects_reports_and_qa,
                 test_merge_and_coerce, test_extract_with_fake_model,
                 test_candidates_and_strict_fields):
        try:
            func()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            record(func.__name__, False, f'异常: {exc}')
    try:
        meeting_id = _seed()
        test_run_extraction(meeting_id)
        test_http_api(meeting_id)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        record('数据库与接口测试', False, f'异常: {exc}')

    shutil.rmtree(_TMP, ignore_errors=True)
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
