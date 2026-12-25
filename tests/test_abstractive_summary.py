# -*- coding: utf-8 -*-
"""
长会议「抽象式摘要 + 事实门」测试（modules/text_analyzer.py，不加载大模型）。

覆盖：
  1. _build_abstractive_material：标题 + 章节名 + 覆盖要点 + 问答问题（截断 60 字 / 最多 6 个）；
  2. _clean_abstractive_summary：去代码块/“摘要：”前缀/换行；删材料没有的“今日”与编造日期；
     材料里有的日期保留；材料里有的模糊时间词不删；
  3. _verify_abstractive_summary 事实门：
     - 好摘要通过；
     - 编造的机构名（“中国政府新闻办公室”）→ 拦；
     - 口语/第一人称（“我们”“谢谢”）→ 拦；
     - 材料没有的模糊时间（“今日”）→ 拦；
     - 材料没有的评价词（“最大”）→ 拦；
     - 材料没有的数字/单位（7.3% 改成 8.5%）→ 拦；
     - 过短 / 过长 → 拦；
  4. _summarize_long_abstractive：模型输出好 → 返回清理后的摘要；分点/标题、编造机构 → None；
     空输出 → None；
  5. generate_summary 长会议分支的顺序：先抽象式，抽象式不过门才走证据式。

运行：python tests/test_abstractive_summary.py
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

import modules.text_analyzer as ta  # noqa: E402

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


TITLE = '国务院新闻办介绍中国加入世贸组织25周年新闻发布会（73分钟）'
OUTLINE = {
    'chapters': [
        {'title': '发布会开场'},
        {'title': '开放与市场'},
        {'title': '外贸与世贸组织'},
    ],
    'qa': [
        {'question': '中国如何维护以世贸组织为核心的多边贸易体制？'},
        {'question': '关税发挥了怎样的作用？'},
        {'question': '中国以开放促改革促发展取得了哪些进展？'},
        {'question': '在跨境贸易安全与便利方面积累了哪些经验？'},
        {'question': '知识产权保护方面有何举措？'},
        {'question': '未来将如何扩大开放？'},
        {'question': '第七个问题不应进入材料'},
    ],
}
DIGEST = (
    '商务部有关负责人介绍，中国加入世贸组织25年来，关税总水平从15.3%降至7.3%。'
    '海关总署有关负责人表示，中国货物贸易规模不断扩大。'
    '市场监管总局介绍，中国加强知识产权保护，推动构建多方式保护体系。'
    '国务院新闻办介绍，中国将坚持多边主义，维护以世贸组织为核心的多边贸易体制。'
)
GOOD = (
    '国务院新闻办公室举行新闻发布会，介绍中国加入世界贸易组织25周年的相关情况。'
    '会上，有关负责人介绍了中国货物贸易规模扩大、关税总水平从15.3%降至7.3%以及知识产权保护等情况，并回答记者提问。'
    '有关负责人表示，中国将坚持多边主义，维护以世贸组织为核心的多边贸易体制。'
)
FULL_TEXT = '会议转写全文。' + DIGEST + '答记者问环节，媒体记者围绕关税、知识产权保护等提问。'


def _material():
    return ta._build_abstractive_material(TITLE, OUTLINE, DIGEST)


def test_build_material():
    print('\n[1] 摘要材料拼装')
    material = _material()
    record('含标题', '【会议标题】' + TITLE in material)
    record('含章节名', '【会议栏目（按时间顺序）】发布会开场、开放与市场、外贸与世贸组织' in material)
    record('含关键原句', '【会议关键原句' in material and '15.3%' in material)
    record('问答问题最多 6 个（第 7 个被丢）', '知识产权保护方面有何举措' in material and '第七个问题不应进入材料' not in material)
    long_q = {'chapters': [], 'qa': [{'question': '问' * 80}]}
    material2 = ta._build_abstractive_material('标题', long_q, '要点')
    record('单个问题截断到 60 字', ('问' * 60) in material2 and ('问' * 61) not in material2)
    record('无章节/无问答也能生成', '【会议标题】标题' in ta._build_abstractive_material('标题', None, '要点'))


def test_clean():
    print('\n[2] 模型输出清理')
    material = _material()
    raw = '```\n摘要：国务院新闻办于今日举行新闻发布会，介绍中国加入世界贸易组织25周年的相关情况。\n```'
    cleaned = ta._clean_abstractive_summary(raw, material)
    record('去代码块与“摘要：”前缀', cleaned.startswith('国务院新闻办') and '```' not in cleaned and '摘要：' not in cleaned)
    record('删材料没有的“今日”', '今日' not in cleaned and '举行新闻发布会' in cleaned)
    raw = '国务院新闻办公室于2024年1月20日举行新闻发布会，介绍中国加入世界贸易组织25周年的相关情况。'
    cleaned = ta._clean_abstractive_summary(raw, material)
    record('删材料没有的编造日期（连“于”一起删）', '2024年' not in cleaned and '1月20日' not in cleaned, cleaned)
    record('删日期后不留病句“于举行”', '于举行' not in cleaned and cleaned.startswith('国务院新闻办公室举行'), cleaned)
    raw = '国务院新闻办于2024年1月20日举行新闻发布会。'
    cleaned = ta._clean_abstractive_summary(raw, '会议于2024年1月20日召开。' + material)
    record('材料里有的日期保留', '2024年1月20日' in cleaned, cleaned)
    cleaned = ta._clean_abstractive_summary('今日举行发布会。', '今日举行发布会。' + material)
    record('材料里有的“今日”不删', cleaned.startswith('今日'), cleaned)
    cleaned = ta._clean_abstractive_summary('会议。\n\n内容  第二行', material)
    record('去换行与多余空白', '\n' not in cleaned and '  ' not in cleaned, cleaned)


def test_gate():
    print('\n[3] 抽象式摘要事实门')
    material = _material()
    ok, reason = ta._verify_abstractive_summary(GOOD, material, FULL_TEXT, max_length=300)
    record('好摘要通过事实门', ok, reason)
    bad_org = GOOD.replace('国务院新闻办公室举行', '中国政府新闻办公室举行')
    ok, reason = ta._verify_abstractive_summary(bad_org, material, FULL_TEXT, max_length=300)
    record('编造机构名被拦', (not ok) and '机构名' in reason, reason)
    ok, reason = ta._verify_abstractive_summary(GOOD + '谢谢。', material, FULL_TEXT, max_length=300)
    record('口语“谢谢”被拦', (not ok) and '口语' in reason, reason)
    ok, reason = ta._verify_abstractive_summary(GOOD.replace('举行', '今日举行'), material, FULL_TEXT, max_length=300)
    record('材料没有的“今日”被拦', (not ok) and '时间词' in reason, reason)
    ok, reason = ta._verify_abstractive_summary(GOOD + '这是最大的一次发布会。', material, FULL_TEXT, max_length=300)
    record('材料没有的“最大”被拦', (not ok) and '评价词' in reason, reason)
    bad_num = GOOD.replace('7.3%', '8.5%')
    ok, reason = ta._verify_abstractive_summary(bad_num, material, FULL_TEXT, max_length=300)
    record('数字被改（7.3%→8.5%）被拦', (not ok) and '数字' in reason, reason)
    ok, reason = ta._verify_abstractive_summary('国务院新闻办举行新闻发布会。', material, FULL_TEXT, max_length=300)
    record('过短被拦', (not ok) and '过短' in reason, reason)
    ok, reason = ta._verify_abstractive_summary(GOOD * 4, material, FULL_TEXT, max_length=300)
    record('过长被拦', (not ok) and '过长' in reason, reason)
    # 116 场实测：模型凭“记忆”给发布会补了 2023 年 1 月 18 日，且“中国政府新闻办公室”写错 —— 均要拦
    real_bad = (
        '中国政府新闻办公室于2023年1月18日举行新闻发布会，介绍中国加入世界贸易组织25周年的相关情况。'
        '发言人李成介绍了中国在货物贸易顺差、关税政策、对外开放等方面取得的成就。'
    )
    ok, reason = ta._verify_abstractive_summary(real_bad, material, FULL_TEXT, max_length=300)
    record('实测坏样例（错机构+编造日期）被拦', not ok, reason)


def test_driver():
    print('\n[4] 抽象式摘要驱动与失败回落')
    material = _material()
    digest = DIGEST
    orig = ta._qwen_summarize_abstractive
    text_long = FULL_TEXT + DIGEST

    def run(fake):
        ta._qwen_summarize_abstractive = fake
        try:
            return ta._summarize_long_abstractive(text_long, digest, 300, segments=None, title=TITLE, outline=OUTLINE)
        finally:
            ta._qwen_summarize_abstractive = orig

    got = run(lambda material, max_length=300: '```\n摘要：' + GOOD + '\n```')
    record('模型输出好 → 返回清理后的摘要', got == GOOD, (got or '')[:60])
    got = run(lambda material, max_length=300: '1. 主持人开场\n2. 领导致辞\n3. 记者提问')
    record('分点/标题格式 → None', got is None)
    got = run(lambda material, max_length=300: GOOD.replace('国务院新闻办公室举行', '中国政府新闻办公室举行'))
    expected = '会上，有关负责人介绍了中国货物贸易规模扩大、关税总水平从15.3%降至7.3%以及知识产权保护等情况，并回答记者提问。有关负责人表示，中国将坚持多边主义，维护以世贸组织为核心的多边贸易体制。'
    record('编造机构 → 逐句兜底剔除该句后通过', got == expected, (got or '')[:60])
    got = run(lambda material, max_length=300: '')
    record('空输出 → None', got is None)


def test_generate_order():
    print('\n[5] generate_summary 长会议分支顺序')
    text_long = ('会议全文：' + DIGEST) * 15
    record('测试文本确实超过长会议阈值', len(text_long) > ta.COVERAGE_DIGEST_LIMIT, str(len(text_long)))
    orig_abs = ta._summarize_long_abstractive
    orig_ev = ta._summarize_long_with_evidence
    orig_qwen = ta._qwen_summarize
    orig_mt5 = ta._mt5_summarize
    calls = []

    def fake_abs(*args, **kwargs):
        calls.append('abstractive')
        return 'ABS-SUMMARY'

    def fake_ev(*args, **kwargs):
        calls.append('evidence')
        return 'EVIDENCE-SUMMARY'

    try:
        # 双保险：万一走错分支也不真的加载模型
        ta._qwen_summarize = lambda *a, **k: None
        ta._mt5_summarize = lambda *a, **k: None
        ta._summarize_long_abstractive = fake_abs
        ta._summarize_long_with_evidence = fake_ev
        calls.clear()
        res = ta.generate_summary(text_long, max_length=300, use_model=True,
                                  keywords=[], topics=[], insights=None, title=TITLE)
        record('抽象式成功 → 直接用其结果，不再走证据式', res.startswith('ABS-SUMMARY') and calls == ['abstractive'], f'{res[:30]} calls={calls}')

        def fake_abs_fail(*a, **k):
            calls.append('abstractive')
            return None

        ta._summarize_long_abstractive = fake_abs_fail
        calls.clear()
        res = ta.generate_summary(text_long, max_length=300, use_model=True,
                                  keywords=[], topics=[], insights=None, title=TITLE)
        record('抽象式不过门 → 回落证据式', res.startswith('EVIDENCE-SUMMARY') and calls == ['abstractive', 'evidence'], f'{res[:30]} calls={calls}')
    finally:
        ta._summarize_long_abstractive = orig_abs
        ta._summarize_long_with_evidence = orig_ev
        ta._qwen_summarize = orig_qwen
        ta._mt5_summarize = orig_mt5


def test_salvage_and_regex():
    print('\n[6] 事实门正则与逐句兜底')
    orgs = ta._ABSTRACTIVE_ORG_RE.findall('中国已与140多个国家和地区签署了双边或多边自由贸易协定')
    record('“签署”不再被当作机构名', not any('签署' in o for o in orgs), str(orgs))
    sup = ta._ABSTRACTIVE_SUPERLATIVE_RE.findall('成为全球第二大经济体和最大的货物贸易国')
    record('排名/统计进事实门', '第二大' in sup and '最大' in sup, str(sup))

    material = _material()
    fabricated = '目前，中国已与140多个国家和地区签署了自由贸易协定，成为全球第二大经济体和最大的货物贸易国。'
    cand = GOOD + fabricated
    salvaged = ta._salvage_abstractive_summary(cand, material, FULL_TEXT, max_length=300)
    record('逐句兜底：剔除编造分句、保留其余', salvaged == GOOD, (salvaged or '')[-40:])

    bad = ('目前，中国已与140多个国家和地区签署了协定，成为全球第二大经济体和最大的货物贸易国。'
           '中国政府新闻办公室今日举行发布会。')
    record('全部编造 → None',
           ta._salvage_abstractive_summary(bad, material, FULL_TEXT, max_length=300) is None)


def main():
    test_build_material()
    test_clean()
    test_gate()
    test_driver()
    test_generate_order()
    test_salvage_and_regex()
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f'\n通过 {len(RESULTS) - len(failed)}/{len(RESULTS)}')
    if failed:
        print('失败项：' + '；'.join(failed))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
