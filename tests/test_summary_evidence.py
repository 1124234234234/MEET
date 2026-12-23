# -*- coding: utf-8 -*-
"""
长会议「证据式摘要」测试（modules/text_analyzer.py）。

覆盖：
  1. 时刻/星期提取 _audit_time_tokens（下午三点、九点半、9:05、星期三、单独的「三点意见」不误判）；
  2. 数字单位补上「季度」：2023年第一季度、第三季度，且「第3个月」这类序数仍不误报；
  3. _full_coverage_digest：长文本按时间分段取原句、覆盖开头与结尾、总长不超预算、短文本原样返回；
  4. _parse_evidence_json：纯 JSON / 代码块 / 中文标点 / 尾逗号 / 垃圾输出；
  5. _verify_summary_evidence：摘录必须是输入里的连续原文；数字、单位、年+季度、时刻不在
     自己摘录里 → 丢弃；与摘录毫无重合的自由发挥 → 丢弃；混合好坏只留好的；
  6. _summarize_long_with_evidence：好 JSON → 拼成摘要；不可解析 / 全部核对失败 → None；
  7. generate_summary 的降级路径（use_model=False）仍正常返回。

运行：python tests/test_summary_evidence.py
"""
import json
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


def test_time_tokens():
    print('\n[1] 时刻/星期提取')
    record('下午三点半', ta._audit_time_tokens('下午三点半开会。') == ['下午3点半'])
    record('晚上八点一刻', ta._audit_time_tokens('晚上八点一刻见。') == ['晚上8点一刻'])
    record('上午9:05', ta._audit_time_tokens('上午9:05开始。') == ['上午9点5'])
    record('9点30分', ta._audit_time_tokens('9点30分开始。') == ['9点30'])
    record('星期三 / 周五', ta._audit_time_tokens('星期三和周五都要值班。') == ['周3', '周5'])
    record('单独的「三点意见」不算时刻', ta._audit_time_tokens('我提三点意见。') == [])
    record('没有时刻时返回空', ta._audit_time_tokens('我们今天讨论预算。') == [])


def test_quarter_tokens():
    print('\n[2] 季度/数字单位')
    tokens = ta._audit_number_tokens('2023年第一季度营收增长。')
    record('2023年 + 第一季度都被提取', '2023年' in tokens and '1季度' in tokens, str(tokens))
    tokens2 = ta._audit_number_tokens('第三季度要完成验收。')
    record('第三季度 → 3季度', '3季度' in tokens2, str(tokens2))
    record('序数「第3个月」仍不误报', ta._audit_number_tokens('第3个月开始试运行。') == [])
    audit = ta.audit_numeric_consistency('2023年第一季度营收增长。', '2023年我们开了几次会。')
    record('跨位置拼年份+季度会被拦下', audit['ok'] is False and '1季度' in audit['missing'], str(audit['missing']))


def test_coverage_digest():
    print('\n[3] 全程分段要点串')
    sentences = [f'第{i}条，我们讨论了主题{i}的安排和接下来的进度计划。' for i in range(1, 241)]
    text = '。'.join(sentences) + '。'
    digest = ta._full_coverage_digest(text, sentences)
    record('总长不超预算 1600', len(digest) <= 1600, str(len(digest)))
    record('带有分段标记且有多段', '〔第1/' in digest and digest.count('〔第') >= 4, str(digest.count('〔第')))
    record('覆盖开头（第1条附近）', '第1条' in digest or '第2条' in digest)
    record('覆盖结尾（第240条附近）', '第240条' in digest or '第239条' in digest)
    record('段落按时间顺序出现', digest.find('〔第1/') < digest.rfind('〔第'))
    short = '短会议内容，只有几十个字。'
    record('短文本原样返回', ta._full_coverage_digest(short, [short]) == short)
    no_sent = ta._full_coverage_digest(text, [])
    record('没有分句信息时也能给出不超预算的输入', 0 < len(no_sent) <= 1600, str(len(no_sent)))


def test_parse_json():
    print('\n[4] JSON 解析')
    good = '[{"text":"会议决定延长账期。","evidence":"会议决定把账期延长到7周。"}]'
    record('纯 JSON', isinstance(ta._parse_evidence_json(good), list))
    fenced = '```json\n' + good + '\n```'
    record('Markdown 代码块', isinstance(ta._parse_evidence_json(fenced), list))
    cn = '[{"text":"会议决定延长账期。","evidence":"会议决定把账期延长到7周。",},]'
    record('尾逗号', isinstance(ta._parse_evidence_json(cn), list))
    single = "[{'text':'会议决定延长账期。','evidence':'会议决定把账期延长到7周。'}]"
    record('单引号', isinstance(ta._parse_evidence_json(single), list))
    record('垃圾输出返回 None', ta._parse_evidence_json('今天的会议很好') is None)
    record('空输出返回 None', ta._parse_evidence_json('') is None)


SOURCE = (
    '会议决定把账期从7天延长到7周，下周开始执行。'
    '会议决定投入7天做试点。'
    '会议定于上午三点复盘，地点在三楼会议室。'
    '2023年我们开了几次会。'
    '我们要稳住现有客户，提高服务质量。'
)


def test_verify():
    print('\n[5] 逐句证据核对')
    good_ev = '会议决定把账期从7天延长到7周，下周开始执行。'
    accepted, rejected = ta._verify_summary_evidence(
        [{'text': '会议决定把账期延长到7周。', 'evidence': good_ev}], SOURCE)
    record('正确的摘要句通过', len(accepted) == 1 and not rejected, str(rejected))

    accepted, rejected = ta._verify_summary_evidence(
        [{'text': '会议决定把账期延长到7周。', 'evidence': '会议决定投入7天做试点。'}], SOURCE)
    record('摘录把7天写成7周 → 丢弃', not accepted and '数字' in rejected[0]['reason'], str(rejected))

    accepted, rejected = ta._verify_summary_evidence(
        [{'text': '会议决定把账期延长到7周。', 'evidence': '原文里根本没有这句话。'}], SOURCE)
    record('摘录不是原文 → 丢弃', not accepted and '摘录' in rejected[0]['reason'], str(rejected))

    accepted, rejected = ta._verify_summary_evidence(
        [{'text': '会议定于下午三点复盘。', 'evidence': '会议定于上午三点复盘，地点在三楼会议室。'}], SOURCE)
    record('摘录说上午三点、摘要写下午三点 → 丢弃', not accepted and '时间' in rejected[0]['reason'], str(rejected))

    accepted, rejected = ta._verify_summary_evidence(
        [{'text': '2023年第一季度营收增长明显。', 'evidence': '2023年我们开了几次会。'}], SOURCE)
    record('年+季度不在同一摘录 → 丢弃', not accepted and '1季度' in rejected[0]['reason'], str(rejected))

    accepted, rejected = ta._verify_summary_evidence(
        [{'text': '我们将开拓海外市场并提升品牌影响力。', 'evidence': good_ev}], SOURCE)
    record('与摘录毫无重合的自由发挥 → 丢弃', not accepted and '重合' in rejected[0]['reason'], str(rejected))

    accepted, rejected = ta._verify_summary_evidence(
        [{'text': '好了', 'evidence': good_ev}], SOURCE)
    record('过短的摘要句 → 丢弃', not accepted, str(rejected))

    accepted, rejected = ta._verify_summary_evidence(
        [
            {'text': '会议决定把账期延长到7周。', 'evidence': good_ev},
            {'text': '2023年第一季度营收增长明显。', 'evidence': '2023年我们开了几次会。'},
            {'text': '我们要稳住现有客户，提高服务质量。', 'evidence': '我们要稳住现有客户，提高服务质量。'},
        ], SOURCE)
    record('好坏混合只留通过的两句', len(accepted) == 2 and len(rejected) == 1,
           f'ok={len(accepted)} bad={len(rejected)}')

    accepted, rejected = ta._verify_summary_evidence([], SOURCE)
    record('空列表不报错', accepted == [] and rejected == [])


def test_summarize_long():
    print('\n[6] 长会议证据式摘要驱动')
    good = json.dumps([
        {'text': '会议决定把账期延长到7周，下周开始执行。',
         'evidence': '会议决定把账期从7天延长到7周，下周开始执行。'},
        {'text': '会议定于上午三点复盘，地点在三楼会议室。',
         'evidence': '会议定于上午三点复盘，地点在三楼会议室。'},
    ], ensure_ascii=False)
    bad_ev = json.dumps([{'text': '会议决定把账期延长到7周。', 'evidence': '一句话根本不在输入里。'}],
                        ensure_ascii=False)
    orig = ta._qwen_summarize_evidence
    try:
        ta._qwen_summarize_evidence = lambda text, max_length=300, facts=None: good
        out = ta._summarize_long_with_evidence(SOURCE, SOURCE, 300, '')
        record('好 JSON → 拼成摘要', isinstance(out, str) and '7周' in out, str(out))

        ta._qwen_summarize_evidence = lambda text, max_length=300, facts=None: bad_ev
        out = ta._summarize_long_with_evidence(SOURCE, SOURCE, 300, '')
        record('全部核对失败 → None', out is None, str(out))

        ta._qwen_summarize_evidence = lambda text, max_length=300, facts=None: '模型没按格式输出'
        out = ta._summarize_long_with_evidence(SOURCE, SOURCE, 300, '')
        record('不可解析 → None', out is None, str(out))

        ta._qwen_summarize_evidence = lambda text, max_length=300, facts=None: None
        out = ta._summarize_long_with_evidence(SOURCE, SOURCE, 300, '')
        record('模型失败 → None', out is None, str(out))
    finally:
        ta._qwen_summarize_evidence = orig


def test_fallback_path():
    print('\n[7] 摘要降级路径')
    text = ('今天开会讨论了产品进度。研发组汇报了当前进展，测试预计下周完成。'
            '会议决定把上线时间定在下个月。王经理负责跟进供应商合同。')
    summary = ta.generate_summary(text, max_length=120, use_model=False)
    record('use_model=False 仍返回摘要', isinstance(summary, str) and len(summary) > 10, summary[:40])


def main():
    test_time_tokens()
    test_quarter_tokens()
    test_coverage_digest()
    test_parse_json()
    test_verify()
    test_summarize_long()
    test_fallback_path()
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f'\n通过 {len(RESULTS) - len(failed)}/{len(RESULTS)}')
    if failed:
        print('失败项：' + '；'.join(failed))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
