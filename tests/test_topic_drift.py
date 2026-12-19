# -*- coding: utf-8 -*-
"""
合规「偏离主题」语义检测测试。

覆盖：
  1. 正常会议内容不误报；
  2. 混入跑题内容（天气/私事）时，按分句标记时间节点；
  3. 分句太少 / 跑题占比过高（语义中心不可信）时不误报；
  4. 未加载语义模型时静默跳过；
  5. 新增的违规话术模式（收益翻倍/打擦边球）能识别，禁止语境不误报。

运行：python tests/test_topic_drift.py
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from modules import compliance_checker  # noqa: E402

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


class FakeEmbeddingModel:
    """句向量假模型：合规/业务词 → [1,0,0]，天气/吃饭等跑题词 → [0,1,0]。"""

    def encode(self, texts, convert_to_tensor=True):
        import torch
        vectors = []
        for text in texts:
            if any(word in text for word in ('天气', '吃饭', '周末', '旅游')):
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([1.0, 0.0, 0.0])
        return torch.tensor(vectors)


def _seg(text, start, end):
    return {'text': text, 'start_time': start, 'end_time': end}


def _patch_model():
    original = compliance_checker._get_compliance_model
    compliance_checker._get_compliance_model = lambda: FakeEmbeddingModel()
    return original


def _restore(original):
    compliance_checker._get_compliance_model = original


def test_drift_detection():
    print('\n[1] 语义偏离主题检测')
    original = _patch_model()
    try:
        on_topic = [
            _seg('今天讨论理财产品风险等级，必须向客户说明中高风险。', 0, 5),
            _seg('销售过程必须录音录像，并书面确认风险告知书。', 5, 10),
            _seg('过往业绩不代表未来表现，宣传要用统一材料。', 10, 15),
        ]
        record('全为会议内容时不误报', compliance_checker.detect_topic_drift(on_topic) == [])

        mixed = on_topic + [_seg('今天天气不错，中午一起吃饭吧。', 15, 18)]
        drift = compliance_checker.detect_topic_drift(mixed)
        record('混入跑题内容被标记', bool(drift)
               and drift[0]['keyword'] == '偏离主题'
               and '天气' in drift[0]['text']
               and drift[0]['start_time'] == 15, str(drift[:1]))

        record('分句太少不误报',
               compliance_checker.detect_topic_drift(on_topic[:2]) == [])

        scattered = [
            _seg('今天天气不错。', 0, 3),
            _seg('中午吃什么好呢。', 3, 6),
            _seg('周末去哪旅游。', 6, 9),
        ]
        record('跑题占比过高（中心不可信）不整场误报',
               compliance_checker.detect_topic_drift(scattered) == [])
    finally:
        _restore(original)


def test_drift_without_model():
    print('\n[2] 无语义模型时静默跳过')
    original = compliance_checker._get_compliance_model
    compliance_checker._get_compliance_model = lambda: None
    try:
        segments = [_seg('今天讨论合规要求，必须落实风险告知书。', 0, 5),
                    _seg('销售过程必须录音录像。', 5, 10),
                    _seg('今天天气不错。', 10, 13)]
        record('模型不可用时返回空列表',
               compliance_checker.detect_topic_drift(segments) == [])
    finally:
        _restore(original)


def test_risk_pattern_expansion():
    print('\n[3] 违规话术模式扩充与禁止语境')
    text = '这款产品收益翻倍，可以打擦边球。'
    risks = compliance_checker.detect_semantic_risks(
        text, [_seg(text, 0, 5)])
    keywords = {r['keyword'] for r in risks}
    record('新增违规话术可识别', '收益翻倍' in keywords and '打擦边球' in keywords,
           str(keywords))

    negated = '禁止承诺保本保收益，不得使用零风险等误导性表述。'
    risks2 = compliance_checker.detect_semantic_risks(
        negated, [_seg(negated, 0, 5)])
    record('禁止语境不误报', risks2 == [], str(risks2[:1]))


def main():
    print('=' * 68)
    print('合规偏离主题检测测试')
    print('=' * 68)
    for func in (test_drift_detection, test_drift_without_model, test_risk_pattern_expansion):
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
