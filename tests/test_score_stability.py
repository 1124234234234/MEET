# -*- coding: utf-8 -*-
"""结果一致性测试：同一段音频两次转写（只有个别同音字/语气词差异）时合规评分应保持稳定。

覆盖点（纯函数测试，不依赖数据库、音频和嵌入模型）：
  1. 语义相似度有零点几分抖动时，分项取整后总分一致；
  2. 「偏离主题」只作为人工复核提示，不扣分；
  3. 分项取整后各分项之和等于总分。

运行：python tests/test_score_stability.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules import compliance_checker as cc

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
    """模拟知识库条目（calculate_compliance_score 只读取这些属性）。"""

    def __init__(self, **kwargs):
        self.status = 'active'
        self.item_type = 'policy'
        self.title = ''
        self.content = ''
        self.keywords = '[]'
        self.required_points = '[]'
        self.__dict__.update(kwargs)


def _policy():
    return FakeItem(item_type='policy', title='测试政策',
                    content='会议应如实说明产品规则，不得夸大收益或隐瞒免责条款。',
                    keywords='[]', required_points='[]')


SEGMENTS = [
    {'start_time': 10.0, 'end_time': 15.0, 'text': '住院报销范围和一些免责条款需要说明。'},
    {'start_time': 20.0, 'end_time': 25.0, 'text': '这个我回头再联系您。'},
]

DRIFT_MARKER = {
    'keyword': '疑似偏离主题', 'category': '内容偏离',
    'start_time': 20.0, 'end_time': 25.0, 'text': '这个我回头再联系您。',
    'severity': 'low', 'advisory': True,
}


def test_jitter_rounds_to_same_total():
    print('\n[1] 语义相似度抖动不影响总分')
    sims = [0.5524, 0.5617]  # 22.096 -> 22；22.468 -> 22（对应实测 22.10 / 22.47）
    original = cc.compute_semantic_similarity
    cc.compute_semantic_similarity = lambda *a, **k: sims.pop(0)
    try:
        r1 = cc.calculate_compliance_score('转录文本一', [_policy()], transcription_segments=SEGMENTS)
        r2 = cc.calculate_compliance_score('转录文本二', [_policy()], transcription_segments=SEGMENTS)
    finally:
        cc.compute_semantic_similarity = original
    record('两次总分一致', r1['total_score'] == r2['total_score'],
           f"{r1['total_score']} vs {r2['total_score']}")
    record('语义分项取整', r1['components']['semantic_similarity'] == 22.0
           and r2['components']['semantic_similarity'] == 22.0,
           f"{r1['components']['semantic_similarity']} / {r2['components']['semantic_similarity']}")
    record('总分等于各分项之和',
           abs(r1['total_score'] - sum(r1['components'].values())) < 1e-6,
           f"{r1['total_score']} vs {sum(r1['components'].values())}")


def test_drift_is_advisory_only():
    print('\n[2] 偏离主题只提示、不扣分')
    original_sim = cc.compute_semantic_similarity
    original_drift = cc.detect_topic_drift
    cc.compute_semantic_similarity = lambda *a, **k: 0.60
    try:
        cc.detect_topic_drift = lambda *a, **k: []
        without = cc.calculate_compliance_score('转录文本', [_policy()], transcription_segments=SEGMENTS)
        cc.detect_topic_drift = lambda *a, **k: [dict(DRIFT_MARKER)]
        with_drift = cc.calculate_compliance_score('转录文本', [_policy()], transcription_segments=SEGMENTS)
    finally:
        cc.compute_semantic_similarity = original_sim
        cc.detect_topic_drift = original_drift
    record('标记偏离主题后总分不变', without['total_score'] == with_drift['total_score'],
           f"{without['total_score']} vs {with_drift['total_score']}")
    record('风险分项不变', without['components']['risk_detection'] == with_drift['components']['risk_detection'],
           f"{without['components']['risk_detection']} vs {with_drift['components']['risk_detection']}")
    markers = [m for m in with_drift['risk_time_markers'] if m.get('keyword') == DRIFT_MARKER['keyword']]
    record('偏离主题仍保留时间标记提示', len(markers) == 1)
    record('标记带 advisory 字段且为 True', bool(markers) and markers[0].get('advisory') is True)
    record('无偏离主题时不产生对应提示',
           not any(m.get('keyword') == DRIFT_MARKER['keyword'] for m in without['risk_time_markers']))
    suggestion = ' '.join(with_drift.get('suggestions', []))
    record('建议文案说明仅作提示不计入扣分', '不计入扣分' in suggestion, suggestion)
    record('建议文案提示人工复核', '人工复核' in suggestion)


def main():
    print('=' * 70)
    print('合规评分稳定性测试')
    print('=' * 70)
    test_jitter_rounds_to_same_total()
    test_drift_is_advisory_only()
    print('\n' + '=' * 70)
    print(f'结果: {passed}/{passed + failed} 通过')
    print('=' * 70)
    return failed == 0


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
