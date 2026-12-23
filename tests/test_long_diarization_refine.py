# -*- coding: utf-8 -*-
"""
长音频说话人分离「两阶段精修」测试（modules/speaker_diarization.py）。

覆盖：
  1. _build_refine_windows：短语音区间整个作为窗口；长区间按 2s 窗 / 1s 步长滑动；
  2. _build_refine_windows：窗口总数超过预算时按等间隔合并成组，数量不超上限；
  3. _build_refine_windows：不足 0.3s 的碎片区间被跳过，空输入返回空；
  4. _refine_labels_with_regions：用第一遍质心归属细窗口，得到贴合语音区间的
     细粒度边界（对比粗窗口：边界从 5.4/2.6 这类真实停顿处开始，不再被粗步长
     拉平）；
  5. 精修失败（模型不可用）返回 None，调用方沿用粗粒度结果；
  6. 精修关闭（SPEAKER_REFINE_MAX_WINDOWS=0）时不调用精修；
  7. 短音频（窗口数未超预算）不触发精修，沿用原有输出；
  8. 端到端 diarize：长音频配置下走两阶段，返回三段 A/B/A 边界与说话人正确；
  9. 精修异常（假模型抛异常）不抛给调用方，回退粗粒度。

运行：python tests/test_long_diarization_refine.py
"""
import os
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from modules import speaker_diarization as sd  # noqa: E402
from config import Config  # noqa: E402

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


def _unit(v):
    arr = np.asarray(v, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def test_refine_windows_rules():
    # 短区间整个作为一个窗口；长区间 2s 窗、1s 步长
    regions = [(0.0, 2.0), (2.6, 5.0), (5.4, 9.0)]
    windows = sd._build_refine_windows(regions, max_windows=None)
    expected = [(0.0, 2.0), (2.6, 4.6), (3.6, 5.0), (5.4, 7.4), (6.4, 8.4), (7.4, 9.0)]
    record('短区间取整段、长区间按 2s 窗/1s 步长滑动', windows == expected, str(windows))

    long_windows = sd._build_refine_windows([(0.0, 10.0)], max_windows=None)
    record('10s 连续语音切成 9 个细窗口', len(long_windows) == 9 and long_windows[-1] == (8.0, 10.0),
           str(long_windows))

    merged = sd._build_refine_windows([(0.0, 10.0)], max_windows=3)
    record('超预算时合并为 3 个组窗口且覆盖全段',
           len(merged) == 3 and merged[0][0] == 0.0 and merged[-1][1] == 10.0 and all(
               b[1] > a[1] for a, b in zip(merged, merged[1:])), str(merged))

    tiny = sd._build_refine_windows([(0.0, 0.2), (1.0, 1.1), (2.0, 2.5)])
    record('不足 0.3s 的碎片区间被跳过', tiny == [(2.0, 2.5)], str(tiny))
    record('空输入返回空', sd._build_refine_windows([]) == [])


def _fake_fine_embedding(labels_by_time):
    """构造假 CAM++：按窗口是否落在某个时间段返回不同方向的单位向量。"""
    def fake(y, sr, windows, batch_size=32, min_windows=3):
        vectors = []
        for start, end in windows:
            mid = (start + end) / 2.0
            dim = 0
            for (lo, hi), d in labels_by_time:
                if lo <= mid < hi:
                    dim = d
                    break
            vectors.append(_unit(np.eye(192, dtype=np.float32)[dim]))
        return list(windows), np.asarray(vectors, dtype=np.float32)
    return fake


def test_refine_labels_centroids_and_boundaries():
    regions = [(0.0, 2.0), (2.6, 5.0), (5.4, 9.0)]
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 1], dtype=int)
    embeddings = np.asarray([_unit(np.eye(192)[0])] * 3 + [_unit(np.eye(192)[3])] * 5, dtype=np.float32)
    coarse_windows = [(0.0, 1.5), (0.5, 2.0), (1.0, 2.5), (2.6, 4.1), (3.1, 4.6), (3.6, 5.1),
                      (5.4, 6.9), (6.4, 7.9)]
    original = sd._speaker_model_embeddings
    try:
        # 细窗口归属：0~2.6s 属于簇 0（第一遍 labels=0 的质心），2.6~5.2s 属于簇 1，之后回到簇 0
        sd._speaker_model_embeddings = _fake_fine_embedding(
            [((0.0, 2.3), 0), ((2.3, 5.2), 3), ((5.2, 100.0), 0)])
        refined = sd._refine_labels_with_regions(
            np.zeros(16000 * 9, dtype=np.float32), 16000, regions, labels, embeddings, max_windows=900)
        ok = refined is not None
        record('精修返回细窗口与标签', ok)
        if ok:
            fine_windows, fine_labels = refined
            record('细窗口数量 = 6（按语音区间切出）', len(fine_windows) == 6, str(fine_windows))
            record('细窗口覆盖三段语音区间',
                   fine_windows[0][0] == 0.0 and fine_windows[1][0] == 2.6 and fine_windows[2][1] == 5.0
                   and fine_windows[-1][1] == 9.0, str(fine_windows))
            record('标签归属：第一段簇0 / 第二段簇1 / 第三段回到簇0',
                   list(fine_labels) == [0, 1, 1, 0, 0, 0], str(list(fine_labels)))
            record('粗窗口边界 2.5/5.1 被精修为真实停顿边界 2.0/5.4',
                   fine_windows[0][1] == 2.0 and fine_windows[3][0] == 5.4)

        sd._speaker_model_embeddings = lambda *a, **k: None
        record('模型不可用时精修返回 None（回退粗粒度）',
               sd._refine_labels_with_regions(np.zeros(1000, dtype=np.float32), 16000, regions,
                                              labels, embeddings, max_windows=900) is None)

        def boom(*a, **k):
            raise RuntimeError('fake model exploded')
        sd._speaker_model_embeddings = boom
        record('精修异常被吞掉返回 None，不抛给调用方',
               sd._refine_labels_with_regions(np.zeros(1000, dtype=np.float32), 16000, regions,
                                              labels, embeddings, max_windows=900) is None)

        # 单说话人不需要精修
        sd._speaker_model_embeddings = _fake_fine_embedding([((0.0, 100.0), 0)])
        record('仅一个簇时不精修（返回 None）',
               sd._refine_labels_with_regions(np.zeros(1000, dtype=np.float32), 16000, regions,
                                              np.ones(8, dtype=int), embeddings, max_windows=900) is None)
    finally:
        sd._speaker_model_embeddings = original


def _coarse_fixture():
    regions = [(0.0, 2.0), (2.6, 5.0), (5.4, 9.0)]
    coarse_windows = [(0.0, 1.5), (0.5, 2.0), (2.6, 4.1), (3.1, 4.6), (3.6, 5.1),
                      (5.4, 6.9), (6.4, 7.9), (7.4, 8.9)]
    coarse_embeddings = np.asarray(
        [_unit(np.eye(192)[0])] * 3 + [_unit(np.eye(192)[3])] * 5, dtype=np.float32)
    return regions, coarse_windows, coarse_embeddings


def test_diarize_two_stage_end_to_end():
    regions, coarse_windows, coarse_embeddings = _coarse_fixture()
    audio = np.zeros(16000 * 9, dtype=np.float32)
    old_extract = sd.extract_embeddings
    old_model = sd._speaker_model_embeddings
    old_refine = sd._refine_labels_with_regions
    old_budget = getattr(Config, 'SPEAKER_EMBED_MAX_WINDOWS', 1200)
    old_refine_budget = getattr(Config, 'SPEAKER_REFINE_MAX_WINDOWS', 900)
    try:
        sd.extract_embeddings = lambda y, sr, regions=None, use_model=True, min_model_windows=3: (
            coarse_windows, coarse_embeddings)
        sd._speaker_model_embeddings = _fake_fine_embedding(
            [((0.0, 2.3), 0), ((2.3, 5.2), 3), ((5.2, 100.0), 0)])
        Config.SPEAKER_EMBED_MAX_WINDOWS = 3       # 让 9s 素材被判定为「长音频，粗步长」
        Config.SPEAKER_REFINE_MAX_WINDOWS = 900

        segments = sd.diarize(audio=audio, num_speakers=2, regions=regions)
        record('两阶段端到端：返回 A/B/A 三段',
               [(round(s['start'], 1), round(s['end'], 1), s['speaker']) for s in segments]
               == [(0.0, 2.0, 'SPEAKER_00'), (2.6, 5.0, 'SPEAKER_01'), (5.4, 9.0, 'SPEAKER_00')],
               str(segments))
        record('端到端边界贴合停顿（2.0 / 2.6 / 5.0 / 5.4）',
               segments and segments[0]['end'] == 2.0 and segments[1]['start'] == 2.6
               and segments[1]['end'] == 5.0 and segments[2]['start'] == 5.4)

        # 关闭精修：不调用精修，沿用粗窗口边界
        calls = {'n': 0}
        def spy(*a, **k):
            calls['n'] += 1
            return old_refine(*a, **k)
        sd._refine_labels_with_regions = spy
        Config.SPEAKER_REFINE_MAX_WINDOWS = 0
        coarse_segments = sd.diarize(audio=audio, num_speakers=2, regions=regions)
        record('精修关闭时不调用精修函数', calls['n'] == 0, f"calls={calls['n']}")
        record('精修关闭时粗粒度未在 5.4s 停顿处切分（与精修结果不同）',
               bool(coarse_segments) and all(abs(s['start'] - 5.4) > 0.01 for s in coarse_segments),
               str(coarse_segments))

        # 短音频（默认预算 1200）不触发精修
        calls['n'] = 0
        Config.SPEAKER_EMBED_MAX_WINDOWS = 1200
        Config.SPEAKER_REFINE_MAX_WINDOWS = 900
        short_segments = sd.diarize(audio=audio, num_speakers=2, regions=regions)
        record('短音频不触发精修', calls['n'] == 0 and len(short_segments) >= 2, f"calls={calls['n']}")
    finally:
        sd.extract_embeddings = old_extract
        sd._speaker_model_embeddings = old_model
        sd._refine_labels_with_regions = old_refine
        Config.SPEAKER_EMBED_MAX_WINDOWS = old_budget
        Config.SPEAKER_REFINE_MAX_WINDOWS = old_refine_budget


def test_diarize_refine_failure_fallback():
    regions, coarse_windows, coarse_embeddings = _coarse_fixture()
    audio = np.zeros(16000 * 9, dtype=np.float32)
    old_extract = sd.extract_embeddings
    old_model = sd._speaker_model_embeddings
    old_budget = getattr(Config, 'SPEAKER_EMBED_MAX_WINDOWS', 1200)
    old_refine_budget = getattr(Config, 'SPEAKER_REFINE_MAX_WINDOWS', 900)
    try:
        sd.extract_embeddings = lambda y, sr, regions=None, use_model=True, min_model_windows=3: (
            coarse_windows, coarse_embeddings)
        sd._speaker_model_embeddings = lambda *a, **k: None
        Config.SPEAKER_EMBED_MAX_WINDOWS = 3
        Config.SPEAKER_REFINE_MAX_WINDOWS = 900
        segments = sd.diarize(audio=audio, num_speakers=2, regions=regions)
        record('精修失败回退粗粒度且仍有结果', bool(segments) and len(segments) >= 2, str(segments))
    finally:
        sd.extract_embeddings = old_extract
        sd._speaker_model_embeddings = old_model
        Config.SPEAKER_EMBED_MAX_WINDOWS = old_budget
        Config.SPEAKER_REFINE_MAX_WINDOWS = old_refine_budget


def main():
    print('\n' + '=' * 70)
    print('长音频说话人分离两阶段精修测试')
    print('=' * 70)
    test_refine_windows_rules()
    test_refine_labels_centroids_and_boundaries()
    test_diarize_two_stage_end_to_end()
    test_diarize_refine_failure_fallback()
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print('\n' + '=' * 70)
    print(f'测试结果: {passed}/{len(RESULTS)} 通过')
    print('=' * 70)
    failed = [name for name, ok, _ in RESULTS if not ok]
    if failed:
        print('失败项: ' + '; '.join(failed))
    return 0 if passed == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
