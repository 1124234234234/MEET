# -*- coding: utf-8 -*-
"""
长音频说话人分离自适应 + 中文数字校验 修复的纯单元测试（不需要模型/大音频）。

覆盖 2026-12-23 真实 58 分钟会议暴露的两个问题：
  1. 说话人分离：窗口数随音频时长无上限增长，4857 窗口导致超时 180s 被跳过、
     且超时后线程仍在后台占用 CPU/内存。
       - `_build_windows` / `_count_windows` 一致；
       - `_choose_hop` 在预算内选最小步长，超预算兜底用最大步长；
       - 步长加大后 `_windows_to_turns` 自适应合并，不再把同一人的窗口切碎；
       - `_speaker_model_embeddings` 逐批从音频切片（不预存全部窗口）；
       - `speaker_diarization_simple` 超时后设置 cancel_event，工作线程尽快退出；
       - `diarize` 在检查点发现已取消时直接返回 []，不再继续提取嵌入/聚类。
  2. 摘要数字校验：Qwen 把「二零二三年」正规化成「2023年」被误判为编造数字，
     导致 58 分钟会议摘要退回抽取式；备选 mT5 分支因 `_mt5_model` 未定义直接抛错。

运行：python tests/test_diarization_scaling.py
"""
import os
import sys
import threading
import time
from unittest import mock

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
os.environ.setdefault('ENABLE_TEXT_MODELS', 'false')

import numpy as np  # noqa: E402

from modules import speaker_diarization as sd  # noqa: E402
from modules import text_analyzer as ta  # noqa: E402

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


# ------------------------------------------------------------------ 窗口预算
def test_build_and_count_consistent():
    regions = [(0.0, 30.0), (31.0, 32.0), (40.0, 50.0), (60.0, 60.3)]
    ok = True
    for hop in (0.5, 1.0, 2.5, 6.0, 12.0):
        windows = sd._build_windows(regions, hop=hop)
        if len(windows) != sd._count_windows(regions, hop):
            ok = False
            break
    record('_count_windows 与 _build_windows 在各步长下一致', ok)

    windows = sd._build_windows([(0.0, 30.0)], hop=6.0)
    starts = [round(w[0], 2) for w in windows]
    record('加大步长后窗口起点按步长稀疏排列', starts == [0.0, 6.0, 12.0, 18.0, 24.0]
           and all(w[1] - w[0] <= sd.WINDOW_SECONDS + 1e-6 for w in windows), str(starts))


def test_choose_hop_budget():
    short = [(0.0, 30.0)]
    record('短音频仍用最细步长 0.5s', sd._choose_hop(short) == 0.5)

    # 400 段每段 30 秒：0.5s 步长下约 2.3 万个窗口，远超 1200 预算
    regions = [(float(i * 32), float(i * 32 + 30)) for i in range(400)]
    raw = sd._count_windows(regions, 0.5)
    hop = sd._choose_hop(regions, 1200)
    picked = sd._count_windows(regions, hop)
    record('长音频按预算选步长', raw > 1200 and hop > 0.5 and picked <= 1200,
           f'hop={hop}, windows={picked}')

    windows = sd._build_windows(regions, hop=hop)
    record('自适应步长后窗口数不超过预算', len(windows) == picked and len(windows) <= 1200)

    extreme = [(0.0, 20000.0)]  # 约 5.5 小时，最大步长 12s 下窗口数仍超 1200
    hop = sd._choose_hop(extreme, 1200)
    record('预算内无可行步长时兜底用最大步长',
           hop == sd.HOP_SECONDS_CHOICES[-1] and hop == 12.0
           and sd._count_windows(extreme, hop) > 1200)


def test_adaptive_merge_gap():
    # 步长 12s 的窗口：同一人被拉开 12s，旧逻辑(固定 0.6s)会切成 5 段
    windows = [(i * 12.0, i * 12.0 + 1.5) for i in range(5)]
    labels = [0, 0, 0, 1, 1]
    adaptive = sd._windows_to_turns(windows, labels)
    legacy = sd._windows_to_turns(windows, labels, merge_gap=0.6)
    record('加大步长后同一人连续窗口合并为 1 段',
           len(adaptive) == 2, f'wins={len(adaptive)}')
    record('旧固定 0.6s 间隔会切碎（对照）', len(legacy) == 5)
    record('不同说话人不会被误合并', adaptive[1]['label'] == 1
           and adaptive[1]['start'] == 36.0)

    dense = [(i * 0.5, i * 0.5 + 1.5) for i in range(8)]
    turns = sd._windows_to_turns(dense, [0] * 8)
    record('0.5s 原始步长行为不变（单段 0~5s）',
           len(turns) == 1 and abs(turns[0]['end'] - 5.0) < 1e-6)


# ------------------------------------------------------------------ 流式切片
class _FakeSpeakerModel:
    def __init__(self):
        self.calls = 0

    def generate(self, input=None, **kwargs):
        self.calls += 1
        return [{'spk_embedding': np.ones(4, dtype=np.float32) * (i + 1)}
                for i in range(len(input))]


def test_speaker_embeddings_batched_slicing():
    sr = 16000
    y = np.zeros(sr * 10, dtype=np.float32)
    windows = [(i * 1.5, i * 1.5 + 1.5) for i in range(6)]
    fake = _FakeSpeakerModel()
    with mock.patch('modules.model_registry.get_speaker_model', return_value=fake):
        kept, emb = sd._speaker_model_embeddings(y, sr, windows, batch_size=2)
    record('CAM++ 嵌入按批提取且不预建全部窗口切片',
           fake.calls == 3 and len(kept) == 6 and emb.shape == (6, 4), f'calls={fake.calls}')
    record('嵌入向量已 L2 归一化', np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5))


# ------------------------------------------------------------------ 取消传播
def test_simple_timeout_cancels_worker():
    state = {'set': False, 'exited': False}

    def fake_diarize(*args, **kwargs):
        cancel = kwargs.get('cancel_event')
        if cancel is None:
            # 兼容旧调用：回退为定时退出
            time.sleep(0.05)
            return []
        deadline = time.time() + 5
        while time.time() < deadline and not cancel.is_set():
            time.sleep(0.01)
        state['set'] = cancel.is_set()
        state['exited'] = True
        return []

    with mock.patch.object(sd, 'diarize', side_effect=fake_diarize):
        t0 = time.time()
        result = sd.speaker_diarization_simple(audio=np.zeros(16000, dtype=np.float32),
                                               timeout=0.1)
        elapsed = time.time() - t0
    time.sleep(0.3)
    record('超时后立即返回空结果（不拖死分析流程）', result == [] and elapsed < 2.0,
           f'elapsed={elapsed:.2f}s')
    record('超时后通知工作线程取消（cancel_event 被置位）', state['exited'] and state['set'])
    record('工作线程收到取消后退出（不会变成孤儿线程）', state['exited'])


def test_diarize_cancelled_early_exit():
    audio = np.zeros(16000 * 3, dtype=np.float32)
    cancel = threading.Event()
    cancel.set()
    with mock.patch.object(sd, 'detect_speech_regions') as detect, \
            mock.patch.object(sd, 'extract_embeddings') as extract:
        result = sd.diarize(audio=audio, sr=16000, cancel_event=cancel)
    record('已取消的 diarize 在检查点直接返回 []，不调用 VAD/嵌入',
           result == [] and not detect.called and not extract.called)


# ------------------------------------------------------------------ 中文数字校验
def test_chinese_numeral_year_equivalence():
    record('「二零二三」按逐位数字转成 2023', ta._cn_number('二零二三') == '2023',
           ta._cn_number('二零二三'))
    record('「二零二三点五」逐位小数仍正确', ta._cn_number('二零二三点五') == '2023.5',
           ta._cn_number('二零二三点五'))
    record('常规中文数字（二十三）仍按数值解析', ta._cn_number('二十三') == '23',
           ta._cn_number('二十三'))

    ok = ta.audit_numeric_consistency('2023年营收增长，同比增长23%',
                                       '二零二三年，公司营业收入同比增长百分之二十三')
    record('正规化年份不再被误判（二零二三年 ↔ 2023年）', bool(ok.get('ok')), str(ok))

    bad = ta.audit_numeric_consistency('会议决定把账期从7天延长到7周', '会议决定把账期延长到7天')
    record('真正编造的数字仍会被拦下（7周 对 7天）', (not bad.get('ok'))
           and '7周' in str(bad.get('missing')), str(bad.get('missing')))


def test_mt5_fallback_symbol_defined():
    record('模块级 _mt5_model 已定义（备选摘要分支不再 NameError）',
           hasattr(ta, '_mt5_model') and ta._mt5_model is None)


def main():
    print('=' * 70)
    print('长音频说话人分离自适应 + 中文数字校验 单元测试')
    print('=' * 70)
    sections = [
        ('窗口预算', [test_build_and_count_consistent, test_choose_hop_budget,
                      test_adaptive_merge_gap]),
        ('流式嵌入', [test_speaker_embeddings_batched_slicing]),
        ('取消传播', [test_simple_timeout_cancels_worker, test_diarize_cancelled_early_exit]),
        ('中文数字校验', [test_chinese_numeral_year_equivalence, test_mt5_fallback_symbol_defined]),
    ]
    for title, funcs in sections:
        print(f'\n[{title}]')
        for func in funcs:
            try:
                func()
            except Exception as exc:  # 单个用例异常不影响其余用例
                import traceback
                traceback.print_exc()
                record(f'{func.__name__} 异常: {exc}', False)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print('\n' + '=' * 70)
    print(f'结果: {passed}/{total} 通过')
    print('=' * 70)
    sys.exit(0 if passed == total else 1)


if __name__ == '__main__':
    main()
