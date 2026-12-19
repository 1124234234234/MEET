# -*- coding: utf-8 -*-
"""
实时转写分段与时延参数测试（不加载任何模型）。

覆盖：
  1. _pick_cut_seconds：只在停顿处切、尽量靠后、给下一轮留尾块、无停顿不切；
  2. 说话人刷新间隔随录音时长自适应放大（长会议少重算）；
  3. 实时参数可由环境变量配置，首句用更短的识别单元（首句时延）；
  4. max_unit 硬上限时优先在停顿处切，缓冲里没有停顿时才整块强制识别。

运行：python tests/test_realtime_segmentation.py
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

os.environ['REALTIME_SILENCE_SECONDS'] = '0.6'
os.environ['REALTIME_FIRST_UNIT_SECONDS'] = '4.0'
os.environ['REALTIME_TARGET_UNIT_SECONDS'] = '6.0'
os.environ['REALTIME_MAX_UNIT_SECONDS'] = '6.0'
os.environ['REALTIME_MIN_TAIL_SECONDS'] = '1.5'
os.environ['REALTIME_MIN_PAUSE_SECONDS'] = '0.25'
os.environ['REALTIME_SPEAKER_REFRESH_SECONDS'] = '15.0'

import numpy as np  # noqa: E402

from modules.funasr_transcriber import (  # noqa: E402
    FunASRRealtimeTranscriber, _pick_cut_seconds, _speaker_refresh_interval,
)

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


def test_pick_cut_seconds():
    print('\n[1] 停顿处切分规则')
    regions = [(0.0, 2.0), (2.4, 5.0), (5.4, 7.0)]
    record('选最后一个满足条件的停顿', _pick_cut_seconds(regions, 8.0) == 5.0)
    record('尾块不足时改选更早的停顿', _pick_cut_seconds(regions, 6.4, min_tail=1.5) == 2.0,
           str(_pick_cut_seconds(regions, 6.4, min_tail=1.5)))
    record('没有停顿就不切', _pick_cut_seconds([(0.0, 6.0)], 6.0) is None)
    record('停顿太短不算停顿',
           _pick_cut_seconds([(0.0, 2.0), (2.1, 4.0)], 5.0, min_pause=0.25) is None)


def test_speaker_refresh_interval():
    print('\n[2] 说话人刷新间隔自适应')
    record('10 分钟内按基础间隔', _speaker_refresh_interval(100, 15) == 15
           and _speaker_refresh_interval(300, 15) == 15)
    record('10 分钟后随时长放大', _speaker_refresh_interval(600, 15) == 60)
    record('封顶 120 秒', _speaker_refresh_interval(3600, 15) == 120)


def test_config_and_first_unit():
    print('\n[3] 参数可配置与首句时延')
    transcriber = FunASRRealtimeTranscriber(language='zh')
    record('环境变量参数生效', transcriber.max_unit_seconds == 6.0
           and transcriber.silence_seconds == 0.6
           and transcriber.speaker_refresh_seconds_base == 15.0)
    record('首句用更短的识别单元', transcriber._current_target_seconds() == 4.0)
    transcriber.first_result_pending = False
    record('首句之后回到常规单元', transcriber._current_target_seconds() == 6.0)


class _FakeEngine:
    def transcribe_array(self, audio, sr=16000, language='zh', hotwords=None, regions=None):
        duration = len(audio) / sr
        return {'text': '测试内容', 'segments': [
            {'text': '测试内容', 'start': 0.0, 'end': round(duration, 2), 'confidence': 1.0}]}


def _feed(transcriber, seconds, sr=16000):
    import numpy as np
    step = int(sr * 0.5)
    total = int(sr * seconds)
    samples = np.full(total, 3000, dtype=np.int16)
    for start in range(0, total, step):
        transcriber.add_audio_chunk(samples[start:start + step].tobytes())


def test_max_unit_pause_snap():
    print('\n[4] max_unit 硬上限优先在停顿处切')
    import modules.asr_engine as engine_mod

    original_detect = engine_mod.detect_speech_regions
    original_get = engine_mod.get_engine

    def fake_detect(audio, sr=16000, fallback_full=True):
        return [(0.0, 4.0), (4.4, 6.0)]

    engine_mod.detect_speech_regions = fake_detect
    engine_mod.get_engine = lambda prefer='auto': _FakeEngine()
    try:
        transcriber = FunASRRealtimeTranscriber(language='zh')
        _feed(transcriber, 6.0)
        tail = sum(len(c) for c in transcriber.buffer) / transcriber.sr
        record('在停顿处切分并保留尾块',
               abs(transcriber.committed_seconds - 4.0) < 0.01
               and abs(tail - 2.0) < 0.1
               and len(transcriber.transcription_history) == 1,
               f'committed={transcriber.committed_seconds} tail={tail}')
        record('首句已出结果标志清除', not transcriber.first_result_pending)

        # 无停顿的连续说话：整块强制识别（旧行为兜底）
        def fake_detect2(audio, sr=16000, fallback_full=True):
            return [(0.0, 6.0)]

        engine_mod.detect_speech_regions = fake_detect2
        transcriber2 = FunASRRealtimeTranscriber(language='zh')
        _feed(transcriber2, 6.0)
        tail2 = sum(len(c) for c in transcriber2.buffer) / transcriber2.sr
        record('无停顿时整块识别',
               abs(transcriber2.committed_seconds - 6.0) < 0.01 and tail2 < 0.05,
               f'committed={transcriber2.committed_seconds} tail={tail2}')
    finally:
        engine_mod.detect_speech_regions = original_detect
        engine_mod.get_engine = original_get


def main():
    print('=' * 68)
    print('实时转写分段与时延参数测试')
    print('=' * 68)
    for func in (test_pick_cut_seconds, test_speaker_refresh_interval,
                 test_config_and_first_unit, test_max_unit_pause_snap):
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
