"""
实时转写“更实时”三项改进的单元测试（不加载 ASR / 向量大模型，几秒跑完）：

  1. 上传与识别解耦：queue_audio_chunk 入队即返回；后台单线程按到达顺序处理；
     停止时 stop_worker 等队列清空；空块/已关闭会话有明确回执。
  2. “识别中”预览：只识别未定稿缓冲尾部（限长）；预览不进入分句历史、不参与
     合规/入库；正式断句后预览被清空并由定稿分句替换；snapshot_live 结构正确。
  3. realtime_api：push_chunk 返回入队回执并立即返回；录音中 get_result 带 live
     快照（history/partial/compliance）；stop_session 先等识别队列再取最终结果，
     并关闭会话；空内容会话不进入后台分析。
  4. 实时语义合规：必传要点语义覆盖、风险话术模板命中（带 source/similarity）、
     否定/免责句不误报、无关句不覆盖、开关关闭/模型不可用时回退到关键词规则。

运行：python tests/test_realtime_streaming.py
"""
import base64
import os
import shutil
import tempfile
import threading
import time
import uuid
from types import SimpleNamespace

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in os.sys.path:
    os.sys.path.insert(0, BASE_DIR)

RESULTS = []
TMP = tempfile.mkdtemp(prefix='realtime_streaming_test_')


def record(name, passed, detail=''):
    RESULTS.append((name, passed, detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return passed


def make_transcriber(name, **kwargs):
    from modules.funasr_transcriber import FunASRRealtimeTranscriber

    path = os.path.join(TMP, f'{name}_{uuid.uuid4().hex[:6]}.wav')
    return FunASRRealtimeTranscriber(
        language='zh', knowledge_items=[], audio_file_path=path, **kwargs)


# ---------------------------------------------------------------------------
# 1. 上传与识别解耦
# ---------------------------------------------------------------------------
def test_queue_decoupled_and_ordered():
    print('\n[1] 上传与识别解耦 / 顺序 / 停止时清空队列')
    t = make_transcriber('decouple')
    try:
        seen = []

        def slow_ingest(audio_np):
            seen.append(float(audio_np[0]))
            time.sleep(0.05)   # 模拟一次慢识别
            return None

        t._ingest_audio = slow_ingest
        t.enable_partial = False

        t0 = time.time()
        for i in range(40):
            ack = t.queue_audio_chunk(np.full(1600, (i + 1) / 100.0, dtype=np.float32))
            if ack != {'accepted': True}:
                break
        enqueue_seconds = time.time() - t0

        # 40 块 × 50ms 的识别至少要 2 秒；入队本身应远快于此（不等识别）
        record('入队立即返回（不等慢识别）', enqueue_seconds < 1.0,
               f'入队 {enqueue_seconds:.3f}s，处理总量约 2.0s')

        deadline = time.time() + 10
        while time.time() < deadline and len(seen) < 40:
            time.sleep(0.05)
        record('后台线程把 40 块全部处理完', len(seen) == 40, f'已处理 {len(seen)}')
        expected = [float(np.float32((i + 1) / 100.0)) for i in range(40)]
        order_ok = len(seen) == 40 and all(abs(a - b) < 1e-6 for a, b in zip(seen, expected))
        record('处理顺序与到达顺序一致', order_ok)

        record('停止时等待队列清空并返回 True', t.stop_worker(timeout=10) is True)
        record('停止后工作线程已退出', (t._worker_thread is None or not t._worker_thread.is_alive()))

        record('空音频块回执明确', t.queue_audio_chunk(b'') == {'accepted': False, 'reason': 'empty'})
    finally:
        t.close()

    record('关闭后的会话拒绝新音频', t.queue_audio_chunk(b'\x00\x00' * 100) ==
           {'accepted': False, 'reason': 'closed'})
    try:
        if os.path.exists(t.audio_file_path):
            os.remove(t.audio_file_path)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# 2. “识别中”预览
# ---------------------------------------------------------------------------
class _FakeEngine:
    def __init__(self):
        self.calls = []

    def transcribe_array(self, audio, sr=16000, language='zh', hotwords=None, regions=None):
        self.calls.append({'seconds': round(len(audio) / float(sr), 3), 'regions': regions})
        return {'segments': [{
            'text': '预览文本', 'start': 0.0,
            'end': round(len(audio) / float(sr), 2), 'confidence': 0.9,
        }]}


def _patch_asr(fake_engine):
    from modules import asr_engine

    original_get = asr_engine.get_engine
    original_detect = asr_engine.detect_speech_regions

    def fake_detect(audio, sr=16000, **kwargs):
        seconds = len(audio) / float(sr)
        return [(0.0, round(seconds, 2))] if seconds > 0 else []

    asr_engine.get_engine = lambda *a, **k: fake_engine
    asr_engine.detect_speech_regions = fake_detect
    return original_get, original_detect


def test_partial_preview():
    print('\n[2] “识别中”预览：只展示、不落历史、定稿后替换')
    from modules import asr_engine

    fake_engine = _FakeEngine()
    original_get, original_detect = _patch_asr(fake_engine)
    t = None
    try:
        t = make_transcriber('partial')
        t.enable_partial = True
        t.interim_seconds = 0.0
        t.first_unit_seconds = 60.0
        t.target_unit_seconds = 60.0
        t.max_unit_seconds = 60.0
        t.silence_seconds = 60.0

        loud = np.full(16000, 0.3, dtype=np.float32)   # 1 秒“语音”
        for _ in range(3):
            t.queue_audio_chunk(loud)
        deadline = time.time() + 10
        while time.time() < deadline and not t.get_partial():
            time.sleep(0.05)

        partial = t.get_partial()
        record('缓冲未定稿时产出“识别中”预览', bool(partial) and partial.get('text') == '预览文本',
               str(partial))
        record('预览出现在 snapshot_live.partial', (t.snapshot_live().get('partial') or {}).get('text') == '预览文本')
        record('预览不进入分句历史', len(t.transcription_history) == 0,
               f'history={len(t.transcription_history)}')

        live = t.snapshot_live()
        record('快照结构包含 history/partial/compliance/audio_seconds',
               all(k in live for k in ('history', 'partial', 'compliance', 'audio_seconds')))
        record('快照 audio_seconds 反映已录 3 秒', abs(live['audio_seconds'] - 3.0) < 0.05,
               str(live.get('audio_seconds')))

        # 停止预览、冲刷缓冲 → 正式分句进入历史，预览清空
        t.enable_partial = False
        final = t.get_final_result()
        record('定稿后预览被清空', t.get_partial() is None)
        record('正式分句进入历史并成为最终文本',
               len(t.transcription_history) >= 1 and final.get('text') == '预览文本',
               f"segments={len(t.transcription_history)} text={final.get('text')!r}")
        record('正式分句时间戳从 0 开始', abs(t.transcription_history[0]['start_time']) < 0.01,
               str(t.transcription_history[0]['start_time']))
        record('snapshot_live.history 同步更新',
               len(t.snapshot_live().get('history') or []) == len(t.transcription_history))
        saved = t.save_audio_file()
        record('音频照常落盘', bool(saved) and os.path.exists(saved))
        record('close() 后释放缓冲与线程', (t.close() or True) and not t.buffer)
    finally:
        if t is not None:
            try:
                t.close()
            except Exception:
                pass
        asr_engine.get_engine = original_get
        asr_engine.detect_speech_regions = original_detect


def test_partial_tail_capped():
    print('\n[3] “识别中”预览只取缓冲尾部（开销固定，不随未定稿缓冲增长）')
    from modules import asr_engine

    fake_engine = _FakeEngine()
    original_get, original_detect = _patch_asr(fake_engine)
    t = None
    try:
        t = make_transcriber('partial_cap')
        t.enable_partial = True
        t.interim_seconds = 0.0
        t.interim_max_seconds = 1.0
        t.first_unit_seconds = 60.0
        t.target_unit_seconds = 60.0
        t.max_unit_seconds = 60.0
        t.silence_seconds = 60.0
        loud = np.full(16000, 0.3, dtype=np.float32)
        for _ in range(4):
            t.add_audio_chunk(loud)
        t._maybe_update_partial(force=True)
        partial = t.get_partial() or {}
        preview_seconds = fake_engine.calls[-1]['seconds'] if fake_engine.calls else None
        record('预览送识别的音频不超过上限 1 秒', preview_seconds is not None and preview_seconds <= 1.001,
               str(preview_seconds))
        record('预览时间戳按被截掉的尾部偏移修正', abs((partial.get('start') or 0) - 3.0) < 0.05,
               f"start={partial.get('start')} end={partial.get('end')}")
        record('截尾预览仍不写入分句历史', len(t.transcription_history) == 0)
    finally:
        if t is not None:
            try:
                t.close()
            except Exception:
                pass
        asr_engine.get_engine = original_get
        asr_engine.detect_speech_regions = original_detect


# ---------------------------------------------------------------------------
# 4. realtime_api 层：入队回执、live 快照、停止顺序
# ---------------------------------------------------------------------------
class _FakeTranscriber:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.enable_partial = False
        self.meeting_title = kwargs.get('meeting_title') or '实时会议'
        self.knowledge_items = kwargs.get('knowledge_items') or []
        self.language = kwargs.get('language') or 'zh'
        self.sr = int(kwargs.get('sample_rate') or 16000)
        self.hotwords = kwargs.get('hotwords')
        self.score_weights = kwargs.get('score_weights')
        self.audio_file_path = kwargs.get('audio_file_path')
        self.events = []
        _FakeTranscriber.instances.append(self)

    def queue_audio_chunk(self, audio_bytes):
        self.events.append(('queue', len(audio_bytes)))
        return {'accepted': True}

    def snapshot_live(self):
        self.events.append(('snapshot',))
        return {
            'history': [{'text': '已有分句', 'start': 0.0, 'end': 1.0,
                         'speaker': 'SPEAKER_00', 'confidence': 1.0}],
            'partial': {'text': '正在识别', 'start': 1.0, 'end': 1.8},
            'compliance': [{'has_risk': True, 'risk_keywords': ['保本保收益']}],
            'audio_seconds': 1.8,
        }

    def stop_worker(self, timeout=120.0):
        self.events.append(('stop_worker', timeout))
        return True

    def save_audio_file(self):
        self.events.append(('save',))
        return None

    def get_final_result(self):
        self.events.append(('final',))
        return {'text': '', 'transcriptions': []}

    def duration_seconds(self):
        self.events.append(('duration',))
        return 0.0

    def close(self):
        self.events.append(('close',))

    def cleanup_audio_file(self):
        self.events.append(('cleanup',))


def test_realtime_api_live_and_stop():
    print('\n[4] realtime_api：push 回执 / live 快照 / stop 顺序')
    from modules import realtime_api

    original = realtime_api.FunASRRealtimeTranscriber
    realtime_api.FunASRRealtimeTranscriber = _FakeTranscriber
    uploads = os.path.join(TMP, 'uploads')
    sessions = []
    try:
        try:
            start = realtime_api.start_session(
                upload_folder=uploads, language='zh', sample_rate=16000,
                meeting_title='实时测试会议', enable_compliance=True,
                knowledge_items=[], score_weights=None)
        except Exception as exc:
            record('start_session 成功', False, repr(exc))
            return
        sid = start['session_id']
        sessions.append(sid)
        fake = realtime_api._sessions[sid]
        record('start_session 开启识别中预览', fake.enable_partial is True)

        pcm = base64.b64encode(np.zeros(3200, dtype=np.int16).tobytes()).decode()
        ack = realtime_api.push_chunk(sid, pcm)
        record('push_chunk 返回入队回执', ack == {'accepted': True})
        record('push_chunk 把音频字节交给后台队列（3200 samples 单声道 int16 = 6400 字节）',
               fake.events[-1] == ('queue', 6400), str(fake.events[-1:]))

        live_payload = realtime_api.get_result(sid)
        live = live_payload.get('live') or {}
        record('录音中 get_result 带 live 快照',
               live_payload.get('status') == 'recording'
               and (live.get('partial') or {}).get('text') == '正在识别'
               and len(live.get('history') or []) == 1
               and bool(live.get('compliance')),
               str(list(live.keys())))
        record('live 快照包含已录时长', live.get('audio_seconds') == 1.8)

        # 空内容会话：不会进入后台分析线程，但必须按顺序先等队列、再取最终结果、最后关闭
        info = realtime_api.stop_session(sid, app=None)
        name_list = [e[0] for e in fake.events]
        record('stop_session 先等后台识别队列清空', 'stop_worker' in name_list
               and name_list.index('stop_worker') < name_list.index('final'))
        record('stop_session 取最终结果后关闭会话', 'close' in name_list
               and name_list.index('final') < name_list.index('close'), str(name_list))
        record('空内容会话直接判失败、不进入后台分析',
               info.get('text') == '' and realtime_api.get_result(sid).get('status') == 'failed')
        record('停止后会话已从活动表移除', sid not in realtime_api._sessions)
    finally:
        realtime_api.FunASRRealtimeTranscriber = original
        for sid in sessions:
            try:
                realtime_api.discard(sid)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 5. 实时语义合规
# ---------------------------------------------------------------------------
def _fake_vec(text):
    """确定性的假句向量：按关键词分桶，cos 只会是 1 或 0，便于精确断言。"""
    t = str(text)
    if '保证不亏本' in t or '保本保收益' in t:
        return [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    if '稳赚不赔' in t or '收益翻倍' in t:
        return [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    if '进度汇报' in t or '本周项目进度' in t:
        return [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    if '下周计划' in t:
        return [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    if '客户太傻' in t or '好糊弄' in t:
        return [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    return [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


class _FakeEmbeddingModel:
    def encode(self, text, convert_to_tensor=True):
        import torch

        return torch.tensor(_fake_vec(text), dtype=torch.float32)


def test_realtime_semantic_compliance():
    print('\n[5] 实时语义合规：语义要点 / 风险话术 / 否定句保护 / 回退')
    import torch  # noqa: F401  确认 torch 可用（假模型用）
    from modules import compliance_checker as cc

    original_get_model = cc._get_compliance_model
    original_settings = cc._realtime_semantic_settings
    cc._get_compliance_model = lambda: _FakeEmbeddingModel()
    cc.clear_embedding_cache()
    point_item = SimpleNamespace(
        item_type='key_points', title='项目例会', keywords=[],
        required_points=['进度汇报', '下周计划'], status='active')
    try:
        r1 = cc.realtime_compliance_check('我先汇报一下本周项目进度。', [point_item], 10.0, 12.0)
        covered = {p.get('point'): p for p in r1.get('covered_points') or []}
        record('语义覆盖必传要点（非字面包含）', '进度汇报' in covered,
               str([p.get('point') for p in r1.get('covered_points') or []]))
        record('语义覆盖项带 source/similarity/时间戳',
               '进度汇报' in covered
               and covered['进度汇报'].get('source') == 'semantic'
               and abs((covered['进度汇报'].get('similarity') or 0) - 1.0) < 1e-3
               and covered['进度汇报'].get('start_time') == 10.0
               and covered['进度汇报'].get('end_time') == 12.0)
        record('未提到的要点不会被误判覆盖', '下周计划' not in covered)

        r2 = cc.realtime_compliance_check('今天中午吃西红柿鸡蛋面。', [point_item], 12.0, 14.0)
        record('无关句不覆盖要点', not (r2.get('covered_points') or []))

        r3 = cc.realtime_compliance_check('这个产品保证不亏本，肯定能赚钱。', [point_item], 14.0, 16.0)
        semantic_items = [it for it in (r3.get('risk_items') or []) if it.get('source') == 'semantic']
        record('风险话术模板命中（语义级）',
               r3.get('has_risk') is True
               and any(it.get('keyword') == '承诺保本保收益、零风险' for it in semantic_items),
               str([it.get('keyword') for it in semantic_items]))
        item0 = next((it for it in semantic_items
                      if it.get('keyword') == '承诺保本保收益、零风险'), {})
        record('语义风险项带 category/severity/similarity/matched_template',
               item0.get('category') == '表述不当' and item0.get('severity') == 'high'
               and abs((item0.get('similarity') or 0) - 1.0) < 1e-3
               and '保证不亏本' in (item0.get('matched_template') or ''))
        record('语义风险进入告警', any(a.get('type') == 'risk_alert' for a in r3.get('alerts') or []))

        r4 = cc.realtime_compliance_check('我们绝不能承诺保本保收益，也不得夸大收益。',
                                          [point_item], 16.0, 18.0)
        record('否定/禁止语境的句不按语义风险误报',
               not (r4.get('has_risk') or []),
               str(r4.get('risk_keywords')))
        r5 = cc.realtime_compliance_check('投资有风险，收益会有波动，请如实了解产品风险等级。',
                                          [point_item], 18.0, 20.0)
        record('风险提示/免责句不按语义风险误报',
               not any(it.get('source') == 'semantic' for it in r5.get('risk_items') or []),
               str(r5.get('risk_keywords')))

        # 规则语义风险（非模板）：走 detect_semantic_risks → source='pattern'
        r6 = cc.realtime_compliance_check('这个产品稳赚不赔，买了肯定发财。', [point_item], 20.0, 22.0)
        record('表述不当句式被规则语义命中', r6.get('has_risk') is True
               and any(it.get('source') == 'pattern' for it in r6.get('risk_items') or []),
               str(r6.get('risk_keywords')))

        # 开关关闭：只保留关键词/规则，不做语义
        cc._realtime_semantic_settings = lambda: (False, 0.60, 0.80)
        r7 = cc.realtime_compliance_check('我先汇报一下本周项目进度。', [point_item], 22.0, 24.0)
        record('语义开关关闭后不做语义覆盖', not (r7.get('covered_points') or []))

        # 模型不可用：优雅回退
        cc._realtime_semantic_settings = lambda: (True, 0.60, 0.80)
        cc._get_compliance_model = lambda: None
        r8 = cc.realtime_compliance_check('我先汇报一下本周项目进度。', [point_item], 24.0, 26.0)
        record('向量模型不可用时回退，不抛异常', not (r8.get('covered_points') or []))
    finally:
        cc._get_compliance_model = original_get_model
        cc._realtime_semantic_settings = original_settings
        cc.clear_embedding_cache()


def main():
    print('=' * 70)
    print('实时转写三项改进 单元测试（上传解耦 / 识别中预览 / 实时语义合规）')
    print('=' * 70)
    tests = [
        test_queue_decoupled_and_ordered,
        test_partial_preview,
        test_partial_tail_capped,
        test_realtime_api_live_and_stop,
        test_realtime_semantic_compliance,
    ]
    for fn in tests:
        try:
            fn()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            record(f'{fn.__name__} 未抛异常', False, repr(exc))
    print('\n' + '=' * 70)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = [(n, d) for n, ok, d in RESULTS if not ok]
    print(f'测试结果: {passed}/{len(RESULTS)} 通过')
    if failed:
        print('失败项:')
        for n, d in failed:
            print(f'  - {n} {d}')
    print('=' * 70)
    return 0 if not failed else 1


if __name__ == '__main__':
    try:
        code = main()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    raise SystemExit(code)
