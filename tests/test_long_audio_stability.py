# -*- coding: utf-8 -*-
"""
长音频稳定性 / 实时会话清理 / 中断恢复 测试。

覆盖本次三个「长会议不卡、不崩、不留烂摊子」改进：
  1. 录音边录边写盘（_AudioSpool）：内存只保留当前识别缓冲，整场录音不再囤在内存；
     读回区间、补写、关闭、无路径时退回内存都正常；
  2. 实时说话人增量归属：只处理新增音频、用 CAM++ 声纹（阈值 0.5），
     在 gt_2spk / gt_meeting 两个真实样例上说话人数与整场聚类一致；
     长录音停止时保留增量结果，不做会随录音时长线性变慢的全量重算；
  3. 关闭页面/断网的实时会话按闲置时间自动清理并删半截录音；并发会话数有上限；
  4. 服务重启后把上次 `processing` 的会议标成 failed（可点「重新分析」），
     `POST /api/meetings/<id>/reanalyze` 重新排队分析，非法状态/缺音频返回 409。

运行：python tests/test_long_audio_stability.py
"""
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime
from unittest import mock

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

_TMP = tempfile.mkdtemp(prefix='long_audio_stability_test_')
os.environ['DATABASE_URL'] = 'sqlite:///' + os.path.join(_TMP, 'test.db').replace('\\', '/')
os.environ['RECORDS_ROOT'] = os.path.join(_TMP, 'records')
os.environ['UPLOADS_ROOT'] = os.path.join(_TMP, 'uploads')
os.environ.setdefault('ENABLE_TEXT_MODELS', 'false')

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import app as app_module  # noqa: E402
from app import app  # noqa: E402
from config import Config  # noqa: E402
from database import db  # noqa: E402
from models import Meeting, Transcription  # noqa: E402
from modules import realtime_api, speaker_diarization, startup_recovery  # noqa: E402
from modules.funasr_transcriber import (  # noqa: E402
    FunASRRealtimeTranscriber, _AudioSpool,
)

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


def _tone(seconds, value):
    sr = 16000
    return value * np.sin(2 * np.pi * 440 * np.arange(int(sr * seconds)) / sr).astype(np.float32)


# ---------------------------------------------------------------- 1. _AudioSpool
def test_spool_writes_incrementally():
    path = os.path.join(_TMP, 'spool_a.wav')
    spool = _AudioSpool(path, 16000)
    spool.append(_tone(0.5, 0.25))
    assert spool.on_disk and spool.samples == 8000 and os.path.exists(path)
    size_after_first = os.path.getsize(path)
    spool.append(_tone(0.5, 0.5))
    record('录音每块追加后立即落盘', os.path.getsize(path) > size_after_first
           and spool.samples == 16000 and spool.on_disk)
    record('录音已写盘时不再把整段留在内存', len(spool._memory) == 0)

    part = spool.read_range(0.25, 0.75)
    record('按时间区间读回磁盘录音', part.size == 8000 and float(np.max(np.abs(part))) > 0.1)
    whole = spool.read_range(0.0, 1.0)
    record('整段读回长度与内容一致', whole.size == 16000
           and abs(float(whole[:8000].max()) - 0.25) < 0.01
           and abs(float(whole[8000:].max()) - 0.5) < 0.01)

    resolved = spool.ensure_file()
    record('ensure_file 返回磁盘文件路径', resolved == path and os.path.exists(path))

    spool.close()
    before = spool.samples
    spool.append(_tone(0.5, 0.2))
    record('关闭后不再接收音频', spool.samples == before and len(spool._memory) == 0)


def test_spool_memory_fallback():
    spool = _AudioSpool(None, 16000)
    spool.append(_tone(0.25, 0.3))
    spool.append(_tone(0.25, 0.6))
    record('未配置路径时退回内存缓冲', not spool.on_disk and spool.samples == 8000
           and len(spool._memory) == 2)
    part = spool.read_range(0.0, 0.5)
    record('内存缓冲可读回', part.size == 8000 and float(np.max(np.abs(part))) > 0.2)
    record('无路径时 ensure_file 返回 None', spool.ensure_file() is None)


# ---------------------------------------------------------------- 2. 转写器用流式缓冲
def test_transcriber_streams_to_disk():
    path = os.path.join(_TMP, 'realtime_stream.wav')
    transcriber = FunASRRealtimeTranscriber(audio_file_path=path, sample_rate=16000)
    record('转写器不再保存整场录音列表', not hasattr(transcriber, 'all_audio_data'))

    silence = np.zeros(8000, dtype=np.float32)  # 0.5s 静音，不会触发识别/模型加载
    for _ in range(3):
        transcriber.add_audio_chunk(silence)
    record('转写器接收音频后边录边落盘', transcriber.spool.on_disk
           and transcriber.spool.samples == 24000
           and abs(transcriber.duration_seconds() - 1.5) < 1e-6)
    record('转写器内存只留当前缓冲（未识别静音）',
           transcriber.spool.samples == 24000 and len(transcriber.spool._memory) == 0)

    saved = transcriber.save_audio_file()
    info = sf.info(saved)
    record('停止时音频文件完整', saved == path and info.frames == 24000
           and abs(info.duration - 1.5) < 0.01)
    transcriber.cleanup_audio_file()
    record('清理后删除录音文件', not os.path.exists(path))


def test_finalize_long_audio_keeps_incremental_labels():
    transcriber = FunASRRealtimeTranscriber(audio_file_path=None, sample_rate=16000)
    transcriber.spool.samples = 250 * 16000  # 250 秒长录音
    transcriber.transcription_history = [{
        'text': '测试句子。', 'start_time': 0.5, 'end_time': 5.0,
        'speaker': 'SPEAKER_00', 'confidence': 0.9,
    }]
    transcriber.speaker_segments = [{'start': 0.0, 'end': 10.0, 'speaker': 'SPEAKER_01'}]
    with mock.patch.object(speaker_diarization, 'speaker_diarization_simple',
                           side_effect=AssertionError('长录音不应做全量重算')) as full_mock:
        ok = transcriber._finalize_speaker_labels()
    record('长录音停止时保留增量说话人标签（不触发全量重算）',
           ok and not full_mock.called
           and transcriber.transcription_history[0]['speaker'] == 'SPEAKER_01')


# ---------------------------------------------------------------- 3. 说话人增量归属
def test_incremental_diarization_accuracy():
    from modules.audio_io import resample
    base = os.path.join(BASE_DIR, 'tests', 'test_audio_files')
    for name, expected in (('gt_2spk.wav', 2), ('gt_meeting.wav', 3)):
        y, sr = sf.read(os.path.join(base, name), dtype='float32')
        if y.ndim > 1:
            y = y[:, 0]
        if sr != 16000:
            y = resample(y, sr, 16000)
            sr = 16000
        centroids, ids, counts = [], [], []
        segments = []
        step = 10.0
        start = 0.0
        duration = len(y) / sr
        while start < duration - 0.05:
            end = min(duration, start + step)
            result = speaker_diarization.incremental_diarize(
                y[int(start * sr):int(end * sr)], sr=sr,
                centroids=centroids, speaker_ids=ids, counts=counts)
            centroids = result['centroids']
            ids = result['speaker_ids']
            counts = result['counts']
            for turn in result['turns']:
                segments.append({'start': turn['start'] + start,
                                 'end': turn['end'] + start,
                                 'speaker': turn['speaker']})
            start = end
        speakers = sorted({t['speaker'] for t in segments})
        record(f'增量归属说话人数与整场一致 {name}', len(speakers) == expected
               and len(centroids) == expected
               and all(len(c) == 192 for c in centroids),
               f'{len(speakers)} 人 {speakers}，质心维度 {[len(c) for c in centroids]}')
        total = sum(t['end'] - t['start'] for t in segments)
        record(f'增量归属覆盖了绝大部分语音 {name}', total > duration * 0.5,
               f'覆盖 {total:.1f}s / {duration:.1f}s')


def test_incremental_dimension_guard():
    y = _tone(1.5, 0.3)
    old_centroids = [np.ones(4, dtype=np.float32) / 2.0]
    fake_embeddings = np.ones((1, 192), dtype=np.float32) / np.sqrt(192.0)
    with mock.patch.object(speaker_diarization, 'detect_speech_regions',
                           return_value=[(0.0, 1.0)]), \
            mock.patch.object(speaker_diarization, 'extract_embeddings',
                              return_value=([(0.0, 1.0)], fake_embeddings)):
        result = speaker_diarization.incremental_diarize(
            y, sr=16000, centroids=old_centroids, speaker_ids=['SPEAKER_00'], counts=[1])
    record('声纹维度不一致时跳过本批归属而不报错',
           result['turns'] == [] and len(result['centroids']) == 1
           and len(result['centroids'][0]) == 4 and result['speaker_ids'] == ['SPEAKER_00'])


# ---------------------------------------------------------------- 4. 实时会话清理
def test_idle_session_pruned():
    class _FakeTranscriber:
        def __init__(self):
            self.cleaned = 0

        def cleanup_audio_file(self):
            self.cleaned += 1

    now = time.time()
    idle_sid = 'prune-idle-test'
    alive_sid = 'prune-alive-test'
    fake = _FakeTranscriber()
    with realtime_api._lock:
        realtime_api._sessions[idle_sid] = fake
        realtime_api._last_active[idle_sid] = now - 2000
        realtime_api._results[idle_sid] = {
            'status': 'recording', 'progress': 0, 'message': '录音中...',
            'meeting_id': None, 'result': None, 'updated_at': now - 2000,
        }
        realtime_api._sessions[alive_sid] = _FakeTranscriber()
        realtime_api._last_active[alive_sid] = now
        realtime_api._results[alive_sid] = {
            'status': 'recording', 'progress': 0, 'message': '录音中...',
            'meeting_id': None, 'result': None, 'updated_at': now,
        }
    try:
        realtime_api._prune(now=now)
        record('闲置会话被自动清理并删除半截录音',
               idle_sid not in realtime_api._sessions and fake.cleaned == 1)
        record('闲置会话状态标为失败', realtime_api._results[idle_sid].get('status') == 'failed'
               and '闲置' in realtime_api._results[idle_sid].get('message', ''))
        record('仍在活动的会话不受影响', alive_sid in realtime_api._sessions)
    finally:
        with realtime_api._lock:
            for sid in (idle_sid, alive_sid):
                realtime_api._sessions.pop(sid, None)
                realtime_api._results.pop(sid, None)
                realtime_api._last_active.pop(sid, None)


def test_session_limit():
    old_limit = Config.REALTIME_MAX_SESSIONS
    sid = 'limit-test'
    try:
        Config.REALTIME_MAX_SESSIONS = 1
        with realtime_api._lock:
            realtime_api._sessions[sid] = object()
            realtime_api._last_active[sid] = time.time()
        raised = False
        try:
            realtime_api.start_session(upload_folder=os.path.join(_TMP, 'uploads'))
        except realtime_api.SessionLimitError:
            raised = True
        record('实时会话数达到上限时拒绝新建', raised and realtime_api.active_sessions() == 1)
    finally:
        Config.REALTIME_MAX_SESSIONS = old_limit
        with realtime_api._lock:
            realtime_api._sessions.pop(sid, None)
            realtime_api._last_active.pop(sid, None)


# ---------------------------------------------------------------- 5. 崩溃恢复 / 重新分析
def _new_meeting(**kwargs):
    defaults = dict(title='恢复测试会议', date=datetime(2026, 12, 21, 10, 0, 0),
                    status='processing', duration=60, summary='')
    defaults.update(kwargs)
    meeting = Meeting(**defaults)
    db.session.add(meeting)
    db.session.commit()
    return meeting


def test_startup_recovery_and_reanalyze():
    with app.app_context():
        db.create_all()
        stale = _new_meeting()
        stale_id, stale_docs = stale.id, stale.documents_dir
        healthy = _new_meeting(title='已完成会议', status='finished', summary='正常摘要')
        healthy_id = healthy.id
        db.session.add(Transcription(meeting_id=stale_id, speaker='SPEAKER_00',
                                     text='上次只转写了一部分。', start_time=0.0,
                                     end_time=3.0, confidence=1.0, language='zh'))
        db.session.commit()

    recovered = startup_recovery.recover_interrupted_meetings(app)
    with app.app_context():
        stale = Meeting.query.get(stale_id)
        healthy = Meeting.query.get(healthy_id)
        record('启动恢复：上次处理中的会议标为失败', stale_id in recovered
               and stale.status == 'failed')
        record('启动恢复：失败摘要写明中断原因', stale.summary == startup_recovery.INTERRUPTED_SUMMARY)
        record('启动恢复：刷新了三份文档', bool(stale.documents_dir)
               and os.path.isdir(stale.documents_dir)
               and len(os.listdir(stale.documents_dir)) == 3)
        record('启动恢复：已完成的会议不受影响', healthy.status == 'finished'
               and healthy.summary == '正常摘要')
        record('启动恢复第二次运行无事可做', startup_recovery.recover_interrupted_meetings(app) == [])

    # 重新分析接口
    audio_path = os.path.join(_TMP, 'reanalyze.wav')
    sf.write(audio_path, np.zeros(1600, dtype=np.float32), 16000)
    with app.app_context():
        failed = _new_meeting(title='待重试会议', status='failed',
                              summary=startup_recovery.INTERRUPTED_SUMMARY,
                              audio_path=audio_path)
        failed_id = failed.id
        db.session.add(Transcription(meeting_id=failed_id, speaker='SPEAKER_00',
                                     text='旧的转写。', start_time=0.0, end_time=1.0,
                                     confidence=1.0, language='zh'))
        no_audio = _new_meeting(title='无音频会议', status='failed',
                                audio_path=os.path.join(_TMP, 'missing.wav'))
        no_audio_id = no_audio.id
        db.session.commit()

    calls = []

    def fake_process(meeting_id, path, enable_diarization, enable_compliance):
        calls.append((meeting_id, path, enable_diarization, enable_compliance))

    client = app.test_client()
    with mock.patch.object(app_module, '_process_meeting_async', side_effect=fake_process):
        resp = client.post(f'/api/meetings/{failed_id}/reanalyze')
        body = resp.get_json() or {}
        record('重新分析接口返回 200 并排队', resp.status_code == 200 and body.get('code') == 200)
        record('重新分析线程收到原音频与完整分析开关',
               len(calls) == 1 and calls[0] == (failed_id, audio_path, True, True),
               str(calls))
    with app.app_context():
        failed = Meeting.query.get(failed_id)
        remaining = Transcription.query.filter_by(meeting_id=failed_id).count()
        record('重新分析前旧结果被清空、状态改为处理中',
               failed.status == 'processing' and failed.total_score is None
               and remaining == 0)

    resp = client.post(f'/api/meetings/{failed_id}/reanalyze')
    record('处理中的会议再次请求重新分析返回 409', resp.status_code == 409)
    resp = client.post(f'/api/meetings/{no_audio_id}/reanalyze')
    body = resp.get_json() or {}
    record('音频已丢失时返回 409 并说明原因', resp.status_code == 409
           and '音频文件不存在' in body.get('message', ''))


def main():
    print('=== 长音频稳定性 / 中断恢复 测试 ===')
    tests = [
        ('录音边录边写盘', test_spool_writes_incrementally),
        ('无路径退回内存', test_spool_memory_fallback),
        ('转写器边录边写盘', test_transcriber_streams_to_disk),
        ('长录音停止保留增量标签', test_finalize_long_audio_keeps_incremental_labels),
        ('说话人增量归属准确度', test_incremental_diarization_accuracy),
        ('声纹维度兜底', test_incremental_dimension_guard),
        ('闲置会话自动清理', test_idle_session_pruned),
        ('实时会话上限', test_session_limit),
        ('启动恢复与重新分析', test_startup_recovery_and_reanalyze),
    ]
    for name, func in tests:
        try:
            func()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            record(name, False, f'异常: {exc}')
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f'\n通过 {passed}/{len(RESULTS)}')
    return 0 if passed == len(RESULTS) else 1


if __name__ == '__main__':
    try:
        code = main()
    finally:
        shutil.rmtree(_TMP, ignore_errors=True)
    sys.exit(code)
