"""
实时语音转写（流式）。

流程：浏览器每 500ms 发送一块 16bit PCM 音频 → 服务端按静音断句累积 →
调用本地 FunASR 识别（含标点恢复）→ 推送分句结果 → 停止时保存音频、
用整段录音重新识别一遍并执行完整分析（说话人分离 / 摘要 / 合规）后写库。

断句与识别策略（实测依据见 modules/asr_engine.group_speech_regions）：
  - 静音判据按近期语音电平自适应，不再用固定 RMS 阈值 —— 固定阈值在
    手机外放教学视频（背景音乐把电平抬到 0.06 以上）或音量偏低的录音里
    会持续判错，把一句话切成 0.3~1 秒的碎片；
  - 缓冲先经 VAD 确认有语音才送识别，纯静音/纯噪声不识别，
    避免识别模型吐幻觉文本（旧版会输出「分下。」「开把星。」这类内容）；
  - 缓冲交给引擎时先并成「一段连续发言」再整体解码，长上下文更准；
  - 缓冲区够长时只在「停顿处」切一段送识别，剩下的音频留到下一轮，
    绝不在句子中间切开 —— 切开处的字会被前后两个单元各识别半截。

相比旧实现修正的问题：
  1. 旧版本用 `total_start_time` 只在「识别出文字」时才推进，静音或识别
     失败时会漏加时长，后续分句时间戳整体前移、与音频错位；
  2. 旧版本用 `len(all_audio_data) * 0.1` 估算时长，块长实际不固定（浏览器
     定时器抖动），会议时长经常算错；
  3. 旧版本丢弃了前端传入的会议标题，回放列表里全是「实时转写会议 」；
  4. 旧版本用正则给文本硬补标点（在某些字后面无脑加「？」），文本会被改坏，
     现在直接用 FunASR 的标点恢复模型；
  5. 断线时转写器不回收，长时间运行会持续占用内存。
"""
import base64
import os
import queue
import threading
import time
import uuid

import numpy as np
import soundfile as sf

from modules.audio_io import DEFAULT_SR, save_wav
from modules.meeting_store import save_meeting

transcribers = {}


class _AudioSpool:
    """
    录音缓冲：边录边把采样点写进 WAV 文件，内存里不再保存整场录音。

    旧实现把所有音频块留在 all_audio_data 列表里，录一小时常驻两百多兆，
    而且每次刷新说话人都要把整段重新拼接、重算。现在每块音频只经过这里
    落盘（每次追加一小段，文件头随之更新），内存里只留尚未识别的当前缓冲。
    未配置音频路径（单元测试等场景）或写盘失败时，退回内存列表兜底。
    """

    def __init__(self, path, sr):
        self.path = path
        self.sr = int(sr)
        self.samples = 0
        self._file_samples = 0
        self._memory = []
        self._has_file = False
        self._closed = False
        self._lock = threading.Lock()
        if path:
            try:
                parent = os.path.dirname(os.path.abspath(path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with sf.SoundFile(path, mode='w', samplerate=self.sr,
                                  channels=1, subtype='PCM_16'):
                    pass
                self._has_file = True
            except Exception as exc:
                print(f'[实时转写] 无法创建录音文件，退回内存缓冲: {exc}')
                self._has_file = False

    @property
    def on_disk(self):
        return self._has_file

    def append(self, chunk):
        chunk = np.asarray(chunk, dtype=np.float32).ravel()
        if chunk.size == 0:
            return
        with self._lock:
            if self._closed:
                return
            if self._has_file:
                try:
                    with sf.SoundFile(self.path, mode='r+') as handle:
                        handle.seek(0, 2)
                        handle.write(chunk)
                    self._file_samples += int(chunk.size)
                    self.samples += int(chunk.size)
                    return
                except Exception as exc:
                    print(f'[实时转写] 写入录音文件失败，后续音频退回内存: {exc}')
                    self._has_file = False
            self._memory.append(chunk.astype(np.float32).copy())
            self.samples += int(chunk.size)

    def read_range(self, start_seconds, end_seconds):
        """取回 [start, end) 的音频副本（磁盘部分是整场录音的前缀）。"""
        sr = self.sr
        with self._lock:
            total = self.samples
            file_n = min(self._file_samples, total)
            start = max(0, min(total, int(round(float(start_seconds) * sr))))
            end = max(start, min(total, int(round(float(end_seconds) * sr))))
            memory_chunks = list(self._memory)
            has_file = self._has_file
            path = self.path
        if end <= start:
            return np.zeros(0, dtype=np.float32)
        parts = []
        file_end = min(end, file_n)
        if has_file and file_end > start:
            try:
                with sf.SoundFile(path, mode='r') as handle:
                    handle.seek(start)
                    data = handle.read(frames=file_end - start, dtype='float32',
                                       always_2d=True)
                parts.append(np.asarray(data[:, 0], dtype=np.float32))
            except Exception as exc:
                print(f'[实时转写] 读取录音文件失败: {exc}')
                parts.append(np.zeros(file_end - start, dtype=np.float32))
        if end > file_n and memory_chunks:
            memory_start = max(start, file_n) - file_n
            memory_end = end - file_n
            all_memory = np.concatenate(memory_chunks)
            piece = all_memory[memory_start:memory_end]
            if len(piece):
                parts.append(piece.astype(np.float32))
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(parts)

    def ensure_file(self):
        """确保全部采样点都落到 path（此前退回内存的部分在这里补写一次）。"""
        if not self.path or self.samples == 0:
            return None
        with self._lock:
            if self._has_file and self._file_samples >= self.samples:
                return self.path
            if not self._memory:
                return self.path if self._has_file else None
            audio = np.concatenate(self._memory)
            try:
                if self._has_file and self._file_samples > 0:
                    with sf.SoundFile(self.path, mode='r+') as handle:
                        handle.seek(self._file_samples)
                        handle.write(audio)
                    self._file_samples += int(audio.size)
                else:
                    save_wav(self.path, audio, self.sr)
                    self._file_samples = int(audio.size)
                self._has_file = True
                self._memory = []
                return self.path
            except Exception as exc:
                print(f'[实时转写] 补写录音文件失败: {exc}')
                return None

    def close(self):
        """释放内存缓冲（不再接收音频）。磁盘上的文件由调用方决定保留或删除。"""
        with self._lock:
            self._closed = True
            self._memory = []

# 连续静音超过该时长即认为一段话说完，立刻送识别。0.35 秒太短：一句话中间的
# 换气、语气停顿都会被当成句尾，实测把讲解切成 0.3~1 秒的碎片。
SILENCE_SECONDS = 0.6
# 静音按 20ms 帧统计，而不是按音频块（块大小 500ms，一个 0.45 秒的句间停顿
# 会被摊到两块里，每块都因含有语音而被判成「有语音」，停顿就永远检测不到）。
SILENCE_FRAME_MS = 20
# 静音能量判据的绝对下限（16bit PCM 归一化后的 RMS）
SILENCE_RMS_FLOOR = 0.01
# 静音能量判据的相对部分：低于「近期语音电平」的该比例视为静音。
# 固定阈值（旧版 0.012）在电平忽大忽小的录音里完全失效 —— 例如手机外放
# 教学视频，背景音乐把 RMS 抬到 0.06 以上，固定阈值几乎判不出静音；
# 反过来音量偏低的录音又会被判成一片静音。故改为按近期电平自适应。
SILENCE_REL_RATIO = 0.30
# 计算近期语音电平的滑动窗口长度（块数）与参考分位
LEVEL_WINDOW_CHUNKS = 40
LEVEL_PERCENTILE = 75
# 识别单元的软目标：缓冲区够长了就找一处停顿切一段送识别，剩余音频留到
# 下一轮。识别单元越长越准（见 asr_engine.group_speech_regions），但现场
# 展示不能等太久，6 秒是「够长」和「够快」的折中。
TARGET_UNIT_SECONDS = 6.0
# 识别单元的硬上限：连续说话一直不停顿时也必须切一刀，避免久不出结果。
MAX_UNIT_SECONDS = 15.0
# 在停顿处切分时留给下一轮的最短音频，避免切出很短的尾块
MIN_TAIL_SECONDS = 1.5
# 停顿判据：两个语音片段之间至少这么长才算可以用来切分的停顿
MIN_PAUSE_SECONDS = 0.25
# 连续说话时两次寻找切点的最小间隔，避免每个音频块都跑一遍 VAD
TARGET_CHECK_INTERVAL_SECONDS = 1.0
# 最短识别片段，过短不作为独立分句
MIN_CHUNK_SECONDS = 0.4
# 实时说话人标注的刷新间隔（秒）：间隔太短会频繁重算声纹特征，
# 太长则用户看不到说话人区分。1 分钟音频重算一次约 0.2~0.3s，取自适应值。
SPEAKER_REFRESH_SECONDS = 15.0
# 录到该长度之后才开始做说话人标注（太短判不准，也没有区分价值）
SPEAKER_MIN_SECONDS = 8.0


def _pick_cut_seconds(regions, duration, min_pause=MIN_PAUSE_SECONDS,
                      min_tail=MIN_TAIL_SECONDS):
    """
    在停顿处挑一个切点：尽量靠后，但要给下一轮留够至少 min_tail 秒。

    只选「两段语音之间确实有停顿」的位置，绝不从一句话中间切开 ——
    切开处的字会被两个单元各识别半截，既丢字又前后串词（实测这是
    实时文本出现半截句子的主因）。
    """
    cut = None
    for index in range(len(regions) - 1):
        end = regions[index][1]
        pause = regions[index + 1][0] - end
        if pause >= min_pause and end <= duration - min_tail:
            cut = end
    return cut


def _speaker_refresh_interval(recorded_seconds, base_seconds):
    """
    实时说话人标注的刷新间隔随录音时长自适应增长。

    增量刷新只处理上次之后的新音频（开销与新增时长成正比），间隔放大是为了减少
    频繁重标带来的标签抖动与线程切换：10 分钟之后间隔放大为 min(120s, 时长/10)，
    1 小时会议每 2 分钟刷一次，现场观感不变。
    """
    if recorded_seconds <= 300:
        return base_seconds
    return max(base_seconds, min(120.0, recorded_seconds / 10))


class FunASRRealtimeTranscriber:
    """实时转写会话状态：音频缓冲、分句历史、音频落盘。"""

    def __init__(self, language='zh', knowledge_items=None, audio_file_path=None,
                 score_weights=None, meeting_title=None, hotwords=None,
                 sample_rate=DEFAULT_SR):
        self.language = language
        self.knowledge_items = knowledge_items or []
        self.score_weights = score_weights
        self.meeting_title = meeting_title or '实时会议'
        self.hotwords = hotwords

        self.buffer = []
        self.audio_file_path = audio_file_path
        # 采集端实际采样率：浏览器可能给到 44100/48000，若一律按 16000 解释，
        # 静音断句阈值、录音时长、分句时间戳都会按错误比例计算。
        # 这里按真实采样率累积，识别时由引擎内部重采样到 16k。
        self.sr = int(sample_rate or DEFAULT_SR)
        # 边录边写盘：内存只保留尚未识别的当前缓冲（见 _AudioSpool）
        self.spool = _AudioSpool(audio_file_path, self.sr)

        # 实时参数：默认取 config 的环境变量配置（见 Config.REALTIME_*），
        # 配置读不到时退回模块常量，保证离线/测试路径也能直接实例化。
        self.silence_seconds = SILENCE_SECONDS
        self.first_unit_seconds = TARGET_UNIT_SECONDS
        self.target_unit_seconds = TARGET_UNIT_SECONDS
        self.max_unit_seconds = MAX_UNIT_SECONDS
        self.min_tail_seconds = MIN_TAIL_SECONDS
        self.min_pause_seconds = MIN_PAUSE_SECONDS
        self.speaker_refresh_seconds_base = SPEAKER_REFRESH_SECONDS
        try:
            from config import Config
            self.silence_seconds = float(Config.REALTIME_SILENCE_SECONDS)
            self.first_unit_seconds = float(Config.REALTIME_FIRST_UNIT_SECONDS)
            self.target_unit_seconds = float(Config.REALTIME_TARGET_UNIT_SECONDS)
            self.max_unit_seconds = float(Config.REALTIME_MAX_UNIT_SECONDS)
            self.min_tail_seconds = float(Config.REALTIME_MIN_TAIL_SECONDS)
            self.min_pause_seconds = float(Config.REALTIME_MIN_PAUSE_SECONDS)
            self.speaker_refresh_seconds_base = float(Config.REALTIME_SPEAKER_REFRESH_SECONDS)
        except Exception as exc:
            print(f'[实时转写] 读取实时参数失败，使用默认值: {exc}')

        self.silence_samples = 0
        self.is_speaking = False
        self.transcription_history = []
        # 实时比对过程中累计的合规告警（风险词命中 / 要点覆盖）
        self.compliance_history = []
        # 已提示过的必传要点：同一个点只弹一次提示，避免每句话都重复提醒
        self._announced_points = set()
        # 已提交识别的时间偏移，按「实际音频长度」推进，避免时间戳漂移
        self.committed_seconds = 0.0
        # 本会话尚未产出第一段结果：第一段话用更短的软目标，缩短首句时延
        self.first_result_pending = True
        # 近期块能量（用于自适应静音阈值，见 _silence_threshold）
        self.level_history = []
        # 上次在软目标处寻找切点时的缓冲长度
        self.last_target_check = 0.0
        # 说话人标注（实时增量、后台线程）：已处理到的音频长度、累计的簇质心与
        # 说话人编号、当前刷新出的说话人分段；停止收尾时会再做一次全量校准。
        self.speaker_processed_seconds = 0.0
        self.speaker_refresh_requested_seconds = 0.0
        self.speaker_centroids = []
        self.speaker_ids = []
        self.speaker_counts = []
        self._speaker_thread = None
        self._speaker_lock = threading.Lock()
        self._finalizing = False
        self.stopped = False
        self.speaker_segments = []
        # 异步识别（HTTP 实时转写专用）：音频块先入队、由独立线程按序识别，
        # 上传接口收到即返回，不再等识别完成；同步 add_audio_chunk 仍供
        # Socket.IO 通道与单元测试使用。
        self._audio_queue = None
        self._worker_thread = None
        self._worker_lock = threading.Lock()
        self._closing = False
        # “识别中”预览：只针对当前未定稿缓冲的尾部做一次识别，结果仅用于前端
        # 灰色占位显示；不写入 transcription_history、不参与合规与入库。
        self.enable_partial = False
        self.interim_seconds = 1.2
        self.interim_max_seconds = 6.0
        self._latest_partial = None
        self._partial_lock = threading.Lock()
        self._last_partial_at = 0.0
        try:
            from config import Config
            self.interim_seconds = max(0.3, float(Config.REALTIME_INTERIM_SECONDS))
            self.interim_max_seconds = max(1.0, float(Config.REALTIME_INTERIM_MAX_SECONDS))
        except Exception:
            pass

    def _current_target_seconds(self):
        """当前识别单元的软目标：第一段话用更短的单元，尽快给用户首句结果。"""
        if self.first_result_pending:
            return self.first_unit_seconds
        return self.target_unit_seconds

    # ---------- 说话人（实时增量标注） ----------

    def _relabel_history_from_turns(self, turns):
        """用给定的说话人时间段刷新所有已出分句的说话人标签。"""
        from modules import speaker_diarization

        labelled = speaker_diarization.assign_speakers_to_segments(
            [dict(segment) for segment in self.transcription_history], turns)
        for target, updated in zip(self.transcription_history, labelled):
            target['speaker'] = updated.get('speaker') or target.get('speaker')

    def _request_speaker_refresh(self):
        """
        请求在后台对「上次处理之后的新音频」做一次增量说话人归属。

        旧实现每次都在请求线程里把整场录音重算一遍（录音越长越慢，还会挡住
        出字）。现在每次只处理新增的一段（CAM++ 声纹，只算新音频），在独立
        线程里运行；已出分句的说话人标签会随下一次实时结果里的 `history`
        更新。停止收尾时对短录音再做一次全量校准（长录音保留增量结果，等
        后台完整分析用 CAM++ 凝聚聚类给出最终标签）。
        """
        with self._speaker_lock:
            if self._finalizing or not self.transcription_history:
                return False
            recorded = self.duration_seconds()
            if recorded <= 0 or recorded < SPEAKER_MIN_SECONDS:
                return False
            interval = _speaker_refresh_interval(recorded, self.speaker_refresh_seconds_base)
            if recorded - self.speaker_refresh_requested_seconds < interval:
                return False
            if self._speaker_thread is not None and self._speaker_thread.is_alive():
                return False
            self.speaker_refresh_requested_seconds = recorded
            worker = threading.Thread(target=self._speaker_refresh_worker,
                                      args=(recorded,), daemon=True,
                                      name='speaker-refresh')
            self._speaker_thread = worker
            worker.start()
            return True

    def _speaker_refresh_worker(self, target_seconds):
        """后台线程：只对 [speaker_processed_seconds, target_seconds) 的新音频做增量归属。"""
        try:
            start = self.speaker_processed_seconds
            if target_seconds - start < 0.2:
                return
            audio = self.spool.read_range(start, target_seconds)
            if audio.size == 0:
                return
            from modules import speaker_diarization

            result = speaker_diarization.incremental_diarize(
                audio=audio, sr=self.sr,
                centroids=self.speaker_centroids,
                speaker_ids=self.speaker_ids,
                counts=self.speaker_counts,
                use_model=True,
            )
            turns = []
            for turn in result.get('turns') or []:
                turns.append({
                    'start': round(float(turn['start']) + start, 2),
                    'end': round(float(turn['end']) + start, 2),
                    'speaker': turn['speaker'],
                })
            if turns:
                # 与上一批末尾同说话人且相邻的段合并，保持时间轴连续
                previous = self.speaker_segments[-1] if self.speaker_segments else None
                first = turns[0]
                if (previous and previous.get('speaker') == first['speaker']
                        and first['start'] - float(previous['end']) <= 0.6):
                    merged = dict(previous)
                    merged['end'] = first['end']
                    turns = [merged] + turns[1:]
                    self.speaker_segments = self.speaker_segments[:-1] + turns
                else:
                    self.speaker_segments.extend(turns)
            self.speaker_centroids = result.get('centroids') or self.speaker_centroids
            self.speaker_ids = result.get('speaker_ids') or self.speaker_ids
            self.speaker_counts = result.get('counts') or self.speaker_counts
            self.speaker_processed_seconds = target_seconds
            if turns:
                self._relabel_history_from_turns(self.speaker_segments)
        except Exception as exc:
            print(f'[实时转写] 说话人增量刷新失败: {exc}')
        finally:
            with self._speaker_lock:
                if self._speaker_thread is threading.current_thread():
                    self._speaker_thread = None

    def _finalize_speaker_labels(self):
        """停止时校准说话人标注。

        短录音（≤4 分钟）做一次全量 CAM++ 聚类校准，结果更稳；长录音做全量
        CAM++ 聚类在 CPU 上耗时随录音时长线性增长（1 小时约 3 分钟），会把
        「停止」请求拖住，因此保留后台增量结果，随后由整段重新分析（同样用
        CAM++ 凝聚聚类、且不限时）写入最终标签。
        """
        with self._speaker_lock:
            self._finalizing = True
            worker = self._speaker_thread
        if worker is not None and worker.is_alive():
            worker.join(timeout=60)
        if not self.transcription_history:
            return False
        duration = self.duration_seconds()
        if duration <= 0:
            return False
        if duration <= 240.0:
            try:
                from modules import speaker_diarization

                full_audio = self.spool.read_range(0.0, duration)
                if full_audio.size == 0:
                    return False
                turns = speaker_diarization.speaker_diarization_simple(
                    audio=full_audio, sr=self.sr, timeout=60, use_model=True,
                    title=getattr(self, 'meeting_title', '') or '')
                if turns:
                    self.speaker_segments = turns
                    self._relabel_history_from_turns(turns)
                    return True
            except Exception as exc:
                print(f'[实时转写] 说话人最终校准失败，保留增量结果: {exc}')
        if self.speaker_segments:
            # 长录音：用增量结果重标一次，保证停止时展示的标签是最新的
            self._relabel_history_from_turns(self.speaker_segments)
            return True
        return False

    def _history_payload(self, segments=None):
        """当前全部分句（含最新说话人标注），用于让前端整段刷新。"""
        return [{
            'text': segment['text'],
            'start': segment['start_time'],
            'end': segment['end_time'],
            'speaker': segment.get('speaker') or 'SPEAKER_00',
            'confidence': segment.get('confidence', 1.0),
        } for segment in (self.transcription_history if segments is None else segments)]

    # ---------- 音频接收 ----------

    def _silence_threshold(self):
        """按近期语音电平算出静音判据（绝对下限与相对比例取大者）。"""
        if not self.level_history:
            return SILENCE_RMS_FLOOR
        reference = float(np.percentile(self.level_history, LEVEL_PERCENTILE))
        return max(SILENCE_RMS_FLOOR, SILENCE_REL_RATIO * reference)

    @staticmethod
    def _decode_audio_chunk(audio_data):
        """把 bytes（16bit PCM）或数组统一成 float32 采样点；无内容返回 None。"""
        if isinstance(audio_data, bytes):
            if not audio_data:
                return None
            audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
        else:
            audio_np = np.asarray(audio_data, dtype=np.float32)
        return audio_np if audio_np.size else None

    def _ingest_audio(self, audio_np):
        """收下一块已解码的音频；达到断句条件时同步识别并返回结果。"""
        try:
            self.buffer.append(audio_np)
            # 只把当前未识别的音频留在 buffer；整场录音边录边落盘（见 _AudioSpool）
            self.spool.append(audio_np)
            chunk_rms = float(np.sqrt(np.mean(audio_np ** 2)))
            self.level_history.append(chunk_rms)
            if len(self.level_history) > LEVEL_WINDOW_CHUNKS:
                del self.level_history[:-LEVEL_WINDOW_CHUNKS]

            # 逐帧（20ms）统计静音：块粒度太粗，句间停顿会漏检
            threshold = self._silence_threshold()
            frame = max(1, int(self.sr * SILENCE_FRAME_MS / 1000))
            frame_count = len(audio_np) // frame
            if frame_count:
                frames = audio_np[:frame_count * frame].reshape(frame_count, frame)
                frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
            else:
                frame_rms = np.array([chunk_rms], dtype=np.float64)
            for value in frame_rms:
                if value > threshold:
                    self.is_speaking = True
                    self.silence_samples = 0
                else:
                    self.silence_samples += frame

            buffered_seconds = sum(len(chunk) for chunk in self.buffer) / self.sr
            reason = None
            if self.is_speaking and self.silence_samples >= self.silence_seconds * self.sr:
                # 一段话说完：立刻送识别
                reason = 'silence'
            elif buffered_seconds >= self.max_unit_seconds:
                # 连续说话到达硬上限：必须出结果（切点尽量落在停顿处，见 _process_buffer）
                reason = 'max_unit'
            elif (buffered_seconds >= self._current_target_seconds()
                  and buffered_seconds - self.last_target_check >= TARGET_CHECK_INTERVAL_SECONDS):
                # 够长了：试着在停顿处切一段，切不了就继续攒（见 _process_buffer）
                reason = 'target'
                self.last_target_check = buffered_seconds

            if reason is None:
                return None

            return self._process_buffer(reason)
        except Exception as exc:
            print(f'[实时转写] 音频块处理错误: {exc}')
            return None

    def add_audio_chunk(self, audio_data):
        """同步接收一块音频；达到断句条件时返回识别结果，否则返回 None。"""
        audio_np = self._decode_audio_chunk(audio_data)
        if audio_np is None:
            return None
        return self._ingest_audio(audio_np)

    # ---------- 异步识别队列（HTTP 实时转写） ----------

    def queue_audio_chunk(self, audio_data):
        """
        把一块音频放入后台识别队列后立刻返回（HTTP 上传接口用）。

        上传和识别解耦后，识别慢或模型首次加载都不会挡住后续音频块上传；
        队内音频由唯一的后台线程按到达顺序处理，保证缓冲、时间戳与
        说话人刷新仍然串行一致。
        """
        audio_np = self._decode_audio_chunk(audio_data)
        if audio_np is None:
            return {'accepted': False, 'reason': 'empty'}
        if self._closing:
            return {'accepted': False, 'reason': 'closed'}
        self._start_worker()
        try:
            self._audio_queue.put_nowait((audio_np, time.time()))
        except queue.Full:
            raise RuntimeError('实时识别队列已满，请检查识别速度或重启会话')
        return {'accepted': True}

    def _start_worker(self):
        with self._worker_lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            if self._audio_queue is None:
                self._audio_queue = queue.Queue(maxsize=600)
            self._worker_thread = threading.Thread(
                target=self._worker_loop, daemon=True, name='realtime-asr-worker')
            self._worker_thread.start()

    def _worker_loop(self):
        try:
            while True:
                item = self._audio_queue.get()
                try:
                    if item is None:
                        return
                    if self._closing:
                        continue
                    audio_np = item[0]
                    processed = None
                    try:
                        processed = self._ingest_audio(audio_np)
                    except Exception as exc:
                        print(f'[实时转写] 后台识别失败: {exc}')
                    if self.enable_partial:
                        try:
                            self._maybe_update_partial(force=bool(processed))
                        except Exception as exc:
                            print(f'[实时转写] 识别中预览失败: {exc}')
                finally:
                    self._audio_queue.task_done()
        finally:
            with self._worker_lock:
                if self._worker_thread is threading.current_thread():
                    self._worker_thread = None

    def stop_worker(self, timeout=120.0):
        """
        通知后台识别线程把队列里已收到的音频全部处理完再退出（停止录音时调用）。

        返回 True 表示线程已退出（队列已清空），False 表示等待超时。
        """
        self.enable_partial = False
        q = self._audio_queue
        if q is None:
            return True
        worker = self._worker_thread
        if worker is None or not worker.is_alive():
            return True
        try:
            q.put(None, timeout=5)
        except Exception:
            pass
        worker.join(timeout=timeout)
        self._set_partial(None)
        if worker.is_alive():
            print(f'[实时转写] 等待识别队列清空超时（{timeout:.0f}s），可能还有未处理的音频')
            return False
        return True

    def _set_partial(self, partial):
        with self._partial_lock:
            self._latest_partial = partial

    def get_partial(self):
        """当前未定稿的“识别中”预览（没有则 None）。"""
        with self._partial_lock:
            partial = self._latest_partial
            return dict(partial) if partial else None

    def snapshot_live(self):
        """录音中的实时快照：已定稿分句、未定稿预览、合规提示与已录时长。"""
        return {
            'history': self._history_payload(list(self.transcription_history)),
            'partial': self.get_partial(),
            'compliance': list(self.compliance_history),
            'audio_seconds': round(self.spool.samples / self.sr, 2),
        }

    def _maybe_update_partial(self, force=False):
        """
        对当前缓冲的尾部做一次“识别中”预览（仅展示用）。

        限频（默认最多每 1.2 秒一次）、只取尾部最多 6 秒，因此开销固定；
        预览文本不会进入分句历史，等断句条件满足后由正式识别结果替换。
        """
        if not self.enable_partial:
            return
        now = time.monotonic()
        if not force and now - self._last_partial_at < self.interim_seconds:
            return
        if not self.buffer:
            self._set_partial(None)
            return
        audio = np.concatenate(self.buffer)
        total_seconds = len(audio) / self.sr
        if total_seconds < 0.4:
            return
        base_offset = self.committed_seconds
        if total_seconds > self.interim_max_seconds:
            skip = total_seconds - self.interim_max_seconds
            audio = audio[int(round(skip * self.sr)):]
            base_offset += skip
        self._last_partial_at = now
        from modules import asr_engine
        regions = asr_engine.detect_speech_regions(audio, sr=self.sr, fallback_full=False)
        if not regions:
            self._set_partial(None)
            return
        segments = self._transcribe(audio, regions, base_offset)
        text = ''.join(s.get('text', '') for s in segments).strip()
        if not text:
            self._set_partial(None)
            return
        self._set_partial({
            'text': text,
            'start': round(segments[0]['start_time'], 2),
            'end': round(segments[-1]['end_time'], 2),
        })

    # ---------- 识别 ----------

    def _drop_buffer(self, seconds):
        """丢弃缓冲内容（无语音或过短），时长照常推进，避免时间戳错位。"""
        self.buffer = []
        self._set_partial(None)
        self.committed_seconds += seconds
        self.is_speaking = False
        self.silence_samples = 0
        self.last_target_check = 0.0

    def _process_buffer(self, reason='force'):
        """
        识别缓冲里已经说完的一段，并把结果落到分句历史。

        reason='silence' / 'max_unit' / 'force' 时整块送识别；
        reason='target' 时只在停顿处切一段（剩余音频留到下一轮），
        找不到合适停顿就返回 None 继续攒音频 —— 宁肯晚一点出结果，
        也不从一句话中间切开。
        """
        if not self.buffer:
            return None

        audio = np.concatenate(self.buffer)
        duration = len(audio) / self.sr

        if duration < MIN_CHUNK_SECONDS:
            self._drop_buffer(duration)
            return None

        from modules import asr_engine

        # 先确认缓冲里确实有语音：整块是静音或纯噪声时不识别，
        # 否则识别模型会吐幻觉文本（实测出现过「分下。」「开把星。」）。
        regions = asr_engine.detect_speech_regions(audio, sr=self.sr, fallback_full=False)
        if not regions:
            print(f'[实时转写] 缓冲 {duration:.1f}s 内未检出语音，跳过识别')
            self._drop_buffer(duration)
            return None

        cut = None
        if reason == 'target':
            cut = _pick_cut_seconds(regions, duration,
                                    min_pause=self.min_pause_seconds,
                                    min_tail=self.min_tail_seconds)
            if cut is None:
                # 还没到硬上限，且当前没有可用的停顿切点：等更多音频
                return None
        elif reason == 'max_unit':
            # 硬上限到了也要尽量在停顿处切，避免从一句话中间切开；
            # 缓冲里确实没有任何停顿时才整块强制送识别（旧行为）。
            cut = _pick_cut_seconds(regions, duration,
                                    min_pause=self.min_pause_seconds,
                                    min_tail=self.min_tail_seconds)

        head = audio if cut is None else audio[:int(round(cut * self.sr))]
        tail = None if cut is None else audio[int(round(cut * self.sr)):]
        head_regions = regions if cut is None else [r for r in regions if r[0] < cut]
        head_seconds = len(head) / self.sr

        # 分句时间戳的起点在推进偏移之前取（head 从当前偏移处开始）
        offset = self.committed_seconds

        # 剩余音频留到下一轮；下一轮的分句时间戳从新的偏移继续
        self.buffer = [tail] if tail is not None and len(tail) else []
        self._set_partial(None)
        self.committed_seconds = offset + head_seconds
        self.is_speaking = False
        self.silence_samples = 0
        self.last_target_check = 0.0

        segments = self._transcribe(head, head_regions, offset)
        if not segments:
            return None

        for segment in segments:
            self.transcription_history.append(segment)

        # 首段话已出结果：后续识别单元回到常规软目标
        if segments:
            self.first_result_pending = False

        # 说话人标注（增量、后台）：按间隔只对新增音频做归属，刷新分句的说话人；
        # 不阻塞本块出字，停止时再全量校准一次。
        speakers_updated = self._request_speaker_refresh()

        text = ''.join(segment['text'] for segment in segments)

        # 实时合规比对：边转写边与知识库对照，命中风险词或覆盖到必传要点
        # 立刻回传，便于会议进行中当场提醒；时间戳即该句的起止时间，
        # 会后可按时间点回溯核查。
        compliance_alerts = self._check_live_compliance(segments)

        return {
            'text': text,
            'speaker_updated': speakers_updated,
            'history': self._history_payload(),
            'segments': [{
                'text': segment['text'],
                'start': segment['start_time'],
                'end': segment['end_time'],
                'speaker': segment.get('speaker') or 'SPEAKER_00',
                'confidence': segment['confidence'],
            } for segment in segments],
            'compliance': compliance_alerts,
            'is_final': False,
        }

    def _check_live_compliance(self, segments):
        """对本批分句做实时合规检查，返回告警列表（无知识库时返回空）。"""
        if not self.knowledge_items:
            return None
        # 发布会/记者会不套用金融/保险合规话术（与会后评分口径一致：不适用）
        try:
            from modules import scenario
            if scenario.detect_scenario(getattr(self, 'meeting_title', '') or '') == 'press':
                return None
        except Exception:
            pass

        try:
            from modules.compliance_checker import realtime_compliance_check

            alerts = []
            for segment in segments:
                result = realtime_compliance_check(
                    segment['text'],
                    self.knowledge_items,
                    segment['start_time'],
                    segment['end_time'],
                )
                # 必传要点只提示第一次被覆盖，之后同一要点不再重复告警
                fresh_points = []
                for point in result.get('covered_points') or []:
                    key = point.get('point') or ''
                    if key and key not in self._announced_points:
                        fresh_points.append(point)
                        self._announced_points.add(key)
                result['covered_points'] = fresh_points
                if result.get('has_risk') or result.get('covered_points'):
                    alerts.append(result)
                    self.compliance_history.append(result)
            return alerts or None
        except Exception as exc:
            print(f'[实时转写] 实时合规检查失败: {exc}')
            return None

    def _transcribe(self, audio, regions, offset):
        """
        调用本地识别引擎（带标点恢复与热词）。

        把这段音频作为一个「连续发言」交给引擎：引擎内部会把其中的语音片段
        并成一个识别单元统一解码（长上下文），再按片段比例还原成带时间戳的
        分句。旧版让引擎对缓冲做细粒度切分、逐片解码，一句话被切成 0.3~1 秒
        的碎片，既是垃圾文本的根源，也慢好几倍。
        offset 是这段音频在整场会议中的起点（秒），返回的时间戳由此换算成绝对时间。
        """
        try:
            from modules import asr_engine

            engine = asr_engine.get_engine('auto')
            result = engine.transcribe_array(
                audio,
                sr=self.sr,
                language=self.language,
                hotwords=self.hotwords,
                regions=regions,
            )
        except Exception as exc:
            print(f'[实时转写] 识别失败: {exc}')
            return []

        segments = []
        for item in result.get('segments', []):
            text = (item.get('text') or '').strip()
            if not text:
                continue
            segments.append({
                'speaker': 'SPEAKER_00',
                'text': text,
                'start_time': round(offset + item['start'], 2),
                'end_time': round(offset + item['end'], 2),
                'confidence': float(item.get('confidence', 1.0) or 1.0),
            })
        # 转写后纠错（术语词表 + 标题数字回填），实时显示就拿到纠正后的文本
        try:
            from modules import asr_postprocess

            _corr_log = []
            segments = asr_postprocess.correct_segments(
                segments, title=getattr(self, 'meeting_title', '') or '', log=_corr_log)
            if _corr_log:
                print(f'[实时转写] 转写纠错 {asr_postprocess.summarize_log(_corr_log)}')
        except Exception as exc:
            print(f'[实时转写] 转写纠错失败（跳过）: {exc}')
        return segments

    # ---------- 收尾 ----------

    def duration_seconds(self):
        """按实际采样点计算录音时长（不使用块数估算）。"""
        return self.spool.samples / self.sr

    def save_audio_file(self):
        """录音已边录边落盘；这里确保内存兜底部分补写完整，返回 wav 路径。"""
        if not self.audio_file_path or self.spool.samples <= 0:
            return None
        try:
            path = self.spool.ensure_file()
            if path:
                print(f'[实时转写] 音频已保存: {path}')
            return path
        except Exception as exc:
            print(f'[实时转写] 保存音频失败: {exc}')
            return None

    def close(self):
        """停止会话后台线程并释放缓冲（不删除录音文件）。"""
        self._finalizing = True
        self._closing = True
        self.enable_partial = False
        q = self._audio_queue
        worker = self._worker_thread
        if q is not None and worker is not None and worker.is_alive():
            try:
                q.put(None, timeout=1)
            except Exception:
                pass
            worker.join(timeout=3)
        worker = getattr(self, '_speaker_thread', None)
        if worker is not None and worker.is_alive():
            worker.join(timeout=2)
        self.buffer = []
        self._set_partial(None)
        try:
            self.spool.close()
        except Exception:
            pass

    def cleanup_audio_file(self):
        """会话被放弃（断开连接或超时清理）时释放缓冲并删除未完成的录音。"""
        self.close()
        path = self.audio_file_path
        if path:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except OSError as exc:
                print(f'[实时转写] 清理未完成录音失败: {exc}')

    def get_final_result(self):
        """冲刷剩余缓冲并返回最终转写结果。"""
        # force：停止时必须把剩下的音频全部识别掉，哪怕还没到软目标。
        # 冲刷出的分句已经进了 transcription_history（见 _process_buffer），
        # 因此这里不能再把返回结果拼一遍 —— 旧版就是又拼了一次，
        # 导致最后一句在会议记录里出现两遍。
        if self.buffer:
            self._process_buffer('force')

        # 收尾时对整段录音做一次全量说话人校准，保证最终标签与整场录音一致
        self._finalize_speaker_labels()

        transcriptions = [dict(seg) for seg in self.transcription_history]
        full_text = ''.join(seg['text'] for seg in transcriptions)

        return {
            'text': full_text.strip(),
            'transcriptions': transcriptions,
            'segments': [
                {'text': s['text'], 'start': s['start_time'],
                 'end': s['end_time'], 'confidence': s['confidence']}
                for s in transcriptions
            ],
            'compliance_history': list(self.compliance_history),
            'is_final': True,
        }


def register_socketio_events(socketio):
    """注册实时转写相关的 Socket.IO 事件。"""

    @socketio.on('connect')
    def handle_connect():
        print('[实时转写] 客户端已连接')

    @socketio.on('disconnect')
    def handle_disconnect():
        from flask import request

        sid = getattr(request, 'sid', None)
        print(f'[实时转写] 客户端断开: {sid}')
        # 回收会话：若还没点停止就断线，这条半截录音不再有人收尾，
        # 释放缓冲并删除未完成音频，避免它一直占着内存和磁盘。
        if sid:
            transcriber = transcribers.pop(sid, None)
            if transcriber is not None and not getattr(transcriber, 'stopped', False):
                try:
                    transcriber.cleanup_audio_file()
                except Exception as exc:
                    print(f'[实时转写] 断线清理失败: {exc}')

    @socketio.on('start_transcription')
    def handle_start(data):
        from flask import request

        from models import KnowledgeBase, ScoreWeight

        data = data or {}
        sid = request.sid
        language = data.get('language', 'zh')
        enable_compliance = data.get('enable_compliance', True)
        meeting_title = data.get('meeting_title') or '实时会议'
        hotwords = data.get('hotwords')

        try:
            from flask import current_app

            upload_folder = current_app.config.get('UPLOAD_FOLDER', 'uploads')
            default_weights = current_app.config.get('SCORE_WEIGHTS')
        except Exception:
            upload_folder = 'uploads'
            default_weights = None

        os.makedirs(upload_folder, exist_ok=True)
        file_id = str(uuid.uuid4())
        audio_file_path = os.path.join(upload_folder, f'{file_id}_realtime.wav')

        knowledge_items = []
        score_weights = None
        if enable_compliance:
            knowledge_items = KnowledgeBase.query.filter_by(status='active').all()
            db_weights = ScoreWeight.query.all()
            if db_weights:
                score_weights = {w.weight_name: w.weight_value for w in db_weights}
            else:
                score_weights = default_weights

        transcribers[sid] = FunASRRealtimeTranscriber(
            language=language,
            knowledge_items=knowledge_items,
            audio_file_path=audio_file_path,
            score_weights=score_weights,
            meeting_title=meeting_title,
            hotwords=hotwords,
        )

        socketio.emit('transcription_started', {
            'status': 'started',
            'language': language,
            'compliance_enabled': enable_compliance,
            'meeting_title': meeting_title,
        }, to=sid)
        print(f'[实时转写] 会话开始 {sid}，音频: {audio_file_path}')

    @socketio.on('audio_chunk')
    def handle_audio_chunk(data):
        from flask import request

        sid = request.sid
        if sid not in transcribers:
            socketio.emit('error', {'message': '请先开始转写会话'}, to=sid)
            return

        try:
            if isinstance(data, dict) and 'audio' in data:
                audio_bytes = base64.b64decode(data['audio'])
            elif isinstance(data, str):
                audio_bytes = base64.b64decode(data)
            else:
                audio_bytes = data

            result = transcribers[sid].add_audio_chunk(audio_bytes)
            if result:
                socketio.emit('transcription_result', result, to=sid)
        except Exception as exc:
            print(f'[实时转写] 音频块错误: {exc}')
            socketio.emit('error', {'message': f'音频处理错误: {exc}'}, to=sid)

    @socketio.on('stop_transcription')
    def handle_stop():
        from flask import current_app, request

        sid = request.sid
        print(f'[实时转写] 收到停止请求 {sid}')

        if sid not in transcribers:
            socketio.emit('error', {'message': '没有活跃的转写会话'}, to=sid)
            return

        transcriber = transcribers[sid]
        transcriber.stopped = True
        try:
            audio_file_path = transcriber.save_audio_file()
        except Exception as exc:
            print(f'[实时转写] 保存音频失败: {exc}')
            audio_file_path = None

        try:
            result = transcriber.get_final_result()
        except Exception as exc:
            print(f'[实时转写] 获取最终结果失败: {exc}')
            result = {'text': '', 'transcriptions': [], 'segments': []}

        duration = transcriber.duration_seconds()
        result['audio_file'] = audio_file_path
        result['audio_duration'] = round(duration, 2)
        result['duration'] = int(duration)
        result['meeting_title'] = transcriber.meeting_title

        socketio.emit('transcription_stopped', {
            'audio_file': audio_file_path,
            'audio_duration': result['audio_duration'],
            'text': result.get('text', ''),
        }, to=sid)

        if not audio_file_path or not os.path.exists(audio_file_path):
            # 没有音频可分析（例如未采集到任何数据），直接收尾
            _persist(socketio, sid, transcriber, result, audio_file_path, app=None)
            return

        if not result.get('text', '').strip() and not result.get('transcriptions'):
            # 用户开始后直接停止、全程没有有效语音：不写库，也不留静音音频文件。
            # 补齐与正常结果一致的键，避免客户端按字段读取时抛异常。
            print('[实时转写] 会话没有有效语音内容，跳过入库')
            if audio_file_path and os.path.exists(audio_file_path):
                try:
                    os.remove(audio_file_path)
                except OSError as exc:
                    print(f'[实时转写] 清理空音频失败: {exc}')
            result.setdefault('keywords', [])
            result.setdefault('topics', [])
            result.setdefault('sentiment', {})
            result.setdefault('action_items', [])
            result.setdefault('decisions', [])
            result.setdefault('summary', '')
            result['compliance_report'] = None
            result['audio_quality'] = None
            result['meeting_id'] = None
            result['audio_file'] = None
            socketio.emit('realtime_analysis_progress',
                          {'progress': -1, 'message': '没有采集到有效语音内容'}, to=sid)
            socketio.emit('transcription_final', result, to=sid)
            transcribers.pop(sid, None)
            return

        def _analyze_async():
            from app import app as flask_app

            try:
                print(f'[实时转写] 开始分析 {audio_file_path}')
                from modules.analysis_pipeline import analyze_audio

                def progress(percent, message):
                    try:
                        socketio.emit('realtime_analysis_progress',
                                      {'progress': percent, 'message': message}, to=sid)
                    except Exception as exc:
                        print(f'推送进度失败: {exc}')

                # 本线程没有 Flask 应用上下文：知识库对象来自之前的请求会话，
                # 脱离上下文/会话后再访问其属性可能抛 DetachedInstanceError，
                # 因此整段分析（含合规比对）都在应用上下文内执行。
                #
                # 不传实时转写文本：实时文本是「边说边出」的中间结果（缓冲区
                # 小、上下文短，碎片较多），这里用整段录音按文件链路重转写
                # 一遍，会议记录、摘要、合规检查全部基于这份更准的文本；
                # 实时文本只负责现场显示。重转写失败时自动退回实时文本。
                with flask_app.app_context():
                    analysis = analyze_audio(
                        audio_file_path,
                        language=transcriber.language,
                        knowledge_items=transcriber.knowledge_items,
                        score_weights=transcriber.score_weights,
                        progress_callback=progress,
                        enable_diarization=True,
                        hotwords=transcriber.hotwords,
                        defer_summary=True,
                        meeting_title=transcriber.meeting_title or '',
                    )

                    if analysis:
                        result.update(analysis)
                        # 复用已有文本时 analyze_audio 会把说话人标注写回分句
                        if analysis.get('transcriptions'):
                            result['transcriptions'] = analysis['transcriptions']

                    meeting_id = _persist(None, sid, transcriber, result,
                                          audio_file_path, app=flask_app)

                    if meeting_id and analysis and analysis.get('summary_pending'):
                        try:
                            from modules import meeting_store

                            meeting_store.schedule_summary_refinement(meeting_id)
                        except Exception as exc:
                            print(f'[实时转写] 排入后台摘要优化失败（保留抽取式摘要）: {exc}')

                if meeting_id:
                    result['meeting_id'] = meeting_id
                    result['id'] = meeting_id

                socketio.emit('transcription_final', result, to=sid)
                print(f'[实时转写] 已完成并保存 meeting_id={meeting_id}')

            except Exception as exc:
                print(f'[实时转写] 分析线程异常: {exc}')
                import traceback
                traceback.print_exc()
                socketio.emit('realtime_analysis_progress',
                              {'progress': -1, 'message': f'分析失败: {exc}'}, to=sid)
            finally:
                transcribers.pop(sid, None)

        threading.Thread(target=_analyze_async, daemon=True).start()
        print(f'[实时转写] 会话 {sid} 已停止，分析转入后台')


def _persist(socketio, sid, transcriber, result, audio_file_path, app=None):
    """把实时会议写入数据库（标题、时长、待办事项等一并保存）。"""
    try:
        compliance = result.get('compliance_report') or result.get('compliance')
        segments = result.get('transcriptions') or []
        if not segments and not (result.get('text') or '').strip():
            # 兜底：没有任何转写内容就不要建空会议记录
            print('[实时转写] 无有效转写内容，跳过入库')
            return None
        if not segments and result.get('text'):
            segments = [{
                'speaker': 'SPEAKER_00',
                'text': result['text'],
                'start_time': 0,
                'end_time': result.get('audio_duration', 0),
                'confidence': 1.0,
            }]

        meeting_id = save_meeting(
            title=transcriber.meeting_title,
            transcriptions=segments,
            summary=result.get('summary', ''),
            keywords=result.get('keywords', []),
            topics=result.get('topics', []),
            sentiment=result.get('sentiment', {}),
            action_items=result.get('action_items', []),
            decisions=result.get('decisions', []),
            compliance=compliance,
            audio_quality=result.get('audio_quality'),
            audio_path=audio_file_path,
            duration=int(result.get('audio_duration', 0) or 0),
            language=transcriber.language,
        )
        if meeting_id and socketio is not None:
            result['meeting_id'] = meeting_id
            result['id'] = meeting_id
            socketio.emit('transcription_final', result, to=sid)
        return meeting_id
    except Exception as exc:
        print(f'[实时转写] 保存会议失败: {exc}')
        import traceback
        traceback.print_exc()
        return None
