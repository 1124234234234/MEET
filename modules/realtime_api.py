"""
实时转写的 HTTP 接口（供内置 Web 页面使用）。

为什么不用 Socket.IO：
    页面里的实时转写原先依赖 socket.io 的浏览器客户端，而那个脚本只能从
    CDN 加载。本项目定位是离线可用，离线环境下脚本加载失败会让整个实时功能
    永久卡在 await 上（点了没反应）。socket.io 客户端在项目里也没有本地副本。

    因此内置页面改用「HTTP 分块上传 + 轮询」：浏览器采集 PCM 后按块 POST，
    服务端复用同一个实时转写会话对象；停止后用轮询获取分析进度与结果。
    只用浏览器自带的 fetch / getUserMedia / AudioContext，零外部依赖。

    Socket.IO 的那套事件仍然保留（见 modules/funasr_transcriber.py），
    供已有第三方客户端继续使用；两条通道共用同一个转写会话实现。

停止时不会直接把实时文本落库：实时文本是边说边出的中间结果，这里用整段
录音按文件链路重转写一遍，会议记录与各项分析以重转写结果为准（见
stop_session 中的说明）。

会话状态放在进程内存里，适合单机部署（与本项目的部署形态一致）。
"""
import base64
import os
import threading
import time
import uuid

from modules.audio_io import DEFAULT_SR
from modules.funasr_transcriber import FunASRRealtimeTranscriber
from modules.task_queue import analysis_queue

# 会话与结果表
_sessions = {}
_results = {}
_last_active = {}
_lock = threading.Lock()

# 结果保留时长（秒），过期后清理，避免长时间运行内存增长
_RESULT_TTL = 3600


class SessionLimitError(RuntimeError):
    """实时转写会话数达到上限（REALTIME_MAX_SESSIONS）。"""


def _idle_session_seconds():
    """录音会话多久没有新音频就自动清理（<=0 表示不清理）。"""
    try:
        from config import Config
        return float(getattr(Config, 'REALTIME_SESSION_IDLE_SECONDS', 1800) or 0)
    except Exception:
        return 1800.0


def _max_sessions():
    """同时存在的实时会话上限。"""
    try:
        from config import Config
        return max(1, int(getattr(Config, 'REALTIME_MAX_SESSIONS', 16) or 16))
    except Exception:
        return 16


def _prune(now=None):
    """
    清理过期结果，以及「长时间不再有新音频」的闲置录音会话。

    为什么需要后者：页面被关掉、浏览器崩溃或断网时，客户端来不及调
    /api/realtime/discard；旧实现只留在 _sessions 里，没人收尾，半截录音
    一直占着内存与磁盘。这里按最后活动时间自动清理，并把仍停留在
    recording 的状态标成失败，让轮询方知道会话已失效。
    """
    now = time.time() if now is None else now
    for sid in [k for k, v in _results.items() if now - v.get('updated_at', 0) > _RESULT_TTL]:
        _results.pop(sid, None)

    idle = _idle_session_seconds()
    abandoned = []
    if idle > 0:
        with _lock:
            for sid in list(_sessions):
                last = _last_active.get(sid, 0)
                if now - last > idle:
                    transcriber = _sessions.pop(sid, None)
                    _last_active.pop(sid, None)
                    if transcriber is not None:
                        abandoned.append(transcriber)
            for sid in [k for k, v in _results.items()
                        if v.get('status') == 'recording'
                        and k not in _sessions
                        and now - _results[k].get('updated_at', 0) > idle]:
                _results[sid].update(
                    status='failed', progress=-1,
                    message='会话闲置超时，已自动清理（未完成的录音已删除）',
                    updated_at=now)
    for transcriber in abandoned:
        try:
            transcriber.cleanup_audio_file()
        except Exception as exc:
            print(f'[实时转写] 闲置会话清理失败: {exc}')
    if abandoned:
        print(f'[实时转写] 已自动清理 {len(abandoned)} 个闲置会话（长时间无新音频）')


def _decode_audio(payload):
    """把 base64（可带 data: 前缀）解码为 bytes。"""
    if not isinstance(payload, str) or not payload:
        raise ValueError('audio 必须是非空 base64 字符串')
    data = payload.split(',', 1)[-1] if payload.startswith('data:') else payload
    return base64.b64decode(data)


def start_session(*, upload_folder, language='zh', sample_rate=DEFAULT_SR,
                  meeting_title=None, hotwords=None, enable_compliance=True,
                  knowledge_items=None, score_weights=None):
    """创建实时转写会话，返回会话信息。"""
    _prune()
    limit = _max_sessions()
    with _lock:
        if len(_sessions) >= limit:
            raise SessionLimitError(
                f'实时转写会话数已达上限（{limit}），请先停止不需要的会话或稍后再试')

    os.makedirs(upload_folder, exist_ok=True)
    session_id = str(uuid.uuid4())
    audio_path = os.path.join(upload_folder, f'{session_id}_realtime.wav')

    # 热词增强：知识库关键词 + 配置默认行业词汇 + 调用方额外指定
    from modules import asr_engine

    hotwords = asr_engine.build_hotwords(knowledge_items, extra=hotwords)

    transcriber = FunASRRealtimeTranscriber(
        language=language,
        knowledge_items=knowledge_items or [],
        audio_file_path=audio_path,
        score_weights=score_weights,
        meeting_title=meeting_title or '实时会议',
        hotwords=hotwords,
        sample_rate=sample_rate,
    )
    # HTTP 通道：上传与识别解耦（后台队列），并开启“识别中”预览
    transcriber.enable_partial = True

    with _lock:
        _sessions[session_id] = transcriber
        _last_active[session_id] = time.time()
        _results[session_id] = {
            'status': 'recording',
            'progress': 0,
            'message': '录音中...',
            'meeting_id': None,
            'result': None,
            'updated_at': time.time(),
        }

    print(f'[实时转写] HTTP 会话开始 {session_id}，采样率 {sample_rate}，音频 {audio_path}')
    return {
        'session_id': session_id,
        'language': language,
        'sample_rate': transcriber.sr,
        'meeting_title': transcriber.meeting_title,
        'compliance_enabled': bool(transcriber.knowledge_items),
    }


def push_chunk(session_id, audio_payload):
    """接收一块音频放入后台识别队列，立即返回（不再等待识别完成）。"""
    transcriber = _sessions.get(session_id)
    if transcriber is None:
        raise KeyError(session_id)
    _last_active[session_id] = time.time()
    # 长会议在录：刷新结果的 updated_at，避免录音超过 _RESULT_TTL 后被当成过期结果删掉
    entry = _results.get(session_id)
    if entry is not None:
        entry['updated_at'] = time.time()

    audio_bytes = _decode_audio(audio_payload)
    return transcriber.queue_audio_chunk(audio_bytes)


def stop_session(session_id, *, app, socketio=None, on_done=None):
    """
    结束会话：保存音频并转入后台完整分析。

    app 用于在新线程内建立应用上下文（数据库访问需要）。
    返回 (状态字典, meeting_id占位None)。
    """
    transcriber = _sessions.pop(session_id, None)
    _last_active.pop(session_id, None)
    if transcriber is None:
        raise KeyError(session_id)

    # 先把已上传、还在识别队列里的音频处理完，再冲刷最后一段缓冲，
    # 否则停止前最后几秒的话可能还没进分句历史。
    try:
        transcriber.stop_worker(timeout=120.0)
    except Exception as exc:
        print(f'[实时转写] 等待识别队列清空失败: {exc}')
    audio_file_path = transcriber.save_audio_file()
    final = transcriber.get_final_result()
    duration = transcriber.duration_seconds()
    try:
        transcriber.close()
    except Exception as exc:
        print(f'[实时转写] 关闭转写会话失败: {exc}')

    info = {
        'audio_file': audio_file_path,
        'audio_duration': round(duration, 2),
        'text': final.get('text', ''),
        'transcriptions': final.get('transcriptions', []),
        'meeting_title': transcriber.meeting_title,
    }

    has_content = bool((info['text'] or '').strip()) or bool(info['transcriptions'])
    if not has_content:
        # 没有有效语音：不写库、不留静音音频
        print('[实时转写] HTTP 会话没有有效语音内容，跳过入库')
        if audio_file_path and os.path.exists(audio_file_path):
            try:
                os.remove(audio_file_path)
            except OSError as exc:
                print(f'[实时转写] 清理空音频失败: {exc}')
        with _lock:
            _results[session_id] = {
                'status': 'failed',
                'progress': -1,
                'message': '没有采集到有效语音内容',
                'meeting_id': None,
                'result': None,
                'updated_at': time.time(),
            }
        return info

    with _lock:
        _results[session_id] = {
            'status': 'analyzing',
            'progress': 10,
            'message': '正在用完整录音重新识别...',
            'meeting_id': None,
            'result': None,
            'updated_at': time.time(),
        }

    def _worker():
        from modules.analysis_pipeline import analyze_audio
        from modules.funasr_transcriber import _persist

        def progress(percent, message):
            with _lock:
                entry = _results.get(session_id)
                if entry is not None:
                    entry.update(
                        status='failed' if percent == -1 else 'analyzing',
                        progress=percent,
                        message=message,
                        updated_at=time.time(),
                    )

        result = dict(info)
        try:
            with app.app_context():
                # 不传实时转写文本：实时文本是「边说边出」的中间结果（缓冲区
                # 小、上下文短，碎片较多），这里用整段录音按文件链路重转写
                # 一遍，会议记录、摘要、合规检查全部基于这份更准的文本；
                # 实时文本只负责现场显示。重转写失败时自动退回实时文本。
                analysis = analyze_audio(
                    audio_file_path,
                    language=transcriber.language,
                    knowledge_items=transcriber.knowledge_items,
                    score_weights=transcriber.score_weights,
                    progress_callback=progress,
                    enable_diarization=True,
                    hotwords=transcriber.hotwords,
                    # 摘要先用抽取式（秒级）出结果，大模型版后台优化：
                    # 否则用户要对着进度条等 1~2 分钟
                    defer_summary=True,
                    meeting_title=getattr(transcriber, 'meeting_title', '') or '',
                )

            if analysis:
                result.update(analysis)
                if analysis.get('transcriptions'):
                    result['transcriptions'] = analysis['transcriptions']

            with app.app_context():
                meeting_id = _persist(None, session_id, transcriber, result,
                                      audio_file_path, app=app)

            result['meeting_id'] = meeting_id
            result['id'] = meeting_id

            # 入库后把大模型摘要放到后台优化（摘要抽取式版本已经先返回给用户）
            if meeting_id and analysis and analysis.get('summary_pending'):
                try:
                    from modules import meeting_store

                    meeting_store.schedule_summary_refinement(meeting_id)
                except Exception as exc:
                    print(f'[实时转写] 排入后台摘要优化失败（保留抽取式摘要）: {exc}')

            with _lock:
                entry = _results.get(session_id)
                if entry is not None:
                    entry.update(
                        status='done' if meeting_id else 'failed',
                        progress=100 if meeting_id else -1,
                        message='分析完成' if meeting_id else '保存会议记录失败',
                        meeting_id=meeting_id,
                        result=result,
                        updated_at=time.time(),
                    )
            print(f'[实时转写] HTTP 会话 {session_id} 完成，meeting_id={meeting_id}')

            if on_done:
                try:
                    on_done(result)
                except Exception as exc:
                    print(f'[实时转写] on_done 回调异常: {exc}')

        except Exception as exc:
            print(f'[实时转写] HTTP 会话分析异常: {exc}')
            import traceback
            traceback.print_exc()
            with _lock:
                entry = _results.get(session_id)
                if entry is not None:
                    entry.update(status='failed', progress=-1,
                                 message=f'分析失败: {exc}', updated_at=time.time())

    # 实时录音停止后的「整段重识别 + 说话人分离 + 评分」和上传分析一样重：
    # 必须进同一个全局 FIFO 队列，避免边录音边把 CPU 占满，也避免多人同时收尾挤爆内存。
    # _worker 本身逻辑不变；这里只是让它先在队列里等到名额再执行。
    def _on_wait(ahead, position, running):
        with _lock:
            entry = _results.get(session_id)
            if entry is not None and entry.get('status') == 'analyzing':
                entry.update(
                    message=(f'排队中，前方还有 {ahead} 场，轮到后自动开始（录音已保存）'
                             if ahead > 0 else '已进入分析队列，即将开始分析…'),
                    progress=10,
                    queued=True,
                    queue_position=position,
                    updated_at=time.time(),
                )

    def _on_start():
        with _lock:
            entry = _results.get(session_id)
            if entry is not None:
                entry.update(
                    message='正在用完整录音重新识别...',
                    progress=10,
                    queued=False,
                    updated_at=time.time(),
                )

    def _queued_runner():
        try:
            analysis_queue.submit_and_wait(
                ('realtime', session_id), _worker, label=f'realtime-{session_id}',
                on_wait=_on_wait, on_start=_on_start,
            )
        except Exception as exc:
            print(f'[实时转写] HTTP 会话 {session_id} 入队/等待异常: {exc}')
            with _lock:
                entry = _results.get(session_id)
                if entry is not None and entry.get('status') == 'analyzing':
                    entry.update(status='failed', progress=-1,
                                 message=f'分析失败: {exc}', updated_at=time.time())

    threading.Thread(target=_queued_runner, daemon=True).start()
    return info


def get_result(session_id):
    """查询会话状态与结果；录音中额外返回实时快照（live）供页面刷新。"""
    _prune()
    entry = _results.get(session_id)
    if entry is None:
        raise KeyError(session_id)
    payload = {
        'status': entry['status'],
        'progress': entry['progress'],
        'message': entry['message'],
        'meeting_id': entry['meeting_id'],
        'result': entry['result'],
    }
    if entry.get('queued'):
        payload['queued'] = True
        payload['queue_position'] = entry.get('queue_position')
    if entry['status'] == 'recording':
        transcriber = _sessions.get(session_id)
        if transcriber is not None:
            try:
                payload['live'] = transcriber.snapshot_live()
            except Exception as exc:
                print(f'[实时转写] 生成实时快照失败: {exc}')
    return payload


def active_sessions():
    """当前进行中的会话数（用于健康检查/诊断）。"""
    return len(_sessions)


def discard(session_id):
    """放弃会话（用户中途关闭页面等），清理音频文件。"""
    transcriber = _sessions.pop(session_id, None)
    _last_active.pop(session_id, None)
    _results.pop(session_id, None)
    if transcriber is not None:
        try:
            transcriber.cleanup_audio_file()
        except Exception as exc:
            print(f'[实时转写] 放弃会话清理失败: {exc}')
