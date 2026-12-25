import os
import json
import re
import subprocess
import time
import uuid
import threading
from datetime import datetime, timedelta
from flask import Flask, request, jsonify, render_template, send_file, send_from_directory
from flask_cors import CORS
from flask_socketio import SocketIO

app = Flask(__name__)
app.config.from_object('config.Config')
CORS(app, origins=app.config.get('CORS_ORIGINS') or '*')
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

if app.config.get('TRUST_PROXY'):
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

# 分析进度存储
analysis_progress = {}

from database import db

db.init_app(app)

from models import (
    AnalysisJob, AppUser, AuditLog, ComplianceReport, ComplianceRisk, Department,
    KnowledgeBase, Meeting, MeetingRoom, MeetingSpeaker, PeriodicReport,
    ScoreWeight, StructuredItem, SystemSetting, Transcription,
)
from modules.meeting_detector import count_participants, analyze_participation_distribution
from modules import db_sync, meeting_store, migrations, minutes_extractor, minutes_writer
from modules.task_queue import analysis_queue

# 整场分析并发上限（上传 / 重新分析 / 实时收尾共用同一个 FIFO 队列）
analysis_queue.configure(app.config.get('ANALYSIS_MAX_CONCURRENT', 1))

# 实时转写的 Socket.IO 事件必须在模块导入时就注册。
# 旧实现把注册放在 __main__ 分支里，导致用 flask run / gunicorn / 其它启动器
# 启动时实时转写完全不可用（连接成功但没有任何事件处理器）。
from modules.funasr_transcriber import register_socketio_events
register_socketio_events(socketio)

# 数据库后端 v2（2026-12-24）：登录/角色拦截 + 组织/用户/要点/风险/审计等接口
from modules.auth import current_user as _auth_current_user, init_auth
from modules.db_api import db_bp

init_auth(app)
app.register_blueprint(db_bp)

# 语音识别与模型加载：统一走 asr_engine（FunASR 优先，Whisper 自动兜底）
_engine_lock = threading.Lock()
_engine_ready = {'asr': False, 'vad': False, 'pipeline': False}


def init_asr_models():
    """预加载语音识别相关模型（幂等）。"""
    from modules import asr_engine

    with _engine_lock:
        if not _engine_ready['asr']:
            engine = asr_engine.get_engine('auto')
            _engine_ready['asr'] = True
            print(f'[启动] 语音识别引擎就绪: {engine.name}')
        if not _engine_ready['vad']:
            from modules import model_registry

            model_registry.get_vad_model()
            _engine_ready['vad'] = True
        if not _engine_ready['pipeline']:
            # 真正把识别管线加载出来（paraformer + 标点恢复），
            # 只拿到引擎对象的话，首次分析还要现加载十几秒
            try:
                from modules import model_registry

                if model_registry.get_funasr_pipeline() is not None:
                    _engine_ready['pipeline'] = True
            except Exception as exc:
                print(f'[警告] 识别管线预加载失败: {exc}')
    return True


def init_whisper_model():
    """兼容旧调用点：返回当前识别引擎。"""
    from modules import asr_engine

    return asr_engine.get_engine('auto')


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def parse_bool(value, default=False):
    """解析布尔参数（表单里可能是 'true'/'false'/'1'/'0' 字符串）。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {'1', 'true', 'yes', 'on'}


def clamp_page_size(value):
    """限制分页大小，避免一次拉取过多数据。"""
    try:
        size = int(value)
    except (TypeError, ValueError):
        size = 10
    return max(1, min(size, app.config.get('MAX_PAGE_SIZE', 100)))


def resolve_score_weights():
    """读取评分权重：数据库优先，其次配置默认值。"""
    weights = {}
    for weight in ScoreWeight.query.all():
        weights[weight.weight_name] = weight.weight_value
    return weights or dict(app.config['SCORE_WEIGHTS'])


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/health')
def health():
    """健康检查：附带本地模型可用性，便于启动脚本判断服务是否真正就绪。"""
    from modules import model_registry

    return jsonify({
        'status': 'ok',
        'message': 'API service is running',
        'models': model_registry.status(),
    })

@app.route('/api/meetings', methods=['GET'])
def get_meetings():
    page = request.args.get('page', 1, type=int)
    page_size = clamp_page_size(request.args.get('page_size', 10))
    status = request.args.get('status')
    min_score = request.args.get('min_score', type=float)
    max_score = request.args.get('max_score', type=float)
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    keyword = (request.args.get('keyword') or '').strip()
    department_id = request.args.get('department_id', type=int)
    room_id = request.args.get('room_id', type=int)
    include_compliance = parse_bool(request.args.get('include_compliance'), default=False)

    query = Meeting.query
    if status:
        query = query.filter_by(status=status)
    if min_score is not None:
        query = query.filter(Meeting.total_score >= min_score)
    if max_score is not None:
        query = query.filter(Meeting.total_score <= max_score)
    if start_date:
        try:
            query = query.filter(Meeting.date >= datetime.fromisoformat(start_date))
        except ValueError:
            return jsonify({'code': 400, 'message': 'start_date 格式应为 YYYY-MM-DD'}), 400
    if end_date:
        try:
            # 含当天：取结束日期次日零点为上界
            query = query.filter(Meeting.date < datetime.fromisoformat(end_date) + timedelta(days=1))
        except ValueError:
            return jsonify({'code': 400, 'message': 'end_date 格式应为 YYYY-MM-DD'}), 400
    if keyword:
        query = query.filter(Meeting.title.ilike(f'%{keyword}%'))
    if department_id:
        query = query.filter(Meeting.department_id == department_id)
    if room_id:
        query = query.filter(Meeting.room_id == room_id)

    meetings = query.order_by(Meeting.created_at.desc()).paginate(
        page=page, per_page=page_size, error_out=False
    )

    items = [m.to_dict() for m in meetings.items]

    if include_compliance and items:
        # 一次性把本页会议的合规摘要带出来，避免前端逐条再请求（N+1）。
        # 列表页需要「遗漏要点数 / 风险内容数 / 建议」，这些只在合规报告里。
        ids = [item['id'] for item in items]
        reports = {
            report.meeting_id: report
            for report in ComplianceReport.query.filter(
                ComplianceReport.meeting_id.in_(ids)
            ).all()
        }
        for item in items:
            report = reports.get(item['id'])
            if report is None:
                item['compliance_summary'] = None
                continue
            missing = json.loads(report.missing_points) if report.missing_points else []
            risks = json.loads(report.risk_keywords) if report.risk_keywords else []
            suggestions = json.loads(report.suggestions) if report.suggestions else []
            item['compliance_summary'] = {
                'missing_points_count': len(missing),
                'risk_keywords_count': len(risks),
                'suggestions_count': len(suggestions),
                'first_suggestion': suggestions[0] if suggestions else None,
            }

    return jsonify({
        'code': 200,
        'data': items,
        'total': meetings.total,
        'page': page,
        'page_size': page_size
    })

@app.route('/api/meetings/<int:meeting_id>')
def get_meeting(meeting_id):
    meeting = Meeting.query.get_or_404(meeting_id)
    transcriptions = Transcription.query.filter_by(meeting_id=meeting_id).all()
    compliance_report = ComplianceReport.query.filter_by(meeting_id=meeting_id).first()
    
    data = meeting.to_dict()
    data['transcriptions'] = [t.to_dict() for t in transcriptions]
    data['compliance_report'] = compliance_report.to_dict() if compliance_report else None
    # 摘要是否仍在后台用大模型优化（前端据此显示提示并自动刷新摘要）
    try:
        from modules import meeting_store

        data['summary_pending'] = meeting_store.is_summary_pending(meeting_id)
    except Exception:
        data['summary_pending'] = False
    # 纪要要点（决定/要求/负责人）是否仍在后台抽取 / 改写
    try:
        data['extract_pending'] = (minutes_extractor.is_extraction_pending(meeting_id)
                                   or minutes_writer.is_refining(meeting_id))
    except Exception:
        data['extract_pending'] = False
    # 数据库后端 v2：参会人（说话人）与结构化要点（决定/要求）
    data['speakers'] = [s.to_dict() for s in
                        MeetingSpeaker.query.filter_by(meeting_id=meeting_id)
                        .order_by(MeetingSpeaker.first_start.asc().nulls_last()).all()]
    data['items'] = [i.to_dict() for i in
                     StructuredItem.query.filter_by(meeting_id=meeting_id)
                     .order_by(StructuredItem.item_type.asc(),
                               StructuredItem.sort_order.asc()).all()]

    return jsonify({'code': 200, 'data': data})

@app.route('/api/meetings', methods=['POST'])
def create_meeting():
    if 'audio_file' not in request.files:
        return jsonify({'code': 400, 'message': 'No audio file provided'}), 400

    audio_file = request.files['audio_file']
    if audio_file.filename == '':
        return jsonify({'code': 400, 'message': '未选择音频文件'}), 400

    if not allowed_file(audio_file.filename):
        return jsonify({
            'code': 400,
            'message': f'不支持的文件类型，支持：{", ".join(sorted(app.config["ALLOWED_EXTENSIONS"]))}',
        }), 400

    meeting_title = (request.form.get('meeting_title') or '未命名会议').strip()
    enable_diarization = parse_bool(request.form.get('enable_diarization'), default=True)
    enable_compliance = parse_bool(request.form.get('enable_compliance'), default=True)
    department_id = request.form.get('department_id', type=int)
    room_id = request.form.get('room_id', type=int)
    if department_id is not None and db.session.get(Department, department_id) is None:
        return jsonify({'code': 400, 'message': '所选部门不存在'}), 400
    if room_id is not None and db.session.get(MeetingRoom, room_id) is None:
        return jsonify({'code': 400, 'message': '所选会议室不存在'}), 400

    file_ext = audio_file.filename.rsplit('.', 1)[1].lower()
    file_id = str(uuid.uuid4())
    original_path = os.path.join(app.config['UPLOAD_FOLDER'], f'{file_id}_original.{file_ext}')

    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    audio_file.save(original_path)

    # 文件过小直接拒绝，并清理已写入的临时文件，避免残留垃圾
    if os.path.getsize(original_path) < 1024:
        try:
            os.remove(original_path)
        except OSError:
            pass
        return jsonify({'code': 400, 'message': '音频文件太小或为空，请上传有效的音频文件'}), 400

    meeting = Meeting(
        title=meeting_title,
        date=datetime.now(),
        status='processing',
        audio_path=original_path,
        department_id=department_id,
        room_id=room_id,
        location=(request.form.get('location') or '').strip() or None,
        host=(request.form.get('host') or '').strip() or None,
        recorder=(request.form.get('recorder') or '').strip() or None,
    )
    db.session.add(meeting)
    db.session.commit()

    queue_info = _enqueue_meeting_analysis(
        meeting.id, original_path, enable_diarization, enable_compliance)
    payload = {'code': 200, 'message': '分析已开始', 'meeting_id': meeting.id}
    if queue_info.get('state') == 'queued' and queue_info.get('ahead', 0) > 0:
        payload['message'] = f"已上传并排队，前方还有 {queue_info['ahead']} 场，轮到后自动开始分析"
        payload['queue'] = {
            'position': queue_info.get('position', 1),
            'ahead': queue_info.get('ahead', 0),
        }
    return jsonify(payload)


def _persist_meeting_documents(meeting_id, compliance=None):
    """
    按会议当前已有的数据写三份文档。

    必须在 app_context 内调用。识别失败 / 全程静音也要调用：minutes_writer
    会把「未识别到有效语音内容」写进纪要，保证每段音频都有对应的文档，
    而不是只在分析成功时才有。
    """
    from modules import minutes_writer

    meeting = Meeting.query.get(meeting_id)
    if not meeting:
        return None
    segments = [t.to_dict() for t in
                Transcription.query.filter_by(meeting_id=meeting_id)
                .order_by(Transcription.start_time).all()]
    stored = minutes_writer.write_documents(meeting, segments, compliance=compliance)
    meeting.documents_dir = stored['directory']
    db.session.commit()
    return stored


def _process_meeting_async(meeting_id, audio_path, enable_diarization, enable_compliance):
    """
    异步处理会议分析（上传音频路径）。

    注意：本函数运行在独立线程里，线程内没有 Flask 应用上下文，
    因此所有数据库访问（查知识库、查评分权重、读写会议记录）都必须放在
    `with app.app_context():` 之内，否则会抛
    "Working outside of application context."。
    """
    import time as _time

    def update_progress(percent, message):
        analysis_progress[meeting_id] = {'progress': percent, 'message': message}
        try:
            socketio.emit('analysis_progress', {
                'meeting_id': meeting_id,
                'progress': percent,
                'message': message,
            })
        except Exception:
            pass

    try:
        from modules.audio_preprocessor import preprocess_audio, get_audio_quality_report
        from modules.text_analyzer import (
            analyze_sentiment, analyze_topic, extract_action_items,
            extract_decisions, extract_keywords, extract_meeting_insights,
            generate_summary,
        )
        from modules.compliance_checker import calculate_compliance_score, get_score_level
        from modules import asr_engine, speaker_diarization

        started = _time.time()

        # 知识库条目（热词增强与合规比对共用）。这里单独开一次应用上下文：
        # 线程内没有上下文，识别之前就要拿到关键词做热词。
        with app.app_context():
            knowledge_items = KnowledgeBase.query.filter_by(status='active').all()
            hotwords = asr_engine.build_hotwords(knowledge_items)
            _meeting_for_title = db.session.get(Meeting, meeting_id)
            meeting_title = (_meeting_for_title.title if _meeting_for_title else '') or ''
        print(f'Meeting {meeting_id}: 热词 {len(hotwords or [])} 条')

        # 预处理：按信噪比自适应（干净音频走轻度处理，含噪音频才降噪，见 audio_preprocessor）
        update_progress(5, '正在预处理音频...')
        processed_path = audio_path.rsplit('.', 1)[0] + '_processed.wav'
        analysis_audio = audio_path
        preprocessing_ok = False
        try:
            preprocess_audio(audio_path, processed_path)
            if os.path.exists(processed_path):
                analysis_audio = processed_path
                preprocessing_ok = True
        except Exception as exc:
            print(f'Meeting {meeting_id}: 音频预处理失败: {exc}')

        update_progress(15, '正在识别语音...')
        result = asr_engine.transcribe(analysis_audio, language='zh', hotwords=hotwords)
        full_text = result['text']
        print(f'Meeting {meeting_id}: 识别完成，引擎={result.get("engine")}，'
              f'{len(result["segments"])} 句，耗时 {_time.time()-started:.1f}s')

        if not full_text.strip():
            # 静音 / 纯音乐 / 噪声也要留下一份纪要：写清楚「未识别到有效语音」，
            # 不能因为识别结果为空就让这场会议没有任何文档
            print(f'Meeting {meeting_id}: 未识别到有效语音，生成占位纪要')
            duration = 0
            try:
                from modules.audio_io import get_duration

                duration = int(get_duration(analysis_audio))
            except Exception as exc:
                print(f'Meeting {meeting_id}: 读取音频时长失败: {exc}')
            with app.app_context():
                meeting = Meeting.query.get(meeting_id)
                if meeting:
                    meeting.duration = duration
                    meeting.summary = ('未识别到有效语音内容（音频可能为静音、纯音乐或噪声），'
                                       '无法生成会议摘要。')
                    meeting.keywords = '[]'
                    meeting.topics = '[]'
                    meeting.action_items = '[]'
                    meeting.decisions = '[]'
                    meeting.sentiment = json.dumps(
                        {'sentiment': 'neutral', 'score': 0}, ensure_ascii=False)
                    meeting.status = 'finished'
                    db.session.commit()
                    try:
                        stored = _persist_meeting_documents(meeting_id)
                        print(f'Meeting {meeting_id}: 占位纪要已生成 -> {stored["directory"]}')
                    except Exception as exc:
                        db.session.rollback()
                        print(f'Meeting {meeting_id}: 生成占位纪要失败: {exc}')
            update_progress(100, '分析完成（未识别到有效语音，已生成纪要）')
            return

        update_progress(40, '正在进行说话人分离...')
        speaker_segments = []
        if enable_diarization:
            try:
                t0 = _time.time()
                # 说话人分离必须用原始音频：预处理（降噪/语音增强）会改变频谱包络，
                # 而声纹特征恰恰依赖频谱包络，实测在预处理后音频上 2 人会并成 1 人
                # （混淆率 3.55% -> 38.53%）。预处理只用于提升识别质量。
                # 与 analysis_pipeline 一样使用全局超时配置：函数默认 180s，对 70+ 分钟
                # 长会议（含粗聚类 + 精修）不够，会让声纹分离被取消、所有回答并成一人。
                try:
                    from config import Config as _DiarCfg
                    _diar_timeout = int(getattr(_DiarCfg, 'SPEAKER_DIARIZATION_TIMEOUT', 480) or 480)
                except Exception:
                    _diar_timeout = 480
                speaker_segments = speaker_diarization.speaker_diarization_simple(
                    audio_path, timeout=_diar_timeout, title=meeting_title)
                print(f'Meeting {meeting_id}: 说话人分离耗时 {_time.time()-t0:.1f}s')
            except Exception as exc:
                print(f'Meeting {meeting_id}: 说话人分离失败: {exc}')

        # 识别分句 → 会议转写记录（按时间重叠最大者判定说话人）
        raw_segments = [{
            'speaker': 'SPEAKER_00',
            'text': seg['text'],
            'start_time': seg['start'],
            'end_time': seg['end'],
            'confidence': seg.get('confidence', 1.0),
            'language': result.get('language', 'zh'),
        } for seg in result['segments']]

        if speaker_segments:
            raw_segments = speaker_diarization.assign_speakers_to_segments(
                raw_segments, speaker_segments
            )

        # 转写后纠错：术语词表 + 用会议标题里的数字事实回填（如「五周年」→「25周年」）。
        # 只改文本，不动时间/说话人；每处修正写入日志便于追溯。
        try:
            from modules import asr_postprocess

            _corr_log = []
            raw_segments = asr_postprocess.correct_segments(
                raw_segments, title=meeting_title, log=_corr_log)
            if _corr_log:
                full_text = ''.join(seg['text'] for seg in raw_segments)
                print(f'Meeting {meeting_id}: 转写纠错 {asr_postprocess.summarize_log(_corr_log)}')
        except Exception as exc:
            print(f'Meeting {meeting_id}: 转写纠错失败（跳过）: {exc}')

        # 发布会问答结构：提问句标为「提问记者N」（声纹聚类作为答话人/官员的区分；
        # 记者轮番换人时纯声纹分不出来，按结构角色补足）。
        try:
            from modules import speaker_roles

            raw_segments, _role_info = speaker_roles.apply_press_qa_roles(
                raw_segments, title=meeting_title, text=full_text)
        except Exception as exc:
            print(f'Meeting {meeting_id}: 说话人角色标注失败（跳过）: {exc}')

        audio_quality = None
        if preprocessing_ok:
            try:
                # 对比原始音频与预处理后音频，评估降噪/增强效果
                audio_quality = get_audio_quality_report(audio_path, processed_path)
            except Exception as exc:
                print(f'Meeting {meeting_id}: 音频质量报告失败: {exc}')

        update_progress(55, '正在提取关键词...')
        keywords = extract_keywords(full_text, top_n=10)

        update_progress(65, '正在分析主题...')
        topics = analyze_topic(full_text)

        # 统一结构化：一次从带说话人/时间的分句里抽出决议、待办与讨论要点，
        # 摘要、纪要、入库共用同一份结果。
        update_progress(70, '正在整理说话人与时间...')
        try:
            insights = extract_meeting_insights(raw_segments)
        except Exception as exc:
            print(f'Meeting {meeting_id}: 纪要结构化失败，退回旧抽取: {exc}')
            insights = None

        # 摘要先给抽取式快速版（秒级），大模型版在入库后由后台线程生成并
        # 自动刷新（meeting_store.schedule_summary_refinement）：CPU 上 Qwen 要
        # 30~90 秒，不该让上传分析的用户干等它。
        update_progress(75, '正在生成会议摘要（快速版，稍后后台优化）...')
        # 关键词与主题直接复用上面算好的结果：摘要内部也要用它们，
        # 不传的话会再算一遍（主题分析要跑句向量模型，重复一次多花 1~3 秒）
        summary = generate_summary(full_text, max_length=300,
                                   keywords=keywords, topics=topics, insights=insights,
                                   use_model=False)

        update_progress(80, '正在提取待办事项与决议...')
        if insights:
            action_items = insights.get('actions') or []
            decisions = insights.get('decisions') or []
        else:
            action_items = extract_action_items(full_text)
            decisions = extract_decisions(full_text)

        sentiment = analyze_sentiment(full_text)

        # 会议纪要正文（公文体分条）：先走规则归纳（毫秒级，口语压缩 + 公文引导语），
        # 大模型改写放到后台线程（save_meeting / 分析收尾后触发），
        # 免得用户为了措辞多等半分钟
        minutes_body = None
        try:
            from modules.text_analyzer import distill_minutes

            minutes_body = distill_minutes(
                full_text,
                decisions=decisions,
                actions=action_items,
                keywords=[kw.get('word') if isinstance(kw, dict) else kw
                          for kw in (keywords or [])],
                use_model=False, insights=insights,
            )
        except Exception as exc:
            print(f'Meeting {meeting_id}: 纪要正文归纳失败（不影响其它结果）: {exc}')

        duration = int(max((s.get('end_time') or 0) for s in raw_segments)) if raw_segments else 0

        # 数据库相关操作统一放在应用上下文中（线程内默认没有上下文）
        with app.app_context():
            meeting = Meeting.query.get(meeting_id)
            if not meeting:
                print(f'Meeting {meeting_id}: 记录不存在，终止')
                return

            compliance_result = None
            if enable_compliance:
                update_progress(88, '正在进行合规检查...')
                # knowledge_items 已在识别前取好（同时用于热词增强）
                if knowledge_items:
                    compliance_result = calculate_compliance_score(
                        full_text,
                        knowledge_items,
                        score_weights=resolve_score_weights(),
                        transcription_segments=raw_segments,
                        meeting_title=meeting.title or '',
                    )
                    compliance_result['score_level'] = get_score_level(
                        compliance_result['total_score']
                    )

            for segment in raw_segments:
                db.session.add(Transcription(
                    meeting_id=meeting.id,
                    speaker=segment.get('speaker') or 'SPEAKER_00',
                    text=segment['text'],
                    start_time=segment['start_time'],
                    end_time=segment['end_time'],
                    confidence=segment.get('confidence', 0.0),
                    language=segment.get('language', 'zh'),
                ))

            meeting.duration = duration
            meeting.summary = summary
            meeting.keywords = json.dumps(keywords, ensure_ascii=False)
            meeting.topics = json.dumps(topics, ensure_ascii=False)
            meeting.sentiment = json.dumps(sentiment, ensure_ascii=False)
            meeting.action_items = json.dumps(action_items, ensure_ascii=False)
            meeting.decisions = json.dumps(decisions, ensure_ascii=False)
            if minutes_body:
                meeting.minutes_body = json.dumps(minutes_body, ensure_ascii=False)
            if audio_quality:
                meeting.audio_quality = json.dumps(audio_quality, ensure_ascii=False)

            if compliance_result:
                db.session.add(ComplianceReport(
                    meeting_id=meeting.id,
                    total_score=compliance_result['total_score'],
                    score_level=compliance_result.get('score_level', ''),
                    detailed_scores=json.dumps(compliance_result['components'], ensure_ascii=False),
                    missing_points=json.dumps(compliance_result['missing_points'], ensure_ascii=False),
                    risk_keywords=json.dumps(compliance_result['risk_keywords_found'], ensure_ascii=False),
                    risk_time_markers=json.dumps(compliance_result.get('risk_time_markers', []), ensure_ascii=False),
                    point_time_markers=json.dumps(compliance_result.get('point_time_markers', []), ensure_ascii=False),
                    matched_keywords=json.dumps(compliance_result['matched_keywords'], ensure_ascii=False),
                    suggestions=json.dumps(compliance_result['suggestions'], ensure_ascii=False),
                ))
                meeting.total_score = compliance_result['total_score']
                meeting.score_level = compliance_result.get('score_level', '')

            meeting.status = 'finished'
            db.session.commit()

            # 数据库后端 v2：把说话人 / 要点 / 风险明细同步到结构化子表
            try:
                db_sync.sync_meeting_children(meeting, commit=True)
            except Exception as exc:
                db.session.rollback()
                print(f'Meeting {meeting_id}: 同步结构化子表失败（不影响主结果）: {exc}')

            # 会议文档（会议纪要 / 会议记录概要）：这里不走 save_meeting，
            # 需要在分析完成后显式生成，失败不影响入库结果
            try:
                from modules import minutes_writer

                stored = minutes_writer.write_documents(
                    meeting,
                    [segment.to_dict() for segment in meeting.transcriptions],
                    compliance=compliance_result,
                )
                meeting.documents_dir = stored['directory']
                db.session.commit()
                print(f'Meeting {meeting_id}: 会议文档已生成 -> {stored["directory"]}')
                # 摘要的大模型版本先排后台：完成后更新 meeting.summary 并刷新文档，
                # 前端看到 summary_pending 会轮询并自动替换为优化版。
                # 顺序很重要：纪要改写线程启动后会先等摘要优化结束（见
                # minutes_writer.schedule_refinement），这样用户看到的「会议梗概」
                # 约 1 分钟先变成大模型版，而不是被排在后面等两分钟。
                try:
                    from modules import meeting_store

                    meeting_store.schedule_summary_refinement(meeting_id)
                except Exception as exc:
                    print(f'Meeting {meeting_id}: 排入后台摘要优化失败（保留快速版摘要）: {exc}')
                # 纪要正文的大模型改写放后台：分析结果先给用户，几十秒后自动刷新文档
                minutes_writer.schedule_refinement(meeting_id)
                # 受约束的要点抽取（决定/要求/负责人，带原文时间点依据）也放后台：
                # 等摘要 + 纪要正文改写结束后再跑，避免抢模型、也避免被改写覆盖；
                # 人工确认/人工改过的条目不覆盖。
                try:
                    minutes_extractor.schedule_extraction(meeting_id)
                except Exception as exc:
                    print(f'Meeting {meeting_id}: 排入后台要点抽取失败（保留规则版要点）: {exc}')
            except Exception as exc:
                db.session.rollback()
                print(f'Meeting {meeting_id}: 生成会议文档失败（不影响入库）: {exc}')

        update_progress(100, '分析完成（摘要将在后台自动优化）')
        print(f'Meeting {meeting_id} 分析完成，总耗时 {_time.time()-started:.1f}s')

    except Exception as exc:
        print(f'Meeting {meeting_id} 分析失败: {exc}')
        import traceback
        traceback.print_exc()
        update_progress(-1, f'分析失败: {exc}')
        with app.app_context():
            meeting = Meeting.query.get(meeting_id)
            if meeting:
                meeting.status = 'failed'
                if not (meeting.summary or '').strip():
                    meeting.summary = '分析未能完成，未生成会议摘要。'
                db.session.commit()
                # 分析失败也要留下文档：至少能说明这段音频没被成功处理，
                # 用户点「查看」时不会看到「没有文档」
                try:
                    stored = _persist_meeting_documents(meeting_id)
                    print(f'Meeting {meeting_id}: 失败纪要已生成 -> {stored["directory"]}')
                except Exception as doc_exc:
                    db.session.rollback()
                    print(f'Meeting {meeting_id}: 生成失败纪要失败: {doc_exc}')


def _enqueue_meeting_analysis(meeting_id, audio_path, enable_diarization=True,
                              enable_compliance=True, job_type='analysis'):
    """把一场会议的分析放到底层 FIFO 队列（上传分析 / 重新分析共用）。

    排队期间进度显示「排队中，前方还有 N 场，轮到后自动开始」；真正开始时由
    `_process_meeting_async` 内的 update_progress 接管正常阶段文案。
    """
    key = ('meeting', meeting_id)

    def _on_wait(ahead, position, running):
        message = (f'排队中，前方还有 {ahead} 场，轮到后自动开始' if ahead > 0
                   else '已进入分析队列，即将开始分析…')
        analysis_progress[meeting_id] = {
            'progress': 0,
            'message': message,
            'status': 'queued',
            'queued': True,
            'queue_position': position,
            'queue_ahead': ahead,
        }
        try:
            socketio.emit('analysis_progress', {
                'meeting_id': meeting_id, 'progress': 0, 'message': message,
                'status': 'queued',
                'queued': True, 'queue_position': position, 'queue_ahead': ahead,
            })
        except Exception:
            pass

    def _on_start():
        analysis_progress[meeting_id] = {'progress': 1, 'message': '开始分析...'}
        try:
            db_sync.set_job_status(meeting_id, 'running', progress=1, message='开始分析')
        except Exception:
            pass
        try:
            socketio.emit('analysis_progress', {
                'meeting_id': meeting_id, 'progress': 1, 'message': '开始分析...',
            })
        except Exception:
            pass

    def _job():
        try:
            db_sync.set_job_status(meeting_id, 'running', message='开始分析')
        except Exception:
            pass
        _process_meeting_async(meeting_id, audio_path, enable_diarization, enable_compliance)
        try:
            with app.app_context():
                finished = db.session.get(Meeting, meeting_id)
                if finished is not None and finished.status == 'finished':
                    db_sync.set_job_status(meeting_id, 'done', progress=100,
                                           message='分析完成')
                else:
                    db_sync.set_job_status(meeting_id, 'failed', message='分析失败')
        except Exception as exc:
            print(f'Meeting {meeting_id}: 更新任务流水状态失败: {exc}')

    info = analysis_queue.submit(
        key, _job, label=f'meeting-{meeting_id}', on_wait=_on_wait, on_start=_on_start)
    if info.get('state') == 'queued':
        _on_wait(info['ahead'], info['position'], 0)
    elif info.get('state') == 'duplicate':
        print(f'Meeting {meeting_id}: 已在分析队列中，忽略重复提交')
    if info.get('state') != 'duplicate':
        try:
            from flask import has_app_context

            if has_app_context():
                db_sync.create_analysis_job(meeting_id, job_type)
            else:
                with app.app_context():
                    db_sync.create_analysis_job(meeting_id, job_type)
        except Exception as exc:
            print(f'Meeting {meeting_id}: 创建任务流水失败（不影响分析）: {exc}')
    return info


@app.route('/api/meetings/<int:meeting_id>/progress')
def get_analysis_progress(meeting_id):
    """获取分析进度（排队中时返回还要等几场）。"""
    progress = dict(analysis_progress.get(meeting_id, {'progress': 0, 'message': '等待中...'}))
    queue_state = analysis_queue.state(('meeting', meeting_id))
    if queue_state.get('state') == 'queued':
        ahead = queue_state['ahead']
        progress.update(
            progress=0,
            status='queued',
            queued=True,
            queue_position=queue_state['position'],
            queue_ahead=ahead,
            message=(f'排队中，前方还有 {ahead} 场，轮到后自动开始' if ahead > 0
                     else '已进入分析队列，即将开始分析…'),
        )
    return jsonify({'code': 200, 'data': progress})


@app.route('/api/analysis-queue')
def get_analysis_queue():
    """查看整场分析队列的当前状态（诊断/运维用）。"""
    snapshot = analysis_queue.snapshot()
    clean = {
        'max_concurrent': snapshot['max_concurrent'],
        'running': [{'meeting': None, 'label': item['label'], 'elapsed': item['elapsed']}
                    for item in snapshot['running']],
        'pending': [{'label': item['label'], 'position': item['position'],
                     'ahead': item['ahead']}
                    for item in snapshot['pending']],
    }
    return jsonify({'code': 200, 'data': clean})


# ---------------------------------------------------------------- 实时转写（HTTP）
# 内置页面用 HTTP 分块上传 + 轮询，避免依赖 CDN 上的 socket.io 客户端
# （离线环境下加载不到脚本会让实时功能点了没反应）。详见 modules/realtime_api.py。

@app.route('/api/realtime/start', methods=['POST'])
def realtime_start():
    """开始一次实时转写会话。"""
    from modules import realtime_api

    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict):
        return jsonify({'code': 400, 'message': '请求体必须是 JSON 对象'}), 400

    sample_rate = data.get('sample_rate') or 16000
    try:
        sample_rate = int(sample_rate)
    except (TypeError, ValueError):
        return jsonify({'code': 400, 'message': 'sample_rate 必须是整数'}), 400
    if not 4000 <= sample_rate <= 192000:
        return jsonify({'code': 400, 'message': 'sample_rate 超出合理范围'}), 400

    enable_compliance = parse_bool(data.get('enable_compliance'), default=True)
    knowledge_items = []
    score_weights = None
    if enable_compliance:
        knowledge_items = KnowledgeBase.query.filter_by(status='active').all()
        score_weights = resolve_score_weights()

    try:
        session = realtime_api.start_session(
            upload_folder=app.config['UPLOAD_FOLDER'],
            language=data.get('language') or 'zh',
            sample_rate=sample_rate,
            meeting_title=data.get('meeting_title'),
            hotwords=data.get('hotwords'),
            enable_compliance=enable_compliance,
            knowledge_items=knowledge_items,
            score_weights=score_weights,
        )
    except realtime_api.SessionLimitError as exc:
        return jsonify({'code': 429, 'message': str(exc)}), 429
    return jsonify({'code': 200, 'message': '会话已开始', 'data': session})


@app.route('/api/realtime/chunk', methods=['POST'])
def realtime_chunk():
    """接收一块 Base64 编码的 PCM 音频，返回识别结果（可能暂无输出）。"""
    from modules import realtime_api

    data = request.get_json(silent=True) or {}
    session_id = data.get('session_id')
    if not session_id:
        return jsonify({'code': 400, 'message': '缺少 session_id'}), 400

    try:
        result = realtime_api.push_chunk(session_id, data.get('audio'))
    except KeyError:
        return jsonify({'code': 404, 'message': '会话不存在或已结束'}), 404
    except Exception as exc:
        print(f'[实时转写] 音频块处理失败: {exc}')
        return jsonify({'code': 400, 'message': f'音频数据无效: {exc}'}), 400

    return jsonify({'code': 200, 'data': result})


@app.route('/api/realtime/stop', methods=['POST'])
def realtime_stop():
    """结束会话：保存音频并转入后台完整分析。"""
    from modules import realtime_api

    data = request.get_json(silent=True) or {}
    session_id = data.get('session_id')
    if not session_id:
        return jsonify({'code': 400, 'message': '缺少 session_id'}), 400

    try:
        info = realtime_api.stop_session(session_id, app=app)
    except KeyError:
        return jsonify({'code': 404, 'message': '会话不存在或已结束'}), 404

    return jsonify({'code': 200, 'message': '已停止，正在分析', 'data': info})


@app.route('/api/realtime/result/<session_id>')
def realtime_result(session_id):
    """轮询实时会话的分析进度与最终结果。"""
    from modules import realtime_api

    try:
        return jsonify({'code': 200, 'data': realtime_api.get_result(session_id)})
    except KeyError:
        return jsonify({'code': 404, 'message': '会话不存在或结果已过期'}), 404


@app.route('/api/realtime/discard', methods=['POST'])
def realtime_discard():
    """放弃会话（用户中途关闭页面），清理临时音频。"""
    from modules import realtime_api

    data = request.get_json(silent=True) or {}
    session_id = data.get('session_id')
    if session_id:
        realtime_api.discard(session_id)
    return jsonify({'code': 200, 'message': '已清理'})

def _safe_time(value):
    """人工提交的时间点：秒，非负，非法值当作没有。"""
    try:
        moment = float(value)
    except (TypeError, ValueError):
        return None
    if moment != moment or moment < 0:  # NaN / 负数
        return None
    return round(moment, 2)


def _clean_manual_decisions(raw):
    """清洗人工编辑的会议决定列表。返回 (清洗后的列表, 错误信息或 None)。"""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return None, 'decisions 必须是 JSON 数组'
    if not isinstance(raw, list):
        return None, 'decisions 必须是数组'
    if len(raw) > 20:
        return None, 'decisions 最多 20 条'
    cleaned = []
    for index, item in enumerate(raw, 1):
        if isinstance(item, str):
            item = {'text': item}
        if not isinstance(item, dict):
            return None, f'decisions 第 {index} 条格式不对'
        text = ' '.join(str(item.get('text') or '').split())[:300]
        if not text:
            continue
        entry = {
            'text': text,
            'speaker': str(item.get('speaker') or '').strip()[:50],
            'time': _safe_time(item.get('time')),
            'evidence': str(item.get('evidence') or '').strip()[:600],
            'human_edited': True,
        }
        if item.get('source'):
            entry['source'] = str(item.get('source'))[:20]
        cleaned.append(entry)
    return cleaned, None


def _clean_manual_actions(raw):
    """清洗人工编辑的行动要求列表。返回 (清洗后的列表, 错误信息或 None)。"""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return None, 'action_items 必须是 JSON 数组'
    if not isinstance(raw, list):
        return None, 'action_items 必须是数组'
    if len(raw) > 30:
        return None, 'action_items 最多 30 条'
    cleaned = []
    for index, item in enumerate(raw, 1):
        if isinstance(item, str):
            item = {'task': item}
        if not isinstance(item, dict):
            return None, f'action_items 第 {index} 条格式不对'
        task = ' '.join(str(item.get('task') or item.get('text') or '').split())[:300]
        if not task:
            continue
        entry = {
            'task': task,
            'owner': str(item.get('owner') or '').strip()[:80],
            'owner_source': str(item.get('owner_source') or '').strip()[:20],
            'deadline': str(item.get('deadline') or '').strip()[:60],
            'speaker': str(item.get('speaker') or '').strip()[:50],
            'time': _safe_time(item.get('time')),
            'evidence': str(item.get('evidence') or '').strip()[:600],
            'human_edited': True,
        }
        if item.get('source'):
            entry['source'] = str(item.get('source'))[:20]
        cleaned.append(entry)
    return cleaned, None


def _clean_speaker_names(raw):
    """清洗说话人改名映射：键必须是 SPEAKER_N，值去空白后最多 30 字，空值表示不改。"""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return None, 'speaker_names 必须是 JSON 对象'
    if not isinstance(raw, dict):
        return None, 'speaker_names 必须是对象'
    if len(raw) > 50:
        return None, 'speaker_names 最多 50 项'
    cleaned = {}
    for key, value in raw.items():
        key = str(key or '').strip()
        if not re.fullmatch(r'SPEAKER_\d+', key):
            return None, f'说话人编号不合法：{key}'
        name = ' '.join(str(value or '').split())[:30]
        if name:
            cleaned[key] = name
    return cleaned, None


@app.route('/api/meetings/<int:meeting_id>', methods=['PUT'])
def update_meeting(meeting_id):
    meeting = Meeting.query.get_or_404(meeting_id)

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'code': 400, 'message': '请求体必须是 JSON 对象'}), 400

    if 'title' in data:
        meeting.title = data['title']
    if 'summary' in data:
        meeting.summary = data['summary']
    if 'total_score' in data:
        meeting.total_score = data['total_score']
    # 会议纪要的公文要素（地点/主持人/记录人）：填好后重新生成文档即会带上
    for field in ('location', 'host', 'recorder'):
        if field in data:
            setattr(meeting, field, (data.get(field) or '').strip() or None)

    # 人工编辑纪要要点（决定 / 要求 / 负责人）、说话人改名、纪要确认
    minutes_changed = False
    if 'decisions' in data:
        cleaned, error = _clean_manual_decisions(data.get('decisions'))
        if error:
            return jsonify({'code': 400, 'message': error}), 400
        meeting.decisions = json.dumps(cleaned, ensure_ascii=False)
        minutes_changed = True
    if 'action_items' in data:
        cleaned, error = _clean_manual_actions(data.get('action_items'))
        if error:
            return jsonify({'code': 400, 'message': error}), 400
        meeting.action_items = json.dumps(cleaned, ensure_ascii=False)
        minutes_changed = True
    if 'speaker_names' in data:
        cleaned, error = _clean_speaker_names(data.get('speaker_names'))
        if error:
            return jsonify({'code': 400, 'message': error}), 400
        meeting.speaker_names = json.dumps(cleaned, ensure_ascii=False) if cleaned else None
        minutes_changed = True
    if 'minutes_confirmed' in data:
        if data.get('minutes_confirmed'):
            meeting.minutes_confirmed_at = datetime.now()
        else:
            meeting.minutes_confirmed_at = None
    elif minutes_changed:
        # 改了要点或负责人，之前的人工确认就作废了，需要重新确认
        meeting.minutes_confirmed_at = None

    # 数据库后端 v2：部门 / 会议室 / 实到人数
    for field in ('department_id', 'room_id'):
        if field in data:
            raw = data.get(field)
            if raw in (None, ''):
                setattr(meeting, field, None)
            else:
                try:
                    value = int(raw)
                except (TypeError, ValueError):
                    return jsonify({'code': 400, 'message': f'{field} 必须是数字'}), 400
                model = Department if field == 'department_id' else MeetingRoom
                if db.session.get(model, value) is None:
                    return jsonify({'code': 400, 'message': '所选部门或会议室不存在'}), 400
                setattr(meeting, field, value)
    if 'attendance_count' in data:
        raw = data.get('attendance_count')
        if raw in (None, ''):
            meeting.attendance_count = None
        else:
            try:
                value = int(raw)
            except (TypeError, ValueError):
                return jsonify({'code': 400, 'message': '实到人数必须是数字'}), 400
            if value < 0 or value > 1000:
                return jsonify({'code': 400, 'message': '实到人数范围 0~1000'}), 400
            meeting.attendance_count = value

    db.session.commit()

    # 数据库后端 v2：会议变更 → 结构化子表（要点 / 说话人）与审计日志
    try:
        if minutes_changed or 'minutes_confirmed' in data:
            db_sync.sync_meeting_items(meeting, commit=True)
        if 'speaker_names' in data:
            db_sync.sync_meeting_speakers(meeting, commit=True)
    except Exception as exc:
        db.session.rollback()
        print(f'[数据库] 同步会议结构化子表失败: {exc}')
    try:
        db_sync.record_audit('update_meeting', 'meeting', meeting_id,
                             {'fields': sorted(data.keys())})
    except Exception:
        pass

    # 纪要里包含这些信息，改了就要刷新文档（文档生成很轻，几毫秒）
    if (minutes_changed
            or any(field in data for field in ('location', 'host', 'recorder', 'title', 'summary'))):
        try:
            from modules import minutes_writer

            segments = [t.to_dict() for t in
                        Transcription.query.filter_by(meeting_id=meeting_id)
                        .order_by(Transcription.start_time).all()]
            report = ComplianceReport.query.filter_by(meeting_id=meeting_id).first()
            compliance = None
            if report:
                raw = report.to_dict()
                compliance = {
                    'total_score': raw.get('total_score', 0),
                    'score_level': raw.get('score_level', ''),
                    'components': raw.get('detailed_scores') or {},
                    'missing_points': raw.get('missing_points') or [],
                    'risk_keywords': raw.get('risk_keywords') or [],
                    'risk_time_markers': raw.get('risk_time_markers') or [],
                    'suggestions': raw.get('suggestions') or [],
                }
            stored = minutes_writer.write_documents(meeting, segments, compliance=compliance)
            meeting.documents_dir = stored['directory']
            db.session.commit()
        except Exception as exc:
            db.session.rollback()
            print(f'[文档] 更新会议信息后刷新文档失败: {exc}')

    return jsonify({'code': 200, 'message': '更新成功', 'data': meeting.to_dict()})


@app.route('/api/meetings/<int:meeting_id>/extract', methods=['POST'])
def extract_meeting_items(meeting_id):
    """用本地大模型重新抽取会议决定 / 要求 / 负责人（受约束，带原文时间点依据）。"""
    meeting = Meeting.query.get_or_404(meeting_id)
    if meeting.status != 'finished':
        return jsonify({'code': 409, 'message': '会议尚未分析完成，暂不能抽取要点'}), 409
    if meeting.minutes_confirmed_at is not None:
        return jsonify({'code': 409, 'message': '纪要要点已人工确认；如需重新抽取，请先编辑并仅保存一次（取消确认）'}), 409
    if Transcription.query.filter_by(meeting_id=meeting_id).first() is None:
        return jsonify({'code': 400, 'message': '会议没有可用的转写内容'}), 400
    scheduled = minutes_extractor.schedule_extraction(meeting_id, wait_for_refinement=False)
    message = '已开始用 AI 重新抽取要点（约 2~4 分钟）' if scheduled else 'AI 正在抽取中，请稍候'
    return jsonify({
        'code': 200,
        'message': message,
        'data': {'meeting_id': meeting_id, 'extract_pending': True},
    })

@app.route('/api/meetings/<int:meeting_id>', methods=['DELETE'])
def delete_meeting(meeting_id):
    meeting = Meeting.query.get_or_404(meeting_id)

    audio_path = meeting.audio_path
    deleted_title = meeting.title
    Transcription.query.filter_by(meeting_id=meeting_id).delete()
    ComplianceReport.query.filter_by(meeting_id=meeting_id).delete()
    db_sync.delete_meeting_children(meeting_id)
    db.session.delete(meeting)
    db.session.commit()
    try:
        db_sync.record_audit('delete_meeting', 'meeting', meeting_id,
                             {'title': deleted_title})
    except Exception:
        pass

    # 数据库记录删除后再清理磁盘文件（原始音频 + 预处理产物）
    meeting_store.delete_meeting_files(type('M', (), {'audio_path': audio_path})())

    analysis_progress.pop(meeting_id, None)
    analysis_queue.cancel(('meeting', meeting_id))
    return jsonify({'code': 200, 'message': '删除成功'})


@app.route('/api/meetings/<int:meeting_id>/reanalyze', methods=['POST'])
def reanalyze_meeting(meeting_id):
    """
    重新分析一场会议（上次分析失败、被中断后重试）。

    用该会议保存的原始音频重新走一遍完整分析链路；旧的转写与合规结果会被清空，
    分析完成后重新写入。音频文件不存在或会议正在分析中时返回 409。
    """
    meeting = Meeting.query.get_or_404(meeting_id)
    if meeting.status == 'processing':
        return jsonify({'code': 409, 'message': '该会议正在分析中，请等待完成后再试'}), 409
    audio_path = meeting.audio_path
    if not audio_path or not os.path.exists(audio_path):
        return jsonify({
            'code': 409,
            'message': '原始音频文件不存在，无法重新分析（可能已被清理或移动）',
        }), 409

    Transcription.query.filter_by(meeting_id=meeting_id).delete()
    ComplianceReport.query.filter_by(meeting_id=meeting_id).delete()
    db_sync.delete_meeting_children(meeting_id)
    meeting.status = 'processing'
    meeting.total_score = None
    meeting.score_level = None
    meeting.participant_count = None
    meeting.attendance_count = None
    # 重新分析后说话人编号可能变化，旧的名字映射/人工确认作废
    meeting.speaker_names = None
    meeting.minutes_confirmed_at = None
    db.session.commit()

    queue_info = _enqueue_meeting_analysis(meeting_id, audio_path, True, True,
                                           job_type='reanalyze')
    try:
        db_sync.record_audit('reanalyze_meeting', 'meeting', meeting_id,
                             {'queued': queue_info.get('state')})
    except Exception:
        pass
    if queue_info.get('state') == 'duplicate':
        return jsonify({'code': 409, 'message': '该会议已在分析队列中，请等待完成'}), 409
    queued = queue_info.get('state') == 'queued' and queue_info.get('ahead', 0) > 0
    message = (f"已排入重新分析，前方还有 {queue_info.get('ahead', 0)} 场" if queued
               else '已开始重新分析')
    print(f'Meeting {meeting_id}: 已按用户请求重新分析（{queue_info.get("state")}）')
    return jsonify({
        'code': 200,
        'message': message,
        'queued': queued,
        'queue': ({'position': queue_info.get('position', 1),
                   'ahead': queue_info.get('ahead', 0)} if queued else None),
        'data': {'meeting_id': meeting_id, 'status': 'processing'},
    })


@app.route('/api/knowledge-base', methods=['GET'])
def get_knowledge_base():
    page = request.args.get('page', 1, type=int)
    page_size = request.args.get('page_size', 10, type=int)
    item_type = request.args.get('item_type')
    
    query = KnowledgeBase.query
    if item_type:
        query = query.filter_by(item_type=item_type)
    
    items = query.order_by(KnowledgeBase.created_at.desc()).paginate(page=page, per_page=page_size)
    
    return jsonify({
        'code': 200,
        'data': [item.to_dict() for item in items.items],
        'total': items.total
    })

@app.route('/api/knowledge-base/<int:item_id>')
def get_knowledge_item(item_id):
    item = KnowledgeBase.query.get_or_404(item_id)
    return jsonify({'code': 200, 'data': item.to_dict()})

@app.route('/api/knowledge-base', methods=['POST'])
def create_knowledge_item():
    content_type = request.headers.get('Content-Type', '')
    
    if 'multipart/form-data' in content_type and 'file' in request.files:
        return upload_knowledge_file()
    
    try:
        data = request.get_json()
    except:
        data = None
    
    if data is None:
        return jsonify({'code': 400, 'message': '请求格式错误'}), 400
    
    item = KnowledgeBase(
        title=data.get('title'),
        content=data.get('content'),
        item_type=data.get('item_type', 'policy'),
        keywords=json.dumps(data.get('keywords', [])),
        required_points=json.dumps(data.get('required_points', []))
    )
    db.session.add(item)
    db.session.commit()
    
    return jsonify({'code': 200, 'message': '创建成功', 'data': item.to_dict()})


def upload_knowledge_file():
    """上传政策文件并自动解析"""
    file = request.files['file']
    
    if not file or file.filename == '':
        return jsonify({'code': 400, 'message': '请选择文件'}), 400
    
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ['.txt', '.pdf', '.docx', '.doc']:
        return jsonify({'code': 400, 'message': '仅支持 .txt、.pdf、.docx、.doc 格式'}), 400
    
    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as f:
        file.save(f.name)
        temp_path = f.name
    
    try:
        from modules.file_parser import parse_policy_file
        parsed = parse_policy_file(temp_path)
        
        item_type = request.form.get('item_type', 'policy')
        
        item = KnowledgeBase(
            title=parsed['title'],
            content=parsed['content'],
            item_type=item_type,
            keywords=json.dumps(parsed['keywords']),
            required_points=json.dumps(parsed['required_points']),
            status='active'
        )
        db.session.add(item)
        db.session.commit()
        
        return jsonify({
            'code': 200,
            'message': '上传成功',
            'data': item.to_dict(),
            'parsed': {
                'title': parsed['title'],
                'keywords': parsed['keywords'],
                'required_points': parsed['required_points'],
                'content_length': len(parsed['content'])
            }
        })
    except Exception as e:
        print(f'文件解析失败: {e}')
        return jsonify({'code': 500, 'message': f'文件解析失败: {str(e)}'}), 500
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.route('/api/knowledge-base/<int:item_id>', methods=['PUT'])
def update_knowledge_item(item_id):
    item = KnowledgeBase.query.get_or_404(item_id)
    data = request.get_json()
    
    item.title = data.get('title', item.title)
    item.content = data.get('content', item.content)
    item.item_type = data.get('item_type', item.item_type)
    item.keywords = json.dumps(data.get('keywords', [])) if 'keywords' in data else item.keywords
    item.required_points = json.dumps(data.get('required_points', [])) if 'required_points' in data else item.required_points
    item.status = data.get('status', item.status)
    
    db.session.commit()
    
    return jsonify({'code': 200, 'message': '更新成功', 'data': item.to_dict()})

@app.route('/api/knowledge-base/<int:item_id>', methods=['DELETE'])
def delete_knowledge_item(item_id):
    item = KnowledgeBase.query.get_or_404(item_id)
    db.session.delete(item)
    db.session.commit()
    return jsonify({'code': 200, 'message': '删除成功'})

@app.route('/api/knowledge-base/search')
def search_knowledge():
    query = request.args.get('q', '')
    items = KnowledgeBase.query.filter(
        (KnowledgeBase.title.contains(query)) | 
        (KnowledgeBase.content.contains(query))
    ).all()
    return jsonify({'code': 200, 'data': [item.to_dict() for item in items]})

@app.route('/api/meetings/<int:meeting_id>/compliance')
def get_compliance_report(meeting_id):
    report = ComplianceReport.query.filter_by(meeting_id=meeting_id).first()
    
    if report:
        return jsonify({'code': 200, 'data': report.to_dict()})
    else:
        return jsonify({'code': 404, 'message': '合规报告不存在'}), 404

@app.route('/api/score-weights', methods=['GET'])
def get_score_weights():
    weights = ScoreWeight.query.all()
    if weights:
        return jsonify({'code': 200, 'data': [w.to_dict() for w in weights]})
    else:
        default_weights = app.config['SCORE_WEIGHTS']
        return jsonify({'code': 200, 'data': [
            {'weight_name': k, 'weight_value': v} for k, v in default_weights.items()
        ]})

@app.route('/api/score-weights', methods=['PUT'])
def update_score_weights():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'code': 400, 'message': '请求体必须是 JSON 对象'}), 400

    for name, value in data.items():
        weight = ScoreWeight.query.filter_by(weight_name=name).first()
        if weight:
            weight.weight_value = value
        else:
            db.session.add(ScoreWeight(weight_name=name, weight_value=value))

    db.session.commit()

    return jsonify({'code': 200, 'message': '权重更新成功', 'data': resolve_score_weights()})

@app.route('/api/languages')
def get_languages():
    languages = {
        'zh': 'Chinese',
        'en': 'English',
        'ja': 'Japanese',
        'ko': 'Korean',
        'fr': 'French',
        'de': 'German',
        'es': 'Spanish',
        'ru': 'Russian',
        'ar': 'Arabic',
        'pt': 'Portuguese'
    }
    return jsonify({'code': 200, 'data': languages})

@app.route('/api/topics')
def get_topics():
    return jsonify({'code': 200, 'data': app.config['TOPICS']})

@app.route('/api/risk-keywords')
def get_risk_keywords():
    return jsonify({'code': 200, 'data': app.config['RISK_KEYWORDS']})

@app.route('/api/hardware/status')
def get_hardware_status():
    import sounddevice as sd
    import platform
    
    status = {
        'system': platform.system(),
        'platform': platform.platform(),
        'microphones': [],
        'speakers': [],
        'camera': None
    }
    
    try:
        devices = sd.query_devices()
        for i, dev in enumerate(devices):
            if dev['max_input_channels'] > 0:
                status['microphones'].append({
                    'id': i,
                    'name': dev['name'],
                    'channels': dev['max_input_channels'],
                    'sample_rate': int(dev['default_samplerate'])
                })
            if dev['max_output_channels'] > 0:
                status['speakers'].append({
                    'id': i,
                    'name': dev['name'],
                    'channels': dev['max_output_channels']
                })
    except Exception as e:
        status['microphones'] = ['无法检测']
        status['speakers'] = ['无法检测']
    
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            fps = cap.get(cv2.CAP_PROP_FPS)
            status['camera'] = {
                'available': True,
                'resolution': f'{int(width)}x{int(height)}',
                'fps': int(fps)
            }
            cap.release()
        else:
            status['camera'] = {'available': False}
    except ImportError:
        status['camera'] = {'available': False, 'error': 'OpenCV未安装'}
    except Exception as e:
        status['camera'] = {'available': False, 'error': str(e)}
    
    return jsonify({'code': 200, 'data': status})

@app.route('/api/meetings/<int:meeting_id>/participants')
def get_meeting_participants(meeting_id):
    transcriptions = Transcription.query.filter_by(meeting_id=meeting_id).all()
    speaker_segments = [t.to_dict() for t in transcriptions]
    
    participant_count = count_participants(speaker_segments)
    distribution = analyze_participation_distribution(speaker_segments)
    
    return jsonify({
        'code': 200,
        'data': {
            'participant_count': participant_count,
            'distribution': distribution
        }
    })

@app.route('/api/meetings/test-analyze', methods=['POST'])
def test_analyze():
    """
    文本合规自测接口：直接把一段文本丢进合规检查，便于调试知识库配置。

    旧实现引用了不存在的 check_compliance、未定义的 get_default_weights，
    并且把权重字典当成知识库列表传入，必然报错，这里按真实签名重写。
    """
    from modules.compliance_checker import calculate_compliance_score, get_score_level

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'code': 400, 'message': '请求体必须是 JSON 对象'}), 400

    text = (data.get('text') or '').strip()
    if not text:
        return jsonify({'code': 400, 'message': '请提供待检查的文本'}), 400

    knowledge_items = KnowledgeBase.query.filter_by(status='active').all()
    if not knowledge_items:
        return jsonify({'code': 200, 'message': '知识库为空，请先添加合规规则', 'data': None})

    weights = resolve_score_weights()
    if isinstance(data.get('score_weights'), dict):
        weights = {**weights, **data['score_weights']}

    # 没有时间轴信息，仅校验文本层面（语义相似度/要点覆盖/风险/关键词）
    segments = [{'speaker': 'SPEAKER_00', 'text': text, 'start_time': 0, 'end_time': 0}]
    result = calculate_compliance_score(
        text, knowledge_items, score_weights=weights, transcription_segments=segments,
        meeting_title=str(data.get('title') or ''),
    )

    return jsonify({
        'code': 200,
        'data': {
            'total_score': result['total_score'],
            'score_level': get_score_level(result['total_score']),
            'components': result['components'],
            'covered_points': result.get('covered_points', []),
            'missing_points': result['missing_points'],
            'risk_keywords_found': result['risk_keywords_found'],
            'risk_time_markers': result.get('risk_time_markers', []),
            'point_time_markers': result.get('point_time_markers', []),
            'matched_keywords': result['matched_keywords'],
            'suggestions': result['suggestions'],
            'applicable': result.get('applicable', True),
            'scenario': result.get('scenario', ''),
            'scenario_label': result.get('scenario_label', ''),
        }
    })


@app.route('/api/meetings/test-summary', methods=['POST'])
def test_summary():
    """文本摘要自测接口。"""
    from modules.text_analyzer import (
        analyze_sentiment, analyze_topic, extract_meeting_insights,
        extract_keywords, generate_summary,
    )

    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({'code': 400, 'message': '请求体必须是 JSON 对象'}), 400

    text = (data.get('text') or '').strip()
    if not text:
        return jsonify({'code': 400, 'message': '请提供待分析文本'}), 400

    insights = extract_meeting_insights([{
        'speaker': 'SPEAKER_00', 'start_time': 0, 'end_time': 0, 'text': text,
    }])
    return jsonify({
        'code': 200,
        'data': {
            'summary': generate_summary(text, max_length=300, insights=insights),
            'keywords': extract_keywords(text),
            'topics': analyze_topic(text),
            'sentiment': analyze_sentiment(text),
            'action_items': insights.get('actions') or [],
            'decisions': insights.get('decisions') or [],
        }
    })


@app.route('/api/reports/meeting-summary/<int:meeting_id>')
def get_meeting_summary_report(meeting_id):
    from modules.report_generator import generate_report_html
    from modules.text_analyzer import (
        analyze_sentiment, analyze_topic, extract_meeting_insights,
        extract_keywords, generate_summary,
    )

    meeting = Meeting.query.get_or_404(meeting_id)
    transcriptions = Transcription.query.filter_by(meeting_id=meeting_id).all()
    compliance_report = ComplianceReport.query.filter_by(meeting_id=meeting_id).first()

    segments = [t.to_dict() for t in transcriptions]
    full_text = ' '.join(t.text for t in transcriptions)
    insights = extract_meeting_insights(segments)
    keywords = json.loads(meeting.keywords) if meeting.keywords else (
        extract_keywords(full_text, top_n=10) if full_text else [])
    topics = json.loads(meeting.topics) if meeting.topics else (
        analyze_topic(full_text) if full_text else [])
    summary = meeting.summary or (
        generate_summary(full_text, max_length=300, keywords=keywords, topics=topics,
                         insights=insights, segments=segments,
                         title=meeting.title or '') if full_text else '')

    meeting_data = {
        'meeting_id': meeting.id,
        'title': meeting.title,
        'date': meeting.date.isoformat(),
        'duration': meeting.duration,
        'participant_count': count_participants(segments),
        'distribution': analyze_participation_distribution(segments),
        'transcriptions': segments,
        # 优先使用分析时已落库的结果；老记录没有这些字段时再现场计算
        'keywords': keywords,
        'topics': topics,
        'summary': summary,
        'sentiment': json.loads(meeting.sentiment) if meeting.sentiment else (
            analyze_sentiment(full_text) if full_text else {}),
        'action_items': json.loads(meeting.action_items) if meeting.action_items else (
            insights.get('actions') or []),
        'decisions': json.loads(meeting.decisions) if meeting.decisions else (
            insights.get('decisions') or []),
    }

    if compliance_report:
        meeting_data['compliance'] = compliance_report.to_dict()

    html_report = generate_report_html('meeting_summary', meeting_data)
    return html_report, 200, {'Content-Type': 'text/html; charset=utf-8'}


# ---------------------------------------------------------------- 会议文档
# 会议纪要 / 会议记录概要两份文件：按日期分月存到 records/ 下，
# 这里提供查看、下载、重新生成与按日期浏览的接口。

def _meeting_documents(meeting_id, regenerate=False, distill=False):
    """取（必要时生成）某场会议的三份文档，返回给接口的字典。

    distill=True 时（重新）跑一次纪要正文归纳（大模型改写 + 规则兜底）并缓存进会议记录；
    否则直接用缓存，没有缓存时才现场归纳。
    """
    from modules import minutes_writer

    meeting = Meeting.query.get(meeting_id)
    if not meeting:
        return None

    segments = [t.to_dict() for t in
                Transcription.query.filter_by(meeting_id=meeting_id)
                .order_by(Transcription.start_time).all()]

    report = ComplianceReport.query.filter_by(meeting_id=meeting_id).first()
    compliance = None
    if report:
        raw = report.to_dict()
        compliance = {
            'total_score': raw.get('total_score', 0),
            'score_level': raw.get('score_level', ''),
            'components': raw.get('detailed_scores') or {},
            'missing_points': raw.get('missing_points') or [],
            'risk_keywords': raw.get('risk_keywords') or [],
            'risk_time_markers': raw.get('risk_time_markers') or [],
            'suggestions': raw.get('suggestions') or [],
        }

    # 纪要正文：有缓存就用缓存，没有（或要求重新归纳）就现在归纳一次
    body = meeting_store._minutes_body_of(meeting)
    if distill or not body:
        try:
            from modules.text_analyzer import distill_minutes

            full_text = ''.join(segment.get('text') or '' for segment in segments)
            body = distill_minutes(
                full_text,
                decisions=json.loads(meeting.decisions) if meeting.decisions else [],
                actions=json.loads(meeting.action_items) if meeting.action_items else [],
                keywords=json.loads(meeting.keywords) if meeting.keywords else [],
                use_model=distill or None, segments=segments,
            )
            if body:
                meeting.minutes_body = json.dumps(body, ensure_ascii=False)
                db.session.commit()
        except Exception as exc:
            print(f'[文档] 纪要正文归纳失败，改用按发言人列要点: {exc}')

    described = minutes_writer.describe_documents(meeting)
    missing = [item for item in described['files'] if not item['exists']]
    if regenerate or missing or not meeting.documents_dir:
        stored = minutes_writer.write_documents(meeting, segments, compliance=compliance, body=body)
        meeting.documents_dir = stored['directory']
        db.session.commit()
        described = minutes_writer.describe_documents(meeting)

    contents = {}
    for item in described['files']:
        if item['exists']:
            try:
                with open(item['path'], encoding='utf-8-sig') as handle:
                    contents[item['kind']] = handle.read()
            except OSError as exc:
                print(f'[文档] 读取失败 {item["path"]}: {exc}')

    from modules import document_export

    return {
        'code': 200,
        'data': {
            'meeting_id': meeting.id,
            'title': meeting.title,
            'directory': described['directory'],
            'files': described['files'],
            'contents': contents,
            'formats': [{'format': key, 'label': label, 'extension': ext}
                        for key, label, ext in document_export.EXPORT_FORMATS],
        },
    }


@app.route('/api/meetings/<int:meeting_id>/documents', methods=['GET'])
def get_meeting_documents(meeting_id):
    """查看会议文档（文件不存在时自动补生成）。"""
    result = _meeting_documents(meeting_id)
    if result is None:
        return jsonify({'code': 404, 'message': '会议不存在'}), 404
    if result.get('code') != 200:
        return jsonify(result), result.get('code', 500)
    return jsonify(result)


@app.route('/api/meetings/<int:meeting_id>/documents', methods=['POST'])
def regenerate_meeting_documents(meeting_id):
    """重新生成会议文档（纪要/概要内容会随最新分析结果刷新）。

    请求体可选 {"distill": true}：连纪要正文一起重新归纳（跑一次大模型改写）。
    """
    payload = request.get_json(silent=True) or {}
    distill = bool(payload.get('distill')) if isinstance(payload, dict) else False
    result = _meeting_documents(meeting_id, regenerate=True, distill=distill)
    if result is None:
        return jsonify({'code': 404, 'message': '会议不存在'}), 404
    if result.get('code') != 200:
        return jsonify(result), result.get('code', 500)
    return jsonify(result)


@app.route('/api/meetings/<int:meeting_id>/documents/<kind>')
def download_meeting_document(meeting_id, kind):
    """
    下载指定文档。

    kind: minutes=会议纪要 / summary=会议记录概要 / transcript=记录全文
    format: md（默认）/ txt / docx / pdf —— 由 modules/document_export 现场转换，
    转换结果与 .md 同目录同名，便于在资源管理器里直接找到。
    """
    from modules import document_export, minutes_writer

    meeting = Meeting.query.get_or_404(meeting_id)
    name = dict(minutes_writer.DOCUMENT_KINDS).get(kind)
    if not name:
        return jsonify({'code': 400,
                        'message': 'kind 只能是 minutes / summary / transcript'}), 400

    fmt = (request.args.get('format') or 'md').lower().lstrip('.')
    if fmt not in document_export.FORMAT_EXTENSIONS:
        return jsonify({'code': 400, 'message': f'不支持的格式: {fmt}'}), 400

    result = _meeting_documents(meeting_id)
    if result is None:
        return jsonify({'code': 404, 'message': '会议不存在'}), 404
    if result.get('code') != 200:
        return jsonify(result), result.get('code', 500)

    described = minutes_writer.describe_documents(meeting)
    path = os.path.join(described['directory'], name)
    if not os.path.exists(path):
        return jsonify({'code': 404, 'message': '文档不存在'}), 404

    try:
        export_path = document_export.export_document(path, fmt, title=meeting.title)
    except Exception as exc:
        print(f'[文档] 导出 {fmt} 失败: {exc}')
        return jsonify({'code': 500, 'message': f'导出 {fmt} 失败: {exc}'}), 500

    mimetypes = {
        'md': 'text/markdown',
        'txt': 'text/plain',
        'docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        'pdf': 'application/pdf',
    }
    download_name = f'{meeting.title}_{os.path.splitext(name)[0]}.{document_export.FORMAT_EXTENSIONS[fmt]}'
    return send_file(export_path, as_attachment=True, download_name=download_name,
                     mimetype=mimetypes.get(fmt, 'application/octet-stream'))


@app.route('/api/meetings/<int:meeting_id>/documents/reveal', methods=['POST'])
def reveal_meeting_documents(meeting_id):
    """
    在文件资源管理器里打开该会议的文档目录（本机使用）。

    返回目录路径；Windows 上顺带打开资源管理器窗口，其它系统只返回路径。
    """
    from modules import minutes_writer

    meeting = Meeting.query.get_or_404(meeting_id)
    result = _meeting_documents(meeting_id)
    if result is None:
        return jsonify({'code': 404, 'message': '会议不存在'}), 404
    if result.get('code') != 200:
        return jsonify(result), result.get('code', 500)

    directory = result['data']['directory']
    opened = False
    if os.name == 'nt' and os.path.isdir(directory):
        try:
            subprocess.Popen(['explorer', os.path.normpath(directory)])
            opened = True
        except Exception as exc:
            print(f'[文档] 打开目录失败: {exc}')
    return jsonify({'code': 200, 'message': '已打开所在文件夹' if opened else '目录路径已返回',
                    'data': {'directory': directory, 'opened': opened}})


@app.route('/api/documents')
def list_meeting_documents():
    """
    按日期列出所有会议文档，方便查阅。

    返回 {months: [{'month': '2026-10', 'meetings': [...]}, ...]}，
    每个会议带两份文件的路径与是否存在；默认对缺失的文档按需补生成
    （include_missing=1 时关闭补生成，只看现状）。
    """
    from modules import minutes_writer

    include_missing = request.args.get('include_missing') not in ('1', 'true', 'yes')
    meetings = Meeting.query.order_by(Meeting.date.desc()).all()

    grouped = {}
    for meeting in meetings:
        segments = [t.to_dict() for t in
                    Transcription.query.filter_by(meeting_id=meeting.id)
                    .order_by(Transcription.start_time).all()]
        described = minutes_writer.describe_documents(meeting)
        if include_missing and any(not item['exists'] for item in described['files']):
            try:
                report = ComplianceReport.query.filter_by(meeting_id=meeting.id).first()
                compliance = None
                if report:
                    raw = report.to_dict()
                    compliance = {
                        'total_score': raw.get('total_score', 0),
                        'score_level': raw.get('score_level', ''),
                        'components': raw.get('detailed_scores') or {},
                        'missing_points': raw.get('missing_points') or [],
                        'risk_keywords': raw.get('risk_keywords') or [],
                        'risk_time_markers': raw.get('risk_time_markers') or [],
                        'suggestions': raw.get('suggestions') or [],
                    }
                stored = minutes_writer.write_documents(meeting, segments, compliance=compliance)
                meeting.documents_dir = stored['directory']
                db.session.commit()
                described = minutes_writer.describe_documents(meeting)
            except Exception as exc:
                print(f'[文档] 补生成会议 {meeting.id} 文档失败: {exc}')

        moment = meeting.date or meeting.created_at
        month = moment.strftime('%Y-%m') if moment else '未知'
        grouped.setdefault(month, []).append({
            'meeting_id': meeting.id,
            'title': meeting.title,
            'date': moment.strftime('%Y-%m-%d %H:%M') if moment else '',
            'duration': int(meeting.duration or 0),
            'score': float(meeting.total_score) if meeting.total_score is not None else None,
            'directory': described['directory'],
            'documents': described['files'],
        })

    months = [{'month': month, 'meetings': items}
              for month, items in sorted(grouped.items(), reverse=True)]
    total = sum(len(item['meetings']) for item in months)
    return jsonify({'code': 200, 'data': {'months': months, 'total': total,
                                          'root': minutes_writer.DEFAULT_ROOT}})

@app.route('/api/reports/compliance-trend')
def get_compliance_trend_report():
    from modules.report_generator import generate_compliance_trend_report, generate_report_html

    meetings = Meeting.query.filter_by(status='finished').order_by(Meeting.date).all()
    if not meetings:
        return jsonify({'code': 404, 'message': '暂无会议数据'}), 404

    meetings_data = []
    for meeting in meetings:
        item = meeting.to_dict()
        report = ComplianceReport.query.filter_by(meeting_id=meeting.id).first()
        # 报告生成器按字段名读取，这里统一传字典，避免混用 ORM 对象
        item['compliance_report'] = report.to_dict() if report else None
        meetings_data.append(item)

    report = generate_compliance_trend_report(meetings_data)
    if not report:
        return jsonify({'code': 404, 'message': '暂无会议数据'}), 404

    html_report = generate_report_html('compliance_trend', report)
    return html_report, 200, {'Content-Type': 'text/html; charset=utf-8'}

@app.route('/api/reports/periodic')
def get_periodic_report():
    """日报/周报/月报：按 day/week/month 汇总合规评分走势、风险与遗漏要点。"""
    from modules.report_generator import generate_periodic_report, generate_report_html

    period = request.args.get('period', 'week')
    if period not in ('day', 'week', 'month'):
        return jsonify({'code': 400, 'message': 'period 仅支持 day/week/month'}), 400

    meetings = Meeting.query.filter_by(status='finished').order_by(Meeting.date).all()
    if not meetings:
        return jsonify({'code': 404, 'message': '暂无会议数据'}), 404

    meetings_data = []
    for meeting in meetings:
        item = meeting.to_dict()
        report = ComplianceReport.query.filter_by(meeting_id=meeting.id).first()
        item['compliance_report'] = report.to_dict() if report else None
        # 周期报表需要按场统计发言人数
        item['transcriptions'] = [t.to_dict() for t in meeting.transcriptions]
        meetings_data.append(item)

    report = generate_periodic_report(meetings_data, period)
    if not report:
        return jsonify({'code': 404, 'message': '暂无会议数据'}), 404

    html_report = generate_report_html('periodic', report)
    # 数据库后端 v2：周期报表落库存档（同一周期再次生成则覆盖）
    try:
        stats = dict(report.get('statistics') or {})
        stats['time_range'] = report.get('time_range')
        rows = report.get('period_data') or []
        if len(rows) == 1:
            label = rows[0].get('label') or ''
        else:
            time_range = report.get('time_range') or {}
            label = f"{time_range.get('start', '')}~{time_range.get('end', '')}"
        title = f"{report.get('period_label', '')} {label}".strip()
        try:
            user = _auth_current_user()
            created_by = user.username if user is not None else ''
        except Exception:
            created_by = ''
        db_sync.archive_periodic_report(period, label, title, stats, html_report,
                                        created_by=created_by)
    except Exception as exc:
        print(f'[数据库] 周期报表存档失败（不影响返回）: {exc}')
    return html_report, 200, {'Content-Type': 'text/html; charset=utf-8'}

@app.route('/api/meeting-status')
def get_meeting_status_detection():
    import sounddevice as sd
    import numpy as np

    try:
        duration = 5
        fs = 16000

        audio_data = sd.rec(int(duration * fs), samplerate=fs, channels=1)
        sd.wait()

        # 安全检查：确保数据有效
        if audio_data is None or len(audio_data) == 0:
            return jsonify({
                'code': 200,
                'data': {
                    'audio_level': 0.0,
                    'audio_level_db': -100.0,
                    'is_speech_detected': False,
                    'suggested_action': 'monitoring'
                }
            })

        # 计算 RMS，处理异常值
        squared = np.square(audio_data.astype(np.float64))
        mean_sq = np.mean(squared)

        # 防止除零和无效值
        if not np.isfinite(mean_sq) or mean_sq <= 0:
            rms = 0.0
            db = -100.0
        else:
            rms = float(np.sqrt(mean_sq))
            # 转换为分贝
            db = 20.0 * np.log10(rms + 1e-10)

        # 再次检查是否为有效数值
        if not np.isfinite(rms):
            rms = 0.0
        if not np.isfinite(db):
            db = -100.0

        is_speech = rms > 0.03

        return jsonify({
            'code': 200,
            'data': {
                'audio_level': round(rms, 6),
                'audio_level_db': round(float(db), 2),
                'is_speech_detected': bool(is_speech),
                'suggested_action': 'start_recording' if is_speech else 'monitoring'
            }
        })
    except Exception as e:
        return jsonify({'code': 500, 'message': f'检测失败: {str(e)}'}), 500

@app.route('/api/v1/transcribe', methods=['POST'])
def api_transcribe():
    """
    语音转写API接口
    供第三方软件调用，上传音频文件进行转写和分析
    
    请求方式: POST
    Content-Type: multipart/form-data 或 application/json
    
    参数:
        audio (file): 音频文件，支持 mp3, wav, m4a 格式
        audio_base64 (string): Base64编码的音频数据（二选一）
        language (string): 语言，默认 'zh'（中文）
        enable_compliance (boolean): 是否进行合规检查，默认 true
        enable_diarization (boolean): 是否进行说话人分离，默认 false
    
    返回:
        {
            "code": 200,
            "message": "成功",
            "data": {
                "text": "转写文本内容",
                "segments": [...],
                "keywords": [...],
                "topics": [...],
                "summary": "会议摘要",
                "sentiment": {...},
                "compliance_report": {...},
                "speaker_segments": [...]
            }
        }
    """
    audio_path = None
    processed_path = None
    try:
        import base64
        import binascii
        from modules.analysis_pipeline import analyze_audio

        json_body = request.get_json(silent=True) if request.is_json else {}
        if not isinstance(json_body, dict):
            json_body = {}
        audio_file = request.files.get('audio')
        audio_base64 = request.form.get('audio_base64') or json_body.get('audio_base64')
        
        if not audio_file and not audio_base64:
            return jsonify({
                'code': 400,
                'message': '请提供音频文件或Base64编码的音频数据'
            }), 400
        
        upload_folder = app.config.get('UPLOAD_FOLDER', 'uploads')
        os.makedirs(upload_folder, exist_ok=True)
        
        file_id = str(uuid.uuid4())
        
        if audio_file:
            filename = audio_file.filename or ''
            if not allowed_file(filename):
                return jsonify({
                    'code': 400,
                    'message': f'不支持的音频格式，支持：{", ".join(sorted(app.config["ALLOWED_EXTENSIONS"]))}',
                }), 400
            ext = filename.rsplit('.', 1)[1].lower()
            audio_path = os.path.join(upload_folder, f'{file_id}.{ext}')
            audio_file.save(audio_path)
        else:
            if not isinstance(audio_base64, str):
                return jsonify({'code': 400, 'message': 'audio_base64 必须是字符串'}), 400
            encoded_audio = audio_base64.split(',', 1)[-1] if audio_base64.startswith('data:') else audio_base64
            audio_bytes = base64.b64decode(encoded_audio, validate=True)
            audio_path = os.path.join(upload_folder, f'{file_id}.wav')
            with open(audio_path, 'wb') as f:
                f.write(audio_bytes)

        if os.path.getsize(audio_path) < 1024:
            return jsonify({'code': 400, 'message': '音频文件太小或为空'}), 400
        
        language = request.form.get('language') or json_body.get('language') or 'zh'
        supported_languages = {'zh', 'en', 'ja', 'ko', 'fr', 'de', 'es', 'ru', 'ar', 'pt'}
        if language not in supported_languages:
            return jsonify({'code': 400, 'message': f'不支持的语言代码：{language}'}), 400
        enable_compliance = parse_bool(
            request.form.get('enable_compliance') if not request.is_json else json_body.get('enable_compliance'),
            default=True,
        )
        enable_diarization = parse_bool(
            request.form.get('enable_diarization') if not request.is_json else json_body.get('enable_diarization'),
            default=False,
        )
        
        knowledge_items = []
        score_weights = None
        if enable_compliance:
            knowledge_items = KnowledgeBase.query.filter_by(status='active').all()
            db_weights = ScoreWeight.query.all()
            if db_weights:
                score_weights = {w.weight_name: w.weight_value for w in db_weights}
            else:
                score_weights = app.config.get('SCORE_WEIGHTS')
        
        def progress_callback(percent, message):
            print(f'[API转写] {percent}% - {message}')
        
        title = str(json_body.get('title') or request.form.get('title') or '').strip()[:200]
        result = analyze_audio(
            audio_path,
            language=language,
            knowledge_items=knowledge_items,
            score_weights=score_weights,
            progress_callback=progress_callback,
            enable_diarization=enable_diarization,
            meeting_title=title,
        )
        
        if result:
            return jsonify({
                'code': 200,
                'message': '成功',
                'data': result
            })
        else:
            return jsonify({
                'code': 500,
                'message': '转写分析失败'
            }), 500
            
    except (binascii.Error, ValueError):
        return jsonify({'code': 400, 'message': 'audio_base64 不是有效的 Base64 数据'}), 400
    except Exception as e:
        print(f'API转写错误: {e}')
        import traceback
        traceback.print_exc()
        return jsonify({
            'code': 500,
            'message': '转写失败，请查看服务器日志'
        }), 500
    finally:
        cleanup_paths = {audio_path, processed_path}
        if audio_path:
            cleanup_paths.add(audio_path.rsplit('.', 1)[0] + '_processed.wav')
        for path in cleanup_paths:
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError as cleanup_error:
                    app.logger.warning('无法清理临时音频 %s: %s', path, cleanup_error)


@app.route('/api/v1/health', methods=['GET'])
def api_health():
    """
    健康检查接口
    """
    return jsonify({
        'code': 200,
        'message': '服务正常运行',
        'data': {
            'timestamp': datetime.now().isoformat(),
            'version': '1.0.0'
        }
    })


with app.app_context():
    # 确保数据目录与上传目录存在
    for folder in (app.config.get('DATA_FOLDER'), app.config.get('UPLOAD_FOLDER')):
        if folder and not os.path.exists(folder):
            os.makedirs(folder, exist_ok=True)

    db.create_all()
    # 老数据库不会因 create_all 获得新列，这里补齐（幂等）
    try:
        migrations.run_migrations()
    except Exception as exc:
        print(f'[数据库] 迁移失败（回退到旧版补列）: {exc}')
        meeting_store.ensure_schema()

    # 数据库后端 v2：读取持久化的运行参数（并发上限默认值仍来自环境变量）
    try:
        import config as _config_module

        saved_concurrent = db.session.get(SystemSetting, 'analysis_max_concurrent')
        if saved_concurrent is not None and saved_concurrent.value not in (None, ''):
            concurrent = max(1, min(16, int(saved_concurrent.value)))
            app.config['ANALYSIS_MAX_CONCURRENT'] = concurrent
            analysis_queue.configure(concurrent)
        saved_retention = db.session.get(SystemSetting, 'data_retention_days')
        if saved_retention is not None and saved_retention.value not in (None, ''):
            app.config['DATA_RETENTION_DAYS'] = max(0, int(saved_retention.value))
            _config_module.DATA_RETENTION_DAYS = app.config['DATA_RETENTION_DAYS']
    except Exception as exc:
        print(f'[设置] 读取持久化设置失败（使用默认值）: {exc}')

    if not ScoreWeight.query.first():
        for name, value in app.config['SCORE_WEIGHTS'].items():
            db.session.add(ScoreWeight(weight_name=name, weight_value=value))
        db.session.commit()

    # 初始化示例知识库（仅在知识库为空时）
    if not KnowledgeBase.query.first():
        db.session.add(KnowledgeBase(
            title='公司会议规范',
            content='所有公司会议必须遵循公司的价值观，尊重每一位参会者的意见，保持积极的工作态度。',
            item_type='policy',
            keywords=json.dumps(['规范', '价值观', '尊重'], ensure_ascii=False),
            required_points=json.dumps([], ensure_ascii=False),
        ))
        db.session.add(KnowledgeBase(
            title='风险词汇表',
            content='会议中应避免使用的负面或消极词汇。',
            item_type='risk_keywords',
            keywords=json.dumps(list(app.config['RISK_KEYWORDS']), ensure_ascii=False),
            required_points=json.dumps([], ensure_ascii=False),
        ))
        db.session.add(KnowledgeBase(
            title='项目例会要点',
            content='项目例会必须包含的要点内容。',
            item_type='key_points',
            keywords=json.dumps(['进度', '问题', '计划', '目标'], ensure_ascii=False),
            required_points=json.dumps(
                ['进度汇报', '问题讨论', '下周计划', '风险说明'], ensure_ascii=False),
        ))
        db.session.commit()

    # 补充金融合规知识库模板（如果不存在）
    if not KnowledgeBase.query.filter_by(title='理财产品销售合规管理办法').first():
        db.session.add(KnowledgeBase(
            title='理财产品销售合规管理办法',
            content=('理财产品销售必须遵守合规要求，包括投资者适当性管理、风险测评、风险告知、'
                     '禁止误导性宣传等。销售人员必须持证上岗，销售过程需录音录像。'),
            item_type='policy',
            keywords=json.dumps(
                ['风险', '销售', '投资者', '必须', '理财', '产品', '合规',
                 '客户', '告知', '测评', '适当性'], ensure_ascii=False),
            required_points=json.dumps([], ensure_ascii=False),
        ))
        db.session.add(KnowledgeBase(
            title='金融销售风险关键词',
            content='金融销售中禁止使用的风险词汇。',
            item_type='risk_keywords',
            keywords=json.dumps(
                ['保本保收益', '零风险', '稳赚不赔', '绝对安全', '保证收益',
                 '高收益无风险', '只赚不赔', '无风险'], ensure_ascii=False),
            required_points=json.dumps([], ensure_ascii=False),
        ))
        db.session.add(KnowledgeBase(
            title='理财销售必传要点',
            content='理财产品销售必须覆盖的合规要点。',
            item_type='key_points',
            keywords=json.dumps(
                ['风险测评', '适当性', '风险告知', '录音录像', '持证上岗',
                 '风险等级', '承受能力', '书面确认', '风险揭示', '合规销售'], ensure_ascii=False),
            required_points=json.dumps(
                ['投资者风险测评', '风险等级匹配', '风险告知义务', '销售过程录音录像',
                 '销售人员持证上岗', '书面确认风险揭示书'], ensure_ascii=False),
        ))
        db.session.commit()

if app.config.get('MAX_CONTENT_LENGTH') is None:
    app.config['MAX_CONTENT_LENGTH'] = 256 * 1024 * 1024

@app.after_request
def add_security_headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'SAMEORIGIN'
    response.headers['Referrer-Policy'] = 'no-referrer'
    response.headers['Access-Control-Expose-Headers'] = 'Content-Disposition'
    return response

@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({
        'code': 413,
        'message': f'上传文件过大，最大允许 {int(app.config.get("MAX_CONTENT_LENGTH", 0) / 1024 / 1024)}MB'
    }), 413


def preload_models_async():
    """
    在后台线程预加载模型。

    模型加载需要十几秒到几十秒，旧实现放在 socketio.run 之前同步执行，
    期间端口还没监听、页面打不开，看起来像启动失败。改为后台预热，
    服务立刻可用，健康检查接口会实时反映模型就绪状态。

    预热的是**每条分析都要用的那几套**：识别管线（paraformer + 标点 + VAD）
    与句向量模型。旧实现只取了引擎对象，识别管线仍然在首次分析时才真正加载，
    用户第一次上传要比后面多等 15~20 秒。
    摘要大模型（Qwen2.5）不在这里预热：它占约 6GB 内存，实测加载只要几秒，
    常驻反而会把 16GB 的机器逼进内存压缩、拖慢识别。
    """
    if not app.config.get('PRELOAD_MODELS', True):
        print('[信息] 跳过模型预加载（PRELOAD_MODELS=false）')
        return

    def _worker():
        started = time.time()
        try:
            init_asr_models()
        except Exception as exc:
            print(f'[警告] 预加载语音识别模型失败: {exc}，将在首次请求时重试')

        try:
            from modules import model_registry

            model_registry.get_sentence_transformer('zh')
        except Exception as exc:
            print(f'[警告] 预加载句向量模型失败: {exc}，将在首次请求时重试')

        print(f'[启动] 模型预加载完成（耗时 {time.time() - started:.1f}s）')

    threading.Thread(target=_worker, daemon=True).start()


def main():
    """启动服务：后台预热模型 → 立即监听配置的地址与端口。"""
    host = app.config.get('HOST', '0.0.0.0')
    port = int(app.config.get('PORT', 5001))
    ssl_context = None
    if app.config.get('SSL_CERT_FILE') and app.config.get('SSL_KEY_FILE'):
        ssl_context = (app.config['SSL_CERT_FILE'], app.config['SSL_KEY_FILE'])

    display_host = '127.0.0.1' if host in ('0.0.0.0', '::') else host
    scheme = 'https' if ssl_context else 'http'
    print(f'\n服务已启动，请在浏览器打开: {scheme}://{display_host}:{port}\n')

    # 上次异常退出时遗留的「处理中」会议不会自己恢复：启动时标成失败并允许重跑
    try:
        from modules import startup_recovery

        startup_recovery.recover_interrupted_meetings(app)
    except Exception as exc:
        print(f'[启动恢复] 执行失败（不影响服务启动）: {exc}')

    # 数据库后端 v2：按系统设置里的保存周期定期自动清理（默认关闭）
    try:
        from modules import data_retention

        def _retention_loop():
            time.sleep(30)
            while True:
                try:
                    with app.app_context():
                        days = int(app.config.get('DATA_RETENTION_DAYS', 0) or 0)
                        if days > 0:
                            summary = data_retention.prune_meetings(days=days, dry_run=False)
                            if summary.get('removed'):
                                print(f"[保留期] 已清理 {summary['removed']} 场超期会议"
                                      f"（{days} 天）")
                except Exception as exc:
                    print(f'[保留期] 自动清理失败: {exc}')
                time.sleep(6 * 3600)

        threading.Thread(target=_retention_loop, daemon=True, name='retention-cleanup').start()
    except Exception as exc:
        print(f'[保留期] 启动自动清理线程失败: {exc}')

    preload_models_async()

    socketio.run(
        app,
        host=host,
        port=port,
        debug=False,
        allow_unsafe_werkzeug=True,
        ssl_context=ssl_context,
    )


if __name__ == '__main__':
    main()
