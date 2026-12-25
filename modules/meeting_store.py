"""
会议数据持久化 + 轻量表结构自愈。

原先保存会议记录的逻辑塞在 modules/realtime_transcriber.py 里（那是已被
FunASR 取代的旧 Whisper 实时模块），既难复用也不好定位问题，这里独立出来。

另外：SQLite 下 `db.create_all()` 只建新表，不会给已有表补新列。为了让老库
（data/meeting_analysis.db）也能直接升级，这里做一次幂等的列检查与补列。
"""
import json
import os
import threading

from database import db
from models import ComplianceReport, Meeting, Transcription

# 正在后台做「大模型摘要优化」的会议 id：/api/meetings/<id> 据此告诉前端
# 「摘要稍后会自动更新」（未完成时前端会轮询并自动替换摘要文本）
_pending_summary_ids = set()
_pending_summary_lock = threading.Lock()


def is_summary_pending(meeting_id):
    """该会议的摘要是否仍在后台用大模型优化。"""
    try:
        key = int(meeting_id)
    except (TypeError, ValueError):
        return False
    with _pending_summary_lock:
        return key in _pending_summary_ids

# 记录需要保证存在的列：(列名, SQLite 类型)
_MEETING_COLUMNS = [
    ('action_items', 'TEXT'),
    ('decisions', 'TEXT'),
    ('audio_quality', 'TEXT'),
    # 会议文档（会议纪要 / 会议记录概要 / 会议记录全文）落盘目录
    ('documents_dir', 'TEXT'),
    # 会议纪要的公文要素
    ('location', 'TEXT'),
    ('host', 'TEXT'),
    ('recorder', 'TEXT'),
    # 归纳好的纪要正文（JSON 列表）
    ('minutes_body', 'TEXT'),
    # 长会议分章要点的模型改写结果（JSON）
    ('minutes_outline', 'TEXT'),
    # 人工给说话人起的名字（JSON 对象）
    ('speaker_names', 'TEXT'),
    # 人工确认纪要要点的时间
    ('minutes_confirmed_at', 'DATETIME'),
]


def ensure_schema():
    """
    补齐老数据库缺失的列（幂等，重复调用无副作用）。

    create_all 不会修改已存在的表，所以新增字段必须显式 ALTER TABLE。
    """
    try:
        from sqlalchemy import inspect, text

        inspector = inspect(db.engine)
        if 'meeting' not in inspector.get_table_names():
            return
        existing = {column['name'] for column in inspector.get_columns('meeting')}

        for name, column_type in _MEETING_COLUMNS:
            if name in existing:
                continue
            db.session.execute(text(f'ALTER TABLE meeting ADD COLUMN {name} {column_type}'))
            print(f'[数据库] 已补充字段 meeting.{name}')
        db.session.commit()
    except Exception as exc:
        db.session.rollback()
        print(f'[数据库] 结构检查失败（不影响运行）: {exc}')


def _as_json(value):
    """把 list/dict/None 安全地序列化为 JSON 文本。"""
    if value is None:
        return None
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps(str(value), ensure_ascii=False)


def save_meeting(
    *,
    title,
    transcriptions,
    summary='',
    keywords=None,
    topics=None,
    sentiment=None,
    action_items=None,
    decisions=None,
    compliance=None,
    audio_quality=None,
    audio_path=None,
    duration=0,
    language='zh',
    status='finished',
    documents_root=None,
    minutes_body=None,
):
    """
    保存一场会议（会议主体 + 转写分句 + 合规报告 + 会议文档）。

    参数：
        transcriptions: [{'speaker','text','start_time','end_time','confidence'}, ...]
        compliance:    合规结果字典（含 total_score/score_level/components 等）
        audio_quality: 音频质量报告字典（降噪量 / 处理前信噪比）

    同时会写出两份会议文档（会议纪要 / 会议记录概要），按日期分类存到
    records/ 下，并把目录记进 meeting.documents_dir；文档写失败不影响入库。

    返回新建会议的 id；失败返回 None。
    """
    try:
        meeting = Meeting(
            title=(title or '未命名会议').strip() or '未命名会议',
            duration=int(duration or 0),
            status=status,
            audio_path=audio_path,
            summary=summary or '',
            keywords=_as_json(keywords or []),
            topics=_as_json(topics or []),
            sentiment=_as_json(sentiment or {}),
            action_items=_as_json(action_items or []),
            decisions=_as_json(decisions or []),
            audio_quality=_as_json(audio_quality) if audio_quality else None,
            minutes_body=_as_json(minutes_body) if minutes_body else None,
        )
        db.session.add(meeting)
        db.session.commit()

        for segment in transcriptions or []:
            db.session.add(Transcription(
                meeting_id=meeting.id,
                speaker=segment.get('speaker') or 'SPEAKER_00',
                text=segment.get('text', ''),
                start_time=float(segment.get('start_time', segment.get('start', 0)) or 0),
                end_time=float(segment.get('end_time', segment.get('end', 0)) or 0),
                confidence=float(segment.get('confidence', 0) or 0),
                language=language,
            ))
        db.session.commit()

        if compliance:
            _raw_score = compliance.get('total_score')
            _score = float(_raw_score) if _raw_score is not None else None
            report = ComplianceReport(
                meeting_id=meeting.id,
                total_score=_score,
                score_level=compliance.get('score_level', ''),
                detailed_scores=_as_json(compliance.get('components', {})),
                missing_points=_as_json(compliance.get('missing_points', [])),
                risk_keywords=_as_json(compliance.get('risk_keywords_found', [])),
                risk_time_markers=_as_json(compliance.get('risk_time_markers', [])),
                point_time_markers=_as_json(compliance.get('point_time_markers', [])),
                matched_keywords=_as_json(compliance.get('matched_keywords', [])),
                suggestions=_as_json(compliance.get('suggestions', [])),
            )
            db.session.add(report)
            meeting.total_score = _score
            meeting.score_level = compliance.get('score_level', '')
            db.session.commit()

        # 会议文档（会议纪要 / 会议记录概要 / 会议记录全文）：失败只记日志，不影响会议入库
        try:
            from modules import minutes_writer

            stored = minutes_writer.write_documents(
                meeting,
                [segment.to_dict() for segment in meeting.transcriptions],
                compliance=_compliance_payload(compliance),
                root=documents_root,
                body=_minutes_body_of(meeting),
            )
            meeting.documents_dir = stored['directory']
            db.session.commit()
            # 纪要正文的大模型改写放后台：先把可用纪要给用户，几十秒后自动刷新
            minutes_writer.schedule_refinement(meeting.id)
        except Exception as exc:
            print(f'[文档] 生成会议文档失败（不影响入库）: {exc}')
            db.session.rollback()

        return meeting.id

    except Exception as exc:
        db.session.rollback()
        print(f'[数据库] 保存会议失败: {exc}')
        import traceback
        traceback.print_exc()
        return None


def _minutes_body_of(meeting):
    """取会议记录里缓存的纪要正文条目（JSON 字符串 → 列表）。"""
    raw = getattr(meeting, 'minutes_body', None)
    if not raw:
        return None
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return None
    if isinstance(parsed, list):
        return [str(item) for item in parsed if str(item).strip()] or None
    return None


def _compliance_payload(compliance):
    """把分析结果里的合规字典转成文档需要的形状（键名统一）。"""
    if not compliance:
        return None
    payload = {
        'total_score': compliance.get('total_score'),
        'score_level': compliance.get('score_level', ''),
        'components': compliance.get('components') or compliance.get('detailed_scores') or {},
        'missing_points': compliance.get('missing_points') or [],
        'risk_keywords': compliance.get('risk_keywords_found') or compliance.get('risk_keywords') or [],
        'risk_time_markers': compliance.get('risk_time_markers') or [],
        'suggestions': compliance.get('suggestions') or [],
    }
    for key in ('applicable', 'scenario', 'scenario_label'):
        if compliance.get(key) is not None:
            payload[key] = compliance.get(key)
    return payload


def delete_meeting_files(meeting):
    """删除会议关联的音频文件（原始 + 预处理产物），忽略不存在的情况。"""
    if not meeting or not meeting.audio_path:
        return
    candidates = {meeting.audio_path}
    # 预处理产物命名规则：<原名去扩展名>_processed.wav
    base = os.path.splitext(meeting.audio_path)[0]
    candidates.add(base + '_processed.wav')
    if base.endswith('_original'):
        candidates.add(base[: -len('_original')] + '_processed.wav')

    for path in candidates:
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError as exc:
                print(f'[清理] 无法删除 {path}: {exc}')


def _json_value(raw, default):
    """把数据库里的 JSON 文本安全解析为 Python 对象，失败返回默认值。"""
    if raw is None:
        return default
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return default
    return parsed if parsed is not None else default


def schedule_summary_refinement(meeting_id):
    """
    会议入库后，后台用大模型重写摘要。

    实时会议停止后为了让用户尽快看到结果，摘要先给抽取式快速版（见
    analysis_pipeline.analyze_audio(defer_summary=True)）；大模型版本
    （本机 CPU 约 1~2 分钟）在这个后台线程里生成，成功后更新 meeting.summary
    并重写会议文档。失败则保留抽取式摘要，不影响已有数据。
    """
    def _run():
        try:
            from app import app as flask_app
            from database import db as _db
            from models import ComplianceReport as _Report
            from models import Meeting as _Meeting
            from models import Transcription as _Transcription
        except Exception as exc:
            print(f'[摘要] 后台优化不可用（无法导入应用上下文）: {exc}')
            return

        try:
            with flask_app.app_context():
                meeting = _Meeting.query.get(meeting_id)
                if not meeting:
                    return
                segments = [t.to_dict() for t in
                            _Transcription.query.filter_by(meeting_id=meeting_id)
                            .order_by(_Transcription.start_time).all()]
                if not segments:
                    return
                full_text = ''.join(segment.get('text') or '' for segment in segments)
                if not full_text.strip():
                    return

                from modules.text_analyzer import extract_meeting_insights, generate_summary

                keywords = _json_value(getattr(meeting, 'keywords', None), [])
                topics = _json_value(getattr(meeting, 'topics', None), [])
                try:
                    insights = extract_meeting_insights(segments, keywords=keywords)
                except Exception:
                    insights = None
                summary = generate_summary(
                    full_text,
                    max_length=300,
                    keywords=keywords or None,
                    topics=topics or None,
                    insights=insights,
                    segments=segments,
                    title=getattr(meeting, 'title', '') or '',
                )
                if not summary or not summary.strip():
                    print(f'[摘要] 会议 {meeting_id} 后台摘要无结果，保留抽取式摘要')
                    return
                meeting.summary = summary.strip()
                _db.session.commit()
                try:
                    # 摘要生成期间纪要改写线程可能已落库新的分章要点：过期重读，
                    # 刷新文档时用库里最新的 minutes_outline 等字段。
                    _db.session.expire(meeting)
                except Exception:
                    pass

                # 摘要变了：刷新会议文档（会议纪要 / 会议记录概要等）
                try:
                    from modules import minutes_writer

                    report = _Report.query.filter_by(meeting_id=meeting_id).first()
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
                    stored = minutes_writer.write_documents(
                        meeting,
                        segments,
                        compliance=compliance,
                        body=_minutes_body_of(meeting),
                    )
                    meeting.documents_dir = stored['directory']
                    _db.session.commit()
                    print(f'[摘要] 会议 {meeting_id} 后台摘要已优化并刷新文档')
                except Exception as exc:
                    _db.session.rollback()
                    print(f'[摘要] 会议 {meeting_id} 刷新文档失败（摘要已更新）: {exc}')
        except Exception as exc:
            print(f'[摘要] 会议 {meeting_id} 后台摘要优化失败: {exc}')
            import traceback

            traceback.print_exc()

    def _worker():
        try:
            _run()
        finally:
            with _pending_summary_lock:
                _pending_summary_ids.discard(int(meeting_id))

    try:
        with _pending_summary_lock:
            _pending_summary_ids.add(int(meeting_id))
        threading.Thread(target=_worker, daemon=True).start()
        return True
    except Exception as exc:
        with _pending_summary_lock:
            _pending_summary_ids.discard(int(meeting_id))
        print(f'[摘要] 无法启动后台优化线程: {exc}')
        return False
