"""
音频分析流水线。

把「识别 → 说话人分离 → 文本分析 → 合规比对」串成一条可复用的流程，
供上传音频分析、实时转写结束后的分析、以及第三方转写接口共用。

统一入口 analyze_audio() 的参数与返回值都与旧版本保持兼容，
但修正了两处会让功能静默失效的问题：
  1. 旧版本调用了不存在的 enable_diarization 参数（第三方接口必然 500）；
  2. 旧版本用 `'segments' in locals()` 判断，该变量从未定义，
     导致说话人分离结果永远没有写回分句，全文都是 SPEAKER_00。
"""
import os
import time

from modules import speaker_diarization


def _update(progress_callback, percent, message):
    print(f'[分析进度] {percent}% - {message}')
    if progress_callback:
        try:
            progress_callback(percent, message)
        except Exception as exc:
            print(f'进度回调失败: {exc}')


def _stage(name, started):
    """记录单个环节耗时，便于定位「分析慢」到底慢在哪一步。"""
    elapsed = time.time() - started
    print(f'[分析流水线] {name} 耗时 {elapsed:.1f}s')
    return elapsed


def analyze_audio(
    audio_path,
    language='zh',
    knowledge_items=None,
    score_weights=None,
    progress_callback=None,
    transcription_text=None,
    transcriptions=None,
    enable_diarization=True,
    hotwords=None,
    asr_engine_prefer=None,
    detected_language=None,
    defer_summary=False,
    meeting_title='',
):
    """
    对音频文件执行完整分析。

    Args:
        audio_path: 音频文件路径
        language: 语言代码
        knowledge_items: 知识库条目列表（SQLAlchemy 对象）
        score_weights: 合规评分权重
        progress_callback: 进度回调 callback(percent, message)
        transcription_text: 已有转写文本；提供时跳过重新识别（实时转写复用）
        transcriptions: 已有分句列表；提供时复用并补齐说话人
        enable_diarization: 是否执行说话人分离
        hotwords: 热词表（行业词汇），用于提升专有名词识别率
        asr_engine_prefer: 'auto' / 'funasr' / 'whisper'
        defer_summary: 为 True 时先用抽取式摘要立即返回，大模型摘要由调用方在
            后台刷新（实时会议停止场景：大模型 CPU 推理要 1~2 分钟，不该让
            用户对着进度条干等）

    Returns:
        分析结果字典；失败返回 None。
    """
    try:
        from modules.audio_preprocessor import preprocess_audio, get_audio_quality_report
        from modules.text_analyzer import (
            analyze_sentiment,
            analyze_topic,
            extract_action_items,
            extract_decisions,
            extract_keywords,
            extract_meeting_insights,
            generate_summary,
        )
        from modules.compliance_checker import calculate_compliance_score, get_score_level

        started = time.time()
        segments = None
        minutes_body = None
        summary_pending = False

        # ---------- 1. 识别 ----------
        if transcription_text:
            _update(progress_callback, 10, '使用已有转写文本...')
            full_text = transcription_text
            segments = [dict(seg) for seg in (transcriptions or [])]
            if not segments:
                segments = [{
                    'speaker': 'SPEAKER_00',
                    'text': full_text,
                    'start_time': 0,
                    'end_time': 0,
                    'confidence': 1.0,
                }]
            analysis_audio_path = audio_path
            print(f'[分析流水线] 复用已有转写，文本长度 {len(full_text)}')
        else:
            from modules import asr_engine

            _update(progress_callback, 10, '正在预处理音频...')
            # 与上传链路（app._process_meeting_async）保持一致：先按信噪比
            # 自适应预处理，再识别。实测「预处理 → 识别」的字错误率低于直接
            # 识别原始音频（见 tests/test_voice_pipeline.py 的转写准确率用例），
            # 因此对外接口与实时会议停止后的重转写都统一走这一步。
            analysis_audio_path = audio_path
            stage_started = time.time()
            if not audio_path.endswith('_processed.wav'):
                pre_path = audio_path.rsplit('.', 1)[0] + '_processed.wav'
                try:
                    from modules.audio_preprocessor import preprocess_audio

                    preprocess_audio(audio_path, pre_path)
                    if os.path.exists(pre_path):
                        analysis_audio_path = pre_path
                except Exception as exc:
                    print(f'[分析流水线] 音频预处理失败，改用原始音频识别: {exc}')
            _stage('音频预处理', stage_started)

            _update(progress_callback, 25, '正在分段与识别...')
            # 热词增强：知识库关键词 + 配置默认行业词汇（需求：行业词汇库热词解码）
            if hotwords is None:
                hotwords = asr_engine.build_hotwords(knowledge_items)
            stage_started = time.time()
            result = asr_engine.transcribe(
                analysis_audio_path,
                language=language,
                hotwords=hotwords,
                prefer=asr_engine_prefer or 'auto',
            )
            full_text = result['text']
            segments = [{
                'speaker': 'SPEAKER_00',
                'text': seg['text'],
                'start_time': seg['start'],
                'end_time': seg['end'],
                'confidence': seg.get('confidence', 1.0),
            } for seg in result['segments']]
            detected_language = result.get('language') or detected_language or language
            print(f'[分析流水线] 识别完成，引擎={result.get("engine")}，'
                  f'耗时 {time.time()-stage_started:.1f}s，{len(segments)} 句')

        if not full_text or not full_text.strip():
            _update(progress_callback, -1, '未识别到有效语音内容')
            return None

        # 转写后纠错：术语词表 + 会议标题里的数字事实回填（如「五周年」→「25周年」）。
        # 在关键词/摘要/合规之前修正，下游全部拿到纠正后的文本。
        try:
            from modules import asr_postprocess

            _corr_log = []
            segments = asr_postprocess.correct_segments(
                segments, title=meeting_title, log=_corr_log)
            if _corr_log:
                full_text = asr_postprocess.correct_text(full_text, title=meeting_title)
                print(f'[分析流水线] 转写纠错 {asr_postprocess.summarize_log(_corr_log)}')
        except Exception as exc:
            print(f'[分析流水线] 转写纠错失败（跳过）: {exc}')

        # ---------- 2. 说话人分离 ----------
        speaker_segments = []
        if enable_diarization and segments:
            _update(progress_callback, 40, '正在进行说话人分离...')
            t0 = time.time()
            try:
                try:
                    from config import Config
                    diarization_timeout = int(getattr(Config, 'SPEAKER_DIARIZATION_TIMEOUT', 180) or 180)
                except Exception:
                    diarization_timeout = 180
                speaker_segments = speaker_diarization.speaker_diarization_simple(
                    audio_path, timeout=diarization_timeout, title=meeting_title)
                if speaker_segments:
                    segments = speaker_diarization.assign_speakers_to_segments(
                        segments, speaker_segments
                    )
                    speaker_count = len({s['speaker'] for s in segments})
                    print(f'[分析流水线] 说话人分离完成，{speaker_count} 位说话人，'
                          f'耗时 {time.time()-t0:.1f}s')
                else:
                    print('[分析流水线] 说话人分离无结果，按单一说话人处理')
            except Exception as exc:
                print(f'[分析流水线] 说话人分离失败: {exc}')

        # 发布会问答结构：提问句标为「提问记者N」（对实时停止后的重分析同样生效）
        try:
            from modules import speaker_roles

            segments, _role_info = speaker_roles.apply_press_qa_roles(
                segments, title=meeting_title, text=full_text)
        except Exception as exc:
            print(f'[分析流水线] 说话人角色标注失败（跳过）: {exc}')

        # ---------- 3. 文本分析 ----------
        # 各环节分别计时：摘要大模型是关键路径（CPU 上要十几到几十秒），
        # 其余环节都在秒级，日志里能直接看出瓶颈在哪。
        _update(progress_callback, 55, '正在提取关键词...')
        stage_started = time.time()
        keywords = extract_keywords(full_text, top_n=10, language=language)
        _stage('关键词提取', stage_started)

        _update(progress_callback, 65, '正在分析主题...')
        stage_started = time.time()
        topics = analyze_topic(full_text, language=language)
        _stage('主题分析', stage_started)

        # 统一结构化：从同一条带说话人/时间的分句列表里一次抽出
        # 决议、待办（含负责人/截止时间）与讨论要点，供摘要、纪要、入库共用。
        _update(progress_callback, 70, '正在整理说话人与时间...')
        stage_started = time.time()
        try:
            insights = extract_meeting_insights(segments, language=language)
        except Exception as exc:
            print(f'[分析流水线] 纪要结构化失败，退回旧抽取: {exc}')
            insights = None
        _stage('纪要结构化', stage_started)

        # 摘要这一步在 CPU 上要 1~2 分钟（faster 的精度加载方式见
        # text_analyzer.QWEN_LOAD_DTYPE 的说明），进度里直接说清楚，
        # 免得用户以为卡住了。
        stage_started = time.time()
        if defer_summary:
            # 实时会议停止后先把结果给用户：摘要先用抽取式（秒级完成），
            # 大模型版本由 meeting_store.schedule_summary_refinement 在后台刷新
            _update(progress_callback, 75, '正在生成会议摘要（抽取式快速版，稍后后台优化）...')
            summary = generate_summary(full_text, max_length=300, language=language,
                                       keywords=keywords, topics=topics, insights=insights,
                                       use_model=False)
            summary_pending = True
        else:
            _update(progress_callback, 75, '正在生成会议摘要（CPU 推理，约需 1~2 分钟）...')
            # 关键词与主题直接复用上面算好的结果（否则内部会再算一遍）
            summary = generate_summary(full_text, max_length=300, language=language,
                                       keywords=keywords, topics=topics, insights=insights)
        _stage('会议摘要', stage_started)

        _update(progress_callback, 80, '正在提取待办事项与决议...')
        stage_started = time.time()
        if insights:
            action_items = insights.get('actions') or []
            decisions = insights.get('decisions') or []
        else:
            action_items = extract_action_items(full_text, language=language)
            decisions = extract_decisions(full_text, language=language)
        _stage('待办与决议', stage_started)

        stage_started = time.time()
        sentiment = analyze_sentiment(full_text, language=language)
        _stage('情绪分析', stage_started)

        # 会议纪要正文（公文体分条）：先走规则归纳（毫秒级，口语压缩 + 公文引导语）。
        # 大模型改写由调用方在写库后放后台线程刷新（见 minutes_writer.schedule_refinement），
        # 避免用户为了措辞多等半分钟。
        stage_started = time.time()
        try:
            from modules.text_analyzer import distill_minutes

            minutes_body = distill_minutes(
                full_text, language=language,
                decisions=decisions, actions=action_items,
                keywords=[kw.get('word') if isinstance(kw, dict) else kw for kw in (keywords or [])],
                use_model=False, insights=insights,
            )
        except Exception as exc:
            print(f'[分析流水线] 纪要正文归纳失败（不影响其它结果）: {exc}')
            minutes_body = None
        _stage('纪要正文（规则）', stage_started)

        # ---------- 4. 音频质量报告 ----------
        audio_quality = None
        processed_path = audio_path.rsplit('.', 1)[0] + '_processed.wav'
        try:
            if os.path.exists(processed_path) and processed_path != audio_path:
                audio_quality = get_audio_quality_report(audio_path, processed_path)
        except Exception as exc:
            print(f'音频质量报告失败: {exc}')

        # ---------- 5. 合规比对 ----------
        compliance_result = None
        if knowledge_items:
            _update(progress_callback, 88, '正在进行合规检查...')
            t0 = time.time()
            compliance_result = calculate_compliance_score(
                full_text,
                knowledge_items,
                score_weights=score_weights,
                transcription_segments=segments,
                meeting_title=meeting_title or '',
            )
            compliance_result['score_level'] = get_score_level(compliance_result['total_score'])
            print(f'[分析流水线] 合规检查完成，耗时 {time.time()-t0:.1f}s，'
                  f'得分 {compliance_result["total_score"]}')

        _update(progress_callback, 100, '分析完成')
        print(f'[分析流水线] 全部完成，总耗时 {time.time()-started:.1f}s')

        return {
            'text': full_text,
            'transcriptions': segments,
            'keywords': keywords,
            'topics': topics,
            'summary': summary,
            'summary_pending': summary_pending,
            'sentiment': sentiment,
            'action_items': action_items,
            'decisions': decisions,
            'minutes_body': minutes_body,
            'audio_quality': audio_quality,
            'compliance_report': compliance_result,
            'compliance': compliance_result,
            'speaker_segments': speaker_segments,
            'duration': round(max((s.get('end_time', 0) or 0) for s in segments), 2) if segments else 0,
            'language': detected_language or language,
        }

    except Exception as exc:
        print(f'音频分析失败: {exc}')
        import traceback
        traceback.print_exc()
        _update(progress_callback, -1, f'分析失败: {exc}')
        return None


def analyze_recorded_audio(audio_path, language='zh', knowledge_items=None,
                           score_weights=None, progress_callback=None,
                           enable_diarization=True, hotwords=None,
                           defer_summary=False):
    """对已录制音频做完整分析（实时转写停止后调用）。"""
    return analyze_audio(
        audio_path,
        language=language,
        knowledge_items=knowledge_items,
        score_weights=score_weights,
        progress_callback=progress_callback,
        enable_diarization=enable_diarization,
        hotwords=hotwords,
        defer_summary=defer_summary,
    )
