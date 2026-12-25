"""会议纪要分章要点的模型改写（长会议，2026-12-25）。

背景：长会议纪要正文按章节组织（``modules/minutes_outline.py``）时，章内要点
是从转写里挑出来的原句，口语和同音错字原样保留，读起来不像正式纪要。
本模块让本地 Qwen 按章把该章转写原文改写成正式、通顺的书面语要点，
再用 ``text_analyzer._verify_summary_evidence`` 逐条核对：

  - 每条要点必须带一段原文摘录（evidence），且能定位回该章原文；
  - 要点里的数字/单位、时刻/星期必须出现在原文摘录里；
  - 要点与原文重合度过低（疑似自由发挥）则丢弃。

某章没有通过核对的条目就整章退回抽取版要点（在 ``minutes_outline.apply_rewritten_points``
里按章节时间匹配套用），因此模型再差也不会把编造内容写进纪要。

本模块只负责「生成 + 核对 + 给出草稿」，不读写数据库；持久化与文档刷新在
``minutes_writer._run_refinement`` 里完成。
"""

import json
import re

from modules import minutes_outline

MAX_POINTS = 4
MAX_NEW_TOKENS = 420
MIN_SOURCE_CHARS = 40
MIN_POINT_CHARS = 8
MAX_POINT_CHARS = 160
MAX_PROMPT_SOURCE_CHARS = 1200
DEDUP_SIMILARITY = 0.85
MAX_ACCEPT_ATTEMPTS = MAX_POINTS + 2

_SYSTEM_PROMPT = (
    '你是资深会议纪要撰稿人，擅长把口语化的会议转写材料整理成正式、通顺、忠于事实的会议要点。'
    '只输出要求的 JSON，不要解释或添加其他文字。'
)

_INSTRUCTION = """下面是一场会议中「{title}」这一节的转写原文（口语、可能有同音错字、重复和客套话）。
请把它改写成正式的会议要点，供会议纪要正文使用。要求：
1. 只依据原文，不补充原文没有的事实、数字、人名、机构名、头衔或结论；原文含糊或明显有错字的地方，宁可概括，不要猜测补齐。
2. 去掉口头禅（呃、嗯、啊、这个那个）、重复、客套和串场话（如「我来说两句」「下面进入第几问」），把口语改成通顺的书面语。
3. 每条独立成句，尽量写明主体（如「有关负责人」「中方」「发言人」）；保留原文的关键数字、时间、单位，数值不得换算、四舍五入或改写。
4. 每条要点 15~80 字，最多 {max_points} 条；不要编号，不要写「本段主要讲了」。
5. 每条给出 "evidence"：在原文中连续出现的 10~80 字片段，逐字照抄原文（可含标点），作为该条要点的依据。
6. 只输出 JSON 数组，不要解释，不要 Markdown：例如 [{{"text":"……","evidence":"……"}}]；没有可整理成要点的内容就输出 []。

原文：
{source}
"""

# 改写结果里仍然明显的口语/串场残留（出现了就丢弃该条）
_GARBAGE = re.compile(
    r'(?:呃|嗯|谢谢大家|谢谢[。！]|这个问题?我来回答|我来回答|下面进入|下面我们|接下来)'
)
_PRONOUN_START = re.compile(r'^(?:我们|咱们|我|大家|你们|各位)')
_NUMBERING = re.compile(r'^(?:[（(]?\d+[)）、.．]|[一二三四五六七八九十]+[、.．]|[-•·])\s*')
# 极性核对（2026-12-25 真实重跑发现）：转写把“从来不是权宜之计，而是长期选择”听丢了“不”，
# 模型自己又把依据写成“而并非长期的选择”并给出“是权宜之举，而非长期选择”——与原文
# （即使原文已残）语义相反。改写句与“定位到的原文摘录”在是否含否定词上不一致时丢弃该条。
# 否定词识别排除常见非否定词（不错/不仅/不断/不少/不久/不管；未来；无论/无疑/无锡；非常），
# 也排除“差别/特别”里的“别”这类误命中。
_NEGATION = re.compile(
    r'不(?!错|仅|但|断|少|久|妨|过|管|论)'
    r'|没|未(?!来)|无(?!论|疑|锡)'
    r'|勿|非(?!常)'
)


def _negation_conflict(text, evidence):
    """要点与定位到的原文摘录在“有无否定词”上不一致时返回 True（保守判定）。"""
    return bool(_NEGATION.search(text or '')) != bool(_NEGATION.search(evidence or ''))


def build_points_prompt(title, source):
    """拼出单章改写提示词（system 单独传入）。"""
    title = (title or '本节').strip() or '本节'
    source = (source or '').strip()
    if len(source) > MAX_PROMPT_SOURCE_CHARS:
        source = source[:MAX_PROMPT_SOURCE_CHARS]
    return _INSTRUCTION.format(title=title, max_points=MAX_POINTS, source=source)


def _parse_points_json(raw):
    """解析模型返回的 JSON 数组；解析不了返回 None。"""
    text = str(raw or '').strip()
    if not text:
        return None
    text = re.sub(r'^```(?:json)?\s*', '', text)
    text = re.sub(r'\s*```\s*$', '', text)
    start, end = text.find('['), text.rfind(']')
    if start < 0 or end <= start:
        return None
    candidate = text[start:end + 1]
    candidates = [candidate, re.sub(r',(\s*[}\]])', r'\1', candidate)]
    for attempt in candidates:
        try:
            data = json.loads(attempt)
        except Exception:
            continue
        if isinstance(data, list):
            items = [x for x in data if isinstance(x, dict) and str(x.get('text') or '').strip()]
            if items:
                return items
        if isinstance(data, dict):
            for key in ('points', 'items', 'bullets'):
                if isinstance(data.get(key), list):
                    items = [x for x in data[key] if isinstance(x, dict) and str(x.get('text') or '').strip()]
                    if items:
                        return items
    # 容错：1.5B 模型偶尔漏写键名的引号（实测 116 场第二章输出 `{ text: "…", evidence: "…" }`）。
    # 逐个 {...} 块用宽松正则取 text / evidence，取不到 text 的块跳过。
    points = []
    for block in re.findall(r'\{[^{}]*\}', text):
        text_value = _loose_field(block, 'text')
        if not text_value:
            continue
        points.append({'text': text_value, 'evidence': _loose_field(block, 'evidence')})
    return points or None


def _loose_field(block, name):
    """在宽松 JSON 块里取一个字段的值（名称/值两侧引号可有可无）。"""
    pattern = r'["“]?' + name + r'["”]?\s*[:：]\s*(.*?)(?=\s*[,，]?\s*["“]?(?:text|evidence)["”]?\s*[:：]|\Z)'
    match = re.search(pattern, block, re.S | re.I)
    if not match:
        return ''
    value = match.group(1).strip().rstrip(',，').strip()
    if value[:1] in ('"', '“'):
        value = value[1:]
    while value[-1:] in ('"', '”', '}', ',', '，'):
        value = value[:-1]
    return value.strip()


def _time_for_evidence(evidence, items):
    """按原文摘录找到最相近的原句，返回它的时间。"""
    best, best_score = None, 0.0
    for sent in items or []:
        text = str(sent.get('text') or '')
        score = minutes_outline._sentence_similarity(evidence, text)
        if evidence and evidence in text:
            score += 1.0
        if score > best_score:
            best, best_score = sent, score
    if best is None or best_score <= 0:
        return {}
    start = best.get('start')
    try:
        return {'time': start, 'time_text': minutes_outline._fmt_time(start)}
    except Exception:
        return {'time': start} if start is not None else {}


def _accept_points(points, source, items, verify):
    """对模型给出的条目逐条核对并做模板化过滤，返回带时间的最终要点。"""
    accepted, _rejected = verify(list(points)[:MAX_ACCEPT_ATTEMPTS], source)
    out = []
    for item in accepted:
        text = re.sub(r'\s+', '', str(item.get('text') or '')).strip()
        text = _NUMBERING.sub('', text).strip()
        if len(text) < MIN_POINT_CHARS or len(text) > MAX_POINT_CHARS:
            continue
        if text.endswith(('？', '?')):
            continue
        if _GARBAGE.search(text) or _PRONOUN_START.match(text):
            continue
        if _negation_conflict(text, item.get('evidence') or ''):
            continue
        if not text.endswith(('。', '！', '；', '，')):
            text += '。'
        if any(minutes_outline._sentence_similarity(text, old['text']) >= DEDUP_SIMILARITY for old in out):
            continue
        entry = {'text': text}
        entry.update(_time_for_evidence(item.get('evidence') or '', items))
        out.append(entry)
        if len(out) >= MAX_POINTS:
            break
    return out


def _generate_raw(model, tokenizer, prompt):
    """调用已加载的本地指令模型生成 JSON 文本（贪心解码，与摘要改写同锁）。"""
    import torch
    from modules import text_analyzer

    messages = [
        {'role': 'system', 'content': _SYSTEM_PROMPT},
        {'role': 'user', 'content': prompt},
    ]
    text_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text_prompt, return_tensors='pt', truncation=True, max_length=2048)
    if hasattr(model, 'device'):
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
    with text_analyzer._qwen_generate_lock, torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.08,
            no_repeat_ngram_size=4,
        )
    return tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)


def rewrite_chapters(transcriptions, outline, use_model=True):
    """把 outline 的每一章原文交给模型改写成要点并逐条核对。

    Returns:
        None：模型不可用（调用方保留抽取版）；
        dict：{'chapters': [{'start','end','title','bullets':[{'text','time','time_text'}]}],
               'total': 总章数, 'rewritten': 通过并改写的章数, 'fallback': 退回抽取版的章数}。
    """
    chapters = (outline or {}).get('chapters') or []
    if not chapters:
        return {'chapters': [], 'total': 0, 'rewritten': 0, 'fallback': 0}
    if not use_model:
        return None
    try:
        from modules import text_analyzer

        if not text_analyzer.text_models_enabled():
            return None
        model, tokenizer = text_analyzer.get_qwen_model()
        if model is None or tokenizer is None:
            return None
        verify = text_analyzer._verify_summary_evidence
    except Exception as exc:
        print(f'[纪要] 分章要点改写：摘要模型不可用: {exc}')
        return None
    try:
        all_sentences = minutes_outline.split_sentences(transcriptions)
    except Exception:
        all_sentences = []

    overrides = []
    fallback = 0
    for chapter in chapters:
        try:
            low = float(chapter.get('start')) - 0.05
            high = float(chapter.get('end')) + 0.05
            items = [s for s in all_sentences if low <= float(s.get('start', -1)) <= high]
        except (TypeError, ValueError):
            items = []
        source = ''.join(str(s.get('text') or '') for s in items)
        bullets = None
        if len(source) < MIN_SOURCE_CHARS or not items:
            fallback += 1
        else:
            points = None
            try:
                raw = _generate_raw(model, tokenizer, build_points_prompt(chapter.get('title') or '', source))
                points = _parse_points_json(raw)
            except Exception as exc:
                print(f'[纪要] 分章要点改写失败（{chapter.get("title")}）: {exc}')
            if points is None:
                fallback += 1
            else:
                bullets = _accept_points(points, source, items, verify)
                if not bullets:
                    fallback += 1
                    bullets = None
        if bullets:
            overrides.append({
                'start': chapter.get('start'),
                'end': chapter.get('end'),
                'title': chapter.get('title'),
                'bullets': bullets[:MAX_POINTS],
            })
    return {
        'chapters': overrides,
        'total': len(chapters),
        'rewritten': len(overrides),
        'fallback': fallback,
    }
