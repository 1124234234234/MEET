"""
会议纪要「章节速览」：把逐句转写整理成「章节 + 要点」以及「答记者问」。

为什么要单独一个模块（参考公文纪要 + 商业 AI 纪要的通行写法）：
  公报体/公文体的会议纪要一般由「导语（时间/地点/主持/参加人）+ 议定事项」组成，
  没有议定事项时也要把会议听取了什么、讨论了什么写成分条内容；通义听悟、飞书
  等会议转写产品的智能纪要则用「章节速览 + 全文摘要 + 问答回顾 + 待办」。两者
  的共同点是：正文要有分章分条的内容结构，而不是一段摘要 + 一堆零散附录。

本模块只做「结构化」这一件事，纯规则实现，不加载模型、不依赖数据库：
  - split_sentences     把转写分段切成句子，保留时间/说话人（段时间按字数摊分）
  - build_outline       按「第N，/ 首先、其次」等列举信号、「下面进入提问」等
                        问答信号，以及句间词汇衔接度，切出章节；每章提炼
                        2~4 条要点（TextRank 关键句 + 口语清洗），给标题和时间段
  - build_qa            在提问环节里识别「问（记者）/ 答（发言人）」成对内容

条目全部来自转写原句（可回溯到时间），不生成新的数字、人名或事实；
「问」保留原文，因此 ASR 识别错误也会如实带出，由人工核对。
"""
import re

# 转写太短（寒暄/试音）不生成章节，避免纪要正文被切成碎片
MIN_TRANSCRIPT_CHARS = 300
MIN_ENUM_CHAPTER_CHARS = 100
MAX_CHAPTER_CHARS = 560
MAX_CHAPTERS = 10
MAX_BULLET_CHARS = 72
# 整句保留上限：抽取版要点不再从词中间硬切（旧版到 72 字就切，会出现「……世界第。」）
MAX_BULLET_KEEP_CHARS = 120
MAX_BULLET_HARD_CHARS = 150
MIN_BULLET_CHARS = 12
MIN_QA_ANSWER_CHARS = 60

_CN_NUM = '一二三四五六七八九十'

# 章节边界：列举信号（「第一，…」「第二，…」「第二方面…」「首先，」「最后，」）
_ENUM_START = re.compile(
    r'^第[一二三四五六七八九十]+(?:个)?(?:方面|部分|点|条|是)?[，,、：:]?\s*(?P<rest>\S.*)$'
    r'|^(?P<first>首先|其次|再次|最后)[，,、]?\s*(?P<rest2>\S.*)$'
)
_ENUM_LEAD = re.compile(
    r'^(?:第[一二三四五六七八九十]+(?:个)?(?:方面|部分|点|条|是)?[，,、：:]\s*'
    r'|首先[，,、]?\s*|其次[，,、]?\s*|再次[，,、]?\s*|最后[，,、]?\s*)'
)

# 问答环节起点
_QA_START = re.compile(
    r'(?:进入|开始|进行|下面进行|下面进入|下面我们进入).{0,10}(?:提问|问答|答问)环节'
    r'|(?:下面|现在).{0,8}(?:请记者|答记者问|开始提问|接受提问)'
    r'|提问前.{0,6}(?:请|先)通报'
)

# 「问」候选句
_Q_WORD = re.compile(
    r'请问|我想问|想问一下|想问|想请教|请教一下|想提一个问题|提一个问题|能否[^，。]{0,6}(?:介绍一下|说明|回应)'
    r'|如何|怎么|怎样|哪些|什么|是否|能否|为什么|有没有|是不是|多大|多少|吗[。，,]?$|呢[。，,]?$|对吧|是吧'
)
_ASCII_START = re.compile(r'^[A-Za-z]')
# 答句开头（发言人接过话筒的信号）
_ANSWER_START = re.compile(
    r'^[呃嗯啊哦好对的，,。\s]{0,4}(?:谢谢|感谢)[^。！？]{0,30}?(?:提问|问题|关注)'
    r'|^[呃嗯啊哦好对的，,。\s]{0,4}(?:谢谢|感谢)[，,。！!\s]*$'
    r'|^[呃嗯啊哦好对的，,。\s]{0,4}(?:这个问题|这个提问|这个问题呢|我来回答|我来回应|我来介绍|我先回答|我先介绍|我简单|先回答|我先来|我先说)'
    r'|^[呃嗯啊哦好对的，,。\s]{0,4}(?:确实|当然|实际上)[，,]?'
    r'|^[呃嗯啊哦好对的，,。\s]{0,4}(?:再见|接下来)[，,]?我(?:来|先)?(?:回答|介绍|回应)'
)
# 记者提问前的铺垫/主持人点名（应归入「问」，不能算上一段「答」的要点）
_QUESTION_LEAD = re.compile(
    r'^[嗯呃啊哦好，,。\s]*(?:后面|那位|请|有请|接下来|我们)?[^。！？]{0,12}?(?:记者|媒体朋友)[^。！？]{0,8}[。！!]?\s*$'
    r'|^[嗯呃啊哦好，,。\s]*(?:谢谢|感谢)[^。！？]{0,16}(?:主持人|提问)[。！!]?\s*$'
    r'|^[嗯呃啊哦好，,。\s]*[^。！？]{0,6}(?:记者|媒体朋友)[，,]\s*(?:请|您)[^。！？]{0,4}$'
)
# 明显是「答」或「陈述」开头的句子，不当作问句
_ANSWER_LEAD = re.compile(
    r'^(?:谢谢|感谢|这个问题|这个提问|你这个问(?:的|得)?(?:很)?好|这个问题我请|我想强调|还有|另外|首先|其次|再次|最后|关于这个问题|我(?:来|先|想|们|这边|本人)|'
    r'呃[，,]?谢|嗯[，,]?谢|好的?[，,]|对[，,]|是的|确实|当然|实际上|从|据)'
)
_REPORTER_CUE = re.compile(
    r'记者|主持人|新闻发布会|媒体朋友|媒体|提问|专访|通讯社|客户端|电视台|日报|晚报|商报|时报|早报'
    r'|总台|央视|新华|来自[^，。]{1,12}(?:报|台|社|网)'
)

# 明显不是要点的口头语/寒暄句
_CHATTER = re.compile(
    r'^(?:谢谢|感谢|大家好|各位朋友|各位记者|欢迎|好的?|嗯|呃|啊|对|是|可以|没问题)[，。！？\s]*$'
)
_CLOSING = re.compile(r'(?:新闻发布会|发布会|记者会|会议).{0,6}(?:到此结束|就到这里|到此为止|结束)|谢谢各位发布人|谢谢大家[，。]?$')
_POINT_LEAD = re.compile(
    r'^[呃嗯啊哦额噢好，。、\s]*(?:好的[，,。\s]*)?(?:谢谢(?:大家|各位|主持人|您|你)?[，,。\s]*)?'
)
_POINT_TAIL = re.compile(r'(?:[，,。]?\s*(?:谢谢大家|谢谢各位|谢谢|感谢收看|谢谢主持人|谢谢您|谢谢你)[。！!]?)\s*$')
_FILLER_HEAD = re.compile(
    r'^(?:这个|那个|那|就是|然后|另外|其实|所以说?|那么|所以|因为|但是|不过|好|好的|对|是|而且|并且|还有)[，,、\s]*'
)


# ---------------------------------------------------------------- 基础工具
def _fmt_time(seconds):
    seconds = int(float(seconds or 0))
    minutes, secs = divmod(seconds, 60)
    if minutes >= 60:
        hours, minutes = divmod(minutes, 60)
        return '%d:%02d:%02d' % (hours, minutes, secs)
    return '%02d:%02d' % (minutes, secs)


def _char_len(text):
    return len(re.sub(r'\s', '', text or ''))


def split_sentences(transcriptions):
    """把转写分段切成句子（保留起止时间，段的时长按字数比例摊到句）。"""
    out = []
    for seg in transcriptions or []:
        raw = str(seg.get('text') or '').strip()
        if not raw:
            continue
        start = float(seg.get('start_time') or 0)
        end = float(seg.get('end_time') or start)
        parts = [p.strip() for p in re.split(r'(?<=[。！？!?；;])', raw) if p.strip()]
        if not parts:
            continue
        total = sum(_char_len(p) for p in parts) or 1
        cursor = start
        for part in parts:
            share = (end - start) * _char_len(part) / total if end > start else 0
            out.append({
                'text': part,
                'start': cursor,
                'end': cursor + share,
                'speaker': seg.get('speaker') or '',
            })
            cursor += share
    return out


def clean_point(text, max_chars=MAX_BULLET_CHARS):
    """把口语转写句清成可放进纪要的要点（只删口头禅/寒暄，不改事实）。"""
    from modules.text_analyzer import _convert_to_narrative

    text = (text or '').strip()
    text = re.sub(r'[（(]\s*(?:笑声|掌声|播放视频|视频|音乐|图片|现场|画外音)[^）)]*[）)]', '', text)
    text = _POINT_LEAD.sub('', text)
    text = _POINT_TAIL.sub('', text).strip()
    text = _FILLER_HEAD.sub('', text)
    text = _convert_to_narrative(text)
    text = re.sub(r'^[，,。；;、\s]+', '', text)
    text = re.sub(r'[，,、；;\s]+$', '', text)
    text = re.sub(r'[，,]{2,}', '，', text)
    text = text.strip()
    if not text:
        return ''
    if _char_len(text) > max_chars:
        # 2026-12-25：整句保留到 MAX_BULLET_KEEP_CHARS，不再从词中间硬切；
        # 超过才在句末/逗号处截断，最后才用硬上限。
        if _char_len(text) <= MAX_BULLET_KEEP_CHARS:
            pass
        else:
            head = text[:MAX_BULLET_HARD_CHARS + 1]
            end = max(head.rfind(p) for p in '。！？；')
            if end >= max(16, max_chars // 2):
                text = head[:end + 1].rstrip()
            else:
                cut = max(head.rfind(p) for p in '，,、；;')
                if cut >= max(16, max_chars // 2):
                    text = text[:cut].rstrip('，,、；; ') + '…'
                else:
                    text = text[:MAX_BULLET_HARD_CHARS].rstrip('，,、；; ') + '…'
    if not text.endswith(('。', '！', '？', '…', '；', ')')):
        text += '。'
    return text


def _speaker_label(speaker):
    speaker = str(speaker or '')
    match = re.match(r'^SPEAKER_(\d+)$', speaker)
    if match:
        return '发言人%d' % (int(match.group(1)) + 1)
    return speaker


# ---------------------------------------------------------------- 分章
def _enum_title_from(sentence):
    """列举句的标题：取「第N，」之后的短句（截到第一个逗号/句号，最多 24 字）。"""
    text = _ENUM_LEAD.sub('', sentence or '').strip()
    if not text:
        return ''
    first = re.split(r'[，,。；;：:！？]', text)[0].strip()
    if _char_len(first) > 24:
        first = first[:24].rstrip('，,、 ') + '…'
    return first or text[:24]


def _is_enum_boundary(sentence):
    text = re.sub(r'^[\s“"‘\'（(]+', '', sentence or '')
    if len(text) < 6:
        return False
    # 「第N，」后要跟至少 4 个字的陈述才像是分主题，而不是「第二个问题」这种口语
    if _ENUM_LEAD.match(text):
        rest = _ENUM_LEAD.sub('', text)
        if _char_len(rest) < 6:
            return False
        if _ENUM_LEAD.match(text) and re.match(r'^(?:个)?(?:问题|原因|方面呢|例子|是)[，,]?$', rest):
            return False
        return True
    return False


def _cohesion_split(items, max_chars):
    """按句间词汇衔接度把一个过长的章节切成若干段（选衔接最弱处切）。"""
    if _char_len(''.join(it['text'] for it in items)) <= max_chars or len(items) < 6:
        return [items]

    def bigrams(text):
        clean = re.sub(r'[^\u4e00-\u9fa5A-Za-z0-9]', '', text or '')
        return {clean[i:i + 2] for i in range(max(0, len(clean) - 1))}

    grams = [bigrams(it['text']) for it in items]
    total = sum(_char_len(it['text']) for it in items)
    best_index, best_score = None, None
    # 只在长度大致均衡的位置里找（每段至少约 max_chars 的 55%）
    min_part = max(3, int(len(items) * 0.3))
    for k in range(min_part, len(items) - 2):
        left_chars = sum(_char_len(it['text']) for it in items[:k])
        if left_chars < max_chars * 0.55 or total - left_chars < max_chars * 0.35:
            continue
        left = set().union(*grams[max(0, k - 4):k]) if k > 0 else set()
        right = set().union(*grams[k:min(len(items), k + 4)])
        if not left or not right:
            continue
        score = len(left & right) / max(1, min(len(left), len(right)))
        if best_score is None or score < best_score:
            best_index, best_score = k, score
    if best_index is None:
        best_index = len(items) // 2
    return _cohesion_split(items[:best_index], max_chars) + _cohesion_split(items[best_index:], max_chars)


def _keyword_title(text, fallback='会议内容'):
    """给没有列举信号的小节起标题：取该节权重最高的两个关键词（如「世贸组织与全球经济」）。"""
    try:
        from modules.text_analyzer import extract_keywords
        keywords = [str(k.get('word')) for k in extract_keywords(text or '', top_n=14) if k.get('word')]
    except Exception:
        keywords = []
    picked = []
    for kw in keywords:
        if kw in _TITLE_STOP:
            continue
        if any(kw in p or p in kw for p in picked):
            continue
        picked.append(kw)
        if len(picked) == 2:
            break
    if not picked:
        picked = keywords[:2]
    if not picked:
        return fallback
    if len(picked) == 1:
        return picked[0]
    return '%s与%s' % (picked[0], picked[1])


# 标题里不要的通用词/人物称谓
_TITLE_STOP = {
    '中国', '我国', '世界', '全球', '国家', '先生', '女士', '司长', '局长', '部长', '主任',
    '记者', '主持人', '负责人', '谢谢', '大家', '我们', '今天', '各位', '朋友', '新闻', '发布',
    '发布会', '论坛', '发展', '问题', '情况', '方面', '工作', '这个', '那个', '一个', '进行',
    '国际', '上升', '加入', '红利', '游泳',
}

# 发布会开场：主持词/发布人介绍（不当作正文章节主题）
_PRESS_INTRO = re.compile(r'发布会|新闻办|新闻发布|记者朋友|各位记者|媒体朋友')

# 问答串场句（不是会议内容要点）：「上升到第二问，根据海关总署的统计…」
_META_POINT = re.compile(
    r'^(?:上升|说|讲|回|转|进入|来)?到?第[一二三四五六七八九十]+(?:个)?(?:问|问题)[，,。：:]?'
    r'|^(?:下面|接下来|现在)[，,]?(?:我们)?(?:请|有请|进入|开始)'
)


def _intro_title(text):
    if _PRESS_INTRO.search(text or ''):
        return '发布会开场'
    return ''


def _is_point_candidate(sentence):
    text = (sentence.get('text') or '').strip()
    if _char_len(text) < MIN_BULLET_CHARS:
        return False
    if _CHATTER.match(text):
        return False
    if _CLOSING.search(text):
        return False
    if _META_POINT.match(text):
        return False
    if _ANSWER_START.match(text) or _ANSWER_LEAD.match(text):
        # 回答的开场白不是要点；但「首先，…」这种带实质内容的列举句可以
        if _ENUM_LEAD.match(text) and _char_len(_ENUM_LEAD.sub('', text)) >= 14:
            return True
        return False
    return True


def _sentence_similarity(a, b):
    fa = {a[i:i + 2] for i in range(max(0, len(a) - 1))}
    fb = {b[i:i + 2] for i in range(max(0, len(b) - 1))}
    if not fa or not fb:
        return 0.0
    return len(fa & fb) / min(len(fa), len(fb))


def _pick_points(items, max_points=4):
    """从一段句子里挑要点：TextRank 关键句 → 清洗 → 去重，返回 [{text,time}]。"""
    from modules.text_analyzer import extract_key_sentences_from_list

    candidates = [it for it in items if _is_point_candidate(it)]
    if not candidates:
        candidates = [it for it in items if _char_len(it.get('text')) >= MIN_BULLET_CHARS and not _CHATTER.match(it['text'])]
    if not candidates:
        return []
    texts = [c['text'] for c in candidates]
    selected = []
    if len(texts) > max_points:
        # 先打分（保留原顺序），过滤清洗后为空的，再取前 max_points 条
        try:
            ranked = extract_key_sentences_from_list(texts, top_n=min(len(texts), max_points * 2))
        except Exception:
            ranked = texts[:max_points * 2]
        ranked_set = set(ranked)
        ordered = [c for c in candidates if c['text'] in ranked_set]
    else:
        ordered = candidates
    for cand in ordered:
        cleaned = clean_point(cand['text'])
        if not cleaned or _char_len(cleaned) < 8:
            continue
        if any(_sentence_similarity(cleaned, s['text']) > 0.72 for s in selected):
            continue
        selected.append({'text': cleaned, 'time': cand['start'], 'time_text': _fmt_time(cand['start'])})
        if len(selected) >= max_points:
            break
    return selected


# ---------------------------------------------------------------- 问答识别
def _is_question_anchor(sentences, index):
    text = (sentences[index].get('text') or '').strip()
    if _char_len(text) < 8:
        return False
    if _ANSWER_START.match(text) or _CLOSING.search(text):
        return False
    if _QUESTION_LEAD.match(text):
        return False
    context = ' '.join(s.get('text') or '' for s in sentences[max(0, index - 3):index])
    reporter = bool(_REPORTER_CUE.search(context) or _REPORTER_CUE.search(text))
    has_qmark = bool(re.search(r'[？?]', text))
    ascii_q = has_qmark and bool(_ASCII_START.match(text))
    if _ANSWER_LEAD.match(text) and not re.search(r'请问|记者|提问', text):
        return False
    if re.search(r'请问|我想问|想问一下|想问|想请教', text):
        return True
    if ascii_q:
        return True
    if has_qmark:
        return reporter or bool(re.search(r'记者|媒体|提问|请问', text))
    if _Q_WORD.search(text) and reporter:
        return True
    return False


def _clean_question(items, max_chars=170):
    """把记者提问的若干句拼成一段问句：去掉客套/点名句。"""
    texts = []
    for item in items:
        text = (item.get('text') or '').strip()
        if not text:
            continue
        if _QA_START.search(text):
            continue
        if re.match(r'^[嗯呃啊哦好，,。\s]*(?:谢谢|感谢)[^。！？]{0,24}(?:提问|主持人|问题)[。！!]?\s*$', text) \
                and _char_len(text) <= 34:
            continue
        if _QUESTION_LEAD.match(text) and _char_len(text) <= 24:
            continue
        texts.append(text)
    q_text = ''.join(texts).strip()
    q_text = re.sub(r'^[嗯呃啊，,。\s]+', '', q_text)
    for _ in range(4):
        before = q_text
        q_text = re.sub(r'[，,]?\s*(?:谢谢|感谢)(?:你|您|大家|各位)*(?:的)?(?:提问|问题)[。！!？?]?\s*$', '', q_text)
        q_text = re.sub(r'[，,]?\s*(?:谢谢|谢|感谢)(?:大家|各位|你|您)?[。！!？?]?\s*$', '', q_text)
        q_text = re.sub(r'^(?:谢谢|感谢)(?:你|您|大家|各位)*(?:的)?(?:提问|问题)[。！!？?，,]?\s*', '', q_text)
        q_text = re.sub(r'^(?:谢谢(?:主持人|各位|您|你)?[，,。]?\s*)+', '', q_text).strip()
        if q_text == before:
            break
    q_text = q_text.strip()
    if _char_len(q_text) > max_chars:
        q_text = q_text[:max_chars].rstrip('，,、；; ') + '…'
    return q_text


def build_qa(sentences, start_index):
    """在提问环节里识别「问/答」对：问句=记者提问，答句=发言人回答的关键句。"""
    qa_sents = sentences[start_index:]
    if not qa_sents:
        return []
    # 丢掉结尾的致谢/宣布结束
    end = len(qa_sents)
    while end > 0 and (not _char_len(qa_sents[end - 1]['text'].strip('。！？!? ')) > 20 or _CLOSING.search(qa_sents[end - 1]['text'])):
        end -= 1
    qa_sents = qa_sents[:end]

    pairs = []
    cursor = 0          # 上一段「答」结束后的位置，新的「问」从这里开始收集
    i = 0
    n = len(qa_sents)
    guard = 0
    while i < n and guard < 60:
        guard += 1
        if not _is_question_anchor(qa_sents, i):
            i += 1
            continue
        # 问句可能跨多句：一直向后找到答案开头（或下一个问句候选）为止
        k = i + 1
        answer_start = None
        while k < n and k < i + 10:
            if _ANSWER_START.match(qa_sents[k]['text']):
                answer_start = k
                break
            if k > i + 1 and _is_question_anchor(qa_sents, k):
                break
            k += 1
        if answer_start is None:
            i = k if k > i else i + 1
            continue
        # 答案范围：到下一个问句之前（找不到下一个就到最后）
        j = answer_start + 1
        next_anchor = None
        while j < n:
            if _is_question_anchor(qa_sents, j):
                next_anchor = j
                break
            j += 1
        answer_end = next_anchor if next_anchor is not None else n
        # 末尾的记者铺垫/点名句留给下一问
        while answer_end - 1 > answer_start and (
                _QUESTION_LEAD.match(qa_sents[answer_end - 1]['text'])
                or re.match(r'^[嗯呃啊哦好，,。\s]*(?:谢谢|感谢)[^。！？]{0,10}(?:主持人|提问)[。！!]?\s*$',
                            qa_sents[answer_end - 1]['text'] or '')):
            answer_end -= 1
        # 问句 = 上一段答结束（或开场）到答案开头之前的全部句子（含记者铺垫）
        q_text = _clean_question(qa_sents[cursor:answer_start])
        if _char_len(q_text) < 6:
            # 这个 anchor 只是答句中间的噪声，跳过整段答句，别让下一问把答案当问题
            cursor = answer_end
            i = max(answer_end, i + 1)
            continue
        answer_items = qa_sents[answer_start:answer_end]
        points = _pick_points(answer_items, max_points=3)
        answer_chars = sum(_char_len(it.get('text')) for it in answer_items)
        if len(points) >= 1 and answer_chars >= MIN_QA_ANSWER_CHARS:
            pairs.append({
                'question': q_text,
                'ask_time': qa_sents[i]['start'],
                # 问句实际起点（含记者自我介绍/铺垫句），供说话人角色标注使用
                'question_start_time': qa_sents[cursor]['start'],
                'answer_time': qa_sents[answer_start]['start'],
                'answer_start': answer_start,
                'answers': points,
            })
        # 无论这一组是否可用，都跳过整段答句：cursor 只能前进，不能退回答案中间
        cursor = answer_end
        i = max(answer_end, i + 1)
    return pairs


# ---------------------------------------------------------------- 对外入口
def build_outline(transcriptions, title='', max_chapters=MAX_CHAPTERS):
    """把转写整理成纪要正文结构。

    Returns:
        dict: {
          'chapters': [{'title','start','end','start_text','end_text','bullets':[{'text','time'}]}],
          'qa': [{'question','ask_time','answers':[...]}],
          'qa_start': float or None,
          'usable': bool,
        }
        没有足够转写时 usable=False，调用方退回旧版式。
    """
    sentences = split_sentences(transcriptions)
    text_all = ''.join(s['text'] for s in sentences)
    outline = {'chapters': [], 'qa': [], 'qa_start': None, 'usable': False}
    if _char_len(text_all) < MIN_TRANSCRIPT_CHARS or len(sentences) < 4:
        return outline

    # 1) 找章节边界
    sections = []           # [{'items': [...], 'title': '', 'kind': 'enum'/'plain'/'qa'}]
    current = {'items': [], 'title': '', 'kind': 'plain'}
    qa_start = None
    for index, sent in enumerate(sentences):
        text = sent['text']
        if _QA_START.search(text):
            qa_start = index
            break
        is_enum = _is_enum_boundary(text)
        current_chars = _char_len(''.join(it['text'] for it in current['items']))
        if is_enum and current_chars >= MIN_ENUM_CHAPTER_CHARS:
            sections.append(current)
            current = {'items': [sent], 'title': _enum_title_from(text), 'kind': 'enum'}
        else:
            if not current['items'] and is_enum:
                current['title'] = _enum_title_from(text)
                if current['title']:
                    current['kind'] = 'enum'
            current['items'].append(sent)
    if current['items']:
        sections.append(current)

    if qa_start is not None:
        qa_sents = sentences[qa_start:]
        outline['qa_start'] = qa_sents[0]['start'] if qa_sents else None
        outline['qa'] = build_qa(sentences, qa_start)
        # 问答段落会被单独成章；若没有可用的问答对，仍把这段放进章节正文
        if not outline['qa']:
            sections.append({'items': qa_sents, 'title': '答记者问', 'kind': 'plain'})

    # 2) 过长的章节按衔接度再切；切出来的子段用关键词起标题
    final = []
    for section in sections:
        pieces = _cohesion_split(section['items'], MAX_CHAPTER_CHARS)
        inherited_title = False
        for piece_index, piece in enumerate(pieces):
            text = ''.join(it['text'] for it in piece)
            if _char_len(text) < 40 and final:
                # 太短的小段并入上一章
                final[-1]['items'].extend(piece)
                final[-1]['skip_first'] = False
                continue
            # 列举句自带的主题只有够短才直接当标题（长句里 ASR 错字多，改用关键词）
            title = ''
            if piece_index == 0 and section['title'] and _char_len(section['title']) <= 14:
                title = section['title']
                inherited_title = True
            elif piece_index == 0 and not section['title']:
                title = _intro_title(text)
            if not title:
                title = _keyword_title(text)
            final.append({
                'items': piece,
                'title': title,
                'skip_first': (piece_index == 0 and section.get('kind') == 'enum'),
            })

    # 3) 章节数上限：合并最短的相邻两章（保留前者的标题）
    while len(final) > max_chapters:
        sizes = [_char_len(''.join(it['text'] for it in sec['items'])) for sec in final]
        index = min(range(len(final) - 1), key=lambda k: sizes[k] + sizes[k + 1])
        final[index]['items'].extend(final[index + 1]['items'])
        final.pop(index + 1)

    # 4) 每章提炼要点
    chapters = []
    for sec in final:
        items = sec['items']
        if not items:
            continue
        chars = sum(_char_len(it['text']) for it in items)
        max_points = 2 if chars < 260 else (3 if chars < 520 else 4)
        point_items = items[1:] if sec.get('skip_first') and len(items) > 2 else items
        bullets = _pick_points(point_items, max_points=max_points)
        # 标题过短/为空时用关键词兜底
        title = (sec.get('title') or '').strip()
        if _char_len(title) < 3:
            title = _keyword_title(''.join(it['text'] for it in items))
        chapters.append({
            'title': title,
            'start': items[0]['start'],
            'end': items[-1]['end'],
            'start_text': _fmt_time(items[0]['start']),
            'end_text': _fmt_time(items[-1]['end']),
            'bullets': bullets,
        })
    outline['chapters'] = chapters
    outline['usable'] = bool(chapters or outline['qa'])
    return outline


def build_agenda(outline, topics=None, keywords=None, limit=5):
    """会议议题：优先用章节标题（最贴合内容），否则退回旧的主题标签/关键词。"""
    agenda = []
    for ch in (outline or {}).get('chapters') or []:
        title = (ch.get('title') or '').strip()
        if title and title not in agenda and title != '答记者问':
            agenda.append(title)
        if len(agenda) >= limit:
            break
    if (outline or {}).get('qa'):
        agenda = agenda[:max(1, limit - 1)] + ['答记者问']
    if agenda:
        return agenda
    for topic in topics or []:
        name = topic.get('topic') if isinstance(topic, dict) else str(topic)
        if name and name not in agenda:
            agenda.append(name)
    return agenda[:limit]


def apply_rewritten_points(outline, stored):
    """把后台模型改写并核对过的分章要点套回刚构建的 outline。

    stored 形如 {"version": 1, "chapters": [{"start":..,"end":..,"title":..,
    "bullets":[{"text":..,"time":..}]}]}。按 start/end（误差 ≤0.05s）匹配章节，
    匹配到且 bullets 非空才替换；未匹配的章节保留抽取版。
    返回 (outline, 被替换的章节数)。不修改入参。
    """
    result = dict(outline or {})
    stored_chapters = (stored or {}).get('chapters') if isinstance(stored, dict) else None
    if not stored_chapters or not result.get('chapters'):
        return result, 0
    replaced = 0
    new_chapters = []
    for chapter in result.get('chapters') or []:
        target = None
        for item in stored_chapters:
            if not isinstance(item, dict):
                continue
            try:
                ds = abs(float(item.get('start')) - float(chapter.get('start')))
                de = abs(float(item.get('end')) - float(chapter.get('end')))
            except (TypeError, ValueError):
                continue
            if ds <= 0.05 and de <= 0.05:
                target = item
                break
        bullets = target.get('bullets') if target else None
        valid = []
        for point in bullets or []:
            if not isinstance(point, dict):
                continue
            text = str(point.get('text') or '').strip()
            if not text:
                continue
            entry = {'text': text}
            if point.get('time') is not None:
                entry['time'] = point['time']
            if point.get('time_text') is not None:
                entry['time_text'] = point['time_text']
            valid.append(entry)
        if valid:
            new_chapter = dict(chapter)
            new_chapter['bullets'] = valid
            new_chapters.append(new_chapter)
            replaced += 1
        else:
            new_chapters.append(chapter)
    result['chapters'] = new_chapters
    return result, replaced
