"""
会议纪要要点（会议决定 / 会议要求 / 负责人 / 截止时间）的受约束抽取。

为什么要有这一层：
- 规则版抽取（text_analyzer.extract_meeting_insights）靠关键词句式，口语会议里
  漏得多（历史数据 99 场里只有 1 场抽出非空条目）；
- 直接让大模型“写纪要”又容易编：负责人、时间、决定都可能是模型脑补的。

所以由本地 Qwen 只做“带编号转写行的结构化 JSON 抽取”：每条决定、每条要求
都必须给出 source 行号（方括号里的整数）；本模块再把行号映射回真实句子，校验
文本与原文的重合度、数字一致、负责人与截止时间是否真的出自原文，校验不过就
丢弃。写进纪要的每一条都有时间点、说话人和原文依据，可以人工核对。

对外主要接口：
- extract_structured_items(segments, use_model=True)  纯抽取 + 校验（不写库）
- merge_items(existing, incoming, kind)              与既有条目去重合并
- run_extraction(meeting_id)                          在应用上下文里跑一次并落库
- schedule_extraction(meeting_id)                     后台排队（等纪要改写结束后运行）
- is_extraction_pending(meeting_id)                   前端轮询用
"""
import json
import re
import threading
import time

MAX_DECISIONS = 8
MAX_ACTIONS = 10
MAX_LINES_CHARS = 1200
MAX_CHUNKS = 4
MIN_OVERLAP = 0.55
MIN_TEXT_CHARS = 4
MAX_ITEM_CHARS = 200
EVIDENCE_MAX = 300
MAX_NEW_TOKENS = 512
DUPLICATE_SIMILARITY = 0.5

# 正在后台抽取要点的会议 id
_pending_ids = set()
_pending_lock = threading.Lock()

_CUE_PATTERN = re.compile(
    r'决定|定了|定下来|就这样|同意|通过|拍板|要求|必须|负责|牵头|截止|之前|以前|'
    r'下周|明天|月底|安排|准备|提交|完成|跟进|落实|我来|我们负责'
)
# 候选句线索（比 _CUE_PATTERN 更宽）：整场转写先用规则挑出所有可能含决定/要求的
# 句子（带前后一句上下文），再交给模型只在这些候选里逐块确认。宁可多挑，不要漏。
_CANDIDATE_CUE = re.compile(
    r'决定|定了|定下来|就这样|同意|通过|拍板|要求|必须|负责|牵头|截止|之前|以前|'
    r'下周|明天|月底|安排|准备|提交|完成|跟进|落实|我来|我们负责|交给|交由|请|'
    r'本月底|这个月|下个月|今天|今晚|后天|本周|这周|周[一二三四五六日天]|需要|尽快|'
    r'之前完成|前完成|会后|到时候|届时|记得|别忘了|务必'
)
_CANDIDATE_CHARS = 1800
_PERSON_TITLE = r'(?:总监|经理|主任|部长|老板|组长|主管|书记|主席|院长|校长|科长|处长|局长|老师)'
# 不是人名的常见词（“其中施工准备9个月”里的“施工”不能当负责人）
_OWNER_STOPWORDS = re.compile(
    r'施工|开工|竣工|停工|复工|完工|动工|分工|用工|员工|返工|加工|总结|汇总|总共|总额|总量|总价|'
    r'其中|这个|那个|我们|你们|大家|自己|目前|现在|可以|需要|应该|电工|瓦工|木工|焊工|技工|普工|人工|零工'
)
_OWNER_BEFORE = re.compile(r'(?:由|请|让|叫|安排|交给|交由|找|通知|要求)$')
_OWNER_AFTER = re.compile(r'(?:负责|牵头|跟进|落实|对接|准备|提交|处理|完成|安排|组织|确认|来|你来|你|您|这边|要|需要|务必|尽快)')
_DEADLINE_HINT = re.compile(
    r'今天|明天|后天|今晚|明早|上午|下午|晚上|中午|周[一二三四五六日天]|星期[一二三四五六日天]|礼拜[一二三四五六日天]|'
    r'下周|本周|这周|月初|月中|月底|月末|年底|年初|年中|季度|年度|月|年|号|日|前|之前|以前|截至|截止|尽快|尽早|'
    r'马上|立刻|稍后|随后|回头|晚点|改天|届时|到时候'
)
# 纯工期（“60个月”“9个月”“两周”）不是截止时间
_DEADLINE_ONLY_DURATION = re.compile(
    r'^[0-9零〇一二两三四五六七八九十百千]+个?(?:工作日|周|天|月|年|小时|分钟|秒)$'
)
_LEADING_PREFIX = re.compile(
    r'^(?:会议决定|会议认为|会议要求|经会议研究|决定|要求|确定|明确)[，,：:\s]*'
)
_QUESTION_TAIL = re.compile(r'[？?]\s*$')
# 决定里出现这些疑问/商量口气，说明并没有拍板，宁可漏也不误记
_QUESTION_CUE = re.compile(
    r'[？?]|[吗呢]\s*[。.]?\s*$|有没有|是不是|能不能|可不可以|要不要|会不会|是否|如何|怎么办|为什么'
)
# 主持串场 / 问答 / 汇报介绍：“我来回答折旧的问题”“下面我来介绍一下…”，这些不是要求。
# 真实会议里 Qwen 曾把这类句子当成行动要求（“回答折旧问题”），所以在这里挡掉。
_META_TALK = re.compile(
    r'(?:回答|回应|答复|解释|说明|介绍|汇报|讲|谈|聊|说一下)[^，。；？]{0,10}?'
    r'(?:问题|疑问|提问|第[0-9一二三四五六七八九十]{1,3}个|一下)'
    r'|(?:我|我们|咱们|这边|我这边|我们这边)(?:们|这边)?(?:先|来|再|也)?'
    r'(?:回答|回应|答复|解释|说明|介绍|汇报|讲讲|谈谈|聊聊)'
    r'|(?:问题|提问)[^，。；？]{0,6}?(?:我|我们)(?:来|先)?(?:回答|回应|答复)'
)
# 明确的指令 / 义务口气（“必须提交”“请…负责”“由…负责”）
_STRONG_DIRECTIVE = re.compile(
    r'必须|务必|一定要|千万|记得|别忘了|不要忘了|抓紧|'
    r'(?:要求|安排|通知|请(?!问)|让|叫)\s*[^，。；？]{0,12}?'
    r'(?:负责|牵头|跟进|落实|对接|承办|提交|完成|处理|准备|组织|确认|整改|开展|推进|做好|办理|制定|提供|参加|配合)'
)
# “由王经理负责…”“交给李四牵头…”：有明确承接人的分派
_ASSIGNMENT = re.compile(
    r'(?:由|交给|交由|安排|要求|通知|请(?!问)|让|叫)\s*[^，。；？]{0,12}?'
    r'(?:负责|牵头|跟进|落实|对接|承办|提交|完成|处理|准备|组织|确认|整改|开展|推进|做好|办理|制定)'
)
# “王经理负责…”“李四牵头…”：句首/标点后 人名+承接动词
_NAMED_ASSIGN = re.compile(
    r'(?:^|[，。；、\s])([^，。；？\s]{1,5}?(?:' + _PERSON_TITLE + r'|总|工))\s*'
    r'(?:负责|牵头|跟进|落实|对接|提交|完成|处理|准备|组织|确认)'
)
# 第一/第二人称 + 意愿/情态词：当场承诺（“我这边周五可以出…”）或当面分派（“你明天要交”）
_SELF_SUBJECT = re.compile(
    r'(?:^|[，。；、\s]|由)(?:我|我们|咱们|我方|我这边|我们这边|咱们这边|你|您|你们|各位|大家)'
)
_SELF_MODAL = re.compile(
    r'可以|会(?!议)|能(?!力)|必须|需要|应该|应当|务必|记得|负责|承诺|保证|一定|尽快'
)
# 现场认领的具体动作（“我明天提交报告”），但要排除“在推进/争取完成”这类进行时与意向
_SELF_COMMIT_VERB = re.compile(
    r'(?:可以|会(?!议)|一定|保证|负责|来(?!自)|安排|落实|提交|完成|出(?!来)|做|给|搞定|'
    r'处理|跟进|对接|准备|提供|上线|推进|牵头|承担)'
)
# “我们可以看到 / 您关注到…”：观察、回顾、介绍，不是承诺
_OBSERVATION = re.compile(r'看到|看出|发现|知道|了解到|注意到|关注到|回顾|观察|感受到|认识到')
# 第一人称的当场承诺（负责人兜底时用）
_SELF_COMMIT = re.compile(
    r'(?:^|[，。；、\s]|由)(?:我|我们|咱们|我方|我这边|我们这边|咱们这边)(?:这边|们)?'
    r'[^，。；？]{0,12}?'
    r'(?:可以|会(?!议)|一定|保证|争取|负责|来(?!自)|安排|落实|提交|完成|出|做|给|搞定|处理|跟进|对接|准备|提供|上线|推进|牵头|承担)'
)
# 明确的决议/拍板口气
_DECISION_CUE = re.compile(
    r'决定|(?<![奠规制约固])定了|(?<![规制约])定下来|(?<![规制约])定好|(?<![规制约])定一下|'
    r'就这么定|就这样定|拍板|敲定|议定|(?<!不)确定|'
    r'原则同意|一致同意|审议通过|表决通过|投票通过|一致通过|会议通过|'
    r'(?<![未不待])批准|(?<![未不])同意|'
    r'会议(?:研究|讨论)?明确|形成决议|结论是|就按|就照|按[^，。；？]{2,16}(?:来|执行|办|推进|实施)'
)
# 中文数字 + 量词（两周 / 三个月 / 五天 / 两期 …）：必须原样出现在依据里
_CN_NUMBER = re.compile(
    r'[零〇一二两三四五六七八九十百千]+(?:个)?(?:工作日|周|天|月|年|小时|分钟|人|次|期|项|款|条|份|页|台|套|步|倍)'
)


# ------------------------------------------------------------------ 基础工具


def _clock(seconds):
    try:
        total = int(max(0.0, float(seconds or 0)))
    except (TypeError, ValueError):
        total = 0
    return f'{total // 60:02d}:{total % 60:02d}'


def _as_list(value):
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    return []


def _normalize(text):
    """只保留汉字、字母、数字（小写），用于重合度 / 数字比对。"""
    return re.sub(r'[^\u4e00-\u9fffA-Za-z0-9]', '', str(text or '')).lower()


def _bigrams(text):
    text = _normalize(text)
    if len(text) < 2:
        return {text} if text else set()
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _text_similarity(a, b):
    ga, gb = _bigrams(a), _bigrams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def _clean_item_text(value, limit=MAX_ITEM_CHARS):
    text = ' '.join(str(value if value is not None else '').split())
    text = text.strip().strip('“”"\'「」 ')
    text = _LEADING_PREFIX.sub('', text).strip()
    text = text.rstrip('。；;，, ')
    if len(text) > limit:
        text = text[:limit].rstrip('，,；;、 ') + '…'
    return text


def _is_grounded(text, evidence):
    """文本是否能从原文依据里得到支撑：字符覆盖度够、阿拉伯数字一个不差。"""
    normalized_text = _normalize(text)
    normalized_evidence = _normalize(evidence)
    if len(normalized_text) < MIN_TEXT_CHARS or not normalized_evidence:
        return False
    for number in re.findall(r'\d+(?:\.\d+)?', normalized_text):
        if number not in normalized_evidence:
            return False
    chars = set(normalized_text)
    if not chars:
        return False
    covered = sum(1 for ch in chars if ch in normalized_evidence)
    return covered / len(chars) >= MIN_OVERLAP


# ------------------------------------------------------------------ 转写编号与分块


def build_numbered_lines(sentences):
    """给每句转写编号：[0] [00:12] SPEAKER_00: 内容（编号是原始句子下标）。"""
    lines = []
    for index, sentence in enumerate(sentences or []):
        if not isinstance(sentence, dict):
            continue
        text = ' '.join(str(sentence.get('text') or '').split())
        if not text:
            continue
        speaker = str(sentence.get('speaker') or 'SPEAKER_00')
        lines.append(f'[{index}] [{_clock(sentence.get("start_time"))}] {speaker}: {text}')
    return lines


def _split_lines(lines, max_chars=MAX_LINES_CHARS):
    chunks, current, used = [], [], 0
    for line in lines:
        if current and used + len(line) > max_chars:
            chunks.append(current)
            current, used = [], 0
        current.append(line)
        used += len(line) + 1
    if current:
        chunks.append(current)
    return chunks


def select_candidate_lines(lines, neighbors=1):
    """从整场转写的编号行里，按线索词挑出可能含决定/要求的句子，
    并带上前后各 neighbors 句上下文（负责人、时间常在相邻句）。保留原行号与顺序。"""
    picked = set()
    for pos, line in enumerate(lines or []):
        if _CANDIDATE_CUE.search(line):
            for k in range(pos - neighbors, pos + neighbors + 1):
                if 0 <= k < len(lines):
                    picked.add(k)
    return [lines[i] for i in sorted(picked)]


def select_chunks(lines, max_chars=MAX_LINES_CHARS, max_chunks=MAX_CHUNKS):
    """把编号行切成若干块给模型抽取。

    先用规则挑「候选句」（线索句 + 前后各一句），候选很少时直接整块送；
    没有任何线索句时退回对全部行分块。候选分块超过 max_chunks 时，按块内
    线索词数量取最密的 max_chunks 块，保持原有先后顺序、行号不变。
    """
    candidate_lines = select_candidate_lines(lines)
    source_lines = candidate_lines if candidate_lines else list(lines or [])
    chunks = _split_lines(source_lines, max_chars)
    if len(chunks) <= max_chunks:
        return chunks
    scored = []
    for order, chunk in enumerate(chunks):
        text = '\n'.join(chunk)
        score = len(_CUE_PATTERN.findall(text)) + 2 * len(_CANDIDATE_CUE.findall(text))
        scored.append((score, order, chunk))
    scored.sort(key=lambda item: (-item[0], item[1]))
    picked = scored[:max_chunks]
    picked.sort(key=lambda item: item[1])
    return [chunk for _, _, chunk in picked]


# ------------------------------------------------------------------ 提示词与模型


_SYSTEM_PROMPT = '你是会议纪要抽取助手。只输出一个 JSON 对象，不要任何解释或 Markdown。'

_INSTRUCTION = """下面是从一场会议的完整转写里，按线索词（决定、要求、负责、时间等）挑出的候选句，保留了原始行号、时间和说话人；没有列出的行没有这类线索，不需要处理。
请只抽取【明确形成的决定】和【明确分派的行动要求】，输出 JSON：
{{"decisions":[{{"text":"决定内容","source":行号}}],"actions":[{{"task":"要做的事","owner":"负责人","deadline":"截止时间","source":行号}}]}}
规则：
1. 决定：会议主持人或与会者明确拍板、达成一致或宣布结论（如“就这么定了”“会议同意/通过/决定/要求”）。建议、提问、可能性、寒暄、普通事实陈述一律不算。
2. 工作汇报、业绩数据、已开展或正在推进的工作、政策文件介绍、行业情况说明，都只是陈述事实，不是会议决定。例如“公司顺利完成…投产”“实现利润…”“荣获…奖项”“已组织开展…论证”“积极争取纳入规划”“容量调整正在进行中”都不是决定，绝不能因为句子里有“完成/组织/争取/推进”就输出。
3. 行动要求：只收两类——(a) 会上明确要求某人/某部门去做（如“必须…”“务必…”“由王经理负责…”“请…”“让…”“明天把…交上来”）；(b) 说话人当场承诺自己去做（如“我这边周五可以出…”）。仅表达可能、计划、愿望（“可能需要延期”“争取…”“希望…”）不算。
4. 问答和主持串场不是要求：“我来回答一下这个问题”“下面我来回答第二个问题”“您关注到的折旧问题…”“谢谢”“下一个问题”这类话一律不算；解读政策、解释数据、回答问题本身都不是行动要求。
5. 不要把事实改写成任务：原文只是说“与国网公司和南网公司签订的这个长期供收电合同”“折旧费用减少”，就不能总结成“签订长期供收电合同”“减少折旧”当成要求。task 必须是原文里本来就有的行动/安排，不要写成原文没有的动词短语。
6. source 必须是该决定/要求所依据的那一行的行号（方括号里的整数），decisions 和 actions 的每一项都要有；漏写或写错 source 的条目会被程序直接丢弃。
7. owner：只填该行的说话人编号（如 SPEAKER_01），或该行原文里明确点名、带称谓的人名（如 王经理、李总）；泛指部门、机构、政策主体不算负责人，只负责介绍或回答的人也不算负责人；没有就填 ""。
8. deadline：只填该行原文里明确说出的截止时间（如 周五、下周三、月底、3月15日）；"总工期60个月"这类工期/时长不是截止时间；原文没说就填 ""。
9. 每条内容与原文一致，不要改写数字、人名、时间；同一件事只输出一次。
10. 最多 {max_decisions} 条决定、{max_actions} 条要求；没有就给空数组 []。宁可少抽、漏抽，也不要硬凑；不确定是不是决定或要求时不要输出。
11. 只输出 JSON 对象。

候选句：
{transcript}
"""


def build_extraction_prompt(chunk_lines):
    """单块转写的用户提示词。"""
    return _INSTRUCTION.format(
        max_decisions=MAX_DECISIONS,
        max_actions=MAX_ACTIONS,
        transcript='\n'.join(chunk_lines),
    )


def parse_model_json(raw):
    """从模型输出里解析 JSON：容忍代码围栏、前后解释和尾逗号。"""
    text = str(raw or '').strip()
    if not text:
        return None
    text = re.sub(r'^```(?:json)?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*```\s*$', '', text)
    start = text.find('{')
    end = text.rfind('}')
    if start < 0 or end <= start:
        return None
    candidate = text[start:end + 1]
    for attempt in (candidate, re.sub(r',(\s*[}\]])', r'\1', candidate)):
        try:
            data = json.loads(attempt)
        except Exception:
            continue
        if isinstance(data, dict):
            return data
    return None


def _generate_json(model, tokenizer, prompt):
    """串行调用本地 Qwen 生成一个 JSON 字符串。"""
    import torch

    from modules import text_analyzer

    messages = [
        {'role': 'system', 'content': _SYSTEM_PROMPT},
        {'role': 'user', 'content': prompt},
    ]
    text_prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text_prompt, return_tensors='pt', truncation=True, max_length=2048)
    with text_analyzer._qwen_generate_lock, torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.05,
        )
    return tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)


# ------------------------------------------------------------------ 校验与落位


def _looks_like_person_owner(name):
    """只认人名/称谓，不认普通词、部门/机构泛称（如 省级价格主管部门）。"""
    name = (name or '').strip()
    if not (2 <= len(name) <= 8) or re.fullmatch(r'SPEAKER_\d+', name):
        return False
    if not re.fullmatch(r'[\u4e00-\u9fffA-Za-z]{2,8}', name):
        return False
    if _OWNER_STOPWORDS.search(name):
        return False
    if re.search(r'(部|局|厅|委|办|中心|团队|小组|科|处|室|所|公司|集团|单位|部门|系统|项目|方案|工程|工作|会议|内容|问题|情况|建设|运营|管理|电价|政策)$', name):
        return False
    return bool(re.search(r'(?:' + _PERSON_TITLE + r'|总|工)$', name) or len(name) <= 4)


def _owner_in_assignment_context(name, evidence):
    """人名必须出现在原文中“由/请/交给…人名…”或“人名+负责/跟进/安排…”的指派语境里。"""
    n = _normalize(name)
    if not n or not _looks_like_person_owner(name):
        return False
    text = _normalize(evidence)
    start = text.find(n)
    while start >= 0:
        before = text[max(0, start - 6):start]
        after = text[start + len(n):start + len(n) + 8]
        if _OWNER_BEFORE.search(before) or _OWNER_AFTER.match(after):
            return True
        start = text.find(n, start + 1)
    return False


def _has_self_modal_clause(evidence):
    """同一小句里，第一/二人称后面紧跟意愿词或认领动作，才算当场承诺/分派。

    只在全句里同时出现“我/我们”和“争取/尽快”不算：业绩说明会里
    “……发电目标，我……具体的举措”“我们也在积极的推进，尽量争取……尽快签订”
    都会被误判成承诺。因此要求主语后 10 个字内（且不跨逗号）出现意愿词/认领动作，
    并排除“在推进 / 争取完成 / 希望完成”这类进行时与一厢情愿。
    """
    text = str(evidence or '')
    for match in _SELF_SUBJECT.finditer(text):
        tail = text[match.end():match.end() + 10]
        tail = re.split(r'[，。；！？,;?!]', tail)[0]
        if not tail:
            continue
        if _SELF_MODAL.search(tail):
            return True
        if _SELF_COMMIT_VERB.search(tail):
            if re.search(r'(?:正在|在|一直|也|已经|争取|尽量|希望|努力)[^，。；]{0,5}?'
                         + _SELF_COMMIT_VERB.pattern, tail):
                continue
            return True
    return False


def _has_self_commitment(evidence):
    """这句话里说话人是否在当场承诺/认领一件事（“我这边周五可以出…”）。"""
    return _has_self_modal_clause(evidence)


def _resolve_owner(raw_owner, evidence, sentence_speaker, sentences):
    """负责人：只认说话人编号、原文里处于指派语境的人名，否则留空。

    不认部门/机构泛称（“省级价格主管部门”只是政策里的主语），也不认普通词语
    （“其中施工准备9个月”里的“施工”不是人名）。
    """
    raw = str(raw_owner if raw_owner is not None else '').strip()
    match = re.fullmatch(r'(?:发言人|说话人)\s*(\d+)', raw)
    if match:
        raw = f'SPEAKER_{int(match.group(1)) - 1:02d}'
    if raw in ('我', '我们', '咱们', '我方', '这边', '我这边', '我们这边', '咱们这边'):
        # 模型常把“我这边”当成负责人；它不是具名，按该句发言人归属更稳妥
        # 但只有当场承诺（“我这边周五可以出…”）才归到发言人；介绍/回答不算。
        if _has_self_commitment(evidence):
            return sentence_speaker, 'speaker'
        # 不是我方承诺：继续看这句里有没有“由王经理负责”这类明确分派
        raw = ''
    elif re.fullmatch(r'SPEAKER_\d+', raw):
        # 别的说话人编号在原文里没有依据，不能凭模型指定；只能把承诺归给本句说话人。
        if raw == sentence_speaker and _has_self_commitment(evidence):
            return raw, 'speaker'
        raw = ''
    if raw and len(raw) <= 80 and _owner_in_assignment_context(raw, evidence):
        return raw, 'explicit'
    # 模型没给或给的不是人名：再从原句里找“由/请/交给 + 称谓人名”
    for m in re.finditer(
            r'(?:由|请|让|叫|交给|交由|安排)\s*([\u4e00-\u9fff]{1,3}(?:' + _PERSON_TITLE + r'|总|工))', evidence):
        cand = m.group(1)
        if _looks_like_person_owner(cand):
            return cand, 'explicit'
    # 句首/标点后的“王经理负责…”“李总牵头…”（名字前必须有边界，避免把“然后王经理”当人名）
    for m in re.finditer(
            r'(?:^|[，。；：、\s,;:])([\u4e00-\u9fff]{1,2}(?:' + _PERSON_TITLE + r'|总|工))\s*'
            r'(?:负责|牵头|跟进|落实|对接|准备|提交|处理|完成|安排|组织|确认|来)', evidence):
        cand = m.group(1)
        if _looks_like_person_owner(cand):
            return cand, 'explicit'
    if _has_self_commitment(evidence):
        return sentence_speaker, 'speaker'
    return '', ''


def _filter_deadline(raw, evidence):
    """从候选时间串里只保留原文明确说出、且不是纯工期的截止时间片段。

    例：原文“按7天来排，月底前必须交” → 规则抠出“月底前、7天”，只留“月底前”；
    原文“总工期60个月，其中施工准备9个月” → 全是纯工期，返回空串。
    """
    raw = ' '.join(str(raw or '').split())[:60]
    if not raw:
        return ''
    normalized_evidence = _normalize(evidence)
    tokens = [t.strip() for t in re.split(r'[、,，/及和或]', raw) if _normalize(t)]
    kept = []
    for token in tokens:
        norm = _normalize(token)
        if not norm or norm not in normalized_evidence:
            continue
        if _DEADLINE_ONLY_DURATION.match(norm):
            continue
        if not _DEADLINE_HINT.search(token):
            continue
        kept.append(token)
    return '、'.join(kept)


def _resolve_deadline(raw_deadline, evidence):
    """截止时间：模型给的必须在原句出现且像截止时间，否则用规则从原句里抠并过滤纯工期，抠不到留空。"""
    from modules.text_analyzer import _extract_deadline_text

    raw = ' '.join(str(raw_deadline if raw_deadline is not None else '').split())[:60]
    kept = _filter_deadline(raw, evidence) if raw else ''
    if kept:
        return kept
    fallback = _extract_deadline_text(evidence) or ''
    return _filter_deadline(fallback, evidence) if fallback else ''


def _locate_source(text, sentences, raw_source=None):
    """定位这条内容依据的句子下标。

    先认模型给的 source；为空/越界/对不上原文时，再在全部句子里找最贴合的一行
    （必须通过 _is_grounded：字符覆盖度够、数字一个不差）。找不到返回 None。
    """
    try:
        index = int(raw_source)
    except (TypeError, ValueError):
        index = None
    if index is not None and 0 <= index < len(sentences) and isinstance(sentences[index], dict):
        evidence = ' '.join(str(sentences[index].get('text') or '').split())
        if evidence and _is_grounded(text, evidence):
            return index
    best_index, best_score = None, 0.0
    for idx, sentence in enumerate(sentences or []):
        if not isinstance(sentence, dict):
            continue
        evidence = ' '.join(str(sentence.get('text') or '').split())
        if not evidence or not _is_grounded(text, evidence):
            continue
        score = _text_similarity(text, evidence)
        if score > best_score:
            best_index, best_score = idx, score
    return best_index


def _numbering_matches(text, evidence):
    """时间/数量说法必须原样出现在依据里（“下周五”不能写成原文是“下周三”的话）。"""
    from modules.text_analyzer import _extract_deadline_text

    normalized_evidence = _normalize(evidence)
    tokens = [tok for tok in _extract_deadline_text(text).split('、') if tok]
    tokens += _CN_NUMBER.findall(text)
    for token in tokens:
        if _normalize(token) and _normalize(token) not in normalized_evidence:
            return False
    return True


def _has_named_assignment(text):
    """句中出现“王经理负责 / 李总牵头”这类具名分派，且命中的名字要像人名。

    仅用正则会误把“其中施工准备”里的“工…准备”当成“某工负责”，所以对命中的
    名字再过一遍 _looks_like_person_owner（会排除“施工”等停用词）。
    """
    for match in _NAMED_ASSIGN.finditer(str(text or '')):
        if _looks_like_person_owner(match.group(1)):
            return True
    return False


def _looks_like_decision_sentence(evidence):
    """依据句本身是否像“形成了决议 / 拍了板”。

    Qwen 曾把“2025 年顺利完成…投产”“荣获…奖项”“积极争取纳入规划”这类工作汇报
    当成会议决定；这里要求依据句里确有决议口气（或明确的分派决定），否则整条不要。
    """
    text = str(evidence or '')
    if not text or _QUESTION_CUE.search(text):
        return False
    if _DECISION_CUE.search(text):
        return True
    # “下周三的评审由王经理负责对接…”这类明确分派，也可作为会议决定保留
    return bool(_ASSIGNMENT.search(text) or _has_named_assignment(text))


def _looks_like_action_sentence(evidence):
    """依据句本身是否像“行动要求或当场承诺”。

    业绩陈述、政策解读、问答串场（“我来回答折旧的问题”）即使含完成/签订/减少等词，
    也不算要求；宁可漏，也不要把汇报内容填进“会议要求”表。
    """
    text = str(evidence or '')
    if not text or _META_TALK.search(text):
        return False
    if _STRONG_DIRECTIVE.search(text) or _ASSIGNMENT.search(text) or _has_named_assignment(text):
        return True
    if _OBSERVATION.search(text):
        return False
    return _has_self_modal_clause(text)


def _ground_decision(raw, sentences):
    if not isinstance(raw, dict):
        return None
    text = _clean_item_text(raw.get('text') or raw.get('decision') or raw.get('conclusion')
                            or raw.get('content') or '')
    if len(_normalize(text)) < MIN_TEXT_CHARS or _QUESTION_CUE.search(text):
        return None
    index = _locate_source(text, sentences, raw.get('source'))
    if index is None:
        return None
    sentence = sentences[index]
    evidence = ' '.join(str(sentence.get('text') or '').split())
    if not _is_grounded(text, evidence):
        return None
    if not _numbering_matches(text, evidence):
        return None
    if not _looks_like_decision_sentence(evidence):
        return None
    try:
        moment = round(float(sentence.get('start_time') or 0), 2)
    except (TypeError, ValueError):
        moment = 0.0
    return {
        'text': text,
        'speaker': str(sentence.get('speaker') or ''),
        'time': moment,
        'evidence': evidence[:EVIDENCE_MAX],
        'source': 'qwen',
    }


def _ground_action(raw, sentences):
    if not isinstance(raw, dict):
        return None
    text = _clean_item_text(raw.get('task') or raw.get('text') or raw.get('action')
                            or raw.get('content') or '')
    if len(_normalize(text)) < MIN_TEXT_CHARS or _QUESTION_CUE.search(text):
        return None
    index = _locate_source(text, sentences, raw.get('source'))
    if index is None:
        return None
    sentence = sentences[index]
    evidence = ' '.join(str(sentence.get('text') or '').split())
    if not _is_grounded(text, evidence):
        return None
    if not _numbering_matches(text, evidence):
        return None
    if not _looks_like_action_sentence(evidence):
        return None
    try:
        moment = round(float(sentence.get('start_time') or 0), 2)
    except (TypeError, ValueError):
        moment = 0.0
    speaker = str(sentence.get('speaker') or '')
    owner, owner_source = _resolve_owner(raw.get('owner'), evidence, speaker, sentences)
    deadline = _resolve_deadline(raw.get('deadline'), evidence)
    return {
        'task': text,
        'owner': owner,
        'owner_source': owner_source,
        'deadline': deadline,
        'speaker': speaker,
        'time': moment,
        'evidence': evidence[:EVIDENCE_MAX],
        'source': 'qwen',
    }


def validate_and_ground(data, sentences):
    """把模型给的原始 JSON 落回原文行号，校验不过的丢弃并计数。"""
    decisions, actions, dropped = [], [], 0
    raw_decisions = data.get('decisions') if isinstance(data, dict) else None
    raw_actions = data.get('actions') if isinstance(data, dict) else None
    for raw in raw_decisions if isinstance(raw_decisions, list) else []:
        item = _ground_decision(raw, sentences)
        if item is None:
            dropped += 1
            continue
        if any(_text_similarity(item['text'], other.get('text', '')) >= DUPLICATE_SIMILARITY
               for other in decisions if isinstance(other, dict)):
            continue
        decisions.append(item)
        if len(decisions) >= MAX_DECISIONS:
            break
    for raw in raw_actions if isinstance(raw_actions, list) else []:
        item = _ground_action(raw, sentences)
        if item is None:
            dropped += 1
            continue
        if any(_text_similarity(item['task'], other.get('task') or other.get('text', ''))
               >= DUPLICATE_SIMILARITY
               for other in actions if isinstance(other, dict)):
            continue
        actions.append(item)
        if len(actions) >= MAX_ACTIONS:
            break
    return {'decisions': decisions, 'actions': actions, 'dropped': dropped}


def extract_structured_items(segments, use_model=True):
    """跑一次受约束抽取。返回 {'decisions','actions','dropped','chunks'}；
    模型不可用（未启用 / 加载失败）时返回 None，由调用方保留规则版结果。
    """
    from modules.text_analyzer import _segment_sentences, get_qwen_model, text_models_enabled

    sentences = [s for s in _segment_sentences(segments or []) if isinstance(s, dict)]
    if not sentences:
        return {'decisions': [], 'actions': [], 'dropped': 0, 'chunks': 0}
    if not use_model:
        return None
    if not text_models_enabled():
        return None
    model, tokenizer = get_qwen_model()
    if model is None or tokenizer is None:
        return None

    lines = build_numbered_lines(sentences)
    try:
        from config import Config
        max_chunks = int(getattr(Config, 'EXTRACT_MAX_CHUNKS', 12) or 12)
        max_chars = int(getattr(Config, 'EXTRACT_CHUNK_CHARS', _CANDIDATE_CHARS) or _CANDIDATE_CHARS)
    except Exception:
        max_chunks, max_chars = 12, _CANDIDATE_CHARS
    chunks = select_chunks(lines, max_chars=max_chars, max_chunks=max_chunks)
    merged = {'decisions': [], 'actions': [], 'dropped': 0, 'chunks': len(chunks),
              'invalid_chunks': 0}
    for chunk in chunks:
        prompt = build_extraction_prompt(chunk)
        raw = _generate_json(model, tokenizer, prompt)
        data = parse_model_json(raw)
        if not isinstance(data, dict):
            merged['dropped'] += 1
            merged['invalid_chunks'] += 1
            continue
        grounded = validate_and_ground(data, sentences)
        merged['dropped'] += grounded.get('dropped', 0)
        for kind in ('decisions', 'actions'):
            for item in grounded.get(kind) or []:
                if kind == 'decisions' and len(merged['decisions']) >= MAX_DECISIONS:
                    break
                if kind == 'actions' and len(merged['actions']) >= MAX_ACTIONS:
                    break
                key = 'text' if kind == 'decisions' else 'task'
                if any(_text_similarity(item[key], other.get(key, '')) >= DUPLICATE_SIMILARITY
                       for other in merged[kind]):
                    continue
                merged[kind].append(item)
    return merged


# ------------------------------------------------------------------ 合并与落库


def _coerce_existing(items, kind):
    """旧数据里可能是纯字符串，这里统一成 dict 结构（不改原对象）。"""
    result = []
    for item in _as_list(items):
        if isinstance(item, dict):
            result.append(dict(item))
        elif isinstance(item, str) and item.strip():
            if kind == 'decisions':
                result.append({'text': item.strip()})
            else:
                result.append({'task': item.strip()})
    return result


def merge_items(existing, incoming, kind):
    """与既有条目去重合并：已有的人工/规则条目保留，只补缺失字段；返回 (合并后列表, 新增数)。

    kind: 'decisions' 用 text；'actions' 用 task。
    人工改过（human_edited=True）或已确认的条目不会被模型覆盖，只追加新条目。
    """
    key = 'text' if kind == 'decisions' else 'task'
    limit = MAX_DECISIONS if kind == 'decisions' else MAX_ACTIONS
    merged = _coerce_existing(existing, kind)
    added = 0
    for item in incoming or []:
        if not isinstance(item, dict):
            continue
        value = str(item.get(key) or item.get('text') or '').strip()
        if not value:
            continue
        match = None
        for current in merged:
            other = str(current.get(key) or current.get('text') or '')
            if _text_similarity(value, other) >= DUPLICATE_SIMILARITY:
                match = current
                break
        if match is not None:
            # 同一条：只补缺失的依据字段，不覆盖已有内容
            for field in ('speaker', 'time', 'evidence', 'owner', 'deadline', 'owner_source'):
                if not match.get(field) and item.get(field) not in (None, ''):
                    match[field] = item[field]
            if not match.get('source'):
                match['source'] = 'qwen'
            continue
        if len(merged) >= limit:
            continue
        fresh = dict(item)
        fresh[key] = value
        fresh.setdefault('human_edited', False)
        merged.append(fresh)
        added += 1
    return merged, added


def _has_human_edits(items):
    return any(isinstance(item, dict) and item.get('human_edited') for item in _as_list(items))


def _compliance_payload(meeting_id):
    from models import ComplianceReport

    report = ComplianceReport.query.filter_by(meeting_id=meeting_id).first()
    if not report:
        return None
    raw = report.to_dict()
    return {
        'total_score': raw.get('total_score', 0),
        'score_level': raw.get('score_level', ''),
        'components': raw.get('detailed_scores') or {},
        'missing_points': raw.get('missing_points') or [],
        'risk_keywords': raw.get('risk_keywords') or [],
        'risk_time_markers': raw.get('risk_time_markers') or [],
        'suggestions': raw.get('suggestions') or [],
    }


def run_extraction(meeting_id, use_model=True):
    """在应用上下文里跑一次抽取，合并进 meeting.decisions / action_items 并重写文档。

    返回 dict（统计）或 None（没跑 / 失败）。人工确认（minutes_confirmed_at）或
    任一条目带 human_edited 时，不覆盖已确认/人工改过的那一类。
    """
    try:
        from app import app as flask_app
        from database import db
        from models import Meeting, Transcription
    except Exception as exc:
        print(f'[纪要抽取] 不可用（无法导入应用上下文）: {exc}')
        return None

    try:
        with flask_app.app_context():
            meeting = Meeting.query.get(meeting_id)
            if not meeting:
                return None
            if meeting.minutes_confirmed_at is not None:
                print(f'[纪要抽取] 会议 {meeting_id} 纪要要点已人工确认，跳过自动抽取')
                return {'skipped': 'confirmed'}
            if meeting.status != 'finished':
                return None
            segments = [t.to_dict() for t in
                        Transcription.query.filter_by(meeting_id=meeting_id)
                        .order_by(Transcription.start_time).all()]
            if not segments:
                return None

            result = extract_structured_items(segments, use_model=use_model)
            if result is None:
                print(f'[纪要抽取] 会议 {meeting_id} 大模型不可用，保留规则版要点')
                return None
            chunks_total = int(result.get('chunks') or 0)
            invalid_chunks = int(result.get('invalid_chunks') or 0)
            if chunks_total > 0 and invalid_chunks >= chunks_total:
                print(f'[纪要抽取] 会议 {meeting_id} 模型未返回可解析的结果，保留原要点')
                return None

            changed = False
            counts = {}
            for kind, attr, incoming_key in (
                ('decisions', 'decisions', 'decisions'),
                ('actions', 'action_items', 'actions'),
            ):
                existing = _as_list(getattr(meeting, attr, None))
                incoming = result.get(incoming_key) or []
                if _has_human_edits(existing):
                    counts[kind] = {'added': 0, 'total': len(existing), 'kept': 'human_edited'}
                    continue
                # 模型已按全场候选逐块校验：它的结果为准，替换规则版/上一轮机器条目
                # （规则版会把工期当截止时间、把机构/普通词当负责人，不能让它残留）。
                # 人工确认的会议、带 human_edited 的类别已在上方跳过，不会被覆盖。
                merged, added = merge_items([], incoming, kind)
                if merged != _coerce_existing(existing, kind):
                    setattr(meeting, attr, json.dumps(merged, ensure_ascii=False))
                    changed = True
                counts[kind] = {'added': added, 'total': len(merged)}

            if not changed:
                print(f'[纪要抽取] 会议 {meeting_id} 无新增要点（引用 {len(result["decisions"]) + len(result["actions"])} 处，'
                      f'丢弃 {result["dropped"]} 条）')
                return {'changed': False, 'dropped': result['dropped'], **counts}

            # 本线程从开始到结束要十几分钟，期间摘要/纪要改写线程可能已落库新内容：
            # 先提交抽取结果，再把 meeting 过期重读，写文档时用最新的 summary /
            # minutes_outline / speaker_names，而不是本线程开始时的旧值（实测 116 场
            # 抽取线程写文档时把已改写的第 1 章要点冲回了抽取版）。
            try:
                db.session.commit()
                db.session.expire(meeting)
            except Exception:
                db.session.rollback()

            from modules import minutes_writer

            stored = minutes_writer.write_documents(
                meeting, segments, compliance=_compliance_payload(meeting_id))
            meeting.documents_dir = stored['directory']
            try:
                from modules import db_sync

                db_sync.sync_meeting_items(meeting, commit=False)
            except Exception as exc:
                print(f'[纪要抽取] 同步结构化要点失败（不影响主流程）: {exc}')
            db.session.commit()
            print(f'[纪要抽取] 会议 {meeting_id} 决定 {counts["decisions"]["total"]} 条（新增 {counts["decisions"]["added"]}）'
                  f' / 要求 {counts["actions"]["total"]} 条（新增 {counts["actions"]["added"]}）'
                  f'，引用 {len(result["decisions"]) + len(result["actions"])} 处，丢弃 {result["dropped"]} 条')
            return {'changed': True, 'dropped': result['dropped'], 'chunks': result.get('chunks', 0), **counts}
    except Exception as exc:
        print(f'[纪要抽取] 会议 {meeting_id} 抽取失败（保留原要点）: {exc}')
        return None


# ------------------------------------------------------------------ 后台排队


def is_extraction_pending(meeting_id):
    try:
        key = int(meeting_id)
    except (TypeError, ValueError):
        return False
    with _pending_lock:
        return key in _pending_ids


def mark_pending(meeting_id):
    with _pending_lock:
        _pending_ids.add(int(meeting_id))


def clear_pending(meeting_id):
    with _pending_lock:
        _pending_ids.discard(int(meeting_id))


def schedule_extraction(meeting_id, wait_for_refinement=True, delay=0.0, use_model=True):
    """后台排队抽取要点（默认等纪要正文改写结束后再跑）。返回 True 表示已排队。"""
    try:
        key = int(meeting_id)
    except (TypeError, ValueError):
        return False
    with _pending_lock:
        if key in _pending_ids:
            return False
        _pending_ids.add(key)

    def _worker():
        try:
            try:
                if delay:
                    time.sleep(delay)
                if wait_for_refinement:
                    from modules import minutes_writer

                    # 长会议的分章改写本机 CPU 实测要 23 分钟（73 分钟会议，6 章），
                    # 原先只等 10 分钟就放行，抽取线程拿到的是改写前的旧 outline。
                    # 放宽到 1 小时；最终写文档前还会过期重读，即使超时也不会用旧数据。
                    deadline = time.time() + 3600
                    while minutes_writer.is_refining(key) and time.time() < deadline:
                        time.sleep(0.5)
            except Exception as exc:
                print(f'[纪要抽取] 会议 {key} 等待纪要改写失败（继续抽取）: {exc}')
            run_extraction(key, use_model=use_model)
        finally:
            clear_pending(key)

    try:
        thread = threading.Thread(target=_worker, daemon=True, name=f'minutes-extract-{key}')
        thread.start()
        return True
    except Exception as exc:
        clear_pending(key)
        print(f'[纪要抽取] 后台抽取线程创建失败: {exc}')
        return False
