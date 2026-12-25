"""
文本分析模块
关键词提取、摘要生成、主题分析、情绪分析
使用TF-IDF、TextRank、词性过滤等技术提升精准度
"""
import os
import json
import jieba
import jieba.posseg as pseg
from collections import Counter, defaultdict
import re
import threading
import time
import numpy as np
import math

from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer

_sumy_summarizer = None

def get_sumy_summarizer():
    global _sumy_summarizer
    if _sumy_summarizer is None:
        _sumy_summarizer = LsaSummarizer()
    return _sumy_summarizer


# ========== Qwen2.5 摘要大模型（主模型，推荐） ==========
_qwen_model = None
_qwen_tokenizer = None
_QWEN_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'Qwen2.5-1.5B-Instruct')

# 摘要模型加载锁：启动预热线程和首次请求可能同时进来，没有锁会重复加载
# （一瞬间多吃几 GB 内存，在 16GB 机器上足够把系统逼进内存压缩）。
_qwen_lock = threading.Lock()
# 摘要/纪要的后台改写可能同时发起（两个线程共用同一个 Qwen 模型）：
# CPU 推理并发跑会互相抢线程、都变慢。用一把生成锁把 Qwen 生成串行化，
# 避免「摘要优化」与「纪要改写」两个后台任务同时推理。
_qwen_generate_lock = threading.Lock()

# 摘要生成的 token 上限。
# 最终摘要会被截断到 max_length（默认 300 字符，约 200~220 token），
# 多生成的 token 只会被丢掉 —— 而 CPU 上解码是最慢的一环（实测约 5 token/s，
# 白多生成 100 token 就要多等 20 秒）。
QWEN_MAX_NEW_TOKENS = 220

# 摘要模型的加载精度。
# 模型权重在磁盘上存的是 bfloat16，torch_dtype='auto' 会照抄成 bf16。
# 实测（i7-14650HX + torch 2.12 CPU）：本机 torch 的 bf16 矩阵乘走的是标量实现，
# 1536×1536 矩阵乘 bf16 只有 1.7 GFLOP/s，而 fp32 是 269 GFLOP/s（差 158 倍）——
# 同一段 462 token 的摘要输入，bf16 预填充 33.3s，fp32 只要 5.1s。
# 但 fp32 要占约 6GB（bf16 只有 3GB）：16GB 内存的机器一边跑识别管线一边装 fp32
# 会把系统逼进内存压缩（实测可用内存只剩 287MB、负载 98%），反而更慢
# （摘要 28.6s → 35.5s）。因此默认仍用 bf16；内存宽裕（空闲 ≥8GB）或换机器时，
# 把环境变量 SUMMARY_MODEL_DTYPE 设成 float32 可以快好几倍。
# 动态 int8 量化试过：内存只占 1.5GB、解码 8 token/s，但输出质量明显塌掉
# （把合规培训会议总结成「财务报告中的风险控制」），不可用。
QWEN_LOAD_DTYPE = 'auto'


def _qwen_dtype():
    """摘要模型的加载精度（可用环境变量 SUMMARY_MODEL_DTYPE 覆盖）。"""
    try:
        from config import Config

        value = (getattr(Config, 'SUMMARY_MODEL_DTYPE', None) or QWEN_LOAD_DTYPE)
    except Exception:
        value = QWEN_LOAD_DTYPE
    value = str(value).strip().lower()
    if value in ('', 'auto', 'bf16', 'bfloat16', 'none'):
        return 'auto'
    import torch

    mapping = {
        'float32': torch.float32, 'fp32': torch.float32, '32': torch.float32,
        'float16': torch.float16, 'fp16': torch.float16, 'half': torch.float16,
    }
    return mapping.get(value, 'auto')


def _load_qwen():
    """真正执行加载（调用前需持有 _qwen_lock）。"""
    global _qwen_model, _qwen_tokenizer

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = _qwen_dtype()

    def _from_pretrained(path, local_only):
        """transformers 5.x 用 dtype=，老版本用 torch_dtype=，两个都试。"""
        import torch

        common = dict(local_files_only=local_only)
        if dtype != 'auto':
            try:
                return AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **common)
            except TypeError:
                return AutoModelForCausalLM.from_pretrained(
                    path, torch_dtype=dtype, **common)
        try:
            return AutoModelForCausalLM.from_pretrained(path, dtype=dtype, **common)
        except TypeError:
            return AutoModelForCausalLM.from_pretrained(
                path, torch_dtype=dtype, **common)

    # 优先从本地加载
    if os.path.exists(_QWEN_MODEL_PATH):
        try:
            print(f'[摘要模型] 从本地加载Qwen2.5-1.5B-Instruct（{dtype}）...')
            started = time.time()
            _qwen_tokenizer = AutoTokenizer.from_pretrained(_QWEN_MODEL_PATH, local_files_only=True)
            # 不用 device_map='cpu'：那会挂上 accelerate 的 offload 钩子，
            # 每次前向都多一层 Python 开销（实测解码慢约 5%），纯 CPU 不需要它。
            _qwen_model = _from_pretrained(_QWEN_MODEL_PATH, True)
            _qwen_model.eval()
            print(f"[摘要模型] Qwen2.5加载完成 "
                  f"({sum(p.numel() for p in _qwen_model.parameters())/1e6:.0f}M参数，"
                  f"耗时 {time.time() - started:.1f}s)")
            return _qwen_model, _qwen_tokenizer
        except Exception as e:
            print(f"[摘要模型] 本地加载失败: {e}")

    # 本地没有 Qwen 时再从 HuggingFace 下载（离线环境会快速失败，不影响降级）
    try:
        print("[摘要模型] 本地未找到Qwen2.5，正在从HuggingFace下载（约3GB，首次需较长时间）...")
        model_id = 'Qwen/Qwen2.5-1.5B-Instruct'
        _qwen_tokenizer = AutoTokenizer.from_pretrained(model_id)
        _qwen_model = _from_pretrained(model_id, False)
        _qwen_model.eval()
        print(f"[摘要模型] Qwen2.5下载并加载完成 ({sum(p.numel() for p in _qwen_model.parameters())/1e6:.0f}M参数)")
        return _qwen_model, _qwen_tokenizer
    except Exception as e:
        print(f"[摘要模型] Qwen2.5不可用: {e}")
        _qwen_model = None
        _qwen_tokenizer = None
        return None, None


def get_qwen_model():
    """加载并缓存Qwen2.5-1.5B-Instruct指令模型（幂等，线程安全）。"""
    global _qwen_model, _qwen_tokenizer
    if _qwen_model is not None:
        return _qwen_model, _qwen_tokenizer
    with _qwen_lock:
        if _qwen_model is not None:
            return _qwen_model, _qwen_tokenizer
        return _load_qwen()


def _qwen_summarize(text, max_length=300, facts=None):
    """使用Qwen2.5指令模型生成高质量会议摘要"""
    model, tokenizer = get_qwen_model()
    if model is None:
        return None

    try:
        import torch
        system_prompt = (
            "你是一个专业的会议摘要助手。请根据给定的会议内容，生成一段简洁、准确、"
            "使用第三人称的结构化摘要。要求：1. 使用第三人称叙述，避免'我''我们'等第一人称；"
            "2. 客观概括会议核心内容；3. 语言正式、条理清晰；4. 只输出摘要内容，不要额外解释；"
            "5. 摘要里的数字、单位、人名必须与给定内容一致，不得改写单位或加原文没有的事实。"
        )
        parts = []
        if facts:
            parts.append(f"结构化依据（必须与之一致，不要逐条照抄）：\n{facts}")
        parts.append(f"会议内容：\n{text}")
        parts.append("请生成会议摘要：")
        user_prompt = "\n\n".join(parts)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=2048)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}

        max_new_tokens = min(int(max_length), QWEN_MAX_NEW_TOKENS)

        # inference_mode 比 no_grad 再省一点算子簿记开销
        with _qwen_generate_lock, torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                # 贪心解码：本机是 CPU 推理，旧参数 num_beams=3 + do_sample=True
                # 相当于一次生成跑 3 遍束搜索还要采样，长会议摘要要等好几分钟；
                # 贪心解码对会议摘要这类「忠实复述」任务质量几乎无损，速度提升约 3 倍。
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
            )

            result = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:],
                                      skip_special_tokens=True)
        return result.strip()
    except Exception as e:
        print(f"[摘要模型] Qwen2.5生成失败: {e}")
        return None


# ========== mT5摘要大模型（备选） ==========
_mt5_model = None
_mt5_tokenizer = None

def get_mt5_model():
    """
    加载并缓存mT5摘要大模型（备选方案）。

    只使用本地缓存：模型仓库带 5 次重试，离线环境下每次调用都要白白等十几秒，
    所以这里强制 local_files_only=True —— 本地没有就直接放弃，由调用方降级。
    """
    global _mt5_model, _mt5_tokenizer
    if _mt5_model is not None:
        return _mt5_model, _mt5_tokenizer

    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        model_id = 'csebuetnlp/mT5_multilingual_XLSum'
        print("[摘要模型] 正在加载mT5摘要大模型（仅本地缓存）...")
        _mt5_tokenizer = AutoTokenizer.from_pretrained(
            model_id, legacy=True, local_files_only=True
        )
        _mt5_model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id, local_files_only=True
        )
        _mt5_model.eval()
        print(f"[摘要模型] mT5加载完成 ({sum(p.numel() for p in _mt5_model.parameters())/1e6:.0f}M参数)")
        return _mt5_model, _mt5_tokenizer
    except Exception as e:
        print(f"[摘要模型] mT5不可用（无本地缓存，跳过）: {e}")
        _mt5_model = None
        _mt5_tokenizer = None
        return None, None


# ========== 会议纪要正文（口语 → 规范语 归纳） ==========

# 公文纪要的标准引导语（按公开的公文写作规范分类）：
#   会议流程 —— 会议听取了 / 会议讨论了 / 会议研究了 / 会议审议了
#   观点态度 —— 会议认为 / 会议指出 / 会议明确 / 会议强调 / 会议要求
#   行动决定 —— 会议决定 / 会议号召
MINUTES_LEADINS = (
    '会议听取了', '会议讨论了', '会议研究了', '会议审议了',
    '会议认为', '会议指出', '会议明确', '会议强调', '会议要求',
)
# 纪要正文条数（太少盖不住内容，太多就不叫"要"了）
MINUTES_MIN_ITEMS = 3
MINUTES_MAX_ITEMS = 8
# 单条长度（字）
MINUTES_ITEM_MIN_CHARS = 12
MINUTES_ITEM_MAX_CHARS = 90
# 口语词与口头禅：归纳时要删掉（「唉」「啊」这类从录音里转出来的语气词）
_SPOKEN_FILLERS = (
    '唉', '哎', '啊', '呀', '哦', '嗯', '噢', '呃', '额', '哈',
    '那个', '这个', '那么', '然后', '就是', '其实', '反正', '就是那个',
    '你说', '我跟你说', '这样吧', '这样子', '怎么说呢', '对吧', '是吧',
    '一下', '这边', '那边',
)


def _clean_spoken(text):
    """去掉转写里的语气词与口头禅，保留可用内容。"""
    cleaned = text or ''
    for filler in _SPOKEN_FILLERS:
        cleaned = cleaned.replace(filler, '')
    cleaned = re.sub(r'[，,]{2,}', '，', cleaned)
    cleaned = re.sub(r'^[，,、。\s]+', '', cleaned.strip())
    cleaned = re.sub(r'[，,、]{1}$', '。', cleaned)
    return cleaned.strip()


# 寒暄、客套与无信息内容：归纳时整句丢掉
_SMALLTALK = re.compile(
    r'^(大家好|各位好|你好|您好|谢谢|多谢|再见|拜拜|不客气|没关系|在吗|有空|方便吗|'
    r'早上好|下午好|晚上好|好久不见|辛苦|麻烦您|不好意思|打扰|喂|哎|唉)[，,。！？!?\s]*$'
)
# 客套/无信息片段（出现在句中时按分句剔除）
_SMALLTALK_CLAUSE = re.compile(
    r'(你好|您好|谢谢|多谢|再见|拜拜|不客气|在吗|有没有空|您看您|'
    r'我过来找您|给您先汇报|汇报一下|简单对接|查漏补缺|是吧|对吧|'
    r'就是这个意思|差不多|这样吧|想问|想了解|想请教)'
)
# 疑问句不进讨论要点：纪要写的是结论和事实，问题本身没有信息量
_QUESTION = re.compile(
    r'(吗|呢|怎么样|怎么办|什么情况|什么进度|有没有|是否|是多少|多少|为什么|哪天|谁在|谁负责)'
)


# 人称与口语化表述的规范化：公文里双方用「我方/对方」，不用「我/您」。
# 只做等价替换，不改变事实，因此不需要模型参与也能安全套用。
_PERSON_FIXES = (
    ('现在之前', '此前'), ('我这边', '我方'), ('您这边', '对方'),
    ('给我推荐', '推荐'), ('给我介绍', '介绍'), ('联系您', '与对方对接'),
    ('给您', '为对方'), ('跟您', '与对方'), ('和您', '与对方'),
    ('您看', ''), ('您', '对方'), ('咱们', '双方'), ('我们', '我方'),
    ('我过来找您', '上门对接'), ('过来找您', '上门对接'),
    # 含「我」但不是第一人称的词，先按整体映射掉，避免拆成「我方国」这类错词
    ('我国', '国内'), ('我司', '本公司'), ('我行', '本行'),
    ('自我', '自身'), ('忘我', '忘我'),
    ('我', '我方'), ('平常', '一向'),
)
# 替换后可能出现重复或语病，统一收尾
_AFTER_FIXES = (
    ('对方对方', '对方'), ('我方我方', '我方'), ('双方双方', '双方'),
    ('我方与对方对接对接', '与对方对接'), ('，,', '，'), ('，。', '。'),
    ('我方公司', '本公司'), ('我方是', '我方人员系'), ('对方方', '对方'),
    ('我方方', '我方'), ('本方方', '我方'), ('本方', '我方'),
)
# 单遍替换：按长度从长到短匹配，替换出来的「我方」不会再被下一条规则处理成
# 「我方方」（逐条 str.replace 时，「我们」→「我方」后，「我」的规则会再命中一次）
_PERSON_PATTERN = re.compile(
    '|'.join(re.escape(source) for source, _ in
             sorted(_PERSON_FIXES, key=lambda item: -len(item[0])))
)
_PERSON_MAP = dict(_PERSON_FIXES)


def _normalize_person(text):
    """把第一/第二人称改写成公文里的「我方/对方」。"""
    normalized = _PERSON_PATTERN.sub(lambda match: _PERSON_MAP[match.group(0)], text or '')
    for source, target in _AFTER_FIXES:
        normalized = normalized.replace(source, target)
    normalized = re.sub(r'^[，,、。\s]+', '', normalized)
    normalized = re.sub(r'[，,]{2,}', '，', normalized)
    return normalized


_CN_DIGITS = {
    '零': 0, '〇': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4,
    '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
}
_CN_UNITS = {'十': 10, '百': 100, '千': 1000}
_CN_NUM_CHARS = '零〇一二两三四五六七八九十百千点'


def _cn_number(token):
    """中文数字 → 阿拉伯数字（「六十五」→ 65，「九十二点三」→ 92.3）。"""
    integer, _, decimal = (token or '').partition('点')
    # 逐位读数字（年份、编号，如「二零二三」→ 2023、「一二三」→ 123）：
    # 不含十百千单位且不止一位时，每一位都是数码而不是数位权。
    # 旧实现按「数位权」累加，把「二零二三」算成了 3，导致 Qwen 摘要里
    # 正确的「2023年」被数字一致性校验误判为原文没有 → 摘要被降级。
    if len(integer) >= 2 and all(c in _CN_DIGITS for c in integer):
        digits = ''.join(str(_CN_DIGITS[c]) for c in integer)
        if decimal:
            digits += '.' + ''.join(str(_CN_DIGITS[c]) for c in decimal if c in _CN_DIGITS)
        return digits
    section = 0
    number = 0
    for char in integer:
        if char in _CN_DIGITS:
            number = _CN_DIGITS[char]
        elif char in _CN_UNITS:
            section += (number or 1) * _CN_UNITS[char]
            number = 0
        else:
            return None
    total = section + number
    if decimal:
        digits = ''.join(str(_CN_DIGITS[c]) for c in decimal if c in _CN_DIGITS)
        if not digits:
            return None
        return f'{total}.{digits}'
    return str(total)


def _spoken_to_written(text):
    """
    把口语里的中文数字改写成书面阿拉伯数字（只做等价替换，不改事实）。

    例：「大概在百分之六十五左右」→「约65%」；
    「并发五百时响应一点二秒」→「并发500时响应1.2秒」；「v二点零」→「V2.0」。
    """
    written = text or ''
    written = re.sub(
        rf'百分之([{_CN_NUM_CHARS}]+)',
        lambda match: (_cn_number(match.group(1)) or match.group(1)) + '%',
        written,
    )
    written = re.sub(
        rf'[vV]([{_CN_NUM_CHARS}]+)',
        lambda match: 'V' + (_cn_number(match.group(1)) or match.group(1)),
        written,
    )
    written = re.sub(
        rf'([{_CN_NUM_CHARS}]+)的情况下',
        lambda match: (_cn_number(match.group(1)) or match.group(1)) + '的情况下',
        written,
    )
    written = re.sub(
        rf'([{_CN_NUM_CHARS}]+)(的?)(个月|分钟|小时|秒|天|周|年|月|日|人|位|条|个|次|份|项|台|元|季度)',
        lambda match: (
            (_cn_number(match.group(1)) or match.group(1))
            + match.group(2) + match.group(3)
        ),
        written,
    )
    for source, target in (('pdf', 'PDF'), ('word', 'Word'), ('excel', 'Excel')):
        written = re.sub(rf'(?<![A-Za-z]){source}(?![A-Za-z])', target,
                         written, flags=re.IGNORECASE)
    written = re.sub(r'大概在?(.+?)左右', r'约\1', written)
    written = written.replace('大概', '约').replace('了的', '了')
    return written


# 句首的应声/称呼（「好的，张总，…」「嗯对，李工，…」）：整段去掉后再取要点
_ACK_PREFIX = re.compile(
    r'^(?:好的?|好|嗯+|对|对的|是|行的|可以|没问题|明白|知道了|收到)[，,、\s]*'
    r'(?:[^\s，。,]{1,4}(?:总|工|经理|老师|主任|部长|老板)[，,、\s]*)?'
)
# 单条要点最长保留多少字（超出在分句边界截断）
BULLET_MAX_CHARS = 60


def _condense(sentence, normalize_person=True, max_chars=BULLET_MAX_CHARS):
    """
    把一句口语压成纪要里能用的要点：删应声/称呼/客套，取核心分句，限长。

    例：「好的，张总，目前智能客服V2.0的核心模块开发进度大概在百分之六十五左右，
    意图识别模块已经完成训练和测试，准确率达到了百分之九十二点三。」
    →「智能客服V2.0核心模块开发进度约百分之六十五，意图识别已完成训练测试，准确率92.3%」

    normalize_person=False 用于待办/决议的结构化抽取：那里要保留"我/我们"原话，
    负责人由说话人字段给出，不能把内部会议的人称改成"我方/对方"。
    """
    text = _clean_spoken(sentence)
    if not text:
        return ''
    # 枚举序号（「第二，…」「一是…」）不进入要点/待办正文
    text = re.sub(r'^(?:第[一二三四五六七八九十]+|[一二三四五六七八九十]是)\s*[、，,：:.\s]*',
                  '', text).strip()
    if not text:
        return ''
    # 去掉句首应声与称呼，只保留一次（避免「好的，张总，嗯，对，」这种叠加）
    for _ in range(3):
        stripped = _ACK_PREFIX.sub('', text).strip()
        if stripped == text:
            break
        text = stripped
    if not text:
        return ''
    # 「是的，…」「明白了，…」被应答词规则截掉后，避免留下「的，/了，」碎片。
    text = re.sub(r'^[的了吗呢][，,、\s]+', '', text).strip()
    if not text:
        return ''

    clauses = []
    for clause in re.split(r'[，,。；;！!？?]', text):
        clause = clause.strip()
        if not clause or _SMALLTALK.match(clause) or _SMALLTALK_CLAUSE.search(clause):
            continue
        clauses.append(_spoken_to_written(
            _normalize_person(clause) if normalize_person else clause))
    if not clauses:
        return ''

    # 「今天我方开第四季度项目推进会」→「本次会议召开第四季度项目推进会」
    if normalize_person:
        clauses[0] = re.sub(r'^(今天|这次|本次)?我方(开|召开|组织)(?=[^，。]{2,})',
                            '本次会议召开', clauses[0])

    # 按分句累加，超过长度上限就停（在分句边界截断，不切半句）
    merged = ''
    for clause in clauses:
        candidate = f'{merged}，{clause}' if merged else clause
        if len(candidate) > max_chars and merged:
            break
        merged = candidate
    if len(merged) > max_chars:
        merged = merged[:max_chars].rstrip('，,、') + '等'
    return merged


def _minutes_candidates(text, sentences):
    """
    先用规则挑出「哪些句子值得进纪要」，作为改写对象。

    为什么不让大模型直接生成整篇条目：1.5B 的模型经常只写一条就结束（实测），
    条数不可控。改成「规则挑句 + 模型改写措辞」后条数由规则侧决定，稳定得多，
    模型失败也只是退回规则结果，不会出现半篇纪要。
    """
    picks = []
    leadins = ('会议听取了', '会议认为', '会议指出', '会议强调', '会议明确', '会议讨论了')
    key_sentences = extract_key_sentences_from_list(list(sentences or []),
                                                   top_n=MINUTES_MAX_ITEMS * 3)
    for sentence in key_sentences:
        if len(picks) >= MINUTES_MAX_ITEMS:
            break
        if _QUESTION.search(sentence or ''):
            continue
        condensed = _condense(sentence)
        if len(condensed) < MINUTES_ITEM_MIN_CHARS:
            continue
        if any(_sentence_similarity(condensed, body) > 0.5 for _, body in picks):
            continue
        picks.append((leadins[len(picks) % len(leadins)], condensed))

    if not picks:
        fallback = _coverage_digest('。'.join(sentences or []), sentences, limit=200)
        condensed = _condense(fallback)
        if condensed:
            picks.append(('会议听取了', condensed))
    return picks


# 让模型只做「口语 → 规范语」的逐条改写（条数由规则侧给定，模型不负责取舍）
MINUTES_REWRITE_PROMPT = (
    '你是会议纪要助手。请把下面每条会议发言改写成会议纪要里的**要点**，风格参考飞书妙记：\n'
    '要求：\n'
    '1. 逐条改写，条数与输入完全相同，不合并、不拆分、不新增、不遗漏；\n'
    '2. 每条是一个**要点短语或短句**（15~40 字），删掉寒暄客套、口头禅和重复信息；\n'
    '3. 用第三人称陈述事实与结论，保留人名、单位、产品、时间、数字等事实；\n'
    '4. 不要以「会议听取了」「会议认为」等套话开头，直接写要点；\n'
    '5. 不得添加输入里没有的信息；\n'
    '6. 只输出改写后的条目，每行一条，不要编号、不要标题、不要解释。\n'
    '示例：\n'
    '输入：\n'
    '1. 唉，李总你好，我是中国人寿的小王，之前王总给我推荐联系您。\n'
    '2. 他之前在我这边配置了全家医疗险和重疾险，觉得方案比较实在。\n'
    '3. 我也想跟您对接一下，给您做一份免费的家庭保单体检。\n'
    '输出：\n'
    '中国人寿小王经王总推荐与客户对接\n'
    '客户此前已配置全家医疗险与重疾险，方案认可度较高\n'
    '拟提供一次免费家庭保单体检服务'
)


def _content_words(text):
    """取内容词（长度 > 1 的名词/动词等），用于保真比对。"""
    return {word for word in jieba.lcut(text or '') if len(word) > 1}


def _rewrite_fidelity(rewrite, source):
    """
    改写与原文的内容词重合度。

    为什么必须逐条校验：1.5B 的模型改写着色时会把事实改错 —— 实测出现过
    「小王向李总汇报」被改写成「李总、王总向公司汇报」（方向反了）。
    纪要里事实错比啰嗦严重，所以对不上的条目一律退回规则文本。
    """
    source_words = _content_words(source)
    if not source_words:
        return 1.0
    rewrite_words = _content_words(rewrite)
    if not rewrite_words:
        return 0.0
    return len(source_words & rewrite_words) / len(rewrite_words)


# 采用模型改写的保真度下限（低于此值说明它改跑了，用规则文本）
REWRITE_MIN_FIDELITY = 0.35


def _rewrite_candidates_with_model(pairs):
    """让大模型把规则挑出的句子改写成公文表述；返回逐条结果（未通过校验的为 None）。"""
    if not pairs:
        return None
    model, tokenizer = get_qwen_model()
    if model is None:
        return None
    try:
        listing = '\n'.join(f'{index}. {body}' for index, (_, body) in enumerate(pairs, 1))
        messages = [
            {'role': 'system', 'content': MINUTES_REWRITE_PROMPT},
            {'role': 'user', 'content': f'输入：\n{listing}\n输出：'},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=2048)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        import torch

        with _qwen_generate_lock, torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=len(pairs) * 80 + 40,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.05,
            )
            raw = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:],
                                  skip_special_tokens=True)
        lines = [line.strip() for line in raw.replace('\r', '\n').split('\n')]
        lines = [line for line in lines if line]
        rewritten = []
        for line in lines:
            body = re.sub(r'^(?:[-*•]|\d+[.、)]|[一二三四五六七八九十]+[、.）)])\s*', '', line)
            body = _clean_spoken(body.strip('# 　*'))
            if len(body) < MINUTES_ITEM_MIN_CHARS:
                continue
            if len(body) > MINUTES_ITEM_MAX_CHARS:
                body = body[:MINUTES_ITEM_MAX_CHARS - 1] + '。'
            rewritten.append(body)
        if not rewritten:
            return None

        # 逐条保真校验：条数不齐就按顺序对齐，对不上的条目返回 None（用规则文本）
        results = []
        for index, (_, source) in enumerate(pairs):
            if index >= len(rewritten):
                results.append(None)
                continue
            candidate = rewritten[index]
            fidelity = _rewrite_fidelity(candidate, source)
            numeric = audit_numeric_consistency(candidate, source)
            if fidelity < REWRITE_MIN_FIDELITY:
                print(f'[纪要] 第 {index + 1} 条改写保真度 {fidelity:.2f} 偏低，保留原归纳')
                results.append(None)
            elif not numeric['ok']:
                print(f'[纪要] 第 {index + 1} 条改写数字不一致 {numeric["missing"]}，保留原归纳')
                results.append(None)
            else:
                results.append(candidate)
        accepted = sum(1 for item in results if item)
        print(f'[纪要] 模型改写通过 {accepted}/{len(pairs)} 条')
        return results if accepted >= 1 else None
    except Exception as exc:
        print(f'[纪要] 模型改写失败: {exc}')
        return None


def distill_minutes(text, language='zh', decisions=None, actions=None,
                    keywords=None, max_length=400, use_model=None,
                    segments=None, insights=None, include_provenance=True):
    """
    把会议发言归纳成《会议纪要》正文（公文体分条）。

    纪要的核心是「加工」：口语要转成规范语、只留要点，不能照抄原话
    （公开的公文写作规范里这一步叫「理顺—修改—补删」，例如
     「他说明天上午把材料送过来」要写成「会议要求，于次日上午提交材料」）。

    实现分两层，保证「有模型更好、没模型也能用」：
      1. 规则层：按关键句挑出该进纪要的句子，并压掉寒暄客套与口头禅；
      2. 模型层：把规则挑出的句子逐条改写成「要点短语」（条数不变，模型只负责措辞），
         每条都要过「与原文内容词重合度 + 数字一致性」校验，改跑的条目退回规则文本。

    传入 segments 或 insights 时使用统一结构化链路：
      - 句子保留 speaker / start_time；
      - decisions/actions 由同一份分段文本抽取（见 extract_meeting_insights）；
      - 讨论要点末尾附「（SPEAKER_xx，mm:ss）」来源，便于回查。
      不传 segments 时保留旧的纯文本路径，兼容历史调用与测试。

    use_model=False 时只走规则层（批量补生成历史文档时用，几毫秒一场）。

    Returns:
        要点列表（如 ['中国人寿小王经王总推荐与客户对接', ...]）；无法归纳时返回 None。
    """
    text = (text or '').strip()
    if not text and segments:
        text = ''.join(str(seg.get('text') or '') for seg in segments)
    if len(text) < 20:
        return None

    if use_model is None:
        use_model = text_models_enabled()

    if insights is None and segments:
        insights = extract_meeting_insights(segments, language=language, keywords=keywords)

    items = []
    if insights:
        for point in (insights.get('points') or []):
            body = (point.get('text') or '').strip()
            if not body:
                continue
            items.append({
                'leadin': '会议听取了',
                'source_body': body,
                'speaker': point.get('speaker'),
                'time': point.get('time'),
            })
    else:
        sentences = _smart_segment(text)
        for leadin, body in _minutes_candidates(text, sentences):
            items.append({'leadin': leadin, 'source_body': body,
                          'speaker': None, 'time': None})
    if not items:
        return None

    pairs = [(item['leadin'], item['source_body']) for item in items]
    bodies = _rewrite_candidates_with_model(pairs) if use_model else None

    # 传入的 decisions/actions 与讨论要点做去重（以前这两个参数完全没被使用）。
    # 只有在删完仍保留足够要点时才删，避免把纪要删空。
    fact_texts = [item_text(d) for d in (decisions or [])]
    fact_texts += [item_text(a) for a in (actions or [])]
    if not fact_texts:
        fact_texts = [item_text(d) for d in (insights or {}).get('decisions', [])]
        fact_texts += [item_text(a) for a in (insights or {}).get('actions', [])]
    fact_texts = [f for f in fact_texts if f]

    bullets = []
    for index, item in enumerate(items):
        body = None
        if bodies and index < len(bodies) and bodies[index]:
            body = bodies[index]
            for lead in MINUTES_LEADINS:
                if body.startswith(lead):
                    body = body[len(lead):].lstrip('，,：: ')
                    break
        if not body:
            body = item['source_body']
        body = body.strip().strip('。；; ')
        if not body:
            continue
        if len(body) > MINUTES_ITEM_MAX_CHARS:
            body = body[:MINUTES_ITEM_MAX_CHARS - 1] + '…'
        if include_provenance and (item.get('speaker') or item.get('time') is not None):
            label = item.get('speaker') or ''
            moment = _format_mmss(item.get('time'))
            suffix = '，'.join(part for part in (label, moment) if part)
            if suffix:
                body = f'{body}（{suffix}）'
        bullets.append(body)

    if fact_texts and len(bullets) > 2:
        filtered = [b for b in bullets
                    if not any(_sentence_similarity(b, fact) > 0.9 for fact in fact_texts)]
        if len(filtered) >= max(1, min(2, len(bullets))):
            bullets = filtered

    if not bullets:
        return None
    used_model = sum(1 for item in (bodies or []) if item)
    print(f'[纪要] 归纳出 {len(bullets)} 条要点（其中模型改写 {used_model} 条）')
    return bullets


# ------------------------------------------------------------------ 统一纪要结构化
# 说话人 / 时间戳 / 证据在这里统一进入纪要生成。
# 旧函数（extract_action_items / extract_decisions）保留为纯文本兼容接口；
# 新链路使用 extract_meeting_insights()，一次从带说话人的分句里抽出：
#   decisions（决议）、actions（待办，含负责人/截止时间）、points（讨论要点）。
# 摘要用同一份 insights 作为“结构化依据”，摘要/要点/待办/决议不再各说各话。

def _format_mmss(seconds):
    """秒 → mm:ss，用于要点来源标注。"""
    try:
        total = int(max(0.0, float(seconds or 0)))
    except (TypeError, ValueError):
        total = 0
    return f'{total // 60:02d}:{total % 60:02d}'


def item_text(item):
    """兼容旧字符串条目和新结构化条目（dict）的展示文本。"""
    if isinstance(item, dict):
        return str(item.get('text') or item.get('task') or '').strip()
    return str(item or '').strip()


def _segment_sentences(segments):
    """
    把带说话人/时间的分句再切成句子，保留 speaker、start_time、end_time。

    ASR 有时把一句话切在两个 segment 里（如「保证十」+「二月十五日上线」），
    这里会把前一个没有句末标点的片段与后一个片段合并；跨说话人的同一句也合并，
    但保留 speakers 列表，不丢掉说话人信息。
    """
    sentences = []
    open_sentence = None
    for seg in segments or []:
        if not isinstance(seg, dict):
            continue
        raw_text = str(seg.get('text') or '').strip()
        if not raw_text:
            continue
        speaker = seg.get('speaker_name') or seg.get('speaker') or 'SPEAKER_00'
        try:
            start = float(seg.get('start_time', seg.get('start', 0)) or 0)
        except (TypeError, ValueError):
            start = 0.0
        try:
            end = float(seg.get('end_time', seg.get('end', start)) or start)
        except (TypeError, ValueError):
            end = start
        if end < start:
            end = start

        if open_sentence is not None and start - open_sentence['end_time'] > 5.0:
            sentences.append(open_sentence)
            open_sentence = None

        total = max(1, len(raw_text))
        for match in re.finditer(r'[^。！？!?；;]+[。！？!?；;]?', raw_text):
            piece = match.group(0).strip()
            if not piece:
                continue
            p_start = start + (end - start) * (match.start() / total)
            p_end = start + (end - start) * (match.end() / total)
            closed = bool(re.search(r'[。！？!?；;]\s*$', piece))
            if open_sentence is not None:
                open_sentence['text'] += piece
                open_sentence['end_time'] = round(p_end, 2)
                if speaker not in open_sentence['speakers']:
                    open_sentence['speakers'].append(speaker)
                if closed:
                    sentences.append(open_sentence)
                    open_sentence = None
                continue
            item = {
                'text': piece,
                'speaker': speaker,
                'speakers': [speaker],
                'start_time': round(p_start, 2),
                'end_time': round(p_end, 2),
            }
            if closed:
                sentences.append(item)
            else:
                open_sentence = item
    if open_sentence is not None:
        sentences.append(open_sentence)
    return sentences


def _labeled_transcript(sentences):
    """[mm:ss] SPEAKER：文本 —— 统一结构化/大模型重写使用的输入。"""
    return '\n'.join(
        f"[{_format_mmss(item.get('start_time'))}] {item.get('speaker') or 'SPEAKER_00'}：{item.get('text') or ''}"
        for item in (sentences or []) if (item.get('text') or '').strip()
    )


_NAME_PATTERN = (
    r'[\u4e00-\u9fa5]{1,3}(?:总监|经理|主任|部长|老板|组长|主管|书记|主席|院长|校长|科长|处长|局长|老师|总|工)'
)
_DEPT_PATTERN = (
    r'[\u4e00-\u9fa5]{2,8}(?:委员会|部门|团队|中心|小组|科|处|室|部|组)'
)
_ACTION_VERB_PATTERN = (
    r'(?:完成|提交|提供|组织|准备|上线|对接|同步|优化|调整|落实|跟进|安排|培训|评审|'
    r'整改|确认|补充|部署|测试|修复|更新|梳理|协调|整理|编写|制定|推进|排查|输出|处理|'
    r'联系|沟通|发送|发出|参加|主持|起草|核对|检查|分派|支援|调研|反馈|推动|复用|出)'
)

_FIRST_PERSON_RE = re.compile(
    r'(?:^|[，,。；;]\s*)\s*(?:那|好|行|就)?\s*(?:我们|咱们|我)(?![的国司行方])'
    r'|(?:我们|咱们|我)(?:这边|这边儿|这里|来|会|可以|能|要|负责|准备|打算|计划|需要|先|就|也|再)'
)

# 第一人称要成为“待办”，得有明确的承诺/分工，而不是一句“我们需要/我们应该/我们重视”。
_COMMITMENT_RE = re.compile(
    r'(?:我来|我负责|我会|我将|我这边|我这边儿|我这里|我打算|我计划|我去|我准备|我安排|'
    r'咱们来|咱们会|咱们负责|咱们准备|我们决定|我们安排|我们计划|我们打算|我们负责|'
    r'我们来|我们会|我们将|我们准备)'
)
# 客套、表态、泛泛的落实要求，不应当成待办。
_NON_TASK_STATEMENT_RE = re.compile(
    r'(?:感谢|谢谢|欢迎|辛苦(?:了|大家)?|非常荣幸|很高兴|'
    r'(?:非常|高度|十分|很)(?:重视|关注|认可|肯定)|'
    r'(?:希望|期盼|期待)[^。！？]{0,20}(?:能够|可以|更好地)?(?:理解|完成|支持|配合|取得)?|'
    r'(?:认真落实|严格落实|严格执行|严格遵守|坚决落实|坚决执行|认真执行|贯彻落实)'
    r'(?:这些|本次|本次培训|公司的|各项|相关|培训)?(?:要求|规定|部署|精神|指示)?|'
    r'更好地理解)'
)
# 句首的应答/语气词，例如「是的，我们…」「好的，…」。
_LEADING_RESPONSE_RE = re.compile(
    r'^(?:是的|对的?|好的?|好吧|行吧|可以|明白了?|知道|了解|没问题|嗯+|啊+|哦+)[，,。；;：:\s]+'
)
# 会议开场/议程引导，不是待办动作（即使句尾带了“今天”也不应成为 deadline）。
_MEETING_OPENING_RE = re.compile(
    r'^(?:各位(?:同事|同学|朋友)?(?:大家)?好|各位好|大家(?:好|今天)|'
    r'(?:今天|本次|这次)[^。！？]{0,8}(?:我们)?(?:来)?(?:讨论|召开|举行|进行|开始|培训)|'
    r'(?:欢迎|感谢)(?:大家|各位)?(?:参加|来到|出席)|'
    r'(?:会议|培训)(?:现在|正式)?开始)'
)


def _strip_leading_response(text):
    return _LEADING_RESPONSE_RE.sub('', (text or '').strip()).strip()

_DECISION_CUE = re.compile(
    r'(?:会议|双方|大家|全体|与会人员|一致|我们|咱们)\s*'
    r'(?:决定|同意|赞成|通过|批准|采纳|议定|决议)'
    r'|(?:表决|审议)\s*通过|达成一致|形成决议|一致同意'
    r'|(?:定一下|定下来|定了下来|这么定|就这么定|这么定了|就这么定了|这么办|就这么办|这样定|就这样定|按这个方案|按这个来|按这个办)'
    r'|(?:决定|决议)(?:如下|为|是)[：:]'
    r'|(?:批准了|采纳了)'
)

_ENUM_TOKEN = r'(?:第[一二三四五六七八九十]+|[一二三四五六七八九十]是)'
_ENUM_SPLIT_RE = re.compile(
    r'(?:^|[。！？!?；;，,\s])\s*' + _ENUM_TOKEN
    + r'(?!季度|次|天|周|个月|个|批|阶段|版|轮|条|点|项|部分|步)\s*[、，,：:.\s]*'
)

_IMPLICIT_DECISION = re.compile(
    r'(?:先|就|暂|暂时)?\s*(?:放到|挪到|推迟到|延到|放入|排到|定于)\s*[^。！？]{1,24}'
    r'|(?:调整|改|定)(?:为|成)\s*[^。！？]{1,24}'
    r'|(?:分成|拆成|分为|分)(?:两|三|四|多|二)(?:期|个?阶段|部分)'
    r'|(?:按|按照)\s*(?:这个|此|上述|该)?\s*(?:方案|计划|安排)\s*(?:来|执行|办)'
    r'|(?:从|自)?\s*(?:下周|本周|这周)[一二三四五六日天]?(?:开始|起)\s*[^。！？]{2,}'
)
_SOFT_DECISION = re.compile(
    r'(?:建议|可以考虑|是否|要不要|能不能|可不可以|再讨论|再研究|再议|考虑一下|待定|可能|或许)'
)


def _decision_block_stop(text):
    """决议块何时结束：问题/寒暄/话题切换。"""
    text = (text or '').strip()
    if not text:
        return True
    if re.search(r'[？?]\s*$', text):
        return True
    if _looks_interrogative(text):
        return True
    return bool(re.match(
        r'^(?:好|那好|那就|行|可以|没问题|大家|散会|谢谢|我补充|补充一下|另外|接下来|下面|'
        r'下一个议题|再来看|我们再看)', text))


def _is_decision_leadin(text):
    """「那我们定一下下一步的行动计划」这种只有引导语、没有实际结论的句子。"""
    stripped = _DECISION_CUE.sub('', text or '')
    stripped = re.sub(r'[，,。：:；;！!？?\s]', '', stripped)
    stripped = re.sub(r'(?:下一步的?)?(?:行动)?(?:计划|安排|事项|工作|内容|方案)', '', stripped)
    stripped = re.sub(r'^(?:那|好|行|就|这么|这样|我们|咱们)+', '', stripped)
    return len(stripped) <= 8


def _is_decision_closing(text):
    """「好，那就这么定了」这类确认收尾，不是一条新决议，也不能拿下一句当决议。"""
    text = (text or '').strip()
    if len(text) > 30:
        return False
    return bool(re.search(
        r'(?:那|那就|就)?\s*(?:这么|这样)?\s*(?:(?<!决)定了|定吧|定下来了|定了下来|这么定了|这样定了|这么办吧|就这么办)',
        text))


def _strip_decision_prefix(text):
    return re.sub(
        r'^(?:会议|双方|大家|全体|与会人员|一致|我们|咱们)\s*'
        r'(?:决定|同意|赞成|通过|批准|采纳|议定|明确|要求|决议)[：:，,\s]*',
        '', text or '').strip()


def _split_enumerated_items(text):
    """把「第一，…第二，…第三，…」切成独立条目；没有枚举标记返回空。"""
    matches = list(_ENUM_SPLIT_RE.finditer(text or ''))
    if not matches:
        return []
    items = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        item = (text[match.end():end] or '').strip(' 、，,：:。；;\n')
        if item:
            items.append(item)
    return items


def _add_decision(decisions, text, sentence, evidence=None):
    condensed = _condense(text, normalize_person=False, max_chars=120)
    condensed = _strip_decision_prefix(condensed).strip().strip('。；; ')
    if len(condensed) < 6 or _looks_interrogative(condensed) or _is_decision_leadin(condensed):
        return
    for existing in decisions:
        other = existing.get('text') or ''
        if condensed == other or _sentence_similarity(condensed, other) >= 0.82:
            return
    decisions.append({
        'text': condensed,
        'speaker': sentence.get('speaker'),
        'time': round(float(sentence.get('start_time', 0) or 0), 2),
        'evidence': (evidence or sentence.get('text') or '')[:500],
    })
    if len(decisions) > 8:
        del decisions[8:]


def _extract_decisions_from_sentences(sentences):
    """从带说话人/时间的句子中提取决议，返回 (decisions, 决策句索引)。"""
    decisions = []
    covered = set()
    total = len(sentences)
    index = 0
    while index < total:
        if index in covered:
            index += 1
            continue
        sentence = sentences[index]
        text = sentence.get('text') or ''
        if not _DECISION_CUE.search(text) or _looks_interrogative(text):
            index += 1
            continue
        if _is_decision_closing(text):
            covered.add(index)
            index += 1
            continue

        # 向后找最近的枚举标记；块遇到问题/寒暄就停
        enum_indices = []
        for probe in range(index + 1, min(total, index + 11)):
            probe_text = sentences[probe].get('text') or ''
            if _ENUM_SPLIT_RE.search(probe_text):
                enum_indices.append(probe)
            elif _decision_block_stop(probe_text):
                break

        if enum_indices:
            last = max(enum_indices)
            end = last
            block = sentences[index:end + 1]
            block_text = ''.join(item.get('text') or '' for item in block)
            items = _split_enumerated_items(block_text)
            if items:
                for item in items:
                    # 第一人称的「我周五可以出…」是承诺/待办，不是会议结论；
                    # 它在待办抽取里会以说话人作为负责人出现，避免两边重复。
                    if _FIRST_PERSON_RE.search(item):
                        continue
                    _add_decision(decisions, item, sentence, evidence=item)
                covered.update(range(index, end + 1))
                index = end + 1
                continue

        # 没有枚举：单句决议；如果本句只是引导语，看下一句
        candidate = text
        consumed = 0
        if _is_decision_leadin(text) and index + 1 < total:
            nxt = sentences[index + 1]
            nxt_text = nxt.get('text') or ''
            if (not _decision_block_stop(nxt_text)
                    and not _looks_interrogative(nxt_text)
                    and not _ENUM_SPLIT_RE.search(nxt_text)):
                candidate = nxt_text
                consumed = 1
        _add_decision(decisions, candidate, sentence, evidence=candidate)
        covered.add(index)
        if consumed:
            covered.add(index + 1)
        index += consumed + 1

    # 没有明显表态词、但语义上是「放到下个版本 / 分两期 / 从下周开始」的决定
    for offset, sentence in enumerate(sentences):
        if offset in covered:
            continue
        text = sentence.get('text') or ''
        if not text or _looks_interrogative(text):
            continue
        if not _IMPLICIT_DECISION.search(text) or _SOFT_DECISION.search(text):
            continue
        if _FIRST_PERSON_RE.search(text):
            continue
        _add_decision(decisions, text, sentence, evidence=text)
        covered.add(offset)

    decisions.sort(key=lambda item: item.get('time') or 0)
    return decisions, covered


def _clean_action_text(text, owner=''):
    """把动作句收拾成待办条目：去应声/口头禅/人称前缀，保留时间与对象。"""
    cleaned = _condense(text, normalize_person=False, max_chars=120)
    if not cleaned:
        cleaned = (text or '').strip()
    # 先去掉「是的，/好的，/嗯…」这类应答；否则会留下「的，我们…」这种碎片。
    cleaned = _strip_leading_response(cleaned)
    cleaned = re.sub(r'^[的了吗呢][，,。；;：:\s]*', '', cleaned).strip()
    if owner and cleaned:
        for pattern in (
            rf'^(?:请|由|让|叫|安排|交给)\s*{re.escape(owner)}\s*(?:必须|需要|应当|应该|要)?\s*',
            rf'^{re.escape(owner)}\s*(?:你|您|这边)?\s*(?:必须|需要|应当|应该|要)?\s*',
            rf'由{re.escape(owner)}\s*(?:负责|牵头|跟进)?\s*',
        ):
            cleaned = re.sub(pattern, '', cleaned).strip()
    cleaned = re.sub(
        r'^(?:那|好|行|就)?\s*(?:我们|咱们|我)(?:这边|这边儿|这里)?\s*'
        r'(?:先|就|也|再|会|可以|能|要|来|负责|打算|计划|需要|尽量|争取|务必)?\s*',
        '', cleaned).strip()
    cleaned = re.sub(
        r'(?:今天|本次)的?会议就到这里[，,]?\s*(?:散会|结束)[。！!]?$', '', cleaned).strip()
    cleaned = re.sub(r'(?:就这样|那就这样)[，,]?\s*散会[。！!]?$', '', cleaned).strip()
    return cleaned or (text or '').strip()


def _extract_deadline_text(text):
    """从动作句里提取时间节点（去重，最多两个）。"""
    normalized = _spoken_to_written(text or '')
    patterns = (
        r'(?:本|这|下|下下|上)?周[一二三四五六日天](?:之?前|以前|内)?',
        r'(?:本|这|下|下下)周(?!周?[一二三四五六日天])(?:内|之内|以内|前|之前|以前)?',
        r'(?:今|明|后)天(?:之前|以前|前)?',
        r'\d{1,2}月\d{1,2}[日号](?:之前|以前|前)?',
        r'\d{1,2}月(?:底|初|中)(?:之前|以前|前)?',
        r'(?<![\d一二三四五六七八九十])(?:本|下|这)?月(?:底|初|中)(?:之前|以前|前)?',
        r'\d+(?:\.\d+)?(?:个)?(?:工作日|周|月|天)(?:之内|以内|内|之前|以前|前)?',
        r'(?:尽快|尽早|立刻|马上|随时|稍后|回头|随后)',
    )
    found = []
    for pattern in patterns:
        for match in re.finditer(pattern, normalized):
            value = match.group(0).strip('，,。 ')
            if value and value not in found:
                found.append(value)
    return '、'.join(found[:2])


def _find_explicit_owner(text):
    """找句子中明确写出的负责人（「由王经理负责」「请各部门必须…」）。"""
    text = text or ''
    match = re.search(r'(?:由|请|让|叫|安排|交给)\s*(' + _NAME_PATTERN + '|' + _DEPT_PATTERN + ')', text)
    if match:
        return match.group(1).strip()
    match = re.search(
        r'(' + _NAME_PATTERN + '|' + _DEPT_PATTERN + r')\s*(?:你|您|这边)?\s*'
        r'(?:负责|牵头|跟进|落实|对接|准备|同步|协调|安排|确认|组织|完成|提供|输出|处理|'
        r'排查|修复|更新|整理|编写|制定|推进|测试|提交)',
        text)
    if match:
        return match.group(1).strip()
    match = re.search(
        r'(' + _NAME_PATTERN + '|' + _DEPT_PATTERN + r')\s*(?:需要|必须|应当|应该|务必要?|要)\s*'
        r'[^。！？]{0,16}?' + _ACTION_VERB_PATTERN,
        text)
    if match:
        return match.group(1).strip()
    return ''


def _merge_action_fields(existing, incoming):
    if incoming.get('owner_source') == 'explicit' and existing.get('owner_source') != 'explicit':
        existing['owner'] = incoming.get('owner')
        existing['owner_source'] = 'explicit'
    elif not existing.get('owner') and incoming.get('owner'):
        existing['owner'] = incoming.get('owner')
        existing['owner_source'] = incoming.get('owner_source')
    if not existing.get('deadline') and incoming.get('deadline'):
        existing['deadline'] = incoming.get('deadline')
    if len(incoming.get('task') or '') > len(existing.get('task') or ''):
        existing['task'] = incoming.get('task')
    if not existing.get('evidence') and incoming.get('evidence'):
        existing['evidence'] = incoming.get('evidence')
    if incoming.get('time') is not None and existing.get('time') is None:
        existing['time'] = incoming.get('time')


def _merge_action(actions, action):
    task = action.get('task') or ''
    for existing in actions:
        other = existing.get('task') or ''
        if not task or not other:
            continue
        if task == other or ((task in other or other in task)
                             and min(len(task), len(other)) / max(len(task), len(other), 1) >= 0.6):
            _merge_action_fields(existing, action)
            return
        if _sentence_similarity(task, other) >= 0.8:
            _merge_action_fields(existing, action)
            return
    actions.append(action)


def _extract_actions_from_sentences(sentences):
    """从带说话人/时间的句子中提取待办（负责人来自说话人或显式人名）。"""
    actions = []
    for index, sentence in enumerate(sentences):
        text = _strip_leading_response(sentence.get('text') or '')
        if not text or _looks_interrogative(text):
            continue
        if _MEETING_OPENING_RE.search(text):
            continue
        if re.search(r'我(?:先)?(?:补充|提|说|讲|介绍)(?:一点|一下|一句|几句)', text):
            continue
        if '建议' in text and not re.search(
                r'(?:我来|我负责|我会|我们(?:来|会|将|负责)|我决定|我们决定|同意|就这么定)', text):
            continue

        owner = _find_explicit_owner(text)
        owner_source = 'explicit' if owner else ''
        if not owner:
            if not _FIRST_PERSON_RE.search(text):
                continue
            if (re.search(r'(?:已经|已完成|完成了|之前|刚才|上次|昨天|上周|目前|现在|截至)', text)
                    and not re.search(r'(?:下周|本周|这周|明天|今天|月底|周[一二三四五六日天]|'
                                      r'计划|打算|会|要|可以|需要|我来|我负责)', text)):
                continue
            if (re.search(r'(?:我觉得|我认为|我看|我希望|我猜|我担心)', text)
                    and not re.search(r'(?:我来|我负责|我会|我们(?:来|会|将|负责|打算|计划|需要)|我要|我必须)', text)):
                continue
            owner = sentence.get('speaker') or '待确认'
            owner_source = 'speaker'

        if not re.search(_ACTION_VERB_PATTERN, text):
            continue

        task = _clean_action_text(text, owner if owner_source == 'explicit' else '')
        if not task or len(task) < 4:
            continue
        deadline = _extract_deadline_text(task)
        # 第一人称来源但没有明确时间：必须有承诺/分工措辞，且不能只是客套表态。
        if owner_source == 'speaker' and not deadline:
            if not _COMMITMENT_RE.search(text):
                continue
            if _NON_TASK_STATEMENT_RE.search(text):
                continue
        action = {
            'task': task,
            'owner': owner,
            'owner_source': owner_source,
            'deadline': deadline,
            'speaker': sentence.get('speaker'),
            'time': round(float(sentence.get('start_time', 0) or 0), 2),
            'evidence': text,
        }
        _merge_action(actions, action)

    actions.sort(key=lambda item: item.get('time') or 0)
    return actions[:10]


def _select_discussion_points(sentences, decisions, actions, keywords=None, max_points=None):
    """从同一批句子里挑讨论要点，保留 speaker/time；避开决议/待办重复。"""
    if not sentences:
        return []
    texts = [item.get('text') or '' for item in sentences]
    total_seconds = max((item.get('end_time') or 0) for item in sentences)
    if max_points is None:
        max_points = min(12, max(8, 8 + int(total_seconds // 300)))
    global_key_texts = extract_key_sentences_from_list(texts, top_n=max_points * 3)
    # 时间覆盖：整场会均分若干时间桶，每桶至少放一个要点候选，避免 TextRank 只选前半场
    bucket_firsts = []
    if total_seconds >= 60 and len(sentences) >= 8:
        bucket_count = min(4, max(2, max_points // 2))
        for bucket in range(bucket_count):
            start_t = total_seconds * bucket / bucket_count
            end_t = total_seconds * (bucket + 1) / bucket_count
            indexes = []
            for idx, item in enumerate(sentences):
                start = item.get('start_time') or 0
                if (bucket == bucket_count - 1 and start >= start_t) or start_t <= start < end_t:
                    indexes.append(idx)
            if not indexes:
                continue
            bucket_sentences = [texts[idx] for idx in indexes]
            picked = extract_key_sentences_from_list(
                bucket_sentences, top_n=min(2, len(bucket_sentences)))
            if picked:
                bucket_firsts.append(picked[0])
    top_texts = bucket_firsts + global_key_texts
    by_text = {}
    for index, text in enumerate(texts):
        by_text.setdefault(text, []).append(index)
    fact_texts = [item_text(d) for d in (decisions or [])]
    fact_texts += [item_text(a) for a in (actions or [])]
    fact_texts = [fact for fact in fact_texts if fact]

    points = []
    used_indices = set()
    for text in top_texts:
        if len(points) >= max_points:
            break
        candidates = by_text.get(text) or []
        chosen = next((idx for idx in candidates if idx not in used_indices), None)
        if chosen is None:
            continue
        sentence = sentences[chosen]
        raw = sentence.get('text') or ''
        if _looks_interrogative(raw) or _is_decision_leadin(raw) or _is_decision_closing(raw):
            continue
        body = _condense(raw)
        if len(body) < MINUTES_ITEM_MIN_CHARS:
            continue
        if any(_sentence_similarity(body, point['text']) > 0.5 for point in points):
            continue
        if fact_texts and any(_sentence_similarity(body, fact) > 0.75 for fact in fact_texts):
            continue
        points.append({
            'text': body,
            'speaker': sentence.get('speaker'),
            'time': sentence.get('start_time'),
            'evidence': raw,
        })
        used_indices.add(chosen)

    if not points:
        for sentence in sentences:
            if len(points) >= min(max_points, 3):
                break
            raw = sentence.get('text') or ''
            if _looks_interrogative(raw):
                continue
            body = _condense(raw)
            if len(body) >= MINUTES_ITEM_MIN_CHARS:
                points.append({
                    'text': body,
                    'speaker': sentence.get('speaker'),
                    'time': sentence.get('start_time'),
                    'evidence': raw,
                })
    points.sort(key=lambda point: point.get('time') or 0)
    return points


def extract_meeting_insights(segments, language='zh', keywords=None, max_points=None):
    """
    从带说话人/时间的分句里一次抽出统一结构：
        sentences  —— 合并后的句子（speaker/start_time/end_time）
        decisions  —— 决议（text/speaker/time/evidence）
        actions    —— 待办（task/owner/owner_source/deadline/speaker/time/evidence）
        points     —— 讨论要点（text/speaker/time/evidence）
        labeled_text —— 带时间和说话人的完整文本（供大模型/调试使用）
    """
    sentences = _segment_sentences(segments or [])
    if not sentences:
        return {'sentences': [], 'decisions': [], 'actions': [], 'points': [],
                'labeled_text': ''}
    decisions, decision_indices = _extract_decisions_from_sentences(sentences)
    actions = _extract_actions_from_sentences(sentences)
    points = _select_discussion_points(sentences, decisions, actions,
                                       keywords=keywords, max_points=max_points)
    return {
        'sentences': sentences,
        'decisions': decisions,
        'actions': actions,
        'points': points,
        'labeled_text': _labeled_transcript(sentences),
    }


# ------------------------------------------------------------------ 数字/单位一致性

def _audit_number_text(text):
    """把中文数字改写成阿拉伯数字，并统一「百分之65 / 65%」。"""
    normalized = _spoken_to_written(text or '')
    normalized = re.sub(
        r'百分之\s*([零〇一二两三四五六七八九十百千点]+)',
        lambda match: (_cn_number(match.group(1)) or match.group(1)) + '%',
        normalized)
    normalized = re.sub(r'百分之\s*(\d+(?:\.\d+)?)', r'\1%', normalized)
    return normalized


def _audit_number_tokens(text):
    normalized = _audit_number_text(text)
    tokens = []
    for match in re.finditer(r'(?<![A-Za-z0-9])[Vv]\s*(\d+(?:\.\d+)+)', normalized):
        tokens.append('v' + match.group(1))
    unit_pattern = re.compile(
        r'(\d+(?:\.\d+)?)\s*(万|亿)?\s*'
        r'(个月|分钟|小时|秒|天|周|月|年|日|号|人|位|条|个|次|份|项|台|元|期|%|GB|MB|KB|星期|季度)')
    for match in unit_pattern.finditer(normalized):
        if match.start() > 0 and normalized[match.start() - 1] == '第' and match.group(3) != '季度':
            continue
        value = float(match.group(1))
        multiplier = match.group(2)
        if multiplier == '万':
            value *= 10000
        elif multiplier == '亿':
            value *= 100000000
        unit = match.group(3)
        if unit == '号':
            unit = '日'
        elif unit == '星期':
            unit = '周'
        if unit == '年' and value.is_integer():
            # 两位数年份补全为四位数：「二三年」（口语里指 2023）与「2023年」等价
            year = int(value)
            if 10 <= year < 100:
                year = 2000 + year if year < 70 else 1900 + year
            number = str(year)
        else:
            number = f'{value:.10g}'
        tokens.append(f'{number}{unit}')
    return tokens


def audit_numeric_consistency(generated, source):
    """
    检查生成文本里出现的数字/单位是否都能在原文中找到。

    只做“生成文本 ⊆ 原文数字”的保守校验：例如原文「七天」生成「七周」会被拦下；
    不要求原文所有数字都被摘要覆盖。返回 {'ok', 'missing', 'generated', 'source'}。
    """
    generated_tokens = _audit_number_tokens(generated)
    source_tokens = set(_audit_number_tokens(source))
    missing = []
    for token in generated_tokens:
        if token not in source_tokens and token not in missing:
            missing.append(token)
    return {
        'ok': not missing,
        'missing': missing,
        'generated': generated_tokens,
        'source': sorted(source_tokens),
    }


def _audit_time_tokens(text):
    """
    提取「时刻 / 星期」这类时间表述，用于核对摘要句有没有把不同位置的
    时间拼错（「上午九点」写成「下午三点」、「周三」写成「周四」）。
    日期与时长由 _audit_number_tokens 负责（年/月/日/季度/小时…）。
    单独的「N点」有歧义（「三点意见」），没有时段词或分钟/刻时不当作时刻。
    """
    normalized = _spoken_to_written(text or '')
    tokens = []
    clock = re.compile(
        r'(凌晨|早上|早晨|上午|中午|下午|傍晚|晚上|夜里|今晚|明晚|明早)?\s*'
        r'(\d{1,2}|[零〇一二两三四五六七八九十]{1,3})\s*[点时時]'
        r'\s*(半|一刻|三刻|\d{1,2}\s*分?)?')
    for match in clock.finditer(normalized):
        period, hour_raw, extra = match.group(1), match.group(2), (match.group(3) or '').strip()
        if not period and not extra:
            continue
        try:
            hour = int(hour_raw) if hour_raw.isdigit() else int(_cn_number(hour_raw) or -1)
        except Exception:
            continue
        if hour < 0 or hour > 24:
            continue
        extra = re.sub(r'\s+', '', extra).replace('分', '')
        if extra.isdigit():
            extra = str(int(extra))
        tokens.append(f'{(period or "")}{hour}点{extra}')
    for match in re.finditer(
            r'(凌晨|早上|早晨|上午|中午|下午|傍晚|晚上|夜里|今晚|明晚|明早)?\s*(\d{1,2})[:：](\d{2})',
            normalized):
        tokens.append(f'{(match.group(1) or "")}{int(match.group(2))}点{int(match.group(3))}')
    for match in re.finditer(r'(星期|礼拜|周)([一二三四五六日天])', normalized):
        weekday = {'一': '1', '二': '2', '三': '3', '四': '4', '五': '5',
                   '六': '6', '七': '7', '日': '7', '天': '7'}.get(match.group(2))
        if weekday:
            tokens.append('周' + weekday)
    return tokens


def _summary_facts_from_insights(insights, max_chars=360):
    """把同一份结构化结果压成摘要提示/降级摘要可用的“事实依据”。"""
    if not insights:
        return ''
    parts = []
    decisions = [item_text(d) for d in (insights.get('decisions') or [])]
    decisions = [text for text in decisions if text]
    if decisions:
        parts.append('决议：' + '；'.join(decisions[:4]))
    actions = []
    for action in insights.get('actions') or []:
        if isinstance(action, dict):
            task = item_text(action)
            owner = action.get('owner') or ''
            deadline = action.get('deadline') or ''
            if owner.startswith('SPEAKER_'):
                owner = ''
            meta = '，'.join(part for part in (owner, deadline) if part)
            actions.append(f'{task}（{meta}）' if meta else task)
        elif action:
            actions.append(str(action))
    if actions:
        parts.append('待办：' + '；'.join(actions[:4]))
    points = [str(p.get('text') or '') for p in (insights.get('points') or [])]
    points = [text for text in points if text]
    if points:
        parts.append('要点：' + '；'.join(points[:4]))
    return '\n'.join(parts)[:max_chars]


# 实体覆盖判据的样本量下限与阈值。
# 抽象式摘要本来就会引入原文没有的表达（「介绍」「对接」「确保」…），
# 所以词覆盖率只能作为**粗筛**，而且必须样本足够才有意义：
# 实测一段 166 字的通话，摘要里 3 字以上实体只有 3 个且都不在原文中，
# ratio 直接冲到 1.0，把一份完全正确的摘要误判成幻觉。
# 因此只在长实体数量达到下限时才做比例判断；否则只依赖更精确的新闻式模板判据。
MIN_ENTITIES_FOR_HALLUCINATION_CHECK = 8
NOVEL_ENTITY_RATIO = 0.6
ENTITY_MIN_LENGTH = 3


def _is_hallucinated(summary, source_text):
    """
    检测摘要是否幻觉（与原文严重不符）。

    判据：
      1. 新闻式模板词出现在摘要里而原文没有（「报道」「记者」「证监会」「《》」「X月X日」）
         → 判定为幻觉。这是精确判据，优先使用。
      2. 摘要中「3 字以上实体」有过多不出现在原文中 → 疑似偏题。
         但仅当这类实体不少于 8 个时才启用：样本太少时比例不可靠，
         会把正常改写误杀（见上面的常量说明）。
    """
    if not summary:
        return True

    news_patterns = [
        r'周[一二三四五六日]\(', r'\d+月\d+日', r'《[^》]+》',
        r'报道', r'网络版', r'记者', r'消息人士',
        r'央行', r'证监会', r'银保监',
    ]
    for p in news_patterns:
        if re.search(p, summary) and p not in source_text:
            return True

    summary_entities = {
        w for w in jieba.lcut(summary)
        if len(w) >= ENTITY_MIN_LENGTH and w not in STOPWORDS_ZH
    }
    if len(summary_entities) < MIN_ENTITIES_FOR_HALLUCINATION_CHECK:
        return False

    source_entities = {
        w for w in jieba.lcut(source_text)
        if len(w) >= ENTITY_MIN_LENGTH and w not in STOPWORDS_ZH
    }
    novel_ratio = len(summary_entities - source_entities) / len(summary_entities)
    if novel_ratio > NOVEL_ENTITY_RATIO:
        print(f'[摘要模型] 实体覆盖过低（{novel_ratio:.0%} 不在原文中），判定为幻觉')
        return True

    return False


def _mt5_summarize(text, max_length=200):
    """使用mT5大模型生成摘要"""
    model, tokenizer = get_mt5_model()
    if model is None:
        return None

    try:
        inputs = tokenizer(text, return_tensors='pt', max_length=512, truncation=True)

        import torch
        with torch.no_grad():
            outputs = model.generate(
                inputs['input_ids'],
                max_length=max_length,
                min_length=30,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,
                length_penalty=1.0,
            )

        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return result.strip()
    except Exception as e:
        print(f"[摘要模型] mT5生成失败: {e}")
        return None


def _mt5_polish_sentences(sentences, source_text):
    """
    使用mT5大模型精炼摘要句子：将口语化句子转为正式书面语
    策略：拼接所有句子一次性生成精炼摘要，比逐句更快更连贯
    """
    model, tokenizer = get_mt5_model()
    if model is None or not sentences:
        return sentences

    import torch

    # 将句子拼接后一次性生成精炼摘要
    combined = '。'.join(sentences)
    if len(combined) < 30:
        return sentences

    try:
        inputs = tokenizer(combined, return_tensors='pt', max_length=512, truncation=True)
        with torch.no_grad():
            outputs = model.generate(
                inputs['input_ids'],
                max_length=200,
                min_length=30,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,
                length_penalty=1.0,
            )
        result = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

        if not result or len(result) < 20:
            return sentences

        # 检测幻觉
        if _is_hallucinated(result, source_text):
            print('[摘要模型] 批量精炼结果疑似幻觉，保留原文')
            return sentences

        # 将精炼结果按句号分句
        refined_sents = [s.strip() for s in re.split(r'[。！？]', result) if s.strip() and len(s.strip()) > 10]

        # 验证：精炼结果的实体覆盖度
        if refined_sents:
            orig_entities = set(w for w in jieba.lcut(combined) if len(w) >= 2 and w not in STOPWORDS_ZH)
            refined_entities = set(w for w in jieba.lcut(result) if len(w) >= 2 and w not in STOPWORDS_ZH)
            overlap = len(orig_entities & refined_entities) / max(len(orig_entities), 1)
            if overlap < 0.15:
                print(f'[摘要模型] 实体覆盖度过低({overlap:.0%})，保留原文')
                return sentences
            print(f'[摘要模型] 批量精炼成功({len(refined_sents)}句, 实体覆盖{overlap:.0%})')
            return refined_sents

        return sentences
    except Exception as e:
        print(f'[摘要模型] 批量精炼失败: {e}')
        return sentences

# 缓存sentence_transformers模型，避免每次分析都重新加载
_sentence_transformer_models = {}

def get_sentence_transformer_model(language='zh'):
    """
    获取缓存的句向量模型。

    统一走 model_registry（本地优先 + local_files_only）：离线环境下不会再向
    HuggingFace 发请求重试，避免每次主题分析都白等十几秒。
    同时该模型与 compliance_checker 共用同一实例，不会重复加载占内存。
    """
    from modules import model_registry

    model_name = 'bge-small-zh-v1.5' if language == 'zh' else 'all-MiniLM-L6-v2'
    if model_name not in _sentence_transformer_models:
        model = model_registry.get_sentence_transformer(language)
        if model is None:
            return None
        _sentence_transformer_models[model_name] = model

    return _sentence_transformer_models[model_name]


_registered_terms = set()
_config_terms_registered = False


def register_domain_terms(words):
    """
    把行业词汇注册进 jieba 词典，让它们不被切碎。

    例如「中国人寿」不注册会被切成「中国」+「人寿」，导致关键词与主题分析
    出现「中国」这种无意义词。词汇来源是配置里的行业词表与知识库关键词
    （即需求里的「行业词汇库」），注册一次即全局生效。
    """
    if not words:
        return
    items = words if isinstance(words, (list, tuple, set)) else str(words).split()
    for word in items:
        word = str(word).strip()
        if len(word) < 2 or word in _registered_terms:
            continue
        try:
            jieba.add_word(word)
            _registered_terms.add(word)
        except Exception:
            continue


def _ensure_domain_terms():
    """
    首次调用时把配置里的行业词汇注册进 jieba。

    用一个独立标志位记录「配置词表是否已注册」，不能拿 _registered_terms 是否为空
    当判断依据——调用方可能先注册了知识库关键词，那会让我们误以为已经注册过配置词表。
    """
    global _config_terms_registered
    if _config_terms_registered:
        return
    _config_terms_registered = True
    try:
        from config import Config

        register_domain_terms(Config.ASR_HOTWORDS)
    except Exception:
        pass


# 停用词表
STOPWORDS_ZH = set([
    '的', '是', '在', '和', '了', '有', '我', '他', '她', '它',
    '这', '那', '什么', '怎么', '为什么', '因为', '所以', '但是',
    '一个', '一些', '这个', '那个', '这些', '那些', '我们', '你们', '他们',
    '可以', '可能', '应该', '需要', '会', '不会', '能', '不能',
    '说', '话', '听', '看', '想', '做', '知道', '觉得', '认为',
    '今天', '明天', '昨天', '现在', '刚才', '然后', '最后', '首先',
    '这个', '那个', '大家', '一下', '一直', '一些', '那么', '其实',
    '可能', '关于', '通过', '进行', '方面', '情况', '这样', '那样',
    '就是', '还是', '或者', '而且', '并且', '以及', '等', '的话',
    '起来', '下来', '出去', '过来', '过去', '回来', '回去',
    '一下', '一些', '一点', '一切', '一边', '一面',
    '它们', '她们', '它们', '自己', '别人', '大家', '咱们', '您们',
    '这里', '那里', '哪里', '到处', '处处',
    '这个', '那个', '这些', '那些', '这样', '那样',
    '什么', '怎么', '怎样', '多少', '为什么', '如何',
    '是', '有', '在', '不', '了', '着', '过', '的', '地', '得',
    '吗', '呢', '吧', '啊', '哦', '嗯', '呀', '哈', '嘿',
    '就', '都', '也', '还', '只', '才', '又', '再', '更', '最',
    '很', '非常', '特别', '十分', '比较', '相当', '极其', '格外',
    '已经', '曾经', '正在', '将要', '即将', '马上', '立刻',
    '没有', '没', '别', '莫', '勿', '休',
])


def extract_keywords(text, top_n=10, language='zh'):
    """
    自动抓取会议核心关键词和高频讨论内容
    改进：使用TF-IDF + 词性过滤，只保留名词、动词、专有名词
    """
    if language == 'zh':
        _ensure_domain_terms()
        # 使用jieba.posseg进行词性标注
        words_with_pos = pseg.lcut(text)

        # 只保留有意义的词性：名词、动词、专有名词
        valid_pos = ['n', 'nr', 'ns', 'nt', 'nz', 'v', 'vn', 'an', 'a', 'i', 'l', 'g']
        
        # 扩展停用词：过滤常见的无意义高频词
        domain_stopwords = set([
            '会议', '内容', '方面', '问题', '事情', '东西', '地方', '时间', '人员',
            '情况', '状态', '方式', '方法', '过程', '结果', '原因', '目的',
            '大家', '各位', '领导', '同事', '今天', '现在', '然后', '觉得',
            '进行', '通过', '关于', '对于', '根据', '按照', '作为', '为了',
            '这个', '那个', '这些', '那些', '这样', '那样', '什么', '怎么',
            # 过滤代词和人称
            '我', '你', '他', '她', '我们', '你们', '他们', '她们',
            '自己', '别人', '本人', '有人',
            # 过滤常见无意义词
            '一般', '有点', '一下', '一些', '一点', '一直', '一定', '一样',
            '可以', '可能', '应该', '会', '不会', '能', '不能',
            '没有', '没什么',
            # 过滤常见人名模式（小名+姓氏）
            '小王', '小张', '小李', '小刘', '小陈', '小杨', '小黄', '小吴',
            '小赵', '小钱', '小孙', '小周', '小徐', '小朱', '小胡', '小郭',
            '小林', '小马', '小罗', '小高', '小郑', '小梁', '小宋', '小唐',
        ])

        filtered_words = []
        for word, pos in words_with_pos:
            if (pos in valid_pos and 
                word not in STOPWORDS_ZH and 
                word not in domain_stopwords and
                len(word) >= 2 and
                re.match(r'[\u4e00-\u9fa5a-zA-Z0-9]+', word)):
                filtered_words.append(word)

        if not filtered_words:
            return []

        # TF-IDF计算
        word_freq = Counter(filtered_words)
        total_words = len(filtered_words)

        # 计算每个词的TF-IDF分数
        # IDF用文档频率近似（这里用词在文中的段落分布）
        sentences = re.split(r'[。！？\n]', text)
        total_sentences = max(len(sentences), 1)
        
        word_doc_freq = defaultdict(int)
        for word in set(filtered_words):
            for sent in sentences:
                if word in sent:
                    word_doc_freq[word] += 1
        
        keywords_with_scores = []
        for word, freq in word_freq.items():
            tf = freq / total_words
            # IDF: 词在多少句子中出现，越集中越重要
            doc_freq = word_doc_freq[word]
            idf = math.log((total_sentences + 1) / (doc_freq + 1)) + 1
            
            tfidf_score = tf * idf
            
            # 词性加权：专有名词和名词权重更高
            pos_bonus = 1.0
            for w, p in words_with_pos:
                if w == word:
                    if p in ['nz', 'nr', 'ns', 'nt']:  # 专有名词
                        pos_bonus = 1.5
                    elif p in ['n', 'vn']:  # 名词
                        pos_bonus = 1.3
                    elif p in ['v']:  # 动词
                        pos_bonus = 1.1
                    break
            
            final_score = tfidf_score * pos_bonus
            keywords_with_scores.append({
                'word': word, 
                'frequency': freq, 
                'score': round(final_score, 4)
            })

        keywords_with_scores.sort(key=lambda x: x['score'], reverse=True)
        return keywords_with_scores[:top_n]

    else:
        text = re.sub(r'[^\w\s]', '', text.lower())
        words = text.split()

        stopwords_en = set([
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'must', 'can', 'shall', 'need', 'dare',
            'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from', 'up',
            'about', 'into', 'over', 'after', 'and', 'but', 'or', 'as', 'if',
            'when', 'than', 'because', 'while', 'although', 'though', 'that',
            'which', 'who', 'whom', 'this', 'these', 'those', 'it', 'its',
            'meeting', 'time', 'people', 'thing', 'something', 'anything',
        ])

        filtered_words = [w for w in words if w not in stopwords_en and len(w) > 2]
        word_freq = Counter(filtered_words)
        keywords = word_freq.most_common(top_n)
        return [{'word': kw, 'frequency': freq, 'score': freq / len(filtered_words)} for kw, freq in keywords]


def _smart_segment(text):
    """
    智能分句：处理无标点或标点不全的中文文本
    优先使用现有标点，不足时基于词汇和模式进行补充分句
    """
    text = text.strip()
    if not text:
        return []
    
    text = text.replace('\n', '。')
    
    raw_sentences = re.split(r'[。！？!?]', text)
    raw_sentences = [s.strip() for s in raw_sentences if s.strip() and len(s.strip()) > 5]
    
    if len(raw_sentences) >= 5:
        return raw_sentences
    
    raw_sentences = re.split(r'[。！？!?；;]', text)
    raw_sentences = [s.strip() for s in raw_sentences if s.strip() and len(s.strip()) > 5]
    
    if len(raw_sentences) >= 5:
        return raw_sentences
    
    raw_sentences = re.split(r'[。！？!?；;，,]', text)
    raw_sentences = [s.strip() for s in raw_sentences if s.strip() and len(s.strip()) > 5]
    
    if len(raw_sentences) >= 5:
        return raw_sentences
    
    sentence_break_words = [
        '我认为', '我觉得', '我建议', '我同意', '我强调', '我补充', '我指出', '我提出',
        '我想', '我打算', '我计划', '我准备', '我希望', '我要求', '我需要', '我必须',
        '另外，', '另外', '还有，', '还有', '对了，', '对了', '除此之外', '除此以外',
        '而且', '但是', '不过', '所以', '因此', '然而', '可是', '却', '反而',
        '第一，', '第一', '第二，', '第二', '第三，', '第三', '第四，', '第四', '第五，', '第五',
        '首先', '其次', '最后', '再次', '最后但并非最不重要',
        '好的，', '好的', '是的，', '是的', '明白，', '明白', '知道了，', '知道了',
        '必须', '要求', '禁止', '需要', '建议', '决定', '同意', '反对', '批准',
        '会议认为', '会议决定', '会议建议', '会议同意', '会议要求',
        '有观点认为', '有观点提出', '有人认为', '有人提出',
        '值得注意的是', '特别需要强调的是', '需要特别指出的是',
        '总而言之', '总的来说', '概括地说', '简单来说',
        '例如', '比如', '比如说', '举例来说', '正如',
        '也就是说', '换句话说', '具体而言', '更具体地说',
        '一方面', '另一方面', '从一方面来看', '从另一方面来看',
        '综上所述', '由此可见', '据此', '基于此',
        '事实上', '实际上', '其实', '本质上',
        '特别是', '尤其是', '更重要的是', '关键在于',
        '今天我们', '今天', '本周', '本月', '今年',
        '我们必须', '我们要求', '我们决定', '我们建议', '我们需要',
        '提醒客户', '提醒大家', '提醒各位',
        '公司', '产品', '项目', '市场', '业务', '技术',
        '发展', '合作', '创新', '管理', '服务', '质量',
        '风险', '合规', '规定', '制度', '政策', '规范',
        '销售', '客户', '市场', '竞争', '价格', '成本',
        '进度', '计划', '安排', '部署', '目标', '任务',
        '问题', '困难', '解决', '处理', '应对', '优化',
        '讨论', '分析', '研究', '评估', '检查', '审核',
        '汇报', '总结', '报告', '进展', '成果', '完成',
        '启动', '推进', '落实', '执行', '实施', '开展',
    ]

    result = []
    for sent in raw_sentences:
        if len(sent) < 50:
            result.append(sent)
            continue
        
        sub_parts = [sent]
        for word in sentence_break_words:
            new_parts = []
            for part in sub_parts:
                if len(part) < 50:
                    new_parts.append(part)
                    continue
                split_parts = re.split(f'(?={re.escape(word)})', part)
                new_parts.extend([p for p in split_parts if p.strip()])
            sub_parts = new_parts
        
        for part in sub_parts:
            part = part.strip('，,、；; ')
            if len(part) > 8:
                result.append(part)

    result = [s for s in result if len(s) > 10]
    
    if len(result) < 3 and len(text) > 100:
        chunk_size = min(120, max(60, len(text) // 5))
        result = []
        for i in range(0, len(text), chunk_size):
            chunk = text[i:i+chunk_size].strip()
            if len(chunk) > 10:
                last_comma = chunk.rfind('，')
                last_period = chunk.rfind('。')
                
                best_split = -1
                if last_period > len(chunk) * 0.3:
                    best_split = last_period
                elif last_comma > len(chunk) * 0.3:
                    best_split = last_comma
                
                if best_split > 20:
                    result.append(chunk[:best_split + 1].strip())
                    remaining = chunk[best_split + 1:].strip()
                    if remaining:
                        result.append(remaining)
                else:
                    result.append(chunk)
    
    result = [s for s in result if len(s) > 8]
    
    return result if result else [text]


def extract_key_sentences_from_list(sentences, top_n=5):
    """
    从句子列表中提取关键句 - 基于TextRank算法
    """
    if len(sentences) <= top_n:
        return sentences

    sentence_words = []
    for sent in sentences:
        words = [w for w in jieba.lcut(sent) if len(w) > 1 and w not in STOPWORDS_ZH]
        sentence_words.append(words)

    n = len(sentences)
    similarity_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            common = len(set(sentence_words[i]) & set(sentence_words[j]))
            shorter = min(len(sentence_words[i]), len(sentence_words[j]))
            if shorter > 0:
                sim = common / shorter
            else:
                sim = 0
            similarity_matrix[i][j] = sim
            similarity_matrix[j][i] = sim

    damping = 0.85
    scores = np.ones(n) / n

    for _ in range(20):
        new_scores = np.zeros(n)
        for i in range(n):
            total_sim = sum(similarity_matrix[i])
            if total_sim > 0:
                for j in range(n):
                    if i != j and similarity_matrix[j][i] > 0:
                        new_scores[i] += (similarity_matrix[j][i] / sum(similarity_matrix[j])) * scores[j]
            new_scores[i] = (1 - damping) / n + damping * new_scores[i]

        if np.sum(np.abs(new_scores - scores)) < 0.001:
            break
        scores = new_scores

    for i in range(n):
        position = i / n
        if position < 0.2:
            scores[i] *= 1.3
        elif position > 0.8:
            scores[i] *= 1.1

    all_text = ''.join(sentences)
    all_keywords = extract_keywords(all_text, top_n=20)
    keyword_set = {kw['word'] for kw in all_keywords}

    for i, sent_words in enumerate(sentence_words):
        keyword_hits = sum(1 for w in sent_words if w in keyword_set)
        if keyword_hits > 0:
            scores[i] *= (1 + keyword_hits * 0.1)

    ranked_indices = sorted(range(n), key=lambda x: scores[x], reverse=True)
    selected_indices = sorted(ranked_indices[:top_n])

    return [sentences[i] for i in selected_indices]


def extract_key_sentences(text, top_n=5, language='zh'):
    """
    提取关键句子 - 基于TextRank算法
    改进：使用句子相似度构建图，通过PageRank迭代计算重要性
    """
    if language == 'zh':
        sentences = re.split(r'[。！？\n]', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 8]
    else:
        sentences = re.split(r'[.!?\n]', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    if len(sentences) <= top_n:
        return sentences

    # 1. 对每个句子分词
    sentence_words = []
    for sent in sentences:
        words = [w for w in jieba.lcut(sent) if len(w) > 1 and w not in STOPWORDS_ZH]
        sentence_words.append(words)

    # 2. 计算句子间的相似度（基于共同词的比例）
    n = len(sentences)
    similarity_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            # Jaccard相似度的改进版：用共同词数 / 较短句子长度
            common = len(set(sentence_words[i]) & set(sentence_words[j]))
            shorter = min(len(sentence_words[i]), len(sentence_words[j]))
            if shorter > 0:
                sim = common / shorter
            else:
                sim = 0
            similarity_matrix[i][j] = sim
            similarity_matrix[j][i] = sim

    # 3. TextRank / PageRank 迭代
    damping = 0.85
    scores = np.ones(n) / n

    for _ in range(20):
        new_scores = np.zeros(n)
        for i in range(n):
            total_sim = sum(similarity_matrix[i])
            if total_sim > 0:
                for j in range(n):
                    if i != j and similarity_matrix[j][i] > 0:
                        new_scores[i] += (similarity_matrix[j][i] / sum(similarity_matrix[j])) * scores[j]
            new_scores[i] = (1 - damping) / n + damping * new_scores[i]

        if np.sum(np.abs(new_scores - scores)) < 0.001:
            break
        scores = new_scores

    # 4. 位置加权：开头和结尾的句子通常更重要
    for i in range(n):
        position = i / n
        if position < 0.2:  # 前20%的句子
            scores[i] *= 1.3
        elif position > 0.8:  # 后20%的句子
            scores[i] *= 1.1

    # 5. 关键词命中加权
    all_keywords = extract_keywords(text, top_n=20, language=language)
    keyword_set = {kw['word'] for kw in all_keywords}

    for i, sent_words in enumerate(sentence_words):
        keyword_hits = sum(1 for w in sent_words if w in keyword_set)
        if keyword_hits > 0:
            scores[i] *= (1 + keyword_hits * 0.1)

    # 6. 选取得分最高的句子，按原文顺序排列
    ranked_indices = sorted(range(n), key=lambda x: scores[x], reverse=True)
    selected_indices = sorted(ranked_indices[:top_n])

    return [sentences[i] for i in selected_indices]


def _is_low_quality_sentence(sentence):
    """判断句子是否为低质量（重复、无意义）"""
    if not sentence or len(sentence) < 5:
        return True
    if re.search(r'(.{2,})\1{2,}', sentence):
        return True
    if re.search(r'(.)\1{3,}', sentence):
        return True
    words = jieba.lcut(sentence)
    unique_ratio = len(set(words)) / max(len(words), 1)
    if unique_ratio < 0.3 and len(words) > 10:
        return True
    return False


def _convert_to_narrative(sentence):
    """
    将单句转换为叙述式第三人称 - 增强版
    """
    if not sentence:
        return ""
    
    text = sentence.strip()
    
    greeting_remove = [
        r'^各位同事大家好[，,。.]?\s*',
        r'^大家好[，,。.]?\s*',
        r'^好的，谢谢大家[，,。.]?\s*',
        r'^谢谢大家[，,。.]?\s*',
        r'^好的[，,。.]\s*',
        r'^嗯[，,。.]\s*',
        r'^对[，,。.]\s*',
        r'^是[，,。.]\s*',
        r'^没错[，,。.]\s*',
        r'^行[，,。.]\s*',
        r'^可以[，,。.]\s*',
        r'^明白了[，,。.]\s*',
        r'^知道了[，,。.]\s*',
    ]
    for pattern in greeting_remove:
        text = re.sub(pattern, '', text)
    
    text = re.sub(r'今天我们来讨论', '会议讨论', text)
    text = re.sub(r'今天我们讨论', '会议讨论', text)
    text = re.sub(r'今天主要讲', '会议主要讨论', text)
    text = re.sub(r'今天主要说', '会议主要讨论', text)
    text = re.sub(r'我有个问题', '有观点提出疑问', text)
    text = re.sub(r'我有个疑问', '有观点提出疑问', text)
    text = re.sub(r'我想问一下', '有观点提出疑问', text)
    text = re.sub(r'我想请教', '有观点提出疑问', text)
    
    text = re.sub(r'^还有[，,，]?\s*', '', text)
    text = re.sub(r'^另外[，,，]?\s*', '', text)
    text = re.sub(r'^而且[，,，]?\s*', '', text)
    text = re.sub(r'^但是[，,，]?\s*', '', text)
    text = re.sub(r'^不过[，,，]?\s*', '', text)
    text = re.sub(r'^那么[，,，]?\s*', '', text)
    text = re.sub(r'^所以[，,，]?\s*', '', text)
    text = re.sub(r'^因此[，,，]?\s*', '', text)
    text = re.sub(r'^因为[，,，]?\s*', '', text)
    text = re.sub(r'^其实[，,，]?\s*', '', text)
    text = re.sub(r'^然后[，,，]?\s*', '', text)
    text = re.sub(r'^接下来[，,，]?\s*', '', text)
    text = re.sub(r'^首先[，,，]?\s*', '', text)
    text = re.sub(r'^其次[，,，]?\s*', '', text)
    text = re.sub(r'^最后[，,，]?\s*', '', text)
    text = re.sub(r'^还有', '', text)
    text = re.sub(r'^另外', '', text)
    text = re.sub(r'^而且', '', text)
    text = re.sub(r'^但是', '', text)
    text = re.sub(r'^不过', '', text)
    text = re.sub(r'^那么', '', text)
    text = re.sub(r'^所以', '', text)
    text = re.sub(r'^因此', '', text)
    text = re.sub(r'^因为', '', text)
    text = re.sub(r'^其实', '', text)
    text = re.sub(r'^然后', '', text)
    text = re.sub(r'^接下来', '', text)
    
    patterns = [
        (r'我们公司', '公司'),
        (r'咱们公司', '公司'),
        (r'我个人认为', '有观点认为'),
        (r'我个人觉得', '有观点认为'),
        (r'我个人建议', '建议'),
        (r'我认为', '有观点认为'),
        (r'我觉得', '有观点认为'),
        (r'我看', '有观点认为'),
        (r'我想', '有观点提出'),
        (r'我建议', '建议'),
        (r'我提议', '提议'),
        (r'我同意', '同意'),
        (r'我不同意', '不同意'),
        (r'我反对', '反对'),
        (r'我支持', '支持'),
        (r'我强调', '强调'),
        (r'我们认为', '会议认为'),
        (r'我们觉得', '会议认为'),
        (r'我们建议', '会议建议'),
        (r'我们提议', '会议提议'),
        (r'我们决定', '会议决定'),
        (r'我们同意', '会议同意'),
        (r'我们反对', '会议反对'),
        (r'我们强调', '会议强调'),
        (r'我们需要', '需要'),
        (r'我们必须', '必须'),
        (r'我们应当', '应当'),
        (r'我们应该', '应该'),
        (r'我们禁止', '禁止'),
        (r'我们要求', '要求'),
        (r'我们明确', '明确'),
        (r'我说', '发言称'),
        (r'他说', '发言称'),
        (r'她说', '发言称'),
        (r'大家说', '参会人员表示'),
        (r'大家认为', '参会人员认为'),
        (r'大家觉得', '参会人员认为'),
        (r'各位同事', '参会人员'),
        (r'各位领导', '参会人员'),
        (r'同事们', '参会人员'),
        (r'大家好', ''),
        # 注意：这里**不要**再放裸代词替换（我 / 我们 / 咱们 / 大家 单独成词）。
        # 旧实现把它们无条件全局替换，把句子改成语义错误的怪句：
        #   「咱们这个方案还是比较实在的」→「参会人员这个方案还是比较实在的」
        #   「他之前在我这边配置了」      →「他之前在发言者这边配置了」
        # 只有「我认为 / 我们建议」这类**短语**才适合改成书面转述；
        # 落单的代词保留原样（属于会议原话引用），比改错更可读。
    ]

    for pattern, replacement in patterns:
        text = re.sub(pattern, replacement, text)

    text = re.sub(r'发言者们', '参会人员', text)
    text = re.sub(r'参会人员参会人员', '参会人员', text)
    text = re.sub(r'发言者发言者', '发言者', text)
    text = re.sub(r'会议会议', '会议', text)
    text = re.sub(r'公司公司', '公司', text)
    text = re.sub(r'[“”"\']', '', text)
    
    text = re.sub(r'([\u4e00-\u9fa5])\1{2,}', r'\1', text)
    text = re.sub(r'([\u4e00-\u9fa5]{2,})\1{1,}', r'\1', text)
    
    text = re.sub(r'，而且', '，', text)
    text = re.sub(r'，不过', '，但', text)
    text = re.sub(r'，那么', '，', text)
    text = re.sub(r'，所以', '，因此', text)
    
    return text.strip()


def _is_quality_sentence(sentence, keywords_set):
    """
    判断句子是否适合作为摘要内容
    过滤掉：纯介绍、纯举例、纯数字描述、寒暄等
    """
    if not sentence or len(sentence) < 15:
        return False
    
    text = sentence
    
    empty_patterns = [
        r'^好的$', r'^谢谢$', r'^大家好$', r'^明白了$', r'^知道了$',
        r'^没问题$', r'^可以$', r'^行$', r'^对$', r'^是$',
        r'还有什么问题', r'没什么问题', r'没了', r'没有了',
        r'散会', r'结束',
    ]
    for p in empty_patterns:
        if re.search(p, text):
            return False
    
    if re.search(r'(比如|例如|举个例子|比方说|就像)', text):
        if len(text) < 30:
            return False
    
    num_chars = len(re.findall(r'[0-9.%]', text))
    if num_chars > 0 and num_chars / len(text) > 0.15 and len(text) < 40:
        return False
    
    if re.search(r'(我叫|我是|他叫|他是|她叫|她是|这位是)', text) and len(text) < 30:
        return False
    
    kw_hits = sum(1 for kw in keywords_set if kw in text)
    if kw_hits == 0 and len(text) < 25:
        return False
    
    return True


def _extract_core_points(sentences, keywords_set, max_points=3):
    """
    从句子中提取核心讨论点
    优先选择：规范性表述（禁止/必须/要求等）、讨论性词汇、关键词命中多的句子
    过滤掉：纯产品介绍、被否定的陈述、举例说明等
    """
    discussion_patterns = [
        r'讨论', r'认为', r'强调', r'指出', r'提出', r'表示', r'觉得',
        r'分析', r'探讨', r'研究', r'关注', r'重视', r'考虑',
        r'问题', r'难点', r'重点', r'核心', r'关键',
        r'会议认为', r'有观点认为', r'发言称', r'参会人员',
    ]
    
    normative_patterns = [
        r'禁止', r'不得', r'必须', r'应当', r'要求', r'严禁',
        r'需要', r'明确', r'强调', r'决定', r'同意', r'反对',
    ]
    
    negative_statement_patterns = [
        r'承诺.*保本', r'承诺.*收益', r'保证.*收益', r'保证.*保本',
        r'绝对安全', r'无风险', r'零风险', r'稳赚不赔',
        r'放心推荐', r'肯定赚', r'一定赚',
    ]
    
    scored = []
    seen = set()
    
    for sent in sentences:
        narrative = _convert_to_narrative(sent)
        if not narrative or len(narrative) < 15:
            continue
        
        key = narrative[:20]
        if key in seen:
            continue
        seen.add(key)
        
        if not _is_quality_sentence(narrative, keywords_set):
            continue
        
        is_negative_statement = False
        for p in negative_statement_patterns:
            if re.search(p, narrative):
                is_negative_statement = True
                break
        
        score = 0
        
        is_normative = False
        for p in normative_patterns:
            if re.search(p, narrative):
                is_normative = True
                score += 5
                break
        
        if not is_normative and is_negative_statement:
            score -= 10
        
        for p in discussion_patterns:
            if re.search(p, narrative):
                score += 2
                break
        
        kw_hits = sum(1 for kw in keywords_set if kw in narrative)
        score += kw_hits
        
        if 20 <= len(narrative) <= 60:
            score += 1
        
        scored.append((narrative, score))
    
    scored.sort(key=lambda x: x[1], reverse=True)
    
    result = []
    for narrative, score in scored:
        if score <= 0:
            continue
        is_dup = False
        for existing in result:
            overlap = len(set(narrative) & set(existing)) / max(len(set(narrative)), 1)
            if overlap > 0.6:
                is_dup = True
                break
            if narrative[:15] in existing or existing[:15] in narrative:
                is_dup = True
                break
        if not is_dup:
            result.append(narrative)
            if len(result) >= max_points:
                break
    
    return result


# 摘要大模型的输入长度上限（字符）。
# 摘要最终只保留 300 字，输入再长也只是被抽样；而 CPU 上预填充慢得离谱
# （bf16 实测约 20ms/token，1600 字≈600 token≈12s；3000 字≈1100 token≈22s+），
# 所以长会议按 1600 字抽样即可覆盖全场，短会议（转写不足 1600 字）不受影响。
COVERAGE_DIGEST_LIMIT = 1600


def _coverage_digest(text, sentences, limit=None):
    """
    为摘要大模型准备「覆盖全文」的输入。

    旧实现直接截取 text[:3000]，一场一小时的会议只能总结前二十分钟，
    后面的讨论、决议全部看不到。这里改为按时间轴均匀抽样句子，
    让开头、中间、结尾都有代表句进入模型，再按长度截断。
    """
    limit = limit or COVERAGE_DIGEST_LIMIT
    if len(text) <= limit:
        return text

    if not sentences:
        # 没有分句信息：按字符均匀抽段，避免只取开头
        step = max(1, len(text) // limit + 1)
        sampled = [text[i:i + step] for i in range(0, len(text), step * 2)]
        return ''.join(sampled)[:limit]

    total_chars = sum(len(s) for s in sentences)
    if total_chars <= limit:
        return '。'.join(sentences)

    avg_len = max(1, total_chars // len(sentences))
    keep = max(4, min(len(sentences), limit // avg_len))
    indices = sorted({int(i) for i in np.linspace(0, len(sentences) - 1, keep)})
    return '。'.join(sentences[i] for i in indices)[:limit]


# ------------------------------------------------------------------ 长会议证据式摘要
# 长会议的问题不只是「模型只看到抽样」：小模型还容易把原文不同位置的信息
# 拼成一句（例如原文分别说了「二零二三」和别的年份的「一季度」，摘要写成
# 「2023年第一季度」）。只检查「数字在全文里出现过」拦不住这种张冠李戴。
# 因此长会议改走证据式摘要：模型必须为每一句摘要给出原文摘录，逐句核对
# 数字/单位/时刻都在它自己的摘录里，且摘录确实是输入中的连续原文。
EVIDENCE_MAX_NEW_TOKENS = 420
EVIDENCE_MIN_ITEM_CHARS = 8
EVIDENCE_MAX_ITEM_CHARS = 220
# 摘要句与摘录的字符二元组重合度下限（粗粒度防自由发挥；真实输出校准后定）
EVIDENCE_MIN_GROUNDING = 0.15
_SUMMARY_QUOTE_STRIP = re.compile(r'[\s，。；：、！？,.;:!?"\'“”‘’（）()【】\[\]…—\-]')


def _normalize_quote(text):
    return _SUMMARY_QUOTE_STRIP.sub('', text or '')


def _full_coverage_digest(text, sentences, limit=None):
    """
    为长会议准备「覆盖全程」的要点串。

    与 _coverage_digest 的均匀抽样不同：先把全文按句子序号等分成若干时间区段
    （段数随预算变化，4~12 段），每个区段用 TextRank 挑出 1~2 句原句作为代表，
    再按时间顺序拼起来。开头、中段、结尾都有实质内容进入模型，同时输入长度
    不会超过预算（CPU 预填充慢）。
    """
    limit = limit or COVERAGE_DIGEST_LIMIT
    if len(text) <= limit:
        return text
    if not sentences:
        return _coverage_digest(text, sentences, limit=limit)

    total = len(sentences)
    n_windows = max(4, min(12, limit // 130))
    n_windows = max(1, min(n_windows, total))
    per_window = max(24, limit // n_windows - 5)
    blocks = []
    seen = set()
    for i in range(n_windows):
        start = i * total // n_windows
        end = (i + 1) * total // n_windows
        seg = sentences[start:end]
        if not seg:
            continue
        try:
            ranked = extract_key_sentences_from_list(seg, top_n=min(2, len(seg)))
        except Exception:
            ranked = []
        picked = []
        used = 0
        for sent in list(ranked or []) + seg[:1] + seg[-1:]:
            s = (sent or '').strip()
            if len(s) < 6:
                continue
            key = _normalize_quote(s)
            if not key or key in seen:
                continue
            if picked and used + len(s) > per_window:
                continue
            picked.append(s.rstrip('。') + '。')
            used += len(s)
            seen.add(key)
            if used >= per_window:
                break
        if picked:
            blocks.append(f'〔第{i + 1}/{n_windows}段〕' + ''.join(picked))
    digest = '\n'.join(blocks)
    return digest[:limit] if len(digest) > limit else digest


def _qwen_summarize_evidence(text, max_length=300, facts=None):
    """长会议证据式摘要：要求模型只输出 [{"text": 摘要句, "evidence": 原文摘录}] JSON。"""
    model, tokenizer = get_qwen_model()
    if model is None:
        return None

    try:
        import torch
        system_prompt = (
            "你是会议摘要助手。只输出一个 JSON 数组，不要输出解释、前后缀或 Markdown 代码块。"
        )
        parts = []
        if facts:
            parts.append(f"结构化依据（必须与之一致）：\n{facts}")
        parts.append(f"会议内容（已按时间顺序分成 {text.count('〔第')} 段，每段给的是关键原句）：\n{text}")
        parts.append(
            "请为这场会议写一段摘要，要求：\n"
            f"1. 摘要共 3~6 句、合计不超过 {int(max_length)} 字，按时间顺序覆盖会议开头、中段、结尾的主要内容；\n"
            "2. 输出 JSON 数组，每个元素形如 {\"text\": \"摘要中的一句话\", \"evidence\": \"支撑这句话的原文\"}；\n"
            "3. evidence 从上面的会议内容里复制一句或连续的一小段原文（15~100字），"
            "可删去「呃、啊」等口语虚词，但不得改写实词、不得把不同段落或不同位置的内容拼在一起；\n"
            "4. text 里出现的数字、时间、人名、单位必须都能在它自己的 evidence 里找到，且写法与原文一致"
            "（例如原文是「百分之六点一七八四」，不要改写成「6.17%」）；拿不准的数字就不要写；\n"
            "5. 使用第三人称，语言正式简洁；只输出 JSON 数组。"
        )
        user_prompt = "\n\n".join(parts)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=2048)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        max_new_tokens = max(160, min(EVIDENCE_MAX_NEW_TOKENS, int(max_length) * 3))
        with _qwen_generate_lock, torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
            )
            result = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:],
                                      skip_special_tokens=True)
        return result.strip()
    except Exception as e:
        print(f"[摘要模型] Qwen2.5证据式摘要生成失败: {e}")
        return None


def _parse_evidence_json(raw):
    """宽松解析模型输出的 JSON 数组；解析不出返回 None。"""
    if not raw:
        return None
    s = raw.strip()
    s = re.sub(r'^```[A-Za-z]*\s*', '', s)
    s = re.sub(r'\s*```\s*$', '', s)
    start = s.find('[')
    end = s.rfind(']')
    if start < 0 or end <= start:
        return None
    body = s[start:end + 1]
    fixed = (body.replace('，', ',').replace('：', ':').replace('；', ';')
             .replace('“', '"').replace('”', '"').replace('‘', "'").replace('’', "'"))
    fixed = re.sub(r',\s*\]', ']', fixed)
    fixed = re.sub(r',\s*}', '}', fixed)
    for candidate in (body, fixed, fixed.replace("'", '"')):
        try:
            data = json.loads(candidate)
        except Exception:
            data = None
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
    items = []
    for match in re.finditer(r'\{[^{}]*\}', body, re.S):
        chunk = match.group(0)
        try:
            item = json.loads(chunk)
        except Exception:
            try:
                item = json.loads(chunk.replace('，', ',').replace('：', ':').replace("'", '"'))
            except Exception:
                continue
        if isinstance(item, dict):
            items.append(item)
    return items or None


def _grounding_ratio(text, evidence):
    """摘要句中字符二元组有多少能在其 evidence 里找到（粗粒度防胡编）。"""
    a = _normalize_quote(text)
    b = _normalize_quote(evidence)
    if len(a) < 2:
        return 0.0
    grams = [a[i:i + 2] for i in range(len(a) - 1)]
    hit = sum(1 for g in grams if g in b)
    return hit / len(grams)


# 实测 Qwen2.5-1.5B 给出的「原文摘录」常删掉「呃、啊」或略改一两个字，不是严格子串。
# 因此先在原文里为摘录定位最接近的连续片段，再对「定位到的原文片段」做核对；
# 不能把模型的摘录直接当成原文（否则数字/时间校验就失去依据）。
EVIDENCE_MIN_LOCATE_RATIO = 0.55
EVIDENCE_LOCATE_FACTORS = (1.0, 1.3, 1.6)


def _normalize_with_map(text):
    """归一化（去空白和标点），并保留每个归一化字符在原文中的下标。"""
    chars, idx = [], []
    for i, ch in enumerate(text or ''):
        if _SUMMARY_QUOTE_STRIP.match(ch):
            continue
        chars.append(ch)
        idx.append(i)
    return ''.join(chars), idx


def _best_window_hits(ev_grams, src_norm, w):
    """在 src_norm 上滑一个宽 w 的窗口，返回与摘录二元组集合重合最多的 (命中数, 起点)。"""
    uniq = set(ev_grams)
    if w < 2 or w > len(src_norm):
        return 0, 0
    src_grams = [src_norm[i:i + 2] for i in range(len(src_norm) - 1)]
    cnt = {}
    for i in range(w - 1):
        g = src_grams[i]
        if g in uniq:
            cnt[g] = cnt.get(g, 0) + 1
    cur = len(cnt)
    best, best_start = cur, 0
    for start in range(1, len(src_norm) - w + 1):
        out = src_grams[start - 1]
        if out in uniq:
            c = cnt[out] - 1
            if c:
                cnt[out] = c
            else:
                del cnt[out]
        inn = src_grams[start + w - 2]
        if inn in uniq:
            cnt[inn] = cnt.get(inn, 0) + 1
        cur = len(cnt)
        if cur > best:
            best, best_start = cur, start
    return best, best_start


def _locate_evidence_span(evidence, source):
    """
    为模型给出的摘录在原文中定位最接近的连续片段。
    摘录本身是原文子串时直接返回；否则窗口宽度取摘录长度的 1.0/1.3/1.6 倍
    （模型压缩虚词后窗口往往比摘录长），取与摘录二元组重合最多的窗口。
    返回 (原文片段, 重合率)；定位不到返回 ('', 0.0)。
    """
    ev = _normalize_quote(evidence)
    if len(ev) < 6 or not source:
        return '', 0.0
    src_norm, idx = _normalize_with_map(source)
    pos = src_norm.find(ev)
    if pos >= 0 and len(idx) >= pos + len(ev):
        return source[idx[pos]: idx[pos + len(ev) - 1] + 1], 1.0
    ev_grams = [ev[i:i + 2] for i in range(len(ev) - 1)]
    n_uniq = len(set(ev_grams)) or 1
    best_ratio, best_span = 0.0, ''
    for factor in EVIDENCE_LOCATE_FACTORS:
        w = int(round(len(ev) * factor))
        if w > len(src_norm):
            w = len(src_norm)
        if w < 2:
            continue
        hits, start = _best_window_hits(ev_grams, src_norm, w)
        if start + w - 1 >= len(idx):
            continue
        ratio = hits / n_uniq
        if ratio > best_ratio:
            best_ratio = ratio
            best_span = source[idx[start]: idx[start + w - 1] + 1]
    return best_span, min(1.0, best_ratio)


def _verify_summary_evidence(items, source):
    """
    逐条核对模型给出的 (摘要句, 原文摘录)：
      - 在模型所见会议内容里为 evidence 定位最接近的连续原文片段（模型常删掉
        「呃、啊」等虚词，不能用严格子串）；定位不上或相似度过低则丢弃；
      - 摘要句中的数字/单位、时刻、星期必须出现在「定位到的原文片段」里
        （以原文为准，不以模型改写过的摘录为准）；
      - 摘要句与定位片段的字符二元组重合度过低（疑似自由发挥）则丢弃。
    返回 (accepted, rejected)；accepted 元素为 {'text','evidence'}。
    """
    accepted, rejected = [], []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get('text') or '').strip()
        evidence = str(item.get('evidence') or '').strip()
        if not text:
            continue
        reason = ''
        if len(text) < EVIDENCE_MIN_ITEM_CHARS or len(text) > EVIDENCE_MAX_ITEM_CHARS:
            reason = '摘要句长度不合适'
        elif len(evidence) < 8:
            reason = '缺少原文摘录'
        else:
            span, ratio = _locate_evidence_span(evidence, source)
            if not span or ratio < EVIDENCE_MIN_LOCATE_RATIO:
                reason = f'摘录无法定位到原文（相似度 {ratio:.2f}）'
            else:
                evidence_numbers = set(_audit_number_tokens(span))
                missing_numbers = [t for t in _audit_number_tokens(text) if t not in evidence_numbers]
                evidence_times = set(_audit_time_tokens(span))
                missing_times = [t for t in _audit_time_tokens(text) if t not in evidence_times]
                if missing_numbers:
                    reason = f'数字/单位不在原文片段中 {missing_numbers}'
                elif missing_times:
                    reason = f'时间不在原文片段中 {missing_times}'
                elif _grounding_ratio(text, span) < EVIDENCE_MIN_GROUNDING:
                    reason = '摘要句与原文片段重合度过低'
        if reason:
            rejected.append({'text': text, 'reason': reason})
        else:
            accepted.append({'text': text, 'evidence': span})
    return accepted, rejected


def _summarize_long_with_evidence(text, digest, max_length, facts):
    """长会议走证据式摘要；任何一步核对不过就返回 None（调用方退回抽取式）。"""
    raw = _qwen_summarize_evidence(digest, max_length=max_length, facts=facts)
    items = _parse_evidence_json(raw)
    if not items:
        print('[摘要模型] Qwen2.5证据式摘要未返回可解析的 JSON，改用抽取式摘要')
        return None
    accepted, rejected = _verify_summary_evidence(items, digest)
    for bad in rejected:
        print(f'[摘要模型] 丢弃未通过核对的摘要句：{bad.get("reason")} | {bad.get("text", "")[:40]}')
    if rejected and not accepted:
        print('[摘要模型] Qwen2.5证据式摘要全部未通过核对，改用抽取式摘要')
        return None
    candidate = ''.join(item['text'].rstrip('。') + '。' for item in accepted)
    audit = audit_numeric_consistency(candidate, text)
    if len(candidate) <= 20 or _is_hallucinated(candidate, text) or not audit['ok']:
        print(f'[摘要模型] Qwen2.5证据式摘要整体核对未通过 {audit.get("missing")}，改用抽取式摘要')
        return None
    print(f'[摘要模型] Qwen2.5证据式摘要通过核对：{len(accepted)} 句，丢弃 {len(rejected)} 句，'
          f'引用原文 {sum(len(i["evidence"]) for i in accepted)} 字')
    return candidate


# ===== 长会议「抽象式摘要」：依据标题 + 章节 + 覆盖要点改写，再通过事实门 =====
#
# 背景：116 场（73 分钟政府发布会）实测发现，证据式提示（每句必须给原文摘录）会让
# 1.5B 模型直接照抄转写原句，摘要变成“李成先生，请他为大家介绍……”这类开场原话，
# 口语、误识别和客套全在，读起来不像纪要。对长会议改为两段式：
#   1) 抽象式：给模型【标题】+【章节标题】+【覆盖全程的关键原句】+【问答问题】，要它
#      用第三人称书面语重写一段 3~5 句、150~280 字的摘要（不要求逐句摘录）；
#   2) 事实门：数字/单位（含年份、百分比）、时刻须在模型所见材料里；机构名须在材料里
#      （允许“国务院新闻办→国务院新闻办公室”这类前缀扩写）；材料没有的“第一/最大…”
#      等评价词、材料没有的“今日/今天…”等时间词、第一人称/口语句式一律拦截。
# 不过门就回退到原来的证据式摘要，证据式也不行再退回抽取式——保底路径不变。
ABSTRACTIVE_MIN_CHARS = 60
ABSTRACTIVE_MAX_NEW_TOKENS = 380
# 生成摘要允许比 max_length 略长（最终 generate_summary 会截断到 max_length）
ABSTRACTIVE_LENGTH_TOLERANCE = 40
_ABSTRACTIVE_ORG_RE = re.compile(
    r'[\u4e00-\u9fff]{2,10}?'
    r'(?:委员会|办公室|办公厅|管理局|研究院|研究所|联合会|协会|学会|总局|总署|总台'
    r'|公司|集团|银行|中心|医院|大学|学院|部门|(?<!签)署|局|部|委|办|厅|院)'
)
_ABSTRACTIVE_SUPERLATIVE_RE = re.compile(
    r'第[一二三四五六七八九十百千零0-9]+(?:大|高|强|多|位)'
    r'|第一|首个|首屈一指|唯一|最大|最小|最多|最少|最高|最低|最强|最佳|最好|最早|最新|最先进'
)
_ABSTRACTIVE_VAGUE_TIME = ('今日', '今天', '昨天', '昨日', '近日', '日前', '明天', '明日')
_ABSTRACTIVE_DATE_RE = re.compile(r'(?:于|在)?\s*(?:\d{4}年)?\d{1,2}月\d{1,2}日')
_ABSTRACTIVE_SPOKEN_WORDS = ('我们', '咱们', '大家', '各位', '呃', '谢谢')
_ABSTRACTIVE_BULLET_LINE = re.compile(r'(?m)^\s*(?:#|[-*•]|\d+[.、])')
_ABSTRACTIVE_RULES = (
    '请写一段会议摘要（3~5 句，合计 150~280 字）。写作要求：\n'
    '1. 第一句交代会议主题：主办方直接照抄【会议标题】里的原词，不要换成其他机构名；'
    '随后概括主要内容与成果；材料含答记者问时，最后一句带过。\n'
    '2. 用第三人称书面语重新组织概括，不要整句照抄；删掉口语、重复、称呼客套'
    '（不要出现“我/我们/大家/呃/啊/谢谢”），不要写“某某先生，请他……”这类开场介绍原话。\n'
    '3. 只能使用材料里的事实；数字、年份、机构名按材料原样写；材料里残缺、矛盾或看不清的数字不要写；'
    '不要使用材料没有的“第一/首个/最大/最”等评价，不要写“与多少个国家/地区签署”“第几大经济体”“最大的××国”'
    '等排名或统计数字；材料没有给出日期时，不要写任何具体日期（如“2023年1月18日”）。\n'
    '4. 不要写“今日/今天/近日/日前”等时间词；届次以【会议标题】为准；不要点具体人名，'
    '不确定职务的人用“有关负责人”或“发言人”统称。\n'
    '5. 只输出摘要正文，一段到底，不要分点、不要小标题、不要解释。'
)


def _build_abstractive_material(title, outline, digest):
    """拼出抽象式摘要的输入材料：标题 + 章节标题 + 覆盖要点 + 问答问题。"""
    parts = [f'【会议标题】{title or "会议纪要"}']
    chapters = []
    for chapter in (outline or {}).get('chapters') or []:
        name = (chapter.get('title') or '').strip()
        if name:
            chapters.append(name)
    if chapters:
        parts.append('【会议栏目（按时间顺序）】' + '、'.join(chapters))
    parts.append('【会议关键原句（按时间顺序，来自语音转写，可能有口语、重复和同音识别错误）】\n' + digest)
    questions = []
    for qa in (outline or {}).get('qa') or []:
        question = (qa.get('question') or '').replace('\n', ' ').strip()
        if question:
            questions.append(question[:60])
    if questions:
        parts.append('答记者问（转录问题选摘）：' + '；'.join(questions[:6]) + '。')
    return '\n\n'.join(parts)


def _qwen_summarize_abstractive(material, max_length=300):
    """长会议抽象式摘要：让 Qwen 把材料改写成一段第三人称书面摘要（纯文本）。"""
    model, tokenizer = get_qwen_model()
    if model is None:
        return None
    try:
        import torch
        system_prompt = (
            '你是资深会议纪要撰稿人，擅长把口语化的会议转写材料概括成正式、通顺、忠于事实的会议摘要。'
            '只输出摘要正文。'
        )
        user_prompt = material + '\n\n' + _ABSTRACTIVE_RULES
        messages = [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=2048)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        max_new_tokens = min(ABSTRACTIVE_MAX_NEW_TOKENS, max(200, int(max_length) + 100))
        with _qwen_generate_lock, torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.08,
                no_repeat_ngram_size=4,
            )
            result = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:],
                                      skip_special_tokens=True)
        return result.strip()
    except Exception as exc:
        print(f'[摘要模型] Qwen2.5抽象式摘要生成失败: {exc}')
        return None


def _clean_abstractive_summary(raw, material):
    """清理模型输出：去掉代码块/“摘要：”前缀/换行，删掉材料里没有的模糊时间词。"""
    text = (raw or '').strip()
    text = re.sub(r'^```[A-Za-z]*\s*', '', text)
    text = text.replace('```', '')
    text = re.sub(r'^(?:会议摘要|摘要)\s*[:：]\s*', '', text)
    # 模型常无视提示写“今日/今天”，而材料里并没有这个词——直接删掉，不留错事实
    for word in _ABSTRACTIVE_VAGUE_TIME:
        if word in text and word not in material:
            text = text.replace(word, '')
    # 模型会凭“记忆”补发布会日期（实测 116 场补了“于2023年1月18日”）；材料没有的日期短语直接删掉
    def _drop_unsupported_date(match):
        core = re.sub(r'^(?:于|在)?\s*', '', match.group(0))
        # 日期本体在材料里就保留（“于”可有可无）；否则连“于/在”一起删，避免留病句
        return match.group(0) if (match.group(0) in material or core in material) else ''

    text = _ABSTRACTIVE_DATE_RE.sub(_drop_unsupported_date, text)
    text = text.replace('\r', '').replace('\n', '')
    text = re.sub(r'\s+', '', text)
    text = re.sub(r'^[，,、。；;：:]+', '', text)
    return text.strip()


def _verify_abstractive_summary(candidate, material, full_text, max_length=300):
    """
    抽象式摘要的事实门。返回 (ok, reason)。

    material 是模型实际看到的材料（标题 + 章节 + 覆盖要点 + 问答问题），
    数字、时刻、机构名、评价词都以它为准；实体覆盖再对全文做一次粗检。
    """
    candidate = (candidate or '').strip()
    if len(candidate) < ABSTRACTIVE_MIN_CHARS:
        return False, '摘要过短'
    if len(candidate) > int(max_length) + ABSTRACTIVE_LENGTH_TOLERANCE:
        return False, '摘要过长'
    for word in _ABSTRACTIVE_SPOKEN_WORDS:
        if word in candidate:
            return False, f'含口语或第一人称「{word}」'
    for word in _ABSTRACTIVE_VAGUE_TIME:
        if word in candidate and word not in material:
            return False, f'时间词「{word}」材料中没有'
    for match in _ABSTRACTIVE_SUPERLATIVE_RE.finditer(candidate):
        if match.group(0) not in material:
            return False, f'评价词「{match.group(0)}」材料中没有'
    material_orgs = set(_ABSTRACTIVE_ORG_RE.findall(material))
    for name in sorted(set(_ABSTRACTIVE_ORG_RE.findall(candidate))):
        if name in material:
            continue
        # 允许“国务院新闻办→国务院新闻办公室”这类后缀扩写（宁可放过、不误伤），但必须能在材料里
        # 找到一个≥3字的机构名作为依据；凭空出现的“中国政府新闻办公室”找不到这样的依据。
        if any(len(org) >= 3 and (name.startswith(org) or org.startswith(name))
               for org in material_orgs):
            continue
        return False, f'机构名「{name}」材料中没有'
    audit = audit_numeric_consistency(candidate, material)
    if not audit['ok']:
        return False, f'数字/单位不在材料中 {audit["missing"]}'
    if _is_hallucinated(candidate, full_text):
        return False, '实体覆盖过低（疑似幻觉）'
    return True, ''


def _salvage_abstractive_summary(candidate, material, full_text, max_length=300):
    """
    抽象式摘要整段没过事实门时的兜底：把明显不合事实的「分句」删掉，其余句子重拼后再过门。

    模型常把「已与140多个国家签署……第二大经济体、最大的货物贸易国」这类凭常识编出来的
    排名/统计塞进摘要，导致整段被拒。这种错通常只集中在个别分句，按句级重新核对并剔除，
    剩下的句子往往仍然连贯、可用。只有剔除后仍过不了门才返回 None（调用方退回证据式/抽取式）。
    """
    if not candidate:
        return None
    sentences = [s.strip() for s in re.split(r'(?<=[。！？!?])', candidate) if s.strip()]
    material_orgs = set(_ABSTRACTIVE_ORG_RE.findall(material))
    kept = []
    for sentence in sentences:
        bad = False
        for match in _ABSTRACTIVE_SUPERLATIVE_RE.finditer(sentence):
            if match.group(0) not in material:
                bad = True
                break
        if not bad:
            for name in set(_ABSTRACTIVE_ORG_RE.findall(sentence)):
                if name in material:
                    continue
                if any(len(org) >= 3 and (name.startswith(org) or org.startswith(name))
                       for org in material_orgs):
                    continue
                bad = True
                break
        if not bad:
            for word in _ABSTRACTIVE_VAGUE_TIME:
                if word in sentence and word not in material:
                    bad = True
                    break
        if not bad:
            audit = audit_numeric_consistency(sentence, material)
            if not audit['ok']:
                bad = True
        if not bad:
            kept.append(sentence)
    salvaged = ''.join(kept).strip()
    if len(salvaged) < ABSTRACTIVE_MIN_CHARS:
        return None
    ok, reason = _verify_abstractive_summary(salvaged, material, full_text, max_length=max_length)
    if ok:
        print(f'[摘要模型] 抽象式摘要整段未过门，剔除不合事实的分句后通过：{len(salvaged)} 字')
        return salvaged
    print(f'[摘要模型] 剔除分句后仍未过门（{reason}），改用证据式摘要')
    return None


def _summarize_long_abstractive(text, digest, max_length, segments=None, title='', outline=None):
    """长会议抽象式摘要：改写 → 清理 → 过事实门；不过门返回 None（调用方走证据式）。"""
    try:
        if outline is None and segments:
            from modules import minutes_outline

            outline = minutes_outline.build_outline(segments, title=title or '')
    except Exception as exc:
        print(f'[摘要模型] 章节大纲生成失败（仍按要点改写）: {exc}')
        outline = None
    material = _build_abstractive_material(title, outline, digest)
    raw = _qwen_summarize_abstractive(material, max_length=max_length)
    if not raw:
        print('[摘要模型] Qwen2.5抽象式摘要无输出，改用证据式摘要')
        return None
    if _ABSTRACTIVE_BULLET_LINE.search(raw):
        print('[摘要模型] 抽象式摘要输出分点/标题格式，改用证据式摘要')
        return None
    candidate = _clean_abstractive_summary(raw, material)
    ok, reason = _verify_abstractive_summary(candidate, material, text, max_length=max_length)
    if not ok:
        print(f'[摘要模型] 抽象式摘要未过事实门（{reason}），改用证据式摘要')
        print(f'[摘要模型] 未过门的抽象式摘要原文：{candidate[:120]}')
        return _salvage_abstractive_summary(candidate, material, text, max_length=max_length)
    print(f'[摘要模型] Qwen2.5抽象式摘要通过事实门：{len(candidate)} 字')
    return candidate


def text_models_enabled():
    """是否启用大模型生成摘要（由 config.ENABLE_TEXT_MODELS 控制）。"""
    try:
        from config import Config

        return bool(Config.ENABLE_TEXT_MODELS)
    except Exception:
        return True


def generate_summary(text, max_length=500, language='zh', use_model=None,
                     keywords=None, topics=None, insights=None,
                     segments=None, title=None):
    """
    生成会议摘要：优先使用大模型（Qwen2.5 → mT5），降级使用 TextRank
    策略：
    1. 先用TextRank提取关键句（确保内容准确）
    2. 尝试用大模型生成精炼摘要
    3. 如果大模型产生幻觉、数字不一致或失败，降级使用TextRank结果
    4. 第三人称转换 + 结构化输出

    keywords / topics 可传入调用方已经算好的结果：关键词与主题在分析流水线里
    本来就要算一遍，这里再算一次纯属重复（主题分析要跑句向量模型和输出，
    重复算一次实测多花 1~3 秒）。

    insights 是 extract_meeting_insights() 的统一结构：
      - 作为大模型摘要的「结构化依据」；
      - 大模型失败/数字不一致时，用同一份决议/待办生成降级摘要。

    segments / title 可选：长会议（> COVERAGE_DIGEST_LIMIT 字）在后台重写摘要时，
    传进来就能用标题 + 章节标题 + 问答问题做「抽象式摘要」（见 _summarize_long_abstractive）；
    不传则沿用证据式。两个参数都不影响短会议与抽取式路径。
    """
    print(f'=== generate_summary called === text length: {len(text)}')
    if not text or len(text.strip()) < 20:
        return "内容过短，无法生成摘要"

    sentences = _smart_segment(text)
    print(f'=== segmented sentences: {len(sentences)} ===')

    if len(sentences) <= 2:
        clean_text = _convert_to_narrative(text)
        clean_text = _clean_summary_text(clean_text)
        return clean_text[:max_length]

    # ====== 第一步：TextRank提取关键句（保底方案）======
    if keywords is None:
        keywords = extract_keywords(text, top_n=10, language=language)
    keyword_set = {kw['word'] for kw in keywords} if keywords else set()

    key_sents = extract_key_sentences_from_list(sentences, top_n=min(15, len(sentences)))

    processed_sents = []
    seen_signatures = set()

    for sent in key_sents:
        narrative = _convert_to_narrative(sent)
        narrative = _clean_summary_text(narrative)
        if not _is_summary_quality(narrative, keyword_set):
            continue
        sig = _get_sentence_signature(narrative)
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        is_dup = False
        for existing in processed_sents:
            if _sentence_similarity(narrative, existing) > 0.6:
                is_dup = True
                break
        if is_dup:
            continue
        processed_sents.append(narrative)
        if len(processed_sents) >= 6:
            break

    if not processed_sents:
        fallback_sents = []
        fallback_sigs = set()
        for sent in sentences[:8]:
            n = _convert_to_narrative(sent)
            n = _clean_summary_text(n)
            sig = _get_sentence_signature(n)
            if len(n) > 15 and sig not in fallback_sigs:
                fallback_sents.append(n)
                fallback_sigs.add(sig)
            if len(fallback_sents) >= 5:
                break
        processed_sents = fallback_sents

    if use_model is None:
        use_model = text_models_enabled()

    # ====== 第二步：尝试大模型生成摘要（Qwen2.5优先，mT5备选） ======
    model_summary = None
    facts = _summary_facts_from_insights(insights)
    if use_model and len(text) > COVERAGE_DIGEST_LIMIT:
        # 长会议：先尝试抽象式（标题 + 章节 + 覆盖要点 → 第三人称书面摘要 → 事实门），
        # 不过门或不可用再走证据式（每句摘要必须给出原文摘录并通过核对）
        digest = _full_coverage_digest(text, sentences, limit=1300 if facts else None)
        try:
            model_summary = _summarize_long_abstractive(
                text, digest, max_length, segments=segments, title=title or '')
        except Exception as exc:
            print(f'[摘要模型] 抽象式摘要异常，改用证据式摘要: {exc}')
            model_summary = None
        if not model_summary:
            model_summary = _summarize_long_with_evidence(text, digest, max_length, facts)
        if not model_summary:
            print('[摘要] 长会议摘要不可用，改用抽取式摘要')
    elif use_model:
        # 短会议：输入就是全文（≤1600 字），沿用单次摘要；有结构化依据时略收窄 digest，
        # 避免把事实依据挤出 2048 token 的输入窗口。
        digest = _coverage_digest(text, sentences, limit=1300 if facts else None)
        # 优先Qwen2.5
        qwen_result = _qwen_summarize(digest, max_length=max_length, facts=facts)
        qwen_audit = audit_numeric_consistency(qwen_result, text) if qwen_result else None
        if (qwen_result and len(qwen_result) > 20
                and not _is_hallucinated(qwen_result, text)
                and qwen_audit and qwen_audit['ok']):
            model_summary = qwen_result
            print(f'[摘要模型] Qwen2.5生成成功: {qwen_result[:80]}...')
        else:
            if qwen_result and qwen_audit and not qwen_audit['ok']:
                print(f'[摘要模型] Qwen2.5数字/单位与原文不一致 {qwen_audit["missing"]}，改用抽取式摘要')
            # 备选mT5
            mt5_result = _mt5_summarize(digest[:1500], max_length=200)
            mt5_audit = audit_numeric_consistency(mt5_result, text) if mt5_result else None
            if (mt5_result and len(mt5_result) > 20
                    and not _is_hallucinated(mt5_result, text)
                    and mt5_audit and mt5_audit['ok']):
                model_summary = mt5_result
                print(f'[摘要模型] mT5生成成功')

    # ====== 第三步：组装最终摘要 ======
    if topics is None:
        topics = analyze_topic(text, language=language)

    if model_summary:
        # 大模型生成摘要成功：直接使用大模型结果，不再加额外开头
        model_summary_clean = _clean_summary_text(model_summary)
        summary = model_summary_clean
    else:
        # TextRank方案：需要第三人称转换和去重
        summary_parts = []

        if topics and topics[0]['score'] > 0:
            top_topics = [t['topic'] for t in topics[:2] if t['score'] > 0.2]
            if top_topics:
                topic_desc = '与'.join(top_topics)
                kw_list = [kw['word'] for kw in keywords[:8] if kw['word'] not in top_topics and len(kw['word']) > 1]
                if kw_list:
                    kw_desc = '、'.join(kw_list[:5])
                    opening = f"本次会议围绕{topic_desc}展开讨论，涉及{kw_desc}等核心内容。"
                else:
                    opening = f"本次会议围绕{topic_desc}展开讨论。"
                summary_parts.append(opening)

        # 降级摘要也优先用统一结构里的讨论要点，而不是再从原文重选一遍
        core_source = processed_sents
        if insights:
            point_texts = [item_text(point) for point in (insights.get('points') or [])]
            point_texts = [text for text in point_texts if text]
            if point_texts:
                core_source = point_texts
        core_sents = []
        for sent in core_source:
            if summary_parts and _sentence_similarity(sent, summary_parts[0]) > 0.4:
                continue
            if len(sent) < 15:
                continue
            core_sents.append(sent)
            if len(core_sents) >= 4:
                break

        summary_parts.extend(core_sents)

        if insights:
            decision_items = [item_text(d) for d in (insights.get('decisions') or [])]
            action_items = [item_text(a) for a in (insights.get('actions') or [])]
        else:
            decision_items = []
            action_items = extract_action_items(text, language=language)

        if decision_items:
            unique_decisions = []
            for decision in decision_items[:3]:
                decision_narrative = _convert_to_narrative(decision)
                decision_clean = _clean_summary_text(decision_narrative)
                is_dup = False
                for existing in summary_parts:
                    if _sentence_similarity(decision_clean, existing) > 0.5:
                        is_dup = True
                        break
                if not is_dup and len(decision_clean) > 8:
                    unique_decisions.append(decision_clean)
            if unique_decisions:
                decision_desc = '；'.join(unique_decisions[:2])
                summary_parts.append(f"会议形成决议：{decision_desc}")

        if action_items:
            unique_actions = []
            for ai in action_items[:3]:
                ai_narrative = _convert_to_narrative(ai)
                ai_clean = _clean_summary_text(ai_narrative)
                is_dup = False
                for existing in summary_parts:
                    if _sentence_similarity(ai_clean, existing) > 0.5:
                        is_dup = True
                        break
                if not is_dup and len(ai_clean) > 10:
                    unique_actions.append(ai_clean)
            if unique_actions:
                action_desc = '；'.join(unique_actions[:2])
                summary_parts.append(f"会议明确{action_desc}")

        summary = '。'.join(summary_parts)

    summary = _clean_final_summary(summary)

    from modules.whisper_utils import fix_traditional_chinese
    summary = fix_traditional_chinese(summary)

    if len(summary) > max_length:
        summary = summary[:max_length - 1]
        last_period = summary.rfind('。')
        if last_period > max_length * 0.5:
            summary = summary[:last_period + 1]
        else:
            summary = summary[:max_length - 3] + "..."

    if not summary.endswith('。') and len(summary) < max_length and len(summary) > 5:
        summary += '。'

    # 标题是用户写/系统给的权威信息：发布会届次常只在标题里写阿拉伯数字（如“25周年”），
    # 转写正文却是“二十五周年”。审计把标题也算进来源，避免误报。
    audit_source = (title + '\n' + text) if title else text
    audit = audit_numeric_consistency(summary, audit_source)
    if not audit['ok']:
        print(f'[摘要] 最终摘要仍有数字/单位不一致: {audit["missing"]}')
    print(f'=== generate_summary result ===: {summary[:200]}...')
    return summary


def _sentence_similarity(s1, s2):
    """计算两个句子的相似度（基于共同词比例）"""
    if not s1 or not s2:
        return 0.0
    
    words1 = set(w for w in jieba.lcut(s1) if len(w) > 1)
    words2 = set(w for w in jieba.lcut(s2) if len(w) > 1)
    
    if not words1 or not words2:
        return 0.0
    
    common = words1 & words2
    union = words1 | words2
    
    return len(common) / len(union) if union else 0.0


def _clean_summary_text(text):
    """清理摘要文本中的口语化、重复等问题"""
    if not text:
        return ""
    
    t = text.strip()
    
    # 清理开头的口语词
    opening_patterns = [
        r'^好的[，,。.\s]*',
        r'^对[，,。.\s]*',
        r'^是[，,。.\s]*',
        r'^没错[，,。.\s]*',
        r'^明白[了的]*[，,。.\s]*',
        r'^知道了[，,。.\s]*',
        r'^嗯[，,。.\s]*',
        r'^哦[，,。.\s]*',
        r'^行[，,。.\s]*',
        r'^可以[，,。.\s]*',
        r'^还有[，,。.\s]*',
        r'^另外[，,。.\s]*',
        r'^而且[，,。.\s]*',
        r'^但是[，,。.\s]*',
        r'^不过[，,。.\s]*',
        r'^那么[，,。.\s]*',
        r'^所以[，,。.\s]*',
        r'^因此[，,。.\s]*',
        r'^因为[，,。.\s]*',
        r'^其实[，,。.\s]*',
        r'^然后[，,。.\s]*',
        r'^接下来[，,。.\s]*',
        r'^首先[，,。.\s]*',
        r'^其次[，,。.\s]*',
        r'^最后[，,。.\s]*',
        r'^关于[这那]个[，,。.\s]*',
    ]
    for p in opening_patterns:
        t = re.sub(p, '', t)
    
    # 清理结尾的口语词
    ending_patterns = [
        r'[，,、；;]\s*$',
        r'[这那][个样种]*$',
        r'的话$',
        r'什么的$',
        r'等等$',
        r'之类$',
    ]
    for p in ending_patterns:
        t = re.sub(p, '', t)
    
    # 清理重复字
    t = re.sub(r'([\u4e00-\u9fa5])\1{2,}', r'\1', t)
    t = re.sub(r'([\u4e00-\u9fa5]{2,})\1{1,}', r'\1', t)
    
    # 清理重复标点
    t = re.sub(r'[，,]{2,}', '，', t)
    t = re.sub(r'[。.]{2,}', '。', t)
    t = re.sub(r'[、]{2,}', '、', t)
    
    # 清理无意义短语
    t = re.sub(r'讨论一下', '讨论', t)
    t = re.sub(r'说一下', '说明', t)
    t = re.sub(r'讲一下', '讲解', t)
    t = re.sub(r'看一下', '查看', t)
    t = re.sub(r'对了[，,]*', '', t)
    t = re.sub(r'产品的产品', '产品', t)
    t = re.sub(r'风险等级是是', '风险等级是', t)
    t = re.sub(r'会议会议', '会议', t)
    t = re.sub(r'销售人员销售人员', '销售人员', t)
    t = re.sub(r'参会人员参会人员', '参会人员', t)
    t = re.sub(r'发言者发言者', '发言者', t)
    t = re.sub(r'公司公司', '公司', t)
    
    return t.strip()


def _is_summary_quality(sentence, keywords_set):
    """判断句子是否适合作为摘要内容"""
    if not sentence or len(sentence) < 12:
        return False
    
    # 过滤纯问候/应答语
    greetings = [
        r'^好的$', r'^谢谢', r'^大家好', r'^散会', r'^明白了', r'^知道了',
        r'还有什么问题', r'没什么问题', r'没了', r'没有了', r'^没问题',
        r'^可以$', r'^行$', r'^对$', r'^是$', r'^没错$',
        r'今天就到这里', r'今天就到这儿', r'感谢.*参与', r'谢谢大家',
        r'暂时没有', r'有问题.*沟通',
    ]
    for p in greetings:
        if re.search(p, sentence):
            return False
    
    # 过滤问句
    if sentence.endswith('？') or sentence.endswith('?'):
        return False
    
    question_words = ['怎么', '什么', '谁', '哪', '几', '多少', '为什么', '是否', '吗', '呢']
    q_count = sum(1 for qw in question_words if qw in sentence)
    if q_count >= 2 and len(sentence) < 40:
        return False
    
    # 过滤太短且无关键词的句子
    kw_hits = sum(1 for kw in keywords_set if kw in sentence)
    if len(sentence) < 20 and kw_hits == 0:
        return False
    
    return True


def _get_sentence_signature(sentence):
    """获取句子签名用于去重"""
    if not sentence:
        return ""
    words = [w for w in jieba.lcut(sentence) if len(w) > 1]
    return ''.join(sorted(words))[:30]


def _clean_final_summary(summary):
    """最终清理整个摘要"""
    if not summary:
        return summary
    
    s = summary
    
    # 清理重复内容
    s = re.sub(r'([\u4e00-\u9fa5]{3,})\1+', r'\1', s)
    
    # 确保标点正确
    s = re.sub(r'。。+', '。', s)
    s = re.sub(r'，，+', '，', s)
    
    # 清理"会议会议"等重复词
    s = re.sub(r'会议会议', '会议', s)
    s = re.sub(r'参会人员参会人员', '参会人员', s)
    s = re.sub(r'发言者发言者', '发言者', s)
    
    return s.strip()


# 疑问 / 不确定表述：出现这些说明是提问或随口商量，不是"要做的事"或"已定的决议"
_INTERROGATIVE_MARKERS = (
    '什么', '怎么', '怎样', '多少', '多长时间', '多久', '哪', '几', '是否',
    '吗', '呢', '吧？', '为什么', '如何', '能不能', '可不可以', '要不要',
    '有没有', '考虑一下', '再说', '看看', '问一下', '咨询一下', '了解一下',
)

# 只在句首或分句首出现的决议引导词。
# 注意「通过」有歧义：作决议动词时是「（会议）通过」，但更常见的是「经由」之意
# （「通过他我了解到…」）。所以决议表态必须带主语，或使用无歧义的动词形式，
# 不能把裸「通过」当决议。
_DECISION_LEAD_PATTERNS = (
    # 带主语的结论性表态：会议/双方/一致 + 决定/同意/通过/批准…
    r'(?:^|[。！？；，,])[^。！？；，,]{0,6}(?:会议|双方|大家|全体|与会人员|一致)'
    r'(?:决定|决议|议定|同意|赞成|通过|批准|采纳|明确|强调|要求|规定)[^。！？]*',
    # 无主语但用词本身即决议的动词
    r'(?:^|[。！？；，,])[^。！？；，,]{0,6}'
    r'(?:表决通过|审议通过|批准了|采纳了|达成一致|形成决议)[^。！？]*',
)

# 未定/待定的表述：属于将来的打算或还没定，不算已有决议
_TENTATIVE_MARKERS = ('再决定', '再商量', '再议', '待定', '未定', '还没定',
                      '之后再', '回头再', '再研究', '再考虑')


def _looks_interrogative(sentence):
    """判断句子是否为提问、不确定或未定的表述（这类不应作为待办或决议）。"""
    if not sentence:
        return True
    stripped = sentence.strip()
    if stripped.endswith(('？', '?')):
        return True
    if any(marker in stripped for marker in _INTERROGATIVE_MARKERS):
        return True
    if any(marker in stripped for marker in _TENTATIVE_MARKERS):
        return True
    # 以疑问/商量语气开头
    return bool(re.match(r'^(请问|是否|能否|要不|是不是|有没有)', stripped))


def extract_action_items(text, language='zh'):
    """
    从文本中提取待办事项。

    识别由「需要/必须/应该/要求」「负责/跟进/落实/执行」「计划/安排」等
    引导的、真正表示待办动作的句子。

    过滤规则（旧实现缺失，导致把提问当待办）：
      - 疑问句与不确定表述不算待办（「需要多长时间」「准备什么材料」是提问）
      - 过短、无实际动作词的片段丢弃
    """
    if not text:
        return []

    if language == 'zh':
        # 注意：引导词必须写成「多字词」的交替，不能写成字符类。
        # 旧实现用 [计划预计安排]、[负责跟进落实执行] 这类字符类，
        # 单个汉字（计/行/实/下）就会在词中间命中，导致抽出
        # 「行卡，线上填写问卷就可以」「计算的，有没有保本承诺」这种碎片。
        action_patterns = [
            r'(?:需要|必须|应该|应当|要求|务必|请)[^。！？]*[。！？]',
            r'(?:负责|跟进|落实|执行|完成|提交|组织|开展|推进|整改)[^。！？]*[。！？]',
            r'(?:计划|预计|安排|拟于|将于|定于)[^。！？]*[。！？]',
            r'(?:下周|下月|近期|本周|明天)[^。！？]*[。！？]',
        ]
    else:
        action_patterns = [
            r'[Nn]eed to[^.!?]*[.!?]',
            r'[Mm]ust[^.!?]*[.!?]',
            r'[Ss]hould[^.!?]*[.!?]',
            r'[Pp]lan[^.!?]*[.!?]',
        ]

    action_items = []
    for pattern in action_patterns:
        for match in re.findall(pattern, text):
            clean = match.strip('。！？. \n')
            if len(clean) < 6 or clean in action_items:
                continue
            if language == 'zh' and _looks_interrogative(clean):
                continue

            # 包含去重（双向）：重叠匹配会产出「组织一次培训」与
            # 「下周组织一次培训」这类互为片段的条目，只保留信息更完整的一条
            handled = False
            for index, existing in enumerate(action_items):
                if clean in existing:
                    handled = True
                    break
                if existing in clean:
                    action_items[index] = clean
                    handled = True
                    break
            if not handled:
                action_items.append(clean)

    return action_items[:5]


def extract_decisions(text, language='zh'):
    """
    提取会议决议结论（「决定/决议/通过/批准/一致同意」等表态句）。

    与 extract_action_items 的分工：
        - 决议结论：会议达成的结论性意见（要做什么决定）
        - 待办事项：需要谁去落实的具体动作（谁去做、什么时候做完）

    过滤规则：疑问句、提问语境、以及「再决定/考虑一下」这类个人未定意图都不算决议。
    """
    if not text:
        return []

    if language == 'zh':
        decision_patterns = _DECISION_LEAD_PATTERNS
    else:
        decision_patterns = (
            r'(?:^|[.!?;,])\s*[^.!?;,]{0,20}(?:decided|approved|agreed|resolved)[^.!?]*',
            r'(?:^|[.!?;,])\s*[^.!?;,]{0,20}(?:conclusion|resolution)[^.!?]*',
        )

    decisions = []
    for pattern in decision_patterns:
        for match in re.findall(pattern, text, flags=re.IGNORECASE):
            clean = _clean_summary_text(
                match.strip('。！？. \n；;，, ')
            )
            if len(clean) < 6:
                continue
            if language == 'zh' and _looks_interrogative(clean):
                continue
            # 去掉开头的分隔符残留
            clean = clean.lstrip('，,；;、 ')
            if clean and clean not in decisions:
                decisions.append(clean)

    return decisions[:5]


def analyze_topic(text, language='zh', candidate_topics=None):
    """
    对全文内容进行语义分析，识别讨论主题和核心方向
    改进：更细化的主题词库 + 语义相似度
    """
    # 扩展主题词库（更细粒度，并覆盖业务/沟通类场景）
    default_topics = [
        "工作汇报", "项目讨论", "问题解决", "决策制定",
        "进度跟进", "计划安排", "意见交流", "培训学习",
        "风险讨论", "合规审查", "财务预算", "人事安排",
        "客户服务", "产品设计", "技术方案", "市场营销",
        # 业务沟通场景（销售通话、客户拜访这类录音以前会被硬套到
        # 「人事安排」「客户服务」上，主题看着完全不对）
        "客户沟通", "产品介绍", "理赔服务", "销售推广",
    ]
    topics = candidate_topics or default_topics

    # 更详细的主题关键词映射
    topic_keywords = {
        "工作汇报": ["汇报", "总结", "报告", "完成", "进展", "成果", "回顾", "梳理", "概况", "数据"],
        "项目讨论": ["项目", "方案", "设计", "开发", "实施", "规划", "推进", "启动", "阶段", "里程碑"],
        "问题解决": ["问题", "困难", "解决", "处理", "应对", "排除", "修复", "改善", "优化", "突破"],
        "决策制定": ["决定", "决策", "批准", "同意", "通过", "审议", "表决", "决议", "采纳", "确认"],
        "进度跟进": ["进度", "进展", "跟进", "更新", "状态", "检查", "追踪", "督办", "落实", "执行"],
        "计划安排": ["计划", "安排", "规划", "部署", "排期", "时间表", "日程", "路线图", "目标", "任务"],
        "意见交流": ["意见", "建议", "讨论", "交流", "想法", "看法", "观点", "反馈", "提议", "倡议"],
        "培训学习": ["培训", "学习", "课程", "讲座", "知识", "教学", "指导", "分享", "研讨", "讲解"],
        "风险讨论": ["风险", "隐患", "问题", "预警", "管控", "防范", "评估", "识别", "应对", "控制"],
        "合规审查": ["合规", "规定", "制度", "政策", "规范", "标准", "要求", "检查", "审核", "遵从"],
        "财务预算": ["预算", "费用", "成本", "支出", "收入", "资金", "财务", "报销", "拨款", "核算"],
        "人事安排": ["人员", "招聘", "分配", "调动", "任命", "职责", "团队", "岗位", "编制", "考核"],
        "客户服务": ["客户", "服务", "满意度", "需求", "反馈", "投诉", "售后", "维护", "回访", "支持"],
        "产品设计": ["产品", "设计", "功能", "体验", "界面", "需求", "原型", "测试", "迭代", "用户"],
        "技术方案": ["技术", "架构", "系统", "方案", "实现", "接口", "模块", "部署", "性能", "优化"],
        "市场营销": ["市场", "营销", "推广", "品牌", "宣传", "渠道", "客户", "销售", "策略", "活动"],
        "客户沟通": ["客户", "沟通", "联系", "拜访", "回访", "需求", "对接", "推荐", "答复", "咨询"],
        "产品介绍": ["产品", "介绍", "方案", "条款", "保障", "保额", "功能", "特点", "优势", "责任"],
        "理赔服务": ["理赔", "赔付", "报销", "住院", "医疗", "免责", "保险责任", "核保", "免赔", "保单"],
        "销售推广": ["销售", "推广", "业绩", "签单", "促成", "话术", "宣传", "渠道", "活动", "转化"],
    }

    # 先尝试语义相似度
    try:
        import threading
        result_container = []
        
        def load_and_analyze():
            try:
                from sentence_transformers import util
                model = get_sentence_transformer_model(language)
                if model is None:
                    raise Exception("sentence_transformer model not available")

                text_segment = text[:2000] if len(text) > 2000 else text
                text_embedding = model.encode(text_segment, convert_to_tensor=True)
                topic_embeddings = model.encode(topics, convert_to_tensor=True)

                cosine_scores = util.cos_sim(text_embedding, topic_embeddings)
                topic_scores = list(zip(topics, cosine_scores[0].tolist()))

                enhanced_scores = []
                for topic, sim_score in topic_scores:
                    kw_list = topic_keywords.get(topic, [])
                    kw_hits = sum(1 for kw in kw_list if kw in text)
                    kw_score = min(kw_hits / max(len(kw_list), 1), 1.0)
                    combined = sim_score * 0.7 + kw_score * 0.3
                    enhanced_scores.append((topic, combined, sim_score, kw_score))

                enhanced_scores.sort(key=lambda x: x[1], reverse=True)

                result = []
                for topic, combined, sim, kw in enhanced_scores[:5]:
                    result.append({
                        'topic': topic,
                        'score': round(combined, 4),
                        'semantic_score': round(sim, 4),
                        'keyword_score': round(kw, 4)
                    })
                result_container.append(result)
            except Exception as e:
                print(f"语义分析失败: {e}")

        thread = threading.Thread(target=load_and_analyze)
        thread.daemon = True
        thread.start()
        thread.join(timeout=10)
        
        if result_container:
            return result_container[0]
        else:
            print("语义分析超时，使用关键词匹配")
            return keyword_based_topic(text, topics, topic_keywords)

    except Exception as e:
        print(f"语义分析失败，使用关键词匹配: {e}")
        return keyword_based_topic(text, topics, topic_keywords)


def keyword_based_topic(text, topics, topic_keywords=None):
    """基于关键词的主题分析（降级方案）- 改进版"""
    if topic_keywords is None:
        topic_keywords = {
            "工作汇报": ["汇报", "总结", "报告", "完成", "进展", "成果"],
            "项目讨论": ["项目", "方案", "设计", "开发", "实施", "推进"],
            "问题解决": ["问题", "困难", "解决", "处理", "应对", "修复"],
            "决策制定": ["决定", "决策", "批准", "同意", "通过", "决议"],
            "进度跟进": ["进度", "进展", "跟进", "更新", "状态", "追踪"],
            "计划安排": ["计划", "安排", "规划", "部署", "排期", "目标"],
            "意见交流": ["意见", "建议", "讨论", "交流", "想法", "反馈"],
            "培训学习": ["培训", "学习", "课程", "讲座", "知识", "研讨"],
            "风险讨论": ["风险", "隐患", "预警", "管控", "防范", "评估"],
            "合规审查": ["合规", "规定", "制度", "政策", "规范", "审核"],
            "财务预算": ["预算", "费用", "成本", "支出", "资金", "财务"],
            "人事安排": ["人员", "招聘", "分配", "调动", "任命", "职责"],
        }

    scores = []
    for topic in topics:
        keywords = topic_keywords.get(topic, [])
        # 统计关键词出现次数（不只是出现与否）
        total_hits = sum(text.count(kw) for kw in keywords)
        unique_hits = sum(1 for kw in keywords if kw in text)
        
        # 得分 = 唯一命中率 * 0.6 + 总命中密度 * 0.4
        unique_rate = unique_hits / max(len(keywords), 1)
        density = min(total_hits / max(len(text) / 100, 1), 1.0)
        score = unique_rate * 0.6 + density * 0.4
        
        scores.append((topic, score, unique_hits, total_hits))

    scores.sort(key=lambda x: x[1], reverse=True)
    return [{'topic': t, 'score': round(s, 4), 'keyword_hits': h, 'total_hits': th} 
            for t, s, h, th in scores[:5]]


def _snownlp_sentiments(text):
    """snownlp 情感分值（0~1）。文本过长时按句抽样，避免耗时过长。"""
    from snownlp import SnowNLP

    text = text.strip()
    if len(text) <= 500:
        return SnowNLP(text).sentiments

    sentences = [s for s in re.split(r'[。！？\n]', text) if len(s.strip()) > 5]
    if not sentences:
        return SnowNLP(text[:500]).sentiments

    sample_size = min(20, len(sentences))
    step = max(1, len(sentences) // sample_size)
    scores = []
    for sentence in sentences[::step][:sample_size]:
        try:
            scores.append(SnowNLP(sentence).sentiments)
        except Exception:
            continue
    if not scores:
        return 0.5
    return sum(scores) / len(scores)


def analyze_sentiment(text, language='zh'):
    """
    分析会议情绪倾向（辅助风险识别）。

    做法：snownlp 与规则词典两路结果加权融合。
    单纯依赖 snownlp 会出现明显误判——例如「会议开始，请大家汇报一下本周的工作」
    会被判成 negative（分值 0.06）。snownlp 训练语料偏电商评论，对会议这种
    中性叙述文本容易给低分；词典法带否定词与程度副词处理，对会议场景更稳。
    两者融合后中性与负面能正确区分。
    """
    if language != 'zh':
        return _fallback_sentiment_analysis(text)

    lexical = _fallback_sentiment_analysis(text)
    lexical_score = lexical.get('score', 0.5)
    lexical_total = lexical.get('lexical_total', 0)

    # 词典完全没找到任何情感词，说明这段文本就是中性叙述。
    # snownlp 的训练语料偏电商评论，对会议陈述句会给出很低的分数
    # （例如「会议开始，请大家汇报一下本周工作」得 0.06），此时不应据此判为负面。
    if lexical_total == 0:
        return {
            'sentiment': 'neutral',
            'score': 0.5,
            'positive': 0,
            'negative': 0,
            'positive_score': 0.5,
            'negative_score': 0.5,
        }

    try:
        snow_score = _snownlp_sentiments(text)
    except Exception as e:
        print(f"snownlp sentiment analysis failed: {e}, using fallback")
        return lexical

    # 有情感词证据时以词典为主（带否定词与程度副词处理），snownlp 作辅助
    score = 0.6 * lexical_score + 0.4 * snow_score

    # 中性区间放宽到 0.35~0.65：会议文本以陈述为主，过分敏感会把正常
    # 工作讨论误报成负面情绪
    if score > 0.65:
        sentiment = 'positive'
    elif score < 0.35:
        sentiment = 'negative'
    else:
        sentiment = 'neutral'

    return {
        'sentiment': sentiment,
        'score': round(score, 4),
        'positive': 0,
        'negative': 0,
        'positive_score': round(score, 2),
        'negative_score': round(1 - score, 2),
    }


def _fallback_sentiment_analysis(text):
    """
    备用情绪分析方案（基于词典）
    """
    positive_words = {
        '好': 1, '优秀': 2, '完成': 1, '成功': 2, '进步': 1, '提升': 1, '积极': 1,
        '满意': 2, '支持': 1, '同意': 1, '通过': 1, '批准': 1, '赞': 1, '赞成': 1,
        '顺利': 1, '突破': 2, '创新': 1, '高效': 1, '优化': 1, '改善': 1,
        '增长': 1, '盈利': 1, '超越': 1, '达成': 1, '实现': 1, '解决': 1,
        '加强': 1, '推进': 1, '落实': 1, '成效': 1, '成果': 1, '收获': 1,
        '确认': 1, '明确': 1, '完善': 1, '规范': 1, '保障': 1, '确保': 1,
    }
    
    negative_words = {
        '消极': 1, '反对': 1, '抵制': 2, '抱怨': 1, '不满': 1, '拒绝': 1,
        '不行': 1, '不可能': 1, '做不到': 1, '失败': 2, '延误': 1, '延迟': 1,
        '隐患': 1, '困难': 1, '障碍': 1, '阻碍': 1,
        '下降': 1, '减少': 1, '亏损': 2, '流失': 1, '违规': 2, '违纪': 2,
        '偏离': 1, '不当': 1, '不足': 1, '缺乏': 1, '缺失': 1, '遗漏': 1,
        '忽悠': 2, '骗': 2, '蒙': 2, '糊弄': 2, '坑': 2,
        '麻烦': 1, '混乱': 1, '糟': 1,
    }
    
    context_neutral_words = {
        '风险', '问题', '讨论', '分析', '评估', '检查', '审核',
        '要求', '规定', '制度', '政策', '规范', '标准',
        '禁止', '必须', '应该', '需要', '建议', '决定',
        '培训', '学习', '会议', '沟通', '交流', '意见',
    }
    
    negation_words = {'不', '没', '无', '非', '未', '别', '莫', '勿', '否'}
    degree_words = {'非常': 1.5, '十分': 1.5, '特别': 1.5, '极其': 2, '格外': 1.5,
                   '比较': 1.2, '相当': 1.3, '很': 1.2, '太': 1.5, '极为': 2}

    words = jieba.lcut(text)
    
    positive_score = 0
    negative_score = 0

    i = 0
    while i < len(words):
        w = words[i]
        
        if w in context_neutral_words:
            i += 1
            continue
        
        degree = 1.0
        if w in degree_words:
            degree = degree_words[w]
            i += 1
            if i >= len(words):
                break
            w = words[i]
        
        negated = False
        if w in negation_words:
            negated = True
            i += 1
            if i >= len(words):
                break
            w = words[i]
        
        if w in positive_words:
            score = positive_words[w] * degree
            if negated:
                negative_score += score
            else:
                positive_score += score
        elif w in negative_words:
            score = negative_words[w] * degree
            if negated:
                positive_score += score
            else:
                negative_score += score
        
        i += 1

    total = positive_score + negative_score
    if total == 0:
        return {'sentiment': 'neutral', 'score': 0.5, 'positive': 0, 'negative': 0,
                'positive_score': 0, 'negative_score': 0, 'lexical_total': 0}

    # 加 0.5 的平滑：只有正面词、没有负面词时，不该直接给出「1.0 正面」这种满分结论。
    # 一次销售通话里出现几个正面词（「保障」「健康」）是很弱的证据，
    # 平滑后比值会落在 0.9 左右而不是 1.0，避免把不确定说成确定。
    score = (positive_score + 0.5) / (total + 1.0)
    if score > 0.6:
        sentiment = 'positive'
    elif score < 0.4:
        sentiment = 'negative'
    else:
        sentiment = 'neutral'

    return {
        'sentiment': sentiment,
        'score': round(score, 4),
        'positive': 0,
        'negative': 0,
        'positive_score': round(positive_score, 2),
        'negative_score': round(negative_score, 2),
        'lexical_total': round(total, 2),
    }
