# -*- coding: utf-8 -*-
"""转写后纠错（ASR post-correction）。

识别结果进入摘要 / 纪要要点 / 合规等下游之前，做两类**可解释、可关闭**的文本修正：

1. 术语词表纠错（config/asr_corrections.json）
   维护「常被识别错的词 → 正确写法」的对照表，可带上下文词与正则。用来纠正
   领域术语上的系统性错字（例如「中国人受」→「中国人寿」）。词表里「正确写法」
   同时会并进热词表，让识别阶段就更倾向正确写法（见 asr_engine.build_hotwords）。

2. 标题锚定纠错（数字回填）
   会议标题里写明了数字事实（如「...加入世贸组织25周年新闻发布会」）时，正文里
   同一短语中识别错的数字（「加入世贸组织五周年」）会被回填为标题里的数字。
   只替换「标题里数字前面那段短语 + 数字 + 周年」的匹配，其余数字一律不动。

每一次修正都记录在日志列表里（规则来源 / 原文 / 修正后），便于追溯；修正只改
文本，不改时间戳、说话人与置信度。
"""
import json
import os
import re

_CN_NUM = '0-9０-９零〇一二两三四五六七八九十百千万亿'
_CN_DIGITS = {
    '零': 0, '〇': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4,
    '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
}
_CN_UNITS = {'十': 10, '百': 100, '千': 1000, '万': 10000, '亿': 100000000}
_FULLWIDTH = str.maketrans('０１２３４５６７８９', '0123456789')
_DEFAULT_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'config', 'asr_corrections.json')


def _cn_to_int(token):
    """把阿拉伯数字或简单的中文数字（二十五、一百二十、两千）转成整数；失败返回 None。"""
    if not token:
        return None
    token = token.strip().translate(_FULLWIDTH)
    if token.isdigit():
        try:
            return int(token)
        except ValueError:
            return None
    total = 0
    section = 0
    number = 0
    for ch in token:
        if ch in _CN_DIGITS:
            number = _CN_DIGITS[ch]
        elif ch in ('十', '百', '千'):
            unit = _CN_UNITS[ch]
            if number == 0:
                number = 1
            section += number * unit
            number = 0
        elif ch in ('万', '亿'):
            section = (section + number) or 1
            total = (total + section) * _CN_UNITS[ch] if ch == '亿' else total + section * _CN_UNITS[ch]
            section = 0
            number = 0
        else:
            return None
    return total + section + number


def _config_value(name, default):
    try:
        from config import Config

        return getattr(Config, name, default)
    except Exception:
        return default


def corrections_enabled():
    value = _config_value('ASR_CORRECTIONS_ENABLED', True)
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'on'}
    return bool(value)


def glossary_path():
    return _config_value('ASR_CORRECTIONS_FILE', '') or _DEFAULT_FILE


def load_glossary(path=None):
    """读取术语词表；文件不存在、损坏时返回空表（绝不影响识别主流程）。"""
    path = path or glossary_path()
    try:
        with open(path, 'r', encoding='utf-8-sig') as fh:
            raw = json.load(fh)
    except Exception as exc:
        if os.path.exists(path):
            print(f'[转写纠错] 读取词表失败（忽略）: {exc}')
        return []
    items = raw.get('corrections') if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    result = []
    for item in items:
        if not isinstance(item, dict):
            continue
        wrong = str(item.get('from') or '').strip()
        right = str(item.get('to') or '')
        if not wrong or not item.get('enabled', True):
            continue
        contexts = item.get('context') or []
        if isinstance(contexts, str):
            contexts = [contexts]
        result.append({
            'from': wrong,
            'to': right,
            'context': [str(c) for c in contexts if str(c).strip()],
            'regex': bool(item.get('regex')),
            'enabled': True,
        })
    return result


def hotword_terms(entries=None):
    """词表里的「正确写法」中适合做热词的词（2~12 字，不含数字/正则符号）。"""
    terms = []
    for item in (entries if entries is not None else load_glossary()):
        if item.get('regex'):
            continue
        word = (item.get('to') or '').strip()
        if 2 <= len(word) <= 12 and not re.search(r'[0-9０-９\s\W_]', word):
            terms.append(word)
    return terms


def _record(log, source, before, after, count=1, rule=''):
    if log is None:
        return
    log.append({
        'source': source,
        'rule': rule,
        'from': before,
        'to': after,
        'count': count,
    })


def _apply_glossary(text, entries, title, log):
    for item in entries:
        contexts = item.get('context') or []
        if contexts and not any(ctx in text or ctx in (title or '') for ctx in contexts):
            continue
        before = text
        if item.get('regex'):
            try:
                text, count = re.subn(item['from'], item['to'], text)
            except re.error as exc:
                print(f'[转写纠错] 词表正则无效（忽略）: {item["from"]!r} -> {exc}')
                continue
        else:
            count = text.count(item['from'])
            if count:
                text = text.replace(item['from'], item['to'])
        if text != before and count:
            _record(log, 'glossary', item['from'], item['to'], count=count)
    return text


def _apply_title_anchor(text, title, log):
    """用标题里的「<短语><数字>周年」回填正文中同一短语被识别错的数字。"""
    if not title:
        return text
    for tm in re.finditer(r'([\u4e00-\u9fffA-Za-z]{2,18}?)(\d{1,4})\s*周年', title):
        prefix = tm.group(1)
        target_num = int(tm.group(2))
        target_str = tm.group(2)
        # 从长到短尝试标题数字前面的短语后缀：先长后缀（更精确），再短后缀
        for length in range(min(len(prefix), 10), 2, -1):
            context = prefix[-length:]
            pattern = re.compile(
                re.escape(context) + r'\s*([' + _CN_NUM + r']{1,8})\s*周年')
            changed = {'n': 0}

            def _repl(match):
                value = _cn_to_int(match.group(1))
                if value is None:
                    return match.group(0)
                replacement = f'{context}{target_str}周年'
                if match.group(0) == replacement:
                    return match.group(0)
                # 数值不同是纠错；数值相同但写法不同（二十五 → 25）统一成标题写法
                changed['n'] += 1
                _record(log, 'title_anchor', match.group(0), replacement)
                return replacement

            new_text, _count = pattern.subn(_repl, text)
            if changed['n']:
                text = new_text
    return text


def correct_text(text, title='', log=None, entries=None):
    """纠正一段文本；关闭开关或无词表时原样返回。"""
    if not text or not corrections_enabled():
        return text
    if entries is None:
        entries = load_glossary()
    text = _apply_glossary(text, entries, title, log)
    text = _apply_title_anchor(text, title, log)
    return text


def correct_segments(segments, title='', log=None, entries=None):
    """返回纠正文本后的分句副本；时间戳、说话人、置信度保持不变。"""
    if not segments or not corrections_enabled():
        return [dict(seg) for seg in (segments or [])]
    if entries is None:
        entries = load_glossary()
    result = []
    for seg in segments:
        item = dict(seg)
        text = item.get('text')
        if isinstance(text, str) and text:
            item['text'] = correct_text(text, title=title, log=log, entries=entries)
        result.append(item)
    return result


def summarize_log(log):
    """把修正日志压成一句话，用于日志输出/审计。"""
    log = log or []
    if not log:
        return ''
    total = sum(int(entry.get('count') or 0) for entry in log)
    pairs = '；'.join(f'{e.get("from")}→{e.get("to")}' for e in log[:5])
    return f'共修正 {total} 处：{pairs}'
