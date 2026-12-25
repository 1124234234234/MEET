# -*- coding: utf-8 -*-
"""发布会问答结构 → 说话人角色标注。

背景：发布会上媒体记者轮番提问（往往是不同人、不同麦克风/距离），声纹聚类
最多只能分出「若干声纹簇」，而且提问句常被并进答话人的簇里（实测 73 分钟
发布会：默认上限 6 → 2 位说话人，提到 12 → 8 位，但提问句仍主要落在答话人
的簇上）。纯声纹解决不了「谁在问」。

本模块按纪要大纲已经识别出的问答对（minutes_outline.build_outline 的 qa）
把每个问答对里「问句区间」（上一段回答结束 → 答案开头，含记者自我介绍）
的分句标成「提问记者N」（N 为第几个问答对）；答句区间保持声纹分离结果
（发言人1/2/…）。只在发布会场景生效；找不到问答对时原样返回。
"""
from modules import scenario

# 问句区间的判定容差（秒）：时间戳是分句级，边界允许一点误差
_ROLE_START_PAD = 0.3
_ROLE_END_PAD = 0.2


def _question_windows(qa):
    """[(start, end, 序号)]：每个问答对的问句时间段。"""
    windows = []
    for idx, pair in enumerate(qa or []):
        if not isinstance(pair, dict):
            continue
        start = pair.get('question_start_time')
        if start is None:
            ask = pair.get('ask_time')
            start = None if ask is None else max(0.0, float(ask) - 0.6)
        answer_time = pair.get('answer_time')
        if start is None or answer_time is None:
            continue
        try:
            start = float(start)
            answer_time = float(answer_time)
        except (TypeError, ValueError):
            continue
        if answer_time <= start:
            continue
        windows.append((max(0.0, start - _ROLE_START_PAD), answer_time - _ROLE_END_PAD, idx + 1))
    return windows


def _midpoint(segment):
    start = segment.get('start_time', segment.get('start', 0)) or 0
    end = segment.get('end_time', segment.get('end', start))
    if end is None:
        end = start
    try:
        return (float(start) + float(end)) / 2.0
    except (TypeError, ValueError):
        return 0.0


def role_label(index):
    return f'提问记者{index}'


def apply_press_qa_roles(segments, title='', text='', outline=None):
    """给发布会提问句打上「提问记者N」标签，返回 (新分句列表, 信息字典)。

    只在发布会场景（scenario.detect_scenario == 'press'）生效；不修改入参。
    """
    segments = [dict(seg) for seg in (segments or [])]
    info = {'applied': False, 'pairs': 0, 'relabeled': 0}
    if not segments:
        return segments, info
    if outline is None:
        if not scenario.is_press_conference(title, text):
            return segments, info
        try:
            from modules import minutes_outline

            outline = minutes_outline.build_outline(segments, title=title)
        except Exception as exc:
            print(f'[说话人角色] 构建大纲失败（跳过）: {exc}')
            return segments, info
    qa = (outline or {}).get('qa') or []
    windows = _question_windows(qa)
    if not windows:
        return segments, info

    relabeled = 0
    for seg in segments:
        mid = _midpoint(seg)
        for start, end, index in windows:
            if start <= mid < end:
                label = role_label(index)
                if seg.get('speaker') != label:
                    seg['speaker'] = label
                    relabeled += 1
                break
    info.update({'applied': True, 'pairs': len(qa), 'windows': len(windows),
                 'relabeled': relabeled})
    print(f'[说话人角色] 发布会问答结构：{len(qa)} 个问答对，'
          f'{relabeled} 个分句改标为提问记者')
    return segments, info
