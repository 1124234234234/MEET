# -*- coding: utf-8 -*-
"""会议场景识别。

同一套合规知识库/说话人参数不能适用于所有会议：保险、理财销售话术拿去给政府
新闻发布会打分，会得出「不合格」的荒唐结论；发布会里媒体记者轮番提问，按普通
会议 6 人上限也会把多位提问者并成同一个人。

本模块只做轻量、可解释的规则判断，返回三类场景之一：

    press    新闻发布会 / 记者会 / 通气会（媒体提问为主）
    finance  金融保险销售（理财、保险、投资者适当性等话术）
    general  其他通用会议

用途：
    - 合规评分：press 场景下不套用金融/保险合规知识库（不做「不合格」的扣分），
      见 compliance_checker.calculate_compliance_score。
    - 说话人：press 场景允许更多说话人（Config.SPEAKER_MAX_SPEAKERS_PRESS），
      并根据问答结构把提问者标为「提问记者N」。
    - 纪要：minutes_writer._meeting_kind 仍按自身规则决定版式。
"""
import os

PRESS_TITLE_MARKERS = (
    '新闻发布会', '新闻发布', '发布会', '新闻办', '新闻通气会', '通气会',
    '记者会', '记者招待会', '答记者问', '记者提问', '媒体见面会', '发布会实录',
)
PRESS_BODY_MARKERS = (
    '新闻发布会', '新闻发布厅', '答记者问', '媒体朋友们', '各位记者朋友',
    '各位记者', '记者提问', '提问环节', '下面进入提问', '请记者提问', '记者朋友',
)
# 企业自己开的「产品发布会/新品发布会」是销售或市场活动，不能当成政府记者会
# 而不做合规检查——这类会议恰恰属于金融/保险销售合规要覆盖的场景。
NON_PRESS_TITLE_MARKERS = (
    '产品发布会', '新品发布会', '新品发布', '产品发布', '招商会', '答谢会',
    '内部发布会', '客户见面会', '推介会',
)
INSURANCE_MARKERS = (
    '保险', '寿险', '重疾险', '医疗险', '意外险', '保单', '保额', '保费',
    '投保', '被保险人', '投保人', '理赔', '免赔额', '健康告知', '核保',
    '保险责任', '免责条款', '受益人', '中国人寿', '中国人保', '中国平安',
)
FINANCE_MARKERS = (
    '理财', '基金', '信托', '投资者适当性', '风险测评', '风险揭示', '风险等级',
    '销售话术', '金融产品', '收益率', '净值化', '私募', '资产管理',
)

SCENARIO_LABELS = {
    'press': '新闻发布会/记者会',
    'finance': '金融保险销售',
    'general': '通用会议',
}


def scenario_label(key):
    return SCENARIO_LABELS.get(key or 'general', SCENARIO_LABELS['general'])


def _count_hits(text, markers):
    return sum((text or '').count(marker) for marker in markers)


def detect_scenario(title='', text=''):
    """按标题优先、正文线索兜底的顺序判断场景。

    - 标题出现发布会/记者会类词 → press
    - 正文出现发布会标志性说法（媒体朋友、答记者问、提问环节等）≥ 3 次 → press
    - 否则保险/金融话术线索 ≥ 3 次 → finance
    - 其余 → general
    """
    title = title or ''
    text = text or ''
    title_is_press = any(marker in title for marker in PRESS_TITLE_MARKERS)
    if title_is_press and not any(marker in title for marker in NON_PRESS_TITLE_MARKERS):
        return 'press'
    if _count_hits(text[:8000], PRESS_BODY_MARKERS) >= 3:
        return 'press'
    if _count_hits(text, INSURANCE_MARKERS) + _count_hits(text, FINANCE_MARKERS) >= 3:
        return 'finance'
    return 'general'


def is_press_conference(title='', text=''):
    return detect_scenario(title or '', text or '') == 'press'


def speaker_limit(title='', text=''):
    """返回该场景允许的最大说话人数。

    press 场景使用 Config.SPEAKER_MAX_SPEAKERS_PRESS（默认 12，实测发布会
    6 人上限只分出 2 位、提到 12 后分出 8 位：主持人/发言人/多位记者）；
    其他场景沿用 Config.SPEAKER_MAX_SPEAKERS（默认 6），不改变普通会议行为。
    """
    default_limit = 6
    press_limit = 12
    try:
        from config import Config

        default_limit = int(getattr(Config, 'SPEAKER_MAX_SPEAKERS', 6) or 6)
        press_limit = int(getattr(Config, 'SPEAKER_MAX_SPEAKERS_PRESS', 12) or 12)
    except Exception:
        pass
    if detect_scenario(title or '', text or '') == 'press':
        return max(default_limit, press_limit)
    return default_limit
