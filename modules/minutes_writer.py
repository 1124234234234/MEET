"""
会议文档生成：把一场会议写成三份文件，按日期分类存放，方便查阅与归档。

产出的文件（需求：「会议记录概要和纪要两个需要生成对应文件」）：

    会议纪要.md      正式纪要，按公文通用格式：
                     标题 + 会议名称/时间/地点/主持人/出席人员/记录人/会议议题
                     + 一、会议概况 + 二、会议听取了下列发言 + 三、会议决定
                     + 四、会议要求 + 五、合规与风险提示 + 落款
                     （引导语用「会议听取了/会议决定/会议要求/会议强调」这套公文写法，
                      不含逐字全文 —— 全文另存为会议记录，不混进纪要）
    会议记录概要.md  速览：一页表格列出时间/时长/参会人/评分/主题/关键词/情绪
                     + 摘要 + 待办与决议清单
    会议记录全文.md  逐字记录：按说话人与时间排列的转写全文（纪要的附件）

存储结构（按日期分月，一眼能找到某天的会）：

    records/
      2026-10/
        2026-10-12_合规培训会议_98/
          会议纪要.md
          会议记录概要.md
          会议记录全文.md

文件名由「日期_标题_会议id」组成：标题里的 Windows 非法字符会被替换，
再带 id 保证重名会议不会互相覆盖。文件用 UTF-8 with BOM 写盘，
Windows 记事本 / Excel 直接打开不会乱码。

本模块只依赖会议数据本身（数据库记录或分析结果字典），不加载任何模型，
因此可以离线批量补生成历史会议的文档（见 export_documents.py）。
"""
import json
import os
import re
import threading
import time
from datetime import datetime

# 默认根目录：项目下的 records/；测试/部署可用 RECORDS_ROOT 指向独立目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ROOT = os.environ.get('RECORDS_ROOT') or os.path.join(BASE_DIR, 'records')

# 文件名里不能出现的字符（Windows 限制）+ 控制字符
_ILLEGAL = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
# 标题最多取多少个字符进文件名（太长在资源管理器里不好看）
MAX_TITLE_IN_NAME = 30

MINUTES_NAME = '会议纪要.md'
SUMMARY_NAME = '会议记录概要.md'
TRANSCRIPT_NAME = '会议记录全文.md'
# 三类文档（kind → 文件名），接口与前端按这个顺序展示
DOCUMENT_KINDS = (
    ('minutes', MINUTES_NAME),
    ('summary', SUMMARY_NAME),
    ('transcript', TRANSCRIPT_NAME),
)
# 带日期的中文时间戳（公文体里用「2026年10月12日 15时30分」）
_MOMENT_PLACEHOLDER = '（待补充）'
_RECORDER_FALLBACK = '会议室智能合规分析系统（自动转写）'
# 公文分条用中文序号
_CN_NUMBERS = ['一', '二', '三', '四', '五', '六', '七', '八', '九', '十',
               '十一', '十二', '十三', '十四', '十五', '十六', '十七', '十八', '十九', '二十']

# 正在后台改写纪要正文的会议 id：上传收尾的“纪要抽取”线程要等它先结束，
# 避免大模型改写把 (text, speaker, time) 里的措辞/条目覆盖掉。
_refining_ids = set()
_refining_lock = threading.Lock()


def is_refining(meeting_id):
    """该会议的纪要正文是否仍在后台由大模型改写。"""
    try:
        key = int(meeting_id)
    except (TypeError, ValueError):
        return False
    with _refining_lock:
        return key in _refining_ids


def _as_list(value):
    """把 JSON 字符串 / 列表 / None 统一成列表。"""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            return [text]
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return [parsed]
        return [str(parsed)]
    return [value]


def _as_dict(value):
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            return {}
    return {}


def sanitize_name(name, max_length=MAX_TITLE_IN_NAME):
    """把标题变成安全的文件名片段。"""
    text = _ILLEGAL.sub('_', str(name or '').strip())
    text = re.sub(r'\s+', ' ', text).strip(' ._')
    if not text:
        text = '未命名会议'
    return text[:max_length]


def format_duration(seconds):
    """把秒数写成「X 分 Y 秒」。"""
    try:
        total = int(round(float(seconds or 0)))
    except (TypeError, ValueError):
        total = 0
    minutes, secs = divmod(total, 60)
    if minutes >= 60:
        hours, minutes = divmod(minutes, 60)
        return f'{hours} 小时 {minutes} 分 {secs} 秒'
    if minutes:
        return f'{minutes} 分 {secs} 秒'
    return f'{secs} 秒'


def format_clock(seconds):
    """秒 → mm:ss（转写全文里的时间戳）。"""
    try:
        total = int(max(0.0, float(seconds or 0)))
    except (TypeError, ValueError):
        total = 0
    return f'{total // 60:02d}:{total % 60:02d}'


def _item_text(item):
    """兼容字符串条目与结构化条目（dict）。"""
    if isinstance(item, dict):
        return str(item.get('text') or item.get('task') or '').strip()
    return str(item or '').strip()


def _action_display(item, speaker_map=None):
    """概要里的待办展示：任务 +（负责人，截止时间）。"""
    if not isinstance(item, dict):
        return str(item).strip()
    task = str(item.get('task') or item.get('text') or '').strip().rstrip('。；;')
    owner = _display_speaker(item.get('owner'), speaker_map)
    deadline = str(item.get('deadline') or '').strip()
    meta = '，'.join(part for part in (owner, deadline) if part)
    return f'{task}（{meta}）' if meta else task


def _decision_display(item, speaker_map=None):
    """纪要/概要里的决议展示：结论 +（发言人，时间）。"""
    if not isinstance(item, dict):
        return str(item).strip()
    text = str(item.get('text') or item.get('task') or '').strip()
    speaker = _display_speaker(item.get('speaker'), speaker_map)
    moment = ''
    if item.get('time') is not None:
        try:
            moment = format_clock(item.get('time'))
        except (TypeError, ValueError):
            moment = ''
    suffix = '，'.join(part for part in (speaker, moment) if part)
    return f'{text}（{suffix}）' if suffix else text


def _speaker_map_of(meeting):
    """读取人工改名的映射（SPEAKER_00 → 张经理），清洗后返回 dict。"""
    raw = getattr(meeting, 'speaker_names', None)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            raw = None
    if not isinstance(raw, dict):
        return {}
    result = {}
    for key, value in raw.items():
        key = str(key or '').strip()
        value = str(value or '').strip()[:30]
        if re.fullmatch(r'SPEAKER_\d+', key) and value:
            result[key] = value
    return result


def _display_speaker(name, speaker_map=None):
    """SPEAKER_00 → 发言人1（人工改过名则显示名字）；真实姓名保持不变。"""
    name = str(name or '').strip()
    if speaker_map and name in speaker_map:
        return speaker_map[name]
    match = re.fullmatch(r'SPEAKER_(\d+)', name)
    if match:
        return f'发言人{int(match.group(1)) + 1}'
    return name


def _transcript_speaker(name, speaker_map=None):
    """记录全文里的说话人：改过名显示名字，没改名的保留 SPEAKER_xx 原始编号。"""
    name = str(name or '').strip()
    if speaker_map and name in speaker_map:
        return speaker_map[name]
    return name


EVIDENCE_QUOTE_MAX = 60


def _evidence_head(item, speaker_map=None):
    """依据的时间 + 发言人：[03:32] 发言人2。"""
    if not isinstance(item, dict):
        return ''
    speaker = _display_speaker(item.get('speaker'), speaker_map)
    moment = ''
    if item.get('time') is not None:
        try:
            moment = format_clock(item.get('time'))
        except (TypeError, ValueError):
            moment = ''
    return ' '.join(part for part in (f'[{moment}]' if moment else '', speaker) if part)


def _evidence_suffix(item, speaker_map=None):
    """决定条目下的一行原文依据：时间、说话人、原文片段（截断）。"""
    head = _evidence_head(item, speaker_map)
    quote = re.sub(r'\s+', ' ', str(item.get('evidence') or '') if isinstance(item, dict) else '').strip()
    if len(quote) > EVIDENCE_QUOTE_MAX:
        quote = quote[:EVIDENCE_QUOTE_MAX].rstrip('，,；; ') + '…'
    if head and quote:
        return f'{head}：{quote}'
    return head or quote


def _decision_sentence(item):
    """正式纪要“会议决定”里的单条：去掉原句可能带的引导语和结尾标点。"""
    text = _item_text(item).strip().rstrip('。；;')
    text = re.sub(r'^(?:会议决定|会议认为|会议要求|决议决定|经会议研究)[，,：:\s]*', '', text)
    return text.strip()


def _compliance_inapplicable(compliance):
    """合规结果是否「不适用」（新闻发布会等场景不套用金融/保险知识库，不评分）。"""
    if not isinstance(compliance, dict):
        return False
    return (compliance.get('applicable') is False
            or compliance.get('score_level') == '不适用'
            or compliance.get('total_score') is None)


def _compliance_lines(compliance):
    """合规检查结果正文（供纪要附录取用；客户沟通纪要默认不放）。"""
    lines = []
    if compliance:
        if _compliance_inapplicable(compliance):
            level = compliance.get('score_level') or '不适用'
            lines.append(f'本次会议未进行合规评分（{level}）。')
            suggestions = compliance.get('suggestions') or []
            if suggestions:
                lines.append('- 说明：')
                lines.extend(f'  - {str(s)}' for s in suggestions[:5])
            return lines
        lines.append(f'合规得分 **{float(compliance.get("total_score", 0)):.1f} 分**'
                     f'{("（" + compliance.get("score_level", "") + "）") if compliance.get("score_level") else ""}。')
        components = compliance.get('components') or compliance.get('detailed_scores') or {}
        if components:
            detail = '、'.join(f'{key} {float(value):.1f}' for key, value in components.items())
            lines.append('')
            lines.append(f'- 分项得分：{detail}')
        risks = compliance.get('risk_keywords') or []
        markers = compliance.get('risk_time_markers') or []
        if risks:
            lines.append('- 风险表述：')
            if markers:
                for marker in markers[:10]:
                    if isinstance(marker, dict):
                        lines.append(f'  - [{format_clock(marker.get("start_time"))}] '
                                     f'{marker.get("keyword", "")}：{marker.get("text", "")}')
                    else:
                        lines.append(f'  - {marker}')
            else:
                lines.append(f'  - {"、".join(str(r) for r in risks[:10])}')
        else:
            lines.append('- 未发现风险表述。')
        missing = compliance.get('missing_points') or []
        if missing:
            lines.append(f'- 未覆盖的必传要点：{"、".join(str(m) for m in missing[:10])}')
        suggestions = compliance.get('suggestions') or []
        if suggestions:
            lines.append('- 改进建议：')
            lines.extend(f'  - {str(s)}' for s in suggestions[:5])
    else:
        lines.append('本次会议未执行合规比对。')
    return lines


def meeting_directory(root, created_at, title, meeting_id):
    """会议文档目录：records/<年-月>/<日期_标题_id>/。"""
    moment = created_at if isinstance(created_at, datetime) else datetime.now()
    month = moment.strftime('%Y-%m')
    day = moment.strftime('%Y-%m-%d')
    folder = f'{day}_{sanitize_name(title)}_{meeting_id}'
    return os.path.join(root, month, folder)


def _write(path, content):
    # utf-8-sig：带 BOM，Windows 记事本/dos 工具打开中文不乱码
    with open(path, 'w', encoding='utf-8-sig') as handle:
        handle.write(content)
    return path


# ------------------------------------------------------------------ 概要


def _brief_summary(text, max_sentences=2, max_chars=180):
    """概要用的速览摘要：只保留前 1~2 句，完整摘要仍留给《会议纪要》。"""
    text = (text or '').strip()
    if not text:
        return ''
    sentences = [s.strip() for s in re.findall(r'[^。！？!?]+[。！？!?]?', text) if s.strip()]
    if not sentences:
        return text[:max_chars].rstrip('，,；; ') + ('…' if len(text) > max_chars else '')
    picked = []
    used = 0
    for sentence in sentences[:max_sentences]:
        if len(sentence) > max_chars:
            sentence = sentence[:max_chars].rstrip('，,；; ') + '…'
        if picked and used + len(sentence) > max_chars:
            break
        picked.append(sentence)
        used += len(sentence)
    return ''.join(picked)


def build_summary_document(meeting, transcriptions, compliance=None):
    """会议记录概要：一页速览。"""
    title = getattr(meeting, 'title', '') or '未命名会议'
    created = getattr(meeting, 'date', None) or getattr(meeting, 'created_at', None)
    created_text = created.strftime('%Y-%m-%d %H:%M') if isinstance(created, datetime) else ''
    duration = getattr(meeting, 'duration', 0) or 0

    keywords = [str(k.get('word') if isinstance(k, dict) else k)
                for k in _as_list(getattr(meeting, 'keywords', None))]
    speaker_map = _speaker_map_of(meeting)
    topics = [str(t.get('topic') if isinstance(t, dict) else t)
              for t in _as_list(getattr(meeting, 'topics', None))]
    actions = _as_list(getattr(meeting, 'action_items', None))
    decisions = _as_list(getattr(meeting, 'decisions', None))
    sentiment = _as_dict(getattr(meeting, 'sentiment', None))

    speakers = {}
    for seg in transcriptions or []:
        speaker = seg.get('speaker') or 'SPEAKER_00'
        speakers[speaker] = speakers.get(speaker, 0) + 1
    speaker_text = '、'.join(f'{_display_speaker(name, speaker_map)}（{count} 句）'
                            for name, count in sorted(speakers.items()))
    char_count = sum(len(seg.get('text') or '') for seg in transcriptions or [])

    score = getattr(meeting, 'total_score', None)
    level = getattr(meeting, 'score_level', '') or ''

    lines = [f'# {title} · 会议记录概要', '']
    lines.append('| 项目 | 内容 |')
    lines.append('| --- | --- |')
    lines.append(f'| 会议名称 | {title} |')
    if created_text:
        lines.append(f'| 会议时间 | {created_text} |')
    lines.append(f'| 会议时长 | {format_duration(duration)} |')
    lines.append(f'| 参会人员 | {str(len(speakers)) + " 人（" + speaker_text + "）" if speakers else "—"} |')
    lines.append(f'| 发言规模 | {len(transcriptions or [])} 句，共 {char_count} 字 |')
    if score is not None:
        lines.append(f'| 合规评分 | {float(score):.1f} 分{("（" + level + "）") if level else ""} |')
    if topics:
        lines.append(f'| 会议主题 | {"、".join(topics[:5])} |')
    if keywords:
        lines.append(f'| 关键词 | {"、".join(keywords[:12])} |')
    if sentiment:
        label = sentiment.get('label') or sentiment.get('sentiment') or ''
        if label:
            lines.append(f'| 情绪倾向 | {label} |')
    lines.append(f'| 待办事项 | {len(actions)} 条 |')
    lines.append(f'| 决议结论 | {len(decisions)} 条 |')
    lines.append('')

    lines.append('## 一、内容摘要（速览）')
    summary_text = (getattr(meeting, 'summary', '') or '').strip()
    if not summary_text:
        summary_text = ('未识别到有效语音内容，无法生成摘要。'
                        if not transcriptions else '（暂无摘要）')
    else:
        summary_text = _brief_summary(summary_text)
    lines.append(summary_text)
    lines.append('')

    lines.append('## 二、待办事项')
    if actions:
        lines.extend(f'{index}. {_action_display(item, speaker_map)}'
                     for index, item in enumerate(actions, 1))
    else:
        lines.append('（本次会议未提取到明确的待办事项）')
    lines.append('')

    lines.append('## 三、决议结论')
    if decisions:
        lines.extend(f'{index}. {_decision_display(item, speaker_map)}'
                     for index, item in enumerate(decisions, 1))
    else:
        lines.append('（本次会议未提取到明确的决议结论）')
    lines.append('')

    lines.append('## 四、合规与风险')
    if compliance:
        suggestions = compliance.get('suggestions') or []
        if _compliance_inapplicable(compliance):
            level = compliance.get('score_level') or '不适用'
            lines.append(f'- 合规评分：{level}（本次会议不适用当前合规知识库，未评分）')
            if suggestions:
                lines.append('- 说明：')
                lines.extend(f'  - {str(s)}' for s in suggestions[:5])
        else:
            lines.append(f'- 合规评分：{float(compliance.get("total_score", 0)):.1f} 分'
                         f'{("（" + compliance.get("score_level", "") + "）") if compliance.get("score_level") else ""}')
            risks = compliance.get('risk_keywords') or []
            missing = compliance.get('missing_points') or []
            if risks:
                lines.append(f'- 风险内容：{"、".join(str(r) for r in risks[:10])}')
            else:
                lines.append('- 风险内容：未发现风险表述')
            if missing:
                lines.append(f'- 遗漏要点：{"、".join(str(m) for m in missing[:10])}')
            if suggestions:
                lines.append('- 改进建议：')
                lines.extend(f'  - {str(s)}' for s in suggestions[:5])
    else:
        lines.append('（本次会议未执行合规比对）')

    lines.append('')
    lines.append('---')
    lines.append(f'*本页为会议记录概览（速览）；完整纪要与培训/会议要点见同目录《会议纪要》，'
                 f'逐字发言见《会议记录全文》。*')
    lines.append('')
    lines.append(f'*本文件由会议室智能合规分析系统自动生成于 {datetime.now().strftime("%Y-%m-%d %H:%M")}。*')
    return '\n'.join(lines) + '\n'


# ------------------------------------------------------------------ 纪要


def _discussion_points(transcriptions, compliance=None, max_points=12):
    """按说话人把发言整理成「谁说了什么」的要点，供纪要的讨论内容章节使用。"""
    points = []
    for seg in transcriptions or []:
        text = (seg.get('text') or '').strip()
        if not text:
            continue
        points.append({
            'time': format_clock(seg.get('start_time')),
            'speaker': seg.get('speaker') or 'SPEAKER_00',
            'text': text,
            'start': float(seg.get('start_time') or 0),
        })
    return points


def _extract_owner(item):
    """从待办事项里猜负责人（「由X负责」「请X」「X跟进」这类写法）。"""
    patterns = (
        r'由\s*([^\s，。；、]{2,6}?)\s*(?:负责|牵头|跟进|落实|对接|准备|同步)',
        r'请\s*([^\s，。；、]{2,6}?)\s*(?:负责|牵头|跟进|落实|准备|同步)',
        r'([^\s，。；、]{2,6}?)\s*(?:负责|牵头|跟进|落实)',
    )
    for pattern in patterns:
        match = re.search(pattern, item)
        if match:
            candidate = match.group(1).strip()
            if candidate and candidate not in ('相关', '有关', '我们', '大家', '部门'):
                return candidate
    return ''


def _extract_deadline(item):
    """从待办事项里猜时间节点（本周五 / 下周三 / 月底 / 12月15日…）。"""
    patterns = (
        r'(本|下|这)?周[一二三四五六日天]',
        r'(今|明|后)天',
        r'\d{1,2}\s*月\s*\d{1,2}\s*[日号]',
        r'(本|下)?月(底|初|中)',
        r'(两周|一周|三天|五天|十天|半个月|一个半月)(内|之内|以内)?',
        r'[Vv]?\d+(\.\d+)?\s*版本?',
    )
    found = []
    for pattern in patterns:
        for match in re.finditer(pattern, item):
            text = match.group(0).strip()
            if text and text not in found:
                found.append(text)
    return '、'.join(found[:2])


def _action_table(actions, speaker_map=None):
    """待办事项做成「事项 / 负责人 / 时间」表格。

    结构化条目（dict）直接使用抽取出的 owner/deadline；旧字符串条目仍走正则兜底。
    """
    rows = [['事项', '负责人', '截止时间', '依据（时间·发言人）']]
    for item in actions:
        if isinstance(item, dict):
            text = str(item.get('task') or item.get('text') or '').strip().rstrip('。；')
            if not text:
                continue
            owner = _display_speaker(item.get('owner'), speaker_map) or '—'
            deadline = str(item.get('deadline') or '').strip() or '—'
            rows.append([text, owner, deadline, _evidence_head(item, speaker_map) or '—'])
            continue
        text = str(item).strip().rstrip('。；')
        if not _looks_like_action(text):
            continue
        rows.append([text, _display_speaker(_extract_owner(text), speaker_map) or '—',
                     _extract_deadline(text) or '—', '—'])
    return rows if len(rows) > 1 else None


# 待办事项必须带「动作」——否则会把「完成了百分之四十」「请介绍一下技术情况」
# 这类陈述句/提问当成待办，纪要的表格就成了一句句话的堆砌
_ACTION_VERBS = (
    '完成', '提交', '提供', '组织', '准备', '上线', '对接', '同步', '优化', '调整',
    '落实', '跟进', '安排', '培训', '评审', '整改', '汇报', '确认', '补充', '部署',
    '测试', '修复', '更新', '梳理', '协调', '整理', '编写', '制定', '推进', '排查',
)
# 明显不是待办的开头（陈述已完成、或者提问）
_NOT_ACTION_HEADS = (
    '完成', '目前', '大概', '可能', '已经', '因为', '但是', '所以', '如果', '这个',
    '那', '嗯', '啊', '好的', '对', '是',
)
# 待办要带「要做什么」的语气；只有动词没有任务语气的多为状态汇报
_TASK_MARKERS = (
    '需要', '需', '必须', '要求', '请', '计划', '预计', '安排', '负责', '牵头',
    '跟进', '落实', '下周', '本周', '月底', '之前', '以前', '尽快', '后续',
    '下一步', '待', '将于', '前完成', '前提交', '内完成',
)
# 动作词后面接这些词时是名词（「推进会」「测试结果」「优化方案」），不是动作
_NOUN_SUFFIXES = (
    '会', '方案', '结果', '报告', '工作', '情况', '进度', '问题', '版本',
    '模块', '系统', '功能', '计划', '目标', '指标', '环节', '流程',
)


def _has_action_verb(text):
    """找出真正当动词用的动作词，跳过「推进会」「测试结果」这类名词搭配。"""
    for verb in _ACTION_VERBS:
        start = 0
        while True:
            index = text.find(verb, start)
            if index < 0:
                break
            tail = text[index + len(verb):index + len(verb) + 2]
            if not any(tail.startswith(suffix) for suffix in _NOUN_SUFFIXES):
                return True
            start = index + 1
    return False


def _looks_like_action(text):
    """粗筛待办：要有动作词、任务语气、长度合适，且不是「已完成…」「大概…」这类陈述。"""
    body = (text or '').strip()
    if not (8 <= len(body) <= 60):
        return False
    if any(body.startswith(head) for head in _NOT_ACTION_HEADS):
        return False
    if body.endswith(('？', '?')):
        return False
    if not _has_action_verb(body):
        return False
    return any(marker in body for marker in _TASK_MARKERS)


_CUSTOMER_TOPICS = {'客户沟通', '产品介绍', '理赔服务', '销售推广', '客户服务'}
_GENERIC_TITLES = {'', '未命名会议', '实时会议', '实时转写会议'}
# 发布会/记者会等公开会议：即便只分出 2 人、口播里“您/我是”很多，也按正式会议
_PRESS_TITLE_MARKERS = ('发布会', '新闻发布', '新闻办', '通气会', '记者会', '答记者问',
                        '说明会', '报告会')
# 客户通话简版只用于短通话；超过 30 分钟的一律按正式会议纪要
_COMMUNICATION_MAX_SECONDS = 1800


def _meeting_kind(speakers, duration, topics, text='', decisions=None, actions=None, title=''):
    """区分正式会议与客户通话，用于选择纪要版式。

    规则刻意保守：
      - 有明确决议/待办的按正式会议处理；
      - 内容以“你好/我是/给您/联系您/保单/理赔…”等客户沟通用语为主，
        而不是“各位同事/今天我们来讨论/会议/议程…”；
      - 参与人不超过 2 人。
    这样能把短销售通话识别成“客户沟通纪要”，也不会把内部销售例会、
    培训或测试录音误判成客户通话。

    2026-12-25 补：73 分钟国新办发布会（会议 116）只分出 2 人、口播里“您/我是/您好”
    很多，曾因此被判成“客户沟通纪要”（沟通时间/沟通内容）。现在标题含发布会/记者会
    等词、或时长超过 30 分钟的一律按正式会议；短客户通话仍走客户沟通纪要。
    """
    if decisions or actions:
        return 'meeting'
    speaker_count = len(speakers or {})
    if speaker_count == 0:
        return 'meeting'
    text = text or ''
    title = title or ''
    if any(marker in title for marker in _PRESS_TITLE_MARKERS):
        return 'meeting'
    if (duration or 0) > _COMMUNICATION_MAX_SECONDS:
        return 'meeting'
    meeting_markers = sum(text.count(key) for key in (
        '会议', '召开', '各位同事', '今天我们来讨论', '今天讨论', '谢谢大家',
        '议程', '评审', '项目', '汇报', '部门', '议题', '介绍产品情况',
        '发布会', '新闻发布', '记者'))
    sales_markers = sum(text.count(key) for key in (
        '您好', '你好', '我是', '给您', '联系您', '免费', '上门', '客户经理',
        '保单', '理赔', '推荐', '您'))
    customer = bool(set(topics or []) & _CUSTOMER_TOPICS)
    if speaker_count <= 2 and sales_markers >= 3 and sales_markers > meeting_markers:
        return 'communication'
    if (speaker_count <= 1 and duration <= 180 and sales_markers >= 2
            and sales_markers > meeting_markers):
        return 'communication'
    if (customer and speaker_count <= 2 and sales_markers >= 2
            and sales_markers > meeting_markers):
        return 'communication'
    return 'meeting'


_TRAINING_TOPICS = {'培训学习', '培训'}
_REQUIREMENT_MARKERS = ('必须', '不得', '禁止', '严禁', '务必', '应当', '应该', '不能', '确保')
_REQUIREMENT_SOURCE_SUFFIX = re.compile(
    r'\s*（SPEAKER_\d+[，,]\s*\d{1,2}:\d{2}）\s*$')


def _is_training_meeting(topics, text):
    """培训/合规培训会议：正文用“培训要求”而不是硬造待办。"""
    names = {str(t).strip() for t in (topics or []) if str(t).strip()}
    if names & _TRAINING_TOPICS:
        return True
    text = text or ''
    return '培训' in text and any(key in text for key in ('合规', '销售', '产品', '风险'))


def _training_requirements(body):
    """从讨论要点里挑出“必须/不得/禁止/务必…”这类培训要求（不当作待办）。"""
    requirements = []
    for item in body or []:
        text = _REQUIREMENT_SOURCE_SUFFIX.sub('', str(item).strip()).strip()
        text = re.sub(r'^\d+[.、)]\s*', '', text)
        for lead in ('会议听取了', '会议认为', '会议指出', '会议强调',
                     '会议明确', '会议讨论了'):
            if text.startswith(lead):
                text = text[len(lead):].lstrip('，,：: ')
                break
        text = text.strip().strip('。；; ')
        if not text or '？' in text or '?' in text:
            continue
        if not any(marker in text for marker in _REQUIREMENT_MARKERS):
            continue
        # 混在长句里的表态、枚举拼接和错误销售话术，不能当作培训要求。
        if re.search(r'(?:感谢|欢迎|非常重视|高度重视|希望|我觉得|我认为|我方觉得|我方认为|'
                     r'绝对安全|放心推荐|第二|第三|第四|另外|还有|对了|谢谢|大家好)', text):
            continue
        if any(text == old or text in old or old in text for old in requirements):
            continue
        requirements.append(text)
        if len(requirements) >= 8:
            break
    return requirements


def build_minutes_document(meeting, transcriptions, compliance=None, body=None):
    """
    生成会议纪要或客户沟通纪要（按会议形态自动选择版式）。

    正式会议（会议纪要）：
      标题 + 会议信息 + 摘要 +（有内容时）培训要求/会议决定/会议要求 + 落款
      + 附录（讨论要点 / 合规检查）。没有决议/要求时不保留空章节；
      培训/合规类且没有明确决议待办的会议，从要点中提取“培训要求”，
      不再把规则性内容硬塞进待办。

    短通话/客户沟通（客户沟通纪要）：
      单人且时长较短，或主题为客户沟通/销售/理赔且参与人少时，用摘要作为
      “一、沟通内容”，不再把逐句转写当正文；正文不列 SPEAKER 编号、不包含
      合规评分正文；没有后续事项就注明未形成。

    body 是已经归纳好的要点列表（由 text_analyzer.distill_minutes 生成并缓存），
    仅正式会议模板使用。
    """
    title = getattr(meeting, 'title', '') or '未命名会议'
    created = getattr(meeting, 'date', None) or getattr(meeting, 'created_at', None)
    created_text = (created.strftime('%Y年%m月%d日 %H:%M')
                    if isinstance(created, datetime) else _MOMENT_PLACEHOLDER)
    stamp_date = (created.strftime('%Y年%m月%d日')
                  if isinstance(created, datetime) else datetime.now().strftime('%Y年%m月%d日'))
    duration = getattr(meeting, 'duration', 0) or 0
    speaker_map = _speaker_map_of(meeting)

    actions = _as_list(getattr(meeting, 'action_items', None))
    decisions = _as_list(getattr(meeting, 'decisions', None))
    topics = [str(t.get('topic') if isinstance(t, dict) else t)
              for t in _as_list(getattr(meeting, 'topics', None))]
    keywords = [str(k.get('word') if isinstance(k, dict) else k)
                for k in _as_list(getattr(meeting, 'keywords', None))]

    if body is None:
        body = _as_list(getattr(meeting, 'minutes_body', None))
        if isinstance(body, str):
            body = [line for line in body.split('\n') if line.strip()]

    speakers = {}
    for seg in transcriptions or []:
        speaker = seg.get('speaker') or 'SPEAKER_00'
        info = speakers.setdefault(speaker, {'count': 0, 'chars': 0})
        info['count'] += 1
        info['chars'] += len(seg.get('text') or '')
    total_chars = max(1, sum(v['chars'] for v in speakers.values()))
    speaker_parts = [f'{_display_speaker(name, speaker_map)}（{info["count"]} 句，'
                     f'{info["chars"] / total_chars * 100:.0f}%）'
                     for name, info in sorted(speakers.items())]

    transcript_text = ''.join(seg.get('text') or '' for seg in (transcriptions or []))
    kind = _meeting_kind(speakers, duration, topics, transcript_text, decisions, actions,
                         title=title)
    generic_title = title.strip() in _GENERIC_TITLES

    # ---- 章节/问答结构（纪要正文的骨架）：长会议用「分章要点 + 问答回顾」替代零散附录 ----
    outline = {'usable': False, 'chapters': [], 'qa': []}
    if transcriptions:
        try:
            from modules import minutes_outline
            outline = minutes_outline.build_outline(transcriptions)
        except Exception:
            outline = {'usable': False, 'chapters': [], 'qa': []}
    outline_usable = bool(outline.get('usable'))
    # 后台模型改写并核对过的分章要点（meeting.minutes_outline）优先于抽取版要点；
    # 没通过的章节在 stored 里没有，套用时自动保留抽取版
    stored_outline = _as_dict(getattr(meeting, 'minutes_outline', None))
    outline_rewritten = 0
    if outline_usable and (outline.get('chapters') or []) and stored_outline.get('chapters'):
        try:
            from modules import minutes_outline as _minutes_outline
            outline, outline_rewritten = _minutes_outline.apply_rewritten_points(outline, stored_outline)
        except Exception:
            outline_rewritten = 0
    chapters = outline.get('chapters') or []
    qa_pairs = outline.get('qa') or []
    agenda = []
    if outline_usable and chapters:
        try:
            agenda = minutes_outline.build_agenda(outline, topics, keywords)
        except Exception:
            agenda = []
    if not agenda:
        agenda = topics[:5]

    if kind == 'communication':
        # 短通话 / 客户沟通：用“摘要”作为正文，不把逐句转写当作纪要。
        lines = ['# 客户沟通纪要' if generic_title else f'# {title} · 客户沟通纪要', '']
        lines.append('| 项目 | 内容 |')
        lines.append('| --- | --- |')
        lines.append(f'| 沟通时间 | {created_text}（{format_duration(duration)}） |')
        location = getattr(meeting, 'location', None)
        if location:
            lines.append(f'| 沟通地点 | {location} |')
        host = getattr(meeting, 'host', None)
        if host:
            lines.append(f'| 主 持 人 | {host} |')
        lines.append(f'| 参会人员 | {len(speakers)} 人 |' if speakers else '| 参会人员 | — |')
        lines.append(f'| 记 录 人 | {getattr(meeting, "recorder", None) or _RECORDER_FALLBACK} |')
        lines.append('')

        summary_text = (getattr(meeting, 'summary', '') or '').strip()
        if not summary_text:
            summary_text = ('未识别到有效语音内容，无法生成沟通内容。'
                            if not transcriptions else '（摘要暂未生成，可查看会议记录全文）')
        lines.append('## 一、沟通内容')
        lines.append(summary_text)
        lines.append('')

        section_no = 2
        if decisions:
            lines.append(f'## {_CN_NUMBERS[section_no - 1]}、沟通结论')
            for index, item in enumerate(decisions, 1):
                text = _item_text(item).rstrip('。；;')
                if text:
                    lines.append(f'{index}. {text}。')
                    suffix = _evidence_suffix(item, speaker_map)
                    if suffix:
                        lines.append(f'   - 依据：{suffix}')
            lines.append('')
            section_no += 1

        table = _action_table(actions, speaker_map) if actions else None
        if table and len(table) > 1:
            lines.append(f'## {_CN_NUMBERS[section_no - 1]}、后续事项')
            for index, row in enumerate(table):
                lines.append('| ' + ' | '.join(row) + ' |')
                if index == 0:
                    lines.append('| --- | --- | --- | --- |')
            lines.append('')

        lines.append('---')
        lines.append('')
        lines.append(f'记录整理：{_RECORDER_FALLBACK}')
        lines.append(f'成文日期：{stamp_date}')
        lines.append('')
        lines.append('> 本沟通纪要由会议室智能合规分析系统依据录音自动整理生成，'
                     '沟通结论与人员姓名请以实际沟通结果为准；逐字记录见同目录《会议记录全文》，'
                     '合规检查结果见同目录《会议记录概要》及系统合规报告。')
        return '\n'.join(lines) + '\n'

    lines = ['# 会议纪要' if generic_title else f'# {title} · 会议纪要', '']

    # ---- 会议信息（表格，紧凑好读）----
    lines.append('| 项目 | 内容 |')
    lines.append('| --- | --- |')
    lines.append(f'| 会议时间 | {created_text}（{format_duration(duration)}） |')
    lines.append(f'| 会议地点 | {getattr(meeting, "location", None) or "—"} |')
    lines.append(f'| 主 持 人 | {getattr(meeting, "host", None) or "—"} |')
    if speakers:
        lines.append(f'| 参会人员 | {len(speakers)} 人：{"；".join(speaker_parts)} |')
    else:
        lines.append('| 参会人员 | — |')
    lines.append(f'| 记 录 人 | {getattr(meeting, "recorder", None) or _RECORDER_FALLBACK} |')
    lines.append(f'| 会议议题 | {"、".join(agenda) if agenda else "—"} |')
    lines.append('')

    # ---- 一、会议摘要 ----
    summary_text = (getattr(meeting, 'summary', '') or '').strip()
    if not summary_text:
        summary_text = ('未识别到有效语音内容，无法生成会议摘要。'
                        if not transcriptions else '（摘要暂未生成，可查看附录讨论要点与会议记录全文）')
    lines.append('## 一、会议摘要')
    lines.append(summary_text)
    lines.append('')

    # ---- 正文只放有内容的章节；章号按实际出现的章节连续编号 ----
    section_no = 2

    def _next_section(name):
        nonlocal section_no
        heading = f'## {_CN_NUMBERS[section_no - 1]}、{name}'
        section_no += 1
        return heading

    # 会议内容：按主题/时间分章，每章 2~4 条由转写原句提炼的要点
    chapter_blocks = []
    if outline_usable and chapters:
        for ch_index, chapter in enumerate(chapters, 1):
            bullets = chapter.get('bullets') or []
            if not bullets:
                continue
            chapter_title = (chapter.get('title') or '').strip() or '会议内容'
            block = [f'### （{_CN_NUMBERS[ch_index - 1]}）{chapter_title}'
                     f'（{format_clock(chapter.get("start"))}–{format_clock(chapter.get("end"))}）', '']
            for point in bullets:
                text = (point.get('text') or '').strip()
                if not text:
                    continue
                if not text.endswith(('。', '！', '？', '…', '；')):
                    text += '。'
                stamp = point.get('time_text') or format_clock(point.get('time'))
                block.append(f'- {text}（{stamp}）')
            block.append('')
            chapter_blocks.append(block)
    has_outline_content = bool(chapter_blocks or qa_pairs)
    if chapter_blocks:
        lines.append(_next_section('会议内容'))
        for block in chapter_blocks:
            lines.extend(block)

    # 培训会先给结构化的“培训要求”，不硬造待办
    training_requirements = []
    if not decisions and not actions and _is_training_meeting(topics, transcript_text):
        training_requirements = _training_requirements(body)
    if training_requirements:
        lines.append(_next_section('培训要求'))
        for index, text in enumerate(training_requirements, 1):
            lines.append(f'{index}. {text}。')
        lines.append('')

    if decisions:
        lines.append(_next_section('会议决定'))
        for index, item in enumerate(decisions, 1):
            text = _decision_sentence(item)
            if text:
                lines.append(f'{index}. {text}。')
                suffix = _evidence_suffix(item, speaker_map)
                if suffix:
                    lines.append(f'   - 依据：{suffix}')
        lines.append('')

    table = _action_table(actions, speaker_map) if actions else None
    if table and len(table) > 1:
        lines.append(_next_section('会议要求'))
        for index, row in enumerate(table):
            lines.append('| ' + ' | '.join(row) + ' |')
            if index == 0:
                lines.append('| --- | --- | --- | --- |')
        lines.append('')

    # 发布会/答记者问：问（时间）→ 答要点（时间）
    if qa_pairs:
        lines.append(_next_section('问答回顾'))
        for index, pair in enumerate(qa_pairs, 1):
            question = (pair.get('question') or '').strip()
            if not question:
                continue
            lines.append(f'### 问题 {index}（{format_clock(pair.get("ask_time"))}）')
            lines.append('')
            lines.append(f'**问：** {question}')
            lines.append('')
            lines.append('**答：**')
            for point in pair.get('answers') or []:
                text = (point.get('text') or '').strip()
                if not text:
                    continue
                if not text.endswith(('。', '！', '？', '…', '；')):
                    text += '。'
                stamp = point.get('time_text') or format_clock(point.get('time'))
                lines.append(f'- {text}（{stamp}）')
            lines.append('')

    # ---- 落款 ----
    lines.append('---')
    lines.append('')
    lines.append(f'记录整理：{_RECORDER_FALLBACK}')
    lines.append(f'成文日期：{stamp_date}')
    if keywords:
        lines.append(f'关键词：{"、".join(keywords[:12])}')
    lines.append('')
    tail_note = ('分章要点由模型依据转写原文改写并经原文核对，问答回顾由转写原句整理，'
                 '请对照时间核对；合规检查结果见文末附录。' if (has_outline_content and outline_rewritten) else
                 '分章要点与问答回顾由转写原句整理，只删口语、不改事实，请对照时间核对；'
                 '合规检查结果见文末附录。' if has_outline_content else
                 '详细讨论要点和合规检查结果见文末附录。')
    lines.append('> 本纪要由会议室智能合规分析系统依据录音自动整理生成，'
                 '议定事项与人员姓名请以会议实际表决结果为准；逐字发言见同目录《会议记录全文》，'
                 + tail_note)

    # ---- 附录：讨论要点。长会议已把要点放进正文“会议内容/问答回顾”，这里只给短会议兜底 ----
    if not has_outline_content:
        lines.append('')
        lines.append('## 附：讨论要点（系统整理，供核对）')
        empty_note = ('本次会议未识别到有效语音内容。' if not transcriptions
                      else '本次会议没有可用的转写内容。')
        if body:
            bullets = []
            for item in body:
                text = str(item).strip()
                # 缓存里可能是旧版带编号/引导语的条目，这里剥掉，避免「1. 1. 会议听取了，…」
                text = re.sub(r'^\d+[.、)]\s*', '', text)
                for lead in ('会议听取了', '会议认为', '会议指出', '会议强调',
                             '会议明确', '会议讨论了'):
                    if text.startswith(lead):
                        text = text[len(lead):].lstrip('，,：: ')
                        break
                text = text.strip().strip('。；; ')
                if not text:
                    continue
                if not text.endswith(('！', '？', '…')):
                    text += '。'
                bullets.append(f'{len(bullets) + 1}. {text}')
            if bullets:
                lines.extend(bullets)
            else:
                lines.append(empty_note)
        else:
            points = _discussion_points(transcriptions)
            if points:
                for index, item in enumerate(points, 1):
                    lines.append(f'{index}. {item["text"]}')
            else:
                lines.append(empty_note)
        lines.append('')

    # ---- 附录：合规检查结果 ----
    lines.append('## 附：合规检查结果（系统自动分析）')
    lines.extend(_compliance_lines(compliance))
    return '\n'.join(lines) + '\n'


def build_transcript_document(meeting, transcriptions):
    """会议记录全文：按说话人与时间排列的逐字记录（纪要的附件）。"""
    title = getattr(meeting, 'title', '') or '未命名会议'
    created = getattr(meeting, 'date', None) or getattr(meeting, 'created_at', None)
    created_text = (created.strftime('%Y年%m月%d日 %H时%M分')
                    if isinstance(created, datetime) else _MOMENT_PLACEHOLDER)
    duration = getattr(meeting, 'duration', 0) or 0

    speaker_map = _speaker_map_of(meeting)
    speakers = sorted({(seg.get('speaker') or 'SPEAKER_00') for seg in transcriptions or []})
    display_speakers = [_transcript_speaker(name, speaker_map) for name in speakers]
    char_count = sum(len(seg.get('text') or '') for seg in transcriptions or [])

    lines = [f'# {title} 会议记录（全文）', '']
    lines.append(f'会议名称：{title}')
    lines.append(f'时　　间：{created_text}（时长 {format_duration(duration)}）')
    lines.append(f'出席人员：{str(len(speakers)) + " 人（" + "、".join(display_speakers) + "）" if speakers else "—"}')
    lines.append('记录方式：FunASR paraformer-large 自动转写 + 标点恢复；'
                 '说话人由声纹聚类自动编号')
    lines.append(f'记录规模：{len(transcriptions or [])} 句，共 {char_count} 字')
    lines.append('')
    lines.append('---')
    lines.append('')
    for seg in transcriptions or []:
        text = (seg.get('text') or '').strip()
        if not text:
            continue
        lines.append(f'[{format_clock(seg.get("start_time"))}] '
                     f'{_transcript_speaker(seg.get("speaker") or "SPEAKER_00", speaker_map)}：{text}')
    if not transcriptions:
        lines.append('（未识别到有效语音内容，无转写记录）')
    lines.append('')
    lines.append('---')
    lines.append(f'*全文由系统自动转写，未经人工校对；纪要见同目录《会议纪要》。*')
    return '\n'.join(lines) + '\n'


# ------------------------------------------------------------------ 写盘


def write_documents(meeting, transcriptions=None, compliance=None, root=None, body=None):
    """
    为一场会议写出三份文件，返回 {directory, minutes, summary, transcript}。

    meeting 可以是数据库模型对象，也可以是带同名属性的普通对象；
    transcriptions 支持 [{'speaker','text','start_time','end_time'}, ...]；
    body 是归纳好的纪要正文条目（不传时用 meeting.minutes_body 缓存）。
    """
    root = root or DEFAULT_ROOT
    created = getattr(meeting, 'date', None) or getattr(meeting, 'created_at', None)
    directory = meeting_directory(root, created, getattr(meeting, 'title', ''), getattr(meeting, 'id', 0))
    os.makedirs(directory, exist_ok=True)

    minutes_path = os.path.join(directory, MINUTES_NAME)
    summary_path = os.path.join(directory, SUMMARY_NAME)
    transcript_path = os.path.join(directory, TRANSCRIPT_NAME)
    _write(minutes_path, build_minutes_document(meeting, transcriptions, compliance, body=body))
    _write(summary_path, build_summary_document(meeting, transcriptions, compliance))
    _write(transcript_path, build_transcript_document(meeting, transcriptions))
    return {'directory': directory, 'minutes': minutes_path, 'summary': summary_path,
            'transcript': transcript_path}


def describe_documents(meeting, root=None):
    """返回该会议各文档的现状（不生成），供接口与前端展示。"""
    root = root or DEFAULT_ROOT
    created = getattr(meeting, 'date', None) or getattr(meeting, 'created_at', None)
    directory = meeting_directory(root, created, getattr(meeting, 'title', ''), getattr(meeting, 'id', 0))
    files = []
    for kind, name in DOCUMENT_KINDS:
        path = os.path.join(directory, name)
        exists = os.path.exists(path)
        files.append({
            'kind': kind,
            'name': name,
            'path': path,
            'exists': exists,
            'size': os.path.getsize(path) if exists else 0,
        })
    return {'directory': directory, 'files': files}


def schedule_refinement(meeting_id, delay=0.0):
    """
    后台用大模型重新归纳纪要正文，完成后刷新文档文件。

    为什么放后台：1.5B 模型改写要 30~60 秒（本机 CPU），让用户干等不值得 ——
    分析一结束就先用规则归纳写出一份可用纪要（瞬间完成），这里再在后台把措辞
    换成公文体（口语转规范语），改完自动刷新文件。用户不需要做任何操作，
    再次打开纪要时看到的就是改写版。

    Returns:
        True 表示已排入后台线程；False 表示没排（没有转写内容 / 线程创建失败）。
    """
    import threading

    try:
        refining_key = int(meeting_id)
    except (TypeError, ValueError):
        refining_key = None

    def _worker():
        try:
            _run_refinement()
        finally:
            if refining_key is not None:
                with _refining_lock:
                    _refining_ids.discard(refining_key)

    def _run_refinement():
        try:
            time.sleep(delay)
        except Exception:
            pass
        # 摘要（会议梗概）和纪要正文共用同一个本地大模型，串行执行。先等摘要优化
        # 结束再改写纪要：用户最先看到、最关心的是梗概，约 1 分钟先出；否则两个
        # 线程抢锁顺序不定，梗概可能被排在纪要后面多等一分钟。长会议摘要（抽象式
        # 候选 + 证据式回退）本机 CPU 要 5~7 分钟，所以等待上限放到 20 分钟；
        # 摘要线程异常退出时 pending 标记会在 finally 清掉，不会卡死这里。
        try:
            from modules import meeting_store as _meeting_store

            deadline = time.time() + 1200
            while _meeting_store.is_summary_pending(meeting_id) and time.time() < deadline:
                time.sleep(0.5)
        except Exception as exc:
            print(f'[纪要] 等待摘要优化结束失败（继续改写）: {exc}')
        try:
            from app import app as flask_app
            from database import db
            from models import ComplianceReport, Meeting, Transcription
        except Exception as exc:
            print(f'[纪要] 后台改写不可用（无法导入应用上下文）: {exc}')
            return

        try:
            with flask_app.app_context():
                meeting = Meeting.query.get(meeting_id)
                if not meeting:
                    return
                segments = [t.to_dict() for t in
                            Transcription.query.filter_by(meeting_id=meeting_id)
                            .order_by(Transcription.start_time).all()]
                if not segments:
                    return

                from modules import minutes_outline
                from modules.text_analyzer import distill_minutes, extract_meeting_insights

                keywords = _as_list(getattr(meeting, 'keywords', None))
                topics = [str(t.get('topic') if isinstance(t, dict) else t)
                          for t in _as_list(getattr(meeting, 'topics', None))]
                transcript_text = ''.join(segment.get('text') or '' for segment in segments)

                # 每次后台改写都基于刚构建的 outline 重新生成分章改写
                outline = {'usable': False, 'chapters': [], 'qa': []}
                try:
                    outline = minutes_outline.build_outline(segments)
                except Exception as exc:
                    print(f'[纪要] 会议 {meeting_id} 构建章节失败: {exc}')
                outline_usable = bool(outline.get('usable')) and bool(outline.get('chapters'))

                # 短会议/培训会：沿用「按决策+要点+关键词归纳成公文条目」的旧路
                body = None
                if not outline_usable or _is_training_meeting(topics, transcript_text):
                    insights = extract_meeting_insights(segments, keywords=keywords)
                    body = distill_minutes(
                        transcript_text,
                        decisions=_as_list(meeting.decisions),
                        actions=_as_list(meeting.action_items),
                        keywords=keywords,
                        use_model=True,
                        insights=insights,
                    )
                    if body:
                        meeting.minutes_body = json.dumps(body, ensure_ascii=False)

                # 长会议：分章要点由模型改写原文，逐条经原文核对后套用；未过核对的章节保留抽取版
                rewritten_done = False
                if outline_usable:
                    from modules import outline_rewriter

                    started = time.time()
                    result = None
                    try:
                        result = outline_rewriter.rewrite_chapters(segments, outline, use_model=True)
                    except Exception as exc:
                        print(f'[纪要] 会议 {meeting_id} 分章要点模型改写失败（保留抽取版）: {exc}')
                    if result is not None and result.get('chapters'):
                        meeting.minutes_outline = json.dumps(
                            {'version': 1, 'chapters': result['chapters']}, ensure_ascii=False)
                        rewritten_done = True
                        print(f'[纪要] 会议 {meeting_id} 分章要点已改写：{result["rewritten"]}/{result["total"]} 章'
                              f'通过原文核对，退回抽取版 {result["fallback"]} 章，'
                              f'用时 {time.time() - started:.1f}s')
                    elif result is not None:
                        meeting.minutes_outline = None
                        print(f'[纪要] 会议 {meeting_id} 分章要点改写全部未通过核对（保留抽取版）')
                    else:
                        print(f'[纪要] 会议 {meeting_id} 分章要点模型不可用（保留抽取版）')

                if not body and not rewritten_done:
                    print(f'[纪要] 会议 {meeting_id} 后台改写没有结果，保留规则版')
                    return

                # 摘要线程可能在本线程改写期间才结束（或等待超时）。先提交本次改写
                # 结果，再让 meeting 过期重读，确保写文档用的是库里最新的摘要，而不是
                # 本线程开始时加载的旧抽取式摘要（实测 116 场出现过文档摘要回退）。
                try:
                    db.session.commit()
                    db.session.expire(meeting)
                except Exception:
                    db.session.rollback()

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
                stored = write_documents(meeting, segments, compliance=compliance, body=body)
                meeting.documents_dir = stored['directory']
                db.session.commit()
                print(f'[纪要] 会议 {meeting_id} 后台改写已刷新文档'
                      f'（正文要点改写={bool(body)}，分章要点改写={rewritten_done}）')
        except Exception as exc:
            print(f'[纪要] 会议 {meeting_id} 后台改写失败（保留规则版）: {exc}')

    try:
        if refining_key is not None:
            with _refining_lock:
                _refining_ids.add(refining_key)
        thread = threading.Thread(target=_worker, daemon=True,
                                 name=f'minutes-refine-{meeting_id}')
        thread.start()
        return True
    except Exception as exc:
        if refining_key is not None:
            with _refining_lock:
                _refining_ids.discard(refining_key)
        print(f'[纪要] 后台改写线程创建失败: {exc}')
        return False
