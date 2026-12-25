# -*- coding: utf-8 -*-
"""
会议纪要「分章要点 + 问答回顾」结构测试（minutes_outline + minutes_writer 集成）。

不加载任何语音/大模型，纯规则，几秒跑完：
    python tests/test_minutes_outline.py
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


def seg(text, start, end, speaker='SPEAKER_00'):
    return {'speaker': speaker, 'start_time': float(start), 'end_time': float(end), 'text': text}


# 模拟一场发布会：开场 + 两条列举主题 + 提问环节（两组有效问答 + 一组答案太短应被弃）
PRESS = [
    seg('各位媒体朋友，大家下午好，欢迎出席今天的新闻发布会。', 0, 6),
    seg('下面我向大家介绍今年外贸和对外开放的总体情况。', 6, 12),
    seg('第一，关于对外开放，中国始终坚持互利共赢，推动高水平对外开放。', 12, 20),
    seg('我们持续扩大市场准入，全面实施外资准入负面清单，制造业领域已经全面放开。', 20, 30),
    seg('同时不断优化营商环境，为各类企业提供更加公平、透明、可预期的发展环境。', 30, 42),
    seg('第二，关于多边贸易体制，中国坚定维护以世界贸易组织为核心的多边贸易体制。', 42, 54),
    seg('我们积极参与世贸组织改革，推动争端解决机制恢复正常运转。', 54, 64),
    seg('中国始终是经济全球化的坚定支持者和积极参与者，愿同各方共享发展机遇。', 64, 78),
    seg('下面进入提问环节，请记者提问。', 78, 82),
    seg('我是人民日报记者，请问中国在扩大开放方面有哪些新的举措？', 82, 90, 'SPEAKER_01'),
    seg('谢谢你的提问。', 90, 92),
    seg('我们将继续扩大高水平对外开放，稳步扩大制度型开放。', 92, 100),
    seg('下一步会进一步缩减外资准入负面清单，推动更多领域对外资开放。', 100, 112),
    seg('同时我们也会持续优化市场化、法治化、国际化的营商环境。', 112, 124),
    seg('我是新华社记者，请问中国如何维护多边贸易体制？', 124, 132, 'SPEAKER_01'),
    seg('这个问题我来回答。', 132, 134),
    seg('中国将坚定维护多边贸易体制的权威性和有效性。', 134, 144),
    seg('我们支持世贸组织进行必要改革，让贸易规则更加适应时代发展需要。', 144, 158),
    seg('中国愿与各方一道推动建设开放型世界经济。', 158, 168),
    seg('我是经济日报记者，请问您对明年外贸形势怎么看？', 168, 176, 'SPEAKER_01'),
    seg('谢谢。', 176, 177),
    seg('好的。', 177, 178),
    seg('谢谢大家，今天的发布会到此结束。', 178, 182),
]

SHORT = [
    seg('那我们定一下下一步的行动计划。', 0, 3),
    seg('我这边周五可以出一个可演示的版本。', 3, 8),
    seg('好，那就这么定了。', 8, 11),
]


def main():
    from modules import minutes_outline as mo
    from modules import minutes_writer as mw

    print('-' * 70)
    print('1. split_sentences 按标点切句并摊时间')
    sentences = mo.split_sentences([seg('第一句话在这里。第二句话也在这里！第三句话？', 10, 22)])
    record('切成 3 句', len(sentences) == 3, str(len(sentences)))
    record('时间为单调递增', all(sentences[i]['start'] <= sentences[i + 1]['start'] for i in range(2)))
    record('首句从 10s 起、末句收在 22s',
           abs(sentences[0]['start'] - 10) < 0.01 and abs(sentences[-1]['end'] - 22) < 0.01,
           f"{sentences[0]['start']:.2f}..{sentences[-1]['end']:.2f}")
    record('保留 speaker', mo.split_sentences([seg('一句。', 0, 2, 'SPEAKER_03')])[0]['speaker'] == 'SPEAKER_03')

    print('-' * 70)
    print('2. 短转写不可用，退回旧版式')
    outline = mo.build_outline(SHORT)
    record('短转写 usable=False', outline['usable'] is False)
    record('短转写无章节、无问答', not outline['chapters'] and not outline['qa'])
    record('空转写不报错', mo.build_outline([])['usable'] is False)

    print('-' * 70)
    print('3. 长转写：分章 + 问答')
    outline = mo.build_outline(PRESS)
    chapters = outline['chapters']
    qa = outline['qa']
    record('usable=True', outline['usable'] is True)
    record('至少 2 个章节', len(chapters) >= 2, f'{len(chapters)} 章：' + ' / '.join(c['title'] for c in chapters))
    record('章节标题非空', all(c['title'].strip() for c in chapters))
    record('章节时间有序', all(c['start'] < c['end'] for c in chapters))
    record('每章有点', all(len(c.get('bullets') or []) >= 1 for c in chapters))
    record('要点带时间', all((p.get('time') is not None) for c in chapters for p in c['bullets']))
    record('识别出 2 组有效问答', len(qa) == 2, f'{len(qa)} 组')
    if qa:
        record('第 1 问是人民日报提问', '人民日报' in qa[0]['question'] or '扩大开放' in qa[0]['question'],
               qa[0]['question'][:60])
        record('第 1 问不带回答开头“谢谢你的提问”', '谢谢你的提问' not in qa[0]['question'])
        record('第 1 问时间在提问环节内', 80 <= float(qa[0]['ask_time']) <= 92, str(qa[0]['ask_time']))
        record('第 1 组答案有点', len(qa[0]['answers']) >= 1)
        record('第 1 组答案不含答前客套', all('谢谢你的提问' not in a['text'] for a in qa[0]['answers']))
    if len(qa) >= 2:
        record('第 2 问是多边贸易体制问题', '多边贸易' in qa[1]['question'], qa[1]['question'][:60])
        record('第 2 问不把上一组答案带进来',
               '营商环境' not in qa[1]['question'] and '负面清单' not in qa[1]['question'],
               qa[1]['question'][:60])
    record('答案太短的第三组被丢弃', all('明年外贸' not in q['question'] for q in qa))

    print('-' * 70)
    print('4. build_agenda 会议议题')
    agenda = mo.build_agenda(outline)
    record('议题来自章节标题', len(agenda) >= 2 and '答记者问' in agenda, str(agenda))
    record('议题不超过 5 个', len(agenda) <= 5)
    record('无 outline 时退回 topics',
           mo.build_agenda({'chapters': [], 'qa': []}, topics=[{'topic': '工作汇报'}, {'topic': '项目讨论'}]) == ['工作汇报', '项目讨论'])

    print('-' * 70)
    print('5. build_minutes_document 使用分章结构')
    class FakeMeeting:
        id = 9001
        title = '对外开放专题发布会'
        date = None
        created_at = None
        location = '北京'
        host = '新闻办公室'
        recorder = ''
        total_score = None
        score_level = ''
        summary = '会议介绍了扩大开放和多边贸易体制的有关情况。'
        keywords = '[]'
        topics = '[{"topic": "工作汇报"}, {"topic": "项目讨论"}]'
        minutes_body = ''
        sentiment = '{}'
        audio_quality = '{}'
        action_items = '[]'
        decisions = '[]'

    m = FakeMeeting()
    md = mw.build_minutes_document(m, PRESS)
    record('有“二、会议内容”', '## 二、会议内容' in md)
    record('章节标题带序号', '### （一）' in md and '### （二）' in md)
    record('有“三、问答回顾”', '## 三、问答回顾' in md)
    record('问答呈现为 问/答', '**问：**' in md and '**答：**' in md and '### 问题 1' in md)
    record('会议议题用了分章标题', '| 会议议题 |' in md and '答记者问' in md.split('## 一、')[0])
    record('已分章时不再输出旧版“附：讨论要点”', '附：讨论要点' not in md)
    record('章号连续（二→三）', md.index('## 二、会议内容') < md.index('## 三、问答回顾'))
    record('免责声明提示分章要点来源', '分章要点与问答回顾由转写原句整理' in md)

    print('-' * 70)
    print('6. 与决定/要求共存时章号连续编号')
    m2 = FakeMeeting()
    m2.id = 9002
    m2.decisions = '[{"text": "决定自明年起扩大服务业开放试点", "speaker": "SPEAKER_00", "time": 20.0}]'
    m2.action_items = '[{"text": "由商务部牵头制定试点方案", "owner": "商务部", "deadline": "明年一月底", "source": "manual", "human_edited": true}]'
    md2 = mw.build_minutes_document(m2, PRESS)
    record('有“二、会议内容”', '## 二、会议内容' in md2)
    record('有“三、会议决定”', '## 三、会议决定' in md2)
    record('有“四、会议要求”', '## 四、会议要求' in md2)
    record('有“五、问答回顾”', '## 五、问答回顾' in md2)
    positions = [md2.find(x) for x in ('## 二、会议内容', '## 三、会议决定', '## 四、会议要求', '## 五、问答回顾')]
    record('章顺序正确', all(p >= 0 for p in positions) and positions == sorted(positions), str(positions))

    print('-' * 70)
    print('7. 短会议保持旧版式')
    md3 = mw.build_minutes_document(m, SHORT, body=['会议讨论了下一步行动计划。', '会议明确了周五给出演示版本。'])
    record('短会议无“会议内容”', '## 会议内容' not in md3)
    record('短会议无“问答回顾”', '## 问答回顾' not in md3)
    record('短会议保留“附：讨论要点”', '## 附：讨论要点' in md3)
    record('短会议正文仍从摘要开始', '## 二、' not in md3, '')

    print('-' * 70)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f'汇总: {passed}/{len(RESULTS)} 通过')
    return 0 if passed == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
