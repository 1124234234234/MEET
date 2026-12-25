# -*- coding: utf-8 -*-
"""
长会议纪要「分章要点模型改写 + 原文核对」测试（outline_rewriter + minutes_outline + 集成）。

不加载真实大模型：用伪模型/伪改写函数验证解析、核对、退回、套用与后台集成。
    python tests/test_outline_rewriter.py
"""
import json
import os
import sys
import tempfile
import time

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

_TMP = tempfile.mkdtemp(prefix='outline_rewriter_test_')
os.environ['DATABASE_URL'] = 'sqlite:///' + os.path.join(_TMP, 'test.db').replace('\\', '/')
os.environ['RECORDS_ROOT'] = os.path.join(_TMP, 'records')
os.environ['ENABLE_TEXT_MODELS'] = 'false'

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


def seg(text, start, end, speaker='SPEAKER_00'):
    return {'speaker': speaker, 'start_time': float(start), 'end_time': float(end), 'text': text}


LONG = [
    seg('各位媒体朋友，大家下午好，欢迎出席今天的新闻发布会。', 0, 6),
    seg('下面我向大家介绍今年外贸和对外开放的总体情况。', 6, 12),
    seg('中国始终坚持互利共赢，推动高水平对外开放。', 12, 20),
    seg('我们持续扩大市场准入，全面实施外资准入负面清单，制造业领域已经全面放开。', 20, 30),
    seg('同时不断优化营商环境，为各类企业提供更加公平、透明、可预期的发展环境。', 30, 42),
    seg('中国坚定维护以世界贸易组织为核心的多边贸易体制。', 42, 50),
    seg('我们积极参与世贸组织改革，推动争端解决机制恢复正常运转。', 50, 60),
    seg('中国始终是经济全球化的坚定支持者和积极参与者，愿同各方共享发展机遇。', 60, 72),
    seg('下一步会进一步缩减外资准入负面清单，推动更多领域对外资开放。', 72, 82),
    seg('同时我们也会持续优化市场化、法治化、国际化的营商环境。', 82, 94),
    seg('我们还将推动服务贸易创新发展，为各国企业提供更多市场机遇。', 94, 104),
    seg('中国愿同各国一道，共同维护多边贸易体制，推动建设开放型世界经济。', 104, 116),
]


class _FakeTensor:
    def __init__(self, n=5):
        self.n = n

    @property
    def shape(self):
        return (1, self.n)

    def to(self, device):
        return self


class FakeTokenizer:
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return 'prompt'

    def __call__(self, prompt, return_tensors='pt', truncation=True, max_length=2048):
        return {'input_ids': _FakeTensor(5)}

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(str(x) for x in ids)


class FakeModel:
    device = 'cpu'

    def __init__(self, replies):
        self.replies = list(replies)
        self.kwargs = []

    def generate(self, **kwargs):
        self.kwargs.append(kwargs)
        reply = self.replies.pop(0) if self.replies else '[]'
        return [[0, 0, 0, 0, 0] + list(reply)]


def test_clean_point_and_meta():
    print('\n[1] clean_point 不再从词中间硬切 / 串场句不当要点')
    from modules import minutes_outline as mo

    sentence = ('中方表示，中国加入世界贸易组织以来，始终坚持权利与义务相平衡的原则，'
                '不断扩大市场准入，持续优化营商环境，与各国分享发展机遇，为世界经济增长作出重要贡献。')
    cleaned = mo.clean_point(sentence)
    record('72 字以上的完整句整句保留', len(cleaned) >= 70 and '作出重要贡献' in cleaned and not cleaned.endswith('…'),
           f'{len(cleaned)} 字')
    record('保留句末标点', cleaned.endswith('。'))

    too_long = '，'.join(['这是一段很长很长的转写内容用来测试上限' + str(i) for i in range(12)]) + '。'
    cut = mo.clean_point(too_long)
    record('超过 150 字才截断', len(cut) <= mo.MAX_BULLET_HARD_CHARS + 2 and cut.endswith(('…', '。')), f'{len(cut)} 字')

    meta = seg('上升到第二问，根据海关总署的统计，货物贸易增长了一倍多。', 0, 5)
    record('「上升到第二问…」不算要点', mo._is_point_candidate(meta) is False)
    record('普通陈述仍算要点',
           mo._is_point_candidate(seg('中国持续扩大市场准入，制造业领域已经全面放开。', 0, 5)) is True)


def test_apply_rewritten_points():
    print('\n[2] apply_rewritten_points 按章节时间套用')
    from modules import minutes_outline as mo

    outline = {'chapters': [
        {'title': '开放', 'start': 0.0, 'end': 10.0, 'bullets': [{'text': '抽取版一。'}]},
        {'title': '贸易', 'start': 10.0, 'end': 20.0, 'bullets': [{'text': '抽取版二。'}]},
    ], 'qa': [], 'usable': True}
    stored = {'version': 1, 'chapters': [
        {'title': '开放', 'start': 0.0, 'end': 10.0,
         'bullets': [{'text': '改写后的要点。', 'time': 1.0, 'time_text': '00:01'}]},
    ]}
    merged, replaced = mo.apply_rewritten_points(outline, stored)
    record('只替换匹配到的章节', replaced == 1)
    record('第一章用改写要点', merged['chapters'][0]['bullets'][0]['text'] == '改写后的要点。'
           and merged['chapters'][0]['bullets'][0]['time_text'] == '00:01')
    record('没通过的章节保留抽取版', merged['chapters'][1]['bullets'][0]['text'] == '抽取版二。')
    record('不改动入参', outline['chapters'][0]['bullets'][0]['text'] == '抽取版一。')
    record('空 stored 原样返回', mo.apply_rewritten_points(outline, None)[1] == 0)


def test_parse_and_prompt():
    print('\n[3] 解析模型输出 / 拼提示词')
    from modules import outline_rewriter as ow

    prompt = ow.build_points_prompt('开放与市场', '中国持续扩大市场准入。')
    record('提示词含章节标题', '开放与市场' in prompt)
    record('提示词要求只依据原文', '只依据原文' in prompt and 'evidence' in prompt)
    record('提示词含原文', '中国持续扩大市场准入。' in prompt)

    raw = '好的，结果如下：\n```json\n[{"text":"A","evidence":"B",},]\n```'
    parsed = ow._parse_points_json(raw)
    record('解析带围栏/尾逗号的数组', isinstance(parsed, list) and len(parsed) == 1 and parsed[0]['text'] == 'A')
    record('非 JSON 返回 None', ow._parse_points_json('模型说了一堆话') is None)
    record('空返回 None', ow._parse_points_json('') is None)
    # 实测 116 场第二章：1.5B 漏写键名引号（text: … evidence: …），标准 json 解析失败
    loose = ('[\n  {"text": "中国通过加入世贸组织深化改革开放。", "evidence": "中国加入世贸组织后，改革开放不断深化。"},\n'
             '  {\n    text: "中国货物贸易和服务业出口显著增长，国际地位提升。",\n'
             '    evidence: "货物贸易和服务业出口分别增长一倍多。"\n  }\n]')
    parsed = ow._parse_points_json(loose)
    record('容错：键名漏引号也能解析', isinstance(parsed, list) and len(parsed) == 2)
    record('容错：文本与依据都取到',
           bool(parsed) and parsed[1]['text'].startswith('中国货物贸易和服务业出口显著增长')
           and parsed[1]['evidence'].startswith('货物贸易和服务业出口'))
    record('容错：text 缺失的块跳过',
           ow._parse_points_json('[{"evidence":"只给了依据"}]') is None)
    record('容错：中文引号与冒号',
           (ow._parse_points_json('[{“text”：“要点一。”，“evidence”：“原文一。”}]') or [{}])[0].get('text') == '要点一。')


def test_rewrite_guard():
    print('\n[4] 伪模型：逐条核对、拒绝编造、失败章节退回')
    from modules import outline_rewriter as ow
    from modules import minutes_outline as mo
    import modules.text_analyzer as ta

    outline = {'chapters': [
        {'title': '开放举措', 'start': 0.0, 'end': 42.0},
        {'title': '多边贸易', 'start': 42.0, 'end': 72.0},
    ]}
    good = json.dumps([
        {'text': '中方将继续扩大市场开放，推动高水平对外开放。',
         'evidence': '中国始终坚持互利共赢，推动高水平对外开放'},
        {'text': '明年将投入一百亿元用于补贴。',
         'evidence': '中国始终坚持互利共赢，推动高水平对外开放'},
    ], ensure_ascii=False)
    bad_json = '这不是 JSON，模型没有按格式输出'
    model = FakeModel([good, bad_json])
    orig_get, orig_enabled = ta.get_qwen_model, ta.text_models_enabled
    ta.get_qwen_model = lambda: (model, FakeTokenizer())
    ta.text_models_enabled = lambda: True
    try:
        result = ow.rewrite_chapters(LONG, outline, use_model=True)
        record('两章里只一章通过', result['rewritten'] == 1 and result['total'] == 2 and result['fallback'] == 1,
               str({k: result[k] for k in ('total', 'rewritten', 'fallback')}))
        bullets = result['chapters'][0]['bullets']
        record('编造数字的条目被拒绝', len(bullets) == 1 and '一百亿' not in bullets[0]['text'])
        record('接受的条目带时间', 'time' in bullets[0] and bullets[0]['time_text'])
        record('贪心解码', model.kwargs and model.kwargs[0].get('do_sample') is False)

        # 第一人称残留/口语残留应被丢弃 → 该章退回
        first_person = json.dumps([{'text': '我们将继续扩大市场开放，推动高水平对外开放。',
                                    'evidence': '我们持续扩大市场准入，全面实施外资准入负面清单'}],
                                  ensure_ascii=False)
        model2 = FakeModel([first_person])
        ta.get_qwen_model = lambda: (model2, FakeTokenizer())
        result2 = ow.rewrite_chapters(LONG, {'chapters': [{'title': '开放', 'start': 0.0, 'end': 42.0}]})
        record('第一人称改写被丢弃并退回', result2['rewritten'] == 0 and result2['fallback'] == 1)

        ta.text_models_enabled = lambda: False
        record('模型不可用返回 None', ow.rewrite_chapters(LONG, outline) is None)
    finally:
        ta.get_qwen_model, ta.text_models_enabled = orig_get, orig_enabled


def test_writer_uses_rewritten():
    print('\n[5] 文档生成套用改写要点并改尾注')
    from modules import minutes_outline as mo
    from modules import minutes_writer as mw

    class FakeMeeting:
        id = 8801
    m = FakeMeeting()
    outline = mo.build_outline(mw_segments := LONG)
    stored = {'version': 1, 'chapters': [{
        'start': outline['chapters'][0]['start'], 'end': outline['chapters'][0]['end'],
        'title': outline['chapters'][0]['title'],
        'bullets': [{'text': '模型改写后的第一条要点。', 'time': 1.0, 'time_text': '00:01'}],
    }]}
    m.title = '长会议改写测试'
    m.summary = '这是摘要。'
    m.keywords = '[]'
    m.topics = '[{"topic":"对外开放"}]'
    m.decisions = '[]'
    m.action_items = '[]'
    m.minutes_body = None
    m.minutes_outline = json.dumps(stored, ensure_ascii=False)
    m.location = ''
    m.host = ''
    m.recorder = ''
    m.speaker_names = '{}'
    m.minutes_confirmed_at = None
    m.created_at = None
    m.documents_dir = ''
    md = mw.build_minutes_document(m, mw_segments)
    record('文档使用改写后的要点', '模型改写后的第一条要点。' in md)
    record('正文尾注说明经模型改写并核对', '分章要点由模型依据转写原文改写并经原文核对' in md)
    record('仍保留会议内容章节', '## 二、会议内容' in md)


def test_background_refinement():
    print('\n[6] 后台 _run_refinement：长会议走分章改写并持久化')
    from app import app
    from database import db
    from models import Meeting, Transcription
    from modules import minutes_writer, minutes_outline, outline_rewriter

    with app.app_context():
        meeting = Meeting(title='长会议改写集成测试', status='finished', duration=94,
                          summary='这是摘要。', keywords='[]', topics='[{"topic":"对外开放"}]',
                          decisions='[]', action_items='[]', speaker_names='{}', minutes_body=None)
        db.session.add(meeting)
        db.session.commit()
        for item in LONG:
            db.session.add(Transcription(meeting_id=meeting.id, speaker=item['speaker'],
                                         text=item['text'], start_time=item['start_time'],
                                         end_time=item['end_time'], confidence=1.0, language='zh'))
        db.session.commit()
        meeting_id = meeting.id
        segments = [t.to_dict() for t in Transcription.query.filter_by(meeting_id=meeting_id)
                    .order_by(Transcription.start_time).all()]
        outline = minutes_outline.build_outline(segments)
        record('长转写可构建章节', outline['usable'] and len(outline['chapters']) >= 1,
               f'{len(outline["chapters"])} 章')

    calls = []

    def fake_rewrite(transcriptions, outline_arg, use_model=True):
        calls.append(1)
        chapters = []
        for index, ch in enumerate(outline_arg['chapters'], 1):
            chapters.append({'start': ch['start'], 'end': ch['end'], 'title': ch['title'],
                             'bullets': [{'text': f'模型改写要点第{index}条：中方持续推进高水平对外开放。',
                                          'time': ch['start'], 'time_text': '00:00'}]})
        return {'chapters': chapters, 'total': len(chapters), 'rewritten': len(chapters), 'fallback': 0}

    original = outline_rewriter.rewrite_chapters
    outline_rewriter.rewrite_chapters = fake_rewrite
    try:
        ok = minutes_writer.schedule_refinement(meeting_id)
        record('后台任务已排入', ok is True)
        deadline = time.time() + 60
        done = False
        while time.time() < deadline:
            with app.app_context():
                db.session.expire_all()
                m = Meeting.query.get(meeting_id)
                if m and m.minutes_outline and not minutes_writer.is_refining(meeting_id):
                    done = True
                    break
            time.sleep(0.3)
        record('分章要点改写已调用', len(calls) == 1, f'调用 {len(calls)} 次')
        record('改写结果已落库', done)
        if done:
            stored = json.loads(m.minutes_outline)
            record('minutes_outline 为版本 1 的章节列表',
                   stored.get('version') == 1 and len(stored.get('chapters') or []) == len(outline['chapters']))
            path = os.path.join(m.documents_dir, '会议纪要.md')
            text = open(path, encoding='utf-8').read() if os.path.exists(path) else ''
            record('文档已刷新为改写要点', '模型改写要点第1条' in text, path)
            record('文档尾注为核对说明', '经原文核对' in text)
    finally:
        outline_rewriter.rewrite_chapters = original


def test_refinement_uses_latest_summary():
    print('\n[8] 改写期间摘要线程写入新摘要：刷新文档必须用库里最新值')
    import sqlite3
    from app import app
    from database import db
    from models import Meeting, Transcription
    from modules import minutes_writer, outline_rewriter

    with app.app_context():
        meeting = Meeting(title='改写与摘要并发测试', status='finished', duration=116,
                          summary='旧抽取式摘要：本次会议围绕工作汇报展开。',
                          keywords='[]', topics='[]', decisions='[]', action_items='[]',
                          speaker_names='{}', minutes_body=None)
        db.session.add(meeting)
        db.session.commit()
        for item in LONG:
            db.session.add(Transcription(meeting_id=meeting.id, speaker=item['speaker'],
                                         text=item['text'], start_time=item['start_time'],
                                         end_time=item['end_time'], confidence=1.0, language='zh'))
        db.session.commit()
        meeting_id = meeting.id

    new_summary = '后台摘要线程后来写入的新摘要：中国持续推进高水平对外开放。'
    db_path = os.path.join(_TMP, 'test.db')

    def fake_rewrite(transcriptions, outline_arg, use_model=True):
        # 模拟摘要线程在本线程改写期间结束：用另一条 SQLite 连接把新摘要写进库，
        # 改写线程自己会话里的 meeting 对象仍拿着旧摘要（与 116 场实测一致）。
        con = sqlite3.connect(db_path)
        try:
            con.execute('UPDATE meeting SET summary=? WHERE id=?', (new_summary, meeting_id))
            con.commit()
        finally:
            con.close()
        chapters = [{'start': ch['start'], 'end': ch['end'], 'title': ch['title'],
                     'bullets': [{'text': '模型改写要点：中方持续推进高水平对外开放。',
                                  'time': ch['start'], 'time_text': '00:00'}]}
                    for ch in outline_arg['chapters']]
        return {'chapters': chapters, 'total': len(chapters), 'rewritten': len(chapters), 'fallback': 0}

    original = outline_rewriter.rewrite_chapters
    outline_rewriter.rewrite_chapters = fake_rewrite
    try:
        ok = minutes_writer.schedule_refinement(meeting_id)
        record('并发场景后台任务已排入', ok is True)
        deadline = time.time() + 60
        done = False
        path = ''
        while time.time() < deadline:
            with app.app_context():
                db.session.expire_all()
                m = Meeting.query.get(meeting_id)
                if m and m.minutes_outline and not minutes_writer.is_refining(meeting_id):
                    path = os.path.join(m.documents_dir or '', '会议纪要.md')
                    done = True
                    break
            time.sleep(0.3)
        record('改写完成并落库', done)
        text = open(path, encoding='utf-8').read() if path and os.path.exists(path) else ''
        record('文档摘要为最新（后台摘要线程）', new_summary in text)
        record('文档摘要不再是旧抽取式', '旧抽取式摘要' not in text)
        record('文档同时包含改写后的分章要点', '模型改写要点' in text)
    finally:
        outline_rewriter.rewrite_chapters = original


def test_extraction_refresh_keeps_rewritten_outline():
    print('\n[9] 抽取线程写文档前重读：不能把已改写章节冲回抽取版')
    import sqlite3
    from app import app
    from database import db
    from models import Meeting, Transcription
    from modules import minutes_extractor, minutes_outline

    with app.app_context():
        meeting = Meeting(title='抽取与改写并发测试', status='finished', duration=116,
                          summary='旧摘要。', keywords='[]', topics='[{"topic":"对外开放"}]',
                          decisions='[]', action_items='[]', speaker_names='{}', minutes_body=None)
        db.session.add(meeting)
        db.session.commit()
        for item in LONG:
            db.session.add(Transcription(meeting_id=meeting.id, speaker=item['speaker'],
                                         text=item['text'], start_time=item['start_time'],
                                         end_time=item['end_time'], confidence=1.0, language='zh'))
        db.session.commit()
        meeting_id = meeting.id
        segments = [t.to_dict() for t in Transcription.query.filter_by(meeting_id=meeting_id)
                    .order_by(Transcription.start_time).all()]
        outline = minutes_outline.build_outline(segments)

    stored_outline = {'version': 1, 'chapters': [
        {'start': ch['start'], 'end': ch['end'], 'title': ch['title'],
         'bullets': [{'text': '模型改写要点：中方持续推进高水平对外开放。',
                      'time': ch['start'], 'time_text': '00:00'}]}
        for ch in outline['chapters']]}
    db_path = os.path.join(_TMP, 'test.db')

    def fake_extract(segments_arg, use_model=True):
        # 模拟抽取期间改写线程提交了 minutes_outline（另一条 SQLite 连接）
        con = sqlite3.connect(db_path)
        try:
            con.execute('UPDATE meeting SET minutes_outline=? WHERE id=?',
                        (json.dumps(stored_outline, ensure_ascii=False), meeting_id))
            con.commit()
        finally:
            con.close()
        return {'decisions': [],
                'actions': [{'task': '测试行动项：周五前提交材料。', 'owner': '', 'deadline': '',
                             'speaker': 'SPEAKER_00', 'time': 1.0, 'evidence': '原文'}],
                'dropped': 0, 'chunks': 1, 'invalid_chunks': 0}

    original_extract = minutes_extractor.extract_structured_items
    minutes_extractor.extract_structured_items = fake_extract
    try:
        result = minutes_extractor.run_extraction(meeting_id)
        record('抽取已运行并替换了规则版', bool(result) and result.get('changed') is True)
        with app.app_context():
            db.session.expire_all()
            m = Meeting.query.get(meeting_id)
            path = os.path.join(m.documents_dir or '', '会议纪要.md')
        text = open(path, encoding='utf-8').read() if path and os.path.exists(path) else ''
        record('抽取后文档含模型改写要点（未被冲回抽取版）',
               '模型改写要点：中方持续推进高水平对外开放。' in text)
        record('抽取后的文档不含旧的抽取版要点', '欢迎出席今天的新闻发布会' not in text)
        record('抽取的行动项已写入文档', '测试行动项' in text)
    finally:
        minutes_extractor.extract_structured_items = original_extract


def test_negation_guard():
    print('\n[7] 极性（否定词）核对：不得把原文的意思说反')
    from modules import outline_rewriter as ow

    # 真实重跑 116 场「体制与成员」时模型给的要点与定位到的原文摘录
    real_text = '中国维护贸易体制是权宜之举，而非长期选择。'
    real_span = '化。中国来说，维护贸易体制从来是权宜之计，而是长期的再选择'
    record('实测：原文无否定词、模型说成“而非”——判为冲突', ow._negation_conflict(real_text, real_span))
    record('对照：双方都有否定词不冲突',
           not ow._negation_conflict('中方不寻求新的特殊和差别待遇。', '中方不寻求新的特殊和差别待遇'))
    record('对照：原文有否定、改写成肯定——判为冲突',
           ow._negation_conflict('中方寻求新的特殊和差别待遇。', '中方不寻求新的特殊和差别待遇'))
    record('对照：双方都没有否定词不冲突',
           not ow._negation_conflict('关税总水平降至百分之七点三。', '关税总水平降至百分之七点三'))

    # 集成：伪 verify 放行两条，_accept_points 应把极性冲突的那条丢掉
    items = [{'text': '原文句子。', 'start': 1.0}]

    def fake_verify(points, source):
        return ([{'text': p['text'], 'evidence': p['evidence']} for p in points], [])

    out = ow._accept_points([
        {'text': real_text, 'evidence': real_span},
        {'text': '中国出口经营权管理实现了从审批制到备案登记的转变。',
         'evidence': '中国外贸经营权管理历经审批制，备案登记'},
    ], '源', items, fake_verify)
    record('极性冲突的条目被丢弃', len(out) == 1 and '而非' not in out[0]['text'])
    record('正常条目保留', bool(out) and out[0]['text'].startswith('中国出口经营权管理'))


def main():
    print('=' * 68)
    print('长会议纪要分章要点模型改写测试')
    print('=' * 68)
    for func in (test_clean_point_and_meta, test_apply_rewritten_points, test_parse_and_prompt,
                 test_rewrite_guard, test_writer_uses_rewritten, test_background_refinement,
                 test_negation_guard, test_refinement_uses_latest_summary,
                 test_extraction_refresh_keeps_rewritten_outline):
        try:
            func()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            record(func.__name__, False, f'异常: {exc}')
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print('\n' + '=' * 68)
    print(f'结果: {passed}/{len(RESULTS)} 通过')
    print('=' * 68)
    return 0 if passed == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
