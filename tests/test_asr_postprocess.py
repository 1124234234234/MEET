# -*- coding: utf-8 -*-
"""
转写后纠错（modules/asr_postprocess.py）测试。

    python tests/test_asr_postprocess.py
"""
import json
import os
import sys
import tempfile

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

TMP_DIR = tempfile.mkdtemp(prefix='asr_postprocess_test_')

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


def entry(wrong, right, context=None, regex=False):
    return {'from': wrong, 'to': right, 'context': context or [], 'regex': regex, 'enabled': True}


def test_cn_numerals():
    from modules.asr_postprocess import _cn_to_int

    record('阿拉伯数字', _cn_to_int('25') == 25 and _cn_to_int('10') == 10)
    record('中文数字', _cn_to_int('五') == 5 and _cn_to_int('二十五') == 25
           and _cn_to_int('二十') == 20)
    record('百千', _cn_to_int('一百二十') == 120 and _cn_to_int('两千零五') == 2005)
    record('全角数字', _cn_to_int('２５') == 25)
    record('非法输入', _cn_to_int('abc') is None and _cn_to_int('') is None)


def test_glossary():
    from modules import asr_postprocess as ap

    log = []
    entries = [entry('中国人受', '中国人寿')]
    out = ap.correct_text('中国人受的理赔服务怎么样', log=log, entries=entries)
    record('术语替换生效', out == '中国人寿的理赔服务怎么样', out)
    record('词表修正有日志', len(log) == 1 and log[0]['source'] == 'glossary'
           and log[0]['to'] == '中国人寿')

    # 上下文约束：只有文本或标题里出现上下文词时才替换
    ctx = [entry('中国人受', '中国人寿', context=['保险', '寿险'])]
    no_ctx = ap.correct_text('中国人受的理赔服务', entries=ctx)
    record('上下文不满足不替换', no_ctx == '中国人受的理赔服务', no_ctx)
    yes_ctx = ap.correct_text('中国人受的保险理赔', entries=ctx)
    record('上下文满足替换', yes_ctx == '中国人寿的保险理赔', yes_ctx)
    title_ctx = ap.correct_text('中国人受的理赔', title='中国人寿保险发布会', entries=ctx)
    record('上下文命中标题也替换', title_ctx == '中国人寿的理赔', title_ctx)

    # 正则替换
    rx = [entry(r'反(?:清|倾)销', '反倾销', regex=True)]
    out_rx = ap.correct_text('采取反清销、反倾销措施', entries=rx)
    record('正则替换', out_rx == '采取反倾销、反倾销措施', out_rx)

    # 无效正则不崩溃、不改文本
    bad = [entry('[unclosed', 'x', regex=True)]
    record('无效正则安全跳过', ap.correct_text('原文', entries=bad) == '原文')


def test_load_glossary_file():
    from modules import asr_postprocess as ap

    path = os.path.join(TMP_DIR, 'glossary.json')
    payload = {
        'version': 1,
        'corrections': [
            {'from': '世贸组只', 'to': '世贸组织'},
            {'from': '中国人受', 'to': '中国人寿', 'context': ['保险']},
            {'from': '错的', 'to': '对的', 'enabled': False},
            {'from': '', 'to': '空'},
            'not-a-dict',
        ],
    }
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, ensure_ascii=False)

    entries = ap.load_glossary(path)
    record('词表读取与字段清洗', len(entries) == 2 and entries[0]['from'] == '世贸组只'
           and entries[1]['context'] == ['保险'])
    record('enabled=false 被忽略', all(e['from'] != '错的' for e in entries))
    record('缺失文件返回空表', ap.load_glossary(os.path.join(TMP_DIR, 'nope.json')) == [])
    record('空文本原样返回', ap.correct_text('', entries=entries) == '')

    terms = ap.hotword_terms(entries)
    record('热词提炼不混入正则/过短', terms == ['世贸组织', '中国人寿'], str(terms))

    rx_entries = [entry(r'反(?:清|倾)销', '好词', regex=True)]
    record('正则条目不进热词', ap.hotword_terms(rx_entries) == [])


def test_title_anchor():
    from modules import asr_postprocess as ap

    title = '国务院新闻办介绍中国加入世贸组织25周年新闻发布会（73分钟）'
    log = []
    out = ap.correct_text('请李成先生介绍中国加入世贸组织五周年有关情况', title=title,
                          log=log, entries=[])
    record('标题数字回填五周年', out == '请李成先生介绍中国加入世贸组织25周年有关情况', out)
    record('标题回填有日志', len(log) == 1 and log[0]['source'] == 'title_anchor'
           and '五周年' in log[0]['from'] and log[0]['to'].endswith('中国加入世贸组织25周年')
           and '五周年' not in log[0]['to'], str(log))

    out2 = ap.correct_text('中国加入世贸组织二十五周年', title=title, entries=[])
    record('中文数字二十五周年回填', out2 == '中国加入世贸组织25周年', out2)

    out3 = ap.correct_text('中国加入世贸组织已25周年', title=title, entries=[])
    record('已正确不重复改', out3 == '中国加入世贸组织已25周年', out3)

    # 不同语境里的「五周年」不能被误改
    out4 = ap.correct_text('公司成立五周年，中国加入世贸组织五周年', title=title, entries=[])
    record('其他语境的周年不动', out4 == '公司成立五周年，中国加入世贸组织25周年', out4)

    # 标题没有数字周年，正文不动
    out5 = ap.correct_text('中国加入世贸组织五周年', title='政府发布会实测', entries=[])
    record('标题无数字周年不改', out5 == '中国加入世贸组织五周年', out5)

    out6 = ap.correct_text('中国加入世贸组织五周年', title='', entries=[])
    record('无标题不改', out6 == '中国加入世贸组织五周年', out6)

    out7 = ap.correct_text('庆祝某某会议十周年', title='关于某某会议10周年的通知', entries=[])
    record('短上下文也能回填十周年', out7 == '庆祝某某会议10周年', out7)


def test_correct_segments():
    from modules import asr_postprocess as ap

    segments = [
        {'speaker': 'SPEAKER_02', 'text': '中国加入世贸组织五周年', 'start_time': 12.5,
         'end_time': 18.0, 'confidence': 0.93, 'language': 'zh'},
        {'speaker': 'SPEAKER_00', 'text': '', 'start_time': 18.0, 'end_time': 19.0},
    ]
    title = '国务院新闻办介绍中国加入世贸组织25周年新闻发布会（73分钟）'
    log = []
    out = ap.correct_segments(segments, title=title, log=log, entries=[])
    record('分句文本被纠正', out[0]['text'] == '中国加入世贸组织25周年')
    record('元数据保持不变', out[0]['speaker'] == 'SPEAKER_02'
           and out[0]['start_time'] == 12.5 and out[0]['end_time'] == 18.0
           and out[0]['confidence'] == 0.93 and out[0]['language'] == 'zh')
    record('不修改入参', segments[0]['text'] == '中国加入世贸组织五周年')
    record('空文本原样保留', out[1]['text'] == '')
    record('分句修正有日志', len(log) == 1 and log[0]['count'] == 1)
    record('空分句列表安全', ap.correct_segments(None, title=title, entries=[]) == [])
    summary = ap.summarize_log(log)
    record('日志摘要可读', '共修正 1 处' in summary and '25周年' in summary, summary)


def test_disable_switch():
    from modules import asr_postprocess as ap
    from config import Config

    old = getattr(Config, 'ASR_CORRECTIONS_ENABLED', True)
    try:
        Config.ASR_CORRECTIONS_ENABLED = False
        title = '国务院新闻办介绍中国加入世贸组织25周年新闻发布会（73分钟）'
        segs = [{'speaker': 'SPEAKER_00', 'text': '中国加入世贸组织五周年'}]
        log = []
        out = ap.correct_segments(segs, title=title, log=log, entries=[])
        record('关闭开关后不修改', out[0]['text'] == '中国加入世贸组织五周年' and not log)
    finally:
        Config.ASR_CORRECTIONS_ENABLED = old
    record('恢复开关后生效',
           ap.correct_text('中国加入世贸组织五周年', title='加入世贸组织25周年发布会')
           == '中国加入世贸组织25周年')


def test_default_config_and_hotwords():
    from modules import asr_postprocess as ap
    from modules.asr_engine import build_hotwords
    from config import Config

    record('默认词表路径存在', os.path.exists(ap.glossary_path()), ap.glossary_path())
    default_entries = ap.load_glossary()
    record('默认词表可用', isinstance(default_entries, list))

    old_path = getattr(Config, 'ASR_CORRECTIONS_FILE', None)
    try:
        path = os.path.join(TMP_DIR, 'hotword_glossary.json')
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump({'corrections': [
                {'from': '国物院', 'to': '国务院新闻办公室'},
                {'from': 'x', 'to': 'A'},
            ]}, fh, ensure_ascii=False)
        Config.ASR_CORRECTIONS_FILE = path
        words = build_hotwords([])
        record('词表正确写法并入热词', '国务院新闻办公室' in (words or []), str(words[:3] if words else words))
    finally:
        if old_path is not None:
            Config.ASR_CORRECTIONS_FILE = old_path

    # 关闭开关时 build_hotwords 仍可工作（不参与纠错）
    record('build_hotwords 原有热词仍在', '中国人寿' in (build_hotwords([]) or []))


def main():
    print('=' * 68)
    print('转写后纠错测试')
    print('=' * 68)
    for func in (test_cn_numerals, test_glossary, test_load_glossary_file, test_title_anchor,
                 test_correct_segments, test_disable_switch, test_default_config_and_hotwords):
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
