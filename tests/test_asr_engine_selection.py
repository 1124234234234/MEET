# -*- coding: utf-8 -*-
"""
转写引擎选择（modules/model_registry.funasr_model_paths）测试。

默认只使用标准 paraformer-large；SeACo 目录即使存在也不选（按用户决定
2026-12-25 回退）。常错专有名词由 config/asr_corrections.json 词表纠正。

    python tests/test_asr_engine_selection.py
"""
import os
import sys
import tempfile

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


def _with_fake(available):
    """用假的 find_local_model 检查 funasr_model_paths 的选择逻辑。"""
    from modules import model_registry

    original = model_registry.find_local_model
    calls = []

    def fake(*keywords, root=None, exclude=None):
        calls.append((keywords[0] if keywords else '', tuple(exclude or ())))
        return available.get(keywords[0] if keywords else '')

    model_registry.find_local_model = fake
    try:
        paths = model_registry.funasr_model_paths()
    finally:
        model_registry.find_local_model = original
    return paths, calls


def _touch_model(directory):
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, 'model.pt'), 'wb') as fh:
        fh.write(b'x')


def main():
    print('=== 转写引擎选择（默认 paraformer-large）')

    paths, calls = _with_fake({'paraformer': 'models/funasr/paraformer',
                               'seaco': 'models/funasr/seaco',
                               'vad': 'models/funasr/vad', 'punc': 'models/funasr/punc'})
    record('默认选 paraformer（不因 SeACo 存在而改选）',
           paths.get('asr') == 'models/funasr/paraformer', str(paths))
    record('只查 paraformer，从不查询 seaco',
           [c[0] for c in calls] == ['paraformer', 'vad', 'punc'], str(calls))
    record('查询 paraformer 时带上 exclude seaco',
           any('seaco' in c[1] for c in calls if c[0] == 'paraformer'), str(calls))
    record('VAD / 标点路径不受影响',
           paths.get('vad') == 'models/funasr/vad' and paths.get('punc') == 'models/funasr/punc')

    paths, calls = _with_fake({'seaco': 'models/funasr/seaco'})
    record('只有 SeACo、没有标准 paraformer 时不选 SeACo', paths.get('asr') is None, str(paths))

    paths, calls = _with_fake({})
    record('都没有时 asr 为 None（由引擎可用性兜底）', paths.get('asr') is None, str(paths))

    # find_local_model 的 exclude 参数：SeACo 目录名含 paraformer，排序又在前，
    # 不排除就会被选中。
    from modules import model_registry
    with tempfile.TemporaryDirectory() as tmp:
        _touch_model(os.path.join(tmp, 'a--speech_seaco_paraformer_large'))
        _touch_model(os.path.join(tmp, 'b--speech_paraformer-large'))
        none_excluded = model_registry.find_local_model('paraformer', root=tmp)
        excluded = model_registry.find_local_model('paraformer', root=tmp, exclude=('seaco',))
        record('无 exclude 时 SeACo 会被当作 paraformer 命中（说明必须排除）',
               'a--speech_seaco' in (none_excluded or ''), str(none_excluded))
        record('exclude=seaco 时跳过 SeACo 目录', 'b--speech_paraformer' in (excluded or ''), str(excluded))
        vad_only = model_registry.find_local_model('vad', root=tmp)
        record('exclude 不影响其它关键字的查找', vad_only is None, str(vad_only))

    # 真实目录检查（本机同时存在 SeACo 与标准 paraformer）
    names = os.listdir(model_registry.FUNASR_DIR) if os.path.isdir(model_registry.FUNASR_DIR) else []
    has_seaco = any('seaco' in n for n in names)
    has_paraformer = any('paraformer' in n and 'seaco' not in n for n in names)
    if has_paraformer:
        real = model_registry.funasr_model_paths()
        asr = real.get('asr') or ''
        record('真实目录：选中标准 paraformer-large', 'seaco' not in asr and 'paraformer' in asr, asr)
        if has_seaco:
            record('真实目录：SeACo 目录存在仍不选它', 'seaco' not in asr, asr)
        else:
            print('  [SKIP] models/funasr 下没有 SeACo 目录')
    else:
        print('  [SKIP] models/funasr 下没有标准 paraformer-large 目录')

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f'\n测试结果：{passed}/{len(RESULTS)} 通过')
    return 0 if passed == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
