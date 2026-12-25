# -*- coding: utf-8 -*-
"""
转写引擎选择（modules/model_registry.funasr_model_paths）测试。

    python tests/test_asr_engine_selection.py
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


def _with_fake(available):
    """用假的 find_local_model 检查 funasr_model_paths 的选择逻辑。"""
    from modules import model_registry

    original = model_registry.find_local_model
    calls = []

    def fake(*keywords, root=None):
        calls.append(keywords[0] if keywords else '')
        return available.get(keywords[0] if keywords else '')

    model_registry.find_local_model = fake
    try:
        paths = model_registry.funasr_model_paths()
    finally:
        model_registry.find_local_model = original
    return paths, calls


def main():
    print('=== 转写引擎选择')

    paths, calls = _with_fake({'seaco': 'models/funasr/seaco',
                               'paraformer': 'models/funasr/paraformer',
                               'vad': 'models/funasr/vad', 'punc': 'models/funasr/punc'})
    record('同时存在时优先 SeACo', paths.get('asr') == 'models/funasr/seaco', str(paths))
    record('优先命中后不再回退找 paraformer', 'paraformer' not in calls, str(calls))
    record('VAD / 标点路径不受影响',
           paths.get('vad') == 'models/funasr/vad' and paths.get('punc') == 'models/funasr/punc')

    paths, calls = _with_fake({'paraformer': 'models/funasr/paraformer',
                               'vad': 'models/funasr/vad', 'punc': 'models/funasr/punc'})
    record('没有 SeACo 时回退 paraformer', paths.get('asr') == 'models/funasr/paraformer', str(paths))
    record('回退时依次尝试 seaco → paraformer', calls[:2] == ['seaco', 'paraformer'], str(calls))

    paths, calls = _with_fake({})
    record('都没有时 asr 为 None（由引擎可用性兜底）', paths.get('asr') is None, str(paths))

    # 真实目录检查（可选，不因缺少模型而失败）
    from modules import model_registry
    names = os.listdir(model_registry.FUNASR_DIR) if os.path.isdir(model_registry.FUNASR_DIR) else []
    if any('seaco' in n for n in names):
        real = model_registry.funasr_model_paths()
        record('真实目录存在 SeACo 时选中它', 'seaco' in (real.get('asr') or ''), str(real.get('asr')))
    else:
        print('  [SKIP] models/funasr 下没有 SeACo 目录（仍回退 paraformer）')

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f'\n测试结果：{passed}/{len(RESULTS)} 通过')
    return 0 if passed == len(RESULTS) else 1


if __name__ == '__main__':
    sys.exit(main())
