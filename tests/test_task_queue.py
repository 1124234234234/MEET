# -*- coding: utf-8 -*-
"""
并发分析与排队（modules/task_queue.AnalysisQueue）测试。

覆盖：
  1. 并发上限 1 时严格先进先出串行执行；
  2. 排队位置 ahead / position 正确；位置变化时 on_wait 回调被触发且 ahead 递减；
  3. 并发上限 2 时两场同时运行、第三场等待；调大上限后等待任务立即开始；
  4. 任务抛异常不会卡死队列，后续任务照常执行；
  5. 同 key 重复提交被拒绝（duplicate），结束后可再次提交；
  6. 排队中任务可取消；运行中任务不可取消；运行中任务取消不影响执行；
  7. submit_and_wait 返回结果 / 异常透传；
  8. 路由级：两人同时上传，后上传者进度接口显示「排队中，前方还有 1 场」，
     前一场结束后后一场自动开始并完成（用假的 _process_meeting_async 替代真实模型）。
  9. /api/analysis-queue 诊断接口返回队列快照。

运行：python tests/test_task_queue.py
"""
import os
import sys
import tempfile
import threading
import time
import wave

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

_TMP = tempfile.mkdtemp(prefix='task_queue_test_')
os.environ['DATABASE_URL'] = 'sqlite:///' + os.path.join(_TMP, 'test.db').replace('\\', '/')
os.environ['RECORDS_ROOT'] = os.path.join(_TMP, 'records')
os.environ.setdefault('ENABLE_TEXT_MODELS', 'false')
os.environ['ANALYSIS_MAX_CONCURRENT'] = '1'

from modules.task_queue import AnalysisQueue, analysis_queue  # noqa: E402

RESULTS = []


def record(name, passed, detail=''):
    RESULTS.append((name, bool(passed), detail))
    print(f'  [{"PASS" if passed else "FAIL"}] {name}' + (f' — {detail}' if detail else ''))
    return bool(passed)


def wait_until(predicate, timeout=5.0, step=0.01):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


# ---------------------------------------------------------------- 纯队列测试
def test_fifo_and_positions():
    print('\n[1] 并发 1：FIFO + 排队位置 + on_wait 回调')
    q = AnalysisQueue(1)
    gates = {1: threading.Event(), 2: threading.Event(), 3: threading.Event()}
    order = []
    waits = {2: [], 3: []}
    starts = []

    def make_job(n):
        def job():
            order.append(n)
            starts.append(n)
            gates[n].wait(8)
        return job

    def _on_wait_for(n):
        def cb(ahead, position, running):
            waits[n].append((ahead, position))
        return cb

    q.submit(('j', 1), make_job(1), label='job-1')
    assert wait_until(lambda: ('j', 1) in q.running_keys()), 'job1 未开始运行'
    info2 = q.submit(('j', 2), make_job(2), label='job-2', on_wait=_on_wait_for(2))
    info3 = q.submit(('j', 3), make_job(3), label='job-3', on_wait=_on_wait_for(3))
    time.sleep(0.05)

    record('第二个提交：排队 position=1、前方 1 场', info2['state'] == 'queued' and info2['position'] == 1 and info2['ahead'] == 1, str(info2))
    record('第三个提交：排队 position=2、前方 2 场', info3['state'] == 'queued' and info3['position'] == 2 and info3['ahead'] == 2, str(info3))
    record('同一时刻只有 1 个任务在运行', len(q.running_keys()) == 1 and order == [1], f'running={q.running_keys()} order={order}')

    gates[1].set()
    assert wait_until(lambda: ('j', 2) in q.running_keys()), 'job2 未接上运行'
    time.sleep(0.05)
    # job2 开始时 job3 的位置应变为 1（前方只剩 job2）
    record('前一场结束后，后一场前方场次递减（2 → 1）',
           waits[3] and waits[3][-1] == (1, 1), f'waits3={waits[3]}')
    gates[2].set()
    assert wait_until(lambda: ('j', 3) in q.running_keys()), 'job3 未接上运行'
    gates[3].set()
    idle_ok = q.wait_until_idle(5)
    time.sleep(0.02)
    record('严格按提交顺序执行 1 → 2 → 3', order == [1, 2, 3], f'order={order}')
    record('全部结束后队列为空、工作线程回收', idle_ok and not q.running_keys() and not q.pending_keys() and q._workers == 0, str(q.snapshot()))
    record('完成后状态为 unknown', q.state(('j', 1))['state'] == 'unknown')


def test_parallel_two():
    print('\n[2] 并发 2 / 动态调大上限')
    q = AnalysisQueue(2)
    gate = threading.Event()
    started = []

    def job(n):
        def run():
            started.append(n)
            gate.wait(8)
        return run

    for n in (1, 2, 3):
        q.submit(('p', n), job(n))
    record('并发上限 2：前两场同时运行', wait_until(lambda: len(q.running_keys()) == 2, 3) and set(q.running_keys()) == {('p', 1), ('p', 2)}, str(q.snapshot()))
    s3 = q.state(('p', 3))
    record('第三场等待，前方 2 场', s3['state'] == 'queued' and s3['ahead'] == 2 and s3['position'] == 1, str(s3))

    # 另建一个队列验证 configure：先 1 并发再调成 2，等待任务立即开始
    q2 = AnalysisQueue(1)
    gate2 = threading.Event()
    started2 = []

    def job2(n):
        def run():
            started2.append(n)
            gate2.wait(8)
        return run

    q2.submit(('c', 1), job2(1))
    q2.submit(('c', 2), job2(2))
    assert wait_until(lambda: ('c', 1) in q2.running_keys(), 3)
    s = q2.state(('c', 2))
    before = s['state'] == 'queued'
    q2.configure(2)
    after = wait_until(lambda: ('c', 2) in q2.running_keys(), 3)
    record('configure(2) 后排队任务立即开始', before and after and len(q2.running_keys()) == 2, str(q2.snapshot()))
    gate2.set()
    gate.set()
    record('并发 2 时三场全部完成', q2.wait_until_idle(5) and q.wait_until_idle(5) and sorted(started) == [1, 2, 3], f'started={started}')


def test_exception_and_duplicate():
    print('\n[3] 异常不卡队列 / 重复 key / on_start 回调')
    q = AnalysisQueue(1)
    events = []

    def boom():
        raise ValueError('模拟失败')

    def ok():
        events.append('ok-ran')

    q.submit(('e', 1), boom, label='boom')
    q.submit(('e', 2), ok, label='ok', on_start=lambda: events.append('ok-start'))
    idle = q.wait_until_idle(5)
    record('任务抛异常后下一场照常执行', idle and 'ok-ran' in events, f'events={events}')
    record('on_start 在任务执行前触发', events[:2] == ['ok-start', 'ok-ran'], f'events={events}')

    gate = threading.Event()
    q.submit(('d', 1), lambda: gate.wait(5))
    assert wait_until(lambda: ('d', 1) in q.running_keys(), 3)
    dup = q.submit(('d', 1), lambda: None)
    record('运行中重复 key 返回 duplicate', dup['state'] == 'duplicate' and not dup['queued'], str(dup))
    gate.set()
    q.wait_until_idle(5)
    again = q.submit(('d', 1), lambda: None)
    q.wait_until_idle(5)
    record('任务结束后同 key 可再次提交', again['state'] == 'queued', str(again))


def test_cancel_and_wait():
    print('\n[4] 取消排队任务 / submit_and_wait')
    q = AnalysisQueue(1)
    gate = threading.Event()
    q.submit(('x', 1), lambda: gate.wait(5))
    assert wait_until(lambda: ('x', 1) in q.running_keys(), 3)
    q.submit(('x', 2), lambda: None)
    time.sleep(0.03)
    record('排队中的任务可以取消', q.cancel(('x', 2)) is True and ('x', 2) not in q.pending_keys())
    record('运行中的任务不能取消', q.cancel(('x', 1)) is False)
    gate.set()
    q.wait_until_idle(5)

    q3 = AnalysisQueue(1)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault('value', q3.submit_and_wait(('w', 1), lambda: 42)))
    t.start()
    t.join(5)
    record('submit_and_wait 返回任务结果', out.get('value') == 42, str(out))

    out2 = {}

    def raises():
        raise RuntimeError('boom-wait')

    def waiter():
        try:
            q3.submit_and_wait(('w', 2), raises)
        except RuntimeError as exc:
            out2['error'] = str(exc)
        finally:
            # 异常后队列必须仍可用
            out2['next'] = q3.submit_and_wait(('w', 3), lambda: 'after-error')

    t2 = threading.Thread(target=waiter)
    t2.start()
    t2.join(5)
    record('submit_and_wait 透传异常且队列继续可用',
           out2.get('error') == 'boom-wait' and out2.get('next') == 'after-error', str(out2))

    snap = q3.snapshot()
    record('snapshot 结构含并发上限/运行/等待列表',
           set(snap.keys()) >= {'max_concurrent', 'workers', 'running', 'pending'} and snap['max_concurrent'] == 1, str(snap))


# ---------------------------------------------------------------- 路由级测试
def _make_wav(path, seconds=0.3):
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b'\x00\x00' * int(16000 * seconds))


def test_routes():
    print('\n[5] 路由级：同时上传两场，后上传者进度显示排队')
    from app import app as flask_app
    import app as app_module

    flask_app.config['UPLOAD_FOLDER'] = os.path.join(_TMP, 'uploads')
    os.makedirs(flask_app.config['UPLOAD_FOLDER'], exist_ok=True)

    analysis_queue.configure(1)
    assert analysis_queue.wait_until_idle(5), '全局队列未处于空闲状态'
    calls = []
    gate_a = threading.Event()

    def fake_process(meeting_id, audio_path, enable_diarization, enable_compliance):
        # 模拟第一场分析耗时较长；第二场使用同一个函数，会立即结束
        title_backup = None
        from models import Meeting
        with flask_app.app_context():
            meeting = Meeting.query.get(meeting_id)
            title_backup = meeting.title if meeting else None
        calls.append((meeting_id, title_backup))
        if 'A' in (title_backup or ''):
            gate_a.wait(10)
        app_module.analysis_progress[meeting_id] = {'progress': 100, 'message': '分析完成'}

    original = app_module._process_meeting_async
    app_module._process_meeting_async = fake_process
    wav_path = os.path.join(_TMP, 'sample.wav')
    _make_wav(wav_path)
    try:
        client = flask_app.test_client()

        def upload(title):
            with open(wav_path, 'rb') as fh:
                resp = client.post('/api/meetings', data={
                    'audio_file': (fh, 'sample.wav'),
                    'meeting_title': title,
                }, content_type='multipart/form-data')
            return resp.get_json()

        first = upload('队列测试A')
        record('第一场上传成功', first.get('code') == 200 and bool(first.get('meeting_id')), str(first))
        mid_a = first.get('meeting_id')
        assert wait_until(lambda: any(m == mid_a for m, _ in calls), 5), '第一场假分析未开始'

        second = upload('队列测试B')
        record('第二场上传同样立即受理（不被挡住）', second.get('code') == 200 and bool(second.get('meeting_id')), str(second))
        mid_b = second.get('meeting_id')
        record('第二场响应告知排队且前方有 1 场',
               '排队' in (second.get('message') or '') and second.get('queue', {}).get('ahead') == 1
               and '前方还有 1 场' in (second.get('message') or ''), str(second))

        prog_b = client.get(f'/api/meetings/{mid_b}/progress').get_json()['data']
        record('进度接口：排队中，前方还有 1 场，轮到后自动开始',
               prog_b.get('queued') is True and prog_b.get('queue_ahead') == 1
               and '排队中，前方还有 1 场，轮到后自动开始' in (prog_b.get('message') or ''),
               str(prog_b))

        snap = client.get('/api/analysis-queue').get_json()['data']
        record('/api/analysis-queue 显示运行中 1 场、等待中 1 场',
               len(snap.get('running') or []) == 1 and len(snap.get('pending') or []) == 1
               and snap.get('max_concurrent') == 1, str(snap))

        gate_a.set()
        record('第一场释放名额后第二场自动开始并完成',
               analysis_queue.wait_until_idle(8) and any(m == mid_b for m, _ in calls),
               f'calls={calls}')
        prog_a = client.get(f'/api/meetings/{mid_a}/progress').get_json()['data']
        prog_b2 = client.get(f'/api/meetings/{mid_b}/progress').get_json()['data']
        record('两场进度最终都到 100 且不再带排队标记',
               prog_a.get('progress') == 100 and prog_b2.get('progress') == 100
               and not prog_b2.get('queued'), f'a={prog_a} b={prog_b2}')
    finally:
        app_module._process_meeting_async = original
        gate_a.set()
        analysis_queue.wait_until_idle(8)


if __name__ == '__main__':
    try:
        test_fifo_and_positions()
        test_parallel_two()
        test_exception_and_duplicate()
        test_cancel_and_wait()
        test_routes()
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        record('测试执行未抛未捕获异常', False, str(exc))

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print(f'\n==== 队列与并发测试结果：{passed}/{total} 通过 ====')
    if passed != total:
        for name, ok, detail in RESULTS:
            if not ok:
                print(f'  FAIL: {name} {detail}')
    try:
        import shutil
        shutil.rmtree(_TMP, ignore_errors=True)
    except Exception:
        pass
    sys.exit(0 if passed == total else 1)
