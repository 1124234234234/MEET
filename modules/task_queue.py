# -*- coding: utf-8 -*-
"""整场分析任务的并发控制与排队（先进先出）。

所有重任务都走同一个进程内队列：
  * 上传音频后的整场分析（app._process_meeting_async）
  * 失败/中断后用户点「重新分析」
  * 实时录音停止后的「整段重识别 + 说话人分离 + 评分」

设计目标：
  * 同时最多运行 ``ANALYSIS_MAX_CONCURRENT`` 场（默认 1），其余按提交先后排队，
    避免多人同时上传（或录音结束撞上上传分析）把 CPU / 内存挤爆；
  * 排队位置可查询，位置变化时通过 ``on_wait`` 回调通知调用方（进度接口据此
    显示「排队中，前方还有 N 场，轮到后自动开始」）；
  * 无论任务抛异常还是正常结束，都会释放名额并继续下一场；队列空后工作线程
    自动退出，不会常驻空转；
  * 同一 key（上传/重新分析 = ('meeting', id)，实时收尾 = ('realtime', sid)）
    同一时间只允许一个任务，重复提交会被拒绝。

本模块只依赖标准库，不访问数据库，可独立单测。
"""
import collections
import threading
import time
import traceback


class AnalysisQueue:
    """进程内 FIFO 并发队列。线程安全。"""

    def __init__(self, max_concurrent=1):
        self._cond = threading.Condition(threading.RLock())
        self._pending = collections.deque()
        self._running = {}          # key -> {'label', 'started_at'}
        self._workers = 0           # 当前存活的工作线程数
        self._max_concurrent = max(1, int(max_concurrent or 1))
        self._seq = 0

    # ------------------------------------------------------------------ 配置
    @property
    def max_concurrent(self):
        with self._cond:
            return self._max_concurrent

    def configure(self, max_concurrent):
        """调整并发上限；调大时立即唤醒空闲槽位开始排队任务。"""
        new_value = max(1, int(max_concurrent or 1))
        with self._cond:
            if new_value == self._max_concurrent:
                return
            self._max_concurrent = new_value
            if self._workers < self._max_concurrent and self._pending:
                self._ensure_workers_locked()
            self._notify_locked()

    # ------------------------------------------------------------------ 提交
    def submit(self, key, func, label=None, on_wait=None, on_start=None):
        """把任务放到队尾并立即返回排队信息；任务由后台线程执行。

        参数
        ----
        key : 任务唯一标识（hashable），同一时间只允许一个同 key 任务。
        func : 无参可调用对象，在队列工作线程中执行。
        label : 日志/诊断用名称。
        on_wait : ``on_wait(ahead, position, running)`` 排队位置变化回调
                  （ahead = 前方还有多少场，含正在运行的场次）。
        on_start : ``on_start()`` 任务真正开始执行前回调（用于把进度从
                  「排队中」切回正常阶段）。

        返回 ``{'key', 'state': 'queued'|'running', 'position', 'ahead',
        'queued', 'running', 'max_concurrent'}``。
        重复 key 返回 ``state='duplicate'``（不抛异常，方便路由层返回 409）。
        """
        with self._cond:
            if self._key_active_locked(key):
                return {
                    'key': key, 'state': 'duplicate', 'position': 0, 'ahead': 0,
                    'queued': False, 'running': False,
                    'max_concurrent': self._max_concurrent,
                }
            self._seq += 1
            job = {
                'key': key,
                'func': func,
                'label': label or str(key),
                'on_wait': on_wait,
                'on_start': on_start,
                'seq': self._seq,
                'submitted_at': time.time(),
            }
            self._pending.append(job)
            self._ensure_workers_locked()
            self._notify_locked()
            return self._state_locked(key)

    def submit_and_wait(self, key, func, label=None, on_wait=None, on_start=None,
                        timeout=None):
        """提交任务并阻塞到执行结束（供已有线程调用，比如实时收尾的 _worker）。

        返回 ``func`` 的返回值；``func`` 抛出的异常会在等待线程里重新抛出。
        """
        done = threading.Event()
        holder = {}

        def _run():
            try:
                holder['result'] = func()
            except BaseException as exc:  # noqa: BLE001 - 原样转交给等待方
                holder['error'] = exc
            finally:
                done.set()

        info = self.submit(key, _run, label=label, on_wait=on_wait, on_start=on_start)
        if info['state'] == 'duplicate':
            raise RuntimeError(f'分析任务已在队列中: {key}')
        if not done.wait(timeout):
            raise TimeoutError(f'等待分析任务超时: {key}')
        if 'error' in holder:
            raise holder['error']
        return holder.get('result')

    # ------------------------------------------------------------------ 查询
    def state(self, key):
        """返回某任务当前排队状态；没有该任务时 state='unknown'。"""
        with self._cond:
            return self._state_locked(key)

    position = state

    def cancel(self, key):
        """把仍在排队的任务移出队列；已开始或不存在返回 False。"""
        with self._cond:
            for job in list(self._pending):
                if job['key'] == key:
                    self._pending.remove(job)
                    self._notify_locked()
                    return True
            return False

    def snapshot(self):
        """队列快照（健康检查 / 测试 / 诊断用）。"""
        with self._cond:
            return {
                'max_concurrent': self._max_concurrent,
                'workers': self._workers,
                'running': [
                    {'key': key, 'label': info['label'],
                     'started_at': info['started_at'],
                     'elapsed': round(time.time() - info['started_at'], 2)}
                    for key, info in self._running.items()
                ],
                'pending': [
                    {'key': job['key'], 'label': job['label'],
                     'position': index + 1,
                     'ahead': len(self._running) + index}
                    for index, job in enumerate(self._pending)
                ],
            }

    def wait_until_idle(self, timeout=None):
        """阻塞直到队列里既没有运行中也没有待处理任务（测试/CLI 用）。"""
        deadline = None if timeout is None else time.time() + timeout
        with self._cond:
            while self._pending or self._running:
                remaining = None if deadline is None else deadline - time.time()
                if remaining is not None and remaining <= 0:
                    return False
                self._cond.wait(timeout=remaining if remaining is not None else 0.5)
            return True

    def running_keys(self):
        with self._cond:
            return list(self._running.keys())

    def pending_keys(self):
        with self._cond:
            return [job['key'] for job in self._pending]

    # ------------------------------------------------------------------ 内部
    def _key_active_locked(self, key):
        if key in self._running:
            return True
        return any(job['key'] == key for job in self._pending)

    def _state_locked(self, key):
        base = {'key': key, 'max_concurrent': self._max_concurrent}
        if key in self._running:
            base.update(state='running', position=0, ahead=0,
                        queued=False, running=True, started_at=self._running[key]['started_at'])
            return base
        for index, job in enumerate(self._pending):
            if job['key'] != key:
                continue
            base.update(
                state='queued',
                position=index + 1,
                ahead=len(self._running) + index,
                queued=True,
                running=False,
                submitted_at=job['submitted_at'],
            )
            return base
        base.update(state='unknown', position=0, ahead=0, queued=False, running=False)
        return base

    def _ensure_workers_locked(self):
        while self._workers < self._max_concurrent and self._pending:
            self._workers += 1
            thread = threading.Thread(
                target=self._worker_loop,
                name='analysis-queue-worker',
                daemon=True,
            )
            thread.start()

    def _worker_loop(self):
        while True:
            with self._cond:
                while self._pending and len(self._running) >= self._max_concurrent:
                    self._cond.wait()
                if not self._pending:
                    self._workers -= 1
                    self._cond.notify_all()
                    return
                job = self._pending.popleft()
                self._running[job['key']] = {
                    'label': job['label'],
                    'started_at': time.time(),
                }
                self._cond.notify_all()
                self._notify_locked()

            on_start = job.get('on_start')
            if on_start is not None:
                try:
                    on_start()
                except Exception as exc:  # 回调失败不影响任务本身
                    print(f'[分析队列] 任务 {job["label"]} 的 on_start 回调异常: {exc}')
            try:
                job['func']()
            except Exception as exc:  # noqa: BLE001 - 单场失败不能卡死队列
                traceback.print_exc()
                print(f'[分析队列] 任务 {job["label"]} 执行异常: {exc}')
            finally:
                with self._cond:
                    self._running.pop(job['key'], None)
                    self._cond.notify_all()
                    self._notify_locked()

    def _notify_locked(self):
        """排队位置可能变化：逐个回调通知仍在排队的任务。

        回调只做内存字典/结果条目更新且都包了 try/except，直接在锁内调用是安全的。
        """
        running = len(self._running)
        for index, job in enumerate(self._pending):
            callback = job.get('on_wait')
            if callback is None:
                continue
            try:
                callback(running + index, index + 1, running)
            except Exception as exc:
                print(f'[分析队列] 任务 {job["label"]} 的 on_wait 回调异常: {exc}')


# 全局单例：进程内所有整场分析共用。并发数由 app 启动时按 Config 配置。
analysis_queue = AnalysisQueue(max_concurrent=1)
