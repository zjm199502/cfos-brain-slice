"""取消任务：让“取消”尽快生效。

后台任务（gui/worker.Task）在线程里运行时，会把自己的“是否已取消”登记为当前线程的取消检查（scope）。
elastix、NiftyReg 等耗时计算在每一步开始和结束时调用 check()：已取消就抛出 InterruptedError，
不必把取消函数层层传进每个计算函数。线程池里的子线程用 bind() 继承调用者的取消检查。

as_completed() 在等待线程池时每 0.1 秒看一次是否已取消：取消后马上返回，不等还在算的那一步
（它们会在下一个 check() 处自己停下，结果直接丢弃，不写进项目）。"""
from __future__ import annotations

import contextlib
import subprocess
import threading
import time
from concurrent.futures import FIRST_COMPLETED, wait

_LOCAL = threading.local()
POLL_S = 0.1


def current():
    """当前线程登记的取消检查（没有时为 None）。"""
    return getattr(_LOCAL, "checker", None)


def cancelled() -> bool:
    fn = current()
    return bool(fn is not None and fn())


def check():
    if cancelled():
        raise InterruptedError("任务已取消")


@contextlib.contextmanager
def scope(*checkers):
    """在 with 块里把 checkers（任一为真即视为已取消）加到当前线程的取消检查上。"""
    fns = [f for f in (current(), *checkers) if f is not None]
    previous = current()
    _LOCAL.checker = (lambda: any(f() for f in fns)) if fns else None
    try:
        yield
    finally:
        _LOCAL.checker = previous


def bind(fn, *checkers):
    """包装 fn，使它在另一个线程里运行时也用调用者当前的取消检查（再加上 checkers）。"""
    outer = [f for f in (current(), *checkers) if f is not None]

    def run(*args, **kwargs):
        with scope(*outer):
            return fn(*args, **kwargs)
    return run


def as_completed(futures, is_cancelled=None):
    """同 concurrent.futures.as_completed，但已取消时立即抛出 InterruptedError，不等仍在运行的任务。"""
    pending = set(futures)
    while pending:
        if (is_cancelled is not None and is_cancelled()) or cancelled():
            raise InterruptedError("任务已取消")
        done, pending = wait(pending, timeout=POLL_S, return_when=FIRST_COMPLETED)
        yield from done


def run_process(command, is_cancelled=None, **kwargs):
    """subprocess.run(command, **kwargs) 的可取消版本：已取消时结束子进程并抛出 InterruptedError。
    返回 (returncode, stderr bytes)；stderr 需要设为 subprocess.PIPE 才有内容。"""
    proc = subprocess.Popen(command, **kwargs)
    errors = []
    reader = None
    if proc.stderr is not None:
        reader = threading.Thread(target=lambda: errors.append(proc.stderr.read()), daemon=True)
        reader.start()
    try:
        while True:
            try:
                code = proc.wait(timeout=POLL_S)
                break
            except subprocess.TimeoutExpired:
                if (is_cancelled is not None and is_cancelled()) or cancelled():
                    raise InterruptedError("任务已取消")
    except BaseException:
        kill(proc)
        raise
    if reader is not None:
        reader.join(5)
    return code, (errors[0] if errors else b"")


def kill(proc, grace_s=0.0):
    """结束子进程（先等 grace_s 秒让它自己退出）。"""
    if proc.poll() is not None:
        return
    if grace_s > 0:
        deadline = time.monotonic() + grace_s
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        if proc.poll() is not None:
            return
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
