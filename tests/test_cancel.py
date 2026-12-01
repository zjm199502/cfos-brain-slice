"""取消任务要马上生效（core/cancel.py）：elastix 每一步检查取消、NiftyReg 子进程直接结束、
配准线程池不再等正在算的脑片、中途取消不留下改了一半的配准。"""
import subprocess
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from cfos.core import cancel


class ScopeTest(unittest.TestCase):
    def test_check_uses_the_thread_scope_and_bind_carries_it_to_other_threads(self):
        flag = threading.Event()
        cancel.check()                      # 没有登记时不会抛出
        with cancel.scope(flag.is_set):
            cancel.check()
            flag.set()
            self.assertRaises(InterruptedError, cancel.check)
            seen = []
            job = cancel.bind(lambda: seen.append(cancel.cancelled()))
        t = threading.Thread(target=job); t.start(); t.join()
        self.assertEqual(seen, [True])
        self.assertIsNone(cancel.current())     # 离开 with 后恢复

    def test_as_completed_returns_at_once_while_a_job_still_runs(self):
        from concurrent.futures import ThreadPoolExecutor
        flag = threading.Event()
        release = threading.Event()
        pool = ThreadPoolExecutor(1)
        try:
            fut = pool.submit(release.wait, 10)
            threading.Timer(0.2, flag.set).start()
            t0 = time.monotonic()
            with self.assertRaises(InterruptedError):
                list(cancel.as_completed([fut], flag.is_set))
            self.assertLess(time.monotonic() - t0, 0.6)
        finally:
            release.set()
            pool.shutdown()

    def test_run_process_kills_the_child_when_cancelled(self):
        flag = threading.Event()
        threading.Timer(0.2, flag.set).start()
        t0 = time.monotonic()
        with self.assertRaises(InterruptedError):
            cancel.run_process([sys.executable, "-c", "import time; time.sleep(30)"], flag.is_set,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.assertLess(time.monotonic() - t0, 2.0)

    def test_run_process_returns_code_and_stderr(self):
        code, err = cancel.run_process([sys.executable, "-c", "import sys; sys.stderr.write('bad'); sys.exit(3)"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        self.assertEqual((code, err), (3, b"bad"))


class RefitTest(unittest.TestCase):
    def test_interrupted_refit_leaves_the_registration_unchanged(self):
        from cfos.core import registration as R
        reg = R.Registration(plane=[1.0] * 9, ap_auto=2.0, metrics={"a": 1})
        before = reg.to_dict()

        def half_done(reg, *args):
            reg.ap_auto = 9.0
            reg.metrics = {"half": True}
            raise InterruptedError
        with mock.patch.object(R, "_refit_outline", half_done):
            with self.assertRaises(InterruptedError):
                R.refit_outline(reg, np.zeros((4, 4)), np.zeros((4, 4), bool), "/nonexistent", 10.0)
        self.assertEqual(reg.to_dict(), before)

    def test_elastix_stops_before_starting_when_cancelled(self):
        try:
            import itk  # noqa: F401
        except ImportError:
            self.skipTest("itk-elastix 未安装")
        from cfos.core import registration as R
        a = np.zeros((64, 64), np.float32); a[16:48, 16:48] = 1
        with cancel.scope(lambda: True):
            with self.assertRaises(InterruptedError):
                R._elastix(a, a)

    def test_autoreg_returns_right_after_cancel_without_waiting_for_running_fits(self):
        """模拟一步要算 3 秒、中途不能打断的 elastix：取消后应在 0.5 秒内返回。"""
        from cfos.core import autoreg, deep_refine, registration as R, series
        flag = threading.Event()
        finished = []

        def slow_refit(reg, *args, **kwargs):
            time.sleep(3)              # 一步 elastix（不检查取消）
            cancel.check()
            finished.append(reg)

        sections = [SimpleNamespace(name=f"S{i}", enabled=True) for i in range(3)]
        image = SimpleNamespace(key="img", source_id="sid", sections=sections)
        project = SimpleNamespace(registration_atlas="CCFv3", results_dir="/nonexistent")
        slide = SimpleNamespace(pixel_size_um=1.0, close=lambda: None)
        thumb = (np.zeros((8, 8), np.uint8), np.ones((8, 8), bool), 1.0)
        with mock.patch.object(R, "section_thumbnail", lambda *a: thumb), \
                mock.patch.object(autoreg, "fit_section", lambda *a, **k: R.Registration()), \
                mock.patch.object(series, "position_series", lambda p, new: {"bounds": {}, "notes": {}}), \
                mock.patch.object(R, "_itk", lambda: None), \
                mock.patch.object(deep_refine, "nissl_volume", lambda: None), \
                mock.patch.object(R, "refit_outline", slow_refit), \
                mock.patch.dict("os.environ", {"CFOS_REFIT_WORKERS": "1"}):
            threading.Timer(0.3, flag.set).start()
            t0 = time.monotonic()
            with self.assertRaises(InterruptedError):
                autoreg.run(project, [image], 0, nonlinear=True, cancelled=flag.is_set,
                            slides={"sid": slide})
            self.assertLess(time.monotonic() - t0, 0.8)
            time.sleep(3.2)
        self.assertEqual(finished, [])      # 被丢下的那张在下一步检查时停下，没有写结果


if __name__ == "__main__":
    unittest.main()
