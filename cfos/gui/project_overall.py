"""在后台线程统计项目总进度，结果送回界面上的任务进度框。界面线程只提交任务，不读文件。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from qtpy.QtCore import QObject, Signal

from ..core import project_progress as pp


class OverallTracker(QObject):
    ready = Signal(object, int)

    def __init__(self, monitor, parent=None):
        super().__init__(parent)
        self.monitor = monitor
        # 只有一个工作线程：任务开始时的统计一定先于结束时的统计完成
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="project-progress")
        self.generation = 0
        self.before = None
        self.ready.connect(self._show)

    def _show(self, overall, generation):
        if generation == self.generation:
            self.monitor.set_project_overall(overall)

    def _submit(self, fn, *args):
        generation = self.generation

        def job():
            try:
                result = fn(*args)
            except Exception:  # noqa: BLE001
                from ..core.log import log
                log.exception("无法统计项目总进度")
                return None
            if result is not None:
                self.ready.emit(result, generation)
            return result
        return self.pool.submit(job)

    def refresh(self, project):
        if project is not None:
            self._submit(pp.overall, project)

    def clear(self):
        self.generation += 1
        self.before = None
        self.monitor.set_project_overall(None)

    def task_started(self, project):
        self.before = None if project is None else self.pool.submit(self._safe_snapshot, project)

    @staticmethod
    def _safe_snapshot(project):
        try:
            return pp.snapshot(project)
        except Exception:  # noqa: BLE001
            from ..core.log import log
            log.exception("无法统计项目总进度")
            return None

    def task_finished(self, project, label, seconds):
        before, self.before = self.before, None
        if project is None:
            return
        shown = self.monitor.project_overall
        if shown is not None:          # 先把这次用时加上，后台统计完再更新其余数字
            shown.elapsed += max(0.0, seconds)

        def finish():
            start = before.result() if before is not None else None
            after = pp.snapshot(project)
            pp.record_task(project, label, seconds, pp.delta(start, after))
            return pp.overall(project, after)
        self._submit(finish)

    def shutdown(self):
        self.generation += 1
        self.pool.shutdown(wait=False, cancel_futures=True)
