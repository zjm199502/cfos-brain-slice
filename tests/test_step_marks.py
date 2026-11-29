"""左侧步骤打勾：扫描磁盘的检查有缓存，文件夹内容变了才重新扫描。"""
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from cfos.gui.teaching import TeachingMixin


class Host(TeachingMixin):
    def __init__(self, project):
        self.project = project


class StepMarksTest(unittest.TestCase):
    def test_cache_and_invalidation(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "results").mkdir()
            calls = []
            project = SimpleNamespace(folder=folder, images=[SimpleNamespace(key="a", sections=[], changed_outlines={})])
            project.has_cells = lambda im: calls.append(im.key) or (folder / "results" / "a.v3.npz").exists()
            h = Host(project)
            self.assertFalse(h._step_done(3))
            self.assertFalse(h._step_done(4))
            self.assertEqual(len(calls), 1)            # 第二次用缓存
            self.assertFalse(h._step_done(7))
            time.sleep(0.01)
            (folder / "results" / "a.v3.npz").write_bytes(b"x")
            os.utime(folder / "results", None)
            self.assertTrue(h._step_done(3))
            self.assertEqual(len(calls), 2)
            (folder / "out.xlsx").write_bytes(b"x")
            os.utime(folder, None)
            self.assertTrue(h._step_done(7))


if __name__ == "__main__":
    unittest.main()
