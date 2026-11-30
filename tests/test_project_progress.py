"""项目总进度、累计用时和预计剩余用时。"""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from cfos.core import project_progress as pp


def section(name, registered=False, enabled=True):
    return SimpleNamespace(name=name, enabled=enabled, bbox0=(0, 0, 1, 1),
                           registration={"plane": [1]} if registered else {})


class FakeProject(SimpleNamespace):
    @property
    def results_dir(self):
        d = self.folder / "results"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def used_channels(self):
        return list(range(len(self.channel_names)))


class ProjectProgressTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        a = SimpleNamespace(key="a", changed_outlines={},
                            sections=[section("s1", True), section("s2"), section("off", enabled=False)])
        b = SimpleNamespace(key="b", changed_outlines={}, sections=[])
        self.project = FakeProject(folder=Path(self.tmp.name), images=[a, b], channel_names=["DAPI", "Green"])
        summaries = {"a": ({"s1"}, {"s1"}, {"s1"})}
        patcher = mock.patch("cfos.core.workflow_status.current_cell_summary",
                             side_effect=lambda project, im: summaries.get(im.key, (set(), set(), set())))
        patcher.start()
        self.addCleanup(patcher.stop)
        raw = mock.patch("cfos.core.workflow_status._has_raw_result", return_value=False)
        raw.start()
        self.addCleanup(raw.stop)

    def test_snapshot_counts_enabled_sections_and_estimates_unsplit_images(self):
        snap = pp.snapshot(self.project)
        self.assertEqual(snap.total, {"split": 2, "detect": 4, "register": 4, "coloc": 4})
        self.assertEqual(snap.done, {"split": 1, "detect": 1, "register": 1, "coloc": 1})

    def test_single_channel_project_has_no_coloc_step(self):
        self.project.channel_names = ["Green"]
        self.assertNotIn("coloc", pp.snapshot(self.project).total)

    def test_recorded_tasks_give_elapsed_and_remaining_time(self):
        before = pp.snapshot(self.project)
        ov = pp.overall(self.project, before)
        self.assertEqual(ov.elapsed, 0)
        remaining, unknown = ov.remaining_seconds()
        self.assertIsNone(remaining)
        self.assertIn("识别", unknown)

        after = pp.Snapshot(done={"split": 2, "detect": 3, "register": 1, "coloc": 3}, total=before.total)
        pp.record_task(self.project, "识别", 200.0, pp.delta(before, after))
        pp.record_task(self.project, "配准", 30.0, {"register": 3})
        pp.record_task(self.project, "导出", 10.0, {})
        ov = pp.overall(self.project, after)
        self.assertAlmostEqual(ov.elapsed, 240.0)
        self.assertAlmostEqual(ov.rates["register"], 10.0)
        remaining, unknown = ov.remaining_seconds()
        self.assertEqual(unknown, [])
        expected = 1 * ov.rates["detect"] + 3 * 10.0 + 1 * ov.rates["coloc"]
        self.assertAlmostEqual(remaining, expected)
        self.assertGreater(ov.fraction(), 0.5)
        self.assertLess(ov.fraction(), 1.0)
        self.assertIn("配准 1/4", ov.counts_text())

    def test_mixed_task_time_is_split_between_steps(self):
        rates = pp.rates_from_rows([(150.0, 0, 1, 0, 1)])
        self.assertAlmostEqual(rates["detect"] + rates["register"], 150.0)
        self.assertGreater(rates["detect"], rates["register"])

    def test_duration_text(self):
        self.assertEqual(pp.duration_text(65), "01:05")
        self.assertEqual(pp.duration_text(3 * 3600 + 61), "3:01:01")


if __name__ == "__main__":
    unittest.main()
