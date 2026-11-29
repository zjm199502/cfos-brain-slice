"""识别结果 v3 格式（npz + JSON，不用 pickle）：往返一致、旧 pickle 结果能读并自动转换。"""
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cfos.core import result_store as RS
from cfos.core.contours import pack
from cfos.core.project import ImageEntry, Project
from cfos.core.sections import Section


def cells(n=5):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "x": rng.random(n) * 100, "y": rng.random(n) * 100,
        "channel": np.arange(n) % 2, "section": ["S01", "S01", "S02", "S02", "S02"][:n],
        "note": ["a", None, "b", "c", None][:n],
        "area": rng.random(n).astype(np.float32), "positive": [True, False, True, True, False][:n],
        "combo": ["DAPI+Green", np.nan, "DAPI", np.nan, "DAPI"][:n],
        "merged_id": np.arange(n, dtype=np.int64),
    })
    df.insert(2, "contour", [np.asarray([[0, 0], [1, 0], [1, k + 1]], np.float32) for k in range(n)])
    df.attrs.update({"channel_models": {0: "nuclei", 1: "cyto3"}, "dark_tiles": [(0, 1.5, 2.0, 16, 16)],
                     "processed_sections": ["S01", "S02"], "inference_settings": "sig",
                     "section_models": {"S01": {0: "nuclei"}}, "z_mode": None, "result_outlines": {}})
    return df


def same(a, b, order=True):
    if order:
        assert list(a.columns) == list(b.columns), (list(a.columns), list(b.columns))
    else:   # 旧格式读入时轮廓列在最后
        assert sorted(a.columns) == sorted(b.columns), (list(a.columns), list(b.columns))
    for c in a.columns:
        if c == "contour":
            for u, v in zip(a[c], b[c]):
                np.testing.assert_array_equal(u, v)
                assert v.dtype == np.float32
        else:
            pd.testing.assert_series_equal(a[c].reset_index(drop=True), b[c].reset_index(drop=True),
                                           check_dtype=False, check_names=False)
    assert a.attrs == b.attrs, (a.attrs, b.attrs)


class ResultStoreTest(unittest.TestCase):
    def test_roundtrip_types(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.v3.npz"
            df = cells()
            RS.save(p, df, {"bbox0": (1, 2, 3, 4), "signature": "abc", "outline": None})
            back, extra = RS.load(p)
            same(df, back)
            self.assertEqual(back.attrs["channel_models"][0], "nuclei")   # 整数键原样还原
            self.assertEqual(extra["bbox0"], (1, 2, 3, 4))
            self.assertEqual(RS.load_extra(p)["signature"], "abc")
            light, _ = RS.load(p, with_contours=False)
            self.assertNotIn("contour", light.columns)
            # 文件里没有任何需要 pickle 的东西
            with np.load(p, allow_pickle=False) as z:
                for k in z.files:
                    z[k]

    def test_empty_and_none(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "e.v3.npz"
            empty = cells().iloc[:0].copy()
            RS.save(p, empty)
            back, _ = RS.load(p)
            self.assertEqual(len(back), 0)
            self.assertEqual(list(back.columns), list(empty.columns))
            RS.save(p, None, {"k": 1})
            self.assertEqual(RS.load(p), (None, {"k": 1}))

    def test_legacy_cells_are_read_and_converted(self):
        with tempfile.TemporaryDirectory() as d:
            project = Project(Path(d))
            im = ImageEntry(str(Path(d) / "01.tif"), sections=[Section(1, (0, 0, 10, 10), [], "S01")])
            df = cells()
            with open(project._v2_cells_path(im), "wb") as f:
                pickle.dump(pack(df), f)
            self.assertTrue(project.has_cells(im))
            back = project.load_cells(im)
            same(df, back, order=False)
            self.assertTrue(project.cells_path(im).exists())
            self.assertFalse(project._v2_cells_path(im).exists())
            same(df, project.load_cells(im), order=False)
            # 很旧的 .pkl（轮廓是列表）
            project.cells_path(im).unlink()
            old = df.copy(); old["contour"] = [c.tolist() for c in old["contour"]]
            old.to_pickle(project._old_cells_path(im))
            same(df, project.load_cells(im), order=False)
            self.assertTrue(project.cells_path(im).exists())

    def test_parts_new_and_legacy(self):
        with tempfile.TemporaryDirectory() as d:
            project = Project(Path(d))
            sec = Section(1, (0, 0, 10, 10), [], "S01")
            im = ImageEntry(str(Path(d) / "01.tif"), sections=[sec])
            df = cells()
            project.save_part(im, sec, "sig1", df)
            self.assertTrue(project.part_path(im, "S01").name.endswith(".v3.npz"))
            same(df, project.load_part(im, sec, "sig1"))
            self.assertIsNone(project.load_part(im, sec, "other"))
            project.part_path(im, "S01").unlink()
            with open(project._v2_part_path(im, "S01"), "wb") as f:
                pickle.dump({"signature": "sig1", "outline": None, "bbox0": (0, 0, 10, 10), **pack(df)}, f)
            same(df, project.load_part(im, sec, "sig1"), order=False)
            self.assertTrue(project.part_path(im, "S01").exists())
            self.assertFalse(project._v2_part_path(im, "S01").exists())


if __name__ == "__main__":
    unittest.main()
