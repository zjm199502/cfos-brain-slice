"""组间统计只用 t 检验（两组）或单因素方差分析（三组及以上），不报告倍数变化和校正 P 值。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfos.core import stats as S  # noqa: E402

REGIONS = [("CA1", "Field CA1", 8), ("BLA", "Basolateral amygdalar nucleus", 7), ("PVT", "Paraventricular nucleus of the thalamus", 7)]


def _region_sec(groups, n_animals=4, seed=0):
    rng = np.random.default_rng(seed)
    rows, samples = [], {}
    for gi, g in enumerate(groups):
        for k in range(n_animals):
            image = f"{g}{k}"
            samples[f"{image}/S1"] = {"animal": f"{g}-M{k}", "group": g}
            for acr, name, depth in REGIONS:
                for hemi in ("左右合计", "左", "右"):
                    rows.append({"图片": image, "脑片": "S1", "脑区缩写": acr, "脑区名称": name, "层级": depth,
                                 "半脑": hemi, "面积 (mm²)": 0.5,
                                 "Red+": int(rng.integers(40, 60) + 25 * gi * (acr == "CA1"))})
    return pd.DataFrame(rows), samples


def _forbidden(columns):
    text = " ".join(map(str, columns))
    return [w for w in ("倍数", "log2", "q 值", "FDR", "校正") if w in text]


def test_two_groups_use_t_test():
    sec, samples = _region_sec(["对照", "电击"])
    animal = S.per_animal(sec, samples)
    gsum, comp = S.compare_groups(animal, S.StatsParams(metric="Red+ 密度 (个/mm²)", control="对照"))
    assert not _forbidden(comp.columns) and not _forbidden(gsum.columns)
    assert set(comp["检验"]) == {S.test_name(2)}
    assert "t 值" in comp.columns and len(comp) == len(REGIONS)
    ca1 = comp[comp["脑区缩写"] == "CA1"].iloc[0]
    a = animal[(animal["半脑"] == "左右合计") & (animal["脑区缩写"] == "CA1")]
    want = st.ttest_ind(a.loc[a["组别"] == "电击", "Red+ 密度 (个/mm²)"],
                        a.loc[a["组别"] == "对照", "Red+ 密度 (个/mm²)"], equal_var=False).pvalue
    assert ca1["p 值"] == pytest.approx(want)
    assert ca1["显著"] == ("是" if want < 0.05 else "")


def test_three_groups_use_one_way_anova():
    sec, samples = _region_sec(["A", "B", "C"])
    animal = S.per_animal(sec, samples)
    gsum, comp = S.compare_groups(animal, S.StatsParams(metric="Red+ 密度 (个/mm²)", control="B"))
    assert not _forbidden(comp.columns)
    assert set(comp["检验"]) == {S.test_name(3)}
    assert "F 值" in comp.columns and "比较组" not in comp.columns
    assert len(comp) == len(REGIONS)            # 每个脑区一行，不再做两两比较
    assert list(c for c in comp.columns if c.endswith(" 平均")) == ["B 平均", "A 平均", "C 平均"]
    a = animal[(animal["半脑"] == "左右合计") & (animal["脑区缩写"] == "CA1")]
    vals = [a.loc[a["组别"] == g, "Red+ 密度 (个/mm²)"].to_numpy() for g in ("B", "A", "C")]
    want = st.f_oneway(*vals, equal_var=False).pvalue
    assert comp.loc[comp["脑区缩写"] == "CA1", "p 值"].iloc[0] == pytest.approx(want)


def test_old_project_test_setting_is_ignored():
    sec, samples = _region_sec(["对照", "电击"])
    animal = S.per_animal(sec, samples)
    _, comp = S.compare_groups(animal, S.StatsParams(metric="Red+ 密度 (个/mm²)", test="mannwhitney"))
    assert set(comp["检验"]) == {S.test_name(2)}


def test_run_group_stats_outputs(tmp_path):
    from cfos.core.project import Project
    sec, samples = _region_sec(["对照", "电击", "药物"])
    p = Project(folder=tmp_path / "proj")
    p.channel_names = ["DAPI", "Red"]
    p.samples = samples
    out, summary, figs = S.run_group_stats(p, tmp_path / "out", S.StatsParams(metric="Red+ 密度 (个/mm²)",
                                                                               control="对照"), region_sec=sec)
    book = pd.read_excel(out / "组间统计.xlsx", sheet_name=None)
    assert "多组总体检验" not in book
    for name, table in book.items():
        assert not _forbidden(table.columns), name
    method = " ".join(book["统计方法"]["内容"].astype(str))
    assert "单因素方差分析" in method and "未做多重比较校正" in method
    assert not list(out.glob("火山图*"))
    assert "单因素方差分析" in summary and all(Path(f).exists() for f in figs)
