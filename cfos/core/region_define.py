"""脑区定义：某个脑区在软件里包含哪些下级结构，以及它在图谱冠状切面上的位置。

统计时每个细胞同时计入它所在的最细结构和全部上级（见 regions.region_summary），
所以“CA1”这一行 = 落在 CA1 本身及其所有下级（CA1slm、CA1so、CA1sp、CA1sr）里的细胞之和。

文字部分只读结构表（RS.info，已缓存），很快；图谱位置要扫一遍三维标注体积，
只在用户点“在图谱上显示”时于后台线程计算，并按 (图谱, 脑区) 缓存。
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import region_sets as RS
from .atlas_choice import STAM, current


@lru_cache(maxsize=2)
def _children(atlas):
    t = RS._info(atlas)
    kids: dict[str, list[int]] = {}
    for parent, rid in zip(t["parent"], t["id"]):
        kids.setdefault(parent, []).append(int(rid))
    rows = {int(r.id): r for r in t.itertuples(index=False)}
    return kids, rows


def definition(region_id: int) -> dict:
    """返回 {"row", "path"（从大到小的上级缩写）, "descendants"（[(id, 层次深度差), …] 先序）}。"""
    kids, rows = _children(current())
    row = rows[int(region_id)]
    path = []
    p = row.parent
    by_acr = {r.acronym: r for r in rows.values()}
    while p and p in by_acr:
        path.append(p)
        p = by_acr[p].parent
    out = []

    def walk(acr, level):
        for rid in kids.get(acr, []):
            out.append((rid, level))
            walk(rows[rid].acronym, level + 1)
    walk(row.acronym, 1)
    return {"row": row, "path": path[::-1], "descendants": out, "rows": rows}


def describe_text(region_id: int) -> str:
    """一段纯文字的定义说明（界面和导出都可用）。"""
    d = definition(region_id)
    r, rows = d["row"], d["rows"]
    label = f"{r.acronym}（{r.zh}）" if r.zh else r.acronym
    if not d["descendants"]:
        return f"{label} 是图谱里最细的一级，没有下级结构；只统计落在它本身的细胞。"
    names = "、".join(rows[i].acronym for i, lv in d["descendants"] if lv == 1)
    return (f"统计{label}时，落在它本身以及下面 {len(d['descendants'])} 个下级结构里的细胞都计入 {r.acronym}"
            f"（直接下级：{names}）。")


def index_to_ap(index: int) -> float:
    """图谱 AP 下标 → 相对 Bregma 的前后位置（mm，前为正），与 heatmap.ap_to_index 互逆。"""
    if current() == STAM:
        return 5.230 - index * 0.040
    return (527 - 332 - index) * 0.025


@lru_cache(maxsize=64)
def _extent(atlas, region_id: int):
    """每个 AP 切面上这个脑区（含全部下级）的像素数。"""
    from .atlas import load_atlas
    from .atlas_choice import use_atlas
    with use_atlas(atlas):
        at = load_atlas()
        d = definition(region_id)
        st = at.structures
        ids = {int(region_id), *(i for i, _ in d["descendants"])}
        lut = np.zeros(int(st["index"].max()) + 1, bool)
        lut[st.loc[st["id"].isin(ids), "index"].to_numpy(int)] = True
        counts = np.zeros(at.annotation.shape[0], np.int64)
        for a in range(at.annotation.shape[0]):     # 逐张切面查表，避免一次性分配整块布尔体积
            counts[a] = int(lut[at.annotation[a]].sum())
        return counts, lut


def atlas_views(region_id: int, n: int = 3, size: int = 220):
    """挑 n 个能看到该脑区的冠状切面（前段、面积最大处、后段），画成 RGB 小图。
    返回 [(ap_mm, rgb uint8 H×W×3), …]；图谱里没有标注到这个脑区时返回 []。耗时操作，请在后台线程调用。"""
    from .atlas import load_atlas, region_boundaries
    atlas = current()
    counts, lut = _extent(atlas, int(region_id))
    nz = np.flatnonzero(counts)
    if not len(nz):
        return []
    peak = int(np.argmax(counts))
    picks = [int(nz[int(len(nz) * 0.15)]), peak, int(nz[int(len(nz) * 0.85)])] if n >= 3 and len(nz) >= 6 else [peak]
    picks = sorted(set(picks))
    at = load_atlas()
    out = []
    for a in picks:
        lab = at.annotation[a]
        inside = lab > 0
        hit = lut[lab]
        rgb = np.full(lab.shape + (3,), 255, np.uint8)
        rgb[inside] = (215, 219, 224)
        rgb[hit] = (232, 72, 56)
        rgb[region_boundaries(lab) & inside & ~hit] = (160, 166, 175)
        ys, xs = np.nonzero(inside)
        if len(ys):
            rgb = rgb[max(ys.min() - 3, 0):ys.max() + 4, max(xs.min() - 3, 0):xs.max() + 4]
        step = max(1, int(np.ceil(max(rgb.shape[:2]) / size)))
        out.append((index_to_ap(a), np.ascontiguousarray(rgb[::step, ::step])))
    return out
