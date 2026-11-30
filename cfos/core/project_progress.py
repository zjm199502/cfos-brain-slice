"""整个项目的分析进度、累计用时和预计剩余用时。

进度按每张脑片要做的计算步骤算：拆分（按图片）、细胞识别、共标（两个及以上通道时）、配准。
累计用时来自每次后台任务的实际用时，记在 results/workflow.sqlite 的 timing 表里，换电脑、重开软件都还在。
预计剩余 = 每一步还没做的数量 × 这个项目里这一步实际测到的平均用时。
"""
from __future__ import annotations

import logging
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field

KINDS = ("split", "detect", "coloc", "register")
NAMES = {"split": "拆分", "detect": "识别", "coloc": "共标", "register": "配准"}
# 每个单位大约要多少秒：只用来在还没测到实际用时前给进度条加权，
# 以及把一次同时做了几步的任务（例如批量识别+配准）的用时按比例分给各步。
DEFAULT_SECONDS = {"split": 20.0, "detect": 120.0, "coloc": 5.0, "register": 30.0}


@dataclass
class Snapshot:
    done: dict = field(default_factory=dict)    # kind -> 已完成数量
    total: dict = field(default_factory=dict)   # kind -> 总数量（未拆分的图片按平均脑片数估计）

    def remaining(self, kind):
        return max(0, self.total.get(kind, 0) - self.done.get(kind, 0))


@dataclass
class Overall:
    snapshot: Snapshot
    elapsed: float = 0.0                         # 项目累计分析用时（秒），不含正在运行的任务
    rates: dict = field(default_factory=dict)    # kind -> 每单位实际秒数

    def fraction(self) -> float:
        work = done = 0.0
        for k in KINDS:
            w = self.rates.get(k) or DEFAULT_SECONDS[k]
            work += w * self.snapshot.total.get(k, 0)
            done += w * min(self.snapshot.done.get(k, 0), self.snapshot.total.get(k, 0))
        return done / work if work else 0.0

    def remaining_seconds(self):
        """返回 (预计剩余秒数或 None, 还没测到用时的步骤名列表)。"""
        total, unknown = 0.0, []
        for k in KINDS:
            left = self.snapshot.remaining(k)
            if not left:
                continue
            rate = self.rates.get(k)
            if rate is None:
                unknown.append(NAMES[k])
            else:
                total += left * rate
        return (None if unknown else total), unknown

    def counts_text(self) -> str:
        parts = []
        for k in KINDS:
            if k in self.snapshot.total:
                parts.append(f"{NAMES[k]} {min(self.snapshot.done.get(k, 0), self.snapshot.total[k])}/{self.snapshot.total[k]}")
        return " · ".join(parts)


def snapshot(project) -> Snapshot:
    """统计项目当前进度。只读小型索引文件，不加载细胞轮廓；可以在后台线程调用。"""
    from .atlas_choice import has_registration
    from .workflow_status import _has_raw_result, current_cell_summary

    images = list(project.images)
    split = [im for im in images if im.sections]
    enabled = [(im, s) for im in split for s in list(im.sections) if s.enabled]
    per_image = len(enabled) / len(split) if split else 0.0
    estimated = round(per_image * (len(images) - len(split)))
    total = len(enabled) + estimated
    try:
        coloc_on = len(project.used_channels()) >= 2
    except Exception:  # noqa: BLE001
        coloc_on = len(project.channel_names) >= 2

    detect = coloc = register = 0
    for im in split:
        try:
            summary = current_cell_summary(project, im)
        except Exception:  # noqa: BLE001
            logging.getLogger("cfos").exception("无法读取 %s 的细胞进度", im.key)
            summary = None
        processed, detected, colocated = summary or (set(), set(), set())
        for s in list(im.sections):
            if not s.enabled:
                continue
            if s.name in processed:
                detect += 1
                if s.name in colocated or s.name not in detected:
                    coloc += 1
            elif summary is not None and _has_raw_result(project, im, s):
                detect += 1
            if has_registration(s.registration):
                register += 1

    snap = Snapshot(done={"split": len(split), "detect": detect, "register": register},
                    total={"split": len(images), "detect": total, "register": total})
    if coloc_on:
        snap.done["coloc"], snap.total["coloc"] = coloc, total
    return snap


def _db(project):
    db = sqlite3.connect(project.results_dir / "workflow.sqlite", timeout=5)
    db.execute("""CREATE TABLE IF NOT EXISTS timing (
               finished REAL, label TEXT, seconds REAL,
               split INTEGER, detect INTEGER, coloc INTEGER, register INTEGER)""")
    return db


def delta(before: Snapshot | None, after: Snapshot) -> dict:
    if before is None:
        return {k: 0 for k in KINDS}
    return {k: max(0, after.done.get(k, 0) - before.done.get(k, 0)) for k in KINDS}


def record_task(project, label: str, seconds: float, done: dict) -> None:
    """记录一次后台任务的实际用时，以及它让每一步多完成了多少。"""
    if seconds <= 0:
        return
    try:
        with closing(_db(project)) as db, db:
            db.execute("INSERT INTO timing VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (time.time(), label, float(seconds), *(int(done.get(k, 0)) for k in KINDS)))
    except (OSError, sqlite3.Error):
        logging.getLogger("cfos").exception("无法记录任务用时")


def rates_from_rows(rows) -> dict:
    """每步每单位的实际秒数。一次任务同时推进了几步时，按默认权重把用时分给各步。"""
    spent = {k: 0.0 for k in KINDS}
    units = {k: 0 for k in KINDS}
    for seconds, *counts in rows:
        counts = dict(zip(KINDS, (int(c or 0) for c in counts)))
        weight = sum(DEFAULT_SECONDS[k] * counts[k] for k in KINDS)
        if weight <= 0:
            continue
        for k in KINDS:
            if counts[k]:
                spent[k] += seconds * DEFAULT_SECONDS[k] * counts[k] / weight
                units[k] += counts[k]
    return {k: spent[k] / units[k] for k in KINDS if units[k]}


def overall(project, snap: Snapshot | None = None) -> Overall:
    snap = snap if snap is not None else snapshot(project)
    elapsed, rows = 0.0, []
    path = project.folder / "results" / "workflow.sqlite"
    if path.is_file():
        try:
            with closing(_db(project)) as db:
                rows = db.execute("SELECT seconds, split, detect, coloc, register FROM timing").fetchall()
        except sqlite3.Error:
            logging.getLogger("cfos").exception("无法读取任务用时")
    elapsed = sum(r[0] for r in rows)
    return Overall(snap, elapsed, rates_from_rows(rows))


def duration_text(seconds: float) -> str:
    seconds = int(max(0, seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, sec = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{sec:02d}" if hours else f"{minutes:02d}:{sec:02d}"
