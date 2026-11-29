"""配准可信度：把自动配准过程中已经算出来的指标汇总成每张脑片一个 0–100 的分数，
让用户优先检查最可能有问题的脑片（“下一张需要检查的”）。

只读已有数据，不做任何配准或图像计算，整个项目也能瞬间算完：
- giRAff 定位分数（NMI）与同一图谱、同一批脑片中位数的差距；
- 外轮廓非线性贴合是否被退回仿射、贴合后的外轮廓重合度（Dice）；
- 深部纹理贴合是否通过（CCFv3）；
- 自动配准留下的 ⚠ 原因（连续切片联合定位挪动过、对不上切片顺序等）；
- 质量检查缓存里“阳性细胞落在白质 / 脑室”的比例（做过质量检查才有）。

用户点过“已检查”或手动调整过的脑片记为已复查（metrics["reviewed"]），不再进入待查队列；
重新配准会重写 metrics，复查标记随之消失。"""
from __future__ import annotations

import numpy as np

from .atlas_choice import has_registration

CHECK_BELOW = 80          # 低于这个分数的脑片进入“需要检查”队列
DICE_WARN, DICE_BAD = 0.90, 0.85
NMI_MAD_WARN, NMI_MAD_BAD = 2.0, 3.5   # 低于同批中位数多少个 MAD 算偏低 / 明显偏低
MISPLACED_WARN, MISPLACED_BAD = 5.0, 10.0


def _nmi(reg) -> float | None:
    v = (reg.initialization or {}).get("score")
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _outline_dice(metrics: dict) -> float | None:
    for key in ("after", "before"):
        d = (metrics.get(key) or {}).get("dice")
        if d is not None:
            try:
                return float(d)
            except (TypeError, ValueError):
                return None
    return None


def section_confidence(reg, nmi_stats=None, misplaced=None) -> dict:
    """单张脑片的可信度。nmi_stats=(中位数, MAD)；misplaced={通道名: %}。
    返回 {"score": 0–100, "reasons": [...], "reviewed": bool}。"""
    metrics = reg.metrics or {}
    score, reasons = 100.0, []

    def hit(pen, text):
        nonlocal score
        score -= pen
        reasons.append(text)

    for w in reg.warnings or []:
        hit(30, str(w))
    nmi = _nmi(reg)
    if nmi is not None and nmi_stats is not None:
        med, mad = nmi_stats
        if mad > 0:
            z = (med - nmi) / mad
            if z >= NMI_MAD_BAD:
                hit(30, "自动定位分数明显低于同批脑片")
            elif z >= NMI_MAD_WARN:
                hit(15, "自动定位分数低于同批脑片")
    d = _outline_dice(metrics)
    if d is not None:
        if d < DICE_BAD:
            hit(30, f"外轮廓重合度低（{d:.2f}）")
        elif d < DICE_WARN:
            hit(12, f"外轮廓重合度偏低（{d:.2f}）")
    deep = metrics.get("deep")
    if isinstance(deep, dict) and not deep.get("accepted", False) and reg.nonlinear:
        hit(10, "深部纹理贴合未通过，深部结构只做了外轮廓贴合")
    for name, v in (misplaced or {}).items():
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if v >= MISPLACED_BAD:
            hit(30, f"{name} 阳性细胞有 {v:.0f}% 落在白质或脑室里")
        elif v > MISPLACED_WARN:
            hit(12, f"{name} 阳性细胞有 {v:.0f}% 落在白质或脑室里")
    # 去重（⚠ 原因和指标可能说同一件事）
    reasons = list(dict.fromkeys(reasons))
    return {"score": int(max(0, round(score))), "reasons": reasons, "reviewed": bool(metrics.get("reviewed"))}


def nmi_baseline(regs) -> dict:
    """{图谱: (中位数, MAD)}；同一图谱少于 4 张时不评判（样本太少）。"""
    by_atlas: dict[str, list[float]] = {}
    for reg in regs:
        v = _nmi(reg)
        if v is not None:
            by_atlas.setdefault(reg.fit_atlas, []).append(v)
    out = {}
    for atlas, vals in by_atlas.items():
        if len(vals) >= 4:
            a = np.asarray(vals, float)
            med = float(np.median(a))
            mad = float(np.median(np.abs(a - med))) * 1.4826
            out[atlas] = (med, max(mad, 1e-4))
    return out


def project_confidence(project, images=None, include_quality=True) -> dict:
    """{(图片 key, 脑片名): 可信度 dict}，只含已配准的启用脑片。"""
    from .registration import Registration
    images = project.images if images is None else images
    entries = []
    for im in images:
        for s in im.sections:
            if s.enabled and has_registration(s.registration):
                entries.append((im, s, Registration.from_dict(s.registration)))
    base = nmi_baseline([reg for _, _, reg in entries])
    caches = {}
    out = {}
    for im, s, reg in entries:
        misplaced = None
        if include_quality:
            if im.key not in caches:
                try:
                    from .quality import load_cache
                    caches[im.key] = load_cache(project, im)
                except Exception:  # noqa: BLE001
                    from .log import log
                    log.exception("读取质量检查缓存失败：%s", im.key)
                    caches[im.key] = {}
            misplaced = (caches[im.key].get(s.name) or {}).get("misplaced")
        out[(im.key, s.name)] = section_confidence(reg, base.get(reg.fit_atlas), misplaced)
    return out


def review_queue(conf: dict, order=None) -> list:
    """需要检查的脑片，按可信度从低到高：[(图片 key, 脑片名), ...]。已复查的不列入。
    order：{(图片 key, 脑片名): 序号}，同分时按它排（即项目里的顺序）。"""
    order = order or {}
    todo = [k for k, c in conf.items() if not c["reviewed"] and c["score"] < CHECK_BELOW]
    return sorted(todo, key=lambda k: (conf[k]["score"], order.get(k, 0)))


def mark_reviewed(reg):
    reg.metrics = {**(reg.metrics or {}), "reviewed": True}
    return reg
