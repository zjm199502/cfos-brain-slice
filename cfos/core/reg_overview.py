"""配准总览：每张已配准脑片一张小图（DAPI 缩略图 + 脑区边界），用来一眼找出配歪的脑片。

小图按“脑片框 + 配准结果”的签名缓存在 results/reg_overview/ 下，配准没变时再次打开总览不用重算。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import registration as R
from .atlas import region_boundaries
from .atlas_choice import has_registration

SIZE = 260   # 小图的最长边（像素）


def _folder(project) -> Path:
    d = project.results_dir / "reg_overview"
    d.mkdir(parents=True, exist_ok=True)
    return d


def signature(project, im, s) -> str:
    d = {"v": 1, "img": im.key, "sec": s.name, "bbox": list(s.bbox0), "reg": s.registration,
         "atlas": project.registration_atlas, "size": SIZE}
    return hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()


def cached_path(project, im, s) -> Path:
    return _folder(project) / f"{signature(project, im, s)}.png"


def render(project, im, slide, s, nuc) -> np.ndarray:
    """DAPI 灰度图上画白色脑区边界、组织外的部分压暗。返回 RGB uint8，最长边 SIZE。"""
    reg = R.Registration.from_dict(s.registration)
    img, mask, ds = R.section_thumbnail(slide, s, nuc)
    H, W = img.shape
    warp = None
    wp = R.warp_path(project.results_dir, im.key, s.name, reg)
    if reg.nonlinear and wp.is_file():
        w = np.load(wp, allow_pickle=False)
        if w.shape[1:] == (H, W):
            warp = (w[0], w[1])
    lab, _ = R.label_maps(reg, W, H, warp)
    lab = R.orient(lab, reg.orientation)
    bnd = region_boundaries(lab) & (lab > 0)
    from scipy import ndimage as ndi
    outer = ndi.binary_dilation(lab > 0) & ~(lab > 0)
    rgb = np.repeat(img[..., None], 3, axis=2).astype(np.float32) * 0.85
    rgb[bnd] = (255, 255, 255)
    rgb[outer] = (255, 210, 0)    # 图谱外轮廓用黄色，方便看和组织边缘是否重合
    step = max(1, int(np.ceil(max(H, W) / SIZE)))
    if step > 1:
        # 先把边界加粗一点再缩小，缩小后线条不会断
        thick = ndi.binary_dilation(bnd | outer, iterations=max(0, step // 2))
        rgb[thick & ~(bnd | outer)] = rgb[thick & ~(bnd | outer)] * 0.5 + 127
        rgb = rgb[::step, ::step]
    return np.ascontiguousarray(rgb.clip(0, 255).astype(np.uint8))


def previews(project, images=None, nuc=None, progress=None, cancelled=None) -> dict:
    """{(图片 key, 脑片名): PNG 路径}。有缓存的直接用，没有的打开原图计算（可在后台线程调用）。"""
    from skimage.io import imsave
    images = project.images if images is None else images
    todo = [(im, s) for im in images for s in im.sections if s.enabled and has_registration(s.registration)]
    out = {}
    by_image = {}
    for im, s in todo:
        p = cached_path(project, im, s)
        if p.is_file():
            out[(im.key, s.name)] = p
        else:
            by_image.setdefault(im.key, (im, []))[1].append(s)
    n_total = sum(len(v[1]) for v in by_image.values())
    done = 0
    for im, secs in by_image.values():
        try:
            slide = im.open_slide(z_mode=project.z_mode)
        except Exception:  # noqa: BLE001
            from .log import log
            log.exception("配准总览：无法打开 %s", im.key)
            continue
        try:
            for s in secs:
                if cancelled and cancelled():
                    raise InterruptedError
                if progress:
                    progress(done, max(n_total, 1), f"正在生成配准总览：{im.key} {s.name}")
                p = cached_path(project, im, s)
                try:
                    tmp = p.with_name(p.stem + ".tmp.png")
                    imsave(tmp, render(project, im, slide, s, nuc), check_contrast=False)
                    tmp.replace(p)
                    out[(im.key, s.name)] = p
                except (FileNotFoundError, ValueError, OSError):
                    from .log import log
                    log.exception("配准总览：%s %s 生成失败", im.key, s.name)
                done += 1
        finally:
            slide.close()
    if images is project.images:
        keep = {p.name for p in out.values()}
        for f in _folder(project).glob("*.png"):
            if f.name not in keep:   # 配准改过之后的旧小图
                f.unlink(missing_ok=True)
    return out
