"""⑥ 配准复查界面测试：配准可信度、“下一张需要检查的”跨图片跳转、“已检查”后出队，
换脑片时脑区轮廓在后台计算（先显示图像，算好再贴上）并预先算好相邻脑片。
不需要真实图片和图谱：合成 DAPI 图 + 合成 25 µm 图谱，配准直接写入（不跑 giRAff / elastix）。
用法：QT_QPA_PLATFORM=offscreen python tests/run.py tests/registration_review_gui_smoke.py <输出目录>"""
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfos.core import atlas as A  # noqa: E402

D, V, M = A.SHAPE_ASR
ap, dv, ml = np.ogrid[:D, :V, :M]
brain = ((ap - 264) / 250.) ** 2 + ((dv - 160) / 140.) ** 2 + ((ml - 228) / 200.) ** 2 < 1
annotation = brain.astype(np.uint16)
for c in (150, 306):
    annotation[(((dv - 110) / 22.) ** 2 + ((ml - c) / 34.) ** 2 < 1) & brain] = 2
hemispheres = np.where(brain, np.where(ml < 228, 1, 2), 0).astype(np.uint8) * np.ones((D, 1, 1), np.uint8)
reference = (annotation * 90).astype(np.uint8)
structures = pd.DataFrame({"id": [997, 1080], "acronym": ["root", "DG"], "name": ["root", "Dentate gyrus"],
                           "name_zh": ["脑", "齿状回"], "index": [1, 2]})
FAKE = A.Atlas(annotation, reference, hemispheres, structures)
A._load_atlas = lambda name: FAKE
A.load_atlas = lambda name=None: FAKE

from napari.qt import get_qapp  # noqa: E402
from cfos.core import registration as R  # noqa: E402
from cfos.core.project import Project  # noqa: E402
from cfos.core.regions import _thumb_geometry, thumb_shape  # noqa: E402
from cfos.gui.i18n import install_chinese  # noqa: E402
from cfos.gui.main_window import MainWindow  # noqa: E402

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
proj = out / "proj"; shutil.rmtree(proj, ignore_errors=True)

# 每张图两块组织（左右各一个椭圆），共两张图 = 4 张脑片
H0, W0 = 640, 1900
yy, xx = np.mgrid[:H0, :W0]
rng = np.random.default_rng(0)
files = []
for k in range(2):
    tissue = np.zeros((H0, W0), bool)
    for cx in (470, 1430):
        tissue |= ((yy - 320) / 280.) ** 2 + ((xx - cx) / 400.) ** 2 < 1
    dapi = np.where(tissue, 900, 30).astype(np.float32)
    dapi = (dapi + rng.normal(0, 40, dapi.shape)).clip(0, 4095).astype(np.uint16)
    tif = out / f"synthetic{k}.tif"
    tifffile.imwrite(tif, np.stack([dapi, dapi // 2]), photometric="minisblack", resolution=(2500, 2500),
                     resolutionunit="CENTIMETER", metadata={"axes": "CYX"})
    files.append(str(tif))

app = get_qapp(); install_chinese(app)
w = MainWindow(); w.resize(1500, 950); w.show()
w.info = lambda t: print("INFO:", t, flush=True)
w.error = lambda t: (_ for _ in ()).throw(AssertionError(t))


def pump(sec=.5):
    t = time.time()
    while time.time() - t < sec:
        app.processEvents(); time.sleep(.02)


def wait_task():
    while w.task is not None and w.task.isRunning():
        pump(.2)
    pump(.5)


def wait_contours(timeout=20):
    t = time.time()
    while w._reg_waiting is not None and time.time() - t < timeout:
        pump(.1)
    assert w._reg_waiting is None, "后台轮廓没有算完"
    pump(.3)


p = Project(folder=proj); p.save(); w._load_project(p)
w.add_images_programmatic(files); pump(1)
w.steps.setCurrentRow(1); w.auto_sections(True); wait_task()
assert all(len(im.sections) == 2 for im in p.images), [len(im.sections) for im in p.images]

# 配准直接写入。可信度：img0/S1 好；img0/S2 带 ⚠；img1/S1 外轮廓重合度低；img1/S2 好。
plan = {(0, 0): dict(nmi=.50, dice=.97, warn=[]),
        (0, 1): dict(nmi=.50, dice=.97, warn=["联合定位挪动了前后位置"]),
        (1, 0): dict(nmi=.49, dice=.80, warn=[]),
        (1, 1): dict(nmi=.51, dice=.97, warn=[])}
w.image_combo.setCurrentIndex(0); pump(.5)
for (i, j), cfg in plan.items():
    im = p.images[i]
    if w.image is not im:
        w.image_combo.setCurrentIndex(i); pump(.5)
    s = im.sections[j]
    ds_, (H, W), _ = _thumb_geometry(w.slide, s)
    assert thumb_shape(w.slide, s) == (ds_, (H, W)), (thumb_shape(w.slide, s), ds_, H, W)
    reg = R.Registration(plane=[0., 264., 319., 456., 0., 0., 0., 0., -320.], status="已配准", method="giRAff",
                         bbox0=list(s.bbox0), initialization={"score": cfg["nmi"]},
                         metrics={"after": {"dice": cfg["dice"]}, "deep": {"accepted": True}},
                         warnings=cfg["warn"])
    reg.warp_file = reg.base_warp_file = R.save_warp(p.results_dir, np.zeros((2, H, W), np.float32))
    reg.nonlinear = True
    s.registration = reg.to_dict()
p.save()

w.image_combo.setCurrentIndex(0); pump(.5)
w.steps.setCurrentRow(5); pump(1)
wait_contours()
assert "脑区轮廓" in w.viewer.layers and w.viewer.layers["脑区轮廓"].visible
assert w._reg_lab is not None
assert "配准可信度 100/100" in w.reg_status.text(), w.reg_status.text()
assert "还有 2 张" in w.reg_next_btn.text(), w.reg_next_btn.text()

# 相邻脑片（S2）已在后台预先算好：切过去时不用再等
t0 = time.time()
while len(w._reg_contours.results) < 2 and time.time() - t0 < 20:
    pump(.1)
assert len(w._reg_contours.results) >= 2, "相邻脑片没有预先计算"
w.reg_sec_combo.setCurrentIndex(1); pump(.2)
assert w._reg_waiting is None, "预先算好的脑片不应再等后台"
assert w.viewer.layers["脑区轮廓"].visible
w.grab().save(str(out / "reg_review_s2.png"))

# “下一张需要检查的”：最低分是 img0/S2（⚠ 扣 30）还是 img1/S1（重合度 0.80 扣 30）——同分按项目顺序
w.reg_sec_combo.setCurrentIndex(0); pump(.3); wait_contours()
w._reg_next_to_check(); pump(.3); wait_contours()
assert (w.image.key, w._reg_current()[0].name) == (p.images[0].key, p.images[0].sections[1].name)
assert w.reg_ok_btn.isVisible()
w._reg_mark_checked(); pump(.3)
assert "还有 1 张" in w.reg_next_btn.text(), w.reg_next_btn.text()

# 跨图片跳到 img1/S1
w._reg_next_to_check(); pump(.5); wait_contours()
assert w.image is p.images[1], w.image.key
s, reg = w._reg_current()
assert s.name == p.images[1].sections[0].name
assert "外轮廓重合度低" in w.reg_status.text(), w.reg_status.text()
assert w.reg_ok_btn.isVisible() and "#c05a00" in w.reg_status.styleSheet()
w.grab().save(str(out / "reg_review_low.png"))
w._reg_mark_checked(); pump(.3)
assert "没有了" in w.reg_next_btn.text(), w.reg_next_btn.text()
assert "已检查" in w.reg_status.text()

# 配准总览：4 张小图，点一张跳过去；第二次打开用缓存
from qtpy.QtWidgets import QToolButton  # noqa: E402
w._reg_overview(); wait_task()
dlg = w._reg_overview_dialog
pump(.5)
buttons = dlg.findChildren(QToolButton)
assert len(buttons) == 4, len(buttons)
assert len(list((p.results_dir / "reg_overview").glob("*.png"))) == 4
dlg.grab().save(str(out / "reg_overview.png"))
target = next(b for b in buttons if b.text().startswith(p.images[0].display_name) and "S02" in b.text())
assert "已检查" in target.text(), target.text()
target.click(); pump(.5); wait_contours()
assert w.image is p.images[0] and w._reg_current()[0].name == "S02"
cache = sorted(f.stat().st_mtime_ns for f in (p.results_dir / "reg_overview").glob("*.png"))
w._reg_overview(); wait_task(); pump(.3)
assert sorted(f.stat().st_mtime_ns for f in (p.results_dir / "reg_overview").glob("*.png")) == cache
w._reg_overview_dialog.close()

# 复查标记存进项目，重新打开后还在
w.project.wait_saved() if hasattr(w.project, "wait_saved") else None
p.save(); p.wait_saved()
q = Project.load(proj)
from cfos.core.reg_confidence import project_confidence, review_queue  # noqa: E402
assert review_queue(project_confidence(q, include_quality=False)) == []
w.close()
print("registration review GUI smoke OK")
