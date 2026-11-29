"""各栏（步骤栏、图层框、看图区、右侧面板、进度框、图层/参数）都能拖动分隔条调整大小，
关掉软件再打开时保持上次的尺寸。
用法：xvfb-run python tests/resizable_panels_gui.py [截图目录]"""
import os, sys, tempfile, time, faulthandler; faulthandler.enable()
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
# 用临时的 QSettings，不碰真实设置
_conf = tempfile.mkdtemp()
os.environ["XDG_CONFIG_HOME"] = _conf
import numpy as np
import tifffile
from napari.qt import get_qapp
from qtpy.QtCore import QSettings
from qtpy.QtWidgets import QSplitter
from cfos.gui.i18n import install_chinese
from cfos.gui.main_window import MainWindow
from cfos.core.project import Project
from test_clear_results import _project, _populate

QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, _conf)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, _conf)
out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
app = get_qapp(); install_chinese(app)
tmp = tempfile.mkdtemp()
p = _project(tmp); p.ensure_channels([]); _populate(p)
for im in p.images:
    tifffile.imwrite(im.path, np.zeros((2, 64, 256), np.uint16))


def pump(s=0.4):
    t = time.time()
    while time.time() - t < s:
        app.processEvents(); time.sleep(0.02)


def drag(splitter, index, pos):
    """模拟拖动第 index 个分隔条到 pos（与用户拖动走同一条路径，并发出 splitterMoved）。"""
    splitter.moveSplitter(pos, index)
    pump(0.2)


def open_window():
    w = MainWindow(); w.resize(1600, 950); w.show()
    w.info = print; w.error = print
    w._load_project(Project.load(p.folder)); pump(1)
    return w


w = open_window()
assert w._layout_mode == "wide"
assert isinstance(w.view_pane, QSplitter) and w.view_pane.indexOf(w.tools_scroll) == 0
sidebar = w.tools_scroll
w.steps.setCurrentRow(2); pump()

# 步骤栏可以拖宽/拖窄（以前固定宽度）
nav0 = w.steps.width()
drag(w.split, 1, nav0 + 60)
assert w.steps.width() > nav0 + 40, (nav0, w.steps.width())
drag(w.split, 1, w.steps.minimumWidth())
assert w.steps.width() < nav0, (nav0, w.steps.width())
# 右侧面板拖宽
right0 = w.right_pane.width()
drag(w.split, 2, w.split.width() - right0 - 120)
assert w.right_pane.width() > right0 + 100, (right0, w.right_pane.width())
# 图层框拖宽（以前固定宽度）
side0 = sidebar.width()
drag(w.view_pane, 1, side0 + 90)
assert sidebar.width() > side0 + 70, (side0, sidebar.width())
side_plain = sidebar.width()
# 右栏上下（步骤面板 / 进度框）
drag(w.right_pane, 1, 300)
top_h = w.right_pane.sizes()[0]
assert abs(top_h - 300) < 5, w.right_pane.sizes()

# ④ 有参数区：默认至少 PARAMS_WIDTH；拖动后单独记住
w.steps.setCurrentRow(3); pump()
assert sidebar.params.isVisible() and sidebar.width() >= sidebar.PARAMS_WIDTH, sidebar.width()
drag(w.view_pane, 1, 460)
side_params = sidebar.width()
assert abs(side_params - 460) < 5, side_params
drag(sidebar.splitter, 1, 200)
frac = sidebar.splitter.sizes()[1] / sum(sidebar.splitter.sizes())
if out:
    out.mkdir(parents=True, exist_ok=True)
    w.grab().save(str(out / "resized.png"))
# 离开 ④ 回到无参数宽度，再回 ④ 恢复参数宽度
w.steps.setCurrentRow(2); pump()
assert abs(sidebar.width() - side_plain) < 5, (sidebar.width(), side_plain)
w.steps.setCurrentRow(3); pump()
assert abs(sidebar.width() - side_params) < 5, (sidebar.width(), side_params)
sizes_wide = w.split.sizes()
w.close(); pump()

# 重新打开：尺寸照旧
w = open_window()
sidebar = w.tools_scroll
assert all(abs(a - b) < 12 for a, b in zip(w.split.sizes(), sizes_wide)), (w.split.sizes(), sizes_wide)
assert abs(w.right_pane.sizes()[0] - top_h) < 12, (w.right_pane.sizes(), top_h)
w.steps.setCurrentRow(2); pump()
assert abs(sidebar.width() - side_plain) < 5, (sidebar.width(), side_plain)
w.steps.setCurrentRow(3); pump()
assert abs(sidebar.width() - side_params) < 5, (sidebar.width(), side_params)
got = sidebar.splitter.sizes()[1] / sum(sidebar.splitter.sizes())
assert abs(got - frac) < 0.05, (got, frac)
# 窄窗口模式切换后再回到宽窗口仍然正常
w.resize(1100, 900); pump()
assert w._layout_mode == "compact"
w.resize(1600, 950); pump()
assert w._layout_mode == "wide" and w.steps.isVisible()
if out:
    w.grab().save(str(out / "reopened.png"))
w.close()
print("Resizable panels passed")
