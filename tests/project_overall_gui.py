"""任务进度框最上面显示项目总进度、项目总用时和预计剩余项目总用时；用时在重开项目后还在。
用法：xvfb-run python tests/run.py tests/project_overall_gui.py [截图目录]"""
import os, sys, tempfile, time, faulthandler; faulthandler.enable()
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
_conf = tempfile.mkdtemp()
os.environ["XDG_CONFIG_HOME"] = _conf
import numpy as np
import tifffile
from napari.qt import get_qapp
from qtpy.QtCore import QSettings
from cfos.gui.i18n import install_chinese
from cfos.gui.main_window import MainWindow
from cfos.core.project import Project
from cfos.core import project_progress as pp
from test_clear_results import _project, _populate

QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, _conf)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, _conf)
out = Path(sys.argv[1]) if len(sys.argv) > 1 else None
app = get_qapp(); install_chinese(app)
tmp = tempfile.mkdtemp()
p = _project(tmp); p.ensure_channels([]); _populate(p)
for im in p.images:
    tifffile.imwrite(im.path, np.zeros((2, 64, 256), np.uint16))
for im in p.images:                # 留几张没配准的脑片
    for s in im.sections[1:]:
        s.registration = {}
p.save()


def pump(s=0.4):
    t = time.time()
    while time.time() - t < s:
        app.processEvents(); time.sleep(0.02)


def wait(cond, s=10):
    t = time.time()
    while not cond() and time.time() - t < s:
        pump(0.05)
    assert cond()


w = MainWindow(); w.resize(1600, 950); w.show()
w.info = print; w.error = print
w._load_project(Project.load(p.folder)); pump(1)
m = w.monitor
wait(lambda: m.project_overall is not None and m.project_line.isVisible())
print("打开项目：", m.project_bar.text(), "|", m.project_line.text())
assert "项目总用时 00:00" in m.project_line.text(), m.project_line.text()
assert "预计剩余 估算中（配准还没有实测用时）" in m.project_line.text(), m.project_line.text()
assert m.project_bar.value() < 1000

# 一个让配准多完成一张的后台任务：用时被记下，配准有了实测速度
target = next(s for im in w.project.images for s in im.sections if s.enabled and not s.registration)


def fake_registration(task):
    for i in range(5):
        task.report(i, 5, "正在配准…")
        time.sleep(0.3)
    target.registration = {"plane": [0, 0, 0]}
    return None


w.run_task(fake_registration, lambda res: None, label="测试配准")
pump(0.8)
assert "项目总用时" in m.project_line.text()
running_text = m.project_line.text()
wait(lambda: not w.task.isRunning())
pump(0.3)
wait(lambda: m.project_overall is not None and m.project_overall.elapsed >= 1.4)
print("任务完成：", m.project_bar.text(), "|", m.project_line.text())
assert m.project_overall.rates.get("register"), m.project_overall.rates
assert "预计剩余 约" in m.project_line.text(), m.project_line.text()
if out:
    out.mkdir(parents=True, exist_ok=True)
    w.grab().save(str(out / "项目总进度.png"))
    m.grab().save(str(out / "项目总进度_进度框.png"))

# 关掉再打开：累计用时还在
w._release_project(); pump(0.3)
assert not m.project_line.isVisible()
w._load_project(Project.load(p.folder)); pump(0.5)
wait(lambda: m.project_overall is not None and m.project_overall.elapsed >= 1.4)
assert pp.overall(w.project).elapsed >= 1.4
w.close(); pump(0.3)
print("项目总进度测试通过")
