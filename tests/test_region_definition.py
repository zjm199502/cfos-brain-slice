"""脑区定义（包含哪些下级）与脑区选择窗口：深层脑区（CA1 这一级及更深）的勾选框必须点得到。"""
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cfos.core import region_define as D  # noqa: E402

CA1 = 382


def test_ca1_definition_lists_its_layers():
    d = D.definition(CA1)
    kids = {d["rows"][i].acronym for i, _ in d["descendants"]}
    assert kids == {"CA1slm", "CA1so", "CA1sp", "CA1sr"}
    assert d["path"][-3:] == ["HPF", "HIP", "CA"]
    assert "CA1sp" in D.describe_text(CA1)


def test_atlas_views_show_region():
    views = D.atlas_views(CA1)
    assert views and all(img.ndim == 3 and img.shape[2] == 3 for _, img in views)
    assert all(-5 < ap < 0 for ap, _ in views)          # 海马在 Bregma 后方


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qtw = pytest.importorskip("qtpy.QtWidgets")
    pytest.importorskip("napari")
    return qtw.QApplication.instance() or qtw.QApplication([])


def _expand_to(dialog, rid):
    it = dialog._by_id[rid]
    p = it.parent()
    while p is not None:
        p.setExpanded(True)
        p = p.parent()
    dialog.tree.scrollToItem(it)
    return it


def test_deep_regions_can_be_checked(qapp):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QStyle, QStyleOptionViewItem
    from cfos.core import region_sets as RS
    from cfos.gui.region_scope import RegionPreviewDialog
    d = RegionPreviewDialog(RS.CUSTOM)
    d.show()
    deepest = int(RS.info().sort_values("depth").iloc[-1]["id"])
    for rid in (CA1, 407, deepest):                       # CA1、CA1sp、图谱里最深的结构
        it = _expand_to(d, rid)
        qapp.processEvents()
        opt = QStyleOptionViewItem()
        opt.rect = d.tree.visualRect(d.tree.indexFromItem(it, 0))
        opt.features |= QStyleOptionViewItem.HasCheckIndicator
        box = d.tree.style().subElementRect(QStyle.SE_ItemViewItemCheckIndicator, opt, d.tree)
        assert box.right() < d.tree.columnWidth(0), it.text(0)
    # 点中文名一列也能勾选 / 取消
    it = _expand_to(d, CA1)
    qapp.processEvents()
    rect = d.tree.visualRect(d.tree.indexFromItem(it, 1))
    QTest.mouseClick(d.tree.viewport(), Qt.LeftButton, Qt.NoModifier, rect.center())
    assert CA1 in d.selected_ids()
    QTest.mouseClick(d.tree.viewport(), Qt.LeftButton, Qt.NoModifier, rect.center())
    assert CA1 not in d.selected_ids()
    # 右侧定义面板
    d.tree.setCurrentItem(it)
    assert "CA1sp" in d.info.text.text()
    d.info.show_btn.setChecked(True)
    t = time.time()
    while time.time() - t < 15 and d.info.views.pixmap().isNull():
        qapp.processEvents(); time.sleep(0.05)
    assert not d.info.views.pixmap().isNull()
    d.reject()
