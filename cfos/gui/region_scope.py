"""组间统计和 Excel 导出共用的脑区选择框与图谱树。"""
from __future__ import annotations

from .layout import fit_window
from qtpy.QtCore import QObject, Qt, QTimer, Signal
from qtpy.QtGui import QBrush, QColor, QFont, QImage, QPixmap
from qtpy.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QHBoxLayout,
                            QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QScrollArea,
                            QSplitter, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..core import region_sets as RS
from ..core.atlas_choice import CCF, current, use_atlas, structure_id
from functools import wraps


def _scope_atlas(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        project = getattr(self.window(), "project", None)
        with use_atlas(getattr(project, "registration_atlas", CCF)):
            return method(self, *args, **kwargs)
    return run


class RegionScopeBox(QWidget):
    changed = Signal()

    def __init__(self, with_layers: bool = True, parent=None):
        super().__init__(parent)
        self._region_ids = []
        self._current_mode = RS.ALL
        L = QVBoxLayout(self); L.setContentsMargins(0, 0, 0, 0)
        self.combo = QComboBox()
        for mode in (RS.ALL, RS.SUMMARY_ONLY, RS.CUSTOM):
            label = "自选脑区…" if mode == RS.CUSTOM else RS.MODE_LABEL[mode]
            self.combo.addItem(label, mode)
            self.combo.setItemData(self.combo.count() - 1, RS.MODE_HELP[mode], Qt.ToolTipRole)
        L.addWidget(self.combo)
        self.layers = QCheckBox("不列出皮层各层（layer 1、2/3、4、5、6a、6b）")
        self.layers.setToolTip("皮层每个区又分 6 层（如 MOp1、MOp2/3…）。不关心分层时勾选，表格会短很多。")
        self.layers.setVisible(with_layers); self._with_layers = with_layers
        L.addWidget(self.layers)
        self.desc = QLabel(); self.desc.setWordWrap(True)
        self.desc.setStyleSheet("color:#c9d1d9; background:#262c36; padding:6px; border-radius:5px; font-size:12px;")
        L.addWidget(self.desc)
        self.btn = QPushButton("查看会列出哪些脑区…")
        self.btn.clicked.connect(self.show_preview)
        L.addWidget(self.btn)
        self.combo.currentIndexChanged.connect(self._mode_changed)
        self.layers.toggled.connect(self._sync)
        self._sync()

    # ---- 读 / 写
    def mode(self) -> str:
        return self.combo.currentData()

    def skip_layers(self) -> bool:
        return self._with_layers and self.layers.isEnabled() and self.layers.isChecked()

    def region_ids(self) -> list[int]:
        return self._region_ids.copy()

    @_scope_atlas
    def set_values(self, mode: str, depth: int = 0, skip_layers: bool = False, region_ids=()):
        mode = RS.resolve_mode(mode, depth)
        warning = ""
        if mode in (RS.MAJOR_ONLY, RS.MAJOR_SUMMARY, RS.DEPTH):
            # 旧预设在新版图谱树中呈现为相同的一组 Allen ID。
            try:
                acronyms = RS.selected(mode, depth, skip_layers)
                atlas = RS.info()
                region_ids = atlas.loc[atlas["acronym"].isin(acronyms), "id"].tolist()
            except (OSError, ValueError, KeyError) as exc:
                region_ids = []
                warning = f"无法读取旧项目的脑区清单，请检查图谱或重新选择脑区。\n{exc}"
            mode = RS.CUSTOM
        self._region_ids = sorted(set(region_ids or ()))
        for w in (self.combo, self.layers):
            w.blockSignals(True)
        self.combo.setCurrentIndex(self.combo.findData(mode))
        self.layers.setChecked(bool(skip_layers))
        for w in (self.combo, self.layers):
            w.blockSignals(False)
        self._sync()
        if warning:
            self.desc.setText(warning)

    # ---- 界面
    def _mode_changed(self):
        if self.mode() == RS.CUSTOM and not self._edit_custom():
            self.combo.blockSignals(True)
            self.combo.setCurrentIndex(self.combo.findData(self._current_mode))
            self.combo.blockSignals(False)
            return
        self._sync()

    @_scope_atlas
    def _sync(self, *_):
        m = self.mode()
        self._current_mode = m
        self.layers.setEnabled(m == RS.ALL)
        self.btn.setText("编辑已选脑区…" if m == RS.CUSTOM else "查看会列出哪些脑区…")
        if m == RS.CUSTOM:
            n = len(self._region_ids)
            self.desc.setText(f"已选 {n} 个脑区。父区行包含全部下属脑区的统计。"
                              if n else "请至少选择一个脑区，或切换到其他脑区范围。")
        else:
            try:
                count = f"共 {len(RS.selected(m, skip_layers=self.skip_layers()))} 个脑区。"
            except Exception:  # noqa: BLE001  图谱文件缺失时不影响界面
                count = ""
            self.desc.setText(f"{count}{RS.MODE_HELP[m]}")
        self.changed.emit()

    def _edit_custom(self):
        try:
            dialog = RegionPreviewDialog(RS.CUSTOM, parent=self.window(), region_ids=self._region_ids)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.warning(self, "无法读取脑区清单", str(exc))
            return False
        if dialog.exec() != QDialog.Accepted:
            return False
        self._region_ids = sorted(dialog.selected_ids())
        return True

    def show_preview(self):
        if self.mode() == RS.CUSTOM:
            if self._edit_custom():
                self._sync()
        else:
            RegionPreviewDialog(self.mode(), skip_layers=self.skip_layers(), parent=self.window()).exec()


class RegionPreviewDialog(QDialog):
    """预览预设范围或编辑自选范围；父区与子区的勾选相互独立。"""

    def __init__(self, mode, depth=0, skip_layers=False, parent=None, *, region_ids=()):
        super().__init__(parent)
        with use_atlas(getattr(getattr(parent, "project", None), "registration_atlas", CCF)):
            self._populate(mode, depth, skip_layers, region_ids)

    def _populate(self, mode, depth, skip_layers, region_ids):
        custom = mode == RS.CUSTOM
        self.setWindowTitle("选择脑区" if custom else "会列出哪些脑区")
        fit_window(self, 1120, 700)
        L = QVBoxLayout(self)
        t = RS.info()
        sel = set(region_ids) if custom else RS.selected(mode, depth, skip_layers)
        head = QLabel("勾选至少一个需要单独列出的脑区。父区的统计包含全部下属脑区；同时勾选父区和子区时，两行的统计会重叠。"
                      if custom else f"当前选法：{RS.MODE_LABEL[RS.resolve_mode(mode, depth)]}\n"
                      f"打 ✔ 的 {len(sel)} 个脑区会出现在结果里。")
        head.setText(head.text() + "\n点任一脑区，右侧会显示它在软件里包含哪些下级结构（例如 CA1 包括哪些层）。")
        head.setWordWrap(True); L.addWidget(head)
        tree_layout = L
        if custom:
            self.tabs = QTabWidget()
            L.addWidget(self.tabs, 1)
            browse = QWidget()
            tree_layout = QVBoxLayout(browse)
            self.tabs.addTab(browse, "图谱树")
        row = QHBoxLayout()
        self.search = QLineEdit(); self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText(f"搜索中文名、缩写、英文名或 {structure_id()}")
        row.addWidget(self.search, 1)
        self.only = None
        if not custom:
            self.only = QCheckBox("只看会列出的")
            row.addWidget(self.only)
        tree_layout.addLayout(row)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["脑区缩写", "中文名", "英文名", structure_id(), "脑区类别", "图谱层级"])
        self.tree.setUniformRowHeights(True)
        # 图谱树很深（CA1 在第 8 级）。缩进太大时深层的勾选框会被挤出第一列，点不到，所以缩小缩进，
        # 展开时让第一列跟着变宽，并且点这一行的其他列也能勾选。
        self.tree.setIndentation(14)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self.tree)
        self.info = RegionInfoPanel(current())
        split.addWidget(self.info)
        split.setStretchFactor(0, 3); split.setStretchFactor(1, 2)
        split.setSizes([620, 360])
        tree_layout.addWidget(split, 1)
        bold = QFont(); bold.setBold(True)
        grey = QBrush(QColor("#7d8590"))
        items = {}
        self._by_id = {}
        for r in t.itertuples(index=False):
            rid = int(r.id)
            on = rid in sel if custom else r.acronym in sel
            prefix = "" if custom else ("✔ " if on else "    ")
            it = QTreeWidgetItem([prefix + r.acronym, r.zh, r.name, str(rid), r.脑区类别, f"第 {r.depth} 级"])
            it.setData(0, Qt.UserRole, rid)
            if custom:
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(0, Qt.Checked if on else Qt.Unchecked)
            else:
                it.setData(0, Qt.UserRole + 1, on)
                for c in range(it.columnCount()):
                    if on:
                        it.setFont(c, bold)
                    else:
                        it.setForeground(c, grey)
            parent_item = items.get(r.parent)
            if parent_item is None:
                self.tree.addTopLevelItem(it)
            else:
                parent_item.addChild(it)
            items[r.acronym] = it
            self._by_id[rid] = it
        if custom:
            unknown = sorted(sel.difference(self._by_id))
            if unknown:
                ids = "、".join(map(str, unknown))
                head.setText(head.text() + f"\n已有选择中的{structure_id()} {ids} 在当前图谱中找不到，应用后将移除。")
            self.tree.expandToDepth(1)
        for it in items.values():
            if (it.checkState(0) == Qt.Checked if custom else it.data(0, Qt.UserRole + 1)):
                p = it.parent()
                while p is not None:
                    p.setExpanded(True); p = p.parent()
        for c, w in enumerate((200, 150, 240, 90, 110, 70)):
            self.tree.setColumnWidth(c, w)
        self._first_col_min = 200
        self._fit_first_column()
        self.tree.itemExpanded.connect(self._fit_first_column)
        self.tree.currentItemChanged.connect(lambda it, _old: it is not None and self.info.show_region(it.data(0, Qt.UserRole)))
        if custom:
            self.tree.itemClicked.connect(self._toggle_from_row)
            self._add_selection_tab(L)
        else:
            b = QPushButton("关闭"); b.clicked.connect(self.accept); L.addWidget(b)
        self.search.textChanged.connect(self._filter)
        if self.only is not None:
            self.only.toggled.connect(self._filter)

    def _fit_first_column(self, *_):
        """第一列至少容得下当前展开最深一级的缩进 + 勾选框 + 缩写。"""
        self.tree.resizeColumnToContents(0)
        if self.tree.columnWidth(0) < self._first_col_min:
            self.tree.setColumnWidth(0, self._first_col_min)

    def _toggle_from_row(self, item, column):
        """点中文名、英文名等其他列也能勾选（勾选框本身由 Qt 处理，第一列不重复切换）。"""
        if column == 0 or not item.flags() & Qt.ItemIsUserCheckable:
            return
        item.setCheckState(0, Qt.Unchecked if item.checkState(0) == Qt.Checked else Qt.Checked)

    def done(self, result):
        self.info.stop()
        super().done(result)

    def selected_ids(self):
        return [rid for rid, it in self._by_id.items() if it.checkState(0) == Qt.Checked]

    def _add_selection_tab(self, layout):
        page = QWidget()
        column = QVBoxLayout(page)
        self.selection = QListWidget()
        self.selection.setSelectionMode(QAbstractItemView.ExtendedSelection)
        column.addWidget(self.selection, 1)
        row = QHBoxLayout()
        self.remove_button = QPushButton("移除选中项")
        self.remove_button.clicked.connect(lambda: self._uncheck_items(self.selection.selectedItems()))
        self.selection.itemSelectionChanged.connect(lambda: self.remove_button.setEnabled(bool(self.selection.selectedItems())))
        row.addWidget(self.remove_button)
        self.clear_button = QPushButton("清空已选")
        self.clear_button.clicked.connect(lambda: self._uncheck_items([self.selection.item(i) for i in range(self.selection.count())]))
        row.addWidget(self.clear_button); row.addStretch(1)
        column.addLayout(row)
        self.tabs.addTab(page, "已选")
        actions = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.apply_button = actions.button(QDialogButtonBox.Ok)
        self.apply_button.setText("应用")
        actions.button(QDialogButtonBox.Cancel).setText("取消")
        actions.accepted.connect(self.accept); actions.rejected.connect(self.reject)
        layout.addWidget(actions)
        self.tree.itemChanged.connect(self._update_selection)
        self._update_selection()

    def _update_selection(self):
        self.selection.clear()
        for rid in self.selected_ids():
            it = self._by_id[rid]
            label = " · ".join(text for text in (it.text(0), it.text(1), it.text(2), str(rid)) if text)
            entry = QListWidgetItem(label, self.selection)
            entry.setData(Qt.UserRole, rid)
            entry.setToolTip(label)
        count = self.selection.count()
        self.tabs.setTabText(1, f"已选（{count}）")
        self.remove_button.setEnabled(False)
        self.clear_button.setEnabled(bool(count))
        self.apply_button.setEnabled(bool(count))
        self.apply_button.setToolTip("" if count else "请先在图谱树中勾选至少一个脑区。")

    def _uncheck_items(self, entries):
        self.tree.blockSignals(True)
        for entry in entries:
            self._by_id[entry.data(Qt.UserRole)].setCheckState(0, Qt.Unchecked)
        self.tree.blockSignals(False)
        self._update_selection()

    def _filter(self, *_):
        key = self.search.text().strip().lower()
        only = self.only is not None and self.only.isChecked()

        def visit(it) -> bool:
            kids = [visit(it.child(i)) for i in range(it.childCount())]
            matches = (it.text(3) == key if key.isdecimal() else any(key in it.text(c).lower() for c in range(3)))
            hit = (not key or matches) and (not only or it.data(0, Qt.UserRole + 1))
            show = hit or any(kids)
            it.setHidden(not show)
            if (key or only) and any(kids):
                it.setExpanded(True)
            return show
        for i in range(self.tree.topLevelItemCount()):
            visit(self.tree.topLevelItem(i))


class _ViewSignal(QObject):
    ready = Signal(int, object)


class RegionInfoPanel(QWidget):
    """右侧的“脑区定义”：上级路径、统计时包含的下级结构；按需在后台线程画出它在图谱冠状切面上的位置。"""

    def __init__(self, atlas, parent=None):
        super().__init__(parent)
        self._atlas = atlas
        self._rid = None
        self._req = 0
        self._pool = None
        self._signal = _ViewSignal()
        self._signal.ready.connect(self._show_views)
        L = QVBoxLayout(self); L.setContentsMargins(6, 0, 0, 0)
        self.title = QLabel("点左侧任一脑区，查看软件对它的定义。")
        self.title.setWordWrap(True)
        f = QFont(); f.setBold(True); self.title.setFont(f)
        L.addWidget(self.title)
        self.path = QLabel(); self.path.setWordWrap(True)
        self.path.setStyleSheet("color:#7d8590; font-size:12px;")
        L.addWidget(self.path)
        self.text = QLabel(); self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        L.addWidget(self.text)
        self.kids = QListWidget()
        self.kids.setToolTip("这些下级结构里的细胞都计入上面这个脑区。")
        L.addWidget(self.kids, 2)
        self.show_btn = QPushButton("在图谱上显示位置")
        self.show_btn.setCheckable(True)
        self.show_btn.setToolTip("在 CCFv3 冠状切面上用红色标出这个脑区（含全部下级）。\n"
                                 "打开后，换选其他脑区会自动更新；计算在后台进行，不影响界面。")
        self.show_btn.toggled.connect(self._toggle_views)
        self.show_btn.setEnabled(False)
        L.addWidget(self.show_btn)
        self.views = QLabel(); self.views.setAlignment(Qt.AlignCenter); self.views.setWordWrap(True)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(self.views)
        scroll.setMinimumHeight(170)
        scroll.setVisible(False); self._scroll = scroll
        L.addWidget(scroll, 3)
        self._timer = QTimer(self); self._timer.setSingleShot(True); self._timer.setInterval(250)
        self._timer.timeout.connect(self._request_views)

    def show_region(self, rid):
        from ..core import region_define as D
        if rid is None:
            return
        self._rid = int(rid)
        with use_atlas(self._atlas):
            try:
                d = D.definition(self._rid)
                text = D.describe_text(self._rid)
            except KeyError:
                return
        r, rows = d["row"], d["rows"]
        self.title.setText(" · ".join(x for x in (r.acronym, r.zh, r.name) if x))
        self.path.setText("上级：" + " › ".join(d["path"]) if d["path"] else "最上级")
        self.text.setText(text)
        self.kids.clear()
        for i, level in d["descendants"]:
            k = rows[i]
            QListWidgetItem("    " * (level - 1) + " · ".join(x for x in (k.acronym, k.zh, k.name) if x), self.kids)
        self.kids.setVisible(bool(d["descendants"]))
        self.show_btn.setEnabled(True)
        if self.show_btn.isChecked():
            self.views.setText("正在计算…")
            self._timer.start()

    def _toggle_views(self, on):
        self._scroll.setVisible(on)
        if on and self._rid is not None:
            self.views.setText("正在计算…（第一次需要读入图谱，约 1–2 秒）")
            self._request_views()
        else:
            self._req += 1

    def _request_views(self):
        from concurrent.futures import ThreadPoolExecutor
        if self._rid is None:
            return
        self._req += 1
        req, rid, atlas = self._req, self._rid, self._atlas
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="region-view")
        signal = self._signal

        def work():
            from ..core import region_define as D
            try:
                with use_atlas(atlas):
                    result = D.atlas_views(rid)
            except Exception as exc:  # noqa: BLE001  图谱缺失等只影响这张示意图
                result = exc
            try:
                signal.ready.emit(req, result)
            except RuntimeError:   # 对话框已关闭
                pass
        self._pool.submit(work)

    def _show_views(self, req, result):
        if req != self._req or not self.show_btn.isChecked():
            return                                   # 已经换选了别的脑区，丢弃旧结果
        if isinstance(result, Exception):
            self.views.setPixmap(QPixmap()); self.views.setText(f"无法读取图谱：{result}")
            return
        if not result:
            self.views.setPixmap(QPixmap())
            self.views.setText("图谱体积里没有直接标注这个结构（只存在于结构表中），所以没有可显示的位置。")
            return
        import numpy as np
        from qtpy.QtGui import QPainter
        label_h, gap = 18, 6
        w = max(img.shape[1] for _, img in result)
        h = sum(img.shape[0] + label_h for _, img in result) + gap * (len(result) - 1)
        canvas = np.full((h, w, 3), 255, np.uint8)
        y = 0
        for _, img in result:
            x = (w - img.shape[1]) // 2
            canvas[y + label_h:y + label_h + img.shape[0], x:x + img.shape[1]] = img
            y += img.shape[0] + label_h + gap
        qimg = QImage(canvas.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        painter = QPainter(qimg)
        painter.setPen(QColor("#30363d"))
        y = 0
        for ap, img in result:
            painter.drawText(4, y + 13, f"Bregma {ap:+.2f} mm")
            y += img.shape[0] + label_h + gap
        painter.end()
        self.views.setText("")
        self.views.setPixmap(QPixmap.fromImage(qimg))
        self.views.setToolTip("红色 = 这个脑区及其全部下级；从上到下为靠前、面积最大处、靠后的冠状切面。")

    def stop(self):
        self._req += 1
        self._timer.stop()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
