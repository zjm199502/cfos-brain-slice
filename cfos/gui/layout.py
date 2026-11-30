"""Use Qt logical screen dimensions, including the taskbar and display scaling."""
from qtpy.QtCore import QEvent, QSettings, QSize, Qt, QTimer
from qtpy.QtGui import QPalette, QTextLayout, QTextOption
from qtpy.QtWidgets import (
    QApplication, QLabel, QListView, QScrollArea, QSizePolicy, QSplitter, QStyle, QStyleOptionViewItem, QVBoxLayout,
    QWidget,
)
from napari._qt.containers._layer_delegate import LayerDelegate


def _settings():
    return QSettings("cfos", "cfos脑片分析")


def load_sizes(key, count=None):
    """读取上次保存的分隔条尺寸（逗号分隔的整数）；没有或格式不对时返回 None。"""
    try:
        sizes = [int(v) for v in str(_settings().value(f"layout/{key}", "") or "").split(",") if v.strip()]
    except (TypeError, ValueError):
        return None
    if not sizes or (count is not None and len(sizes) != count) or any(v < 0 for v in sizes) or sum(sizes) <= 0:
        return None
    return sizes


def save_sizes(key, sizes):
    if sizes and sum(sizes) > 0:
        _settings().setValue(f"layout/{key}", ",".join(str(int(v)) for v in sizes))


def load_value(key, default, kind=float):
    try:
        return kind(_settings().value(f"layout/{key}", default))
    except (TypeError, ValueError):
        return default


def save_value(key, value):
    _settings().setValue(f"layout/{key}", value)


def fit_window(widget, width, height):
    parent = widget.parentWidget()
    screen = parent.screen() if parent else widget.screen()
    if screen is None:
        screen = QApplication.primaryScreen()
    area = screen.availableGeometry()
    widget.resize(QSize(width, height).boundedTo(
        QSize(max(1, area.width()-32), max(1, area.height()-72))))


class PanelScroll(QScrollArea):
    """Reserve each visible paragraph's wrapped height, including dynamic form rows."""
    def __init__(self, widget):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.NoFrame)
        self.setWidget(widget)
        self.reflow = QTimer(self)
        self.reflow.setSingleShot(True)
        self.reflow.timeout.connect(self._fit_labels)

    def eventFilter(self, obj, event):
        if (event.type() in (QEvent.LayoutRequest, QEvent.Resize, QEvent.Show) and
                obj is self.widget() and hasattr(self, "reflow") and self.isVisible()):
            self.reflow.start(0)
        return super().eventFilter(obj, event)

    def showEvent(self, event):
        super().showEvent(event)
        self.reflow.start(0)

    def _fit_labels(self):
        for label in self.widget().findChildren(QLabel):
            if label.wordWrap() and label.isVisible() and label.width() > 0:
                height = max(0, label.heightForWidth(label.width()))
                if label.minimumHeight() != height:
                    label.setMinimumHeight(height)


class ProjectLabel(QLabel):
    def set_project(self, text):
        self.setToolTip(text)
        self._fit_text()

    def _fit_text(self):
        self.setText(self.fontMetrics().elidedText(self.toolTip(), Qt.ElideMiddle, self.contentsRect().width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_text()


class LayerNameDelegate(LayerDelegate):
    """Allow napari's visibility box, layer icon and thumbnail to keep their own space."""

    def _lines(self, text, option):
        # The thumbnail, visibility indicator, type icon and item margins share the row.
        view = self.parent()
        width = max(20, view.viewport().width() - 112)
        if option.fontMetrics.horizontalAdvance(text) <= width:
            return [text]
        lines = []
        for paragraph in text.split("\n"):
            data = paragraph.encode("utf-16-le")
            layout = QTextLayout(paragraph, option.font)
            wrap = QTextOption()
            wrap.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
            layout.setTextOption(wrap)
            layout.beginLayout()
            while True:
                line = layout.createLine()
                if not line.isValid():
                    break
                line.setLineWidth(width)
                start = line.textStart()
                # Qt uses UTF-16 indices. Slice the encoded string for supplementary characters.
                lines.append(data[2*start:2*(start + line.textLength())].decode("utf-16-le"))
            layout.endLayout()
        return lines

    def paint(self, painter, option, index):
        if not index.isValid():
            return
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        lines = self._lines(opt.text, opt)
        if len(lines) <= 1:
            return super().paint(painter, option, index)
        self.get_layer_icon(opt, index)
        view = self.parent()
        style = view.style()
        bounds = style.subElementRect(QStyle.SE_ItemViewItemText, opt, view)
        # Draw the native row, including its eye and type icon. Qt elides even
        # explicit newlines in this style, so draw the wrapped name separately.
        opt.text = ""
        style.drawControl(QStyle.CE_ItemViewItem, opt, painter, view)
        self._paint_loading(painter, opt, index)
        self._paint_thumbnail(painter, opt, index)
        self._paint_lock_icon(painter, opt, index)
        painter.save()
        painter.setClipRect(option.rect)
        painter.setFont(opt.font)
        role = QPalette.HighlightedText if opt.state & QStyle.State_Selected else QPalette.Text
        painter.setPen(opt.palette.color(role))
        step = max(opt.fontMetrics.height(), opt.fontMetrics.lineSpacing())
        bounds.setTop(option.rect.top() + (option.rect.height() - step * len(lines)) // 2)
        bounds.setHeight(step)
        for text in lines:
            painter.drawText(bounds, Qt.AlignCenter | Qt.TextSingleLine, text)
            bounds.translate(0, step)
        painter.restore()

    def sizeHint(self, option, index):
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        rows = len(self._lines(opt.text, opt))
        default_height = super().sizeHint(option, index).height()
        step = max(opt.fontMetrics.height(), opt.fontMetrics.lineSpacing())
        return QSize(1, max(default_height, rows * step + 16))


class LayerSidebar(QWidget):
    """图层列表；在“④ 细胞识别”页下方再放各通道的识别参数（可拖动分隔条调整两者高度）。
    宽度可在主窗口里拖动分隔条调整；有/无参数区时各记一个宽度，下次打开软件照旧。"""
    PARAMS_WIDTH = 318
    MIN_WIDTH = 150

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self.setMinimumWidth(self.MIN_WIDTH)
        # 用户拖出来的宽度（无参数区 / 有参数区）和参数区所占高度比例
        self._widths = {False: load_value("sidebar_width", 0, int), True: load_value("sidebar_width_params", 0, int)}
        self._params_frac = min(0.85, max(0.15, load_value("sidebar_params_frac", 0.6)))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layers = QWidget()
        top = QVBoxLayout(layers)
        top.setContentsMargins(0, 0, 0, 0)
        title = QLabel("图层（点眼睛图标可显示/隐藏）")
        title.setWordWrap(True)
        top.addWidget(title)
        top.addWidget(view, 1)
        # 识别参数区：内容由主窗口放进 params_layout，只在第④步显示
        self.params = QWidget()
        bottom = QVBoxLayout(self.params)
        bottom.setContentsMargins(0, 4, 0, 0)
        params_title = QLabel("细胞识别参数（各通道，点标题可折叠）")
        params_title.setWordWrap(True)
        bottom.addWidget(params_title)
        holder = QWidget()
        self.params_layout = QVBoxLayout(holder)
        self.params_layout.setContentsMargins(0, 0, 4, 0)
        self.params_layout.addStretch(1)
        self.params_scroll = PanelScroll(holder)
        self.params_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        bottom.addWidget(self.params_scroll, 1)
        self.params.hide()
        self.splitter = QSplitter(Qt.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(layers)
        self.splitter.addWidget(self.params)
        self.splitter.setStretchFactor(0, 2)
        self.splitter.setStretchFactor(1, 3)
        self.splitter.splitterMoved.connect(self._remember_frac)
        layout.addWidget(self.splitter, 1)
        view.setContextMenuPolicy(Qt.NoContextMenu)
        view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        view.setResizeMode(QListView.Adjust)
        view.setUniformItemSizes(False)
        view.setStyleSheet("QtLayerList { min-width: 0px; }")
        self.delegate = LayerNameDelegate(view)
        view.setItemDelegate(self.delegate)
        self.delegate.loading_frame_changed.connect(view.viewport().update)

    def show_params(self, widget):
        """把 widget 放进参数区并显示；widget 为 None 时收起参数区。"""
        if widget is not None:
            if widget.parentWidget() is not self.params_scroll.widget():
                self.params_layout.insertWidget(0, widget)
            widget.show()
        shown = widget is not None
        if shown != self.params.isVisible():
            self.params.setVisible(shown)
            if shown:
                total = max(1, self.splitter.height())
                params = max(1, min(total - 120, int(total * self._params_frac)))
                self.splitter.setSizes([max(1, total - params), params])
            self.updateGeometry()
            self.apply_width()

    def _remember_frac(self, *_):
        if self.params.isVisible():
            sizes = self.splitter.sizes()
            if sum(sizes) > 0:
                self._params_frac = sizes[1] / sum(sizes)

    def _default_width(self, params):
        fm = self.view.fontMetrics()
        scrollbar = self.style().pixelMetric(QStyle.PM_ScrollBarExtent)
        width = max(242, 112 + fm.horizontalAdvance("细胞-Far red") + scrollbar)
        return max(width, self.PARAMS_WIDTH) if params else width

    def preferred_width(self):
        params = self.params.isVisibleTo(self)
        return max(self.MIN_WIDTH, self._widths.get(params) or self._default_width(params))

    def remember_width(self):
        """主窗口里拖动分隔条后调用：记下当前宽度。"""
        if self.isVisible() and self.width() > 0:
            self._widths[self.params.isVisibleTo(self)] = self.width()

    def apply_width(self):
        """切换有/无参数区时恢复对应的宽度（在可拖动的分隔条里）。"""
        parent = self.parentWidget()
        if not isinstance(parent, QSplitter) or not self.isVisibleTo(parent):
            return
        sizes = parent.sizes()
        total, idx = sum(sizes), parent.indexOf(self)
        if total <= 0 or idx < 0:
            return
        want = min(self.preferred_width(), max(self.MIN_WIDTH, total - 200))
        rest = [i for i in range(len(sizes)) if i != idx and sizes[i] > 0]
        if not rest:
            return
        delta = want - sizes[idx]
        sizes[idx] = want
        biggest = max(rest, key=lambda i: sizes[i])
        sizes[biggest] = max(1, sizes[biggest] - delta)
        parent.setSizes(sizes)

    def save_layout(self):
        self.remember_width()
        self._remember_frac()
        if self._widths[False]:
            save_value("sidebar_width", int(self._widths[False]))
        if self._widths[True]:
            save_value("sidebar_width_params", int(self._widths[True]))
        save_value("sidebar_params_frac", float(self._params_frac))

    def sizeHint(self):
        return QSize(self.preferred_width(), super().sizeHint().height())
