"""Layout parts for each font size: a bar that wraps, and the font of the dialogs."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QVBoxLayout, QWidget, QWidgetItem

from app.ui import theme

MAX_ROWS = 2  # more rows would leave no space for the chat

_base_font: QFont | None = None


def apply_app_font() -> None:
    """Set the font of dialogs, message boxes, menus and tooltips."""
    global _base_font
    app = QApplication.instance()
    if _base_font is None:
        _base_font = QFont(app.font())
    font = QFont(_base_font)
    if font.pointSize() > 0:
        font.setPointSize(max(1, font.pointSize() + theme.font_pt() - theme.FONT_PT))
    if font != app.font():
        app.setFont(font)


def set_font_sheet(*widgets: QWidget) -> None:
    """Give the fonts of the present font size to parts of the window. Not for the feed."""
    sheet = theme.font_qss()
    for widget in widgets:
        if widget.styleSheet() != sheet:
            widget.setStyleSheet(sheet)


class WrapBar(QFrame):
    """One row of widgets. If they do not fit, the last ones go to more rows.

    The free space is at the left of the last rows, and in the first row before the widget with the index ``stretch``.
    """

    def __init__(self, widgets: list[QWidget], stretch: int, bottom: int = -1) -> None:
        super().__init__()
        self._widgets, self._stretch, self._bottom = widgets, stretch, bottom
        self._shape: list[int] = []
        self._left_out: list[int] = []
        box = QVBoxLayout(self)
        box.setSpacing(theme.SPACE)
        self._rows = [QHBoxLayout() for _ in widgets]
        for row in self._rows:
            row.setSpacing(theme.SPACE)
            box.addLayout(row)
        self._show([0] * len(widgets))

    def rows(self) -> int:
        return max(self._shape) + 1

    def _show(self, shape: list[int], left_out: list[int] | None = None) -> None:
        """``shape`` has the row number of each widget. No widget gets a new parent."""
        self._shape, self._left_out = shape, left_out or []
        for row in self._rows:
            while row.count():
                row.takeAt(0)
        for i, (widget, number) in enumerate(zip(self._widgets, shape)):
            row = self._rows[number]
            if i == self._stretch:
                row.addStretch()
            if i in self._left_out:
                continue
            if i == self._bottom:
                row.addWidget(widget, 0, Qt.AlignmentFlag.AlignBottom)
            else:
                row.addWidget(widget)
        for number, row in enumerate(self._rows[:max(shape) + 1]):
            if number > shape[self._stretch]:
                row.insertStretch(0)
            elif number < shape[self._stretch]:
                row.addStretch()
        self.updateGeometry()

    def _widths(self) -> list[int]:
        return [QWidgetItem(w).minimumSize().width() for w in self._widgets]

    @staticmethod
    def _split(widths: list[int], free: int) -> list[int]:
        shape, used, number = [], 0, 0
        for width in widths:
            if not width:  # a hidden widget needs no space
                shape.append(number)
                continue
            if used and used + theme.SPACE + width > free:
                number, used = number + 1, 0
            shape.append(number)
            used += width + (theme.SPACE if used else 0)
        return shape

    def _no_space(self, shape: list[int], widths: list[int], free: int) -> list[int]:
        """Return the empty widgets of the full rows.

        A shown label with no text has no width, but the row gives it a gap. ``_split`` does
        not count that gap, so a full row would take it from the text beside the label.
        """
        out = []
        for number in range(max(shape) + 1):
            row = [i for i, n in enumerate(shape)
                   if n == number and not self._widgets[i].isHidden()]
            need = sum(widths[i] for i in row) + theme.SPACE * (len(row) - 1)
            if need > free:
                out += [i for i in row if not widths[i]]
        return out

    def _arrange(self) -> None:
        margins = self.layout().contentsMargins()
        free, widths = self.width() - margins.left() - margins.right(), self._widths()
        shape = self._split(widths, free)
        left_out = self._no_space(shape, widths, free)
        if (shape, left_out) != (self._shape, self._left_out):
            self._show(shape, left_out)

    def minimumSizeHint(self) -> QSize:
        """Return the smallest width that needs two rows or less."""
        margins = self.layout().contentsMargins()
        widths = [width for width in self._widths() if width] or [0]
        sums = [sum(widths[i:j]) + theme.SPACE * (j - i - 1)
                for i in range(len(widths)) for j in range(i + 1, len(widths) + 1)]
        free = min((s for s in sums if s >= max(widths)
                    and self._split(widths, s)[-1] < MAX_ROWS), default=max(sums))
        return QSize(free + margins.left() + margins.right(),
                     self.layout().minimumSize().height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._arrange()

    def event(self, event) -> bool:
        done = super().event(event)
        if event.type() == QEvent.Type.LayoutRequest:
            self._arrange()
        return done
