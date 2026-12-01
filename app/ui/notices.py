"""Messages in the window. Each one has a key and stays until it is cleared or closed."""
from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

from app.ui import theme

MAX_CHARS = 600
_LONG_WORD = re.compile(r"\S{20}(?=\S)")


def breakable(text: str) -> str:
    """Permit a line break in a long word, for example a file name. A label cuts it otherwise."""
    return _LONG_WORD.sub("\\g<0>\u200b", text)


def plain_label(text: str = "", name: str = "", wrap: bool = False) -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setText(text)
    label.setObjectName(name)
    label.setWordWrap(wrap)
    return label


def set_level(widget: QWidget, level: str) -> None:
    widget.setProperty("level", level)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class ScrollText(QScrollArea):
    """As high as its content, up to a limit. If the space is small, the text scrolls."""

    def __init__(self, body: QWidget, low: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._low = low
        self.setObjectName("scrollText")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setWidgetResizable(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWidget(body)
        body.installEventFilter(self)
        self.verticalScrollBar().rangeChanged.connect(self._focusable)

    def _focusable(self, _low: int, high: int) -> None:
        # Only text that scrolls needs the keyboard.
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus if high else Qt.FocusPolicy.NoFocus)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.widget() and event.type() in (
                QEvent.Type.LayoutRequest, QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self.fit()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.fit()

    def sizeHint(self) -> QSize:
        return QSize(0, self.maximumHeight())

    def minimumSizeHint(self) -> QSize:
        return QSize(self.widget().minimumSizeHint().width(), self.minimumHeight())

    def _limits(self) -> tuple[int, int]:
        return theme.px(self._low), theme.px(theme.NOTICES_HEIGHT)

    def fit(self) -> None:
        body = self.widget()
        if body is None:
            return
        if body.layout() is not None:
            body.layout().invalidate()
        full = max(0, body.heightForWidth(self.width()))
        low, high = (min(full, limit) for limit in self._limits())
        if (low, high) != (self.minimumHeight(), self.maximumHeight()):
            self.setMinimumHeight(low)
            self.setMaximumHeight(high)


class Notices(ScrollText):
    def __init__(self, parent: QWidget | None = None) -> None:
        body = QWidget()
        body.setObjectName("noticesBody")
        super().__init__(body, theme.NOTICES_MIN_HEIGHT, parent)
        self._rows: dict[str, QFrame] = {}
        self._texts: dict[str, str] = {}
        self._box = QVBoxLayout(body)
        self._box.setContentsMargins(theme.PAD, theme.SPACE, theme.PAD, 0)
        self._box.setSpacing(theme.SPACE // 2)
        self.hide()

    def post(self, key: str, text: str, level: str = "warning") -> None:
        """Show a message. A message with the same key is replaced."""
        self.clear(key)
        text = text[:MAX_CHARS]
        row = QFrame(self.widget())
        row.setObjectName("notice")
        row.setProperty("level", level)
        icon = "✓" if level == "ok" else "⚠"
        label = plain_label(f"{icon}  {breakable(text)}", wrap=True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        button = QPushButton("Dismiss")
        button.setAccessibleName(f"Dismiss: {text[:60]}")
        button.clicked.connect(lambda: self.clear(key))
        box = QHBoxLayout(row)
        box.setContentsMargins(theme.SPACE, theme.SPACE // 2, theme.SPACE // 2, theme.SPACE // 2)
        box.addWidget(label, 1)
        box.addWidget(button, 0, Qt.AlignmentFlag.AlignTop)
        self._box.addWidget(row)
        self._rows[key], self._texts[key] = row, text
        self.show()
        self.fit()

    def clear(self, key: str) -> None:
        row = self._rows.pop(key, None)
        self._texts.pop(key, None)
        if row is not None:
            self._box.removeWidget(row)
            row.hide()
            row.deleteLater()
        self.setVisible(bool(self._rows))

    def text(self, key: str) -> str:
        return self._texts.get(key, "")
