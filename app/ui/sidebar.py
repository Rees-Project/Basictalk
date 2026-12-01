"""The chat list. It shows the chats and reports the owner's commands; MainWindow does them."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from datetime import datetime
from html import escape
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QContextMenuEvent, QFont, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import (QFrame, QInputDialog, QLineEdit, QListWidget, QListWidgetItem,
                               QMenu, QMessageBox, QStyle, QStyledItemDelegate, QVBoxLayout,
                               QWidget)

from app.core.storage import (ConversationStore, Header, InvalidConversationIdError,
                              check_conversation_id, clean_title)
from app.ui import theme
from app.ui.bars import set_font_sheet
from app.ui.notices import plain_label

NO_TITLE = "No title"
MAX_TITLE = 200
_ID, _DETAIL, _DAMAGED, _OPEN = (Qt.ItemDataRole.UserRole + i for i in range(4))


@dataclass(frozen=True)
class ChatList:
    headers: tuple[Header, ...]  # newest first
    damaged: tuple[str, ...]     # IDs of the files that have no readable header


def scan_chats(store: ConversationStore, folder: Path) -> ChatList:
    """Read the list. Run this away from the UI thread."""
    headers = tuple(store.list_headers())
    good = {h.id for h in headers}
    bad = []
    for path in folder.glob("*.txt"):
        try:
            check_conversation_id(path.stem)
        except InvalidConversationIdError:
            continue
        if path.stem not in good:
            bad.append(path.stem)
    return ChatList(headers, tuple(sorted(bad)))


def show_in_explorer(path: Path) -> None:
    """Select the file in Explorer. Run this away from the UI thread. No shell is used."""
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError("The file does not exist.")
    explorer = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "explorer.exe"
    subprocess.Popen([str(explorer), "/select,", str(path)])  # its exit code has no meaning


def ask_title(parent: QWidget, title: str) -> str | None:
    """Return the new title, or None when the owner cancels or gives no text."""
    dialog = QInputDialog(parent)
    dialog.setWindowTitle("Rename chat")
    dialog.setLabelText("Title")
    dialog.setTextValue(title)
    dialog.setOkButtonText("Rename")
    dialog.resize(420, dialog.sizeHint().height())
    edit = dialog.findChild(QLineEdit)
    edit.setMaxLength(max(MAX_TITLE, len(title)))
    edit.selectAll()
    accepted = dialog.exec()
    text = clean_title(dialog.textValue())
    dialog.deleteLater()
    return text if accepted and text else None


def confirm_delete(parent: QWidget, title: str, draft: bool) -> bool:
    shown = title if len(title) <= 80 else title[:79] + "…"
    text = (f"Delete the chat \"{shown}\"?\n\nBasictalk deletes its text, its data and its "
            "attachments. You cannot undo this.")
    if draft:
        text += "\n\nThis chat has unsent text. Basictalk deletes it too."
    box = QMessageBox(QMessageBox.Icon.Warning, "Delete chat", "", parent=parent)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(text)
    yes = box.addButton("Delete chat", QMessageBox.ButtonRole.DestructiveRole)
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec()
    confirmed = box.clickedButton() is yes
    box.deleteLater()
    return confirmed


class _Row(QStyledItemDelegate):
    """Two lines of plain text. A bar and bold text mark the open chat."""

    def sizeHint(self, option, index) -> QSize:
        return QSize(0, 2 * option.fontMetrics.lineSpacing() + theme.SPACE)

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        is_open, damaged = index.data(_OPEN), index.data(_DAMAGED)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if is_open or selected or hover:
            painter.fillRect(option.rect, QColor(theme.BORDER if selected else theme.USER_BG))
        if is_open:
            bar = QRect(option.rect)
            bar.setWidth(3)
            painter.fillRect(bar, QColor(theme.LINK))
        if selected and option.widget.hasFocus():
            painter.setPen(QPen(QColor(theme.FOCUS)))
            painter.drawRect(option.rect.adjusted(0, 0, -1, -1))
        area = option.rect.adjusted(theme.PAD, theme.SPACE // 2, -theme.SPACE, 0)
        bold, small = QFont(option.font), QFont(option.font)
        bold.setBold(bool(is_open))
        small.setPointSize(theme.small_pt())
        step = option.fontMetrics.lineSpacing()
        lines = ((index.data(Qt.ItemDataRole.DisplayRole), bold, theme.TEXT),
                 (index.data(_DETAIL), small, theme.WARNING if damaged else
                  theme.TEXT if selected else theme.MUTED))
        for i, (text, font, color) in enumerate(lines):
            painter.setFont(font)
            painter.setPen(QColor(color))
            rect = QRect(area.left(), area.top() + i * step, area.width(), step)
            text = painter.fontMetrics().elidedText(
                text, Qt.TextElideMode.ElideRight, area.width())
            painter.drawText(rect, int(Qt.AlignmentFlag.AlignVCenter
                                       | Qt.TextFlag.TextSingleLine), text)
        painter.restore()


class _List(QListWidget):
    key = Signal(int)
    menu = Signal(QPoint)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        plain = not event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        show = key == Qt.Key.Key_E and event.modifiers() == Qt.KeyboardModifier.ControlModifier
        if show or (plain and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_F2,
                                      Qt.Key.Key_Delete)):
            if not event.isAutoRepeat():
                self.key.emit(int(key))
            return
        super().keyPressEvent(event)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        if event.reason() == QContextMenuEvent.Reason.Mouse:
            if self.itemAt(event.pos()) is not None:
                self.menu.emit(event.globalPos())
            return
        item = self.currentItem()
        if item is not None and not item.isHidden():
            self.scrollToItem(item)
            rect = self.visualItemRect(item)
            self.menu.emit(self.viewport().mapToGlobal(rect.center()))


class Sidebar(QFrame):
    open_requested = Signal(str)
    rename_requested = Signal(str)
    show_requested = Signal(str)
    delete_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("sidebar")
        self._fit()
        self.setMaximumWidth(theme.SIDEBAR_MAX_WIDTH)
        self._chats = ChatList((), ())
        self._items: dict[str, QListWidgetItem] = {}
        self._open = ""
        self._drafts: frozenset[str] = frozenset()
        self._broken: set[str] = set()  # the header is good, but the chat cannot be read
        self._message = "Loading chats..."
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter titles")
        self.filter.setAccessibleName("Filter chats by title")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._apply_filter)
        self.filter.installEventFilter(self)
        self.status = plain_label("", "hint", wrap=True)
        self.list = _List()
        self.list.setObjectName("chatList")
        self.list.setAccessibleName("Chats")
        self.list.setFrameShape(QFrame.Shape.NoFrame)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.list.setMouseTracking(True)
        self.list.setItemDelegate(_Row(self.list))
        self.list.itemClicked.connect(lambda item: self.open_requested.emit(item.data(_ID)))
        self.list.key.connect(self._key)
        self.list.menu.connect(self._popup)
        box = QVBoxLayout(self)
        box.setContentsMargins(0, theme.SPACE, 0, 0)
        box.setSpacing(theme.SPACE)
        top = QVBoxLayout()
        top.setContentsMargins(theme.SPACE, 0, theme.SPACE, 0)
        for widget in (self.filter, self.status):
            top.addWidget(widget)
        box.addLayout(top)
        box.addWidget(self.list, 1)
        self._apply_filter()

    def _fit(self) -> None:
        set_font_sheet(self)
        self.fit_width()

    def fit_width(self) -> None:
        self.setMinimumWidth(max(theme.SIDEBAR_MIN_WIDTH, theme.px(theme.SIDEBAR_MIN_WIDTH)))

    def apply_font(self) -> None:
        """Show the present font size. The same chat stays at the top.

        The caller calls ``fit_width`` in a later step: a new width gives each message of
        the shown chats a new layout, and that must not add to the time of the font change.
        """
        set_font_sheet(self)
        first = self.list.itemAt(theme.PAD, 1)
        self.list.doItemsLayout()
        if first is not None:
            self.list.scrollToItem(first, QListWidget.ScrollHint.PositionAtTop)

    # --- content

    def show_chats(self, chats: ChatList) -> None:
        """Show a new list. The selection, the filter and the scroll position stay."""
        self._message = ""
        if chats != self._chats:
            self._broken &= {h.id for h in chats.headers}
            selected, top = self.selected(), self.list.verticalScrollBar().value()
            self._chats = chats
            rows = [(h.id, h.title or NO_TITLE) for h in chats.headers]
            rows += [(conv, conv) for conv in chats.damaged]
            rows.sort(reverse=True)
            self.list.clear()
            self._items = {}
            for conv, title in rows:
                item = QListWidgetItem(title)
                item.setData(_ID, conv)
                item.setToolTip(f"<p>{escape(title)}</p>")  # Qt can read a tooltip as HTML
                self._items[conv] = item
                self.list.addItem(item)
            self._update_details()
            self.list.setCurrentItem(self._items.get(selected) or self._items.get(self._open))
            self._apply_filter()
            self.list.doItemsLayout()
            self.list.verticalScrollBar().setValue(top)
        else:
            self._apply_filter()

    def show_error(self, message: str) -> None:
        self._message = f"⚠  The list is not up to date. {message}"
        self._apply_filter()

    def set_open(self, conv_id: str) -> None:
        """Mark and select the open chat. An empty ID is a new chat with no file."""
        self._open = conv_id
        self._update_details()
        self.select_open()

    def select_open(self) -> None:
        item = self._items.get(self._open)
        self.list.setCurrentItem(item)
        if item is not None and not item.isHidden():
            self.list.scrollToItem(item)

    def set_drafts(self, drafts: frozenset[str]) -> None:
        self._drafts = drafts
        self._update_details()

    def set_broken(self, conv_id: str, broken: bool) -> None:
        (self._broken.add if broken else self._broken.discard)(conv_id)
        self._update_details()

    def title(self, conv_id: str) -> str:
        item = self._items.get(conv_id)
        return item.text() if item is not None else conv_id

    def selected(self) -> str:
        item = self.list.currentItem()
        return item.data(_ID) if item is not None else ""

    def ids(self) -> list[str]:
        """Return the shown chats in order."""
        return [conv for conv, item in self._items.items() if not item.isHidden()]

    def detail(self, conv_id: str) -> str:
        return self._items[conv_id].data(_DETAIL)

    def _update_details(self) -> None:
        dates = {h.id: _date(h.updated_at) for h in self._chats.headers}
        for conv, item in self._items.items():
            damaged = conv not in dates or conv in self._broken
            detail = "⚠ Cannot be read" if damaged else dates[conv]
            if conv in self._drafts:
                detail = f"✎ Unsent · {detail}"
            spoken = [item.text(), detail] + ["open"] * (conv == self._open)
            for role, value in ((_DETAIL, detail), (_DAMAGED, damaged),
                                (_OPEN, conv == self._open),
                                (Qt.ItemDataRole.AccessibleTextRole, ", ".join(spoken))):
                if item.data(role) != value:
                    item.setData(role, value)

    def _apply_filter(self) -> None:
        wanted = self.filter.text().strip().casefold()
        shown = 0
        for item in self._items.values():
            match = wanted in item.text().casefold()
            if item.isHidden() == match:
                item.setHidden(not match)
            shown += match
        text = self._message
        if not text and not self._items:
            text = "No chats."
        elif not text and wanted:
            text = f"{shown} of {len(self._items)} chats" if shown else "No title has this text."
        self.status.setText(text)
        self.status.setVisible(bool(text))

    # --- commands

    def _target(self) -> str:
        """Return the selected chat. A chat that the filter hides is not a target."""
        item = self.list.currentItem()
        return item.data(_ID) if item is not None and not item.isHidden() else ""

    def _key(self, key: int) -> None:
        conv = self._target()
        if not conv:
            return
        if key == Qt.Key.Key_F2:
            if conv not in self._chats.damaged:
                self.rename_requested.emit(conv)
        elif key == Qt.Key.Key_Delete:
            self.delete_requested.emit(conv)
        elif key == Qt.Key.Key_E:
            self.show_requested.emit(conv)
        else:
            self.open_requested.emit(conv)

    def make_menu(self, conv_id: str) -> QMenu:
        menu = QMenu(self)
        menu.setObjectName("chatMenu")
        rename = menu.addAction("Rename...\tF2")
        rename.triggered.connect(lambda: self.rename_requested.emit(conv_id))
        rename.setEnabled(conv_id not in self._chats.damaged)
        show = menu.addAction("Open .txt in Explorer\tCtrl+E")
        show.triggered.connect(lambda: self.show_requested.emit(conv_id))
        menu.addSeparator()
        delete = menu.addAction("Delete...\tDel")
        delete.triggered.connect(lambda: self.delete_requested.emit(conv_id))
        return menu

    def _popup(self, position: QPoint) -> None:
        conv = self._target()
        if conv:
            menu = self.make_menu(conv)
            menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            menu.popup(position)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.filter and event.type() == QEvent.Type.KeyPress:
            if event.key() == Qt.Key.Key_Escape:
                self.filter.clear()
                return True
            if event.key() == Qt.Key.Key_Down:
                shown = self.ids()
                if shown:
                    if not self._target():
                        self.list.setCurrentItem(self._items[shown[0]])
                    self.list.setFocus(Qt.FocusReason.TabFocusReason)
                return True
        return super().eventFilter(watched, event)


def _date(value: str) -> str:
    try:
        return datetime.fromisoformat(value).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return value[:16]
