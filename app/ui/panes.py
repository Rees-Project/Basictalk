"""The tab groups of the window. One group is visible, or two in Split View."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtWidgets import QMessageBox, QTabBar, QTabWidget, QToolButton, QWidget

from app.ui import theme
from app.ui.bars import set_font_sheet
from app.ui.chat_tab import ChatTab
from app.ui.notices import plain_label

ACTIVE = "◆ Active"


def confirm_close(parent: QWidget, title: str, running: bool) -> bool:
    shown = title if len(title) <= 80 else title[:79] + "…"
    text, action = (
        ("A reply runs in this chat. Basictalk stops this reply, saves the partial text and "
         "closes the tab. The other replies continue.", "Stop and close") if running else
        ("The last reply of this chat is not in the chat file. Copy it before you close the "
         "tab.", "Close without a save"))
    box = QMessageBox(QMessageBox.Icon.Warning, "Close tab", "", parent=parent)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(f"Close the tab \"{shown}\"?\n\n{text}")
    yes = box.addButton(action, QMessageBox.ButtonRole.DestructiveRole)
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec()
    confirmed = box.clickedButton() is yes
    box.deleteLater()
    return confirmed


class Pane(QTabWidget):
    clicked = Signal()
    close_requested = Signal(object)      # the ChatTab
    menu_requested = Signal(object, QPoint)

    def __init__(self, name: str) -> None:
        super().__init__()
        self.setObjectName("pane")
        self.setAccessibleName(name)
        self.setUsesScrollButtons(True)
        bar = self.tabBar()
        bar.setDrawBase(False)
        bar.setExpanding(False)
        bar.setElideMode(Qt.TextElideMode.ElideRight)
        bar.setSelectionBehaviorOnRemove(QTabBar.SelectionBehavior.SelectPreviousTab)
        bar.setAccessibleName(f"{name} tabs")
        bar.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        bar.customContextMenuRequested.connect(self._menu)
        self.mark = plain_label("", "activeMark")
        self.mark.setContentsMargins(theme.SPACE, 0, theme.SPACE, 0)
        self.setCornerWidget(self.mark)
        self.mark.hide()
        self.tabBarClicked.connect(lambda index: self.clicked.emit() if index >= 0 else None)
        set_font_sheet(bar, self.mark)

    def apply_font(self) -> None:
        """Show the present font size in the tab bar."""
        set_font_sheet(self.tabBar(), self.mark)
        self.fit_buttons()

    def tabInserted(self, index: int) -> None:
        tab, button = self.widget(index), QToolButton()
        button.setObjectName("closeTab")
        button.setText("×")
        button.setToolTip("Close tab (Ctrl+W)")
        button.setAccessibleName("Close tab")
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        button.clicked.connect(lambda: self.close_requested.emit(tab))
        self.tabBar().setTabButton(index, QTabBar.ButtonPosition.RightSide, button)
        self.fit_buttons()

    def fit_buttons(self) -> None:
        """A tab bar does not change the size of its buttons when the font changes."""
        bar = self.tabBar()
        for index in range(self.count()):
            button = bar.tabButton(index, QTabBar.ButtonPosition.RightSide)
            if button is not None:
                button.ensurePolished()
                button.resize(button.sizeHint())
        bar.setElideMode(bar.elideMode())  # this makes the new layout

    def tabs(self) -> list[ChatTab]:
        return [self.widget(i) for i in range(self.count())]

    def show_title(self, tab: ChatTab, title: str) -> None:
        index = self.indexOf(tab)
        # An unsaved reply has no file copy, so the owner must see it in a background tab too.
        sign, spoken = (("●  ", ", reply runs") if tab.running else
                        ("⚠  ", ", reply not saved") if tab.unsaved else ("", ""))
        text = sign + title.replace("&", "&&")
        if self.tabText(index) != text:
            self.setTabText(index, text)
        self.setTabToolTip(index, f"<p>{escape(title)}</p>")  # Qt can read it as HTML
        self.tabBar().setAccessibleTabName(index, title + spoken)

    def show_active(self, split: bool, active: bool) -> None:
        """In Split View, mark the side that gets the new tabs and the sidebar clicks."""
        on = split and active
        self.mark.setText(ACTIVE if on else "")
        self.mark.setVisible(on)
        if self.property("active") != on:
            for widget in (self, self.tabBar()):
                widget.setProperty("active", on)
                widget.style().unpolish(widget)
                widget.style().polish(widget)

    def _menu(self, position: QPoint) -> None:
        bar = self.tabBar()
        index = bar.tabAt(position)
        if index >= 0:
            self.menu_requested.emit(self.widget(index), bar.mapToGlobal(position))
