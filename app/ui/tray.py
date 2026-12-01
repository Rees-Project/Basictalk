"""The icon in the notification area: Open, Exit and the message about a batch that ended."""
from __future__ import annotations

from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from app.ui.bars import set_font_sheet
from app.ui.main_window import APP_NAME, MainWindow

MAX_TIP = 127  # Windows cuts a longer tooltip


class AppTray(QObject):
    """With a tray, a close hides the window while a batch is open."""

    def __init__(self, window: MainWindow, icon: QIcon, kind: type = QSystemTrayIcon) -> None:
        super().__init__(window)
        self._window, self._kind = window, kind
        self._news = ""  # the batches that ended, until the owner opens the window
        self.icon = kind(icon, window)
        self.menu = QMenu(window)
        self.menu.setObjectName("chatMenu")
        set_font_sheet(self.menu)
        self.menu.addAction("Open", self.open)
        self.menu.addAction("Exit", self.exit)
        self.menu.aboutToShow.connect(lambda: set_font_sheet(self.menu))
        self.icon.setContextMenu(self.menu)
        self.icon.activated.connect(self._activated)
        self.icon.messageClicked.connect(self.open_batches)
        window.closed.connect(self.icon.hide)
        window.batches_ended.connect(self._batches_ended)
        window.batches_shown.connect(self._seen)
        window.batches.changed.connect(self._show_tip)
        window.can_hide = self.available
        self._show_tip()
        if kind.isSystemTrayAvailable():
            self.icon.show()

    def available(self) -> bool:
        """The owner must be able to reach a hidden window."""
        return bool(self._kind.isSystemTrayAvailable() and self.icon.isVisible())

    def _activated(self, why: QSystemTrayIcon.ActivationReason) -> None:
        if why == QSystemTrayIcon.ActivationReason.Trigger:
            self.open()

    def open(self) -> None:
        window = self._window
        window.setWindowState(window.windowState() & ~Qt.WindowState.WindowMinimized)
        window.show()
        window.raise_()
        window.activateWindow()
        self._seen()

    def open_batches(self) -> None:
        self.open()
        self._window.show_batches()

    def prepare_exit(self) -> None:
        self._window.exiting = True

    def exit(self) -> None:
        self.open()  # a close message must be visible
        self.prepare_exit()
        self._window.close()  # close() stops the replies first

    def _batches_ended(self, text: str) -> None:
        self._news = text
        self._show_tip()
        if self.available():
            self.icon.showMessage(APP_NAME, text, QSystemTrayIcon.MessageIcon.Information)

    def _seen(self) -> None:
        self._news = ""
        self._show_tip()

    def _show_tip(self) -> None:
        count = self._window.batches.snapshot.open_batches
        parts = [APP_NAME]
        if count:
            parts.append(f"{count} open {'batch' if count == 1 else 'batches'}")
        if self._news:
            parts.append(self._news)
        tip = "\n".join(parts)[:MAX_TIP]
        if tip != self.icon.toolTip():
            self.icon.setToolTip(tip)
