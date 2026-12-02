"""Basictalk entry point. Run ``python -m app.main``."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import QApplication, QMessageBox

from app.core.paths import data_dir, icon_file, models_file
from app.core.registry import RegistryError, load_registry
from app.ui import theme
from app.ui.local_models import probe_runs
from app.ui.main_window import APP_NAME, MainWindow
from app.ui.tray import AppTray


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    role = QPalette.ColorRole
    for target, color in ((role.Window, theme.BG), (role.Base, theme.CODE_BG),
                          (role.AlternateBase, theme.CARD_BG), (role.Button, theme.USER_BG),
                          (role.WindowText, theme.TEXT), (role.Text, theme.TEXT),
                          (role.ButtonText, theme.TEXT), (role.ToolTipBase, theme.CARD_BG),
                          (role.ToolTipText, theme.TEXT), (role.PlaceholderText, theme.MUTED),
                          (role.Link, theme.LINK), (role.Highlight, theme.LINK),
                          (role.HighlightedText, theme.BG)):
        palette.setColor(target, QColor(color))
    for target in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, target, QColor(theme.MUTED))
    app.setPalette(palette)


def app_icon() -> QIcon:
    """Return the Basictalk icon from the .ico file. Draw a plain "B" if the file is missing."""
    icon = QIcon(str(icon_file()))
    if not icon.isNull():
        return icon
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor(theme.LINK))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawRoundedRect(2, 2, 60, 60, 12, 12)
    font = painter.font()
    font.setFamily(theme.FONT_FAMILY)
    font.setPixelSize(44)
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QColor(theme.BG))
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "B")
    painter.end()
    return QIcon(pixmap)


def show_fatal(message: str) -> None:
    box = QMessageBox(QMessageBox.Icon.Critical, APP_NAME, "")
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(message)
    box.exec()


def create_window(data: Path | None = None, models: Path | None = None) -> MainWindow | None:
    """Return the window. Show a message and return None when the app cannot start."""
    try:
        registry = load_registry(models)
        if not registry.models:
            raise RegistryError(f"{registry.source}: the model list is empty")
        return MainWindow(registry, data if data is not None else data_dir())
    except RegistryError as exc:
        show_fatal(f"Basictalk cannot start. The file models.json is not valid.\n\n{exc}\n\n"
                   f"Correct {models or models_file()} and start Basictalk again.")
    except OSError as exc:
        show_fatal(f"Basictalk cannot start. The data folder cannot be used.\n\n{exc}")
    return None


def run(app: QApplication, data: Path | None = None, models: Path | None = None) -> int:
    apply_theme(app)
    icon = app_icon()
    app.setWindowIcon(icon)
    window = create_window(data, models)
    if window is None:
        return 1
    app.setQuitOnLastWindowClosed(False)  # the window can be hidden, and a dialog can close
    tray = AppTray(window, icon)
    # Windows ends the session: a window that only hides would stop that.
    app.commitDataRequest.connect(lambda _manager: tray.prepare_exit(),
                                  Qt.ConnectionType.DirectConnection)
    window.closed.connect(lambda: app.exit(0))
    window.show()
    code = app.exec()
    finish(window)
    return code


def finish(window: MainWindow) -> None:
    """End the threads and the batch engine, also after a quit route with no close event.

    No event loop runs here, so do not wait for a signal. Each ``close`` waits for its thread:
    a submit that runs ends first and saves the ID of its batch.
    """
    while not window.manager.cancel_all(1000):  # do not destroy a running thread
        pass
    window.files_jobs.close()
    window.batches.stop()
    window.batches.close()
    window.jobs.close()


def set_app_id() -> None:
    """Give Windows an own app ID, so the taskbar shows the Basictalk icon and not Python's."""
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Basictalk.App")
    except (AttributeError, OSError):
        pass


def main() -> int:
    set_app_id()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    return leave(run(app))


def leave(code: int) -> int:
    """Return the exit code. Python would wait for a probe of a slow local server, so end now.

    ``run`` has ended each reply thread and each file task. A probe has no data to save.
    """
    if probe_runs():
        for stream in (sys.stdout, sys.stderr):
            if stream is not None:  # None in a windowed program
                stream.flush()
        os._exit(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
