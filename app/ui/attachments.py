"""The files that wait for a send: the copies on disk, the list of one chat and its chips.

The copies wait in ``<data>/unsent/``. At the send they move to the folder of the chat. So a
new chat needs no ID before the send, and the app can remove each copy that is not sent.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QFontMetrics, QImage, QImageReader, QPixmap
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QGridLayout, QLayout,
                               QPushButton, QWidget)

from app.core.files import (UNSUPPORTED, AttachmentError, AttachmentStore, StoredFile,
                            check_send_files)
from app.core.registry import ModelSpec
from app.core.storage import ConversationStore, StorageError, check_not_link
from app.ui import theme
from app.ui.jobs import Jobs
from app.ui.notices import ScrollText, plain_label

UNSENT = "unsent"
LOCK = "lock"
THUMB_PX = 128
MOVE_TRIES = 20
MOVE_WAIT_S = 0.05


def ask_files(parent: QWidget) -> list[Path]:
    paths, _ = QFileDialog.getOpenFileNames(parent, "Attach files")
    return [Path(p) for p in paths]


def local_files(mime: Any) -> list[Path]:
    """Return the files of a drag or a paste. A web address is not a file."""
    return [Path(u.toLocalFile()) for u in mime.urls() if u.isLocalFile()]


def size_text(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    return f"{size / 1024:.0f} KB" if size < 1024 * 1024 else f"{size / 1024 / 1024:.1f} MB"


def thumbnail(stored: StoredFile) -> QImage:
    """Return a small image. Run this away from the UI thread."""
    reader = QImageReader(str(stored.path))
    size = reader.size()
    if max(size.width(), size.height()) > THUMB_PX:
        size = size.scaled(THUMB_PX, THUMB_PX, Qt.AspectRatioMode.KeepAspectRatio)
        reader.setScaledSize(size.expandedTo(QSize(1, 1)))
    return reader.read()


def move_new(path: Path, folder: Path) -> Path:
    """Move a file to a free name in the folder. On Windows, a rename replaces no file."""
    tries = 0
    for number in count(1):
        name = path.name if number == 1 else f"{path.stem}-{number}{path.suffix}"
        target = folder / name
        while not target.exists():
            try:
                os.rename(path, target)
                return target
            except FileExistsError:
                break
            except PermissionError:  # for example, a virus scan reads the file
                tries += 1
                if tries >= MOVE_TRIES:
                    raise
                time.sleep(MOVE_WAIT_S)
    raise AssertionError


@dataclass(eq=False)
class Item:
    """One file. Without ``stored``, the app still reads it."""

    name: str
    stored: StoredFile | None = None
    path: Path | None = None
    thumb: QImage | None = None
    conv_id: str = ""  # the copy is in the folder of this chat


@dataclass(frozen=True)
class Ready:
    """The files are in the folder of the chat."""

    conv_id: str
    paths: tuple[Path, ...]


class FileDesk:
    """The file work. Run each method in ``jobs``, except ``new_draft`` and ``discard``."""

    def __init__(self, store: ConversationStore, jobs: Jobs) -> None:
        self.jobs = jobs
        self._store = store
        self._root = store.data_dir / UNSENT
        self._session: Path | None = None
        self._lock: Any = None
        self._drafts = count(1)

    def new_draft(self) -> str:
        """The store of the copies needs an ID in this form. It is not a chat."""
        return f"2000-01-01_0000_{next(self._drafts) % 0x10000:04x}"

    def _staging(self) -> AttachmentStore:
        check_not_link(self._root)
        if self._session is None:
            self._root.mkdir(parents=True, exist_ok=True)
            session = Path(tempfile.mkdtemp(prefix="s-", dir=self._root))
            self._lock = open(session / LOCK, "wb")  # Windows: no other app can remove it
            self._session = session
        return AttachmentStore(self._session)

    def clean(self) -> None:
        """Remove the copies of an app that ended without a close. A running app has a lock."""
        check_not_link(self._root)
        if not self._root.is_dir():
            return
        for folder in self._root.iterdir():
            if folder == self._session or not folder.is_dir():
                continue
            try:
                check_not_link(folder)
                (folder / LOCK).unlink(missing_ok=True)
            except (OSError, StorageError):
                continue
            shutil.rmtree(folder, ignore_errors=True)

    def end(self) -> None:
        if self._session is not None:
            self._lock.close()
            shutil.rmtree(self._session, ignore_errors=True)
            self._session = None

    def stage(self, draft: str, source: Path | QImage) -> tuple[StoredFile, QImage | None]:
        if isinstance(source, QImage):
            stored = self._staging().save_clipboard_image(source, draft)
        elif source.is_dir():
            raise AttachmentError(UNSUPPORTED, f"{source.name} is a folder. Attach files only.")
        else:
            try:
                stored = self._staging().stage(source, draft)
            except OSError as exc:
                why = exc.strerror or type(exc).__name__
                raise OSError(f"{source.name}: the file cannot be added. {why}.") from None
        return stored, thumbnail(stored) if stored.kind == "image" else None

    def discard(self, item: Item) -> None:
        self.jobs.submit(lambda: self._discard(item), lambda *_: None)

    def _discard(self, item: Item) -> None:
        if item.conv_id:  # after a failed send, a saved message can have the file
            turns = self._store.read(item.conv_id).turns
            if any(item.path.name in turn.files for turn in turns):
                return
        item.path.unlink(missing_ok=True)

    def prepare(self, paths: Sequence[Path], spec: ModelSpec, conv_id: str, title: str,
                settings: dict[str, Any]) -> Ready:
        """Check the files. Then make the chat if it has no file, and move the files to it."""
        check_send_files(paths, spec)
        conv = conv_id or self._store.create(title=title, **settings).id
        try:
            return Ready(conv, self._place(paths, conv))
        except BaseException:
            if not conv_id:
                self._undo_create(conv)
            raise

    def _undo_create(self, conv: str) -> None:
        folder = self._store.attachments_dir(conv)
        try:
            if not folder.exists() or not any(folder.iterdir()):
                self._store.delete(conv)
        except (StorageError, OSError):
            pass  # the first error is the one to show

    def _place(self, paths: Sequence[Path], conv: str) -> tuple[Path, ...]:
        folder = self._store.attachments_dir(conv)
        check_not_link(folder.parent)
        check_not_link(folder)
        folder.mkdir(parents=True, exist_ok=True)
        placed: list[tuple[Path, Path]] = []
        try:
            for path in paths:
                placed.append((path, path if path.parent == folder else move_new(path, folder)))
        except BaseException:
            for old, new in placed:
                if old != new:
                    os.rename(new, old)
            raise
        return tuple(new for _, new in placed)


class UnsentFiles:
    """The files of one unsent message. The list stays when its tab closes."""

    def __init__(self, desk: FileDesk) -> None:
        self._desk, self._draft = desk, desk.new_draft()
        self.items: list[Item] = []
        self.problems: list[str] = []
        self.changed: Callable[[], None] | None = None  # the tab that shows the list

    def waiting(self) -> bool:
        """Return True while the app reads a file."""
        return any(item.stored is None for item in self.items)

    def add(self, sources: Sequence[Path | QImage]) -> None:
        for source in sources:
            self._add(source)
        self._tell()

    def _add(self, source: Path | QImage) -> None:
        item = Item("Pasted image" if isinstance(source, QImage) else source.name)
        self.items.append(item)
        self._desk.jobs.submit(lambda: self._desk.stage(self._draft, source),
                               lambda result, error: self._staged(item, result, error))

    def _staged(self, item: Item, result: tuple[StoredFile, QImage | None] | None,
                error: Exception | None) -> None:
        if result is None:
            if item in self.items:
                self.items.remove(item)
                known = isinstance(error, (ValueError, OSError, StorageError))
                self.problems.append(str(error) if known and str(error) else
                                     f"{item.name}: {type(error).__name__}")
        else:
            item.stored, item.thumb = result
            item.name, item.path = item.stored.name, item.stored.path
            if item not in self.items:  # the owner removed it during the work
                self._desk.discard(item)
        self._tell()

    def remove(self, item: Item) -> None:
        self.items.remove(item)
        if item.stored is not None:
            self._desk.discard(item)
        self._tell()

    def clear(self) -> None:
        for item in list(self.items):
            self.remove(item)

    def placed(self, items: Sequence[Item], ready: Ready) -> None:
        for item, path in zip(items, ready.paths):
            item.path, item.name, item.conv_id = path, path.name, ready.conv_id

    def sent(self, items: Sequence[Item]) -> None:
        """The message has the files now. The copies stay."""
        self.items = [item for item in self.items if item not in items]
        self._tell()

    def _tell(self) -> None:
        if self.changed is not None:
            self.changed()


class _Flow(QLayout):
    """Chips of one size, from left to right, in as many rows as necessary."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._cells: list[Any] = []
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:
        self._cells.append(item)

    def count(self) -> int:
        return len(self._cells)

    def itemAt(self, index: int):
        return self._cells[index] if 0 <= index < len(self._cells) else None

    def takeAt(self, index: int):
        return self._cells.pop(index) if 0 <= index < len(self._cells) else None

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._arrange(width, place=False)

    def minimumSize(self) -> QSize:
        size = QSize()
        for cell in self._cells:
            size = size.expandedTo(cell.minimumSize())
        return size

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._arrange(rect.width(), place=True)

    def _arrange(self, width: int, place: bool) -> int:
        x = y = row = 0
        for cell in self._cells:
            size = cell.minimumSize().expandedTo(QSize(0, cell.sizeHint().height()))
            if x and x + size.width() > width:
                x, y, row = 0, y + row + theme.SPACE // 2, 0
            if place:
                cell.setGeometry(QRect(self.geometry().topLeft() + QPoint(x, y), size))
            x += size.width() + theme.SPACE // 2
            row = max(row, size.height())
        return y + row


class Chip(QFrame):
    """A thumbnail or a type label, the file name, the size and a remove button."""

    def __init__(self, item: Item, parent: QWidget) -> None:
        super().__init__(parent)
        self.item = item
        self.setObjectName("chip")
        self.kind = plain_label("", "chipKind")
        self.kind.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.name = plain_label("", "chipName")
        self.info = plain_label("", "hint")
        self.remove = QPushButton("×")
        self.remove.setObjectName("removeFile")
        grid = QGridLayout(self)
        grid.setContentsMargins(4, 4, 4, 4)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(0)
        grid.addWidget(self.kind, 0, 0, 2, 1)
        grid.addWidget(self.name, 0, 1)
        grid.addWidget(self.info, 1, 1)
        grid.addWidget(self.remove, 0, 2, 2, 1)
        grid.setColumnStretch(1, 1)
        self.show_item()

    def show_item(self) -> None:
        item, side = self.item, theme.px(theme.CHIP_ICON)
        width, button = theme.px(theme.CHIP_WIDTH), theme.line_px() + 2
        self.setFixedWidth(width)
        self.kind.clear()  # the same text again would keep the size hint of the old font
        self.kind.setFixedSize(side, side)
        self.remove.setFixedSize(button, button)
        room = width - side - button - 2 * 4 - 2 * 6 - 4
        metrics = QFontMetrics(theme.text_font())
        self.name.setText(metrics.elidedText(item.name, Qt.TextElideMode.ElideMiddle, room))
        self.name.setToolTip(item.name)  # a file name has no "<", so Qt does not read HTML
        info = "Adding..."
        if item.stored is None:
            self.kind.setText("…")
        else:
            kind = (item.stored.mime_type.partition("/")[2] if item.stored.kind == "image" else
                    "pdf" if item.stored.kind == "pdf" else item.path.suffix[1:] or "text")
            info = f"{kind.upper()} · {size_text(item.stored.size_bytes)}"
            self._show_kind(kind.upper(), side)
        small = QFontMetrics(theme.small_font())
        self.info.setText(small.elidedText(info, Qt.TextElideMode.ElideRight, room))
        self.setAccessibleName(f"{item.name}, {info}")
        self.remove.setAccessibleName(f"Remove {item.name}")
        self.remove.setToolTip("Remove this file")

    def _show_kind(self, kind: str, side: int) -> None:
        if self.item.thumb is not None and not self.item.thumb.isNull():
            ratio = self.devicePixelRatioF()
            pixels = round(side * ratio)
            pixmap = QPixmap.fromImage(self.item.thumb).scaled(
                QSize(pixels, pixels), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation)
            pixmap.setDevicePixelRatio(ratio)
            self.kind.setPixmap(pixmap)
        else:
            metrics = QFontMetrics(theme.small_font())
            self.kind.setText(metrics.elidedText(kind, Qt.TextElideMode.ElideRight, side - 2))


class Tray(ScrollText):
    """The chips of one chat. It is hidden when it has no chip."""

    remove_requested = Signal(object)  # the Item
    emptied = Signal()                 # the owner removed the last chip, which had the focus

    def __init__(self, parent: QWidget | None = None) -> None:
        body = QWidget()
        body.setObjectName("trayBody")
        self._chips: list[Chip] = []
        super().__init__(body, 0, parent)
        self.setAccessibleName("Attached files")
        self._flow = _Flow(body)
        self.hide()

    def _limits(self) -> tuple[int, int]:
        """One full row of chips always shows."""
        row = self._chips[0].sizeHint().height() if self._chips else 0
        return row, row * theme.TRAY_ROWS + theme.SPACE // 2 * (theme.TRAY_ROWS - 1)

    def chips(self) -> list[Chip]:
        return list(self._chips)

    def show_items(self, items: Sequence[Item]) -> None:
        for chip in [c for c in self._chips if c.item not in items]:
            self._drop(chip)
        known = {chip.item: chip for chip in self._chips}
        for item in items:
            if item in known:
                known[item].show_item()
            else:
                self._add(item)
        self.setVisible(bool(self._chips))
        self.fit()

    def _add(self, item: Item) -> None:
        chip = Chip(item, self.widget())
        chip.remove.clicked.connect(lambda: self.remove_requested.emit(item))
        self._flow.addWidget(chip)
        if self._chips:  # the first chip has its correct place in the Tab order
            QWidget.setTabOrder(self._chips[-1].remove, chip.remove)
        else:
            QWidget.setTabOrder(self, chip.remove)
        self._chips.append(chip)
        chip.show()

    def _drop(self, chip: Chip) -> None:
        index = self._chips.index(chip)
        had_focus = QApplication.focusWidget() is chip.remove
        self._chips.remove(chip)
        self._flow.removeWidget(chip)
        if had_focus:
            if self._chips:
                self._chips[min(index, len(self._chips) - 1)].remove.setFocus()
            else:
                self.emptied.emit()
        chip.hide()
        chip.deleteLater()

    def set_locked(self, on: bool) -> None:
        for chip in self._chips:
            chip.remove.setEnabled(not on)

    def apply_font(self) -> None:
        for chip in self._chips:
            chip.show_item()
        self.updateGeometry()
        self.fit()
