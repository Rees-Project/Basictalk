"""The text box with Send and Stop. The text stays until the caller calls ``accepted``."""
from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QEvent, QRect, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics, QImage
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout,
                               QWidget)

from app.ui import theme
from app.ui.attachments import Tray, local_files
from app.ui.notices import ScrollText, plain_label, set_level

_STOP, _STOPPING = "■  Stop", "Stopping..."
_SEND, _SENDING = "Send", "Sending..."
_QUEUE, _QUEUING = "Queue", "Queueing..."
LIVE, BATCH = "Live Chat", "Queue for Batch"
QUEUE_NOTE = "Nothing is sent now. Submit the queue in the Batches tab."
ALONE_NOTE = "⚠  No earlier messages are sent."
# The longest one that fits in one line shows. The tooltip has the full text.
_NOTES = (QUEUE_NOTE, "Nothing is sent now.")
_ALONE_NOTES = (f"{ALONE_NOTE} The reply goes to a new chat. {QUEUE_NOTE}",
                f"{ALONE_NOTE} The reply goes to a new chat.", ALONE_NOTE)
_QUEUE_HINTS = ("Message. Enter adds it to the queue. Shift+Enter adds a line.",
                "Message. Enter adds it to the queue.", "Message")
_HINTS = ("Message. Enter sends. Shift+Enter adds a line.", "Message. Enter sends.", "Message")


class TextBox(QPlainTextEdit):
    """A file that the owner drags goes to the chat, not into the text."""

    @staticmethod
    def _pass(event, handle: Callable) -> None:
        if local_files(event.mimeData()):
            event.ignore()
        else:
            handle(event)

    def dragEnterEvent(self, event) -> None:
        self._pass(event, super().dragEnterEvent)

    def dragMoveEvent(self, event) -> None:
        self._pass(event, super().dragMoveEvent)

    def dropEvent(self, event) -> None:
        self._pass(event, super().dropEvent)


class _Edit(TextBox):
    enter = Signal()
    files_pasted = Signal(list)
    image_pasted = Signal(QImage)
    hints = _HINTS

    def set_hints(self, hints: tuple[str, ...]) -> None:
        if hints is not self.hints:
            self.hints = hints
            self._show_hint()

    def _show_hint(self) -> None:
        """Show the longest hint that fits. The tooltip has the full hint if it does not."""
        margin = int(self.document().documentMargin())
        area = self.viewport().rect().adjusted(margin, margin, -margin, 0)
        free = QRect(0, 0, max(1, area.width()), 10000)

        def fits(text: str) -> bool:
            need = self.fontMetrics().boundingRect(free, Qt.TextFlag.TextWordWrap, text)
            return need.width() <= area.width() and need.height() <= area.height()
        hint = next((text for text in self.hints if fits(text)), self.hints[-1])
        if hint != self.placeholderText():
            self.setPlaceholderText(hint)
            self.setToolTip("" if hint == self.hints[0] else self.hints[0])

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._show_hint()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._show_hint()

    def canInsertFromMimeData(self, source) -> bool:
        return (bool(local_files(source)) or source.hasImage()
                or super().canInsertFromMimeData(source))

    def insertFromMimeData(self, source) -> None:
        """An office program gives text and an image of it: the text is correct then."""
        if files := local_files(source):
            self.files_pasted.emit(files)
        elif source.hasImage() and not source.hasText():
            self.image_pasted.emit(QImage(source.imageData()))
        else:
            super().insertFromMimeData(source)

    def keyPressEvent(self, event) -> None:
        if (event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            if not event.isAutoRepeat():
                self.enter.emit()
            return
        super().keyPressEvent(event)


class Composer(QWidget):
    send = Signal(str)
    stop = Signal()
    attach = Signal()
    batch_chosen = Signal(bool)  # the owner changed the switch

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._running = self._ready = self._sending = False
        self._files = self._waiting = self._batch = False
        self.tray = Tray()
        self.attach_button = QPushButton("Attach")
        self.attach_button.setAccessibleName("Attach files")
        self.attach_button.setToolTip("Attach files. You can also drop them on the chat, "
                                      "or paste an image.")
        self.attach_button.clicked.connect(lambda: self.attach.emit())
        self.tray.emptied.connect(lambda: self.edit.setFocus())
        self.live_button, self.batch_button = QPushButton(), QPushButton()
        self.modes = QButtonGroup(self)  # the arrow keys change the choice
        self.mode_part = QWidget()
        modes = QHBoxLayout(self.mode_part)
        modes.setContentsMargins(0, 0, 0, 0)
        modes.setSpacing(theme.SPACE // 2)
        for button, tip in ((self.live_button, "Send sends the message now."),
                            (self.batch_button, "Send adds the message to the batch queue.")):
            button.setObjectName("mode")
            button.setCheckable(True)
            button.setToolTip(tip)
            self.modes.addButton(button)
            modes.addWidget(button)
        modes.addStretch()
        self.batch_button.toggled.connect(self.batch_chosen)
        self.note = plain_label("", "hint", wrap=True)
        self._notes = _NOTES
        self.note_area = ScrollText(self.note, theme.BLOCKED_MIN_HEIGHT)
        self.edit = _Edit()
        self.edit.setPlaceholderText(_HINTS[0])
        self.edit.setAccessibleName("Message")
        self.edit.setTabChangesFocus(True)
        self.edit.enter.connect(self._send)
        self.edit.textChanged.connect(self._update)
        self.send_button = QPushButton(_SEND)
        self.send_button.setObjectName("send")
        self.send_button.clicked.connect(self._send)
        # Two buttons: a double-click on Send must not stop the reply.
        self.stop_button = QPushButton(_STOP)
        self.stop_button.setAccessibleName("Stop reply")
        self.stop_button.clicked.connect(self._stop)
        buttons = QVBoxLayout()
        buttons.addWidget(self.send_button)
        buttons.addWidget(self.stop_button)
        buttons.addStretch()
        row = QHBoxLayout()
        row.setSpacing(theme.SPACE)
        row.addWidget(self.attach_button, 0, Qt.AlignmentFlag.AlignTop)
        row.addWidget(self.edit, 1)
        row.addLayout(buttons)
        box = QVBoxLayout(self)
        box.setContentsMargins(theme.PAD, theme.SPACE, theme.PAD, theme.PAD)
        box.setSpacing(theme.SPACE)
        box.addWidget(self.tray)
        box.addWidget(self.mode_part)
        box.addWidget(self.note_area)
        box.addLayout(row)
        self.apply_font()
        self.set_mode(False, False, False)
        self._update()

    def apply_font(self) -> None:
        line = QFontMetrics(QFont(theme.FONT_FAMILY, theme.small_pt())).lineSpacing()
        self.edit.setMaximumHeight(line * theme.COMPOSER_LINES + 2 * theme.PAD)
        self.edit.setMinimumHeight(line * theme.COMPOSER_MIN_LINES + 2 * theme.PAD)
        self.tray.apply_font()
        self._show_note()

    def text(self) -> str:
        return self.edit.toPlainText()

    def accepted(self) -> None:
        """The message is sent: remove its text."""
        self.edit.clear()

    def set_mode(self, shown: bool, batch: bool, alone: bool) -> None:
        """Show the switch. ``alone``: the chat has messages, and a batch does not send them."""
        self._batch = batch
        self.batch_button.blockSignals(True)
        (self.batch_button if batch else self.live_button).setChecked(True)
        self.batch_button.blockSignals(False)
        for button, name, on in ((self.live_button, LIVE, not batch),
                                 (self.batch_button, BATCH, batch)):
            button.setText(f"{'●' if on else '○'}  {name}")
            button.setAccessibleName(name)
        self.mode_part.setVisible(shown)
        notes = _ALONE_NOTES if alone else _NOTES
        if notes is not self._notes:
            self._notes = notes
            set_level(self.note, "warning" if alone else "ok")
        self.note_area.setVisible(batch)
        self._show_note()
        self.edit.set_hints(_QUEUE_HINTS if batch else _HINTS)

    def _show_note(self) -> None:
        metrics = QFontMetrics(theme.small_font())
        free = self.width() - 2 * theme.PAD
        note = next((text for text in self._notes if metrics.horizontalAdvance(text) < free),
                    self._notes[-1])
        if note != self.note.text():
            self.note.setText(note)
            self.note.setToolTip("" if note == self._notes[0] else self._notes[0])
            self.note.setAccessibleName(self._notes[0])
        self.note_area.fit()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._show_note()

    def set_files(self, some: bool, waiting: bool) -> None:
        self._files, self._waiting = some, waiting
        self._update()

    def set_state(self, *, ready: bool, running: bool, sending: bool = False,
                  attach: bool = True) -> None:
        self._ready, self._running, self._sending = ready, running, sending
        self.edit.setReadOnly(sending)
        self.tray.set_locked(sending)
        self.attach_button.setEnabled(attach and not sending)
        self.mode_part.setEnabled(not sending)
        self.send_button.setText((_QUEUING if sending else _QUEUE) if self._batch else
                                 _SENDING if sending else _SEND)
        self.stop_button.setText(_STOP)
        self._update()

    def _update(self) -> None:
        self.send_button.setEnabled(
            self._ready and not (self._running or self._sending or self._waiting)
            and (self._files or bool(self.text().strip())))
        self.stop_button.setEnabled(self._running and self.stop_button.text() == _STOP)

    def _send(self) -> None:
        if self.send_button.isEnabled():
            self.send.emit(self.text())

    def request_stop(self) -> None:
        if self.stop_button.isEnabled():
            self._stop()

    def _stop(self) -> None:
        self.stop_button.setText(_STOPPING)
        self._update()
        self.stop.emit()
