"""The Batches tab: the queue, the batches and the commands. The controller does the work."""
from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, NamedTuple

from PySide6.QtCore import (QAbstractTableModel, QItemSelectionModel, QModelIndex, QRect, QSize,
                            Qt, Signal)
from PySide6.QtGui import QColor, QFontMetrics, QKeyEvent, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QMessageBox, QPushButton, QStyle,
                               QStyledItemDelegate, QTableView, QVBoxLayout, QWidget)

from app.core.batches import PROVIDER, BatchItem
from app.core.registry import Registry
from app.ui import theme
from app.ui.bars import WrapBar, set_font_sheet
from app.ui.batch_dialogs import ImportDialog, UnknownDialog, ask_import_file, time_text
from app.ui.batches import CLOSES, FAILED, NO_KEY, NONE, READY, Batch, BatchController, Group
from app.ui.notices import Notices, ScrollText, breakable, plain_label, set_level

TITLE = "Batches"
KEEP_SELECTED = 1000  # more selected rows are not selected again after a change
BATCH_ROWS = 3        # more batches scroll
EMPTY = ("The queue is empty. Use Import to add prompts from a CSV or JSONL file. "
         "Nothing is sent before you submit the queue.")
UNKNOWN = ("A submit has no known result, so you can have paid for it already. Select it below "
           "and use Resolve.")
NO_COST = ("{} with no local cost row. Their cost is not known and not in the usage "
           "meter")
STATES = {
    "queued": ("○", "Queued", ""), "submitting": ("↑", "Sending", ""),
    "unknown": ("⚠", "Unknown: not clear if sent", "warning"),
    "submitted": ("●", "Sent, waits for a result", ""),
    "rejected": ("✕", "Rejected, not sent", "error"),
}
RESULTS = {
    "succeeded": ("✓", "Done", ""), "refusal": ("⚠", "The model refused", "warning"),
    "max_tokens": ("⚠", "Done, cut at the token limit", "warning"),
    "errored": ("✕", "Failed", "error"), "canceled": ("–", "Cancelled", ""),
    "expired": ("⚠", "Expired", "warning"),
}
BATCH_STATES = {
    "in_progress": ("●", "In progress", ""), "canceling": ("●", "Cancelling", ""),
    "cancel requested": ("●", "Cancel requested", ""), "ended": ("✓", "Ended", ""),
    "error": ("⚠", "The last refresh failed", "warning"),
    "archived": ("⚠", "Archived", "warning"),
    "not read yet": ("○", "Status not read yet", ""),
}
NO_CANCEL = ("ended", "archived", "canceling", "cancel requested")


def _many(count: int, word: str = "request", plural: str = "") -> str:
    return f"{count} {word if count == 1 else plural or word + 's'}"


class Row(NamedTuple):
    title: str
    detail: str
    level: str


def item_row(item: BatchItem) -> Row:
    names, state = (RESULTS, item.result) if item.state == "done" else (STATES, item.state)
    sign, name, level = names.get(state, ("✓", "Done", ""))
    parts = [f"{sign} {name}"]
    if item.error:
        parts.append(" ".join(item.error.split()))
    parts.append(f"{item.model} · {item.effort}" if item.effort else item.model)
    files = len(item.files) + len(item.own_files)
    if files:
        parts.append(_many(files, "file"))
    title = " ".join(item.text[:400].split())[:200]
    return Row(title or "(files only)", " · ".join(parts), level)


def batch_row(batch: Batch) -> Row:
    sign, name, level = BATCH_STATES.get(batch.status, ("●", batch.status, ""))
    parts = [f"{sign} {name}", _many(batch.count)]
    if batch.error:
        parts.insert(1, " ".join(batch.error.split()))
    if batch.status == "archived":
        parts.append(NO_COST.format(batch.lost) if batch.lost else "its results are saved here")
    elif batch.status == "ended" and batch.waiting:
        parts.append(f"⚠ {_many(batch.waiting, 'result')} not saved yet. Refresh tries again")
        level = "warning"
    elif batch.waiting and batch.waiting != batch.count:
        parts.append(f"{batch.waiting} open")
    return Row(batch.id, " · ".join(parts), level)


def group_row(group: Group) -> Row:
    return Row(f"Unknown submit, {time_text(group.sent_at)}",
               f"⚠ Not clear if sent · {_many(group.count)} · {' '.join(group.error.split())}",
               "warning")


def make_row(source: Any) -> Row:
    if isinstance(source, BatchItem):
        return item_row(source)
    return group_row(source) if isinstance(source, Group) else batch_row(source)


def _key(source: Any) -> str:
    return source.custom_id if isinstance(source, BatchItem) else source.id


class _Rows(QAbstractTableModel):
    """One column. A queue can have 100,000 rows, so the text is made when a row shows."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.sources: tuple = ()

    def show(self, sources: tuple) -> None:
        self.beginResetModel()
        self.sources = sources
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.sources)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else 1

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if role not in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.AccessibleTextRole,
                        Qt.ItemDataRole.ToolTipRole):
            return None
        row = make_row(self.sources[index.row()])
        if role == Qt.ItemDataRole.ToolTipRole:  # Qt can read a tooltip as HTML
            return f"<p>{escape(row.title)}</p><p>{escape(row.detail)}</p>"
        return row.title if role == Qt.ItemDataRole.DisplayRole else f"{row.title}, {row.detail}"


class _TwoLines(QStyledItemDelegate):
    COLORS = {"": theme.MUTED, "warning": theme.WARNING, "error": theme.ERROR}

    def paint(self, painter: QPainter, option, index) -> None:
        row = make_row(index.model().sources[index.row()])
        painter.save()
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if selected or option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(option.rect, QColor(theme.BORDER if selected else theme.USER_BG))
        view = self.parent()
        if view.hasFocus() and view.currentIndex() == index:
            painter.setPen(QPen(QColor(theme.FOCUS)))
            painter.drawRect(option.rect.adjusted(0, 0, -1, -1))
        area = option.rect.adjusted(theme.PAD, theme.SPACE // 2, -theme.SPACE, 0)
        step = QFontMetrics(theme.text_font()).lineSpacing()
        color = theme.TEXT if selected and not row.level else self.COLORS[row.level]
        for i, (text, font, tone) in enumerate(((row.title, theme.text_font(), theme.TEXT),
                                                (row.detail, theme.small_font(), color))):
            painter.setFont(font)
            painter.setPen(QColor(tone))
            rect = QRect(area.left(), area.top() + i * step, area.width(), step)
            text = QFontMetrics(font).elidedText(text, Qt.TextElideMode.ElideRight, area.width())
            painter.drawText(rect, int(Qt.AlignmentFlag.AlignVCenter
                                       | Qt.TextFlag.TextSingleLine), text)
        painter.restore()


class _View(QTableView):
    key = Signal(int)

    def __init__(self, name: str, many: bool, rows: int = 0) -> None:
        super().__init__()
        self._max_rows = rows
        self.min_rows = 1
        mode = QAbstractItemView.SelectionMode
        self.setObjectName("batchList")
        self.setAccessibleName(name)
        self.setModel(_Rows(self))
        self.setItemDelegate(_TwoLines(self))
        self.setShowGrid(False)
        self.setFrameShape(QTableView.Shape.NoFrame)
        self.setTabKeyNavigation(False)
        self.setMouseTracking(True)
        self.setSelectionMode(mode.ExtendedSelection if many else mode.SingleSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.horizontalHeader().hide()
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.verticalHeader().hide()
        self.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.fit()

    def fit(self) -> None:
        height = 2 * QFontMetrics(theme.text_font()).lineSpacing() + theme.SPACE
        header = self.verticalHeader()
        header.setMinimumSectionSize(height)
        header.setDefaultSectionSize(height)
        self.setMinimumHeight(height * self.min_rows)
        if self._max_rows:
            rows = max(1, min(self._max_rows, self.model().rowCount()))
            self.setMaximumHeight(height * rows)
        self.updateGeometry()

    def sizeHint(self) -> QSize:
        return QSize(0, min(self.maximumHeight(), BATCH_ROWS * self.rowHeight(0)
                             if self.model().rowCount() else self.minimumHeight()))

    def minimumSizeHint(self) -> QSize:
        return QSize(0, self.minimumHeight())

    def keyPressEvent(self, event: QKeyEvent) -> None:
        keys = (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Delete)
        if event.key() in keys and not event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier:
            if not event.isAutoRepeat():
                self.key.emit(int(event.key()))
            return
        super().keyPressEvent(event)

    def show_rows(self, sources: tuple) -> None:
        """Show new rows. The selection, the current row and the scroll position stay."""
        model = self.model()
        if sources is model.sources or sources == model.sources:
            return
        old = self.currentIndex()
        current = _key(model.sources[old.row()]) if old.isValid() else ""
        keep = {_key(s) for s in self.chosen()} if self.chosen_count() <= KEEP_SELECTED else set()
        top = self.verticalScrollBar().value()
        model.show(sources)
        if keep or current:
            flag, picked = QItemSelectionModel.SelectionFlag, self.selectionModel()
            for i, source in enumerate(sources):
                key = _key(source)
                if key == current:
                    picked.setCurrentIndex(model.index(i, 0), flag.NoUpdate)
                if key in keep:
                    picked.select(model.index(i, 0), flag.Select)
        self.fit()
        self.verticalScrollBar().setValue(top)

    def current(self) -> Any:
        index = self.currentIndex()
        return self.model().sources[index.row()] if index.isValid() else None

    def chosen_count(self) -> int:
        return sum(r.height() for r in self.selectionModel().selection())

    def chosen(self) -> list:
        return [self.model().sources[i] for r in self.selectionModel().selection()
                for i in range(r.top(), r.bottom() + 1)]


def ask(parent: QWidget, title: str, text: str, action: str) -> bool:
    """Ask for a confirmation. Cancel is the default."""
    box = QMessageBox(QMessageBox.Icon.Warning, title, "", parent=parent)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(text)
    yes = box.addButton(action, QMessageBox.ButtonRole.DestructiveRole)
    cancel = box.addButton(QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(cancel)
    box.setEscapeButton(cancel)
    box.exec()
    confirmed = box.clickedButton() is yes
    box.deleteLater()
    return confirmed


class BatchesTab(QWidget):
    """A tab of the window that has no chat. The window reads the same names as of a ChatTab."""

    open_requested = Signal(str)  # conv_id

    conv_id = title = save_error = queue_error = ""
    running = unsaved = sending = batch = False

    def __init__(self, controller: BatchController, registry: Registry,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("chatTab")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._controller = controller
        self._models = [m for m in registry.models if m.provider == PROVIDER]
        self._tokens: set[int] = set()
        self._retired = False
        self._font = theme.font_pt()
        self._shown: Any = None  # the row that the detail line describes
        self._build()
        controller.changed.connect(self._show)
        controller.finished.connect(self._finished)
        if controller.state != READY:
            controller.open()
        self._show()

    def _build(self) -> None:
        self.import_button = self._button("Import...", self.import_file,
                                          "Add prompts from a CSV or JSONL file.")
        self.submit_button = self._button("Submit queue...", self.submit,
                                          "Send each queued request. This costs credit.")
        self.refresh_button = self._button("Refresh", self.refresh,
                                           "Read the status of each open batch now.")
        self.bar = WrapBar([self.import_button, self.submit_button, self.refresh_button], 2)
        self.bar.setObjectName("chatBar")
        self.bar.layout().setContentsMargins(theme.PAD, theme.SPACE, theme.PAD, theme.SPACE)
        self.notices = Notices()
        self.status = plain_label("", "hint", wrap=True)
        self.warning = plain_label(f"⚠  {UNKNOWN}", "blocked", wrap=True)
        self.empty = plain_label(EMPTY, "hint", wrap=True)
        self.resolve_button = self._button("Resolve...", self.resolve,
                                           "Decide if an unknown submit was sent.")
        self.cancel_button = self._button("Cancel batch...", self.cancel)
        self.batches = _View("Batches", False, BATCH_ROWS)
        self.batches.key.connect(
            lambda key: self.resolve() if key != Qt.Key.Key_Delete else None)
        self.batches.doubleClicked.connect(lambda _i: self.resolve())
        self.batch_bar = WrapBar([plain_label("Batches"), self.resolve_button,
                                  self.cancel_button], 1)
        self.open_button = self._button("Open chat", self.open_chat)
        self.remove_button = self._button("Remove...", self.remove)
        self.queue_bar = WrapBar([plain_label("Requests"), self.open_button,
                                  self.remove_button], 1)
        for bar in (self.batch_bar, self.queue_bar):
            bar.layout().setContentsMargins(theme.PAD, theme.SPACE, theme.PAD, theme.SPACE // 2)
        self.queue = _View("Requests", True)
        self.queue.min_rows = 2
        self.queue.fit()
        self.queue.key.connect(
            lambda key: self.remove() if key == Qt.Key.Key_Delete else self.open_chat())
        self.queue.doubleClicked.connect(lambda _i: self.open_chat())
        for view in (self.batches, self.queue):
            view.selectionModel().selectionChanged.connect(lambda *_: self._buttons())
            view.selectionModel().currentChanged.connect(lambda *_, v=view: self._select(v))
            view.clicked.connect(lambda _i, v=view: self._set_detail(v.current()))
        body = QWidget()
        body.setObjectName("noticesBody")
        self.detail = plain_label("", "hint", wrap=True)
        inner = QVBoxLayout(body)
        inner.setContentsMargins(theme.PAD, theme.SPACE, theme.PAD, theme.SPACE)
        inner.addWidget(self.detail)
        self.detail_area = ScrollText(body, theme.BLOCKED_MIN_HEIGHT)
        self.detail_area.setAccessibleName("Details of the selected row")
        self._space = QWidget()
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(self.bar)
        box.addWidget(self.notices)
        top = QWidget()
        top.setObjectName("noticesBody")
        texts = QVBoxLayout(top)
        texts.setContentsMargins(theme.PAD, theme.SPACE, theme.PAD, 0)
        texts.setSpacing(theme.SPACE // 2)
        for label in (self.warning, self.status, self.empty):
            texts.addWidget(label)
        self.top_area = ScrollText(top, theme.BLOCKED_MIN_HEIGHT)
        self.top_area.setAccessibleName("State of the queue")
        box.addWidget(self.top_area)
        for part in (self.batch_bar, self.batches, self.queue_bar):
            box.addWidget(part)
        box.addWidget(self.queue, 1)
        box.addWidget(self._space, 1)
        box.addWidget(self.detail_area)
        set_font_sheet(self)

    @staticmethod
    def _button(text: str, command, tip: str = "") -> QPushButton:
        button = QPushButton(text)
        button.setToolTip(tip)
        button.clicked.connect(lambda: command())
        return button

    # --- the names that the window reads

    def focus_main(self) -> None:
        target = self.import_button if self.queue.isHidden() else self.queue
        target.setFocus()

    def untouched(self) -> bool:
        return False

    def has_draft(self) -> bool:
        return False

    def unreadable(self) -> bool:
        return False

    def save_settings(self) -> None:
        pass

    def show_vision(self) -> None:
        pass

    def show_local_models(self) -> None:
        pass

    def hold_place(self) -> None:
        pass

    def font_pending(self) -> int:
        return int(self._font != theme.font_pt())

    def apply_font(self) -> None:
        self._font = theme.font_pt()
        set_font_sheet(self)
        for view in (self.batches, self.queue):
            view.fit()
        self.detail_area.fit()
        self.top_area.fit()

    def retire(self) -> None:
        if not self._retired:
            self._retired = True
            self._controller.changed.disconnect(self._show)
            self._controller.finished.disconnect(self._finished)

    # --- show

    def _show(self) -> None:
        c, snap = self._controller, self._controller.snapshot
        self.status.setText(breakable(self._status_text()))
        set_level(self.status, "warning" if c.state in (NO_KEY, FAILED) else "ok")
        self.warning.setVisible(bool(snap.groups))
        self.batches.show_rows(snap.groups + snap.batches)
        self.queue.show_rows(snap.items)
        items, batches = bool(snap.items), bool(snap.groups or snap.batches)
        for widget, on in ((self.batch_bar, batches), (self.batches, batches),
                           (self.queue_bar, items), (self.queue, items),
                           (self._space, not items), (self.empty, not items and c.state == READY)):
            widget.setVisible(on)
        self.top_area.fit()
        if self._shown is not None:
            rows = self.queue if isinstance(self._shown, BatchItem) else self.batches
            self._set_detail(rows.current())
        self._buttons()

    def _status_text(self) -> str:
        c, snap = self._controller, self._controller.snapshot
        if c.state in (NO_KEY, FAILED):
            return f"⚠  {c.problem}"
        if c.state == NONE:
            return "Basictalk opens the queue..."
        names = (("queued", "queued"), ("submitting", "sending"), ("unknown", "unknown"),
                 ("submitted", "waiting"), ("rejected", "rejected"), ("done", "finished"))
        parts = [f"{snap.count(state)} {name}" for state, name in names if snap.count(state)]
        if snap.open_batches:
            parts.append(_many(snap.open_batches, "open batch", "open batches")
                         + ", read each minute")
        return " · ".join(parts) or "Ready"

    def _buttons(self) -> None:
        c, snap = self._controller, self._controller.snapshot
        ready, sending = c.state == READY, c.busy("submit")
        self.import_button.setEnabled(ready)
        self.submit_button.setText("↑  Submitting..." if sending else
                                   f"Submit queue ({len(snap.queued)})..." if snap.queued
                                   else "Submit queue...")
        self.submit_button.setEnabled(ready and bool(snap.queued) and not sending)
        reading = c.busy("refresh") or c.busy("open")
        self.refresh_button.setText("↻  Reading..." if reading else
                                    "Try again" if c.state in (NO_KEY, FAILED) else "Refresh")
        self.refresh_button.setEnabled(not reading and (not ready or bool(snap.open_batches)))
        picked = self._picked()
        self.resolve_button.setEnabled(ready and isinstance(picked, Group))
        self.cancel_button.setEnabled(
            ready and isinstance(picked, Batch) and bool(picked.waiting)
            and picked.status not in NO_CANCEL and not c.busy("cancel"))
        count = self.queue.chosen_count()
        self.open_button.setEnabled(count == 1 and bool(self.queue.chosen()[0].conv_id))
        self.remove_button.setEnabled(ready and bool(count) and not c.busy("remove"))

    def _select(self, view: _View) -> None:
        if view.hasFocus() or self._shown is None:
            self._set_detail(view.current())

    def _set_detail(self, source: Any) -> None:
        """The row can cut its text. This line shows all of it."""
        self._shown = source
        text = ""
        if source is not None:
            row = make_row(source)
            text = breakable(f"{row.title}\n{row.detail}")
        if text != self.detail.text():
            self.detail.setText(text)
        self.detail_area.setVisible(bool(text))
        self.detail_area.fit()

    def _picked(self) -> Group | Batch | None:
        return next(iter(self.batches.chosen()), None)

    # --- commands

    def _track(self, token: int) -> None:
        if token:
            self._tokens.add(token)
        else:
            self.notices.post("batch", f"The command did not start. {CLOSES}")

    def refresh(self) -> None:
        self.notices.clear("batch")
        if self._controller.state != READY:
            self._track(self._controller.open())
        elif not self._controller.busy("refresh"):
            self._track(self._controller.refresh())

    def import_file(self) -> None:
        path = ask_import_file(self.window())
        if path and not self._retired:
            self.show_import(Path(path))

    def show_import(self, path: Path) -> ImportDialog:
        dialog = ImportDialog(self._controller, self._models, path, self.window())
        dialog.imported.connect(self._imported)
        dialog.open()
        return dialog

    def _imported(self, count: int, refused: int) -> None:
        text = f"{_many(count)} added to the queue. Nothing is sent yet."
        if refused:
            text += f" {_many(refused, 'line')} not imported."
        self.notices.post("batch", text, "warning" if refused else "ok")

    def submit(self) -> None:
        snap = self._controller.snapshot
        if not snap.queued:
            return
        models = sorted({i.model for i in snap.items if i.state == "queued"})
        text = (f"Send {_many(len(snap.queued))} to Anthropic?\n\nModels: {', '.join(models)}\n\n"
                "This costs Anthropic credit. You cannot take it back: a cancel stops only the "
                "requests that have not started.")
        if snap.groups:
            text += ("\n\n⚠ An earlier submit has no known result. Make sure that this queue "
                     "does not have the same requests.")
        if ask(self.window(), "Submit queue", text, "Submit and pay"):
            self.notices.clear("batch")
            self._track(self._controller.submit(snap.queued))

    def cancel(self) -> None:
        batch = self._picked()
        if not isinstance(batch, Batch):
            return
        if ask(self.window(), "Cancel batch",
               f"Cancel the batch {batch.id}?\n\nRequests that are complete or in progress can "
               "still cost credit. Their results come with a later refresh.", "Cancel the batch"):
            self.notices.clear("batch")
            self._track(self._controller.cancel(batch.id))

    def resolve(self) -> UnknownDialog | None:
        group = self._picked()
        if not isinstance(group, Group) or not self.resolve_button.isEnabled():
            return None
        texts = [item_row(i).title for i in self._controller.snapshot.items
                 if i.group == group.id and i.state == "unknown"]
        dialog = UnknownDialog(self._controller, group, texts, self.window())
        dialog.resolved.connect(self._resolved)
        dialog.open()
        return dialog

    def _resolved(self, text: str) -> None:
        self.notices.post("batch", text, "ok")

    def open_chat(self) -> None:
        if self.open_button.isEnabled():
            self.open_requested.emit(self.queue.chosen()[0].conv_id)

    def remove(self) -> None:
        if not self.remove_button.isEnabled():
            return
        items = self.queue.chosen()
        if ask(self.window(), "Remove requests",
               f"Remove {_many(len(items))} from this list?\n\nA queued request and the files "
               "that it keeps are lost. Result chats and costs stay. A sent or unknown request "
               "is not removed.", "Remove"):
            self.notices.clear("batch")
            self._track(self._controller.remove([i.custom_id for i in items]))

    def _finished(self, token: int, op: str, result: Any, error: str) -> None:
        if token not in self._tokens:
            return
        self._tokens.discard(token)
        if error:
            if self._controller.state == READY:  # else the status line shows it
                self.notices.post("batch", error)
        elif op == "submit":
            rejected = self._controller.snapshot.count("rejected")
            text = (f"{_many(len(result), 'batch', 'batches')} sent." if result
                    else "No batch was sent.")
            if rejected:
                text += f" Rejected requests in the list: {rejected}. Select one for the reason."
            self.notices.post("batch", text, "ok" if result and not rejected else "warning")
        elif op == "refresh":
            self._refreshed(result)
        elif op == "remove" and result[1]:
            self.notices.post("batch", f"{_many(result[0])} removed. {result[1]}")
        elif op == "cancel":
            self.notices.post("batch", "Anthropic has the cancel request. The batch ends at a "
                                       "later refresh.", "ok")

    def _refreshed(self, statuses: dict[str, str]) -> None:
        bad = sum(s == "error" for s in statuses.values())
        gone = sum(s == "archived" for s in statuses.values())
        parts = []
        if bad:
            parts.append(f"{_many(bad, 'batch', 'batches')} could not be read. Select it to see "
                         "the reason.")
        if gone:
            parts.append(f"{_many(gone, 'batch is', 'batches are')} archived. A request with no "
                         "saved result has no local cost row.")
        self.notices.post("batch", " ".join(parts) or "The status is up to date.",
                          "warning" if parts else "ok")
