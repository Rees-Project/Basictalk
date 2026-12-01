"""Dialogs of the Batches tab: the import check and the owner decision for an unknown submit."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel,
                               QPlainTextEdit, QPushButton, QRadioButton, QScrollArea,
                               QVBoxLayout, QWidget)

from app.core.batch_import import ImportDefaults, ParseResult
from app.core.registry import ModelSpec
from app.ui import theme
from app.ui.batches import CLOSES, BatchController, Group
from app.ui.notices import breakable, plain_label

MAX_ERRORS = 500    # more line errors are only counted
MAX_TEXTS = 5
MAX_CHOICES = 50
PAY_TWICE = ("⚠  A wrong answer can make you pay two times. If Anthropic has this batch and you "
             "say that it was not sent, the next submit sends and bills the same requests again.")


def ask_import_file(parent: QWidget) -> str:
    return QFileDialog.getOpenFileName(parent, "Import prompts", "",
                                       "Prompts (*.csv *.jsonl);;All files (*)")[0]


def time_text(value: object) -> str:
    """Return the local time. The API gives UTC, and the owner compares the two times."""
    try:
        time = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return str(value)[:25]
    return time.astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _label(text: str = "") -> QLabel:
    return plain_label(text, wrap=True)


class _Dialog(QDialog):
    """It waits for one command at a time. A result for an old command is ignored."""

    def __init__(self, controller: BatchController, title: str, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(title)
        self.setStyleSheet(theme.dialog_qss())
        self._controller = controller
        self._token = 0
        self.box = QVBoxLayout(self)
        self.box.setSpacing(theme.SPACE)
        controller.finished.connect(self._on_finished)
        self.resize(theme.px(560), theme.px(460))

    def _buttons(self, *buttons: QPushButton) -> None:
        row = QHBoxLayout()
        row.addStretch()
        for button in buttons:
            button.setAutoDefault(False)
            row.addWidget(button)
        self.box.addLayout(row)

    def _on_finished(self, token: int, op: str, result: Any, error: str) -> None:
        if token == self._token:
            self._token = 0
            self._result(op, result, error)

    def _result(self, op: str, result: Any, error: str) -> None:
        raise NotImplementedError


class ImportDialog(_Dialog):
    imported = Signal(int, int)  # added, refused lines

    def __init__(self, controller: BatchController, models: Sequence[ModelSpec], path: Path,
                 parent: QWidget) -> None:
        super().__init__(controller, "Import prompts", parent)
        self._path = path
        self._parsed: ParseResult | None = None
        self._adding = False
        self.model = QComboBox()
        self.model.setAccessibleName("Model for lines with no model")
        for spec in models:
            self.model.addItem(spec.label, spec)
        self.effort = QComboBox()
        self.effort.setAccessibleName("Effort for lines with no effort")
        self.status = _label()
        self.errors = QPlainTextEdit()
        self.errors.setReadOnly(True)
        self.errors.setTabChangesFocus(True)
        self.errors.setAccessibleName("Line errors")
        self.add_button = QPushButton("Import")
        self.add_button.clicked.connect(lambda: self._import())
        self.close_button = QPushButton("Cancel")
        self.close_button.clicked.connect(lambda: self.reject())
        row = QHBoxLayout()
        row.addWidget(self.model, 1)
        row.addWidget(self.effort)
        self.box.addWidget(_label(breakable(f"File: {path.name}")))
        self.box.addWidget(_label("Model and effort for lines that have none:"))
        self.box.addLayout(row)
        self.box.addWidget(self.status)
        self.box.addWidget(self.errors, 1)
        self.box.addStretch()
        self._buttons(self.add_button, self.close_button)
        self._fill()
        self.model.currentIndexChanged.connect(lambda _i: self._model_changed())
        self.effort.currentIndexChanged.connect(lambda _i: self.check())
        self.check()

    def _fill(self) -> None:
        spec = self.model.currentData()
        self.effort.blockSignals(True)
        self.effort.clear()
        if spec is not None:
            self.effort.addItems(list(spec.efforts))
            self.effort.setCurrentText(spec.default_effort or "")
        self.effort.blockSignals(False)

    def _model_changed(self) -> None:
        self._fill()
        self.check()

    def check(self) -> None:
        """Read the file. Nothing is queued."""
        self._parsed, self._token = None, 0
        self.add_button.setEnabled(False)
        self.errors.hide()
        spec = self.model.currentData()
        if spec is None:
            self.status.setText("⚠  models.json has no Anthropic model.")
            return
        self.status.setText("Basictalk checks the file...")
        self._token = self._controller.parse(
            self._path, ImportDefaults(spec.id, self.effort.currentText()))
        if not self._token:
            self.status.setText(f"⚠  {CLOSES}")

    def _import(self) -> None:
        if self._parsed is None:
            return
        self._token = self._controller.import_rows(self._parsed.rows)
        if not self._token:
            self.status.setText(f"⚠  {CLOSES}")
            return
        self._set_adding(True)
        self.add_button.setEnabled(False)
        self.status.setText("Basictalk adds the prompts...")

    def _set_adding(self, on: bool) -> None:
        self._adding = on
        for widget in (self.close_button, self.model, self.effort):
            widget.setEnabled(not on)

    def reject(self) -> None:
        if not self._adding:  # a running import must show its result
            super().reject()

    def _result(self, op: str, result: Any, error: str) -> None:
        self._set_adding(False)
        if error:
            self.status.setText(breakable(f"⚠  Nothing is imported. {error}"))
            self.add_button.setEnabled(False)
        elif op == "parse":
            self._checked(result)
        else:
            self.imported.emit(result, len(self._parsed.errors))
            self.accept()

    def _checked(self, parsed: ParseResult) -> None:
        good, bad = len(parsed.rows), len(parsed.errors)
        self._parsed = parsed if good else None
        text = f"{'✓' if good else '⚠'}  Valid prompts: {good}."
        if bad:
            text += f"\n⚠  Lines with an error, not imported: {bad}."
            lines = [f"Line {e.line}: {e.reason[:300]}" for e in parsed.errors[:MAX_ERRORS]]
            if bad > MAX_ERRORS:
                lines.append(f"... and {bad - MAX_ERRORS} more lines")
            self.errors.setPlainText("\n".join(lines))
        self.errors.setVisible(bool(bad))
        self.status.setText(text)
        self.add_button.setText(f"Import {good} valid" if bad else f"Import {good}")
        self.add_button.setEnabled(bool(good))


class UnknownDialog(_Dialog):
    """Adopt a batch, or confirm that none was sent. Nothing is chosen at the start."""

    resolved = Signal(str)

    def __init__(self, controller: BatchController, group: Group, texts: Sequence[str],
                 parent: QWidget) -> None:
        super().__init__(controller, "Resolve an unknown submit", parent)
        self._group = group
        self._searched = False
        self.choices: list[tuple[QRadioButton, str]] = []
        shown = "\n".join(f"•  {t if len(t) <= 100 else t[:99] + '…'}" for t in texts[:MAX_TEXTS])
        if len(texts) > MAX_TEXTS:
            shown += f"\n•  and {len(texts) - MAX_TEXTS} more"
        self.status = _label()
        self.again_button = QPushButton("Search again")
        self.again_button.setAutoDefault(False)
        self.again_button.clicked.connect(lambda: self.search())
        self.sure = QCheckBox("I looked in the Anthropic Console: no batch was sent")
        self.sure.toggled.connect(lambda _on: self._update())
        self.adopt_button = QPushButton("Adopt this batch")
        self.adopt_button.clicked.connect(lambda: self._adopt())
        self.none_button = QPushButton("None was sent: queue again")
        self.none_button.clicked.connect(lambda: self._none())
        self.close_button = QPushButton("Decide later")
        self.close_button.clicked.connect(lambda: self.reject())
        body = QWidget()
        inner = QVBoxLayout(body)
        inner.addWidget(_label(f"Requests with no known result: {group.count}. Submit time: "
                               f"{time_text(group.sent_at)}. Anthropic can have them, and then "
                               "they cost credit."))
        inner.addWidget(_label(breakable(shown)))
        inner.addWidget(_label(PAY_TWICE))
        inner.addWidget(self.status)
        self._list = QVBoxLayout()
        inner.addLayout(self._list)
        inner.addWidget(self.again_button, 0, Qt.AlignmentFlag.AlignLeft)
        inner.addWidget(self.sure)
        inner.addStretch()
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setWidget(body)
        self.box.addWidget(area, 1)
        self._buttons(self.adopt_button, self.none_button, self.close_button)
        self.search()

    def search(self) -> None:
        self._searched = False
        self.sure.setChecked(False)
        for radio, _id in self.choices:
            self._list.removeWidget(radio)
            radio.hide()
            radio.deleteLater()
        self.choices = []
        self._start(self._controller.candidates(self._group.id),
                    "Basictalk looks for the batch, with the saved API key...")

    def _start(self, token: int, text: str) -> None:
        self._token = token
        self.status.setText(text if token else f"⚠  {CLOSES}")
        self._update()

    def chosen(self) -> str:
        return next((bid for radio, bid in self.choices if radio.isChecked()), "")

    def _update(self) -> None:
        idle = not self._token
        for radio, _id in self.choices:
            radio.setEnabled(idle)
        self.again_button.setEnabled(idle)
        self.sure.setEnabled(idle and self._searched)  # a failed search proves nothing
        self.adopt_button.setEnabled(idle and bool(self.chosen()) and not self.sure.isChecked())
        self.none_button.setEnabled(idle and self._searched and self.sure.isChecked()
                                    and not self.chosen())

    def _adopt(self) -> None:
        if self.chosen():
            self._start(self._controller.adopt(self._group.id, self.chosen()),
                        "Basictalk adopts the batch...")

    def _none(self) -> None:
        self._start(self._controller.confirm_not_sent(self._group.id),
                    "Basictalk puts the requests back in the queue...")

    def _result(self, op: str, result: Any, error: str) -> None:
        if error:
            what = {"candidates": "The search failed, so the answer is not known.",
                    "adopt": "The batch is not adopted."}.get(op, "The queue is not changed.")
            self.status.setText(breakable(f"⚠  {what} {error}"))
        elif op == "candidates":
            self._searched = True
            self._found(result)
        else:
            self.resolved.emit("The batch is adopted. Its results come with a refresh."
                               if op == "adopt" else
                               "The requests are in the queue again. Nothing is sent yet.")
            self.accept()
            return
        self._update()

    def _found(self, found: list[dict[str, Any]]) -> None:
        for batch in found[:MAX_CHOICES]:
            radio = QRadioButton(f"{batch['id']}\nCreated {time_text(batch['created_at'])} · "
                                 f"{batch['status'].replace('_', ' ')}".replace("&", "&&"))
            radio.setAutoExclusive(False)  # the owner can take the choice back
            radio.toggled.connect(lambda on, r=radio: self._picked(r, on))
            self.choices.append((radio, batch["id"]))
            self._list.addWidget(radio)
        self.status.setText(
            f"⚠  Batches that can be this submit: {len(found)}. Adopt the correct one. Adopting "
            "sends nothing. If you are not sure, compare them in the Anthropic Console."
            if found else
            "No batch found for this API key. This is not a proof: a batch can appear later, or "
            "belong to another key. Look in the Anthropic Console before you decide.")

    def _picked(self, radio: QRadioButton, on: bool) -> None:
        if on:
            for other, _id in self.choices:
                if other is not radio:
                    other.setChecked(False)
        self._update()
