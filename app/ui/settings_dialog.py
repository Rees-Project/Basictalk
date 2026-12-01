"""Settings: provider API keys and local servers.

A saved key never enters a widget. The dialog writes no file: save_endpoints does that.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from urllib.parse import urlsplit

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox,
                               QFormLayout, QFrame, QGridLayout, QHBoxLayout, QHeaderView,
                               QLabel, QLayout, QLineEdit, QMessageBox, QPushButton, QScrollArea,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from app.core.registry import (LOCAL_API_KEY_PLACEHOLDERS, LocalEndpoint, RegistryError,
                               parse_registry)
from app.core.secrets_store import KEY_PROVIDERS, SecretsError, SecretsStore
from app.core.settings import FONT_SIZE_DEFAULT, FONT_SIZE_MAX, FONT_SIZE_MIN
from app.ui import theme

PROVIDER_LABELS = {"anthropic": "Anthropic", "openai": "OpenAI", "google": "Google"}


def settings_qss() -> str:
    return f"""
QDialog {{ background: {theme.BG}; }}
QLabel {{ color: {theme.TEXT}; font: {theme.font_pt()}pt "{theme.FONT_FAMILY}"; background: transparent; }}
QLabel#heading {{ font-size: {theme.heading_pt()}pt; font-weight: 600; }}
QLabel#muted {{ color: {theme.MUTED}; font-size: {theme.small_pt()}pt; }}
QLabel#status[level="warning"] {{ color: {theme.WARNING}; }}
QLabel#status[level="muted"] {{ color: {theme.MUTED}; }}
QLabel#error {{ color: {theme.ERROR}; }}
QScrollArea, QWidget#sections {{ background: {theme.BG}; }}
QFrame#section {{ background: {theme.CARD_BG}; border: 1px solid {theme.BORDER}; border-radius: 6px; }}
QLineEdit, QComboBox, QPushButton, QTableWidget {{ color: {theme.TEXT};
    border: 1px solid {theme.BORDER}; border-radius: 4px;
    font: {theme.font_pt()}pt "{theme.FONT_FAMILY}"; }}
QLineEdit, QComboBox {{ background: {theme.CODE_BG}; padding: 4px 8px; min-height: {theme.line_px()}px; }}
QLineEdit {{ placeholder-text-color: {theme.MUTED}; }}
QLineEdit[invalid="true"] {{ border-color: {theme.ERROR}; }}
QComboBox QAbstractItemView {{ background: {theme.CODE_BG}; color: {theme.TEXT};
    selection-background-color: {theme.BORDER}; }}
QPushButton {{ background: {theme.USER_BG}; padding: 4px 12px; min-height: {theme.line_px()}px; }}
QPushButton:hover {{ background: {theme.BORDER}; }}
QPushButton:default {{ background: {theme.LINK}; color: {theme.BG}; font-weight: 600; }}
QPushButton:disabled {{ color: {theme.MUTED}; background: transparent; }}
QTableWidget {{ background: {theme.CODE_BG}; selection-background-color: {theme.BORDER};
    selection-color: {theme.TEXT}; outline: none; }}
QTableWidget::item {{ padding: 4px 8px; }}
QHeaderView {{ background: {theme.CARD_BG}; border: none; }}
QHeaderView::section {{ background: {theme.CARD_BG}; color: {theme.MUTED}; border: none;
    font: {theme.small_pt()}pt "{theme.FONT_FAMILY}"; padding: 4px 8px; }}
QLineEdit:focus, QComboBox:focus, QPushButton:focus, QTableWidget:focus {{ border-color: {theme.FOCUS}; }}
QPushButton:default:focus {{ border: 2px solid {theme.TEXT}; padding: 3px 11px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {theme.BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
"""


class EndpointError(ValueError):
    """One endpoint field is not valid. The message does not repeat the value."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


def _has_user_info(url: str) -> bool:
    try:
        return "@" in urlsplit(url).netloc
    except ValueError:
        return "@" in url


def validate_endpoint(name: str, base_url: str, api_key: str,
                      other_names: Iterable[str] = ()) -> LocalEndpoint:
    """Return a trimmed endpoint, or raise EndpointError. registry.py gives the rules."""
    name, base_url = name.strip(), base_url.strip()
    if not name:
        raise EndpointError("name", "Enter a name.")
    if name.casefold() in {other.strip().casefold() for other in other_names}:
        raise EndpointError("name", "A local server with this name exists. Use a different name.")
    if not base_url:
        raise EndpointError("base_url", "Enter a URL.")
    if _has_user_info(base_url):
        raise EndpointError("base_url", "The URL must not contain a user name or a password.")
    if not base_url.isprintable() or "\\" in base_url:
        raise EndpointError("base_url", "The URL contains a character that is not valid.")
    if "?" in base_url or "#" in base_url:
        raise EndpointError("base_url", "The URL must not contain '?' or '#'.")
    item = {"name": name, "base_url": base_url, "api_key": api_key}
    problem = ""
    try:
        return parse_registry(json.dumps({"models": [], "local_endpoints": [item]})).local_endpoints[0]
    except RegistryError as exc:
        problem = str(exc)
    field = "api_key" if ".api_key'" in problem else "base_url"
    subject = "The placeholder key" if field == "api_key" else "The URL"
    raise EndpointError(field, f"{subject} {problem.rsplit(chr(39) + ': ', 1)[-1]}.")


def _label(text: str, name: str = "", wrap: bool = False) -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.PlainText)  # no HTML from names or error text
    label.setText(text)
    label.setObjectName(name)
    label.setWordWrap(wrap)
    return label


def _error_label() -> QLabel:
    label = _label("", "error", wrap=True)
    label.setAccessibleName("Error")
    label.hide()
    return label


def _show_error(label: QLabel, message: str) -> None:
    label.setText(f"⚠ Error: {message}" if message else "")
    label.setAccessibleDescription(message)
    label.setVisible(bool(message))


def _set_prop(widget: QWidget, name: str, value: object) -> None:
    widget.setProperty(name, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def _button(text: str, slot: Callable[[], object], accessible: str = "") -> QPushButton:
    button = QPushButton(text)
    button.setAutoDefault(False)
    button.setAccessibleName(accessible or text)
    button.clicked.connect(lambda: slot())
    return button


def _button_box(dialog: QDialog, accept_text: str) -> QDialogButtonBox:
    box = QDialogButtonBox()
    ok = box.addButton(accept_text, QDialogButtonBox.ButtonRole.AcceptRole)
    cancel = box.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)
    cancel.setAutoDefault(False)
    ok.setDefault(True)
    box.accepted.connect(dialog.accept)
    box.rejected.connect(dialog.reject)
    return box


class _KeyRow:
    """The widgets of one provider. The field only holds text that the owner types."""

    def __init__(self, provider: str, remove: QPushButton) -> None:
        self.provider = provider
        self.remove = remove
        label = PROVIDER_LABELS[provider]
        self.name = _label(label)
        self.status = _label("", "status")
        self.field = QLineEdit()
        self.field.setEchoMode(QLineEdit.EchoMode.Password)
        self.field.setInputMethodHints(Qt.InputMethodHint.ImhSensitiveData
                                       | Qt.InputMethodHint.ImhNoPredictiveText
                                       | Qt.InputMethodHint.ImhHiddenText)
        self.field.setAccessibleName(f"{label} API key")

    def wipe(self) -> None:
        self.field.setText("")  # setText, not clear(): clear() can be undone


class _SizeCombo(QComboBox):
    def wheelEvent(self, event) -> None:
        event.ignore()  # the dialog scrolls: a size must not change by accident


class _Table(QTableWidget):
    def sizeHint(self) -> QSize:
        return QSize(super().sizeHint().width(), theme.px(110))  # more height is optional


class EndpointDialog(QDialog):
    """Add or edit one local server."""

    def __init__(self, endpoint: LocalEndpoint | None, other_names: Iterable[str],
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._other_names = list(other_names)
        self.endpoint: LocalEndpoint | None = None
        self.setWindowTitle("Edit local server" if endpoint else "Add local server")
        self.setStyleSheet(settings_qss())
        self.setMinimumWidth(theme.px(440))
        self.name = QLineEdit()
        self.name.setPlaceholderText("Name in the model list")
        self.url = QLineEdit()
        self.url.setPlaceholderText("http://localhost:11434/v1")
        self.key = QComboBox()
        self.key.addItems(sorted(LOCAL_API_KEY_PLACEHOLDERS, reverse=True))
        self.error = _error_label()
        if endpoint:
            self.name.setText(endpoint.name)
            # A URL with user info can hold a password. Do not show it.
            self.url.setText("" if _has_user_info(endpoint.base_url) else endpoint.base_url)
            self.key.setCurrentText(endpoint.api_key)
        form = QFormLayout()
        form.setSpacing(theme.SPACE)
        for text, widget in (("Name", self.name), ("URL", self.url), ("Placeholder key", self.key)):
            form.addRow(_label(text), widget)
            widget.setAccessibleName(text)
        hint = _label("Use a localhost, LAN or VPN address. Local servers ignore the placeholder key.",
                      "muted", wrap=True)
        box = QVBoxLayout(self)
        box.setContentsMargins(theme.PAD, theme.PAD, theme.PAD, theme.PAD)
        box.setSpacing(theme.PAD)
        box.addLayout(form)
        box.addWidget(hint)
        box.addWidget(self.error)
        box.addWidget(_button_box(self, "OK"))

    def accept(self) -> None:
        fields = {"name": self.name, "base_url": self.url, "api_key": self.key}
        for widget in fields.values():
            _set_prop(widget, "invalid", False)
        try:
            self.endpoint = validate_endpoint(self.name.text(), self.url.text(),
                                              self.key.currentText(), self._other_names)
        except EndpointError as exc:
            _show_error(self.error, str(exc))
            _set_prop(fields[exc.field], "invalid", True)
            fields[exc.field].setFocus()
            self.adjustSize()
            return
        super().accept()


class SettingsDialog(QDialog):
    """save_endpoints gets the full new list. It raises an exception if the save fails."""

    def __init__(self, store: SecretsStore, endpoints: Iterable[LocalEndpoint],
                 save_endpoints: Callable[[list[LocalEndpoint]], object],
                 parent: QWidget | None = None, *, font_size: int = FONT_SIZE_DEFAULT,
                 show_font: Callable[[int], object] = lambda _size: None,
                 save_font: Callable[[int], object] = lambda _size: None) -> None:
        super().__init__(parent)
        self._font_size = font_size  # the saved size
        self._show_font, self._save_font = show_font, save_font
        self._store = store
        self._save_endpoints = save_endpoints
        self._original = list(endpoints)
        self._endpoints = list(self._original)
        self.setWindowTitle("Basictalk settings")
        self.setStyleSheet(settings_qss())
        self.setMinimumHeight(360)
        self.error = _error_label()
        box = QVBoxLayout(self)
        box.setContentsMargins(theme.PAD, theme.PAD, theme.PAD, theme.PAD)
        box.setSpacing(theme.PAD)
        self.sections = QWidget()
        self.sections.setObjectName("sections")
        inner = QVBoxLayout(self.sections)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(theme.PAD)
        inner.addWidget(self._build_font())
        inner.addWidget(self._build_keys())
        inner.addWidget(self._build_endpoints(), 1)
        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the fields in it get the focus
        self.scroll.setWidget(self.sections)
        box.addWidget(self.scroll, 1)
        box.addWidget(self.error)
        box.addWidget(_button_box(self, "Save"))
        for row in self.rows.values():
            self._refresh_status(row)
        self._fill_table()
        self._fit()
        space = self.screen().availableGeometry()
        self.resize(min(theme.px(680), space.width() - 40), min(690, space.height() - 60))

    # --- font size

    def _build_font(self) -> QWidget:
        frame, box = _section("Font size", "The new size shows at once in all chats. "
                              "Save keeps it. Cancel restores the old size.")
        self.size_box = _SizeCombo()
        self.size_box.setAccessibleName("Font size")
        for size in range(FONT_SIZE_MIN, FONT_SIZE_MAX + 1):
            self.size_box.addItem(f"{size} pt", size)
        self.size_box.setCurrentIndex(self.size_box.findData(self._font_size))
        self.default_size = _button(
            f"Use default ({FONT_SIZE_DEFAULT} pt)",
            lambda: self.size_box.setCurrentIndex(self.size_box.findData(FONT_SIZE_DEFAULT)))
        self.size_box.currentIndexChanged.connect(
            lambda _index: self._preview(self.size_box.currentData()))
        row = QHBoxLayout()
        row.setSpacing(theme.SPACE)
        row.addWidget(self.size_box)
        row.addWidget(self.default_size)
        row.addStretch()
        box.addLayout(row)
        return frame

    def _preview(self, size: int) -> None:
        self._show_font(size)
        self.setStyleSheet(settings_qss())
        self._fit()

    def _fit(self) -> None:
        """No text is cut at the side. More height scrolls."""
        for row in self.rows.values():
            row.field.setMinimumWidth(theme.px(190))
        for widget in (self, *self.sections.findChildren(QWidget)):
            widget.ensurePolished()
        for layout in self.sections.findChildren(QLayout):
            layout.invalidate()
        width = self.sections.minimumSizeHint().width() + 10 + 2 * theme.PAD
        self.setMinimumWidth(max(480, theme.px(480), width))

    def _store_font(self) -> str:
        """Save the size. Return an error text, or an empty string."""
        size = self.size_box.currentData()
        if size == self._font_size:
            return ""
        try:
            self._save_font(size)
        except Exception as exc:  # the caller can raise any error: show it, stay open
            detail = str(exc).strip() or type(exc).__name__
            return f"The font size is not saved. {detail}"
        self._font_size = size
        return ""

    # --- keys

    def _build_keys(self) -> QWidget:
        frame, box = _section("API keys", "Windows encrypts the keys for your user account. "
                              "An empty field keeps the saved key. Remove applies immediately.")
        grid = QGridLayout()
        grid.setSpacing(theme.SPACE)
        grid.setColumnStretch(2, 1)
        grid.setColumnMinimumWidth(1, 84)
        self.rows: dict[str, _KeyRow] = {}
        for i, provider in enumerate(KEY_PROVIDERS):
            remove = _button("Remove...", lambda p=provider: self._remove_key(p),
                             f"Remove {PROVIDER_LABELS[provider]} API key")
            row = self.rows[provider] = _KeyRow(provider, remove)
            for column, widget in enumerate((row.name, row.status, row.field, row.remove)):
                grid.addWidget(widget, i, column)
        box.addLayout(grid)
        return frame

    def _refresh_status(self, row: _KeyRow) -> None:
        saved: bool | None = None
        try:
            saved = self._store.has_key(row.provider)
        except SecretsError as exc:
            before = self.error.accessibleDescription()
            message = f"{PROVIDER_LABELS[row.provider]}: {exc}"
            _show_error(self.error, f"{before}\n{message}" if before else message)
        if saved is None:
            text, level, hint = "\u26a0 Unknown", "warning", "Enter a key"
        elif saved:
            text, level, hint = "\u2713 Saved", "ok", "Enter a new key to replace it"
        else:
            text, level, hint = "\u25cb Not set", "muted", "Enter a key"
        row.status.setText(text)
        _set_prop(row.status, "level", level)
        row.field.setPlaceholderText(hint)
        row.field.setAccessibleDescription(text[2:])
        row.remove.setEnabled(saved is not False)

    def _confirm(self, question: str, action: str) -> bool:
        box = QMessageBox(QMessageBox.Icon.Warning, "Basictalk settings", question, parent=self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        yes = box.addButton(action, QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(cancel)
        box.setEscapeButton(cancel)
        box.exec()
        confirmed = box.clickedButton() is yes
        box.deleteLater()
        return confirmed

    def _remove_key(self, provider: str) -> None:
        if not self._confirm(f"Remove the saved {PROVIDER_LABELS[provider]} key?", "Remove key"):
            return
        row = self.rows[provider]
        _show_error(self.error, "")
        try:
            self._store.remove_key(provider)
        except SecretsError as exc:
            _show_error(self.error, f"{PROVIDER_LABELS[provider]}: {exc}")
            return
        row.wipe()
        for each in self.rows.values():  # a rewrite of a damaged file can change each state
            self._refresh_status(each)
        row.field.setFocus()

    def _save_keys(self) -> list[str]:
        errors = []
        for row in self.rows.values():
            if not row.field.text().strip():
                row.wipe()
                continue
            try:
                self._store.save_key(row.provider, row.field.text())
            except SecretsError as exc:
                errors.append(f"{PROVIDER_LABELS[row.provider]}: {exc}")
                continue
            row.wipe()
            self._refresh_status(row)
        return errors

    # --- local servers

    def _build_endpoints(self) -> QWidget:
        frame, box = _section("Local servers", "Changes apply when you select Save.")
        self.table = _Table(0, 3)
        self.table.setAccessibleName("Local servers")
        self.table.setHorizontalHeaderLabels(["Name", "URL", "Placeholder key"])
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setTabKeyNavigation(False)
        self.table.setWordWrap(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header = self.table.horizontalHeader()
        header.setHighlightSections(False)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self.table.cellDoubleClicked.connect(lambda *_: self._edit_endpoint())
        self.empty = _label("No local servers. Select Add to add one.", "muted")
        self.add_button = _button("Add...", self._add_endpoint, "Add local server")
        self.edit_button = _button("Edit...", self._edit_endpoint, "Edit local server")
        self.remove_button = _button("Remove", self._remove_endpoint, "Remove local server")
        buttons = QHBoxLayout()
        buttons.setSpacing(theme.SPACE)
        for button in (self.add_button, self.edit_button, self.remove_button):
            buttons.addWidget(button)
        buttons.addStretch()
        box.addWidget(self.table, 1)
        box.addWidget(self.empty, 1, Qt.AlignmentFlag.AlignCenter)
        box.addLayout(buttons)
        return frame

    def _fill_table(self, select: int = -1) -> None:
        self.table.setRowCount(len(self._endpoints))
        for i, ep in enumerate(self._endpoints):
            url = "⚠ Hidden: edit this URL" if _has_user_info(ep.base_url) else ep.base_url
            for column, text in enumerate((ep.name, url, ep.api_key)):
                self.table.setItem(i, column, QTableWidgetItem(text))
        self.table.setVisible(bool(self._endpoints))
        self.empty.setVisible(not self._endpoints)
        if 0 <= select < len(self._endpoints):
            self.table.selectRow(select)
        else:
            self.table.clearSelection()
        self._update_buttons()

    def _selected(self) -> int:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows else -1

    def _update_buttons(self) -> None:
        on = self._selected() >= 0
        self.edit_button.setEnabled(on)
        self.remove_button.setEnabled(on)

    def _ask_endpoint(self, endpoint: LocalEndpoint | None,
                      other_names: list[str]) -> LocalEndpoint | None:
        dialog = EndpointDialog(endpoint, other_names, self)
        dialog.exec()
        result = dialog.endpoint
        dialog.deleteLater()
        return result

    def _add_endpoint(self) -> None:
        new = self._ask_endpoint(None, [ep.name for ep in self._endpoints])
        if new:
            self._endpoints.append(new)
            self._fill_table(len(self._endpoints) - 1)

    def _edit_endpoint(self) -> None:
        i = self._selected()
        if i < 0:
            return
        others = [ep.name for j, ep in enumerate(self._endpoints) if j != i]
        new = self._ask_endpoint(self._endpoints[i], others)
        if new:
            self._endpoints[i] = new
            self._fill_table(i)

    def _remove_endpoint(self) -> None:
        i = self._selected()
        if i >= 0:
            del self._endpoints[i]
            self._fill_table(min(i, len(self._endpoints) - 1))

    def _store_endpoints(self) -> str:
        """Check and save the list. Return an error text, or an empty string."""
        if self._endpoints == self._original:
            return ""
        names: list[str] = []
        for ep in self._endpoints:
            try:
                validate_endpoint(ep.name, ep.base_url, ep.api_key, names)
            except EndpointError as exc:
                return f"{ep.name}: {exc}"
            names.append(ep.name)
        try:
            self._save_endpoints(list(self._endpoints))
        except Exception as exc:  # the caller can raise any error: show it, stay open
            detail = str(exc).strip() or type(exc).__name__
            return f"The local servers are not saved. {detail}"
        self._original = list(self._endpoints)
        return ""

    # --- dialog

    def accept(self) -> None:
        _show_error(self.error, "")
        typed = [row.field.text().strip() for row in self.rows.values()]
        errors = self._save_keys()
        font_problem = self._store_font()
        if errors:
            if self._endpoints != self._original:
                errors.append("The local servers are not saved.")
        else:
            problem = self._store_endpoints()
            for key in filter(None, typed):  # an outside error text must not show a key
                problem = problem.replace(key, "[hidden]")
            if problem:
                errors.append(problem[:400])
        if font_problem:
            for key in filter(None, typed):
                font_problem = font_problem.replace(key, "[hidden]")
            errors.append(font_problem[:400])
        if errors:
            _show_error(self.error, "\n".join(errors))
            return
        super().accept()

    def done(self, result: int) -> None:
        for row in self.rows.values():
            row.wipe()
        if self.size_box.currentData() != self._font_size:
            self._show_font(self._font_size)
        super().done(result)


def _section(title: str, note: str) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("section")
    box = QVBoxLayout(frame)
    box.setContentsMargins(theme.PAD, theme.PAD, theme.PAD, theme.PAD)
    box.setSpacing(theme.SPACE)
    box.addWidget(_label(title, "heading"))
    box.addWidget(_label(note, "muted", wrap=True))
    return frame, box
