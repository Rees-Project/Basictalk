import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import logging

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QLabel, QLineEdit, QPushButton, QTableWidget,
                               QWidget)

from app.core import storage
from app.core.registry import LocalEndpoint
from app.core.secrets_store import KEY_PROVIDERS, SecretsStore
from app.ui.settings_dialog import (EndpointDialog, EndpointError, SettingsDialog,
                                    validate_endpoint)
from tests.test_secrets_store import KEY, FakeCipher

URL = "http://192.0.2.10:11434/v1"
EP = LocalEndpoint("Main", URL, "ollama")
EP2 = LocalEndpoint("Second", "http://localhost:1234/v1", "local")


@pytest.fixture(scope="module", autouse=True)
def qapp():
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def cipher():
    return FakeCipher()


@pytest.fixture
def store(tmp_path, cipher):
    return SecretsStore(tmp_path, cipher)


@pytest.fixture
def saved():
    return []


@pytest.fixture
def dialog(store, saved, monkeypatch):
    def refuse(*_):
        raise AssertionError("a modal box must be patched")
    monkeypatch.setattr(SettingsDialog, "_confirm", refuse)
    monkeypatch.setattr(SettingsDialog, "_ask_endpoint", refuse)
    d = SettingsDialog(store, [EP, EP2], saved.append)
    d.show()
    yield d
    d.close()
    d.deleteLater()


def all_text(root):
    out = []
    for w in [root, *root.findChildren(QWidget)]:
        out += [w.accessibleName(), w.accessibleDescription(), w.toolTip(), w.windowTitle()]
        if isinstance(w, (QLabel, QLineEdit, QPushButton)):
            out.append(w.text())
        if isinstance(w, QLineEdit):
            out += [w.placeholderText(), w.displayText()]
        if isinstance(w, QTableWidget):
            out += [w.item(r, c).text() for r in range(w.rowCount()) for c in range(w.columnCount())]
    return "\n".join(out)


def status(d):
    return d.rows["openai"].status.text()


def keys(store):
    return {p: store.get_key(p) for p in KEY_PROVIDERS if store.has_key(p)}


# --- keys

def test_fields_are_masked_and_empty_when_a_key_is_saved(store):
    store.save_key("openai", KEY)
    d = SettingsDialog(store, [], lambda _: None)
    assert all(r.field.echoMode() == QLineEdit.EchoMode.Password for r in d.rows.values())
    assert "Saved" in status(d) and "Not set" in d.rows["google"].status.text()
    assert all(r.field.text() == "" for r in d.rows.values())
    assert KEY not in all_text(d)


def test_help_line(dialog):
    assert ("Windows encrypts the keys for your user account. An empty field keeps the saved key. "
            "Remove applies immediately.") in all_text(dialog)


def test_save_trims_clears_and_leaks_nothing(dialog, store, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    row = dialog.rows["openai"]
    QTest.keyClicks(row.field, f" {KEY} ")
    # A key error on a different provider keeps the dialog open. The saved field clears anyway.
    dialog.rows["google"].field.setText("bad key")
    dialog.accept()
    assert dialog.isVisible() and row.field.text() == ""
    assert keys(store) == {"openai": KEY}
    assert "Saved" in status(dialog)
    assert not row.field.isUndoAvailable() and not row.field.isRedoAvailable()
    row.field.undo()
    assert row.field.text() == ""
    out = capfd.readouterr()
    assert KEY not in all_text(dialog) + caplog.text + repr(dialog) + out.out + out.err


def test_save_closes(dialog, store):
    dialog.rows["openai"].field.setText(KEY)
    dialog.accept()
    assert not dialog.isVisible() and keys(store) == {"openai": KEY}


def test_empty_field_keeps_the_saved_key(dialog, store):
    store.save_key("openai", KEY)
    dialog.rows["openai"].field.setText("   ")
    dialog.accept()
    assert keys(store) == {"openai": KEY}


def test_cancel_saves_no_key_and_clears_the_field(dialog, store):
    dialog.rows["openai"].field.setText(KEY)
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    assert not dialog.isVisible()
    assert keys(store) == {} and KEY not in all_text(dialog)


@pytest.mark.parametrize("answer", [False, True])
def test_remove_needs_confirmation(store, monkeypatch, answer):
    store.save_key("openai", KEY)
    d = SettingsDialog(store, [], lambda _: None)
    asked = []
    monkeypatch.setattr(d, "_confirm", lambda *a: asked.append(a) or answer)
    d.rows["openai"].remove.click()
    assert len(asked) == 1 and KEY not in repr(asked)
    assert bool(keys(store)) is not answer
    assert ("Not set" in status(d)) is answer
    assert d.rows["openai"].remove.isEnabled() is not answer


def test_remove_failure_is_shown(store, monkeypatch):
    def fail(*_):
        raise OSError(KEY)
    store.save_key("openai", KEY)
    d = SettingsDialog(store, [], lambda _: None)
    monkeypatch.setattr(d, "_confirm", lambda *a: True)
    monkeypatch.setattr(storage, "_replace", fail)
    d.rows["openai"].remove.click()
    assert "could not write" in d.error.text() and "Saved" in status(d)
    assert KEY not in all_text(d)


def test_key_save_error_stays_open_and_saves_no_endpoint(dialog, cipher, saved):
    cipher.fail["encrypt"] = OSError
    dialog.rows["openai"].field.setText(KEY)
    dialog.table.selectRow(0)
    dialog.remove_button.click()
    dialog.accept()
    assert dialog.isVisible() and saved == []
    assert "OpenAI" in dialog.error.text() and KEY not in dialog.error.text()
    assert "local servers are not saved" in dialog.error.text()


def test_read_error_is_unknown_state(store, cipher):
    for provider in KEY_PROVIDERS:
        store.save_key(provider, KEY)
    cipher.fail["decrypt"] = OSError
    d = SettingsDialog(store, [], lambda _: None)
    assert "Unknown" in status(d) and d.error.text().count("Enter the key again.") == 3
    assert KEY not in all_text(d)


def test_remove_on_a_damaged_file_updates_each_state(store, tmp_path, monkeypatch):
    (tmp_path / "keys.dat").write_text("damaged", encoding="utf-8")
    d = SettingsDialog(store, [], lambda _: None)
    assert all("Unknown" in r.status.text() for r in d.rows.values())
    monkeypatch.setattr(d, "_confirm", lambda *a: True)
    d.rows["openai"].remove.click()
    assert all("Not set" in r.status.text() for r in d.rows.values())
    assert d.error.text() == ""


# --- local servers

@pytest.mark.parametrize("url", [URL, "http://localhost:1234/v1", "http://127.0.0.1:1/v1",
                                 "https://server.example", "http://[::1]:11434/v1"])
def test_valid_urls(url):
    assert validate_endpoint(" a ", f" {url} ", "local") == LocalEndpoint("a", url, "local")


@pytest.mark.parametrize("url", ["", "  ", "localhost:11434", "ftp://host", "http://", "http://h:99999",
                                 "http://a b", "http://h\x00", "http://[bad", "http://h/v1?key=x",
                                 f"http://user:{KEY}@host/v1", f"http://{KEY}@host", "http://@host",
                                 f"http://user:{KEY}@[bad", f"http://h\\@{KEY}"])
def test_bad_urls_do_not_echo(url):
    with pytest.raises(EndpointError) as info:
        validate_endpoint("a", url, "local")
    assert info.value.field == "base_url" and KEY not in str(info.value)
    assert info.value.__context__ is None


def test_bad_names_and_placeholder():
    for name, others in (("", []), ("  ", []), (" MAIN", ["main "])):
        with pytest.raises(EndpointError) as info:
            validate_endpoint(name, URL, "local", others)
        assert info.value.field == "name"
    with pytest.raises(EndpointError) as info:
        validate_endpoint("a", URL, KEY)
    assert info.value.field == "api_key" and KEY not in str(info.value)


def test_endpoint_dialog_errors_then_accepts():
    d = EndpointDialog(None, ["Main"])
    assert not d.key.isEditable()
    assert {d.key.itemText(i) for i in range(d.key.count())} == {"ollama", "local"}
    d.show()
    d.name.setText("New")
    d.url.setText("192.0.2.10:11434")
    d.accept()
    assert d.isVisible() and d.endpoint is None and d.error.text()
    assert d.url.property("invalid") is True
    d.url.setText(URL)
    d.accept()
    assert not d.isVisible() and d.endpoint == LocalEndpoint("New", URL, "ollama")


def test_endpoint_dialog_cancel():
    d = EndpointDialog(EP, [])
    d.name.setText("Other")
    d.reject()
    assert d.endpoint is None


def test_add_edit_remove_then_save(dialog, saved, monkeypatch):
    new = LocalEndpoint("New", URL, "local")
    renamed = LocalEndpoint("Renamed", URL, "ollama")
    calls = []
    answers = iter([new, renamed])
    monkeypatch.setattr(dialog, "_ask_endpoint", lambda *a: calls.append(a) or next(answers))
    dialog.add_button.click()
    dialog.table.selectRow(0)
    dialog.edit_button.click()
    dialog.table.selectRow(1)
    dialog.remove_button.click()
    assert calls == [(None, ["Main", "Second"]), (EP, ["Second", "New"])]
    assert saved == []
    dialog.accept()
    assert saved == [[renamed, new]]
    assert not dialog.isVisible()


def test_cancel_changes_no_endpoint(store, saved):
    given = [EP, EP2]
    d = SettingsDialog(store, given, saved.append)
    d.table.selectRow(0)
    d.remove_button.click()
    d.reject()
    assert saved == [] and given == [EP, EP2]


def test_no_change_does_not_call_save(dialog, saved):
    dialog.accept()
    assert saved == [] and not dialog.isVisible()


def test_failed_endpoint_save_stays_open_and_hides_a_typed_key(dialog, monkeypatch):
    def fail(_):
        raise OSError(f"disk full <b>{KEY}</b>")
    monkeypatch.setattr(dialog, "_save_endpoints", fail)
    dialog.rows["openai"].field.setText(KEY)
    dialog.table.selectRow(0)
    dialog.remove_button.click()
    dialog.accept()
    assert dialog.isVisible() and "disk full <b>" in dialog.error.text()
    assert dialog.error.textFormat() == Qt.TextFormat.PlainText
    assert KEY not in all_text(dialog)


def test_empty_list_state(store):
    d = SettingsDialog(store, [], lambda _: None)
    assert d.table.isHidden() and not d.empty.isHidden()
    assert not d.edit_button.isEnabled() and not d.remove_button.isEnabled()


def test_loaded_url_with_user_info_is_not_shown(store):
    ep = LocalEndpoint("Old", f"http://user:{KEY}@host/v1", "local")
    d = SettingsDialog(store, [ep], lambda _: None)
    assert KEY not in all_text(d) + all_text(EndpointDialog(ep, []))


def test_one_default_button(dialog):
    buttons = dialog.findChildren(QPushButton)
    assert [b.text() for b in buttons if b.isDefault()] == ["Save"]
    assert not any(b.autoDefault() for b in buttons if b.text() != "Save")
