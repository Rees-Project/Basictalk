"""The optional server_url line of the chat header."""
import pytest

from app.core.storage import ConversationStore, DamagedConversationError

URL = "http://127.0.0.1:1/v1"


@pytest.fixture
def store(tmp_path):
    return ConversationStore(tmp_path)


def make(store, **kw):
    return store.create(title="t", provider="local", model="m", effort="off", **kw).id


def text(store, conv):
    return store._txt(conv).read_text(encoding="utf-8")


def test_no_url_writes_no_line(store):
    conv = make(store)
    assert "server_url" not in text(store, conv)
    assert store.read(conv).header.server_url == ""


def test_url_survives_rename_settings_and_scan(store):
    conv = make(store, server_url=URL)
    store.rename(conv, "new")
    store.update_settings(conv, effort="off")
    assert store.read(conv).header.server_url == URL
    assert store.list_headers()[0].server_url == URL


def test_empty_url_removes_the_line(store):
    conv = make(store, server_url=URL)
    store.update_settings(conv, server_url="")
    assert "server_url" not in text(store, conv)


@pytest.mark.parametrize("bad", ["a\nb", "a\rb"])
def test_line_break_is_refused(store, bad):
    with pytest.raises(ValueError):
        make(store, server_url=bad)
    assert store.list_headers() == []


def test_pipe_is_kept(store):
    assert store.read(make(store, server_url=URL + "?a|b")).header.server_url == URL + "?a|b"


@pytest.mark.parametrize("old,new", [(f"server_url: {URL}\n", f"server_url: {URL}\n" * 2),
                                     ("model: m\n", "")])
def test_second_line_and_missing_key_are_damaged(store, old, new):
    conv = make(store, server_url=URL)
    store._txt(conv).write_bytes(text(store, conv).replace(old, new).encode())
    with pytest.raises(DamagedConversationError):
        store.read(conv)
