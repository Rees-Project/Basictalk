"""The local_vision key of settings.json."""
import json

import pytest

from app.core.registry import LocalEndpoint
from app.core.settings import SettingsError, SettingsReadError, SettingsStore

URL, OTHER = "http://127.0.0.1:1/v1", "http://127.0.0.1:2/v1"


@pytest.fixture
def store(tmp_path):
    return SettingsStore(tmp_path)


def test_missing_file_has_no_pair(store):
    assert store.load_vision() == frozenset()
    assert not store.path.exists()


def test_on_off_and_exact_match(store):
    store.save_vision(URL + "/", "m", True)
    assert store.load_vision() == {(URL, "m")}
    store.save_vision(OTHER, "m", True)
    store.save_vision(URL, "M", True)
    store.save_vision(URL, "m", True)
    assert store.load_vision() == {(URL, "m"), (OTHER, "m"), (URL, "M")}
    store.save_vision(URL, "m", False)
    assert store.load_vision() == {(OTHER, "m"), (URL, "M")}


def test_each_save_keeps_the_other_keys(store):
    ends = (LocalEndpoint("Desk", URL, "local"),)
    store.save_vision(URL, "m", True)
    store.save_endpoints(ends)
    store.save_font_size(12)
    store.save_vision(OTHER, "n", True)
    assert store.load_endpoints(()) == ends
    assert store.load_font_size() == 12
    assert store.load_vision() == {(URL, "m"), (OTHER, "n")}


@pytest.mark.parametrize("value", [
    None, 1, "x", {}, [1], [None], [[]], [{"base_url": URL}], [{"base_url": URL, "model": 1}],
    [{"base_url": " ", "model": "m"}], [{"base_url": URL, "model": ""}]])
def test_bad_entries_are_ignored(store, value):
    store.path.write_text(json.dumps({"local_vision": value}), encoding="utf-8")
    assert store.load_vision() == frozenset()


def test_a_good_entry_beside_a_bad_one_stays(store):
    good = {"base_url": URL, "model": "m"}
    store.path.write_text(json.dumps({"local_vision": [3, good]}), encoding="utf-8")
    assert store.load_vision() == {(URL, "m")}


@pytest.mark.parametrize("raw", [b"{", b"[]", b"\xff\xfe"])
def test_a_damaged_file_is_not_replaced(store, raw):
    store.path.write_bytes(raw)
    assert store.load_vision() == frozenset()
    with pytest.raises(SettingsError):
        store.save_vision(URL, "m", True)
    assert store.path.read_bytes() == raw


def test_a_locked_file_is_not_replaced(store, monkeypatch):
    store.save_vision(URL, "m", True)
    raw = store.path.read_bytes()

    def fail():
        raise SettingsReadError("no")
    monkeypatch.setattr(store, "_read_object", fail)
    assert store.load_vision() == frozenset()
    with pytest.raises(SettingsReadError):
        store.save_vision(OTHER, "m", True)
    assert store.path.read_bytes() == raw


@pytest.mark.parametrize("url,model", [("", "m"), (" / ", "m"), (URL, "")])
def test_an_empty_pair_is_refused(store, url, model):
    with pytest.raises(SettingsError):
        store.save_vision(url, model, True)
    assert not store.path.exists()
