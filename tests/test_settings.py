"""Tests for app/core/settings.py. Offline, tmp_path only."""
from __future__ import annotations

import json
import os

import pytest

from app.core.registry import LocalEndpoint
from app.core.settings import SettingsError, SettingsStore

LAN_URL = "http://192.0.2.10:11434/v1"
DEFAULTS = (LocalEndpoint(name="Default", base_url="http://localhost:11434/v1", api_key="ollama"),)


def ep(name: str = "Lab", url: str = LAN_URL, key: str = "ollama") -> LocalEndpoint:
    return LocalEndpoint(name=name, base_url=url, api_key=key)


def write_settings(tmp_path, data) -> None:
    (tmp_path / "settings.json").write_text(json.dumps(data), encoding="utf-8")


def test_missing_file_returns_defaults(tmp_path):
    store = SettingsStore(tmp_path)
    assert store.load_endpoints(DEFAULTS) == DEFAULTS


def test_missing_key_returns_defaults(tmp_path):
    write_settings(tmp_path, {"other": 1})
    assert SettingsStore(tmp_path).load_endpoints(DEFAULTS) == DEFAULTS


def test_empty_list_is_valid_and_returns_no_endpoints(tmp_path):
    write_settings(tmp_path, {"local_endpoints": []})
    assert SettingsStore(tmp_path).load_endpoints(DEFAULTS) == ()


def test_save_empty_list_then_load_returns_no_endpoints(tmp_path):
    store = SettingsStore(tmp_path)
    store.save_endpoints([])
    assert store.load_endpoints(DEFAULTS) == ()


def test_round_trip(tmp_path):
    store = SettingsStore(tmp_path)
    saved = (ep("Lab"), ep("Desk", "https://example.org:8443/v1", "local"))
    store.save_endpoints(saved)
    assert store.load_endpoints(DEFAULTS) == saved


def test_lan_example_url_round_trip(tmp_path):
    store = SettingsStore(tmp_path)
    store.save_endpoints([ep(url=LAN_URL)])
    loaded = store.load_endpoints(DEFAULTS)
    assert loaded[0].base_url == LAN_URL


def test_other_keys_are_kept_on_save(tmp_path):
    write_settings(tmp_path, {"theme": "dark", "local_endpoints": [], "window": {"width": 900}})
    SettingsStore(tmp_path).save_endpoints([ep()])
    data = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert data["theme"] == "dark"
    assert data["window"] == {"width": 900}
    assert data["local_endpoints"] == [{"name": "Lab", "base_url": LAN_URL, "api_key": "ollama"}]


def test_damaged_json_raises_and_file_is_not_changed(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"local_endpoints": [', encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(SettingsError):
        SettingsStore(tmp_path).load_endpoints(DEFAULTS)
    assert path.read_bytes() == before


def test_not_object_raises(tmp_path):
    write_settings(tmp_path, ["local_endpoints"])
    with pytest.raises(SettingsError, match="JSON object"):
        SettingsStore(tmp_path).load_endpoints(DEFAULTS)


def test_bad_utf8_raises(tmp_path):
    (tmp_path / "settings.json").write_bytes(b'{"local_endpoints": "\xff\xfe"}')
    with pytest.raises(SettingsError, match="UTF-8"):
        SettingsStore(tmp_path).load_endpoints(DEFAULTS)


def test_invalid_key_rejected_on_load_without_value_in_message(tmp_path):
    secret = "sk-live-SECRET123"
    write_settings(tmp_path, {"local_endpoints": [
        {"name": "Lab", "base_url": LAN_URL, "api_key": secret},
    ]})
    with pytest.raises(SettingsError) as info:
        SettingsStore(tmp_path).load_endpoints(DEFAULTS)
    assert "api_key" in str(info.value)
    assert secret not in str(info.value)


def test_invalid_key_rejected_on_save_without_value_in_message(tmp_path):
    secret = "sk-live-SECRET123"
    with pytest.raises(SettingsError) as info:
        SettingsStore(tmp_path).save_endpoints([ep(key=secret)])
    assert secret not in str(info.value)
    assert not (tmp_path / "settings.json").exists()


def test_damaged_file_is_copied_to_bad_on_save(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{not json", encoding="utf-8")
    SettingsStore(tmp_path).save_endpoints([ep()])
    assert (tmp_path / "settings.json.bad").read_text(encoding="utf-8") == "{not json"
    assert SettingsStore(tmp_path).load_endpoints(DEFAULTS) == (ep(),)


def test_two_damaged_copies_get_numbered_names(tmp_path):
    path = tmp_path / "settings.json"
    store = SettingsStore(tmp_path)
    path.write_text("first damage", encoding="utf-8")
    store.save_endpoints([ep()])
    path.write_text("second damage", encoding="utf-8")
    store.save_endpoints([ep("Other")])
    assert (tmp_path / "settings.json.bad").read_text(encoding="utf-8") == "first damage"
    assert (tmp_path / "settings.json.bad.1").read_text(encoding="utf-8") == "second damage"
    assert store.load_endpoints(DEFAULTS) == (ep("Other"),)


def test_failed_replace_keeps_old_file(tmp_path, monkeypatch):
    store = SettingsStore(tmp_path)
    store.save_endpoints([ep("Old")])
    path = tmp_path / "settings.json"
    before = path.read_bytes()

    def fail_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(SettingsError):
        store.save_endpoints([ep("New")])
    monkeypatch.undo()

    assert path.read_bytes() == before
    assert not (tmp_path / "settings.json.tmp").exists()
    assert store.load_endpoints(DEFAULTS) == (ep("Old"),)


def test_second_store_reads_saved_list_after_restart(tmp_path):
    saved = (ep("Lab"), ep("Desk", "http://localhost:1234/v1", "local"))
    SettingsStore(tmp_path).save_endpoints(saved)
    restarted = SettingsStore(tmp_path)
    assert restarted.load_endpoints(DEFAULTS) == saved


def test_stores_for_same_path_share_one_lock(tmp_path):
    assert SettingsStore(tmp_path)._lock is SettingsStore(tmp_path)._lock


def test_read_error_on_save_does_not_replace_the_file(tmp_path, monkeypatch):
    import pytest
    from pathlib import Path
    from app.core.settings import SettingsReadError, SettingsStore

    path = tmp_path / "settings.json"
    path.write_text('{"theme": "dark"}', encoding="utf-8")

    def locked(*args, **kwargs):
        raise PermissionError("locked")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", locked)
        with pytest.raises(SettingsReadError):
            SettingsStore(tmp_path).save_endpoints([])
    assert path.read_text(encoding="utf-8") == '{"theme": "dark"}'
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


def test_bad_endpoint_list_keeps_other_keys_on_save(tmp_path):
    import json
    from app.core.settings import SettingsStore

    path = tmp_path / "settings.json"
    path.write_text('{"theme": "dark", "local_endpoints": 5}', encoding="utf-8")
    SettingsStore(tmp_path).save_endpoints([])
    assert json.loads(path.read_text(encoding="utf-8")) == {"theme": "dark", "local_endpoints": []}
    assert (tmp_path / "settings.json.bad").exists()
