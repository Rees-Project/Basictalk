"""Tests for app.core.paths. Nothing is created on disk."""
from __future__ import annotations

import sys
from pathlib import Path

import app.core.paths as paths

REPO_ROOT = Path(paths.__file__).resolve().parents[2]


def test_dev_mode_uses_repo_paths(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert paths.is_frozen() is False
    assert paths.models_file() == REPO_ROOT / "app" / "models.json"
    assert paths.data_dir() == REPO_ROOT / "data"


def test_frozen_mode_uses_executable_folder(monkeypatch, tmp_path):
    exe = tmp_path / "Basictalk" / "Basictalk.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    assert paths.is_frozen() is True
    assert paths.models_file() == exe.parent / "models.json"
    assert paths.data_dir() == exe.parent / "data"


def test_frozen_mode_does_not_create_folders(monkeypatch, tmp_path):
    exe = tmp_path / "Basictalk.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    paths.data_dir()
    paths.models_file()
    assert not (tmp_path / "data").exists()


def test_mode_is_read_at_call_time(monkeypatch, tmp_path):
    monkeypatch.delattr(sys, "frozen", raising=False)
    dev = paths.data_dir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "Basictalk.exe"))
    assert paths.data_dir() == tmp_path / "data"
    assert dev == REPO_ROOT / "data"
