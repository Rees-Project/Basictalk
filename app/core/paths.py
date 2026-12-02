"""Locate models.json and the data folder for development and frozen builds.

Paths are computed when each function runs, so tests can patch sys.frozen
and sys.executable. This module never creates folders.
"""
from __future__ import annotations

import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parents[1]      # .../app
_REPO_ROOT = _APP_DIR.parent                        # repo root


def is_frozen() -> bool:
    """Return True when the app runs from a PyInstaller build."""
    return bool(getattr(sys, "frozen", False))


def base_dir() -> Path:
    """Return the folder that holds models.json and data/ for this run mode."""
    if is_frozen():
        return Path(sys.executable).parent
    return _REPO_ROOT


def models_file() -> Path:
    """Return the path of models.json for this run mode."""
    if is_frozen():
        return base_dir() / "models.json"
    return _APP_DIR / "models.json"


def data_dir() -> Path:
    """Return the path of the data folder for this run mode. Does not create it."""
    return base_dir() / "data"


def icon_file() -> Path:
    """Return the path of the app icon. A frozen build keeps it in the bundle folder."""
    if is_frozen():
        bundle = Path(getattr(sys, "_MEIPASS", base_dir()))
        return bundle / "assets" / "basictalk.ico"
    return _APP_DIR / "assets" / "basictalk.ico"
