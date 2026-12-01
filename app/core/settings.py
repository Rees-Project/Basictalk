"""Local endpoints, font size and local vision marks in data_dir/settings.json. Standard library only.

The file keeps the list of local endpoints under the key local_endpoints.
Other top-level keys stay in the file on save. A damaged file is never
changed on load. On save, a damaged file is copied to settings.json.bad
before the new file is written. Errors never show file content, URLs or keys.
"""
from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any

from app.core.registry import LocalEndpoint, RegistryError, parse_registry
from app.core.storage import _atomic_write

FILE_NAME = "settings.json"
_SOURCE = "settings.json"
_KEY = "local_endpoints"
_FONT_KEY = "font_size"
_VISION_KEY = "local_vision"
FONT_SIZE_MIN = 8
FONT_SIZE_DEFAULT = 10
FONT_SIZE_MAX = 16

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


class SettingsError(ValueError):
    """settings.json is damaged, invalid or cannot be written. The message has no file content."""


class SettingsReadError(SettingsError):
    """The file exists, but Windows did not permit the read. The content can be good."""


def _lock_for(path: Path) -> threading.Lock:
    """Return the one lock that all stores of this file path share."""
    key = str(path.resolve())
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _locks[key] = lock
        return lock


def _vision_pairs(value: Any) -> set[tuple[str, str]]:
    """Return the valid pairs. Only the exact URL and ID match, as in the model list."""
    pairs = set()
    for item in value if isinstance(value, list) else ():
        url, model = (item.get("base_url"), item.get("model")) if isinstance(item, dict) else ("", "")
        if isinstance(url, str) and isinstance(model, str) and url.strip() and model:
            pairs.add((url.strip().rstrip("/"), model))
    return pairs


def font_size_valid(value: Any) -> bool:
    return type(value) is int and FONT_SIZE_MIN <= value <= FONT_SIZE_MAX  # True is not a size


def _check_endpoints(endpoints: Any) -> tuple[LocalEndpoint, ...]:
    """Validate a raw JSON list with the registry rules. Return typed endpoints."""
    try:
        registry = parse_registry(json.dumps({"models": [], _KEY: endpoints}), _SOURCE)
    except RegistryError as exc:
        raise SettingsError(str(exc)) from None
    return registry.local_endpoints


class SettingsStore:
    """Reads and writes the settings in data_dir/settings.json."""

    def __init__(self, data_dir: Path | str) -> None:
        self.data_dir = Path(data_dir)
        self.path = self.data_dir / FILE_NAME
        self._lock = _lock_for(self.path)

    def load_endpoints(self, defaults: tuple[LocalEndpoint, ...]) -> tuple[LocalEndpoint, ...]:
        """Return the saved endpoints. Return defaults when the file or the key is missing."""
        with self._lock:
            data = self._read_object()
        if data is None or _KEY not in data:
            return tuple(defaults)
        return _check_endpoints(data[_KEY])

    def save_endpoints(self, endpoints: tuple[LocalEndpoint, ...] | list[LocalEndpoint]) -> None:
        """Validate and write the endpoint list. Keep the old file when the write fails."""
        items = list(endpoints)
        if not all(isinstance(e, LocalEndpoint) for e in items):
            raise SettingsError("endpoints must be LocalEndpoint objects")
        raw = [{"name": e.name, "base_url": e.base_url, "api_key": e.api_key} for e in items]
        _check_endpoints(raw)

        with self._lock:
            data: dict[str, Any] = {}
            try:
                data = self._read_object() or {}
                if _KEY in data:
                    _check_endpoints(data[_KEY])
            except SettingsReadError:
                raise  # the file can be good: do not replace it
            except SettingsError:
                # Other keys stay in data if only the endpoint list is bad.
                self._copy_damaged()
            data[_KEY] = raw
            self._write(data)

    def load_font_size(self) -> int:
        """Return the saved size. A missing or bad value, or a damaged file, gives the default."""
        try:
            with self._lock:
                data = self._read_object() or {}
        except (ValueError, RecursionError):
            return FONT_SIZE_DEFAULT
        value = data.get(_FONT_KEY)
        return value if font_size_valid(value) else FONT_SIZE_DEFAULT

    def save_font_size(self, size: int) -> None:
        """Write the size. All other keys stay, also a bad endpoint list.

        A damaged file is not replaced: the owner can repair the endpoint list in it.
        """
        if not font_size_valid(size):
            raise SettingsError(
                f"the font size must be {FONT_SIZE_MIN} to {FONT_SIZE_MAX}")
        with self._lock:
            data = self._read_object() or {}
            data[_FONT_KEY] = size
            self._write(data)

    def load_vision(self) -> frozenset[tuple[str, str]]:
        """Return the (server URL, model ID) pairs that the owner marked as "can read images".

        A bad entry is ignored. A missing or damaged file gives no pair, so no image is sent.
        """
        try:
            with self._lock:
                data = self._read_object() or {}
        except (ValueError, RecursionError):
            return frozenset()
        return frozenset(_vision_pairs(data.get(_VISION_KEY)))

    def save_vision(self, url: str, model: str, on: bool) -> None:
        """Mark or unmark one local model. All other keys stay. A damaged file is not replaced."""
        pair = (url.strip().rstrip("/"), model)
        if not all(pair):
            raise SettingsError("a local model needs a server URL and an ID")
        with self._lock:
            data = self._read_object() or {}
            pairs = _vision_pairs(data.get(_VISION_KEY)) - {pair}
            if on:
                pairs.add(pair)
            data[_VISION_KEY] = [{"base_url": u, "model": m} for u, m in sorted(pairs)]
            self._write(data)

    def _write(self, data: dict[str, Any]) -> None:
        """Write the file. Call with the lock."""
        text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            _atomic_write(self.path, text)
        except OSError as exc:
            raise SettingsError(
                f"{self.path}: cannot write file ({type(exc).__name__})"
            ) from None

    def _read_object(self) -> dict[str, Any] | None:
        """Return the file as a dict, or None when the file is missing. Raise SettingsError if damaged."""
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except UnicodeDecodeError:
            raise SettingsError(f"{self.path}: file is not valid UTF-8") from None
        except OSError as exc:
            raise SettingsReadError(
                f"{self.path}: cannot read file ({type(exc).__name__})"
            ) from None
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SettingsError(
                f"{self.path}: bad JSON at line {exc.lineno}, column {exc.colno}"
            ) from None
        if not isinstance(data, dict):
            raise SettingsError(f"{self.path}: top level must be a JSON object")
        return data

    def _copy_damaged(self) -> None:
        """Copy the damaged file to settings.json.bad, or a numbered name when that exists."""
        bad = self.path.with_name(FILE_NAME + ".bad")
        number = 1
        while bad.exists():
            bad = self.path.with_name(f"{FILE_NAME}.bad.{number}")
            number += 1
        try:
            shutil.copyfile(self.path, bad)
        except OSError as exc:
            raise SettingsError(
                f"{self.path}: cannot copy damaged file ({type(exc).__name__})"
            ) from None
