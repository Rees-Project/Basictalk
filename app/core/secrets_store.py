"""Provider API keys in keys.dat. Windows DPAPI encrypts each key for the user account.

No error, repr or log line contains a key. A cipher or file error is dropped, not
chained: its text or its traceback can hold the key. Plain key text goes to no file.
"""
from __future__ import annotations

import base64
import ctypes
import json
import os
import threading
from ctypes import wintypes
from pathlib import Path
from typing import Any, Protocol

from app.core.storage import _atomic_write

KEY_PROVIDERS = ("anthropic", "openai", "google")
FILE_NAME = "keys.dat"
VERSION = 1
MAX_KEY_CHARS = 1280
_ENTROPY = b"Basictalk.keys.v1:"  # the provider follows, so a blob fits one provider only
_AGAIN = "Enter the key again."
_READ_ERROR = f"Basictalk could not read {FILE_NAME}. Try again."
_WRITE_ERROR = f"Basictalk could not write {FILE_NAME}. The file did not change."

_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


class SecretsError(Exception):
    """A key operation failed. The message never contains a key."""


class Cipher(Protocol):
    def encrypt(self, data: bytes, entropy: bytes) -> bytes: ...

    def decrypt(self, data: bytes, entropy: bytes) -> bytes: ...


class _Blob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.c_void_p)]


class DpapiCipher:
    """CryptProtectData and CryptUnprotectData in the scope of the current user."""

    _UI_FORBIDDEN = 0x1

    def __init__(self) -> None:
        crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        blob = ctypes.POINTER(_Blob)
        self._protect = crypt32.CryptProtectData
        self._protect.argtypes = [blob, wintypes.LPCWSTR, blob, ctypes.c_void_p,
                                  ctypes.c_void_p, wintypes.DWORD, blob]
        self._protect.restype = wintypes.BOOL
        self._unprotect = crypt32.CryptUnprotectData
        self._unprotect.argtypes = [blob, ctypes.c_void_p, blob, ctypes.c_void_p,
                                    ctypes.c_void_p, wintypes.DWORD, blob]
        self._unprotect.restype = wintypes.BOOL
        self._free = kernel32.LocalFree
        self._free.argtypes = [ctypes.c_void_p]
        self._free.restype = ctypes.c_void_p

    def encrypt(self, data: bytes, entropy: bytes) -> bytes:
        return self._call(self._protect, data, entropy)

    def decrypt(self, data: bytes, entropy: bytes) -> bytes:
        return self._call(self._unprotect, data, entropy)

    def _call(self, function: Any, data: bytes, entropy: bytes) -> bytes:
        data_buf = ctypes.create_string_buffer(data, len(data) + 1)
        entropy_buf = ctypes.create_string_buffer(entropy, len(entropy) + 1)
        source = _Blob(len(data), ctypes.addressof(data_buf))
        extra = _Blob(len(entropy), ctypes.addressof(entropy_buf))
        out = _Blob(0, None)
        try:
            if not function(ctypes.byref(source), None, ctypes.byref(extra), None, None,
                            self._UI_FORBIDDEN, ctypes.byref(out)):
                raise OSError(ctypes.get_last_error(), "DPAPI call failed")
            return ctypes.string_at(out.pbData, out.cbData)
        finally:
            ctypes.memset(data_buf, 0, len(data))
            if out.pbData:
                ctypes.memset(out.pbData, 0, out.cbData)
                self._free(out.pbData)


class SecretsStore:
    def __init__(self, data_dir: Path | str, cipher: Cipher | None = None) -> None:
        self._path = Path(data_dir) / FILE_NAME
        self._cipher = cipher if cipher is not None else DpapiCipher()
        name = os.path.normcase(self._path.resolve())
        with _locks_guard:
            self._lock = _locks.setdefault(name, threading.Lock())

    def __repr__(self) -> str:
        return f"SecretsStore({FILE_NAME!r})"

    def get_key(self, provider: str) -> str | None:
        """Return the saved key, or None. Do not show or log the result."""
        _check_provider(provider)
        with self._lock:
            keys, problems = self._load()
        if provider not in keys:
            if None in problems or provider in problems:
                raise SecretsError(f"{FILE_NAME} is damaged. {_AGAIN}")
            return None
        key = None
        try:
            key = self._cipher.decrypt(keys[provider], _entropy(provider)).decode("ascii")
        except Exception:
            pass
        # Raise after the except block, so __context__ stays empty.
        if key is None or _key_problem(key) is not None:
            del key
            raise SecretsError(f"Windows could not decrypt the key. {_AGAIN}")
        return key

    def has_key(self, provider: str) -> bool:
        return self.get_key(provider) is not None

    def save_key(self, provider: str, key: str) -> None:
        """Save a new key or replace the saved key. Spaces at the ends are removed."""
        blob = b""
        problem = _provider_problem(provider)
        if problem is None:
            key = key.strip() if isinstance(key, str) else ""
            problem = _key_problem(key)
        if problem is None:
            try:
                blob = self._cipher.encrypt(key.encode("ascii"), _entropy(provider))
            except Exception:
                problem = "Windows could not encrypt the key. The key is not saved."
        del key  # keep it out of the traceback frame
        if problem is not None:
            raise SecretsError(problem)
        with self._lock:
            keys, problems = self._load()
            keys[provider] = blob
            self._write(keys, bool(problems))

    def remove_key(self, provider: str) -> None:
        """Remove the key, also if Windows cannot decrypt it. No key is not an error.

        A damaged copy can hold the key. Thus, removal makes no copy and deletes all copies.
        """
        _check_provider(provider)
        failed = False
        with self._lock:
            keys, problems = self._load()
            if provider in keys or problems:
                keys.pop(provider, None)
                self._write(keys, False)
            try:
                for copy in self._path.parent.glob(FILE_NAME + ".bad*"):
                    copy.unlink(missing_ok=True)
            except OSError:
                failed = True
        if failed:
            raise SecretsError("Basictalk could not delete an old copy of the keys. Try again.")

    def _load(self) -> tuple[dict[str, bytes], set[str | None]]:
        """Return the blobs and the damaged entries. None in the set: the full file."""
        raw = b""
        failed = missing = False
        try:
            raw = self._path.read_bytes()
        except FileNotFoundError:
            missing = True
        except OSError:
            failed = True
        if failed:
            raise SecretsError(_READ_ERROR)
        if missing:
            return {}, set()
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            return {}, {None}
        if (not isinstance(data, dict) or type(data.get("version")) is not int
                or data["version"] != VERSION or not isinstance(data.get("keys"), dict)):
            return {}, {None}
        keys: dict[str, bytes] = {}
        problems: set[str | None] = set()
        for provider, text in data["keys"].items():
            try:
                keys[provider] = base64.b64decode(text, validate=True)
                if not isinstance(text, str) or not keys[provider]:
                    raise ValueError
            except (ValueError, TypeError):
                keys.pop(provider, None)
                problems.add(provider)
        return keys, problems

    def _write(self, keys: dict[str, bytes], damaged: bool) -> None:
        data = {"version": VERSION,
                "keys": {p: base64.b64encode(b).decode("ascii") for p, b in keys.items()}}
        failed = False
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            if damaged:
                self._keep_damaged_copy()
            _atomic_write(self._path, json.dumps(data, indent=2) + "\n")
        except Exception:
            failed = True
        if failed:
            raise SecretsError(_WRITE_ERROR)

    def _keep_damaged_copy(self) -> None:
        raw = self._path.read_bytes()
        number = 1
        while True:
            suffix = ".bad" if number == 1 else f".bad.{number}"
            target = self._path.with_name(FILE_NAME + suffix)
            try:
                with open(target, "xb") as f:  # never replace an older copy
                    f.write(raw)
                    f.flush()
                    os.fsync(f.fileno())
                return
            except FileExistsError:
                number += 1


def _entropy(provider: str) -> bytes:
    return _ENTROPY + provider.encode("ascii")


def _provider_problem(provider: str) -> str | None:
    # Do not print the value: it can be a key in the wrong argument.
    return None if provider in KEY_PROVIDERS else "Unknown key provider."


def _check_provider(provider: str) -> None:
    problem = _provider_problem(provider)
    if problem is not None:
        raise SecretsError(problem)


def _key_problem(key: str) -> str | None:
    if not key:
        return "The key is empty."
    if len(key) > MAX_KEY_CHARS:
        return f"The key is longer than {MAX_KEY_CHARS} characters."
    if not all("!" <= ch <= "~" for ch in key):
        return "The key contains a space or a character that is not valid in a key."
    return None
