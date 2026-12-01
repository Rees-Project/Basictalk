"""Plain-file storage for chat conversations.

Each conversation uses two files in ``<data>/conversations/``:

- ``<id>.txt`` is the readable transcript. A header sits between two ``---``
  lines. Blocks follow the header. The ``.txt`` file is the commit point.
- ``<id>.jsonl`` is the sidecar. It holds one JSON line for each turn. Each line
  has the provider, the model and the raw content blocks. An assistant line
  also has the cache read and cache write token counts, or null.

Attachments live in ``<data>/attachments/<id>/``.

The module uses only the standard library.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import secrets
import shutil
import stat
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

__all__ = [
    "ConversationStore",
    "Conversation",
    "ConversationNotFoundError",
    "DamagedConversationError",
    "Header",
    "InvalidConversationIdError",
    "ReplayTurn",
    "StorageError",
    "Turn",
    "UnsafePathError",
    "check_conversation_id",
    "check_file_name",
    "check_not_link",
    "clean_title",
]

log = logging.getLogger(__name__)

ENCODING = "utf-8"
NEWLINE = "\n"
HEADER_KEYS = (
    "id",
    "title",
    "provider",
    "model",
    "effort",
    "updated_at",
    "system_prompt",
    "prompt_caching",
)
# Written only for a chat with a local server. A file without the line opens.
OPTIONAL_HEADER_KEYS = ("server_url",)
ROLES = ("user", "assistant")
MAX_HEADER_LINES = 40
MAX_HEADER_LINE_BYTES = 1024 * 1024
MAX_ID_TRIES = 100
REPLACE_RETRY_SECONDS = 1.0
REPLACE_RETRY_INTERVAL = 0.05
BAD_COPY_SUFFIX = ".bad"

_ID_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{4}_[0-9a-f]{4}")
_ESCAPE_RE = re.compile(r"\\*=== ")
_USER_RE = re.compile(r"=== USER \| ts: ([^|]*) \| files: (.*) ===")
_THINKING_RE = re.compile(r"=== THINKING \| effort: ([^|]*) ===")
_ASSISTANT_RE = re.compile(
    r"=== ASSISTANT \| model: ([^|]*) \| in: ([0-9]+) \| out: ([0-9]+)"
    r" \| cost: ([0-9]+(?:\.[0-9]+)?|unknown)( \| partial)? ==="
)
_TITLE_BREAK_RE = re.compile(r"[\r\n\x0b\x0c\x85  ]+")
_UNSAFE_VALUE_CHARS = ("|", "\r", "\n")


class StorageError(Exception):
    """Base class for storage errors."""


class InvalidConversationIdError(StorageError, ValueError):
    """The conversation ID does not match the required form."""


class ConversationNotFoundError(StorageError):
    """The conversation files do not exist."""


class DamagedConversationError(StorageError):
    """A conversation file cannot be parsed."""


class UnsafePathError(StorageError):
    """A path is a symbolic link, a junction or another reparse point."""


@dataclass(frozen=True)
class Header:
    """Conversation settings from the header of the ``.txt`` file."""

    id: str
    title: str
    provider: str
    model: str
    effort: str
    updated_at: str
    system_prompt: str
    prompt_caching: bool
    server_url: str = ""


@dataclass
class Turn:
    """One message or one assistant reply.

    For a user turn, ``ts`` and ``files`` apply. For an assistant turn,
    ``thinking``, ``model``, the token counts, ``cost`` and ``partial`` apply.
    ``cache_read_tokens`` and ``cache_write_tokens`` apply to an assistant turn.
    None means the count is not known. ``provider`` and ``raw_content`` come from the sidecar.
    """

    role: str
    text: str
    ts: str = ""
    files: list[str] = field(default_factory=list)
    thinking: str | None = None
    thinking_effort: str = ""
    provider: str = ""
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float | None = None
    partial: bool = False
    raw_content: list[Any] | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None


@dataclass(frozen=True)
class Conversation:
    """A header and all turns of one conversation."""

    header: Header
    turns: list[Turn]


@dataclass(frozen=True)
class ReplayTurn:
    """One turn for an API request.

    ``raw_content`` holds the sidecar blocks. It is ``None`` when the caller
    must send ``text`` instead. A thinking field does not exist on purpose.
    """

    role: str
    text: str
    raw_content: list[Any] | None
    # Stored copies of the files of a user turn. Each path is inside the conversation folder.
    files: tuple[Path, ...] = ()


_MAX_FILE_NAME = 255
_BAD_FILE_NAME_CHARS = frozenset('<>:"/\\|?*')
_RESERVED_FILE_NAMES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})


def check_file_name(name: object) -> str:
    """Return the name if it is one safe file name. Raise ValueError otherwise.

    A name has no path part, no ``..``, no ``:`` (alternate data streams), no
    reserved Windows name, and no trailing dot or space.
    """
    if not isinstance(name, str) or not 1 <= len(name) <= _MAX_FILE_NAME:
        raise ValueError("A file name must have 1 to 255 characters.")
    if name in (".", ".."):
        raise ValueError(f"Bad file name: {name!r}")
    if any(ch in _BAD_FILE_NAME_CHARS or ord(ch) < 32 for ch in name):
        raise ValueError(f"Bad file name: {name!r}")
    if name != name.rstrip(" ."):
        raise ValueError(f"Bad file name: {name!r}")
    if name.split(".")[0].upper() in _RESERVED_FILE_NAMES:
        raise ValueError(f"Reserved file name: {name!r}")
    return name


def check_not_link(path: Path) -> None:
    """Raise UnsafePathError when the path is a symbolic link, a junction or a reparse point.

    A path that does not exist passes.
    """
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return
    reparse = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    if stat.S_ISLNK(info.st_mode) or reparse or path.is_junction():
        raise UnsafePathError(f"A link is not allowed: {path.name}")


def clean_title(title: str) -> str:
    """Return a one-line title. Line breaks become spaces."""
    return _TITLE_BREAK_RE.sub(" ", title).strip()


def check_conversation_id(conv_id: object) -> str:
    """Return the ID if it has the form ``YYYY-MM-DD_HHMM_4hex``. Raise otherwise."""
    if not isinstance(conv_id, str) or _ID_RE.fullmatch(conv_id) is None:
        raise InvalidConversationIdError(f"Invalid conversation ID: {conv_id!r}")
    try:
        datetime.strptime(conv_id[:15], "%Y-%m-%d_%H%M")
    except ValueError as exc:
        raise InvalidConversationIdError(f"Invalid conversation ID: {conv_id!r}") from exc
    return conv_id


def _now() -> datetime:
    return datetime.now().astimezone()


def _now_iso() -> str:
    return _now().isoformat(timespec="seconds")


def _new_suffix() -> str:
    return secrets.token_hex(2)


def _read_text(path: Path) -> str:
    with open(path, encoding=ENCODING, newline=NEWLINE) as f:
        return f.read()


def _tmp_path(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def _replace(src: Path, dst: Path) -> None:
    """Call ``os.replace``. Retry a PermissionError for about REPLACE_RETRY_SECONDS.

    On Windows, another process that has the file open can block the replace.
    """
    deadline = time.monotonic() + REPLACE_RETRY_SECONDS
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(REPLACE_RETRY_INTERVAL)


def _atomic_write(path: Path, text: str) -> None:
    """Write ``text`` to a ``.tmp`` file, then replace ``path``. Keep the old file on error."""
    tmp = _tmp_path(path)
    try:
        with open(tmp, "w", encoding=ENCODING, newline=NEWLINE) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        _replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _check_plain(name: str, value: object) -> str:
    if not isinstance(value, str) or any(ch in value for ch in _UNSAFE_VALUE_CHARS):
        raise ValueError(f"{name} must be one line that has no '|' character.")
    return value


def _check_line(name: str, value: object) -> str:
    if not isinstance(value, str) or "\r" in value or "\n" in value:
        raise ValueError(f"{name} must be one line.")
    return value


def _check_count(name: str, value: object) -> str:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a whole number of zero or more.")
    return str(value)


def _check_optional_count(name: str, value: object) -> int | None:
    """Return None for an unknown count. Otherwise check the count as _check_count does."""
    if value is None:
        return None
    _check_count(name, value)
    return value


def _read_count(value: object) -> int | None:
    """Return a stored count, or None when the value is not a whole number of zero or more."""
    if type(value) is not int or value < 0:
        return None
    return value


def _check_cost(value: float | None) -> str:
    """Return the cost text. None means an unknown cost. Never write 0 for unknown."""
    if value is None:
        return "unknown"
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("cost must be a finite number of zero or more.")
    return f"{float(value):.8f}"


def _escape_line(line: str) -> str:
    return "\\" + line if _ESCAPE_RE.match(line) else line


def _unescape_line(line: str) -> str:
    return line[1:] if _ESCAPE_RE.match(line) else line


def _block(marker: str, body: str) -> str:
    """Return one block. The body lines are escaped. The body ends before the next marker."""
    escaped = NEWLINE.join(_escape_line(line) for line in body.split("\n"))
    return f"{marker}\n{escaped}\n"


def _header_text(header: Header) -> str:
    if not isinstance(header.system_prompt, str):
        raise ValueError("system_prompt must be a string.")
    values = [
        ("id", check_conversation_id(header.id)),
        ("title", clean_title(header.title)),
        ("provider", _check_plain("provider", header.provider)),
        ("model", _check_plain("model", header.model)),
        ("effort", _check_plain("effort", header.effort)),
        ("updated_at", _check_plain("updated_at", header.updated_at)),
        ("system_prompt", json.dumps(header.system_prompt, ensure_ascii=False)),
        ("prompt_caching", "true" if header.prompt_caching else "false"),
    ]
    if header.server_url:
        values.append(("server_url", _check_line("server_url", header.server_url)))
    return "---\n" + "".join(f"{key}: {value}\n" for key, value in values) + "---\n"


def _header_from_lines(lines: list[str], conv_id: str) -> Header:
    values: dict[str, str] = {}
    for line in lines:
        key, sep, value = line.partition(": ")
        known = key in HEADER_KEYS or key in OPTIONAL_HEADER_KEYS
        if not sep or not known or key in values:
            raise DamagedConversationError(f"{conv_id}: bad header line.")
        values[key] = value
    if any(key not in values for key in HEADER_KEYS):
        raise DamagedConversationError(f"{conv_id}: missing header key.")
    if values["id"] != conv_id:
        raise DamagedConversationError(f"{conv_id}: header ID does not match the file name.")
    if values["prompt_caching"] not in ("true", "false"):
        raise DamagedConversationError(f"{conv_id}: bad prompt_caching value.")
    try:
        system_prompt = json.loads(values["system_prompt"])
    except ValueError as exc:
        raise DamagedConversationError(f"{conv_id}: bad system_prompt value.") from exc
    if not isinstance(system_prompt, str):
        raise DamagedConversationError(f"{conv_id}: bad system_prompt value.")
    return Header(
        id=conv_id,
        title=values["title"],
        provider=values["provider"],
        model=values["model"],
        effort=values["effort"],
        updated_at=values["updated_at"],
        system_prompt=system_prompt,
        prompt_caching=values["prompt_caching"] == "true",
        server_url=values.get("server_url", ""),
    )


def _split_text(text: str, conv_id: str) -> tuple[list[str], str]:
    """Return the header field lines and the exact body text after the header."""
    if not text.startswith("---\n"):
        raise DamagedConversationError(f"{conv_id}: missing header.")
    end = text.find("\n---\n", 3)
    if end < 0:
        raise DamagedConversationError(f"{conv_id}: header is not closed.")
    field_text = text[4 : end + 1]
    lines = field_text.split("\n")[:-1] if field_text else []
    return lines, text[end + 5 :]


def _header_line(f: Any) -> str:
    raw = f.readline(MAX_HEADER_LINE_BYTES)
    if not raw.endswith(b"\n"):
        raise DamagedConversationError("header line is cut off or too long.")
    try:
        return raw[:-1].decode(ENCODING)
    except UnicodeDecodeError as exc:
        raise DamagedConversationError("header is not UTF-8.") from exc


def _scan_header(path: Path, conv_id: str) -> Header:
    """Read only the header lines. The body is never read."""
    with open(path, "rb") as f:
        if _header_line(f) != "---":
            raise DamagedConversationError(f"{conv_id}: missing header.")
        lines: list[str] = []
        while True:
            line = _header_line(f)
            if line == "---":
                break
            if len(lines) >= MAX_HEADER_LINES:
                raise DamagedConversationError(f"{conv_id}: header is too long.")
            lines.append(line)
    return _header_from_lines(lines, conv_id)


def _parse_files(raw: str, conv_id: str) -> list[str]:
    try:
        files = json.loads(raw)
    except ValueError as exc:
        raise DamagedConversationError(f"{conv_id}: bad files value.") from exc
    if not isinstance(files, list) or not all(isinstance(name, str) for name in files):
        raise DamagedConversationError(f"{conv_id}: bad files value.")
    return files


def _parse_body(body: str, conv_id: str) -> list[Turn]:
    """Parse the blocks after the header. Each turn is one USER block or one THINKING and ASSISTANT pair."""
    if body == "":
        return []
    if not body.endswith("\n"):
        raise DamagedConversationError(f"{conv_id}: body does not end with a line break.")
    # The last element is the empty string after the final line break.
    lines = body.split("\n")[:-1]
    blocks: list[tuple[str, list[str]]] = []
    for line in lines:
        if line.startswith("=== "):
            blocks.append((line, []))
        elif blocks:
            blocks[-1][1].append(line)
        else:
            raise DamagedConversationError(f"{conv_id}: text before the first block.")

    turns: list[Turn] = []
    pending: tuple[str, str] | None = None
    for marker, raw_lines in blocks:
        if not raw_lines:
            raise DamagedConversationError(f"{conv_id}: empty block.")
        text = NEWLINE.join(_unescape_line(line) for line in raw_lines)

        match = _USER_RE.fullmatch(marker)
        if match:
            if pending is not None:
                raise DamagedConversationError(f"{conv_id}: thinking block has no reply.")
            files = _parse_files(match[2], conv_id)
            turns.append(Turn(role="user", text=text, ts=match[1], files=files))
            continue

        match = _THINKING_RE.fullmatch(marker)
        if match:
            if pending is not None:
                raise DamagedConversationError(f"{conv_id}: thinking block has no reply.")
            pending = (match[1], text)
            continue

        match = _ASSISTANT_RE.fullmatch(marker)
        if match:
            thinking_effort, thinking = pending if pending is not None else ("", None)
            pending = None
            turns.append(
                Turn(
                    role="assistant",
                    text=text,
                    model=match[1],
                    input_tokens=int(match[2]),
                    output_tokens=int(match[3]),
                    cost=None if match[4] == "unknown" else float(match[4]),
                    partial=match[5] is not None,
                    thinking=thinking,
                    thinking_effort=thinking_effort,
                )
            )
            continue

        raise DamagedConversationError(f"{conv_id}: unknown block marker.")

    if pending is not None:
        raise DamagedConversationError(f"{conv_id}: thinking block has no reply.")
    return turns


def _turn_text(turn: Turn) -> str:
    """Return the block text for one turn. Raise ValueError for invalid values."""
    if turn.role not in ROLES or not isinstance(turn.text, str):
        raise ValueError("A turn needs a role of user or assistant and a text.")
    if turn.role == "user":
        if turn.thinking is not None or turn.partial:
            raise ValueError("A user turn cannot hold thinking or a partial mark.")
        files = list(turn.files)
        if not all(isinstance(name, str) for name in files):
            raise ValueError("files must be a list of strings.")
        marker = (
            f"=== USER | ts: {_check_plain('ts', turn.ts)}"
            f" | files: {json.dumps(files, ensure_ascii=False)} ==="
        )
        return _block(marker, turn.text)

    parts: list[str] = []
    if turn.thinking is not None:
        if not isinstance(turn.thinking, str):
            raise ValueError("thinking must be a string.")
        effort = _check_plain("effort", turn.thinking_effort)
        parts.append(_block(f"=== THINKING | effort: {effort} ===", turn.thinking))
    partial = " | partial" if turn.partial else ""
    marker = (
        f"=== ASSISTANT | model: {_check_plain('model', turn.model)}"
        f" | in: {_check_count('input_tokens', turn.input_tokens)}"
        f" | out: {_check_count('output_tokens', turn.output_tokens)}"
        f" | cost: {_check_cost(turn.cost)}{partial} ==="
    )
    parts.append(_block(marker, turn.text))
    return "".join(parts)


def _sidecar_line(seq: int, turn: Turn) -> str:
    """Return one JSON line for a turn. A partial turn stores no raw blocks.

    Its text stays in the ``.txt`` file. Replay sends that text.
    """
    if turn.raw_content is not None and not isinstance(turn.raw_content, list):
        raise ValueError("raw_content must be a list of blocks or None.")
    content = None if turn.partial else turn.raw_content
    row = {
        "seq": seq,
        "role": turn.role,
        "provider": _check_plain("provider", turn.provider),
        "model": _check_plain("model", turn.model),
        "partial": bool(turn.partial),
        "content": content,
    }
    if turn.role == "assistant":
        row["cache_read_tokens"] = _check_optional_count("cache_read_tokens", turn.cache_read_tokens)
        row["cache_write_tokens"] = _check_optional_count("cache_write_tokens", turn.cache_write_tokens)
    try:
        return json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise ValueError("raw_content must hold JSON data only.") from exc


def _parse_row(line: str) -> dict[str, Any] | None:
    try:
        row = json.loads(line)
    except ValueError:
        return None
    if not isinstance(row, dict):
        return None
    seq = row.get("seq")
    if type(seq) is not int or seq < 1:
        return None
    if row.get("role") not in ROLES:
        return None
    if not isinstance(row.get("provider"), str) or not isinstance(row.get("model"), str):
        return None
    if not isinstance(row.get("partial"), bool):
        return None
    content = row.get("content")
    if content is not None and not isinstance(content, list):
        return None
    return row


def _load_sidecar(path: Path) -> dict[int, dict[str, Any]] | None:
    """Return the rows by sequence number. Return None if the file is missing or damaged."""
    try:
        text = _read_text(path)
    except FileNotFoundError:
        return None
    except UnicodeDecodeError:
        return None
    if text and not text.endswith("\n"):
        return None
    rows: dict[int, dict[str, Any]] = {}
    for line in text.split("\n")[:-1]:
        row = _parse_row(line)
        if row is None or row["seq"] in rows:
            return None
        rows[row["seq"]] = row
    return rows


def _row_at(sidecar: dict[int, dict[str, Any]] | None, index: int) -> dict[str, Any] | None:
    return None if sidecar is None else sidecar.get(index)


def _sidecar_plan(path: Path, count: int) -> tuple[list[str], bool]:
    """Return the valid rows for turns 1 to ``count``, and whether the file is damaged.

    A missing file means no rows. Any other OSError propagates, so the
    caller stops before it writes. A row with seq above ``count`` is an
    orphan from a crash. It is not damage.
    """
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return [], False
    if not data:
        return [], False
    damaged = not data.endswith(b"\n")
    kept: dict[int, str] = {}
    for raw in data.split(b"\n")[:-1]:
        try:
            line = raw.decode(ENCODING)
        except UnicodeDecodeError:
            damaged = True
            continue
        row = _parse_row(line)
        if row is None:
            damaged = True
            continue
        if row["seq"] > count:
            continue
        if row["seq"] in kept:
            damaged = True
            continue
        kept[row["seq"]] = line
    return [kept[seq] + "\n" for seq in sorted(kept)], damaged


def _keep_damaged_copy(path: Path) -> Path:
    """Copy a damaged sidecar to ``<name>.bad``, or ``<name>.bad.N``. Never overwrite a copy."""
    data = path.read_bytes()
    number = 0
    while True:
        suffix = BAD_COPY_SUFFIX if number == 0 else f"{BAD_COPY_SUFFIX}.{number}"
        target = path.with_name(path.name + suffix)
        try:
            with open(target, "xb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
        except FileExistsError:
            number += 1
            continue
        return target


class ConversationStore:
    """Read and write conversations in a data folder.

    Each conversation has its own lock. Every public method that takes a
    conversation ID checks the ID first.
    """

    def __init__(self, data_dir: str | os.PathLike[str]) -> None:
        self._root = Path(data_dir)
        self._dir = self._root / "conversations"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._registry_lock = threading.Lock()
        self._locks: dict[str, threading.Lock] = {}

    # Paths and locks

    def _txt(self, conv_id: str) -> Path:
        return self._dir / f"{conv_id}.txt"

    def _jsonl(self, conv_id: str) -> Path:
        return self._dir / f"{conv_id}.jsonl"

    def _lock(self, conv_id: str) -> threading.Lock:
        with self._registry_lock:
            lock = self._locks.get(conv_id)
            if lock is None:
                lock = threading.Lock()
                self._locks[conv_id] = lock
            return lock

    def attachments_dir(self, conv_id: str) -> Path:
        """Return the attachment folder of a conversation. The folder may not exist."""
        check_conversation_id(conv_id)
        return self._root / "attachments" / conv_id

    @property
    def data_dir(self) -> Path:
        """Return the data folder of this store."""
        return self._root

    def attachment_file(self, conv_id: str, name: str) -> Path:
        """Return the path of one stored file. Raise DamagedConversationError for a bad name or a link."""
        check_conversation_id(conv_id)
        return self._attachment_path(conv_id, name)

    def _attachment_path(self, conv_id: str, name: str) -> Path:
        """Return the path of one stored file. The ``.txt`` file is plain text, so check every part.

        Raise DamagedConversationError for a bad name or a link. A missing file
        gives its path anyway: the caller reports the missing file.
        """
        try:
            check_file_name(name)
        except ValueError as exc:
            raise DamagedConversationError(f"{conv_id}: bad file name in a turn.") from exc
        folder = self.attachments_dir(conv_id)
        try:
            check_not_link(self._root / "attachments")
            check_not_link(folder)
            path = folder / name
            check_not_link(path)
        except UnsafePathError as exc:
            raise DamagedConversationError(f"{conv_id}: {exc}") from exc
        return path

    def _read_txt(self, conv_id: str) -> str:
        try:
            return _read_text(self._txt(conv_id))
        except FileNotFoundError as exc:
            raise ConversationNotFoundError(f"No conversation {conv_id}.") from exc
        except UnicodeDecodeError as exc:
            raise DamagedConversationError(f"{conv_id}: file is not UTF-8.") from exc

    def _load(self, conv_id: str) -> tuple[Header, list[Turn], dict[int, dict[str, Any]] | None]:
        """Read the header, the turns and the sidecar rows. Call with the lock held."""
        text = self._read_txt(conv_id)
        lines, body = _split_text(text, conv_id)
        header = _header_from_lines(lines, conv_id)
        turns = _parse_body(body, conv_id)
        sidecar = _load_sidecar(self._jsonl(conv_id))
        for index, turn in enumerate(turns, start=1):
            row = _row_at(sidecar, index)
            if row is None or row["role"] != turn.role:
                continue
            turn.provider = row["provider"]
            turn.raw_content = row["content"]
            if turn.role == "user":
                turn.model = row["model"]
            else:
                turn.cache_read_tokens = _read_count(row.get("cache_read_tokens"))
                turn.cache_write_tokens = _read_count(row.get("cache_write_tokens"))
        return header, turns, sidecar

    # Create, list and read

    def create(
        self,
        *,
        title: str = "",
        provider: str,
        model: str,
        effort: str = "",
        system_prompt: str = "",
        prompt_caching: bool = False,
        server_url: str = "",
    ) -> Header:
        """Create an empty conversation and return its header."""
        now = _now()
        conv_id = self._reserve_id(now)
        header = Header(
            id=conv_id,
            title=clean_title(title),
            provider=provider,
            model=model,
            effort=effort,
            updated_at=now.isoformat(timespec="seconds"),
            system_prompt=system_prompt,
            prompt_caching=bool(prompt_caching),
            server_url=server_url,
        )
        try:
            with self._lock(conv_id):
                _atomic_write(self._txt(conv_id), _header_text(header))
        except BaseException:
            self._txt(conv_id).unlink(missing_ok=True)
            raise
        return header

    def _reserve_id(self, now: datetime) -> str:
        stamp = now.strftime("%Y-%m-%d_%H%M")
        for _ in range(MAX_ID_TRIES):
            conv_id = f"{stamp}_{_new_suffix()}"
            if self._try_reserve(conv_id):
                return conv_id
        raise StorageError("Could not find a free conversation ID.")

    def _try_reserve(self, conv_id: str) -> bool:
        if self._jsonl(conv_id).exists() or (self._root / "attachments" / conv_id).exists():
            return False
        try:
            fd = os.open(self._txt(conv_id), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        os.close(fd)
        return True

    def list_headers(self) -> list[Header]:
        """Return the headers of all valid conversations, newest first. No message body is read."""
        headers: list[Header] = []
        for path in self._dir.glob("*.txt"):
            conv_id = path.stem
            try:
                check_conversation_id(conv_id)
            except InvalidConversationIdError:
                log.warning("Skipping a file with a bad name: %s", path.name)
                continue
            try:
                with self._lock(conv_id):
                    headers.append(_scan_header(path, conv_id))
            except (StorageError, OSError):
                log.warning("Skipping a damaged conversation file: %s", path.name)
        headers.sort(key=lambda header: header.id, reverse=True)
        return headers

    def read(self, conv_id: str) -> Conversation:
        """Return the header and all turns. Raw blocks are set where the sidecar has them."""
        check_conversation_id(conv_id)
        with self._lock(conv_id):
            header, turns, _ = self._load(conv_id)
        return Conversation(header=header, turns=turns)

    # Write

    def append_turns(self, conv_id: str, turns: list[Turn]) -> Header:
        """Add turns to the end of a conversation and return the new header.

        The sidecar is written first. The ``.txt`` file is written last.
        """
        check_conversation_id(conv_id)
        turns = list(turns)
        now = _now_iso()
        with self._lock(conv_id):
            text = self._read_txt(conv_id)
            lines, body = _split_text(text, conv_id)
            header = _header_from_lines(lines, conv_id)
            if not turns:
                return header
            count = len(_parse_body(body, conv_id))
            blocks: list[str] = []
            rows: list[str] = []
            for offset, turn in enumerate(turns, start=1):
                if turn.role == "user" and not turn.ts:
                    turn = replace(turn, ts=now)
                blocks.append(_turn_text(turn))
                rows.append(_sidecar_line(count + offset, turn))
            new_header = replace(header, updated_at=now)
            kept, damaged = _sidecar_plan(self._jsonl(conv_id), count)
            if damaged:
                _keep_damaged_copy(self._jsonl(conv_id))
            _atomic_write(self._jsonl(conv_id), "".join(kept) + "".join(rows))
            _atomic_write(
                self._txt(conv_id),
                _header_text(new_header) + body + "".join(blocks),
            )
        return new_header

    def rename(self, conv_id: str, title: str) -> Header:
        """Change the title and return the new header."""
        return self._update(conv_id, title=clean_title(title))

    def update_settings(
        self,
        conv_id: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        effort: str | None = None,
        system_prompt: str | None = None,
        prompt_caching: bool | None = None,
        server_url: str | None = None,
    ) -> Header:
        """Change the settings that are not None. An empty server URL removes its line."""
        changes = {
            "provider": provider,
            "model": model,
            "effort": effort,
            "system_prompt": system_prompt,
            "prompt_caching": prompt_caching,
            "server_url": server_url,
        }
        return self._update(conv_id, **{k: v for k, v in changes.items() if v is not None})

    def _update(self, conv_id: str, **changes: Any) -> Header:
        check_conversation_id(conv_id)
        now = _now_iso()
        with self._lock(conv_id):
            text = self._read_txt(conv_id)
            lines, body = _split_text(text, conv_id)
            header = replace(_header_from_lines(lines, conv_id), updated_at=now, **changes)
            _atomic_write(self._txt(conv_id), _header_text(header) + body)
        return header

    def delete(self, conv_id: str) -> None:
        """Remove all files of a conversation. The ``.txt`` file goes last.

        If a step fails, the ``.txt`` file stays. A second call can then finish the delete.
        """
        check_conversation_id(conv_id)
        with self._lock(conv_id):
            txt = self._txt(conv_id)
            if not txt.exists():
                raise ConversationNotFoundError(f"No conversation {conv_id}.")
            attachments = self.attachments_dir(conv_id)
            if attachments.exists():
                shutil.rmtree(attachments)
            sidecar = self._jsonl(conv_id)
            copies = list(self._dir.glob(f"{conv_id}.jsonl{BAD_COPY_SUFFIX}*"))
            for path in (sidecar, _tmp_path(sidecar), _tmp_path(txt), *copies):
                path.unlink(missing_ok=True)
            txt.unlink()

    # Replay

    def replay(self, conv_id: str, provider: str, model: str) -> list[ReplayTurn]:
        """Return the turns for an API request to the given provider and model.

        A turn keeps its raw blocks only when the sidecar row exists, matches the
        role, and has the same provider and model. Every other turn is text only.
        THINKING text is never returned.
        """
        check_conversation_id(conv_id)
        with self._lock(conv_id):
            _, turns, sidecar = self._load(conv_id)
        result: list[ReplayTurn] = []
        for index, turn in enumerate(turns, start=1):
            raw: list[Any] | None = None
            row = _row_at(sidecar, index)
            if (
                row is not None
                and not row["partial"]
                and row["role"] == turn.role
                and row["provider"] == provider
                and row["model"] == model
            ):
                raw = row["content"] or None
            # Files are provider neutral. They replay for every provider and model.
            files: tuple[Path, ...] = ()
            if turn.role == "user":
                files = tuple(self._attachment_path(conv_id, name) for name in turn.files)
            result.append(ReplayTurn(role=turn.role, text=turn.text, raw_content=raw, files=files))
        return result
