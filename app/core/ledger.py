"""Append-only usage ledger in a UTF-8 CSV file.

Standard library only. The app writes the header once, when the file is new
or empty. Each row is one request. A cost of None is written as a blank cell.

Judgment calls:
- Each record is one physical line. CR and LF in text fields become spaces.
- Each line is parsed alone with csv in strict mode. A cut line never joins
  the next line.
- A last line without a line end is a damaged row and is skipped. Before the
  next append, the app adds ",#cut" and a line end to that line. The extra
  cell makes the cut row invalid for every later read.
- Damaged rows count as skipped for every provider filter, because their
  provider is not known.
- A file with a wrong header raises LedgerError. The app does not repair it.
- A file that holds only a cut part of the header has no rows. The next
  append writes the full header through a tmp file. total_spend counts it as zero.
- One threading lock exists for each file path. All Ledger objects that use
  the same path share that lock.
"""
from __future__ import annotations

import csv
import io
import os
import threading
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from app.core.costs import Usage

COLUMNS = (
    "timestamp",
    "conv_id",
    "provider",
    "requested_model",
    "replied_model",
    "effort",
    "input_tokens",
    "cache_write_5m_tokens",
    "cache_write_1h_tokens",
    "cache_write_30m_tokens",
    "cache_write_12h_tokens",
    "cache_read_tokens",
    "output_tokens",
    "batch",
    "partial",
    "estimated",
    "batch_id",
    "custom_id",
    "cost_usd",
)
_HEADER_LINE = ",".join(COLUMNS) + "\n"
_HEADER_BYTES = _HEADER_LINE.encode("utf-8")
# Added after a cut last line, so that the cut line has a wrong cell count.
_CUT_MARK = ",#cut\n"
_TEXT_FIELDS = ("conv_id", "provider", "requested_model", "replied_model", "effort",
                "batch_id", "custom_id")
_COUNT_FIELDS = ("input_tokens", "cache_write_5m_tokens", "cache_write_1h_tokens",
                 "cache_write_30m_tokens", "cache_write_12h_tokens", "cache_read_tokens",
                 "output_tokens")
_FLAG_FIELDS = ("batch", "partial", "estimated")

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


class LedgerError(ValueError):
    """The ledger file has a header that this app does not write."""


def _lock_for(path: Path) -> threading.Lock:
    """Return the one lock for this file path. Windows paths ignore case, so the key ignores it."""
    key = os.path.normcase(os.path.abspath(path))
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[key] = lock
        return lock


@dataclass(frozen=True)
class LedgerEntry:
    """One request to record. timestamp is ISO 8601 text with a UTC offset."""

    timestamp: str
    conv_id: str
    provider: str
    requested_model: str
    replied_model: str
    effort: str
    usage: Usage
    batch: bool = False
    partial: bool = False
    estimated: bool = False
    batch_id: str = ""
    custom_id: str = ""
    cost_usd: Decimal | None = None


@dataclass(frozen=True)
class SpendSummary:
    """Result of Ledger.total_spend. Blank-cost rows add nothing to total."""

    total: Decimal
    skipped_rows: int
    blank_cost_rows: int


def _fields(entry: LedgerEntry) -> list[str]:
    """Check an entry and return its cells in column order."""
    try:
        when = datetime.fromisoformat(entry.timestamp)
    except (TypeError, ValueError):
        raise ValueError(f"timestamp must be ISO 8601 text, got {entry.timestamp!r}") from None
    if when.tzinfo is None:
        raise ValueError("timestamp must include a UTC offset")
    if "\r" in entry.timestamp or "\n" in entry.timestamp:
        raise ValueError("timestamp must not contain line breaks")
    texts: dict[str, str] = {}
    for name in _TEXT_FIELDS:
        value = getattr(entry, name)
        if not isinstance(value, str):
            raise ValueError(f"{name} must be text")
        texts[name] = _one_line(value)
    if not entry.provider:
        raise ValueError("provider must not be empty")
    if not isinstance(entry.usage, Usage):
        raise ValueError("usage must be a Usage")
    for name in _FLAG_FIELDS:
        if not isinstance(getattr(entry, name), bool):
            raise ValueError(f"{name} must be true or false")
    cost = entry.cost_usd
    if cost is not None:
        if not isinstance(cost, Decimal) or not cost.is_finite() or cost < 0:
            raise ValueError("cost_usd must be a finite, non-negative Decimal or None")
    u = entry.usage
    counts = [u.uncached_input, u.cache_write_5m, u.cache_write_1h, u.cache_write_30m,
              u.cache_write_12h, u.cache_read, u.output]
    return [
        entry.timestamp,
        texts["conv_id"],
        texts["provider"],
        texts["requested_model"],
        texts["replied_model"],
        texts["effort"],
        *[str(c) for c in counts],
        _flag(entry.batch),
        _flag(entry.partial),
        _flag(entry.estimated),
        texts["batch_id"],
        texts["custom_id"],
        "" if cost is None else format(cost, "f"),
    ]


def _one_line(value: str) -> str:
    """Replace CR and LF with a space, so that one record stays on one physical line."""
    return value.replace("\r", " ").replace("\n", " ")


def _flag(value: bool) -> str:
    return "true" if value else "false"


def _parse_line(raw: bytes) -> tuple[str, Decimal | None] | None:
    """Parse one physical line (without its line end) alone. Return None when damaged."""
    try:
        row = next(csv.reader([raw.decode("utf-8", errors="replace")], strict=True), [])
    except csv.Error:
        return None
    return _parse_row(row)


def _parse_row(row: list[str]) -> tuple[str, Decimal | None] | None:
    """Return (provider, cost) for a valid row, or None for a damaged row."""
    if len(row) != len(COLUMNS):
        return None
    cells = dict(zip(COLUMNS, row))
    try:
        when = datetime.fromisoformat(cells["timestamp"])
    except ValueError:
        return None
    if when.tzinfo is None or not cells["provider"]:
        return None
    for name in _COUNT_FIELDS:
        text = cells[name]
        if not (text.isascii() and text.isdigit()):
            return None
    for name in _FLAG_FIELDS:
        if cells[name] not in ("true", "false"):
            return None
    text = cells["cost_usd"]
    if text == "":
        return cells["provider"], None
    try:
        cost = Decimal(text)
    except InvalidOperation:
        return None
    if not cost.is_finite() or cost < 0:
        return None
    return cells["provider"], cost


class Ledger:
    """Append and total the usage rows of one CSV file."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = _lock_for(self.path)

    def append(self, entry: LedgerEntry) -> None:
        """Add one row. Write the header first when the file is new or empty."""
        fields = _fields(entry)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            needs_header, needs_newline, cut_header = self._inspect()
            if cut_header:
                self._rewrite_header()
                needs_header = False
            buf = io.StringIO()
            writer = csv.writer(buf, lineterminator="\n")
            if needs_newline:
                buf.write(_CUT_MARK)  # mark the cut last line as damaged, then end it
            if needs_header:
                writer.writerow(COLUMNS)
            writer.writerow(fields)
            with open(self.path, "a", encoding="utf-8", newline="") as f:
                f.write(buf.getvalue())
                f.flush()
                os.fsync(f.fileno())

    def _inspect(self) -> tuple[bool, bool, bool]:
        """Return (needs_header, needs_newline, cut_header). Lock held.

        Raise LedgerError on a wrong header. A file shorter than the header
        that is a prefix of it is a cut header: it has no rows.
        """
        if not self.path.exists() or self.path.stat().st_size == 0:
            return True, False, False
        with open(self.path, "rb") as f:
            head = f.read(len(_HEADER_BYTES))
            if len(head) < len(_HEADER_BYTES) and _HEADER_BYTES.startswith(head):
                return False, False, True
            if head != _HEADER_BYTES:
                raise LedgerError(f"{self.path}: header does not match the usage ledger columns")
            f.seek(-1, os.SEEK_END)
            last = f.read(1)
        return False, last != b"\n", False

    def _rewrite_header(self) -> None:
        """Replace the file with a full header only. Use a tmp file and os.replace. Lock held."""
        tmp = self.path.with_name(self.path.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(_HEADER_BYTES)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)

    def has_batch_entry(self, batch_id: str, custom_id: str) -> bool:
        """Return True when a valid row has this batch ID and custom ID. A damaged row never counts."""
        with self._lock:
            if not self.path.exists():
                return False
            with open(self.path, "rb") as f:
                for index, raw in enumerate(f):
                    if index == 0 or not raw.endswith(b"\n"):
                        continue  # the header, or a line cut before its line end
                    try:
                        row = next(csv.reader([raw[:-1].decode("utf-8", errors="replace")], strict=True), [])
                    except csv.Error:
                        continue
                    if _parse_row(row) is None:
                        continue
                    cells = dict(zip(COLUMNS, row))
                    if cells["batch_id"] == batch_id and cells["custom_id"] == custom_id:
                        return True
            return False

    def total_spend(self, provider: str | None = None) -> SpendSummary:
        """Sum cost_usd for all valid rows, or for one provider. A missing file gives zero."""
        zero = Decimal("0")
        with self._lock:
            if not self.path.exists():
                return SpendSummary(zero, 0, 0)
            total = zero
            skipped = 0
            blank = 0
            with open(self.path, "rb") as f:
                for index, raw in enumerate(f):  # binary iteration splits on b"\n" only
                    if index == 0:
                        if raw == _HEADER_BYTES:
                            continue
                        if _HEADER_BYTES.startswith(raw):
                            return SpendSummary(zero, 0, 0)  # cut header: no rows
                        raise LedgerError(
                            f"{self.path}: header does not match the usage ledger columns")
                    if not raw.endswith(b"\n"):
                        skipped += 1  # the last line was cut before its line end
                        continue
                    parsed = _parse_line(raw[:-1])
                    if parsed is None:
                        skipped += 1
                        continue
                    row_provider, cost = parsed
                    if provider is not None and row_provider != provider:
                        continue
                    if cost is None:
                        blank += 1
                    else:
                        total += cost
            return SpendSummary(total, skipped, blank)
