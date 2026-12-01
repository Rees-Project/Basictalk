"""Import prompts for the batch queue from a file. No Qt.

Two formats. Both are UTF-8. A byte order mark (BOM) at the start is allowed.

CSV (.csv)
- The first non-blank record is the header row. Column names are case-sensitive.
- Columns: text (required), model, effort, system_prompt, prompt_caching,
  custom_id, files. A column with another name fails the whole file.
- A quoted cell may hold line ends. A record with only empty cells is skipped.
- An unclosed or malformed quote fails the whole file. The message names the line.
- An empty cell takes the default from the caller.
- prompt_caching: true or false.
- files: JSON text. A list of [conversation ID, file name] pairs, for example
  [["2026-11-30_1000_abcd", "notes.txt"]]. A file path is never accepted.

JSONL (.jsonl)
- One JSON object for each line. A blank line is skipped. CRLF line ends are allowed.
- The same keys as the CSV columns. An unknown key is a line error.
- A null value takes the default from the caller.
- prompt_caching: a JSON true or false. Text such as "true" is a line error.
- files: a JSON list of [conversation ID, file name] pairs.

Rules
- parse_file reads the file and writes nothing. It returns the valid rows and the line errors.
- A line error names the line number and the reason. The other lines stay valid.
- A file above MAX_FILE_BYTES, a bad header, an empty file, a file with no
  prompts, or more than MAX_ROWS prompts fails the whole file (ImportFileError).
- model must be an Anthropic model in models.json. effort must be valid for that model.
  A row with no effort uses the default effort. The default must be valid too.
- custom_id must be unique in the file and in the queue.
- import_rows adds the valid rows with one engine call. All or nothing.
  Missing attached files are found at import time, and then no row is added.
"""
from __future__ import annotations

import csv
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from app.core.batches import CUSTOM_ID_RE, PROVIDER, BatchEngine, BatchItem
from app.core.registry import Registry, UnknownModelError
from app.core.storage import check_conversation_id, check_file_name

__all__ = [
    "COLUMNS",
    "ImportDefaults",
    "ImportFileError",
    "ImportRow",
    "ParseResult",
    "RowError",
    "import_rows",
    "parse_file",
]

MB = 1024 * 1024
MAX_FILE_BYTES = 256 * MB  # a larger file fails the whole import
MAX_ROWS = 100_000         # more prompts than this fails the whole import
BOM = b"\xef\xbb\xbf"
COLUMNS = ("text", "model", "effort", "system_prompt", "prompt_caching", "custom_id", "files")


@dataclass(frozen=True)
class ImportDefaults:
    """Values for the cells that are empty or missing."""

    model: str
    effort: str
    system_prompt: str = ""
    prompt_caching: bool = False


@dataclass(frozen=True)
class ImportRow:
    """One checked prompt. Every default is already applied. ``line`` is the first line of the record."""

    line: int
    text: str
    model: str
    effort: str
    system_prompt: str
    prompt_caching: bool
    custom_id: str | None
    files: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class RowError:
    """One refused line. ``reason`` is a short English sentence."""

    line: int
    reason: str


@dataclass
class ParseResult:
    rows: list[ImportRow] = field(default_factory=list)
    errors: list[RowError] = field(default_factory=list)


class ImportFileError(Exception):
    """The whole file cannot be imported. The message says why."""


class _RowFault(Exception):
    """One line is not valid. The message is the reason."""


class _DuplicateKey(ValueError):
    """A JSON object repeats a key."""


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not allowed")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKey(key)
        obj[key] = value
    return obj


def _optional_text(raw: Mapping[str, Any], name: str) -> str | None:
    """Return the text of a cell, or None when the cell is empty or missing."""
    value = raw.get(name)
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise _RowFault(f"{name} must be text.")
    return value


def _flag(raw: Mapping[str, Any], default: bool, from_csv: bool) -> bool:
    value = raw.get("prompt_caching")
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if from_csv and value in ("true", "false"):
        return value == "true"
    raise _RowFault("prompt_caching must be true or false.")


def _file_pairs(decoded: Any) -> tuple[tuple[str, str], ...]:
    """Check the decoded files value: a list of [conversation ID, file name] pairs."""
    if decoded is None:
        return ()
    if not isinstance(decoded, list):
        raise _RowFault("files must be a list of [conversation ID, file name] pairs.")
    pairs: list[tuple[str, str]] = []
    for pair in decoded:
        if isinstance(pair, list) and any(isinstance(v, str) and not _is_utf8(v) for v in pair):
            raise _RowFault("files has an invalid Unicode character.")
        if not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(v, str) for v in pair):
            raise _RowFault("files must be a list of [conversation ID, file name] pairs.")
        try:
            check_conversation_id(pair[0])
            check_file_name(pair[1])
        except ValueError:
            raise _RowFault("files has a bad conversation ID or file name.") from None
        pairs.append((pair[0], pair[1]))
    return tuple(pairs)


def _files(raw: Mapping[str, Any], from_csv: bool) -> tuple[tuple[str, str], ...]:
    value = raw.get("files")
    if value is None or value == "":
        return ()
    if from_csv and isinstance(value, str):
        try:
            value = json.loads(value, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            raise _RowFault("files must be JSON, a list of [conversation ID, file name] pairs.") from None
    return _file_pairs(value)


def _check_row(line: int, raw: Mapping[str, Any], *, from_csv: bool, defaults: ImportDefaults,
               registry: Registry, existing: frozenset[str], seen: set[str]) -> ImportRow:
    """Return the checked row. Raise _RowFault with the reason when the row is not valid."""
    text = raw.get("text")
    if text is None:
        raise _RowFault("The text is missing.")
    if not isinstance(text, str):
        raise _RowFault("The text must be text.")
    if not text.strip():
        raise _RowFault("The text is empty.")
    for name in ("text", "system_prompt"):  # a JSON escape can hold a lone surrogate: it cannot be saved
        value = raw.get(name)
        if isinstance(value, str) and not _is_utf8(value):
            raise _RowFault(f"The {name} has an invalid Unicode character.")
    model = _optional_text(raw, "model") or defaults.model
    try:
        spec = registry.get(PROVIDER, model)
    except UnknownModelError:
        raise _RowFault(f"model {model!r} is not an Anthropic model in models.json.") from None
    effort = _optional_text(raw, "effort") or defaults.effort
    if effort not in spec.efforts:
        raise _RowFault(f"effort {effort!r} is not valid for model {model}.")
    system_prompt = _optional_text(raw, "system_prompt")
    if system_prompt is None:
        system_prompt = defaults.system_prompt
    caching = _flag(raw, defaults.prompt_caching, from_csv)
    custom_id = _optional_text(raw, "custom_id")
    if custom_id is not None:
        if not CUSTOM_ID_RE.fullmatch(custom_id):
            raise _RowFault("custom_id must be 1 to 64 letters, digits, _ or -.")
        if custom_id in existing or custom_id in seen:
            raise _RowFault(f"custom_id {custom_id!r} is a duplicate.")
    return ImportRow(line=line, text=text, model=model, effort=effort, system_prompt=system_prompt,
                     prompt_caching=caching, custom_id=custom_id, files=_files(raw, from_csv))


def _csv_records(text: str) -> Iterator[tuple[int, list[str]]]:
    """Yield (first line, cells) for each record. A quoted cell may span lines."""
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)  # an unclosed quote is an error, not a long cell
    line = 1
    try:
        for record in reader:
            start = line
            line = reader.line_num + 1
            yield start, record
    except csv.Error as exc:
        raise ImportFileError(f"The CSV is not valid at line {line}: {exc}.") from None


def _header_names(cells: list[str]) -> list[str]:
    names: list[str] = []
    for cell in cells:
        try:
            cell.encode("utf-8")
        except UnicodeEncodeError:
            raise ImportFileError("The header is not UTF-8 text.") from None
        names.append(cell.strip())
    if any(name == "" for name in names):
        raise ImportFileError("The header has an empty column name.")
    for name in names:
        if name not in COLUMNS:
            raise ImportFileError(f"The header has an unknown column: {name}.")
    for name in names:
        if names.count(name) > 1:
            raise ImportFileError(f"The header has a duplicate column: {name}.")
    if "text" not in names:
        raise ImportFileError("The header has no text column.")
    return names


def _accept(result: ParseResult, seen: set[str], line: int, make: Any) -> None:
    """Keep the row that ``make`` checks, or record its line error."""
    try:
        row = make()
    except _RowFault as exc:
        result.errors.append(RowError(line, str(exc)))
        return
    if row.custom_id is not None:
        seen.add(row.custom_id)
    result.rows.append(row)


def _parse_csv(data: bytes, defaults: ImportDefaults, registry: Registry,
               existing: frozenset[str]) -> ParseResult:
    text = data.decode("utf-8", errors="surrogateescape")  # a bad byte stays visible for one cell
    old_limit = csv.field_size_limit(MAX_FILE_BYTES)  # a prompt may be longer than the default limit
    try:
        records = _csv_records(text)
        names: list[str] | None = None
        result = ParseResult()
        seen: set[str] = set()
        count = 0
        for line, cells in records:
            if all(cell == "" for cell in cells):
                continue  # a blank record; a cell with only spaces is a line error
            if names is None:
                names = _header_names(cells)
                continue
            count += 1
            if count > MAX_ROWS:
                raise ImportFileError(f"The file has more than {MAX_ROWS} rows.")
            if len(cells) != len(names):
                result.errors.append(RowError(line, f"The row has {len(cells)} cells, the header has {len(names)}."))
                continue
            bad = [n for n, cell in zip(names, cells) if not _is_utf8(cell)]
            if bad:
                result.errors.append(RowError(line, f"The {bad[0]} cell is not UTF-8 text."))
                continue
            raw = dict(zip(names, cells))
            _accept(result, seen, line, lambda: _check_row(
                line, raw, from_csv=True, defaults=defaults, registry=registry,
                existing=existing, seen=seen))
    finally:
        csv.field_size_limit(old_limit)
    if names is None:
        raise ImportFileError("The file is empty.")
    if count == 0:
        raise ImportFileError("The file has no prompts.")
    return result


def _is_utf8(cell: str) -> bool:
    try:
        cell.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _decode_json_line(body: bytes) -> Any:
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        raise _RowFault("The line is not UTF-8 text.") from None
    try:
        return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_no_duplicates)
    except _DuplicateKey as exc:
        raise _RowFault(f"The line has a duplicate key: {exc}.") from None
    except (ValueError, RecursionError):  # RecursionError: the nesting is too deep
        raise _RowFault("The line is not valid JSON.") from None


def _parse_jsonl(data: bytes, defaults: ImportDefaults, registry: Registry,
                 existing: frozenset[str]) -> ParseResult:
    result = ParseResult()
    seen: set[str] = set()
    count = 0
    for line, raw_line in enumerate(data.split(b"\n"), start=1):
        body = raw_line.rstrip(b"\r")
        if not body.strip():
            continue
        count += 1
        if count > MAX_ROWS:
            raise ImportFileError(f"The file has more than {MAX_ROWS} rows.")

        def make(body: bytes = body, line: int = line) -> ImportRow:
            obj = _decode_json_line(body)
            if not isinstance(obj, dict):
                raise _RowFault("The line must be a JSON object.")
            extra = sorted(set(obj) - set(COLUMNS))
            if extra:
                raise _RowFault(f"Unknown field: {extra[0]}.")
            return _check_row(line, obj, from_csv=False, defaults=defaults, registry=registry,
                              existing=existing, seen=seen)

        _accept(result, seen, line, make)
    if count == 0:
        raise ImportFileError("The file has no prompts.")
    return result


def parse_file(path: str | os.PathLike[str], defaults: ImportDefaults, registry: Registry,
               existing_ids: Any) -> ParseResult:
    """Read a .csv or .jsonl file and return its valid rows and line errors. Write nothing.

    ``existing_ids`` holds the custom_id values already in the queue.
    Raise ImportFileError when the whole file cannot be imported.
    """
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix not in (".csv", ".jsonl"):
        raise ImportFileError("The file must be a .csv or .jsonl file.")
    try:
        size = os.stat(file_path).st_size
    except OSError:
        raise ImportFileError("The file cannot be read.") from None
    if size > MAX_FILE_BYTES:
        raise ImportFileError("The file is larger than the 256 MB limit.")
    try:
        with open(file_path, "rb") as f:
            data = f.read(MAX_FILE_BYTES + 1)
    except OSError:
        raise ImportFileError("The file cannot be read.") from None
    if len(data) > MAX_FILE_BYTES:
        raise ImportFileError("The file is larger than the 256 MB limit.")
    if data.startswith(BOM):
        data = data[len(BOM):]
    existing = frozenset(existing_ids)
    if suffix == ".csv":
        return _parse_csv(data, defaults, registry, existing)
    return _parse_jsonl(data, defaults, registry, existing)


def import_rows(engine: BatchEngine, rows: Sequence[ImportRow]) -> list[BatchItem]:
    """Add the rows to the queue with one commit. All or nothing.

    A refused row raises BatchError. Its message names the position in ``rows``, from 1.
    """
    return engine.enqueue_many([
        {"text": r.text, "model": r.model, "effort": r.effort, "system_prompt": r.system_prompt,
         "prompt_caching": r.prompt_caching, "custom_id": r.custom_id, "files": list(r.files)}
        for r in rows
    ])
