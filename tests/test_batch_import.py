"""Tests for app.core.batch_import. Offline: no API, no Qt, temporary data folders.

TEST_KEY is a fake value. Each test writes its files under pytest's temporary folder.
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Iterator
from unittest.mock import patch

import pytest

from app.core import batch_import
from app.core.batch_import import ImportDefaults, ImportFileError, import_rows, parse_file
from app.core.batches import BatchEngine, BatchError
from app.core.files import AttachmentStore
from app.core.ledger import Ledger
from app.core.registry import parse_registry
from app.core.storage import ConversationStore

TEST_KEY = "test-key-not-real-import-0001"
HAIKU = "claude-haiku-5-5"
MODEL = {
    "provider": "anthropic", "id": HAIKU, "label": "Haiku test",
    "input_per_mtok": 0.1, "output_per_mtok": 0.5, "cache_read_per_mtok": 0.01,
    "cache_write_per_mtok": {"5m": 0.125, "1h": 0.2}, "price_tiers": [],
    "efforts": ["low", "medium"], "default_effort": "medium", "thinking_always_on": True,
}
REGISTRY = parse_registry(json.dumps({"models": [MODEL]}))
DEFAULTS = ImportDefaults(model=HAIKU, effort="medium", system_prompt="Default rules.")
BOM = b"\xef\xbb\xbf"
COLUMNS = ["text", "model", "effort", "system_prompt", "prompt_caching", "custom_id", "files"]
GOOD = ["Good one", "", "", "", "", "", ""]
GOOD_TWO = ["Good two", "", "", "", "", "", ""]
CONV = "2026-11-30_1000_abcd"  # a valid conversation ID; the folder need not exist for parsing


def csv_body(rows: list[list[str]]) -> bytes:
    """Return CSV records without a header row."""
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue().encode("utf-8")


def csv_bytes(rows: list[list[str]], header: list[str] = COLUMNS) -> bytes:
    """Return a whole CSV file: the header row, then the records."""
    return (",".join(header) + "\n").encode("utf-8") + csv_body(rows)


def write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


def jsonl_bytes(lines: list[Any]) -> bytes:
    parts = [line if isinstance(line, bytes) else line.encode("utf-8") for line in lines]
    return b"\n".join(parts) + b"\n"


@pytest.fixture
def engine(tmp_path: Path) -> Iterator[BatchEngine]:
    root = tmp_path / "data"
    eng = BatchEngine(root, store=ConversationStore(root), ledger=Ledger(root / "usage_ledger.csv"),
                      registry=REGISTRY, api_key=TEST_KEY)
    yield eng
    eng.close()


def snapshot(root: Path) -> dict[str, bytes]:
    """Return every file under root. The lock file is skipped: an open engine holds it on Windows."""
    return {str(p.relative_to(root)): p.read_bytes()
            for p in root.rglob("*") if p.is_file() and p.name != ".lock"}


# Valid CSV files

@pytest.mark.parametrize("bom", [False, True])
def test_csv_with_and_without_bom_gives_the_same_rows(tmp_path: Path, bom: bool) -> None:
    rows = [GOOD, ["Bye", HAIKU, "low", "Short.", "true", "my-id_1", json.dumps([[CONV, "notes.txt"]])]]
    path = write(tmp_path / "p.csv", (BOM if bom else b"") + csv_bytes(rows))
    result = parse_file(path, DEFAULTS, REGISTRY, set())
    assert result.errors == []
    first, second = result.rows
    assert (first.line, first.text, first.model, first.effort) == (2, "Good one", HAIKU, "medium")
    assert (first.system_prompt, first.prompt_caching, first.custom_id, first.files) == (
        "Default rules.", False, None, ())
    assert (second.line, second.effort, second.system_prompt, second.prompt_caching) == (
        3, "low", "Short.", True)
    assert (second.custom_id, second.files) == ("my-id_1", ((CONV, "notes.txt"),))


def test_quoted_line_end_keeps_the_line_numbers(tmp_path: Path) -> None:
    path = write(tmp_path / "p.csv", csv_bytes([["first line\nsecond line", "", "", "", "", "", ""], GOOD_TWO]))
    result = parse_file(path, DEFAULTS, REGISTRY, set())
    assert result.errors == []
    assert [(r.line, r.text) for r in result.rows] == [(2, "first line\nsecond line"), (4, "Good two")]


def test_long_csv_prompt_is_read(tmp_path: Path) -> None:
    long_text = "x" * 200_000  # above the csv default field limit of 131072 characters
    path = write(tmp_path / "p.csv", csv_bytes([[long_text, "", "", "", "", "", ""]]))
    result = parse_file(path, DEFAULTS, REGISTRY, set())
    assert result.errors == [] and len(result.rows[0].text) == 200_000


def test_csv_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = write(tmp_path / "p.csv", csv_bytes([GOOD]) + b"\n\n" + csv_body([GOOD_TWO]))
    result = parse_file(path, DEFAULTS, REGISTRY, set())
    assert result.errors == []
    assert [r.line for r in result.rows] == [2, 5]


# Per-line errors in CSV: a bad line is an error, the other lines stay valid

CSV_LINE_ERRORS = [
    (["x", "gpt-x", "", "", "", "", ""], "model"),
    (["x", "", "xhigh", "", "", "", ""], "effort"),
    (["   ", "", "", "", "", "", ""], "text"),
    (["x", "", "", "", "yes", "", ""], "prompt_caching"),
    (["x", "", "", "", "1", "", ""], "prompt_caching"),
    (["x", "", "", "", "", "bad id!", ""], "custom_id"),
    (["x", "", "", "", "", "", "not json"], "files"),
    (["x", "", "", "", "", "", '{"a": 1}'], "files"),
    (["x", "", "", "", "", "", json.dumps([[CONV]])], "files"),
    (["x", "", "", "", "", "", json.dumps([[CONV, "a/b.txt"]])], "files"),
    (["x", "", "", "", "", "", json.dumps([["/etc", "a.txt"]])], "files"),
    (["x", "", "", "", "", "", json.dumps([[CONV, "C:x.txt"]])], "files"),
]


@pytest.mark.parametrize("cells, keyword", CSV_LINE_ERRORS)
def test_csv_bad_line_is_an_error_and_the_others_stay(tmp_path: Path, cells: list[str], keyword: str) -> None:
    path = write(tmp_path / "p.csv", csv_bytes([GOOD, cells, GOOD_TWO]))
    result = parse_file(path, DEFAULTS, REGISTRY, set())
    assert [r.line for r in result.rows] == [2, 4]
    assert [e.line for e in result.errors] == [3]
    assert keyword in result.errors[0].reason


def test_csv_wrong_cell_count_is_a_line_error(tmp_path: Path) -> None:
    raw = csv_bytes([GOOD]) + b"short,row\n" + csv_body([GOOD_TWO])
    result = parse_file(write(tmp_path / "p.csv", raw), DEFAULTS, REGISTRY, set())
    assert [r.line for r in result.rows] == [2, 4]
    assert [(e.line, "cells" in e.reason) for e in result.errors] == [(3, True)]


def test_unclosed_csv_quote_fails_the_whole_file(tmp_path: Path) -> None:
    raw = csv_bytes([GOOD]) + b'"no close,,,,,,\n' + csv_body([GOOD_TWO])
    with pytest.raises(ImportFileError, match="line 3"):
        parse_file(write(tmp_path / "p.csv", raw), DEFAULTS, REGISTRY, set())


def test_csv_bad_byte_is_a_line_error(tmp_path: Path) -> None:
    raw = csv_bytes([GOOD]) + b"Bad \xff byte,,,,,,\n" + csv_body([GOOD_TWO])
    result = parse_file(write(tmp_path / "p.csv", raw), DEFAULTS, REGISTRY, set())
    assert [r.line for r in result.rows] == [2, 4]
    assert [e.line for e in result.errors] == [3] and "UTF-8" in result.errors[0].reason


def test_csv_duplicate_custom_id_in_the_file(tmp_path: Path) -> None:
    rows = [["a", "", "", "", "", "dup", ""], ["b", "", "", "", "", "dup", ""]]
    result = parse_file(write(tmp_path / "p.csv", csv_bytes(rows)), DEFAULTS, REGISTRY, set())
    assert [r.line for r in result.rows] == [2]
    assert [e.line for e in result.errors] == [3] and "duplicate" in result.errors[0].reason


def test_csv_duplicate_custom_id_in_the_queue(tmp_path: Path) -> None:
    rows = [["a", "", "", "", "", "taken", ""], GOOD]
    result = parse_file(write(tmp_path / "p.csv", csv_bytes(rows)), DEFAULTS, REGISTRY, {"taken"})
    assert [r.line for r in result.rows] == [3]
    assert [e.line for e in result.errors] == [2] and "duplicate" in result.errors[0].reason


def test_csv_default_effort_invalid_for_the_model_is_a_line_error(tmp_path: Path) -> None:
    defaults = ImportDefaults(model=HAIKU, effort="xhigh")
    result = parse_file(write(tmp_path / "p.csv", csv_bytes([GOOD])), defaults, REGISTRY, set())
    assert result.rows == []
    assert [e.line for e in result.errors] == [2] and "effort" in result.errors[0].reason


# Whole-file failures

@pytest.mark.parametrize("header, keyword", [
    (["model", "effort"], "text"),
    (["text", "colour"], "colour"),
    (["text", "text"], "duplicate"),
    (["text", "", "model"], "empty"),
])
def test_bad_csv_header_fails_the_whole_file(tmp_path: Path, header: list[str], keyword: str) -> None:
    raw = csv_bytes([GOOD], header)
    with pytest.raises(ImportFileError, match=keyword):
        parse_file(write(tmp_path / "p.csv", raw), DEFAULTS, REGISTRY, set())


def test_csv_header_with_a_bad_byte_fails_the_whole_file(tmp_path: Path) -> None:
    raw = b"text,mo\xffdel\nGood one,\n"
    with pytest.raises(ImportFileError, match="header"):
        parse_file(write(tmp_path / "p.csv", raw), DEFAULTS, REGISTRY, set())


def test_empty_file_fails(tmp_path: Path) -> None:
    with pytest.raises(ImportFileError, match="empty"):
        parse_file(write(tmp_path / "p.csv", b""), DEFAULTS, REGISTRY, set())


def test_header_only_file_has_no_prompts(tmp_path: Path) -> None:
    with pytest.raises(ImportFileError, match="no prompts"):
        parse_file(write(tmp_path / "p.csv", csv_bytes([])), DEFAULTS, REGISTRY, set())


def test_unknown_extension_fails(tmp_path: Path) -> None:
    with pytest.raises(ImportFileError, match=".csv"):
        parse_file(write(tmp_path / "p.txt", csv_bytes([GOOD])), DEFAULTS, REGISTRY, set())


def test_file_above_the_size_limit_fails(tmp_path: Path) -> None:
    path = write(tmp_path / "p.csv", csv_bytes([GOOD, GOOD_TWO]))
    with patch.object(batch_import, "MAX_FILE_BYTES", 40), pytest.raises(ImportFileError, match="larger"):
        parse_file(path, DEFAULTS, REGISTRY, set())


def test_row_limit_fails_the_whole_file_and_the_limit_itself_is_allowed(tmp_path: Path) -> None:
    two = write(tmp_path / "two.csv", csv_bytes([GOOD, GOOD_TWO]))
    three = write(tmp_path / "three.csv", csv_bytes([GOOD, GOOD_TWO, GOOD]))
    with patch.object(batch_import, "MAX_ROWS", 2):
        assert len(parse_file(two, DEFAULTS, REGISTRY, set()).rows) == 2
        with pytest.raises(ImportFileError, match="rows"):
            parse_file(three, DEFAULTS, REGISTRY, set())


# JSONL

def test_jsonl_with_bom_crlf_and_blank_lines(tmp_path: Path) -> None:
    raw = BOM + b'{"text": "One"}\r\n\r\n{"text": "Two", "prompt_caching": true, "custom_id": "j-2"}\n'
    result = parse_file(write(tmp_path / "p.jsonl", raw), DEFAULTS, REGISTRY, set())
    assert result.errors == []
    assert [(r.line, r.text) for r in result.rows] == [(1, "One"), (3, "Two")]
    assert result.rows[1].prompt_caching is True and result.rows[1].custom_id == "j-2"


def test_jsonl_null_optional_fields_take_the_defaults(tmp_path: Path) -> None:
    line = json.dumps({"text": "x", "model": None, "effort": None, "system_prompt": None,
                       "prompt_caching": None, "custom_id": None, "files": None})
    result = parse_file(write(tmp_path / "p.jsonl", jsonl_bytes([line])), DEFAULTS, REGISTRY, set())
    assert result.errors == []
    row = result.rows[0]
    assert (row.model, row.effort, row.system_prompt, row.prompt_caching, row.custom_id, row.files) == (
        HAIKU, "medium", "Default rules.", False, None, ())


JSONL_LINE_ERRORS = [
    ('{"text": "x", "colour": "red"}', "colour"),
    ('{"text": "x", "model": "gpt-x"}', "model"),
    ('{"text": "x", "effort": "xhigh"}', "effort"),
    ('{"text": "  "}', "text"),
    ('{"text": 5}', "text"),
    ('{"text": "x", "prompt_caching": 1}', "prompt_caching"),
    ('{"text": "x", "prompt_caching": "true"}', "prompt_caching"),
    ('{"text": "x", "custom_id": "bad id"}', "custom_id"),
    ('{"text": "x", "files": "a"}', "files"),
    ('{"text": "x", "files": [["' + CONV + '", "/etc/passwd"]]}', "files"),
    ('{"text": "x", "files": [["' + CONV + '", "C:x.txt"]]}', "files"),
    ('{"text": "x", "text": "y"}', "duplicate"),
    ("not json", "JSON"),
    ('{"text": "x"', "JSON"),
    ('{"text": NaN}', "JSON"),
    ("[1, 2]", "object"),
    (b'{"text": "\xff"}', "UTF-8"),
]


@pytest.mark.parametrize("line, keyword", JSONL_LINE_ERRORS)
def test_jsonl_bad_line_is_an_error_and_the_others_stay(tmp_path: Path, line: Any, keyword: str) -> None:
    raw = jsonl_bytes(['{"text": "Good one"}', line, '{"text": "Good two"}'])
    result = parse_file(write(tmp_path / "p.jsonl", raw), DEFAULTS, REGISTRY, set())
    assert [r.line for r in result.rows] == [1, 3]
    assert [e.line for e in result.errors] == [2]
    assert keyword in result.errors[0].reason


def test_jsonl_duplicate_custom_id_in_the_file_and_the_queue(tmp_path: Path) -> None:
    raw = jsonl_bytes(['{"text": "a", "custom_id": "d1"}', '{"text": "b", "custom_id": "d1"}',
                       '{"text": "c", "custom_id": "taken"}'])
    result = parse_file(write(tmp_path / "p.jsonl", raw), DEFAULTS, REGISTRY, {"taken"})
    assert [r.line for r in result.rows] == [1]
    assert [e.line for e in result.errors] == [2, 3]


def test_jsonl_files_are_stored_pairs(tmp_path: Path) -> None:
    raw = jsonl_bytes([json.dumps({"text": "x", "files": [[CONV, "notes.txt"]]})])
    result = parse_file(write(tmp_path / "p.jsonl", raw), DEFAULTS, REGISTRY, set())
    assert result.rows[0].files == ((CONV, "notes.txt"),)


# Parse writes nothing; import adds rows

def test_parse_writes_nothing(tmp_path: Path, engine: BatchEngine) -> None:
    engine.enqueue("already here", model=HAIKU, effort="medium")
    root = engine._root
    before = snapshot(root)
    path = write(tmp_path / "p.csv", csv_bytes([GOOD, ["bad", "gpt-x", "", "", "", "", ""]]))
    parse_file(path, DEFAULTS, REGISTRY, {i.custom_id for i in engine.items()})
    assert snapshot(root) == before


def test_import_rows_adds_every_valid_row(tmp_path: Path, engine: BatchEngine) -> None:
    raw = jsonl_bytes(['{"text": "One", "custom_id": "j-1"}', '{"text": "Two", "effort": "low"}'])
    result = parse_file(write(tmp_path / "p.jsonl", raw), DEFAULTS, REGISTRY, set())
    items = import_rows(engine, result.rows)
    assert [i.custom_id for i in items][0] == "j-1" and len(items) == 2
    assert [(i.text, i.effort, i.system_prompt) for i in engine.items()] == [
        ("One", "medium", "Default rules."), ("Two", "low", "Default rules.")]


def test_import_rows_adds_nothing_when_an_attached_file_is_missing(tmp_path: Path, engine: BatchEngine) -> None:
    conv = engine._store.create(provider="anthropic", model=HAIKU, effort="medium")
    raw = jsonl_bytes([json.dumps({"text": "fine"}), json.dumps({"text": "x", "files": [[conv.id, "gone.txt"]]})])
    result = parse_file(write(tmp_path / "p.jsonl", raw), DEFAULTS, REGISTRY, set())
    assert len(result.rows) == 2 and result.errors == []
    with pytest.raises(BatchError, match="missing"):
        import_rows(engine, result.rows)
    assert engine.items() == []


def test_import_rows_keeps_attached_files_that_exist(tmp_path: Path, engine: BatchEngine) -> None:
    conv = engine._store.create(provider="anthropic", model=HAIKU, effort="medium")
    src = tmp_path / "notes.txt"
    src.write_text("Notes.\n", encoding="utf-8")
    stored = AttachmentStore(engine._root).stage(src, conv.id)
    raw = jsonl_bytes([json.dumps({"text": "Read it", "files": [[conv.id, stored.name]]})])
    result = parse_file(write(tmp_path / "p.jsonl", raw), DEFAULTS, REGISTRY, set())
    (item,) = import_rows(engine, result.rows)
    assert item.files == ((conv.id, stored.name),)


@pytest.mark.parametrize("bad", [
    r'{"text": "a\ud800"}',
    r'{"text": "a", "system_prompt": "\udfff"}',
    r'{"text": "a", "files": [["' + CONV + r'", "\ud800.txt"]]}',
    '{"text": ' + "[" * 200_000 + "]" * 200_000 + "}",
    json.dumps({"text": "a", "files": "[]"}),
], ids=["text", "system", "files", "deep", "files-text"])
def test_jsonl_bad_unicode_or_deep_nesting_is_a_line_error(tmp_path: Path, engine: BatchEngine, bad: str) -> None:
    raw = jsonl_bytes([bad, json.dumps({"text": "fine"})])
    result = parse_file(write(tmp_path / "p.jsonl", raw), DEFAULTS, REGISTRY, set())
    assert [e.line for e in result.errors] == [1]
    assert [i.text for i in import_rows(engine, result.rows)] == ["fine"]


def test_csv_deep_files_cell_is_a_line_error(tmp_path: Path) -> None:
    deep = "[" * 200_000 + "]" * 200_000
    raw = csv_bytes([["x", "", "", "", "", "", deep], GOOD])
    result = parse_file(write(tmp_path / "p.csv", raw), DEFAULTS, REGISTRY, set())
    assert [e.line for e in result.errors] == [2]
    assert [r.text for r in result.rows] == ["Good one"]
