"""Tests for app.core.ledger. All files live in pytest temporary folders."""
from __future__ import annotations

import csv
import os
import threading
from decimal import Decimal
from pathlib import Path

import pytest

from app.core.costs import Usage
from app.core.ledger import COLUMNS, Ledger, LedgerEntry, LedgerError

TS = "2026-11-30T10:00:00+01:00"


def _entry(cost: Decimal | None = Decimal("0.5"), provider: str = "anthropic",
           conv_id: str = "c1", **overrides) -> LedgerEntry:
    values = dict(
        timestamp=TS,
        conv_id=conv_id,
        provider=provider,
        requested_model="m-req",
        replied_model="m-rep",
        effort="low",
        usage=Usage(uncached_input=10, cache_read=2, cache_write_5m=1, output=5),
        cost_usd=cost,
    )
    values.update(overrides)
    return LedgerEntry(**values)


def _rows(path: Path) -> list[list[str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


def _raw_lines(path: Path) -> list[str]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read().split("\n")


# --- Writing --------------------------------------------------------------

def test_header_written_once_and_row_has_all_columns(tmp_path):
    path = tmp_path / "data" / "usage_ledger.csv"  # parent folder does not exist yet
    ledger = Ledger(path)
    ledger.append(_entry())
    ledger.append(_entry(cost=None))
    rows = _rows(path)
    assert rows[0] == list(COLUMNS)
    assert len(rows) == 3
    assert all(len(r) == len(COLUMNS) for r in rows)
    assert rows[0].count("timestamp") == 1
    first = dict(zip(COLUMNS, rows[1]))
    assert first["timestamp"] == TS
    assert first["input_tokens"] == "10"
    assert first["cache_read_tokens"] == "2"
    assert first["cache_write_5m_tokens"] == "1"
    assert first["output_tokens"] == "5"
    assert first["batch"] == "false"
    assert first["cost_usd"] == "0.5"


def test_unknown_cost_is_blank_cell(tmp_path):
    path = tmp_path / "usage_ledger.csv"
    Ledger(path).append(_entry(cost=None))
    row = dict(zip(COLUMNS, _rows(path)[1]))
    assert row["cost_usd"] == ""


def test_tiny_cost_is_not_written_in_exponent_form(tmp_path):
    path = tmp_path / "usage_ledger.csv"
    Ledger(path).append(_entry(cost=Decimal("0.0000001")))
    assert dict(zip(COLUMNS, _rows(path)[1]))["cost_usd"] == "0.0000001"


def test_batch_flags_and_ids_are_written(tmp_path):
    path = tmp_path / "usage_ledger.csv"
    Ledger(path).append(_entry(batch=True, partial=True, estimated=True,
                               batch_id="b-1", custom_id="x-2"))
    row = dict(zip(COLUMNS, _rows(path)[1]))
    assert (row["batch"], row["partial"], row["estimated"]) == ("true", "true", "true")
    assert (row["batch_id"], row["custom_id"]) == ("b-1", "x-2")


def test_commas_and_quotes_survive_and_line_breaks_become_spaces(tmp_path):
    path = tmp_path / "usage_ledger.csv"
    tricky = 'a,b "quoted"\nsecond line\r\nthird'
    Ledger(path).append(_entry(conv_id=tricky, requested_model="x,y"))
    Ledger(path).append(_entry(conv_id="plain"))
    # Header and two records: each record is one physical line.
    assert len(path.read_bytes().split(b"\n")) == 4
    rows = _rows(path)
    assert len(rows) == 3
    row = dict(zip(COLUMNS, rows[1]))
    assert row["conv_id"] == 'a,b "quoted" second line  third'
    assert row["requested_model"] == "x,y"
    assert Ledger(path).total_spend().total == Decimal("1.0")


def test_naive_timestamp_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        Ledger(tmp_path / "l.csv").append(_entry(timestamp="2026-11-30T10:00:00"))


def test_negative_cost_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        Ledger(tmp_path / "l.csv").append(_entry(cost=Decimal("-1")))


def test_wrong_header_raises_and_is_not_changed(tmp_path):
    path = tmp_path / "l.csv"
    path.write_text("something,else\n", encoding="utf-8")
    with pytest.raises(LedgerError):
        Ledger(path).append(_entry())
    with pytest.raises(LedgerError):
        Ledger(path).total_spend()
    assert path.read_text(encoding="utf-8") == "something,else\n"


# --- Totals ----------------------------------------------------------------

def test_missing_file_gives_zero(tmp_path):
    summary = Ledger(tmp_path / "none.csv").total_spend()
    assert (summary.total, summary.skipped_rows, summary.blank_cost_rows) == (Decimal("0"), 0, 0)


def test_empty_file_gives_zero(tmp_path):
    path = tmp_path / "l.csv"
    path.write_text("", encoding="utf-8")
    assert Ledger(path).total_spend().total == Decimal("0")


def test_total_and_provider_filter(tmp_path):
    ledger = Ledger(tmp_path / "l.csv")
    ledger.append(_entry(Decimal("0.25"), provider="anthropic"))
    ledger.append(_entry(Decimal("0.5"), provider="openai"))
    ledger.append(_entry(Decimal("0.125"), provider="anthropic"))
    assert ledger.total_spend().total == Decimal("0.875")
    assert ledger.total_spend("anthropic").total == Decimal("0.375")
    assert ledger.total_spend("openai").total == Decimal("0.5")
    assert ledger.total_spend("google").total == Decimal("0")


def test_blank_cost_rows_are_counted_and_add_nothing(tmp_path):
    ledger = Ledger(tmp_path / "l.csv")
    ledger.append(_entry(Decimal("1")))
    ledger.append(_entry(None))
    ledger.append(_entry(None, provider="openai"))
    summary = ledger.total_spend()
    assert summary.total == Decimal("1")
    assert summary.blank_cost_rows == 2
    assert ledger.total_spend("openai").blank_cost_rows == 1


def test_damaged_rows_are_skipped_without_crash(tmp_path):
    path = tmp_path / "l.csv"
    ledger = Ledger(path)
    ledger.append(_entry(Decimal("2")))
    good = _rows(path)[1]
    bad_rows = [
        good[:5],                                   # too few fields
        good + ["extra"],                           # too many fields
        [*good[:-1], "abc"],                        # cost is not a number
        [*good[:-1], "NaN"],                        # cost is not finite
        [*good[:-1], "-1"],                         # negative cost
        [*good[:6], "1.5", *good[7:]],              # token count is not a whole number
        [*good[:13], "maybe", *good[14:]],          # flag is not true or false
        ["not-a-time", *good[1:]],                  # bad timestamp
    ]
    with open(path, "a", encoding="utf-8", newline="") as f:
        for row in bad_rows:
            f.write(",".join(row) + "\n")
    summary = ledger.total_spend()
    assert summary.total == Decimal("2")
    assert summary.skipped_rows == len(bad_rows)
    assert ledger.total_spend("anthropic").skipped_rows == len(bad_rows)


def test_incomplete_last_line_is_skipped_and_next_row_starts_on_new_line(tmp_path):
    path = tmp_path / "l.csv"
    ledger = Ledger(path)
    ledger.append(_entry(Decimal("1")))
    with open(path, "a", encoding="utf-8", newline="") as f:
        f.write(TS + ",c9,anthropic")  # cut off, no line end
    summary = ledger.total_spend()
    assert (summary.total, summary.skipped_rows) == (Decimal("1"), 1)

    ledger.append(_entry(Decimal("0.5")))
    summary = ledger.total_spend()
    assert summary.total == Decimal("1.5")
    assert summary.skipped_rows == 1
    assert _raw_lines(path)[-1] == ""  # file ends with a line end
    assert len(_rows(path)) == 4  # header, good row, cut row, new good row


def test_oversized_field_is_counted_as_skipped(tmp_path):
    path = tmp_path / "l.csv"
    ledger = Ledger(path)
    ledger.append(_entry(Decimal("3")))
    ledger.append(_entry(Decimal("1"), conv_id="x" * 200_000))
    ledger.append(_entry(Decimal("4")))
    summary = ledger.total_spend()
    assert summary.total == Decimal("7")
    assert summary.skipped_rows >= 1


def test_damaged_bytes_do_not_stop_the_read(tmp_path):
    path = tmp_path / "l.csv"
    ledger = Ledger(path)
    ledger.append(_entry(Decimal("1")))
    with open(path, "ab") as f:
        f.write(b"\xff\xfe broken row\n")
    ledger.append(_entry(Decimal("2")))
    summary = ledger.total_spend()
    assert summary.total == Decimal("3")
    assert summary.skipped_rows == 1


def test_cut_at_every_byte_of_last_row_never_changes_the_total(tmp_path):
    base = tmp_path / "base.csv"
    Ledger(base).append(_entry(Decimal("0.5")))
    start = base.stat().st_size  # first byte of the last row
    Ledger(base).append(_entry(Decimal("0.25"), conv_id='a,b "q"\nline',
                               batch_id="b-1", custom_id="x"))
    full = base.read_bytes()
    assert full.endswith(b"\n")

    # Every cut from "no byte of the last row" to "only the line end removed".
    for cut in range(start, len(full)):
        path = tmp_path / f"cut_{cut}.csv"
        path.write_bytes(full[:cut])
        expected_skipped = 1 if cut > start else 0

        ledger = Ledger(path)
        summary = ledger.total_spend()
        assert (summary.total, summary.skipped_rows) == (Decimal("0.5"), expected_skipped), cut

        ledger.append(_entry(Decimal("4")))
        summary = ledger.total_spend()
        assert summary.total == Decimal("4.5"), cut
        assert summary.skipped_rows == expected_skipped, cut
        assert summary.blank_cost_rows == 0, cut
        assert path.read_bytes().endswith(b"\n"), cut


def test_cut_line_is_marked_with_cut_cell_after_append(tmp_path):
    path = tmp_path / "l.csv"
    ledger = Ledger(path)
    ledger.append(_entry(Decimal("1")))
    ledger.append(_entry(Decimal("0.25")))
    full = path.read_bytes()
    path.write_bytes(full[:-1])  # only the line end is removed
    ledger.append(_entry(Decimal("2")))
    lines = path.read_bytes().split(b"\n")
    assert lines[2].endswith(b",#cut")
    assert lines[3].startswith(b"2026-11-30T10:00:00+01:00,")


def test_strict_parse_rejects_a_quote_left_open_at_line_end(tmp_path):
    path = tmp_path / "l.csv"
    ledger = Ledger(path)
    ledger.append(_entry(Decimal("1")))
    with open(path, "ab") as f:
        f.write(b'2026-11-30T10:00:00+01:00,"open quote,anthropic\n')
    ledger.append(_entry(Decimal("2")))
    summary = ledger.total_spend()
    assert (summary.total, summary.skipped_rows) == (Decimal("3"), 1)


# --- Locks and threads -----------------------------------------------------

def test_ledgers_on_same_path_share_one_lock(tmp_path):
    path = tmp_path / "l.csv"
    a = Ledger(path)
    b = Ledger(str(path))
    assert a._lock is b._lock
    if os.name == "nt":
        upper = Ledger(Path(str(path).upper()))
        assert upper._lock is a._lock


def test_many_threads_with_two_ledgers_keep_every_row(tmp_path):
    path = tmp_path / "l.csv"
    ledgers = [Ledger(path), Ledger(str(path).upper() if os.name == "nt" else str(path))]
    threads_n, per_thread = 8, 50
    errors: list[BaseException] = []

    def work(index: int) -> None:
        try:
            ledger = ledgers[index % 2]
            for _ in range(per_thread):
                ledger.append(_entry(Decimal("0.01"), conv_id=f"t{index}"))
        except BaseException as exc:  # reported below
            errors.append(exc)

    workers = [threading.Thread(target=work, args=(i,)) for i in range(threads_n)]
    for t in workers:
        t.start()
    for t in workers:
        t.join()

    assert errors == []
    rows = _rows(path)
    assert rows[0] == list(COLUMNS)
    assert len(rows) == 1 + threads_n * per_thread
    assert sum(1 for r in rows if r == list(COLUMNS)) == 1
    assert all(len(r) == len(COLUMNS) for r in rows)
    summary = ledgers[0].total_spend()
    assert summary.total == Decimal("0.01") * threads_n * per_thread
    assert summary.skipped_rows == 0
