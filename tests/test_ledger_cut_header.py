"""Tests for a usage ledger whose header was cut off. Files live in pytest temp folders."""
from __future__ import annotations

import csv
from decimal import Decimal

import pytest

from app.core.costs import Usage
from app.core.ledger import COLUMNS, Ledger, LedgerEntry, LedgerError

TS = "2026-11-30T10:00:00+01:00"
HEADER = (",".join(COLUMNS) + "\n").encode("utf-8")


def _entry(cost: str = "0.5") -> LedgerEntry:
    return LedgerEntry(
        timestamp=TS, conv_id="c1", provider="anthropic", requested_model="m",
        replied_model="m", effort="low", usage=Usage(uncached_input=10, output=5),
        cost_usd=Decimal(cost),
    )


def _rows(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


@pytest.mark.parametrize("cut", range(1, len(HEADER)))  # every prefix, from one byte to all but the line end
def test_cut_header_is_rewritten_on_append(tmp_path, cut):
    path = tmp_path / "usage_ledger.csv"
    path.write_bytes(HEADER[:cut])
    Ledger(path).append(_entry())
    rows = _rows(path)
    assert rows[0] == list(COLUMNS)
    assert len(rows) == 2
    assert dict(zip(COLUMNS, rows[1]))["cost_usd"] == "0.5"
    assert not (tmp_path / "usage_ledger.csv.tmp").exists()


@pytest.mark.parametrize("cut", range(1, len(HEADER)))
def test_cut_header_totals_as_zero(tmp_path, cut):
    path = tmp_path / "usage_ledger.csv"
    path.write_bytes(HEADER[:cut])
    summary = Ledger(path).total_spend()
    assert summary.total == Decimal("0")
    assert summary.skipped_rows == 0
    assert path.read_bytes() == HEADER[:cut]  # reading never changes the file


def test_full_header_with_rows_is_not_treated_as_cut(tmp_path):
    """A full header followed by rows is valid. Only a file shorter than the header is cut."""
    path = tmp_path / "usage_ledger.csv"
    Ledger(path).append(_entry("0.25"))
    Ledger(path).append(_entry("0.25"))
    assert Ledger(path).total_spend().total == Decimal("0.50")


@pytest.mark.parametrize("bad", [b"timestamp,xx", b"other,header\n", b"x" * 10])
def test_wrong_partial_header_still_raises_and_is_not_changed(tmp_path, bad):
    path = tmp_path / "usage_ledger.csv"
    path.write_bytes(bad)
    with pytest.raises(LedgerError):
        Ledger(path).append(_entry())
    assert path.read_bytes() == bad
    with pytest.raises(LedgerError):
        Ledger(path).total_spend()


def test_header_without_its_line_end_is_rewritten(tmp_path):
    path = tmp_path / "usage_ledger.csv"
    path.write_bytes(HEADER[:-1])  # every column, but no line end
    Ledger(path).append(_entry())
    assert _rows(path)[0] == list(COLUMNS)
    assert len(_rows(path)) == 2
