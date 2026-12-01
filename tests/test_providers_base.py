"""Tests for the provider-neutral helpers in app.core.providers.base. Offline, no Qt."""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

import pytest

from app.core.costs import Usage
from app.core.providers import ledger_entry, make_turns
from app.core.providers.base import Message, StreamResult, build_messages
from app.core.storage import ReplayTurn


def _result(**overrides) -> StreamResult:
    values = dict(
        provider="anthropic",
        requested_model="claude-haiku-5-5",
        replied_model="claude-haiku-5-5",
        effort="high",
        text="Hello",
        thinking="Summary",
        raw_content=[{"type": "text", "text": "Hello"}],
        usage=Usage(uncached_input=25, cache_read=100, cache_write_5m=40, cache_write_1h=60,
                    output=15),
        stop_reason="end_turn",
        partial=False,
        estimated=False,
        cost_usd=Decimal("0.000028"),
    )
    values.update(overrides)
    return StreamResult(**values)


# --- Messages -------------------------------------------------------------

def test_message_role_must_be_user_or_assistant():
    with pytest.raises(ValueError, match="role"):
        Message(role="system", text="x")


def test_consecutive_assistant_turns_merge_raw_blocks_in_order():
    raw = [{"type": "thinking", "thinking": "t", "signature": "s"},
           {"type": "text", "text": "first"}]
    turns = [
        ReplayTurn(role="user", text="q", raw_content=None),
        ReplayTurn(role="assistant", text="first", raw_content=raw),
        ReplayTurn(role="assistant", text="second", raw_content=None),
        ReplayTurn(role="user", text="next", raw_content=None),
    ]
    messages = build_messages(turns)
    assert [m.role for m in messages] == ["user", "assistant", "user"]
    assert messages[1].raw_content == raw + [{"type": "text", "text": "second"}]


def test_user_turn_with_only_spaces_is_skipped_and_last_user_is_required():
    turns = [ReplayTurn(role="user", text="   ", raw_content=None)]
    with pytest.raises(ValueError, match="last message"):
        build_messages(turns)


# --- Storage turns ------------------------------------------------------

def test_make_turns_puts_user_then_assistant_with_counts_and_cost():
    turns = make_turns(_result(), user_text="question", files=["a.png"])
    user, assistant = turns
    assert (user.role, user.text, user.files) == ("user", "question", ["a.png"])
    assert assistant.role == "assistant"
    assert assistant.text == "Hello"
    assert assistant.thinking == "Summary"
    assert assistant.thinking_effort == "high"
    assert assistant.provider == "anthropic"
    assert assistant.model == "claude-haiku-5-5"
    assert assistant.input_tokens == 25 + 100 + 40 + 60  # the whole prompt
    assert assistant.output_tokens == 15
    assert assistant.cost == pytest.approx(0.000028)
    assert assistant.partial is False
    assert assistant.raw_content == [{"type": "text", "text": "Hello"}]


def test_make_turns_fills_cache_counts_from_usage():
    assistant = make_turns(_result())[0]
    assert assistant.cache_read_tokens == 100
    assert assistant.cache_write_tokens == 100  # 40 at 5m plus 60 at 1h


def test_make_turns_keeps_zero_cache_counts_for_partial_results_too():
    usage = Usage(uncached_input=5, output=2)
    assistant = make_turns(_result(usage=usage, partial=True, raw_content=None))[0]
    assert (assistant.cache_read_tokens, assistant.cache_write_tokens) == (0, 0)
    assert assistant.partial is True


def test_make_turns_without_user_text_gives_only_the_assistant_turn():
    turns = make_turns(_result(thinking="", raw_content=None))
    assert len(turns) == 1
    assert turns[0].thinking is None
    assert turns[0].thinking_effort == ""
    assert turns[0].raw_content is None


def test_partial_result_keeps_text_and_drops_raw_blocks():
    result = _result(partial=True, estimated=True, raw_content=None, cost_usd=None,
                     error_kind="network", error="A network error stopped the reply.")
    assistant = make_turns(result)[0]
    assert assistant.partial is True
    assert assistant.text == "Hello"
    assert assistant.cost is None
    assert assistant.raw_content is None


# --- Ledger entry -----------------------------------------------------------

def test_ledger_entry_copies_result_fields_and_uses_offset_timestamp():
    entry = ledger_entry(_result(partial=True, estimated=True, cost_usd=None), "2026-11-30_1000_abcd")
    assert entry.conv_id == "2026-11-30_1000_abcd"
    assert entry.provider == "anthropic"
    assert entry.requested_model == "claude-haiku-5-5"
    assert entry.replied_model == "claude-haiku-5-5"
    assert entry.effort == "high"
    assert entry.usage.output == 15
    assert entry.partial is True
    assert entry.estimated is True
    assert entry.cost_usd is None
    assert datetime.fromisoformat(entry.timestamp).tzinfo is not None


def test_ledger_entry_uses_the_given_timestamp():
    stamp = "2026-11-30T10:00:00+01:00"
    assert ledger_entry(_result(), "c1", timestamp=stamp).timestamp == stamp
