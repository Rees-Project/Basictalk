"""Prompt caching in the request builders. Offline: no client, no network call.

Rules under test:
- With caching on, the system prompt, the newest file and the last two messages
  carry cache_control. At most MAX_CACHE_BREAKPOINTS markers per request.
- A marker never goes on a thinking block or an empty text block.
- Markers go on wire copies. Stored raw blocks never change.
- With caching off, no cache_control appears at any level.
- Two requests of one chat share the same early bytes, once cache_control is removed.
"""
from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from app.core import files
from app.core.providers import anthropic_adapter, gemini_adapter, local_adapter, openai_adapter
from app.core.providers.anthropic_adapter import MAX_CACHE_BREAKPOINTS, build_params
from app.core.registry import ModelSpec, Registry, parse_registry
from app.core.storage import ReplayTurn

HAIKU = "haiku-cache"
SONNET = "sonnet-cache"
EPHEMERAL = {"type": "ephemeral"}


def _doc(model_id: str, **prices: Any) -> dict[str, Any]:
    base = {
        "provider": "anthropic", "id": model_id, "label": model_id,
        "input_per_mtok": 0.1, "output_per_mtok": 0.5, "cache_read_per_mtok": 0.01,
        "cache_write_per_mtok": {"5m": 0.125, "1h": 0.2}, "price_tiers": [],
        "efforts": ["off", "low", "high"], "default_effort": "low",
        "off": {"thinking": {"type": "disabled"}}, "thinking_always_on": False,
        "vision": True, "pdf": True,
    }
    base.update(prices)
    return base


@pytest.fixture
def registry() -> Registry:
    doc = {"models": [_doc(HAIKU), _doc(SONNET, input_per_mtok=2.0)]}
    return parse_registry(json.dumps(doc), "test-models.json")


@pytest.fixture
def spec(registry) -> ModelSpec:
    return registry.get("anthropic", HAIKU)


PDF_BYTES = b"%PDF-1.4\n% small test file\n"
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"test-image-bytes"


@pytest.fixture
def pdf(tmp_path) -> Path:
    path = tmp_path / "paper.pdf"
    path.write_bytes(PDF_BYTES)
    return path


@pytest.fixture
def notes(tmp_path) -> Path:
    path = tmp_path / "notes.txt"
    path.write_text("plain notes\n", encoding="utf-8")
    return path


def _user(text: str, *paths: Path) -> ReplayTurn:
    return ReplayTurn(role="user", text=text, raw_content=None, files=tuple(paths))


def _assistant(raw: list[Any], text: str = "answer") -> ReplayTurn:
    return ReplayTurn(role="assistant", text=text, raw_content=raw)


def _build(turns, spec, *, caching: bool = True, system: str = "Be short.", file_ids=None):
    return build_params(turns, spec, system_prompt=system, prompt_caching=caching,
                        effort="low", file_ids=file_ids)


def _strip(value: Any) -> Any:
    """Return a copy with every cache_control key removed, at any depth."""
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


def _count_markers(value: Any) -> int:
    if isinstance(value, dict):
        own = 1 if "cache_control" in value else 0
        return own + sum(_count_markers(v) for v in value.values())
    if isinstance(value, list):
        return sum(_count_markers(v) for v in value)
    return 0


def _rich_turns(pdf: Path, notes: Path) -> list[ReplayTurn]:
    raw = [
        {"type": "thinking", "thinking": "Let me check.", "signature": "sig-1"},
        {"type": "text", "text": "A1"},
    ]
    return [_user("first", pdf, notes), _assistant(raw, "A1"), _user("second")]


# --- Off: no marker at any level ---------------------------------------------------

def test_caching_off_sends_no_cache_control_anywhere(spec, pdf, notes):
    params = _build(_rich_turns(pdf, notes), spec, caching=False)
    assert "cache_control" not in json.dumps(params)
    assert params["system"] == "Be short."  # a plain string, as before


# --- On: where the markers go ----------------------------------------------------

def test_caching_on_marks_system_file_and_last_two_messages(spec, pdf, notes):
    params = _build(_rich_turns(pdf, notes), spec)
    messages = params["messages"]

    assert params["system"] == [{"type": "text", "text": "Be short.", "cache_control": EPHEMERAL}]
    # First message: the PDF is the newest file. The text block is not marked.
    assert messages[0]["content"][0]["type"] == "document"
    assert messages[0]["content"][0]["cache_control"] == EPHEMERAL
    assert "cache_control" not in messages[0]["content"][1]
    # Previous message: the thinking block is skipped, the answer text is marked.
    assert "cache_control" not in messages[1]["content"][0]
    assert messages[1]["content"][1]["cache_control"] == EPHEMERAL
    # Final message: its text is marked.
    assert messages[2]["content"][0]["cache_control"] == EPHEMERAL
    assert _count_markers(params) == 4


def test_top_level_cache_control_is_not_used(spec, pdf, notes):
    params = _build(_rich_turns(pdf, notes), spec)
    assert "cache_control" not in params


def test_breakpoints_never_exceed_the_limit(spec, pdf):
    turns: list[ReplayTurn] = []
    for index in range(8):
        turns.append(_user(f"question {index}", pdf))
        turns.append(_assistant([{"type": "text", "text": f"answer {index}"}]))
    turns.append(_user("last question", pdf))
    params = _build(turns, spec)
    count = _count_markers(params)
    assert count <= MAX_CACHE_BREAKPOINTS
    assert count == 4  # system, newest file, previous message, final message


def test_thinking_and_empty_text_blocks_never_take_a_marker(spec):
    raw = [
        {"type": "text", "text": "Answer"},
        {"type": "text", "text": "   "},
        {"type": "thinking", "thinking": "x", "signature": "sig"},
    ]
    turns = [_user("one"), _assistant(raw), _user("two")]
    params = _build(turns, spec, system="")
    blocks = params["messages"][1]["content"]
    assert blocks[0]["cache_control"] == EPHEMERAL
    assert "cache_control" not in blocks[1]
    assert "cache_control" not in blocks[2]


def test_assistant_with_only_thinking_gets_no_marker(spec):
    raw = [
        {"type": "thinking", "thinking": "x", "signature": "sig"},
        {"type": "redacted_thinking", "data": "opaque"},
    ]
    turns = [_user("one"), _assistant(raw), _user("two")]
    params = _build(turns, spec, system="")
    assert "cache_control" not in json.dumps(params["messages"][1])
    assert params["messages"][2]["content"][0]["cache_control"] == EPHEMERAL


def test_stored_raw_blocks_are_not_changed(spec, pdf, notes):
    turns = _rich_turns(pdf, notes)
    before = copy.deepcopy([t.raw_content for t in turns])
    params = _build(turns, spec)
    assert [t.raw_content for t in turns] == before
    assert "cache_control" not in json.dumps(before)
    assert params["messages"][1]["content"][1]["cache_control"] == EPHEMERAL


def test_system_stays_a_string_when_caching_is_on_but_prompt_is_blank(spec):
    params = _build([_user("hi")], spec, system="   ")
    assert params["system"] == "   "
    assert "cache_control" not in json.dumps(params["system"])


def test_no_system_key_when_prompt_is_empty(spec):
    params = _build([_user("hi")], spec, system="")
    assert "system" not in params


# --- TTL -----------------------------------------------------------------------------

def test_default_ttl_is_five_minutes():
    assert anthropic_adapter.CACHE_TTL == "5m"


def test_one_hour_ttl_constant_changes_every_marker(spec, pdf, monkeypatch):
    monkeypatch.setattr(anthropic_adapter, "CACHE_TTL", "1h")
    params = _build(_rich_turns(pdf, pdf), spec)
    assert params["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert params["messages"][2]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_unknown_ttl_is_refused_when_caching_is_on(spec, monkeypatch):
    monkeypatch.setattr(anthropic_adapter, "CACHE_TTL", "2h")
    with pytest.raises(ValueError, match="CACHE_TTL"):
        _build([_user("hi")], spec)
    assert "cache_control" not in json.dumps(_build([_user("hi")], spec, caching=False))


def test_write_without_ttl_split_uses_the_configured_ttl(monkeypatch):
    monkeypatch.setattr(anthropic_adapter, "CACHE_TTL", "1h")
    acc = anthropic_adapter._Accumulator()
    acc.counts["cache_creation_input_tokens"] = 40
    assert acc.cache_writes() == {"1h": 40}


# --- Early bytes stay the same between requests ---------------------------------------

def test_second_request_keeps_the_early_bytes_of_the_first(spec, pdf, notes):
    first_turns = _rich_turns(pdf, notes)
    first = _build(first_turns, spec)
    second_turns = first_turns + [_assistant([{"type": "text", "text": "A2"}]), _user("third")]
    second = _build(second_turns, spec)

    assert _strip(second["system"]) == _strip(first["system"])
    early = _strip(first["messages"])
    assert _strip(second["messages"])[:len(early)] == early


def test_merged_user_turns_keep_the_same_bytes(spec):
    first = _build([_user("one"), _user("two")], spec)
    assert len(first["messages"]) == 1
    second = _build([_user("one"), _user("two"), _assistant([{"type": "text", "text": "ok"}]),
                     _user("three")], spec)
    assert _strip(second["messages"][0]) == _strip(first["messages"][0])


def test_file_sent_by_id_keeps_bytes_until_the_id_changes(spec, pdf):
    sha = files.prepare(pdf).sha256
    turns = [_user("first", pdf), _assistant([{"type": "text", "text": "A1"}]), _user("second")]
    same_a = _build(turns, spec, file_ids={sha: "file_A"})
    same_b = _build(turns, spec, file_ids={sha: "file_A"})
    assert same_a == same_b

    new_id = _build(turns, spec, file_ids={sha: "file_B"})
    assert new_id["messages"][0]["content"][0]["source"] == {"type": "file", "file_id": "file_B"}
    assert same_a["messages"][0]["content"][0]["source"] == {"type": "file", "file_id": "file_A"}
    # Only the file source differs. The blocks after it are the same.
    assert _strip(new_id["messages"][1:]) == _strip(same_a["messages"][1:])


def test_missing_file_placeholder_is_the_same_on_each_request(spec, tmp_path):
    gone = tmp_path / "gone.pdf"  # never created
    turns = [_user("first", gone), _assistant([{"type": "text", "text": "A1"}]), _user("second")]
    first = _build(turns, spec)
    second = _build(turns, spec)
    assert first == second
    text = first["messages"][0]["content"][0]["text"]
    assert "gone.pdf" in text and "so it was not sent" in text


def test_text_file_fence_is_the_same_on_each_request(spec, notes):
    turns = [_user("first", notes), _assistant([{"type": "text", "text": "A1"}]), _user("second")]
    first = _build(turns, spec)
    assert first == _build(turns, spec)
    assert all(block["type"] == "text" for block in first["messages"][0]["content"])
    assert "File: `notes.txt`" in first["messages"][0]["content"][0]["text"]


# --- Other providers ignore the flag ----------------------------------------------------

def test_openai_and_gemini_ignore_the_caching_flag(registry):
    openai_doc = {
        "provider": "openai", "id": "gpt-test", "label": "GPT", "input_per_mtok": 1.0,
        "output_per_mtok": 1.0, "cache_read_per_mtok": 0.1, "cache_write_per_mtok": {},
        "price_tiers": [], "efforts": ["low", "medium"], "default_effort": "low",
        "thinking_always_on": True,
    }
    google_doc = _doc("gemini-test", provider="google", efforts=["low", "medium"],
                      default_effort="low", thinking_always_on=True)
    del google_doc["off"]
    mixed = parse_registry(json.dumps({"models": [openai_doc, google_doc]}), "mixed.json")
    turns = [_user("one"), _assistant([{"type": "text", "text": "A1"}]), _user("two")]

    openai_spec = mixed.get("openai", "gpt-test")
    on = openai_adapter.build_params(turns, openai_spec, system_prompt="sys",
                                     prompt_caching=True, effort="low")
    off = openai_adapter.build_params(turns, openai_spec, system_prompt="sys",
                                      prompt_caching=False, effort="low")
    assert on == off
    assert "cache_control" not in repr(on)

    gemini_spec = mixed.get("google", "gemini-test")
    on = gemini_adapter.build_params(turns, gemini_spec, system_prompt="sys",
                                     prompt_caching=True, effort="low")
    off = gemini_adapter.build_params(turns, gemini_spec, system_prompt="sys",
                                      prompt_caching=False, effort="low")
    assert on == off
    assert "cache_control" not in repr(on)


def test_local_adapter_has_no_caching_argument():
    assert "prompt_caching" not in inspect.signature(local_adapter.build_params).parameters
