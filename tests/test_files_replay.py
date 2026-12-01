"""Tests for file replay in storage, file turns in build_messages, and the model file flags.

Offline. Each test uses a temporary data folder. The real models.json is read
only. No test reads data/keys.dat or an environment key.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from app.core.providers.base import build_messages
from app.core.registry import RegistryError, load_registry, parse_registry
from app.core.storage import ConversationStore, DamagedConversationError, ReplayTurn, Turn

PROVIDER = "anthropic"
MODEL = "claude-haiku-5-5"
MODELS_JSON = Path(__file__).resolve().parents[1] / "app" / "models.json"


@pytest.fixture
def store(tmp_path: Path) -> ConversationStore:
    return ConversationStore(tmp_path / "data")


def _conversation_with_file(store: ConversationStore, name: str = "doc.pdf") -> tuple[str, Path]:
    """Create a conversation with one user file turn and one reply. Return its ID and the stored file path."""
    conv_id = store.create(provider=PROVIDER, model=MODEL).id
    folder = store.attachments_dir(conv_id)
    folder.mkdir(parents=True, exist_ok=True)
    stored = folder / name
    stored.write_bytes(b"%PDF-1.4\n%%EOF\n")
    store.append_turns(conv_id, [
        Turn(role="user", text="read it", files=[name], provider=PROVIDER, model=MODEL),
        Turn(role="assistant", text="done", provider=PROVIDER, model=MODEL),
    ])
    return conv_id, stored


# Storage replay

def test_replay_returns_the_stored_file_for_the_same_provider(store):
    conv_id, stored = _conversation_with_file(store)
    turns = store.replay(conv_id, PROVIDER, MODEL)
    assert turns[0].role == "user"
    assert turns[0].files == (stored,)
    assert turns[1].files == ()


@pytest.mark.parametrize("provider, model", [
    ("openai", "gpt-6-luna"),
    ("google", "gemini-4-neon"),
    ("local", "gemma4"),
    (PROVIDER, "claude-other"),
])
def test_replay_keeps_files_for_other_providers_and_models(store, provider, model):
    conv_id, stored = _conversation_with_file(store)
    turns = store.replay(conv_id, provider, model)
    assert turns[0].files == (stored,)
    assert turns[0].raw_content is None


def test_replay_of_a_text_only_turn_has_no_files(store):
    conv_id = store.create(provider=PROVIDER, model=MODEL).id
    store.append_turns(conv_id, [Turn(role="user", text="hi", provider=PROVIDER, model=MODEL)])
    assert store.replay(conv_id, PROVIDER, MODEL)[0].files == ()


def test_replay_keeps_a_missing_file_path_for_the_caller_to_report(store):
    conv_id, stored = _conversation_with_file(store)
    stored.unlink()
    turns = store.replay(conv_id, PROVIDER, MODEL)
    assert turns[0].files == (stored,)


def test_replay_refuses_a_file_name_with_a_path_escape(store, monkeypatch):
    conv_id, _ = _conversation_with_file(store)
    original = store._load

    def tampered(conv):
        header, turns, sidecar = original(conv)
        turns[0].files = ["..\\..\\keys.dat"]
        return header, turns, sidecar

    monkeypatch.setattr(store, "_load", tampered)
    with pytest.raises(DamagedConversationError):
        store.replay(conv_id, PROVIDER, MODEL)


@pytest.mark.parametrize("bad", ["../keys.dat", "sub/x.txt", "x:stream", "CON", ".", ""])
def test_replay_refuses_other_bad_file_names(store, monkeypatch, bad):
    conv_id, _ = _conversation_with_file(store)
    original = store._load

    def tampered(conv):
        header, turns, sidecar = original(conv)
        turns[0].files = [bad]
        return header, turns, sidecar

    monkeypatch.setattr(store, "_load", tampered)
    with pytest.raises(DamagedConversationError):
        store.replay(conv_id, PROVIDER, MODEL)


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows feature")
def test_replay_refuses_a_junction_as_the_attachment_folder(store, tmp_path):
    import _winapi

    conv_id, _ = _conversation_with_file(store)
    folder = store.attachments_dir(conv_id)
    # Replace the real folder with a junction that points somewhere else.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "doc.pdf").write_bytes(b"outside")
    for child in folder.iterdir():
        child.unlink()
    folder.rmdir()
    _winapi.CreateJunction(str(elsewhere), str(folder))
    with pytest.raises(DamagedConversationError):
        store.replay(conv_id, PROVIDER, MODEL)
    assert (elsewhere / "doc.pdf").read_bytes() == b"outside"


def test_replay_of_an_unknown_conversation_raises(store):
    from app.core.storage import ConversationNotFoundError

    with pytest.raises((ConversationNotFoundError, ValueError)):
        store.replay("20990101-000000-000000", PROVIDER, MODEL)


# build_messages with file turns

def test_two_user_turns_merge_and_keep_both_file_sets(tmp_path):
    first, second = tmp_path / "a.pdf", tmp_path / "b.pdf"
    turns = [
        ReplayTurn("user", "first", None, files=(first,)),
        ReplayTurn("user", "second", None, files=(second,)),
    ]
    messages = build_messages(turns)
    assert len(messages) == 1
    assert messages[0].text == "first\n\nsecond"
    assert messages[0].files == (first, second)


def test_a_files_only_user_turn_is_kept(tmp_path):
    doc = tmp_path / "a.pdf"
    messages = build_messages([ReplayTurn("user", "", None, files=(doc,))])
    assert len(messages) == 1
    assert messages[0].role == "user"
    assert messages[0].text == ""
    assert messages[0].files == (doc,)


def test_an_empty_user_turn_without_files_is_still_skipped():
    messages = build_messages([
        ReplayTurn("user", "   ", None),
        ReplayTurn("user", "real", None),
    ])
    assert [m.text for m in messages] == ["real"]
    assert messages[0].files == ()


def test_a_file_turn_after_a_reply_keeps_its_files(tmp_path):
    doc = tmp_path / "a.pdf"
    messages = build_messages([
        ReplayTurn("user", "q1", None),
        ReplayTurn("assistant", "a1", None),
        ReplayTurn("user", "q2", None, files=(doc,)),
    ])
    assert [m.role for m in messages] == ["user", "assistant", "user"]
    assert messages[2].files == (doc,)
    assert messages[0].files == ()


# Model flags in models.json

def test_real_models_json_flags_for_claude_and_local_models():
    # The full per-model pins, with the cloud request checks, are in test_files_adapters.py.
    registry = load_registry(MODELS_JSON)
    claude = [spec for spec in registry.models if spec.provider == PROVIDER]
    local = [spec for spec in registry.models if spec.provider == "local"]
    assert claude, "models.json must list at least one Claude model"
    assert all(spec.vision and spec.pdf for spec in claude)
    assert local, "models.json must list at least one local model"
    assert all(not spec.vision and not spec.pdf for spec in local)


def _doc(**extra) -> dict:
    doc = {
        "provider": "openai", "id": "gpt-test", "label": "Test",
        "input_per_mtok": 1.0, "output_per_mtok": 2.0, "cache_read_per_mtok": 0.1,
        "cache_write_per_mtok": {}, "price_tiers": [],
        "efforts": ["low", "medium"], "default_effort": "medium",
        "thinking_always_on": True,
    }
    doc.update(extra)
    return doc


def test_missing_flags_default_to_false():
    spec = parse_registry(json.dumps({"models": [_doc()]}), "t.json").models[0]
    assert spec.vision is False
    assert spec.pdf is False


def test_flags_read_true_when_set():
    spec = parse_registry(json.dumps({"models": [_doc(vision=True, pdf=True)]}), "t.json").models[0]
    assert spec.vision is True and spec.pdf is True


@pytest.mark.parametrize("flag", ["vision", "pdf"])
def test_a_flag_that_is_not_true_or_false_is_refused(flag):
    text = json.dumps({"models": [_doc(**{flag: "yes"})]})
    with pytest.raises(RegistryError, match=flag):
        parse_registry(text, "t.json")
