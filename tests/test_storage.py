"""Tests for app/core/storage.py. Offline, with a temporary data folder."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from dataclasses import fields
from datetime import datetime
from pathlib import Path

import pytest

from app.core import storage
from app.core.storage import (
    ConversationNotFoundError,
    ConversationStore,
    DamagedConversationError,
    InvalidConversationIdError,
    ReplayTurn,
    StorageError,
    Turn,
)

ID_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{4}_[0-9a-f]{4}")

EDGE_BODIES = [
    "",
    "x",
    "x\n",
    "x\n\n",
    "\n",
    "\n\n",
    "line one\r\nline two\r\n",
    "lone \r",
    "carriage\rreturn\r\n",
    "  sep \x85 next \x0c form \x0b vt \x1c fs   end",
    "---",
    "---\n---\n",
    "=== hello",
    "=== USER | ts: fake | files: [] ===",
    "\\=== hi",
    "\\\\=== hi",
    "===",
    "  === indented",
    "=== ASSISTANT | model: m | in: 1 | out: 1 | cost: 0.1 ===\n=== THINKING | effort: x ===",
    "smart “quotes” ‘here’ and emoji \U0001F600\U0001F44D\U0001F3FD",
    "trailing spaces   \n\\",
    "x\n=== y\n\\=== z\n",
    "\r\n=== \r\n",
]

RAW_BLOCKS = [
    {"type": "thinking", "thinking": "deep \U0001F600", "signature": "sig=="},
    {"type": "text", "text": "Hi “you”"},
    {"type": "image", "source": {"n": 1.5, "ok": True, "none": None, "list": [1, "two"]}},
]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "_now", lambda: datetime(2026, 11, 30, 16, 5).astimezone())
    return ConversationStore(tmp_path / "data")


def make(store, **overrides):
    values = dict(
        title="Chat",
        provider="anthropic",
        model="claude-x",
        effort="high",
        system_prompt="Be brief.",
        prompt_caching=True,
    )
    values.update(overrides)
    return store.create(**values)


def user(text, files=None, provider="anthropic", model="claude-x", raw=None):
    return Turn(role="user", text=text, files=files or [], provider=provider, model=model, raw_content=raw)


def assistant(text, thinking=None, provider="anthropic", model="claude-x", raw=None, partial=False):
    return Turn(
        role="assistant",
        text=text,
        thinking=thinking,
        thinking_effort="high" if thinking is not None else "",
        provider=provider,
        model=model,
        input_tokens=10,
        output_tokens=5,
        cost=0.00012,
        partial=partial,
        raw_content=raw,
    )


def txt_path(store, conv_id):
    return store._txt(conv_id)


def jsonl_rows(store, conv_id):
    lines = store._jsonl(conv_id).read_text(encoding="utf-8").split("\n")[:-1]
    return [json.loads(line) for line in lines]


def test_create_and_list_round_trip(store):
    header = make(store, title="Hello\r\nthere\nfriend \U0001F600 “quoted”", system_prompt="Line1\nLine2 ☺")
    assert ID_PATTERN.fullmatch(header.id)
    assert header.id.startswith("2026-11-30_1605_")
    assert header.title == "Hello there friend \U0001F600 “quoted”"
    assert store.list_headers() == [header]
    assert store.read(header.id).header == header
    assert txt_path(store, header.id).read_text(encoding="utf-8").startswith(f"---\nid: {header.id}\n")


def test_list_is_sorted_newest_first(store, monkeypatch):
    clock = iter(
        [
            datetime(2026, 11, 30, 15, 59).astimezone(),
            datetime(2026, 11, 30, 16, 7).astimezone(),
            datetime(2026, 11, 30, 16, 5).astimezone(),
        ]
    )
    monkeypatch.setattr(storage, "_now", lambda: next(clock))
    ids = [make(store).id for _ in range(3)]
    listed = [h.id for h in store.list_headers()]
    assert listed == sorted(ids, reverse=True)
    assert listed[0].startswith("2026-11-30_1607_")


def test_id_collision_retries_with_new_suffix(store, monkeypatch):
    monkeypatch.setattr(storage, "_new_suffix", lambda: next(suffixes))
    suffixes = iter(["aaaa", "aaaa", "bbbb"])
    first = make(store)
    second = make(store)
    assert first.id.endswith("_aaaa")
    assert second.id.endswith("_bbbb")


def test_id_collision_with_attachment_folder_is_avoided(store, monkeypatch):
    store.attachments_dir("2026-11-30_1605_cccc").mkdir(parents=True)
    monkeypatch.setattr(storage, "_new_suffix", lambda: next(suffixes))
    suffixes = iter(["cccc", "dddd"])
    assert make(store).id.endswith("_dddd")


def test_id_collision_gives_up_after_max_tries(store, monkeypatch):
    monkeypatch.setattr(storage, "_new_suffix", lambda: "aaaa")
    monkeypatch.setattr(storage, "MAX_ID_TRIES", 3)
    make(store)
    with pytest.raises(StorageError):
        make(store)


def test_parallel_create_gives_unique_ids(store):
    ids: list[str] = []
    lock = threading.Lock()

    def worker():
        for _ in range(15):
            header = make(store)
            with lock:
                ids.append(header.id)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ids) == 30
    assert len(set(ids)) == 30


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "../secrets",
        "2026-11-30_1605_ABCD",
        "2026-11-30_1605_abc",
        "2026-13-30_1605_abcd",
        "2026-11-30_2505_abcd",
        "２０２６-11-30_1605_abcd",
        "2026-11-30_1605_abcd\n",
        " 2026-11-30_1605_abcd",
        "2026-11-30_1605_abcd/..",
        None,
        123,
    ],
)
def test_invalid_ids_are_rejected(store, bad_id):
    calls = [
        lambda: store.read(bad_id),
        lambda: store.append_turns(bad_id, [user("x")]),
        lambda: store.rename(bad_id, "x"),
        lambda: store.update_settings(bad_id, provider="x"),
        lambda: store.delete(bad_id),
        lambda: store.replay(bad_id, "anthropic", "m"),
        lambda: store.attachments_dir(bad_id),
    ]
    for call in calls:
        with pytest.raises(InvalidConversationIdError):
            call()


def test_missing_conversation_raises_not_found(store):
    missing = "2026-11-30_1605_abcd"
    with pytest.raises(ConversationNotFoundError):
        store.read(missing)
    with pytest.raises(ConversationNotFoundError):
        store.delete(missing)


@pytest.mark.parametrize("body", EDGE_BODIES)
def test_body_round_trip_is_exact(store, body):
    header = make(store)
    store.append_turns(header.id, [user(body), assistant(body)])
    turns = store.read(header.id).turns
    assert [t.text for t in turns] == [body, body]


def test_many_edge_bodies_in_one_chat(store):
    header = make(store)
    store.append_turns(header.id, [user(body) for body in EDGE_BODIES])
    turns = store.read(header.id).turns
    assert [t.text for t in turns] == EDGE_BODIES


def test_escape_adds_one_backslash_to_marker_like_lines(store):
    header = make(store)
    store.append_turns(header.id, [user("=== hi\n\\=== x\n\\\\=== y\nplain")])
    lines = txt_path(store, header.id).read_text(encoding="utf-8").split("\n")
    assert "\\=== hi" in lines
    assert "\\\\=== x" in lines
    assert "\\\\\\=== y" in lines
    assert store.read(header.id).turns[0].text == "=== hi\n\\=== x\n\\\\=== y\nplain"


def test_special_file_names_round_trip(store):
    files = [
        "a|b, c === d.png",
        "=== USER | ts: x | files: [] ===",
        "é \U0001F600.txt",
        'q"uote.txt',
        "back\\slash ===.png",
        "x\ny.png",
    ]
    header = make(store)
    store.append_turns(header.id, [user("body", files=files)])
    turn = store.read(header.id).turns[0]
    assert turn.files == files
    assert turn.text == "body"


def test_assistant_metadata_and_thinking_round_trip(store):
    header = make(store)
    store.append_turns(header.id, [assistant("answer", thinking="Let me think\n=== no")])
    turn = store.read(header.id).turns[0]
    assert turn.thinking == "Let me think\n=== no"
    assert turn.thinking_effort == "high"
    assert turn.model == "claude-x"
    assert (turn.input_tokens, turn.output_tokens) == (10, 5)
    assert turn.cost == pytest.approx(0.00012, abs=1e-8)
    assert turn.partial is False


def test_thinking_text_never_reaches_replay(store):
    header = make(store)
    store.append_turns(header.id, [user("q"), assistant("answer", thinking="SECRET THOUGHT")])
    replay = store.replay(header.id, "anthropic", "claude-x")
    assert [t.text for t in replay] == ["q", "answer"]
    assert all(set(vars(t)) == {"role", "text", "raw_content", "files"} for t in replay)
    assert "SECRET THOUGHT" not in repr(replay)


def test_raw_blocks_are_equal_after_read_and_replay(store):
    header = make(store)
    store.append_turns(header.id, [user("q", raw=RAW_BLOCKS[1:2]), assistant("a", raw=RAW_BLOCKS)])
    conv = store.read(header.id)
    assert conv.turns[1].raw_content == RAW_BLOCKS
    assert conv.turns[0].raw_content == RAW_BLOCKS[1:2]
    replay = store.replay(header.id, "anthropic", "claude-x")
    assert replay[1].raw_content == RAW_BLOCKS
    assert replay[1].text == "a"


def test_sidecar_has_one_line_per_turn(store):
    header = make(store)
    store.append_turns(header.id, [user("a"), assistant("b", raw=RAW_BLOCKS)])
    store.append_turns(header.id, [user("c")])
    rows = jsonl_rows(store, header.id)
    assert [row["seq"] for row in rows] == [1, 2, 3]
    assert [row["role"] for row in rows] == ["user", "assistant", "user"]
    assert rows[1]["content"] == RAW_BLOCKS
    assert rows[1]["provider"] == "anthropic"
    assert rows[1]["model"] == "claude-x"


def test_partial_turn_stores_null_content_and_replays_text(store):
    header = make(store)
    raw = [{"type": "thinking", "thinking": "secret", "signature": "s"}, {"type": "text", "text": "Half"}]
    store.append_turns(header.id, [user("q"), assistant("Half", thinking="secret", raw=raw, partial=True)])
    turn = store.read(header.id).turns[1]
    assert turn.partial is True
    assert turn.thinking == "secret"
    assert turn.raw_content is None
    text = store._jsonl(header.id).read_text(encoding="utf-8")
    assert "secret" not in text
    assert jsonl_rows(store, header.id)[1]["content"] is None
    replay = store.replay(header.id, "anthropic", "claude-x")
    assert replay[1].raw_content is None
    assert replay[1].text == "Half"
    assert store.replay(header.id, "openai", "gpt-x")[1].raw_content is None


def test_replay_falls_back_to_text_when_sidecar_missing(store):
    header = make(store)
    store.append_turns(header.id, [user("q"), assistant("a", raw=RAW_BLOCKS)])
    store._jsonl(header.id).unlink()
    replay = store.replay(header.id, "anthropic", "claude-x")
    assert [t.raw_content for t in replay] == [None, None]
    assert [t.text for t in replay] == ["q", "a"]


def test_replay_falls_back_to_text_when_sidecar_damaged(store):
    header = make(store)
    store.append_turns(header.id, [user("q"), assistant("a", raw=RAW_BLOCKS)])
    with open(store._jsonl(header.id), "a", encoding="utf-8", newline="\n") as f:
        f.write("{broken json\n")
    replay = store.replay(header.id, "anthropic", "claude-x")
    assert [t.raw_content for t in replay] == [None, None]


def test_replay_falls_back_when_sidecar_row_is_missing(store):
    header = make(store)
    store.append_turns(header.id, [user("q", raw=RAW_BLOCKS[1:2]), assistant("a", raw=RAW_BLOCKS)])
    rows = store._jsonl(header.id).read_text(encoding="utf-8").split("\n")[:-1]
    store._jsonl(header.id).write_text("\n".join([rows[0]]) + "\n", encoding="utf-8", newline="\n")
    replay = store.replay(header.id, "anthropic", "claude-x")
    assert replay[0].raw_content == RAW_BLOCKS[1:2]
    assert replay[1].raw_content is None
    assert replay[1].text == "a"


def test_replay_text_only_for_other_provider(store):
    header = make(store)
    store.append_turns(header.id, [user("q", provider="anthropic"), assistant("a", raw=RAW_BLOCKS)])
    assert [t.raw_content for t in store.replay(header.id, "openai", "claude-x")] == [None, None]
    assert store.replay(header.id, "anthropic", "claude-x")[1].raw_content == RAW_BLOCKS


def test_replay_uses_text_for_turns_from_other_model(store):
    header = make(store)
    store.append_turns(
        header.id,
        [user("a1", model="A", raw=RAW_BLOCKS[1:2]), assistant("ra1", model="A", raw=RAW_BLOCKS)],
    )
    store.append_turns(
        header.id,
        [user("b1", model="B", raw=RAW_BLOCKS[1:2]), assistant("rb1", model="B", raw=RAW_BLOCKS)],
    )
    for_b = store.replay(header.id, "anthropic", "B")
    assert [t.raw_content is None for t in for_b] == [True, True, False, False]
    for_a = store.replay(header.id, "anthropic", "A")
    assert [t.raw_content is None for t in for_a] == [False, False, True, True]


def test_settings_change_is_visible_in_header(store):
    header = make(store)
    store.append_turns(header.id, [user("q")])
    changed = store.update_settings(header.id, provider="openai", model="gpt-x", effort="low")
    assert (changed.provider, changed.model, changed.effort) == ("openai", "gpt-x", "low")
    assert store.list_headers()[0].provider == "openai"
    assert store.read(header.id).turns[0].text == "q"


def test_rename_changes_only_the_header(store):
    header = make(store)
    store.append_turns(header.id, [user("body text\n")])
    before = txt_path(store, header.id).read_text(encoding="utf-8")
    renamed = store.rename(header.id, "New\r\ntitle")
    after = txt_path(store, header.id).read_text(encoding="utf-8")
    assert renamed.title == "New title"
    assert store.list_headers()[0].title == "New title"
    assert after.split("\n---\n", 1)[1] == before.split("\n---\n", 1)[1]


def test_header_scan_reads_no_body(store, monkeypatch):
    header = make(store)
    store.append_turns(header.id, [user("q")])
    with open(txt_path(store, header.id), "ab") as f:
        f.write(b"\xff\xfe not utf-8 \n=== USER | broken\n")

    def fail(*args, **kwargs):
        raise AssertionError("the body parser must not run during a header scan")

    monkeypatch.setattr(storage, "_parse_body", fail)
    assert store.list_headers() == [header]
    with pytest.raises(DamagedConversationError):
        store.read(header.id)


def test_damaged_headers_are_skipped(store):
    valid = make(store)
    data = store._dir
    cases = {
        "2026-11-30_1600_0000.txt": "",
        "2026-11-30_1601_0001.txt": "---\nid: 2026-11-30_1601_0001\ntitle: x\n",
        "2026-11-30_1602_0002.txt": "---\nid: 2026-11-30_1602_0002\ntitle: x\n---\n",
        "2026-11-30_1603_0003.txt": (
            "---\nid: 2026-11-30_1603_0003\ntitle: x\nprovider: p\nmodel: m\neffort: \n"
            "updated_at: t\nsystem_prompt: nope\nprompt_caching: false\n---\n"
        ),
        "2026-11-30_1604_0004.txt": (
            "---\nid: 2026-11-30_1699_0009\ntitle: x\nprovider: p\nmodel: m\neffort: \n"
            "updated_at: t\nsystem_prompt: \"\"\nprompt_caching: false\n---\n"
        ),
        "notes.txt": "---\n---\n",
    }
    for name, content in cases.items():
        (data / name).write_bytes(content.encode("utf-8"))
    assert store.list_headers() == [valid]
    with pytest.raises(DamagedConversationError):
        store.read("2026-11-30_1603_0003")


def test_damaged_body_is_reported_on_read(store):
    header = make(store)
    with open(txt_path(store, header.id), "ab") as f:
        f.write(b"stray text\n")
    with pytest.raises(DamagedConversationError):
        store.read(header.id)


def test_empty_conversation_reads_no_turns(store):
    header = make(store)
    assert store.read(header.id).turns == []
    assert store.replay(header.id, "anthropic", "claude-x") == []


def test_validation_fails_before_any_write(store):
    header = make(store)
    before = txt_path(store, header.id).read_bytes()
    with pytest.raises(ValueError):
        store.append_turns(header.id, [user("ok"), assistant("x", model="bad|model")])
    with pytest.raises(ValueError):
        store.append_turns(header.id, [assistant("x", raw=[{"bad": object()}])])
    with pytest.raises(ValueError):
        store.append_turns(header.id, [Turn(role="user", text="x", thinking="no")])
    assert txt_path(store, header.id).read_bytes() == before
    assert not store._jsonl(header.id).exists()


def test_crash_on_txt_replace_keeps_old_file(store, monkeypatch):
    header = make(store)
    store.append_turns(header.id, [user("first"), assistant("reply one", raw=RAW_BLOCKS)])
    old_txt = txt_path(store, header.id).read_bytes()
    real_replace = os.replace

    def crash_on_txt(src, dst):
        if str(dst).endswith(".txt"):
            raise OSError("simulated crash")
        return real_replace(src, dst)

    monkeypatch.setattr(storage.os, "replace", crash_on_txt)
    with pytest.raises(OSError):
        store.append_turns(header.id, [user("second")])
    monkeypatch.setattr(storage.os, "replace", real_replace)

    assert txt_path(store, header.id).read_bytes() == old_txt
    assert not list(store._dir.glob("*.tmp"))
    assert [t.text for t in store.read(header.id).turns] == ["first", "reply one"]
    replay = store.replay(header.id, "anthropic", "claude-x")
    assert len(replay) == 2
    assert replay[1].raw_content == RAW_BLOCKS
    assert len(jsonl_rows(store, header.id)) == 3  # the orphan row for "second"

    store.append_turns(header.id, [user("third")])
    assert [t.text for t in store.read(header.id).turns] == ["first", "reply one", "third"]
    rows = jsonl_rows(store, header.id)
    assert [row["seq"] for row in rows] == [1, 2, 3]
    assert rows[2]["content"] is None
    assert not list(store._dir.glob("*.bad*"))  # an orphan row is not damage


def test_crash_while_writing_tmp_keeps_old_file(store, monkeypatch):
    header = make(store)
    store.append_turns(header.id, [user("first")])
    old_txt = txt_path(store, header.id).read_bytes()
    old_jsonl = store._jsonl(header.id).read_bytes()

    real_fsync = os.fsync

    def broken_fsync(fd):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(storage.os, "fsync", broken_fsync)
    with pytest.raises(OSError):
        store.append_turns(header.id, [user("second")])
    monkeypatch.setattr(storage.os, "fsync", real_fsync)

    assert txt_path(store, header.id).read_bytes() == old_txt
    assert store._jsonl(header.id).read_bytes() == old_jsonl
    assert not list(store._dir.glob("*.tmp"))


def test_damaged_sidecar_is_rebuilt_from_valid_rows_on_append(store):
    header = make(store)
    store.append_turns(header.id, [user("q", raw=RAW_BLOCKS[1:2]), assistant("a", raw=RAW_BLOCKS)])
    with open(store._jsonl(header.id), "a", encoding="utf-8", newline="\n") as f:
        f.write("garbage\n")
    assert store.replay(header.id, "anthropic", "claude-x")[0].raw_content is None
    store.append_turns(header.id, [user("next", raw=RAW_BLOCKS[:1])])
    replay = store.replay(header.id, "anthropic", "claude-x")
    assert [t.text for t in replay] == ["q", "a", "next"]
    assert replay[0].raw_content == RAW_BLOCKS[1:2]
    assert replay[1].raw_content == RAW_BLOCKS
    assert replay[2].raw_content == RAW_BLOCKS[:1]
    assert (store._dir / f"{header.id}.jsonl.bad").read_bytes().endswith(b"garbage\n")


def test_temporary_sidecar_read_error_stops_append_before_writes(store, monkeypatch):
    header = make(store)
    store.append_turns(header.id, [user("q", raw=RAW_BLOCKS[1:2]), assistant("a", raw=RAW_BLOCKS)])
    old_txt = txt_path(store, header.id).read_bytes()
    old_jsonl = store._jsonl(header.id).read_bytes()
    real_read_bytes = Path.read_bytes

    def locked_sidecar(self):
        if self.suffix == ".jsonl":
            raise PermissionError("file is locked by another process")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", locked_sidecar)
    with pytest.raises(PermissionError):
        store.append_turns(header.id, [user("next")])
    monkeypatch.setattr(Path, "read_bytes", real_read_bytes)

    assert txt_path(store, header.id).read_bytes() == old_txt
    assert store._jsonl(header.id).read_bytes() == old_jsonl
    assert not list(store._dir.glob("*.bad*"))
    replay = store.replay(header.id, "anthropic", "claude-x")
    assert replay[1].raw_content == RAW_BLOCKS


def test_damaged_sidecar_copy_is_kept_and_not_overwritten(store):
    header = make(store)
    store.append_turns(header.id, [user("q", raw=RAW_BLOCKS[1:2])])
    jsonl = store._jsonl(header.id)
    bad = store._dir / f"{header.id}.jsonl.bad"
    bad_1 = store._dir / f"{header.id}.jsonl.bad.1"

    with open(jsonl, "a", encoding="utf-8", newline="\n") as f:
        f.write("first damage\n")
    store.append_turns(header.id, [user("second")])
    assert bad.read_bytes().endswith(b"first damage\n")
    assert not bad_1.exists()

    with open(jsonl, "a", encoding="utf-8", newline="\n") as f:
        f.write("second damage\n")
    store.append_turns(header.id, [user("third")])
    assert bad.read_bytes().endswith(b"first damage\n")
    assert bad_1.read_bytes().endswith(b"second damage\n")
    assert [t.text for t in store.read(header.id).turns] == ["q", "second", "third"]


def test_delete_removes_damaged_sidecar_copies(store):
    header = make(store)
    store.append_turns(header.id, [user("q")])
    with open(store._jsonl(header.id), "a", encoding="utf-8", newline="\n") as f:
        f.write("damage\n")
    store.append_turns(header.id, [user("r")])
    assert (store._dir / f"{header.id}.jsonl.bad").exists()
    store.delete(header.id)
    assert not list(store._dir.glob(f"{header.id}*"))


def test_atomic_writes_leave_no_tmp_files(store):
    header = make(store)
    store.append_turns(header.id, [user("q"), assistant("a")])
    store.rename(header.id, "t")
    assert not list(store._dir.glob("*.tmp"))


def test_delete_removes_all_files(store):
    header = make(store)
    store.append_turns(header.id, [user("q", raw=RAW_BLOCKS[:1])])
    attachments = store.attachments_dir(header.id)
    attachments.mkdir(parents=True)
    (attachments / "file.png").write_bytes(b"png")
    store.delete(header.id)
    assert not txt_path(store, header.id).exists()
    assert not store._jsonl(header.id).exists()
    assert not attachments.exists()
    assert store.list_headers() == []
    with pytest.raises(ConversationNotFoundError):
        store.read(header.id)
    with pytest.raises(ConversationNotFoundError):
        store.delete(header.id)


def test_two_threads_on_different_conversations(store):
    first = make(store)
    second = make(store)
    errors: list[BaseException] = []

    def writer(conv_id):
        try:
            for i in range(20):
                store.append_turns(
                    conv_id,
                    [user(f"u{i}"), assistant(f"a{i}", raw=[{"type": "text", "text": f"a{i}"}])],
                )
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    def reader():
        try:
            for _ in range(20):
                store.list_headers()
                conv = store.read(first.id)
                assert len(conv.turns) % 2 == 0
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [
        threading.Thread(target=writer, args=(first.id,)),
        threading.Thread(target=writer, args=(second.id,)),
        threading.Thread(target=reader),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(store.read(first.id).turns) == 40
    assert len(store.read(second.id).turns) == 40


def test_two_threads_on_the_same_conversation(store):
    header = make(store)
    errors: list[BaseException] = []

    def writer(tag):
        try:
            for i in range(10):
                store.append_turns(header.id, [user(f"{tag}-{i}"), assistant(f"{tag}-{i}-r", raw=RAW_BLOCKS[:1])])
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(tag,)) for tag in ("A", "B")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    turns = store.read(header.id).turns
    assert len(turns) == 40
    assert {t.text for t in turns} == {f"{tag}-{i}{suffix}" for tag in "AB" for i in range(10) for suffix in ("", "-r")}
    rows = jsonl_rows(store, header.id)
    assert [row["seq"] for row in rows] == list(range(1, 41))
    assert all(t.raw_content is not None for t in store.replay(header.id, "anthropic", "claude-x")[1::2])


def test_replace_retries_after_permission_error(store, monkeypatch):
    header = make(store)
    real_replace = os.replace
    calls: list[str] = []

    def locked_once(src, dst):
        calls.append(str(dst))
        if len(calls) == 1:
            raise PermissionError("another process has the file open")
        return real_replace(src, dst)

    monkeypatch.setattr(storage.os, "replace", locked_once)
    store.append_turns(header.id, [user("after the lock")])
    monkeypatch.setattr(storage.os, "replace", real_replace)

    assert len(calls) == 3  # sidecar fails once, then sidecar and .txt succeed
    assert [t.text for t in store.read(header.id).turns] == ["after the lock"]
    assert not list(store._dir.glob("*.tmp"))


def test_replace_always_failing_keeps_old_file(store, monkeypatch):
    header = make(store)
    store.append_turns(header.id, [user("first")])
    old_txt = txt_path(store, header.id).read_bytes()
    old_jsonl = store._jsonl(header.id).read_bytes()
    real_replace = os.replace
    calls: list[str] = []

    def always_locked(src, dst):
        calls.append(str(dst))
        raise PermissionError("another process has the file open")

    monkeypatch.setattr(storage.os, "replace", always_locked)
    started = time.monotonic()
    with pytest.raises(PermissionError):
        store.append_turns(header.id, [user("second")])
    elapsed = time.monotonic() - started
    monkeypatch.setattr(storage.os, "replace", real_replace)

    assert len(calls) > 1
    assert 0.9 <= elapsed < 5.0
    assert txt_path(store, header.id).read_bytes() == old_txt
    assert store._jsonl(header.id).read_bytes() == old_jsonl
    assert not list(store._dir.glob("*.tmp"))


def test_delete_failure_keeps_txt_and_retry_succeeds(store, monkeypatch):
    header = make(store)
    store.append_turns(header.id, [user("q", raw=RAW_BLOCKS[1:2])])
    attachments = store.attachments_dir(header.id)
    attachments.mkdir(parents=True)
    (attachments / "file.png").write_bytes(b"png")
    real_rmtree = shutil.rmtree

    def broken_rmtree(path, *args, **kwargs):
        raise OSError("simulated failure while removing attachments")

    monkeypatch.setattr(storage.shutil, "rmtree", broken_rmtree)
    with pytest.raises(OSError):
        store.delete(header.id)
    monkeypatch.setattr(storage.shutil, "rmtree", real_rmtree)

    assert txt_path(store, header.id).exists()
    assert store.list_headers() == [store.read(header.id).header]

    store.delete(header.id)
    assert not txt_path(store, header.id).exists()
    assert not store._jsonl(header.id).exists()
    assert not attachments.exists()
    assert store.list_headers() == []
    with pytest.raises(ConversationNotFoundError):
        store.read(header.id)


def test_unknown_cost_round_trips_as_none(store):
    header = make(store)
    unknown = assistant("no price known")
    unknown.cost = None
    zero = assistant("free reply")
    zero.cost = 0.0
    store.append_turns(header.id, [unknown, zero])
    text = txt_path(store, header.id).read_text(encoding="utf-8")
    assert "| cost: unknown ===" in text
    assert "| cost: 0.00000000 ===" in text
    turns = store.read(header.id).turns
    assert turns[0].cost is None
    assert turns[1].cost == 0.0
    assert Turn(role="assistant", text="no cost given").cost is None


# Cache counts in the assistant sidecar row

def cache_turn(text="answer", read=7, write=3, partial=False):
    turn = assistant(text, partial=partial)
    turn.cache_read_tokens = read
    turn.cache_write_tokens = write
    return turn


def rewrite_rows(store, conv_id, edit):
    rows = jsonl_rows(store, conv_id)
    edit(rows)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    store._jsonl(conv_id).write_text(text, encoding="utf-8")


def test_cache_counts_round_trip_through_the_sidecar(store):
    header = make(store)
    store.append_turns(header.id, [user("q"), cache_turn(read=0, write=12)])
    turn = store.read(header.id).turns[1]
    assert (turn.cache_read_tokens, turn.cache_write_tokens) == (0, 12)
    row = jsonl_rows(store, header.id)[1]
    assert row["cache_read_tokens"] == 0 and row["cache_write_tokens"] == 12


def test_cache_counts_do_not_change_the_txt_block(store):
    with_counts = cache_turn(read=123456, write=654321)
    without = assistant("answer")
    assert storage._turn_text(with_counts) == storage._turn_text(without)


def test_none_counts_are_null_in_the_row(store):
    header = make(store)
    store.append_turns(header.id, [assistant("plain")])
    row = jsonl_rows(store, header.id)[0]
    assert row["cache_read_tokens"] is None and row["cache_write_tokens"] is None
    turn = store.read(header.id).turns[0]
    assert turn.cache_read_tokens is None and turn.cache_write_tokens is None


def test_user_row_has_no_cache_fields(store):
    header = make(store)
    store.append_turns(header.id, [user("q")])
    assert "cache_read_tokens" not in jsonl_rows(store, header.id)[0]


def test_old_row_without_cache_fields_loads_as_none(store):
    header = make(store)
    store.append_turns(header.id, [user("q"), cache_turn()])

    def drop(rows):
        for row in rows:
            row.pop("cache_read_tokens", None)
            row.pop("cache_write_tokens", None)

    rewrite_rows(store, header.id, drop)
    turn = store.read(header.id).turns[1]
    assert turn.text == "answer"
    assert turn.cache_read_tokens is None and turn.cache_write_tokens is None
    assert store.replay(header.id, "anthropic", "claude-x")[1].text == "answer"


@pytest.mark.parametrize("bad", [-1, True, False, "12", 1.5, 2.0, [1], {"n": 1}])
def test_bad_count_in_a_row_gives_none_and_keeps_the_chat(store, bad):
    header = make(store)
    turn = cache_turn()
    turn.raw_content = [RAW_BLOCKS[1]]
    store.append_turns(header.id, [user("q"), turn])
    before = store.replay(header.id, "anthropic", "claude-x")

    rewrite_rows(store, header.id, lambda rows: rows[1].update(cache_read_tokens=bad))
    loaded = store.read(header.id).turns[1]
    assert loaded.cache_read_tokens is None
    assert loaded.cache_write_tokens == 3
    assert loaded.text == "answer"
    assert store.replay(header.id, "anthropic", "claude-x") == before


def test_missing_sidecar_gives_none_counts(store):
    header = make(store)
    store.append_turns(header.id, [user("q"), cache_turn()])
    store._jsonl(header.id).unlink()
    turn = store.read(header.id).turns[1]
    assert turn.text == "answer"
    assert turn.cache_read_tokens is None and turn.cache_write_tokens is None


def test_damaged_sidecar_gives_none_counts(store):
    header = make(store)
    store.append_turns(header.id, [user("q"), cache_turn()])
    store._jsonl(header.id).write_text("{not json\n", encoding="utf-8")
    turn = store.read(header.id).turns[1]
    assert turn.text == "answer"
    assert turn.cache_read_tokens is None and turn.cache_write_tokens is None


def test_counts_stay_with_their_own_row(store):
    header = make(store)
    store.append_turns(header.id, [
        user("q1"), cache_turn("a1", read=1, write=2), user("q2"), assistant("a2"),
    ])
    turns = store.read(header.id).turns
    assert (turns[1].cache_read_tokens, turns[1].cache_write_tokens) == (1, 2)
    assert (turns[3].cache_read_tokens, turns[3].cache_write_tokens) == (None, None)


def test_user_turn_never_gets_counts_from_its_row(store):
    header = make(store)
    store.append_turns(header.id, [user("q"), assistant("a")])
    rewrite_rows(store, header.id, lambda rows: rows[0].update(cache_read_tokens=5, cache_write_tokens=6))
    turn = store.read(header.id).turns[0]
    assert turn.cache_read_tokens is None and turn.cache_write_tokens is None


def test_rename_settings_and_later_appends_keep_counts(store):
    header = make(store)
    store.append_turns(header.id, [user("q"), cache_turn(read=4, write=8)])
    store.rename(header.id, "New name")
    store.update_settings(header.id, system_prompt="Other")
    store.append_turns(header.id, [user("q2"), assistant("a2")])
    turn = store.read(header.id).turns[1]
    assert (turn.cache_read_tokens, turn.cache_write_tokens) == (4, 8)


def test_append_after_damaged_sidecar_keeps_valid_counts(store):
    header = make(store)
    store.append_turns(header.id, [user("q"), cache_turn(read=4, write=8)])
    with open(store._jsonl(header.id), "a", encoding="utf-8") as f:
        f.write("garbage\n")
    store.append_turns(header.id, [user("q2"), assistant("a2")])
    turns = store.read(header.id).turns
    assert (turns[1].cache_read_tokens, turns[1].cache_write_tokens) == (4, 8)


def test_partial_turn_keeps_its_counts_and_replays_text(store):
    header = make(store)
    store.append_turns(header.id, [user("q"), cache_turn(read=2, write=3, partial=True)])
    turn = store.read(header.id).turns[1]
    assert turn.partial is True
    assert (turn.cache_read_tokens, turn.cache_write_tokens) == (2, 3)
    assert store.replay(header.id, "anthropic", "claude-x")[1].raw_content is None


def test_replay_turns_have_no_cache_fields(store):
    header = make(store)
    store.append_turns(header.id, [user("q"), cache_turn(read=4, write=8)])
    replay = store.replay(header.id, "anthropic", "claude-x")
    assert not any("cache" in f.name for f in fields(ReplayTurn))
    assert "cache" not in repr(replay)


@pytest.mark.parametrize("bad", [-1, True, "3", 1.5])
def test_bad_count_on_write_is_refused_before_any_write(store, bad):
    header = make(store)
    store.append_turns(header.id, [user("q")])
    txt_before = txt_path(store, header.id).read_bytes()
    jsonl_before = store._jsonl(header.id).read_bytes()
    turn = cache_turn()
    turn.cache_write_tokens = bad
    with pytest.raises(ValueError):
        store.append_turns(header.id, [turn])
    assert txt_path(store, header.id).read_bytes() == txt_before
    assert store._jsonl(header.id).read_bytes() == jsonl_before
