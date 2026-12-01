"""Tests for app.core.batches. Offline: a fake client stands in for the Anthropic API.

No test calls a real Anthropic API. TEST_KEY is a fake value. Each test uses a
pytest temporary folder as its data folder.
"""
from __future__ import annotations

import copy
import csv
import json
import os
import subprocess
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import patch

import pytest

from app.core import batches
from app.core.batches import (
    BatchEngine,
    BatchError,
    BatchPoller,
    _chunks,
    _release_process_lock,
)
from app.core.files import AttachmentStore
from app.core.ledger import COLUMNS, Ledger
from app.core.registry import parse_registry
from app.core.storage import ConversationStore

TEST_KEY = "test-key-not-real-batch-0001"
HAIKU = "claude-haiku-5-5"
MODEL = {
    "provider": "anthropic", "id": HAIKU, "label": "Haiku test",
    "input_per_mtok": 0.1, "output_per_mtok": 0.5, "cache_read_per_mtok": 0.01,
    "cache_write_per_mtok": {"5m": 0.125, "1h": 0.2}, "price_tiers": [],
    "efforts": ["low", "medium"], "default_effort": "medium", "thinking_always_on": True,
}
REGISTRY = parse_registry(json.dumps({"models": [MODEL]}))
# A registry without the Haiku model, and one without its "medium" effort.
REGISTRY_NO_MODEL = parse_registry(json.dumps({"models": [{**MODEL, "id": "claude-other-test"}]}))
REGISTRY_NO_MEDIUM = parse_registry(json.dumps({"models": [
    {**MODEL, "efforts": ["low"], "default_effort": "low"}]}))
# (100 input * 0.1 + 50 output * 0.5) / 1e6, halved for the batch price
EXPECTED_COST = Decimal("0.0000175")


class Crash(BaseException):
    """Stands for a process crash. It is not an Exception, so the engine does not catch it."""


def message_for(custom_id: str, stop_reason: str = "end_turn") -> dict[str, Any]:
    """Return a recorded-style Message object as the batch result carries it."""
    return {
        "id": f"msg_{custom_id}", "type": "message", "role": "assistant", "model": HAIKU,
        "content": [
            {"type": "thinking", "thinking": "Plan the answer.", "signature": f"sig-{custom_id}"},
            {"type": "text", "text": f"Answer {custom_id}"},
        ],
        "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {
            "input_tokens": 100, "output_tokens": 50,
            "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
        },
    }


class FakeServer:
    """A batch server. It keeps the batches and the calls. A test sets the outcomes."""

    def __init__(self) -> None:
        self.batches: dict[str, dict[str, Any]] = {}
        self.creates: list[list[str]] = []  # batches that exist
        self.attempts = 0  # create calls, including refused ones
        self.bodies: list[list[dict[str, Any]]] = []
        self.cancels: list[str] = []
        self.lose_next_reply = False
        self.fail_next_create: Exception | None = None
        self.block_retrieve = False
        self.outcomes: dict[str, str] = {}  # custom_id -> succeeded, errored, canceled or expired
        self.stop_reasons: dict[str, str] = {}
        self.usage_overrides: dict[str, dict[str, Any]] = {}  # custom_id -> usage fields to replace
        self.gate: threading.Event | None = None  # when set, create waits here until the test sets it
        self.reverse_results = False
        self.fail_open: Exception | None = None  # raised by the next client factory call
        self.fail_retrieve: set[str] = set()  # batch IDs whose status read fails
        self.archived: set[str] = set()  # batch IDs whose results are gone
        self.fail_download: bool = False  # the results download stops after one row
        self.downloads = 0  # results downloads that started
        self.after_create: Callable[[], None] | None = None  # runs after a successful create

    def client(self) -> FakeClient:
        if self.fail_open is not None:
            error, self.fail_open = self.fail_open, None
            raise error  # the client cannot open: no call reaches the server
        return FakeClient(self)

    def create(self, requests: list[dict[str, Any]]) -> SimpleNamespace:
        self.attempts += 1
        if self.gate is not None:
            self.gate.wait(5)
        if self.fail_next_create is not None:
            error, self.fail_next_create = self.fail_next_create, None
            raise error  # the server refuses the call: no batch exists
        bid = f"msgbatch_{len(self.batches) + 1:03d}"
        ids = [r["custom_id"] for r in requests]
        self.batches[bid] = {"ids": ids, "ended": False, "created": datetime.now(timezone.utc)}
        self.creates.append(ids)
        self.bodies.append(copy.deepcopy(list(requests)))
        if self.lose_next_reply:
            self.lose_next_reply = False
            raise TimeoutError("the reply was lost")  # the batch exists, the caller gets no ID
        if self.after_create is not None:
            self.after_create()
        return SimpleNamespace(id=bid, processing_status="in_progress")

    def _view(self, bid: str) -> SimpleNamespace:
        info = self.batches[bid]
        total = len(info["ids"])
        ended = info["ended"]
        counts = SimpleNamespace(processing=0 if ended else total, succeeded=0, errored=0,
                                 canceled=0, expired=0)
        if ended:
            for cid in info["ids"]:
                kind = self.outcomes.get(cid, "succeeded")
                setattr(counts, kind, getattr(counts, kind) + 1)
        archived_at = datetime.now(timezone.utc) if bid in self.archived else None
        return SimpleNamespace(id=bid, created_at=info["created"], request_counts=counts,
                               processing_status="ended" if ended else "in_progress",
                               archived_at=archived_at)

    def retrieve(self, bid: str) -> SimpleNamespace:
        return self._view(bid)

    def list(self, limit: int = 20) -> list[SimpleNamespace]:
        return [self._view(bid) for bid in reversed(list(self.batches))]

    def cancel(self, bid: str) -> None:
        self.cancels.append(bid)

    def finish_all(self) -> None:
        for info in self.batches.values():
            info["ended"] = True

    def results(self, bid: str) -> list[dict[str, Any]]:
        info = self.batches[bid]
        if not info["ended"]:
            raise RuntimeError("the batch has not ended")
        rows = []
        for cid in info["ids"]:
            kind = self.outcomes.get(cid, "succeeded")
            if kind == "succeeded":
                message = message_for(cid, self.stop_reasons.get(cid, "end_turn"))
                message["usage"].update(self.usage_overrides.get(cid, {}))
                result = {"type": "succeeded", "message": message}
            elif kind == "errored":
                result = {"type": "errored", "error": {
                    "type": "error", "error": {"type": "invalid_request_error", "message": "bad field"}}}
            else:
                result = {"type": kind}
            rows.append({"custom_id": cid, "result": result})
        return list(reversed(rows)) if self.reverse_results else rows


class FakeClient:
    """One client of the fake server. ``close`` wakes a blocked call, as a real close does."""

    def __init__(self, server: FakeServer) -> None:
        self.server = server
        self.closed = threading.Event()
        self.messages = SimpleNamespace(batches=self)

    def close(self) -> None:
        self.closed.set()

    def create(self, requests: list[dict[str, Any]], timeout: Any = None) -> SimpleNamespace:
        return self.server.create(list(requests))

    def retrieve(self, batch_id: str) -> SimpleNamespace:
        if batch_id in self.server.fail_retrieve:
            raise ConnectionError("the batch server is down")
        if self.server.block_retrieve:
            self.closed.wait(5)
            raise ConnectionError("the client was closed")
        return self.server.retrieve(batch_id)

    def list(self, limit: int = 20) -> list[SimpleNamespace]:
        return self.server.list(limit)

    def cancel(self, batch_id: str) -> None:
        self.server.cancel(batch_id)

    def results(self, batch_id: str) -> Any:
        self.server.downloads += 1
        rows = self.server.results(batch_id)
        if not self.server.fail_download:
            return rows

        def cut_after_one_row() -> Any:
            yield rows[0]
            raise ConnectionError("the download was cut")

        return cut_after_one_row()


class World:
    """One data folder with its store, ledger and fake server. A restart makes a new engine."""

    def __init__(self, base: Path) -> None:
        self.root = base / "data"
        self.store = ConversationStore(self.root)
        self.ledger = Ledger(self.root / "usage_ledger.csv")
        self.server = FakeServer()
        self.engines: list[BatchEngine] = []

    def engine(self, registry: Any = REGISTRY) -> BatchEngine:
        engine = BatchEngine(self.root, store=self.store, ledger=self.ledger, registry=registry,
                             api_key=TEST_KEY, client_factory=self.server.client)
        self.engines.append(engine)
        return engine

    def stored_file(self, base: Path, text: str = "Notes for the batch.\n") -> tuple[str, str]:
        """Stage a text file in a new chat. Return (conv_id, stored name)."""
        conv = self.store.create(provider="anthropic", model=HAIKU, effort="medium")
        src = base / "notes.txt"
        src.write_text(text, encoding="utf-8")
        stored = AttachmentStore(self.root).stage(src, conv.id)
        return conv.id, stored.name

    def ledger_rows(self) -> list[dict[str, str]]:
        if not self.ledger.path.exists():
            return []
        with open(self.ledger.path, encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        return [dict(zip(COLUMNS, row)) for row in rows[1:] if len(row) == len(COLUMNS)]

    def chats_with_turns(self) -> dict[str, list[Any]]:
        found = {}
        for header in self.store.list_headers():
            turns = self.store.read(header.id).turns
            if turns:
                found[header.id] = turns
        return found

    def all_text(self) -> str:
        """Return the text of every file under the data folder, for the key scan."""
        parts = []
        for path in self.root.rglob("*"):
            # The lock file is held by the open engine, so Windows refuses to read it.
            if path.is_file() and path.name != ".lock":
                parts.append(path.read_bytes().decode("utf-8", errors="replace"))
        return "\n".join(parts)


def enqueue_plain(engine: BatchEngine, count: int = 1, **overrides: Any) -> list[str]:
    ids = []
    for index in range(count):
        values = dict(model=HAIKU, effort="medium")
        values.update(overrides)
        ids.append(engine.enqueue(f"Question {index}", **values).custom_id)
    return ids


def states(engine: BatchEngine) -> dict[str, str]:
    return {item.custom_id: item.state for item in engine.items()}


def resolve_all_unknown(engine: BatchEngine) -> None:
    """Act as the owner: adopt the single matching batch, or confirm that none was sent."""
    groups = {item.group for item in engine.items() if item.state == "unknown"}
    for group in groups:
        found = engine.candidates(group)
        if len(found) == 1:
            engine.resolve_unknown(group, batch_id=found[0]["id"])
        else:
            assert not found, "ambiguous candidates"
            engine.resolve_unknown(group, confirm_not_sent=True)


def test_enqueue_persists_and_reloads(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 2)
    engine.close()
    reloaded = world.engine()
    assert [i.custom_id for i in reloaded.items()] == ids
    assert all(i.state == "queued" for i in reloaded.items())


@pytest.mark.parametrize("bad_id", ["", "has space", "x" * 65, "dot.id", "été"])
def test_enqueue_refuses_bad_custom_id(tmp_path: Path, bad_id: str) -> None:
    engine = World(tmp_path).engine()
    with pytest.raises(BatchError, match="custom_id"):
        engine.enqueue("Hi", model=HAIKU, effort="medium", custom_id=bad_id)


def test_enqueue_refuses_duplicate_id_bad_model_effort_and_empty_text(tmp_path: Path) -> None:
    engine = World(tmp_path).engine()
    engine.enqueue("Hi", model=HAIKU, effort="medium", custom_id="same")
    with pytest.raises(BatchError, match="already"):
        engine.enqueue("Hi", model=HAIKU, effort="medium", custom_id="same")
    with pytest.raises(BatchError, match="not an Anthropic model"):
        engine.enqueue("Hi", model="gpt-x", effort="medium")
    with pytest.raises(BatchError, match="not valid"):
        engine.enqueue("Hi", model=HAIKU, effort="xhigh")
    with pytest.raises(BatchError, match="empty"):
        engine.enqueue("   ", model=HAIKU, effort="medium")


def test_enqueue_refuses_missing_attachment(tmp_path: Path) -> None:
    world = World(tmp_path)
    conv, name = world.stored_file(tmp_path)
    engine = world.engine()
    with pytest.raises(BatchError, match="missing"):
        engine.enqueue("Hi", model=HAIKU, effort="medium", files=[(conv, "gone.txt")])
    with pytest.raises(BatchError, match="not valid"):
        engine.enqueue("Hi", model=HAIKU, effort="medium", files=[("../x", name)])


def test_submit_sends_one_batch_without_stream_speed_or_fallbacks(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 2, system_prompt="Be short.")
    batch_ids = engine.submit_queued()
    assert len(batch_ids) == 1 and len(world.server.creates) == 1
    assert world.server.creates[0] == ids
    params = world.server.bodies[0][0]["params"]
    for key in ("stream", "speed", "fallbacks"):
        assert key not in params
    assert params["model"] == HAIKU
    assert params["output_config"] == {"effort": "medium"}
    assert params["system"] == "Be short."
    assert states(engine) == {cid: "submitted" for cid in ids}
    log_text = (world.root / "batches" / f"{batch_ids[0]}.txt").read_text(encoding="utf-8")
    assert "created group=" in log_text and TEST_KEY not in log_text


def test_caching_flag_uses_one_hour_breakpoints(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    enqueue_plain(engine, 1, system_prompt="Shared rules.", prompt_caching=True)
    engine.submit_queued()
    params = world.server.bodies[0][0]["params"]
    assert params["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert params["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_chunks_keep_to_the_count_and_size_budget() -> None:
    def fake(i: int, n: int) -> tuple[Any, dict[str, Any], int]:
        return (SimpleNamespace(custom_id=f"c{i}"), {"custom_id": f"c{i}"}, n)

    prepared = [fake(0, 10), fake(1, 10), fake(2, 10)]
    with patch.object(batches, "PACK_BYTES", 25):
        assert [len(c) for c in _chunks(prepared)] == [2, 1]
    prepared = [fake(i, 1) for i in range(5)]
    with patch.object(batches, "MAX_REQUESTS", 2):
        assert [len(c) for c in _chunks(prepared)] == [2, 2, 1]


def test_submit_splits_by_request_count(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    enqueue_plain(engine, 5)
    with patch.object(batches, "MAX_REQUESTS", 2):
        made = engine.submit_queued()
    assert len(made) == 3
    assert [len(ids) for ids in world.server.creates] == [2, 2, 1]


def test_oversize_request_is_rejected_and_never_sent(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 1)
    with patch.object(batches, "PACK_BYTES", 10):
        assert engine.submit_queued() == []
    assert world.server.creates == []
    item = engine.item(ids[0])
    assert item.state == "rejected" and "too large" in item.error


def test_attachment_deleted_after_enqueue_is_rejected_at_submit(tmp_path: Path) -> None:
    world = World(tmp_path)
    conv, name = world.stored_file(tmp_path)
    engine = world.engine()
    cid = engine.enqueue("Read it", model=HAIKU, effort="medium", files=[(conv, name)]).custom_id
    world.store.attachment_file(conv, name).unlink()
    assert engine.submit_queued() == []
    assert world.server.creates == []
    assert engine.item(cid).state == "rejected"


def test_lost_reply_leaves_items_unknown_and_never_resends(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 2)
    world.server.lose_next_reply = True
    with pytest.raises(BatchError, match="owner"):
        engine.submit_queued()
    assert set(states(engine).values()) == {"unknown"}
    assert len(world.server.creates) == 1
    engine.close()

    restarted = world.engine()  # a restart keeps the unknown state
    assert set(states(restarted).values()) == {"unknown"}
    assert restarted.submit_queued() == []
    assert restarted.refresh() == {}
    assert len(world.server.creates) == 1
    group = restarted.item(ids[0]).group
    found = restarted.candidates(group)
    assert len(found) == 1
    with pytest.raises(BatchError, match="candidate"):
        restarted.resolve_unknown(group, batch_id="msgbatch_999")
    restarted.resolve_unknown(group, batch_id=found[0]["id"])
    assert set(states(restarted).values()) == {"submitted"}

    world.server.finish_all()
    restarted.refresh()
    assert set(states(restarted).values()) == {"done"}
    assert len(world.server.creates) == 1


def test_owner_may_confirm_no_batch_was_sent(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 1)
    world.server.lose_next_reply = True
    with pytest.raises(BatchError):
        engine.submit_queued()
    group = engine.item(ids[0]).group
    with pytest.raises(BatchError, match="confirm"):
        engine.resolve_unknown(group)
    engine.resolve_unknown(group, confirm_not_sent=True)
    assert engine.item(ids[0]).state == "queued"
    assert len(engine.submit_queued()) == 1
    assert len(world.server.creates) == 2  # the second send happened only after the owner step


def test_create_failure_marks_unknown_and_stops_later_chunks(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    enqueue_plain(engine, 3)
    world.server.fail_next_create = Exception("provider said no")
    with patch.object(batches, "MAX_REQUESTS", 1), pytest.raises(BatchError):
        engine.submit_queued()
    assert world.server.attempts == 1  # the later chunks were never sent
    assert sorted(states(engine).values()) == ["queued", "queued", "unknown"]


def test_results_in_any_order_make_one_chat_and_one_ledger_row_each(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 4)
    world.server.outcomes = {ids[1]: "errored", ids[2]: "canceled", ids[3]: "expired"}
    world.server.reverse_results = True
    engine.submit_queued()
    assert engine.refresh() == {engine.item(ids[0]).batch_id: "in_progress"}
    world.server.finish_all()
    engine.refresh()
    assert set(states(engine).values()) == {"done"}
    assert engine.item(ids[1]).result == "errored" and engine.item(ids[1]).error
    assert engine.item(ids[2]).result == "canceled" and engine.item(ids[3]).result == "expired"
    chats = world.chats_with_turns()
    assert len(chats) == 1
    assert [t.role for t in next(iter(chats.values()))] == ["user", "assistant"]
    rows = world.ledger_rows()
    assert len(rows) == 1
    row = rows[0]
    assert row["custom_id"] == ids[0] and row["batch"] == "true"
    assert row["batch_id"] == engine.item(ids[0]).batch_id
    assert Decimal(row["cost_usd"]) == EXPECTED_COST
    assert row["partial"] == "false" and row["estimated"] == "false"


def test_refusal_and_max_tokens_are_complete_billed_replies(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 2)
    world.server.stop_reasons = {ids[0]: "refusal", ids[1]: "max_tokens"}
    engine.submit_queued()
    world.server.finish_all()
    engine.refresh()
    assert engine.item(ids[0]).result == "refusal"
    assert engine.item(ids[1]).result == "max_tokens"
    assert len(world.chats_with_turns()) == 2
    rows = world.ledger_rows()
    assert len(rows) == 2 and all(r["partial"] == "false" for r in rows)
    assert all(Decimal(r["cost_usd"]) == EXPECTED_COST for r in rows)


def test_raw_blocks_are_kept_in_the_sidecar(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 1)
    engine.submit_queued()
    world.server.finish_all()
    engine.refresh()
    conv_id = engine.item(ids[0]).conv_id
    reply = world.store.read(conv_id).turns[1]
    assert reply.raw_content == message_for(ids[0])["content"]
    assert reply.text == f"Answer {ids[0]}" and reply.thinking == "Plan the answer."
    assert reply.input_tokens == 100 and reply.output_tokens == 50


def test_attached_file_is_copied_into_the_new_chat(tmp_path: Path) -> None:
    world = World(tmp_path)
    conv, name = world.stored_file(tmp_path, "Attached text\n")
    engine = world.engine()
    cid = engine.enqueue("Summarise", model=HAIKU, effort="medium", files=[(conv, name)]).custom_id
    engine.submit_queued()
    world.server.finish_all()
    engine.refresh()
    new_conv = engine.item(cid).conv_id
    user_turn = world.store.read(new_conv).turns[0]
    assert user_turn.files == [name]
    assert world.store.attachment_file(new_conv, name).read_text(encoding="utf-8") == "Attached text\n"


def test_second_run_makes_no_chat_and_no_ledger_row(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    enqueue_plain(engine, 2)
    engine.submit_queued()
    world.server.finish_all()
    engine.refresh()
    before = (len(world.chats_with_turns()), len(world.ledger_rows()))
    engine.close()
    again = world.engine()
    assert again.refresh() == {}
    assert again.submit_queued() == []
    assert (len(world.chats_with_turns()), len(world.ledger_rows())) == before
    assert len(world.server.creates) == 1


def test_submit_sends_only_the_items_the_owner_confirmed(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    confirmed = frozenset(enqueue_plain(engine, 2))
    late = enqueue_plain(engine, 1)[0]
    for wrong in (confirmed, frozenset(), confirmed | {late, "gone"}):
        with pytest.raises(BatchError, match="queue changed"):
            engine.submit_queued(wrong)
    assert world.server.attempts == 0 and set(states(engine).values()) == {"queued"}
    assert len(engine.submit_queued(confirmed | {late})) == 1


def test_an_item_queued_during_the_preparation_is_not_sent(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    confirmed = frozenset(enqueue_plain(engine, 1))
    build, late = engine._request, []

    def request(item: Any) -> Any:
        if not late:
            late.extend(enqueue_plain(engine, 1))
        return build(item)

    engine._request = request
    engine.submit_queued(confirmed)
    assert states(engine)[late[0]] == "queued"
    assert all(states(engine)[cid] == "submitted" for cid in confirmed)


def test_two_submits_at_once_send_each_item_once(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    enqueue_plain(engine, 2)
    world.server.gate = threading.Event()
    first = threading.Thread(target=engine.submit_queued)
    first.start()
    deadline = time.monotonic() + 5
    while world.server.attempts == 0 and time.monotonic() < deadline:
        time.sleep(0.01)  # test wait only: the first submit is inside create
    try:
        with pytest.raises(BatchError, match="running"):
            engine.submit_queued()
    finally:
        world.server.gate.set()
        first.join(5)
    assert world.server.attempts == 1
    assert len(world.server.creates) == 1


def test_one_batch_cannot_be_adopted_by_two_groups(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    first_id, second_id = enqueue_plain(engine, 2)
    world.server.lose_next_reply = True
    with patch.object(batches, "MAX_REQUESTS", 1), pytest.raises(BatchError):
        engine.submit_queued()  # the first item is lost; the second stays queued
    lost = engine.item(first_id)
    # Make a second unknown group that the same one-item batch would match.
    engine._commit({second_id: replace(engine.item(second_id), state="unknown", group="other",
                                       intent_at=lost.intent_at)})
    engine.resolve_unknown(lost.group, batch_id=engine.candidates(lost.group)[0]["id"])
    with pytest.raises(BatchError, match="already used"):
        engine.resolve_unknown("other", batch_id=engine.item(first_id).batch_id)
    assert engine.item(second_id).state == "unknown"


def test_cache_writes_without_a_split_are_priced_at_the_batch_ttl(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    cid = enqueue_plain(engine, 1, prompt_caching=True, system_prompt="Rules.")[0]
    world.server.usage_overrides = {cid: {"cache_creation": None, "cache_creation_input_tokens": 1000}}
    engine.submit_queued()
    world.server.finish_all()
    engine.refresh()
    row = world.ledger_rows()[0]
    # (100 * 0.1 + 50 * 0.5 + 1000 * 0.2 for a 1h write) / 1e6, halved for the batch price
    assert Decimal(row["cost_usd"]) == Decimal("0.0001175")
    assert row["cache_write_1h_tokens"] == "1000" and row["cache_write_5m_tokens"] == "0"


def test_batch_reply_keeps_cache_counts_in_its_sidecar_row(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    cid = enqueue_plain(engine, 1)[0]
    world.server.usage_overrides = {cid: {
        "cache_read_input_tokens": 300, "cache_creation_input_tokens": 200,
        "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 200},
    }}
    engine.submit_queued()
    world.server.finish_all()
    engine.refresh()
    reply = world.store.read(engine.item(cid).conv_id).turns[1]
    assert (reply.cache_read_tokens, reply.cache_write_tokens) == (300, 200)


def test_poller_keeps_running_after_an_os_error() -> None:
    second_poll = threading.Event()

    class Stub:
        closed = False

        def __init__(self) -> None:
            self.calls = 0

        def refresh(self) -> dict[str, str]:
            self.calls += 1
            if self.calls == 1:
                raise OSError("the file is held by another program")
            second_poll.set()  # the thread went on after the error
            return {}

    stub = Stub()
    poller = BatchPoller(stub, interval=0.01)  # type: ignore[arg-type]
    poller.start()
    assert second_poll.wait(5)
    assert poller.stop(timeout=2.0) is True
    assert stub.calls >= 2


def test_damaged_queue_lines_are_kept_aside(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    good = enqueue_plain(engine, 1)[0]
    engine.close()
    queue = world.root / "batches" / "queue.jsonl"
    with open(queue, "ab") as f:
        f.write(b"this is not json\n")
        f.write(b'{"cut": tru')  # a cut last line has no line end
    reloaded = world.engine()
    assert [i.custom_id for i in reloaded.items()] == [good]
    aside = (world.root / "batches" / "queue.damaged.txt").read_bytes()
    assert b"this is not json" in aside and b'{"cut": tru' in aside
    assert b"this is not json" not in queue.read_bytes()


def test_submitting_items_become_unknown_on_load(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 1)
    item = engine.item(ids[0])
    row = item.to_row() | {"state": "submitting", "group": "g1", "intent_at": "2026-11-30T10:00:00+01:00"}
    engine.close()
    (world.root / "batches" / "queue.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    reloaded = world.engine()
    assert reloaded.item(ids[0]).state == "unknown"
    assert reloaded.submit_queued() == [] and world.server.creates == []


def test_a_second_process_is_refused_until_the_first_closes(tmp_path: Path) -> None:
    world = World(tmp_path)
    first = world.engine()
    with pytest.raises(BatchError, match="Another Basictalk process"):
        world.engine()
    first.close()
    assert world.engine() is not None


def test_cancel_only_open_batches(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    enqueue_plain(engine, 1)
    with pytest.raises(BatchError, match="not open"):
        engine.cancel("msgbatch_001")
    engine.submit_queued()
    bid = engine.open_batch_ids()[0]
    engine.cancel(bid)
    assert world.server.cancels == [bid]
    assert "cancel requested" in (world.root / "batches" / f"{bid}.txt").read_text(encoding="utf-8")


def test_close_stops_a_blocked_poll_quickly(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    enqueue_plain(engine, 1)
    engine.submit_queued()
    world.server.block_retrieve = True
    poller = BatchPoller(engine, interval=0.01)
    poller.start()
    time.sleep(0.05)  # test wait only: let the poll block in retrieve
    started = time.monotonic()
    engine.close()
    assert poller.stop(timeout=2.0) is True
    assert time.monotonic() - started < 2.0


def test_poller_applies_results_on_its_own(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    cid = enqueue_plain(engine, 1)[0]
    engine.submit_queued()
    world.server.finish_all()
    poller = BatchPoller(engine, interval=0.01)
    poller.start()
    deadline = time.monotonic() + 5
    while engine.item(cid).state != "done" and time.monotonic() < deadline:
        time.sleep(0.01)  # test wait only
    poller.stop(timeout=2.0)
    engine.close()
    assert engine.item(cid).state == "done"
    assert len(world.ledger_rows()) == 1


def test_key_never_reaches_a_file_a_log_or_an_error(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    enqueue_plain(engine, 1)
    world.server.fail_next_create = Exception(f"echo {TEST_KEY}")
    with pytest.raises(BatchError) as info:
        engine.submit_queued()
    assert TEST_KEY not in str(info.value)
    assert TEST_KEY not in repr(engine)
    world.server.finish_all()
    engine.refresh()
    engine.close()
    assert TEST_KEY not in world.all_text()


def test_ledger_has_batch_entry_ignores_damaged_rows(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    cid = enqueue_plain(engine, 1)[0]
    engine.submit_queued()
    world.server.finish_all()
    engine.refresh()
    bid = engine.item(cid).batch_id
    assert world.ledger.has_batch_entry(bid, cid)
    assert not world.ledger.has_batch_entry(bid, "other")
    assert not world.ledger.has_batch_entry("msgbatch_000", cid)
    cut = world.ledger.path.read_bytes()
    world.ledger.path.write_bytes(cut[:-5])  # the row loses its line end
    assert not world.ledger.has_batch_entry(bid, cid)


def _run_flow(world: World, when: str, at: int) -> bool:
    """Run one submit and poll with a crash at write number ``at``. Return True when the crash fired."""
    engine = world.engine()
    counter = {"n": 0}
    fired = {"value": False}

    def tick() -> bool:
        counter["n"] += 1
        return counter["n"] == at

    real_replace = os.replace
    real_append = Ledger.append

    def crashing_replace(src: Any, dst: Any) -> None:
        if tick():
            fired["value"] = True
            if when == "before":
                raise Crash()
            real_replace(src, dst)
            raise Crash()
        real_replace(src, dst)

    def crashing_append(self: Ledger, entry: Any) -> None:
        if tick():
            fired["value"] = True
            if when == "before":
                raise Crash()
            real_append(self, entry)
            if when == "cut":
                size = self.path.stat().st_size
                with open(self.path, "r+b") as f:
                    f.truncate(size - 4)  # the row loses its end
            raise Crash()
        real_append(self, entry)

    try:
        with patch.object(os, "replace", crashing_replace), \
                patch.object(Ledger, "append", crashing_append):
            engine.submit_queued()
            world.server.finish_all()
            engine.refresh()
            engine.refresh()
    except Crash:
        pass
    _release_process_lock(engine._lock_fd)  # the crashed process releases its lock
    return fired["value"]


@pytest.mark.parametrize("when", ["before", "after", "cut"])
def test_crash_at_every_write_keeps_one_send_one_chat_one_row(tmp_path: Path, when: str) -> None:
    crashes = 0
    for at in range(1, 400):
        base = tmp_path / f"{when}-{at}"
        world = World(base)
        setup = world.engine()
        ids = enqueue_plain(setup, 1)
        conv, name = world.stored_file(base)
        ids.append(setup.enqueue("Read the file", model=HAIKU, effort="medium",
                                 files=[(conv, name)]).custom_id)
        setup.close()
        if not _run_flow(world, when, at):
            break
        crashes += 1
        restarted = world.engine()
        resolve_all_unknown(restarted)
        restarted.submit_queued()
        world.server.finish_all()
        restarted.refresh()
        restarted.refresh()
        assert set(states(restarted).values()) == {"done"}, f"crash at {at}"
        assert len(world.server.creates) == 1, f"crash at {at}: batch sent {len(world.server.creates)} times"
        assert len(world.chats_with_turns()) == len(ids), f"crash at {at}: chat count"
        assert sorted(r["custom_id"] for r in world.ledger_rows()) == sorted(ids), f"crash at {at}"
        assert all(Decimal(r["cost_usd"]) == EXPECTED_COST for r in world.ledger_rows())
        assert TEST_KEY not in world.all_text()
        restarted.close()
        # a third run changes nothing
        again = world.engine()
        assert again.refresh() == {} and again.submit_queued() == []
        assert len(world.chats_with_turns()) == len(ids)
        assert len(world.ledger_rows()) == len(ids)
    assert crashes > 10, "the crash loop did not reach the writes"


def wait_until(check: Callable[[], bool], seconds: float = 5.0) -> bool:
    """Poll ``check`` until it is true or the time runs out. Test wait only."""
    deadline = time.monotonic() + seconds
    while not check() and time.monotonic() < deadline:
        time.sleep(0.01)
    return check()


def one_batch_with_one_saved_row(world: World) -> tuple[BatchEngine, list[str], str, Path]:
    """Submit two items as one batch. Save only the first row of the batch. Return the parts."""
    engine = world.engine()
    ids = enqueue_plain(engine, 2)
    engine.submit_queued()
    bid = engine.item(ids[0]).batch_id
    assert engine.item(ids[1]).batch_id == bid
    world.server.finish_all()
    results = world.root / "batches" / "results"
    results.mkdir(parents=True, exist_ok=True)
    path = results / f"{bid}.jsonl"
    path.write_text(json.dumps(world.server.results(bid)[0]) + "\n", encoding="utf-8")
    return engine, ids, bid, path


def test_one_failing_batch_does_not_stop_the_others(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 2)
    with patch.object(batches, "MAX_REQUESTS", 1):
        engine.submit_queued()
    first, second = engine.item(ids[0]).batch_id, engine.item(ids[1]).batch_id
    world.server.finish_all()
    world.server.fail_retrieve = {first}
    assert engine.refresh() == {first: "error", second: "ended"}
    assert engine.item(ids[1]).state == "done"
    assert engine.item(ids[0]).state == "submitted"
    with pytest.raises(BatchError):
        engine.refresh(first)  # one requested batch still raises


@pytest.mark.parametrize("damage", ["missing", "damaged"])
def test_a_saved_file_with_a_missing_or_damaged_row_is_downloaded_again(tmp_path: Path, damage: str) -> None:
    world = World(tmp_path)
    engine, ids, bid, path = one_batch_with_one_saved_row(world)
    if damage == "damaged":
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"custom_id": "' + ids[1] + '", "res')  # a cut line with no line end
    engine.refresh()
    assert set(states(engine).values()) == {"done"}
    assert world.server.downloads == 1


def test_a_failed_download_keeps_the_old_results_file(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine, ids, bid, path = one_batch_with_one_saved_row(world)
    before = path.read_bytes()
    world.server.fail_download = True
    assert engine.refresh() == {bid: "error"}
    assert path.read_bytes() == before  # the old file is kept until a new one is complete
    world.server.fail_download = False
    engine.refresh()
    assert set(states(engine).values()) == {"done"}
    assert world.server.downloads == 2


def test_close_waits_for_a_running_submit(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 1)
    world.server.gate = threading.Event()
    submit = threading.Thread(target=engine.submit_queued, daemon=True)
    submit.start()
    assert wait_until(lambda: world.server.attempts == 1)  # the submit is inside create
    closer = threading.Thread(target=engine.close, daemon=True)
    closer.start()
    closer.join(0.3)  # test wait only: close must not finish while the submit runs
    try:
        assert closer.is_alive(), "close returned while the submit still ran"
        with pytest.raises(BatchError, match="Another Basictalk process"):
            world.engine()  # the process lock is still held
    finally:
        world.server.gate.set()
        submit.join(5)
        closer.join(5)
    assert not closer.is_alive() and not submit.is_alive()
    assert engine.item(ids[0]).state == "submitted"
    assert world.engine() is not None  # the lock is free after the submit ended


def test_open_client_failure_returns_items_to_queued(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 2)
    world.server.fail_open = OSError("no network socket")
    with pytest.raises(BatchError, match="Nothing was sent"):
        engine.submit_queued()
    assert states(engine) == {cid: "queued" for cid in ids}
    assert world.server.attempts == 0
    assert len(engine.submit_queued()) == 1  # the next submit sends both items
    assert len(world.server.creates) == 1


def test_close_during_submit_leaves_the_unsent_items_queued(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 2)
    closers: list[threading.Thread] = []

    def close_then_wait() -> None:
        closer = threading.Thread(target=engine.close, daemon=True)
        closer.start()
        closers.append(closer)
        assert wait_until(lambda: engine.closed)  # the flag is set before close waits for the submit

    world.server.after_create = close_then_wait
    with patch.object(batches, "MAX_REQUESTS", 1), pytest.raises(BatchError):
        engine.submit_queued()  # the second chunk finds the engine closed
    closers[0].join(5)
    assert not closers[0].is_alive()
    assert world.server.attempts == 1
    assert [engine.item(cid).state for cid in ids] == ["submitted", "queued"]


@pytest.mark.parametrize("gone", ["file", "model", "effort"])
def test_reply_is_saved_when_a_file_model_or_effort_is_gone(tmp_path: Path, gone: str) -> None:
    world = World(tmp_path)
    conv, name = world.stored_file(tmp_path)
    engine = world.engine()
    files = [(conv, name)] if gone == "file" else []
    cid = engine.enqueue("Read it", model=HAIKU, effort="medium", files=files).custom_id
    engine.submit_queued()
    world.server.finish_all()
    if gone == "file":
        world.store.attachment_file(conv, name).unlink()
    engine.close()
    registry = {"file": REGISTRY, "model": REGISTRY_NO_MODEL, "effort": REGISTRY_NO_MEDIUM}[gone]
    restarted = world.engine(registry)
    restarted.refresh()
    item = restarted.item(cid)
    assert item.state == "done" and item.result == "succeeded"
    turns = world.store.read(item.conv_id).turns
    assert [t.role for t in turns] == ["user", "assistant"]
    assert turns[0].files == []
    rows = world.ledger_rows()
    assert len(rows) == 1 and row_matches(rows[0], cid)
    if gone == "file":
        assert name in item.error and Decimal(rows[0]["cost_usd"]) == EXPECTED_COST
    elif gone == "effort":
        assert "effort" in item.error and Decimal(rows[0]["cost_usd"]) == EXPECTED_COST
    else:
        assert item.error and rows[0]["cost_usd"] == ""  # the cost is blank


def row_matches(row: dict[str, str], cid: str) -> bool:
    return row["custom_id"] == cid and row["batch"] == "true"


@pytest.mark.parametrize("phase", ["build", "apply"])
def test_items_are_read_while_a_build_or_an_apply_runs(tmp_path: Path, phase: str) -> None:
    world = World(tmp_path)
    engine = world.engine()
    enqueue_plain(engine, 2)
    entered, release = threading.Event(), threading.Event()

    def paused(real: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            entered.set()
            release.wait(5)  # test wait only: the step waits until the reader has run
            return real(*args, **kwargs)
        return wrapper

    if phase == "build":
        patcher = patch.object(batches.adapter, "build_params", paused(batches.adapter.build_params))
        work = engine.submit_queued
    else:
        engine.submit_queued()
        world.server.finish_all()
        patcher = patch.object(Ledger, "append", paused(Ledger.append))
        work = engine.refresh
    seen: list[int] = []
    worker = threading.Thread(target=work, daemon=True)
    reader = threading.Thread(target=lambda: seen.append(len(engine.items())), daemon=True)
    with patcher:
        worker.start()
        try:
            assert entered.wait(5)
            reader.start()
            reader.join(2)
            assert not reader.is_alive(), "items() waited for the guard"
            assert seen == [2]
        finally:
            release.set()
            worker.join(5)
            reader.join(5)


def test_candidates_follow_the_created_log(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    (cid,) = enqueue_plain(engine, 1)
    world.server.lose_next_reply = True
    with pytest.raises(BatchError):
        engine.submit_queued()  # batch 001 exists, but the reply was lost
    group = engine.item(cid).group
    engine._log("msgbatch_001", f"created group={group} requests=1")
    world.server.create([{"custom_id": "outside"}])  # a second batch of the same size, with no log
    assert [c["id"] for c in engine.candidates(group)] == ["msgbatch_001"]
    # Another item now uses the named batch. No other batch may be offered in its place.
    other = enqueue_plain(engine, 1)[0]
    engine._commit({other: replace(engine.item(other), state="submitted", batch_id="msgbatch_001",
                                   group="g-other")})
    assert engine.candidates(group) == []


def test_candidates_skip_batches_other_items_use(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    first, second = enqueue_plain(engine, 2)
    world.server.lose_next_reply = True
    with patch.object(batches, "MAX_REQUESTS", 1), pytest.raises(BatchError):
        engine.submit_queued()  # batch 001 is lost; the second item stays queued
    group = engine.item(first).group
    engine.submit_queued()  # the second item goes as batch 002
    assert engine.item(second).batch_id == "msgbatch_002"
    assert [c["id"] for c in engine.candidates(group)] == ["msgbatch_001"]


def test_archived_batch_expires_its_items_without_a_download(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    ids = enqueue_plain(engine, 2)
    engine.submit_queued()
    bid = engine.item(ids[0]).batch_id
    world.server.finish_all()
    world.server.archived.add(bid)
    assert engine.refresh() == {bid: "archived"}
    assert world.server.downloads == 0
    for cid in ids:
        item = engine.item(cid)
        assert item.state == "done" and item.result == "expired"
        assert "archived" in item.error
    assert world.chats_with_turns() == {} and world.ledger_rows() == []


def request(text: str, **values: Any) -> dict[str, Any]:
    return {"text": text, "model": HAIKU, "effort": "medium", **values}


def test_enqueue_many_writes_the_queue_once(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    real_commit = engine._commit
    calls: list[int] = []

    def spy(changes: Any) -> None:
        calls.append(len(changes))
        real_commit(changes)

    with patch.object(engine, "_commit", side_effect=spy):
        items = engine.enqueue_many([request("one", custom_id="a1"), request("two", custom_id="a2")])
    assert calls == [2]
    assert [i.custom_id for i in items] == ["a1", "a2"]
    assert states(engine) == {"a1": "queued", "a2": "queued"}


def test_enqueue_many_empty_list_writes_nothing(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    assert engine.enqueue_many([]) == []
    assert not (world.root / "batches" / "queue.jsonl").exists()


def test_enqueue_many_bad_item_in_the_middle_changes_nothing(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    enqueue_plain(engine, 1)
    queue = world.root / "batches" / "queue.jsonl"
    before = queue.read_bytes()
    with pytest.raises(BatchError, match="Request 2.*not an Anthropic model"):
        engine.enqueue_many([request("ok", custom_id="ok1"),
                             request("bad", model="gpt-x", custom_id="bad1"),
                             request("ok", custom_id="ok2")])
    assert len(engine.items()) == 1
    assert queue.read_bytes() == before


@pytest.mark.parametrize("override", [
    {"custom_id": "same"},          # a duplicate inside the list
    {"custom_id": "queued"},        # a duplicate of an item already queued
    {"text": "  "},                 # empty text
    {"effort": "xhigh"},            # an effort the model does not have
    {"files": [["../x", "a.txt"]]}, # a bad attachment reference
    {"unknown": 1},                 # a field enqueue does not know
])
def test_enqueue_many_refuses_the_whole_list(tmp_path: Path, override: dict[str, Any]) -> None:
    world = World(tmp_path)
    engine = world.engine()
    engine.enqueue("earlier", model=HAIKU, effort="medium", custom_id="queued")
    first = request("first", custom_id="same")
    second = {**request("second", custom_id="later"), **override}
    with pytest.raises(BatchError, match="Request 2"):
        engine.enqueue_many([first, second])
    assert [i.custom_id for i in engine.items()] == ["queued"]


def test_enqueue_many_refuses_a_closed_engine(tmp_path: Path) -> None:
    engine = World(tmp_path).engine()
    engine.close()
    with pytest.raises(BatchError, match="closed"):
        engine.enqueue_many([request("hi")])


def test_enqueue_refuses_a_non_mapping_request(tmp_path: Path) -> None:
    engine = World(tmp_path).engine()
    with pytest.raises(BatchError, match="Request 1"):
        engine.enqueue_many(["not a mapping"])  # type: ignore[list-item]


def test_confirm_not_sent_is_refused_when_a_log_names_the_batch(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    (cid,) = enqueue_plain(engine, 1)
    world.server.lose_next_reply = True
    with pytest.raises(BatchError):
        engine.submit_queued()  # the batch exists on the server, the reply was lost
    group = engine.item(cid).group
    engine._log("msgbatch_001", f"created group={group} requests=1")
    with pytest.raises(BatchError, match="msgbatch_001"):
        engine.resolve_unknown(group, confirm_not_sent=True)
    assert engine.item(cid).state == "unknown"
    assert len(world.server.creates) == 1
    assert len(engine.submit_queued()) == 0 and len(world.server.creates) == 1


def test_reply_without_a_model_name_and_no_spec_uses_the_item_model() -> None:
    item = batches.BatchItem(custom_id="b1", created_at="2026-11-30T10:00:00+01:00", model=HAIKU,
                             effort="medium", system_prompt="", prompt_caching=False, text="Hi")
    message = message_for("b1")
    del message["model"]
    reply = batches._reply(item, message, None, REGISTRY_NO_MODEL)
    assert reply.requested_model == HAIKU
    assert reply.replied_model == HAIKU
    assert reply.cost_usd is None  # the model is not in the registry


def test_damaged_log_bytes_do_not_stop_the_candidate_search(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    (cid,) = enqueue_plain(engine, 1)
    world.server.lose_next_reply = True
    with pytest.raises(BatchError):
        engine.submit_queued()
    group = engine.item(cid).group
    engine._log("msgbatch_001", f"created group={group} requests=1")
    log_path = world.root / "batches" / "msgbatch_001.txt"
    log_path.write_bytes(b"\xff\xfe not text\n" + log_path.read_bytes())
    assert [c["id"] for c in engine.candidates(group)] == ["msgbatch_001"]


def test_removed_effort_keeps_the_cost_and_notes_the_effort(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    cid = enqueue_plain(engine, 1)[0]
    engine.submit_queued()
    world.server.finish_all()
    engine.close()
    restarted = world.engine(REGISTRY_NO_MEDIUM)
    restarted.refresh()
    item = restarted.item(cid)
    assert item.state == "done" and item.result == "succeeded"
    assert Decimal(world.ledger_rows()[0]["cost_usd"]) == EXPECTED_COST
    assert "effort" in item.error and batches.MODEL_GONE_NOTE not in item.error


@pytest.mark.parametrize("state", ["queued", "rejected", "done"])
def test_remove_allows_queued_rejected_and_done(tmp_path: Path, state: str) -> None:
    world = World(tmp_path)
    engine = world.engine()
    (cid,) = enqueue_plain(engine, 1)
    if state != "queued":
        engine._commit({cid: replace(engine.item(cid), state=state)})
    engine.remove(cid)
    assert cid not in states(engine)


@pytest.mark.parametrize("state", ["submitting", "unknown", "submitted"])
def test_remove_refuses_items_that_may_cost_money(tmp_path: Path, state: str) -> None:
    world = World(tmp_path)
    engine = world.engine()
    (cid,) = enqueue_plain(engine, 1)
    engine._commit({cid: replace(engine.item(cid), state=state, batch_id="msgbatch_001", group="g1")})
    with pytest.raises(BatchError, match="cost money"):
        engine.remove(cid)
    assert engine.item(cid).state == state


def test_remove_unknown_id_raises(tmp_path: Path) -> None:
    engine = World(tmp_path).engine()
    with pytest.raises(BatchError, match="No queued item"):
        engine.remove("missing")


def test_remove_refuses_a_closed_engine(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    (cid,) = enqueue_plain(engine, 1)
    engine.close()
    with pytest.raises(BatchError, match="closed"):
        engine.remove(cid)


def test_failed_write_keeps_the_item_in_memory_and_on_disk(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    (cid,) = enqueue_plain(engine, 1)
    before = engine.item(cid)
    with patch.object(batches, "_atomic_write", side_effect=OSError("disk full")):
        with pytest.raises(OSError):
            engine.remove(cid)
    assert engine.item(cid) == before
    engine.close()
    assert world.engine().item(cid) == before


def test_removal_survives_a_reload(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    first, second = enqueue_plain(engine, 2)
    engine.remove(first)
    engine.close()
    reloaded = world.engine()
    assert [i.custom_id for i in reloaded.items()] == [second]


def test_removing_one_item_leaves_the_other_unchanged(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    first, second = enqueue_plain(engine, 2)
    before = engine.item(second)
    engine.remove(first)
    assert engine.item(second) == before


def test_remove_during_a_submit_is_refused_at_once(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    first, second = enqueue_plain(engine, 2)
    world.server.gate = threading.Event()
    with patch.object(batches, "MAX_REQUESTS", 1):  # the second item waits in a later chunk
        submit = threading.Thread(target=engine.submit_queued, daemon=True)
        submit.start()
        assert wait_until(lambda: world.server.attempts == 1)  # the submit is inside create
        try:
            with pytest.raises(BatchError, match="A submit is running"):
                engine.remove(second)
            assert engine.item(second).state == "queued"
        finally:
            world.server.gate.set()
            submit.join(5)
    assert not submit.is_alive()


def test_removal_deletes_no_attachment_or_chat(tmp_path: Path) -> None:
    world = World(tmp_path)
    conv, name = world.stored_file(tmp_path, "Keep me\n")
    engine = world.engine()
    cid = engine.enqueue("Read it", model=HAIKU, effort="medium", files=[(conv, name)]).custom_id
    engine.remove(cid)
    assert world.store.attachment_file(conv, name).is_file()
    assert world.store.read(conv).turns == []


# Own files: batches/files/<custom_id>/

UNSAFE_NAMES = ["../x", "a/b", "a\\b", "C:x", "CON", "..", "x:stream", ""]


def source_file(base: Path, name: str, text: str) -> Path:
    """Write one source file outside the data folder. Return its path."""
    path = base / "sources" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def own_root(world: World) -> Path:
    return world.root / "batches" / "files"


def own_dir(world: World, custom_id: str) -> Path:
    return own_root(world) / custom_id


def sent_params(world: World, index: int = 0) -> str:
    """Return the JSON text of the params of one sent request."""
    return json.dumps(world.server.bodies[index][0]["params"], ensure_ascii=False)


def queue_rows(world: World) -> list[dict[str, Any]]:
    queue = world.root / "batches" / "queue.jsonl"
    return [json.loads(line) for line in queue.read_text(encoding="utf-8").splitlines()]


def write_queue_rows(world: World, rows: list[dict[str, Any]]) -> None:
    queue = world.root / "batches" / "queue.jsonl"
    queue.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_old_queue_row_without_own_files_loads_and_submits(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    (cid,) = enqueue_plain(engine, 1)
    engine.close()
    rows = queue_rows(world)
    for row in rows:
        del row["own_files"]
    write_queue_rows(world, rows)
    reloaded = world.engine()
    assert reloaded.item(cid).own_files == ()
    assert not (world.root / "batches" / batches.ASIDE_NAME).exists()
    assert len(reloaded.submit_queued()) == 1
    assert world.server.creates == [[cid]]


def test_own_files_keep_their_order_and_survive_a_reload(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    charlie = source_file(tmp_path, "c.txt", "Charlie text\n")
    alpha = source_file(tmp_path, "a.txt", "Alpha text\n")
    bravo = source_file(tmp_path, "b.txt", "Bravo text\n")
    again = source_file(tmp_path / "again", "a.txt", "Alpha again\n")
    item = engine.enqueue("Read", model=HAIKU, effort="medium", paths=[charlie, alpha, bravo, again])
    assert item.own_files == ("c.txt", "a.txt", "b.txt", "a-2.txt")
    engine.close()
    reloaded = world.engine()
    assert reloaded.item(item.custom_id).own_files == ("c.txt", "a.txt", "b.txt", "a-2.txt")
    reloaded.submit_queued()
    sent = sent_params(world)
    positions = [sent.index(text) for text in ("Charlie text", "Alpha text", "Bravo text", "Alpha again")]
    assert positions == sorted(positions)


@pytest.mark.parametrize("bad", ["missing", "gif"])
def test_failed_copy_queues_nothing_and_leaves_no_folder(tmp_path: Path, bad: str) -> None:
    world = World(tmp_path)
    engine = world.engine()
    good = source_file(tmp_path, "good.txt", "Good text\n")
    if bad == "missing":
        second = tmp_path / "sources" / "gone.txt"
    else:
        second = tmp_path / "sources" / "picture.txt"
        second.write_bytes(b"GIF89a" + b"\x00" * 16)
    with pytest.raises(BatchError):
        engine.enqueue("Read", model=HAIKU, effort="medium", paths=[good, second])
    assert engine.items() == []
    assert list(own_root(world).iterdir()) == []


def test_failed_queue_write_removes_the_new_folder(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    src = source_file(tmp_path, "a.txt", "Alpha text\n")
    with patch.object(batches, "_atomic_write", side_effect=OSError("disk full")):
        with pytest.raises(BatchError, match="Nothing was queued"):
            engine.enqueue("Read", model=HAIKU, effort="medium", paths=[src])
    assert engine.items() == []
    assert list(own_root(world).iterdir()) == []
    assert src.read_text(encoding="utf-8") == "Alpha text\n"


def test_own_files_refuse_a_custom_id_and_count_as_content(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    src = source_file(tmp_path, "a.txt", "Alpha text\n")
    with pytest.raises(BatchError, match="custom_id"):
        engine.enqueue("Read", model=HAIKU, effort="medium", paths=[src], custom_id="mine")
    with pytest.raises(BatchError, match="list of paths"):
        engine.enqueue("Read", model=HAIKU, effort="medium", paths=str(src))
    assert not (own_root(world) / "mine").exists()
    item = engine.enqueue("", model=HAIKU, effort="medium", paths=[src])
    assert item.own_files == ("a.txt",)
    with pytest.raises(BatchError, match="empty"):
        engine.enqueue("   ", model=HAIKU, effort="medium")
    with pytest.raises(BatchError, match="Unknown field"):
        engine.enqueue_many([request("Hi", paths=[str(src)])])


def test_remove_deletes_the_own_folder_and_nothing_else(tmp_path: Path) -> None:
    world = World(tmp_path)
    conv, name = world.stored_file(tmp_path, "Stored text\n")
    engine = world.engine()
    src = source_file(tmp_path, "a.txt", "Alpha text\n")
    item = engine.enqueue("Read", model=HAIKU, effort="medium", files=[(conv, name)], paths=[src])
    assert own_dir(world, item.custom_id).is_dir()
    engine.remove(item.custom_id)
    assert not own_dir(world, item.custom_id).exists()
    assert world.store.attachment_file(conv, name).read_text(encoding="utf-8") == "Stored text\n"
    assert world.store.read(conv).turns == []
    assert src.is_file()


def test_a_chat_apply_deletes_the_own_folder_after_the_chat_is_saved(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    src = source_file(tmp_path, "a.txt", "Alpha text\n")
    cid = engine.enqueue("Summarise", model=HAIKU, effort="medium", paths=[src]).custom_id
    engine.submit_queued()
    world.server.finish_all()
    engine.refresh()
    item = engine.item(cid)
    assert item.state == "done" and item.conv_id
    assert not own_dir(world, cid).exists()
    assert world.store.read(item.conv_id).turns[0].files == ["a.txt"]
    stored = world.store.attachment_file(item.conv_id, "a.txt")
    assert stored.read_text(encoding="utf-8") == "Alpha text\n"


@pytest.mark.parametrize("when", ["apply", "remove"])
def test_crash_before_the_folder_delete_is_swept_on_restart(tmp_path: Path, when: str) -> None:
    world = World(tmp_path)
    engine = world.engine()
    src = source_file(tmp_path, "a.txt", "Alpha text\n")
    cid = engine.enqueue("Read", model=HAIKU, effort="medium", paths=[src]).custom_id
    with patch.object(BatchEngine, "_remove_own_folder", side_effect=Crash):
        if when == "apply":
            engine.submit_queued()
            world.server.finish_all()
            with pytest.raises(Crash):
                engine.refresh()
        else:
            with pytest.raises(Crash):
                engine.remove(cid)
    _release_process_lock(engine._lock_fd)  # the crashed process releases its lock
    assert own_dir(world, cid).is_dir()
    restarted = world.engine()
    assert not own_dir(world, cid).exists()
    if when == "apply":
        item = restarted.item(cid)
        assert item.state == "done" and item.conv_id
        assert len(world.chats_with_turns()) == 1
    else:
        assert cid not in states(restarted)


def test_start_sweeps_folders_with_no_item_or_a_done_chat_only(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    src = source_file(tmp_path, "a.txt", "Alpha text\n")
    keep = engine.enqueue("Read", model=HAIKU, effort="medium", paths=[src]).custom_id
    engine.close()
    orphan = own_root(world) / "bORPHAN"
    orphan.mkdir(parents=True)
    (orphan / "x.txt").write_text("old", encoding="utf-8")
    odd = own_root(world) / "not valid"  # not a custom_id: the sweep leaves it alone
    odd.mkdir()
    restarted = world.engine()
    assert not orphan.exists()
    assert own_dir(world, keep).is_dir()
    assert odd.is_dir()
    assert restarted.item(keep).own_files == ("a.txt",)


@pytest.mark.parametrize("damage", ["bad_line", "aside_file"])
def test_no_sweep_after_damage_in_the_queue(tmp_path: Path, damage: str) -> None:
    world = World(tmp_path)
    engine = world.engine()
    src = source_file(tmp_path, "a.txt", "Alpha text\n")
    keep = engine.enqueue("Read", model=HAIKU, effort="medium", paths=[src]).custom_id
    engine.close()
    orphan = own_root(world) / "bORPHAN"
    orphan.mkdir(parents=True)
    if damage == "bad_line":
        with open(world.root / "batches" / "queue.jsonl", "ab") as f:
            f.write(b"{broken\n")
    else:
        (world.root / "batches" / batches.ASIDE_NAME).write_bytes(b"old\n")
    restarted = world.engine()
    assert orphan.is_dir()
    assert own_dir(world, keep).is_dir()
    restarted.close()
    assert world.engine().item(keep).own_files == ("a.txt",)
    assert orphan.is_dir()


@pytest.mark.parametrize("name", UNSAFE_NAMES)
def test_unsafe_own_name_in_a_queue_row_is_kept_aside(tmp_path: Path, name: str) -> None:
    world = World(tmp_path)
    engine = world.engine()
    src = source_file(tmp_path, "a.txt", "Alpha text\n")
    cid = engine.enqueue("Read", model=HAIKU, effort="medium", paths=[src]).custom_id
    engine.close()
    rows = queue_rows(world)
    rows[0]["own_files"] = [name]
    write_queue_rows(world, rows)
    restarted = world.engine()
    assert cid not in states(restarted)
    assert (world.root / "batches" / batches.ASIDE_NAME).is_file()


@pytest.mark.parametrize("name", UNSAFE_NAMES)
def test_unsafe_own_name_at_use_rejects_the_item(tmp_path: Path, name: str) -> None:
    world = World(tmp_path)
    engine = world.engine()
    src = source_file(tmp_path, "a.txt", "Alpha text\n")
    cid = engine.enqueue("Read", model=HAIKU, effort="medium", paths=[src]).custom_id
    engine._commit({cid: replace(engine.item(cid), own_files=(name,))})
    assert engine.submit_queued() == []
    assert world.server.creates == []
    item = engine.item(cid)
    assert item.state == "rejected" and "not valid" in item.error


def test_a_linked_own_folder_is_never_followed(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    src = source_file(tmp_path, "a.txt", "Alpha text\n")
    cid = engine.enqueue("Read", model=HAIKU, effort="medium", paths=[src]).custom_id
    folder = own_dir(world, cid)
    outside = tmp_path / "outside"
    outside.mkdir()
    keep = outside / "keep.txt"
    keep.write_text("keep", encoding="utf-8")
    for child in folder.iterdir():
        child.unlink()
    folder.rmdir()
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(folder), str(outside)], capture_output=True)
    if made.returncode != 0:
        pytest.skip("this Windows account cannot make a junction")
    try:
        assert engine.submit_queued() == []  # the link is refused at use
        assert engine.item(cid).state == "rejected"
        engine.remove(cid)  # the link is refused at delete too: nothing outside is removed
        assert keep.read_text(encoding="utf-8") == "keep"
    finally:
        if os.path.lexists(folder):
            os.rmdir(folder)  # removes the junction only


def test_an_unknown_item_resolved_as_not_sent_is_sent_with_its_file(tmp_path: Path) -> None:
    world = World(tmp_path)
    engine = world.engine()
    src = source_file(tmp_path, "a.txt", "Alpha text\n")
    cid = engine.enqueue("Read", model=HAIKU, effort="medium", paths=[src]).custom_id
    world.server.lose_next_reply = True
    with pytest.raises(BatchError):
        engine.submit_queued()
    engine.resolve_unknown(engine.item(cid).group, confirm_not_sent=True)
    assert engine.item(cid).state == "queued"
    assert len(engine.submit_queued()) == 1
    assert "Alpha text" in sent_params(world, 1)
    assert own_dir(world, cid).is_dir()  # kept until the chat is saved


@pytest.mark.parametrize("outcome", ["errored", "canceled", "expired"])
def test_an_item_without_a_chat_keeps_its_own_files_until_remove(tmp_path: Path, outcome: str) -> None:
    world = World(tmp_path)
    engine = world.engine()
    src = source_file(tmp_path, "a.txt", "Alpha text\n")
    cid = engine.enqueue("Read", model=HAIKU, effort="medium", paths=[src]).custom_id
    world.server.outcomes = {cid: outcome}
    engine.submit_queued()
    world.server.finish_all()
    engine.refresh()
    assert engine.item(cid).state == "done" and engine.item(cid).result == outcome
    engine.close()
    restarted = world.engine()
    assert own_dir(world, cid).is_dir()  # the sweep keeps it: no chat was made
    restarted.remove(cid)
    assert not own_dir(world, cid).exists()
