"""Tests for app.core.workers. Offline. A fake stream function stands in for the provider.

Waits use events, barriers and thread joins. No test sleeps for a fixed time.
"""
from __future__ import annotations

import csv
import gc
import json
import logging
import math
import threading
import time
import weakref
from dataclasses import replace
from decimal import Decimal
from functools import partial

import pytest
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtWidgets import QApplication

from app.core import files
from app.core.costs import Usage
from app.core.files import MISSING, UNSAFE, AttachmentError, FileCache
from app.core.ledger import Ledger
from app.core.providers import (
    StreamCancel,
    StreamResult,
    UnsupportedProviderError,
    build_messages,
    stream_chat,
)
from app.core.providers.anthropic_adapter import CHARS_PER_TOKEN
from app.core.providers.base import (
    ERROR_API,
    ERROR_BAD_KEY,
    ERROR_BAD_REQUEST,
    ERROR_CANCELLED,
    ERROR_NETWORK,
    ERROR_RATE_LIMIT,
    ProviderError,
)
from app.core.registry import parse_registry
from app.core.storage import ConversationStore, ReplayTurn
from app.core.files import TOO_LARGE
from app.core.workers import (
    ManagerClosedError,
    StreamBusyError,
    StreamRequest,
    WorkerManager,
)

KEY = "test-key-not-real-0001"
HAIKU = "claude-haiku-5-5"
WAIT_S = 5.0
WAIT_MS = 5000
COST = Decimal("0.000028")
PRICES = {
    "input_per_mtok": 0.1, "output_per_mtok": 0.5, "cache_read_per_mtok": 0.01,
    "cache_write_per_mtok": {"5m": 0.125, "1h": 0.2}, "price_tiers": [],
}
EFFORTS = ["off", "low", "medium", "high", "xhigh", "max"]
REGISTRY_TEXT = json.dumps({"models": [{
    "provider": "anthropic", "id": HAIKU, "label": HAIKU, **PRICES,
    "efforts": EFFORTS, "default_effort": "medium", "thinking_always_on": False,
    "off": {"thinking": {"type": "disabled"}},
}]})
SPEC = parse_registry(REGISTRY_TEXT, "test-models.json").get("anthropic", HAIKU)


# --- Fake streams ---------------------------------------------------------

def reply(text, *, thinking="", partial=False, error_kind=None, error=None,
          replied=HAIKU, cost=COST, usage=None):
    """Build the StreamResult that the adapter would return."""
    return StreamResult(
        provider="anthropic", requested_model=HAIKU, replied_model=replied,
        effort="medium", text=text, thinking=thinking,
        raw_content=None if partial else [{"type": "text", "text": text}],
        usage=usage if usage is not None else Usage(uncached_input=25, output=15),
        stop_reason=None if partial else "end_turn", partial=partial, estimated=partial,
        cost_usd=cost, error_kind=error_kind, error=error,
    )


def dispatch(scripts):
    """Return a stream function. It picks the script by the last user text."""
    def stream(turns, **kwargs):
        return scripts[turns[-1].text](turns, **kwargs)
    return stream


def finishing(text, thinking="", barrier=None):
    """Stream text at once and return a complete reply."""
    def run(turns, *, on_delta, **_):
        if barrier is not None:
            barrier.wait(WAIT_S)
        if thinking:
            on_delta("thinking", thinking)
        on_delta("text", text)
        return reply(text, thinking=thinking)
    return run


def failing(error):
    def run(turns, **_):
        raise error
    return run


class Blocking:
    """Send some text, then block until cancel closes the stream, as a socket read does."""

    def __init__(self, text, *, barrier=None):
        self.text = text
        self.barrier = barrier
        self.streamed = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def __call__(self, turns, *, cancel, on_delta, **_):
        self.calls += 1
        if self.barrier is not None:
            self.barrier.wait(WAIT_S)
        if not cancel.set_closer(self.release.set):
            return reply("", partial=True, error_kind=ERROR_CANCELLED)
        on_delta("text", self.text)
        self.streamed.set()
        self.release.wait(WAIT_S)
        if cancel.cancelled:
            return reply(self.text, partial=True, error_kind=ERROR_CANCELLED)
        return reply(self.text)


class Stubborn:
    """Ignore cancel. Block until the test sets release."""

    def __init__(self, text):
        self.text = text
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, turns, **_):
        self.started.set()
        self.release.wait(WAIT_S)
        return reply(self.text)


class BlockedStream:
    """A stream whose read blocks until close is called."""

    def __init__(self):
        self.entered = threading.Event()
        self.closed = threading.Event()

    def __iter__(self):
        self.entered.set()
        self.closed.wait(WAIT_S)
        return iter(())

    def close(self):
        self.closed.set()


class BlockedClient:
    """Fake Anthropic client. Its stream blocks until the adapter closes it."""

    def __init__(self):
        self.stream = BlockedStream()
        self.messages = self

    def create(self, **params):
        return self.stream

    def close(self):
        self.stream.close()


class NoSendClient:
    """Fake client. The adapter must not send a request through it."""

    def __init__(self):
        self.messages = self

    def create(self, **params):
        raise AssertionError("no request may be sent in this test")

    def close(self):
        pass


class Recorder:
    """Store the manager signals. A slot runs on the emitting thread, so it locks."""

    NAMES = ("thinking_chunk", "text_chunk", "turn_finished", "turn_failed", "save_failed")

    def __init__(self, manager):
        self._lock = threading.Lock()
        self._slots = []
        self._events = []
        for name in self.NAMES:
            slot = self._make_slot(name)
            self._slots.append(slot)
            getattr(manager, name).connect(slot, Qt.ConnectionType.DirectConnection)

    def _make_slot(self, name):
        def slot(*args):
            with self._lock:
                self._events.append((name, args))
        return slot

    def get(self, name):
        with self._lock:
            return [args for event, args in self._events if event == name]


class Env:
    """A temporary data folder, a store, a ledger and one manager per test."""

    def __init__(self, tmp_path, app):
        self.app = app
        self.root = tmp_path / "data"
        self.store = ConversationStore(self.root)
        self.ledger = Ledger(self.root / "usage.csv")
        self.manager: WorkerManager | None = None
        self.rec: Recorder | None = None
        self._releasers = []
        self._gates = []

    def conv(self) -> str:
        return self.store.create(provider="anthropic", model=HAIKU, effort="medium").id

    def request(self, conv, text, files=()):
        return StreamRequest(conv_id=conv, user_text=text, spec=SPEC, effort="medium",
                             api_key=KEY, files=tuple(files))

    def new_manager(self, scripts=None, stream_fn=None) -> WorkerManager:
        if stream_fn is None:
            stream_fn = dispatch(scripts)
        for item in (scripts or {}).values():
            if hasattr(item, "release"):
                self._releasers.append(item.release)
        self.manager = WorkerManager(self.store, self.ledger, stream_fn=stream_fn)
        self.rec = Recorder(self.manager)
        return self.manager

    def hold(self, event):
        """Register a gate event. Teardown sets it, so no thread waits forever."""
        self._gates.append(event)
        return event

    def settle(self, *workers):
        """Wait for each thread to end, then deliver its queued signals."""
        for worker in workers:
            assert worker.wait(WAIT_MS), "worker thread did not end"
        self.app.processEvents()

    def snapshot(self, conv):
        """Return the bytes of the conversation files and the ledger, or None when missing."""
        folder = self.root / "conversations"
        out = {}
        for suffix in (".txt", ".jsonl"):
            path = folder / f"{conv}{suffix}"
            out[suffix] = path.read_bytes() if path.exists() else None
        out["ledger"] = self.ledger.path.read_bytes() if self.ledger.path.exists() else None
        return out

    def ledger_rows(self):
        if not self.ledger.path.exists():
            return []
        with open(self.ledger.path, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def txt_text(self, conv):
        return (self.root / "conversations" / f"{conv}.txt").read_text(encoding="utf-8")

    def close(self):
        for gate in self._gates:
            gate.set()
        for release in self._releasers:
            release.set()
        if self.manager is not None:
            assert self.manager.cancel_all(WAIT_MS), "a stream thread did not end"


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def env(tmp_path, app):
    e = Env(tmp_path, app)
    yield e
    e.close()


# --- Acceptance -----------------------------------------------------------

def test_three_parallel_streams_send_their_own_signals(env):
    barrier = threading.Barrier(3)
    scripts = {
        name: finishing(f"reply {name}", thinking=f"think {name}", barrier=barrier)
        for name in "ABC"
    }
    manager = env.new_manager(scripts)
    convs = {name: env.conv() for name in "ABC"}
    workers = [manager.start_stream(env.request(convs[n], n)) for n in "ABC"]
    env.settle(*workers)

    assert manager.active_count() == 0
    assert env.rec.get("turn_failed") == []
    assert env.rec.get("save_failed") == []
    for name in "ABC":
        conv = convs[name]
        assert [a for a in env.rec.get("thinking_chunk") if a[0] == conv] == [
            (conv, f"think {name}")]
        assert [a for a in env.rec.get("text_chunk") if a[0] == conv] == [
            (conv, f"reply {name}")]
        [(_, result)] = [a for a in env.rec.get("turn_finished") if a[0] == conv]
        assert result.text == f"reply {name}" and not result.partial
        assert env.store.read(conv).turns[-1].text == f"reply {name}"
    assert len(env.ledger_rows()) == 3


def test_one_cancel_leaves_two_running(env):
    blocks = {name: Blocking(f"partial {name}") for name in "ABC"}
    manager = env.new_manager(blocks)
    convs = {name: env.conv() for name in "ABC"}
    workers = {n: manager.start_stream(env.request(convs[n], n)) for n in "ABC"}
    for block in blocks.values():
        assert block.streamed.wait(WAIT_S)
    assert manager.active_count() == 3

    assert manager.cancel(convs["A"]) is True
    assert workers["A"].wait(WAIT_MS)
    env.app.processEvents()

    assert manager.active_count() == 2
    assert manager.is_running(convs["B"]) and manager.is_running(convs["C"])
    assert not manager.is_running(convs["A"])
    [(conv, result)] = env.rec.get("turn_finished")
    assert conv == convs["A"]
    assert result.partial and result.error_kind == ERROR_CANCELLED
    assert manager.cancel(convs["A"]) is False
    manager.cancel_all(WAIT_MS)


def test_one_failure_leaves_the_others_running(env):
    blocks = {"B": Blocking("b text"), "C": Blocking("c text")}
    scripts = {"A": failing(ProviderError(ERROR_RATE_LIMIT, "The rate limit was reached.")),
               **blocks}
    manager = env.new_manager(scripts)
    convs = {name: env.conv() for name in "ABC"}
    worker_a = manager.start_stream(env.request(convs["A"], "A"))
    manager.start_stream(env.request(convs["B"], "B"))
    manager.start_stream(env.request(convs["C"], "C"))
    assert worker_a.wait(WAIT_MS)
    for block in blocks.values():
        assert block.streamed.wait(WAIT_S)
    env.app.processEvents()

    assert env.rec.get("turn_failed") == [
        (convs["A"], ERROR_RATE_LIMIT, "The rate limit was reached.")]
    assert manager.is_running(convs["B"]) and manager.is_running(convs["C"])
    assert manager.active_count() == 2
    assert [t.role for t in env.store.read(convs["A"]).turns] == ["user"]
    assert env.ledger_rows() == []


def test_close_during_blocked_stream_keeps_partial_text(env):
    block = Blocking("half of the reply")
    manager = env.new_manager({"A": block})
    conv = env.conv()
    manager.start_stream(env.request(conv, "A"))
    assert block.streamed.wait(WAIT_S)

    assert manager.cancel_all(WAIT_MS) is True
    env.app.processEvents()

    [(_, result)] = env.rec.get("turn_finished")
    assert result.partial and result.error_kind == ERROR_CANCELLED
    assert result.text == "half of the reply"
    turn = env.store.read(conv).turns[-1]
    assert turn.role == "assistant" and turn.partial
    assert turn.text == "half of the reply"
    [row] = env.ledger_rows()
    assert row["partial"] == "true" and row["conv_id"] == conv


# --- Start, order and refusal ---------------------------------------------

def test_second_stream_for_same_chat_is_refused_and_writes_nothing(env):
    block = Blocking("first")
    manager = env.new_manager({"A": block})
    conv = env.conv()
    manager.start_stream(env.request(conv, "A"))
    assert block.streamed.wait(WAIT_S)
    before = env.snapshot(conv)

    with pytest.raises(StreamBusyError):
        manager.start_stream(env.request(conv, "second"))

    assert env.snapshot(conv) == before
    assert block.calls == 1
    assert manager.active_count() == 1
    manager.cancel(conv)


def test_empty_text_and_bad_effort_are_refused_without_writes(env):
    manager = env.new_manager({"A": finishing("x")})
    conv = env.conv()
    before = env.snapshot(conv)
    with pytest.raises(ValueError):
        manager.start_stream(env.request(conv, "   "))
    with pytest.raises(ValueError):
        manager.start_stream(replace(env.request(conv, "A"), effort="turbo"))
    assert env.snapshot(conv) == before
    assert manager.active_count() == 0


def test_user_turn_is_saved_first_and_replay_builds_the_request(env):
    seen = {}

    def checker(turns, **_):
        seen["request"] = [(t.role, t.text, t.raw_content) for t in turns]
        seen["disk_last"] = env.store.read(seen["conv"]).turns[-1]
        return reply("reply two")

    manager = env.new_manager({"A": finishing("reply one"), "B": checker})
    seen["conv"] = conv = env.conv()
    first = manager.start_stream(env.request(conv, "A"))
    env.settle(first)
    second = manager.start_stream(env.request(conv, "B"))
    env.settle(second)

    assert seen["request"] == [
        ("user", "A", None),
        ("assistant", "reply one", [{"type": "text", "text": "reply one"}]),
        ("user", "B", None),
    ]
    assert seen["disk_last"].text == "B"
    assert seen["disk_last"].files == []


def test_reply_and_ledger_are_saved_before_turn_finished_without_event_loop(env):
    conv = env.conv()
    seen = {}

    def at_emit(conv_id, result):
        seen["turns"] = env.store.read(conv_id).turns
        seen["rows"] = env.ledger_rows()

    manager = env.new_manager({"A": finishing("answer")})
    worker = manager.start_stream(env.request(conv, "A"))
    worker.turn_finished.connect(at_emit, Qt.ConnectionType.DirectConnection)

    assert worker.wait(WAIT_MS)  # no processEvents: the app loop is not needed
    assert seen["turns"][-1].role == "assistant"
    assert seen["turns"][-1].text == "answer"
    assert len(seen["rows"]) == 1


def test_assistant_save_failure_still_writes_ledger_and_emits(env, monkeypatch):
    original = env.store.append_turns

    def broken(conv_id, turns):
        if turns and turns[0].role == "assistant":
            raise OSError(f"disk full {KEY}")
        return original(conv_id, turns)

    monkeypatch.setattr(env.store, "append_turns", broken)
    manager = env.new_manager({"A": finishing("answer")})
    conv = env.conv()
    worker = manager.start_stream(env.request(conv, "A"))
    env.settle(worker)

    assert env.rec.get("save_failed") == [(conv, "assistant", "disk full [key removed]")]
    assert len(env.rec.get("turn_finished")) == 1
    assert len(env.ledger_rows()) == 1
    assert KEY not in repr(env.rec.get("save_failed"))


def test_ledger_failure_keeps_saved_turn_and_emits(env, monkeypatch):
    def broken(entry):
        raise OSError("ledger locked")

    monkeypatch.setattr(env.ledger, "append", broken)
    manager = env.new_manager({"A": finishing("answer")})
    conv = env.conv()
    worker = manager.start_stream(env.request(conv, "A"))
    env.settle(worker)

    assert env.rec.get("save_failed") == [(conv, "ledger", "ledger locked")]
    assert env.store.read(conv).turns[-1].text == "answer"
    assert len(env.rec.get("turn_finished")) == 1


# --- Shutdown -------------------------------------------------------------

def test_cancel_all_is_false_while_a_thread_ignores_cancel_then_true(env):
    stubborn = Stubborn("stubborn reply")
    manager = env.new_manager({"A": stubborn})
    conv = env.conv()
    worker = manager.start_stream(env.request(conv, "A"))
    assert stubborn.started.wait(WAIT_S)

    assert manager.cancel_all(50) is False
    assert worker.isRunning()
    assert manager.is_running(conv)  # the reference is kept

    stubborn.release.set()
    assert manager.cancel_all(WAIT_MS) is True
    env.app.processEvents()
    assert env.store.read(conv).turns[-1].text == "stubborn reply"
    assert env.store.read(conv).turns[-1].partial is False


def test_cancel_all_uses_one_shared_time_limit(env):
    stubborn = [Stubborn(f"s{i}") for i in range(3)]
    manager = env.new_manager({"A": stubborn[0], "B": stubborn[1], "C": stubborn[2]})
    for name, item in zip("ABC", stubborn):
        manager.start_stream(env.request(env.conv(), name))
    for item in stubborn:
        assert item.started.wait(WAIT_S)

    began = time.monotonic()
    assert manager.cancel_all(400) is False
    elapsed = time.monotonic() - began
    # Three waits in turn would take about 1.2 s. One shared limit takes about 0.4 s.
    assert elapsed < 0.9

    for item in stubborn:
        item.release.set()
    assert manager.cancel_all(WAIT_MS) is True


def test_new_stream_is_refused_after_cancel_all(env):
    manager = env.new_manager({"A": finishing("x")})
    conv = env.conv()
    assert manager.cancel_all(WAIT_MS) is True
    before = env.snapshot(conv)
    with pytest.raises(ManagerClosedError):
        manager.start_stream(env.request(conv, "A"))
    assert env.snapshot(conv) == before
    assert manager.active_count() == 0


def test_real_adapter_blocked_read_stops_on_cancel_all(env):
    client = BlockedClient()
    manager = env.new_manager(stream_fn=partial(stream_chat, client=client))
    conv = env.conv()
    manager.start_stream(env.request(conv, "A"))
    assert client.stream.entered.wait(WAIT_S)

    assert manager.cancel_all(WAIT_MS) is True
    env.app.processEvents()

    [(_, result)] = env.rec.get("turn_finished")
    assert result.partial and result.error_kind == ERROR_CANCELLED


def test_turn_finished_reaches_a_plain_slot_through_the_event_loop(env):
    manager = env.new_manager({"A": finishing("queued")})
    conv = env.conv()
    got = []
    loop = QEventLoop()
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)

    def on_finished(conv_id, result):
        got.append((conv_id, result.text))
        loop.quit()

    manager.turn_finished.connect(on_finished)
    timer.start(WAIT_MS)
    manager.start_stream(env.request(conv, "A"))
    loop.exec()
    timer.stop()
    assert got == [(conv, "queued")]


# --- Errors and secrets ---------------------------------------------------

def test_provider_error_has_no_key_and_writes_no_reply(env, caplog):
    caplog.set_level(logging.DEBUG)
    error = ProviderError(ERROR_BAD_KEY, f"The key {KEY} was refused.")
    manager = env.new_manager({"A": failing(error)})
    conv = env.conv()
    worker = manager.start_stream(env.request(conv, "A"))
    env.settle(worker)

    assert env.rec.get("turn_failed") == [
        (conv, ERROR_BAD_KEY, "The key [key removed] was refused.")]
    assert KEY not in caplog.text
    assert [t.role for t in env.store.read(conv).turns] == ["user"]
    assert env.ledger_rows() == []


def test_unexpected_exception_is_reported_without_its_text(env, caplog):
    caplog.set_level(logging.DEBUG)
    manager = env.new_manager({"A": failing(RuntimeError(f"boom {KEY}"))})
    conv = env.conv()
    worker = manager.start_stream(env.request(conv, "A"))
    env.settle(worker)

    assert env.rec.get("turn_failed") == [
        (conv, ERROR_API, "Unexpected error: RuntimeError.")]
    assert KEY not in caplog.text
    assert "boom" not in caplog.text
    assert env.ledger_rows() == []


def test_value_error_maps_to_bad_request(env):
    manager = env.new_manager({"A": failing(ValueError("bad turns"))})
    conv = env.conv()
    worker = manager.start_stream(env.request(conv, "A"))
    env.settle(worker)
    assert env.rec.get("turn_failed") == [
        (conv, ERROR_BAD_REQUEST, "The request is not valid.")]


def test_result_error_text_has_the_key_removed(env):
    def run(turns, **_):
        return reply("", partial=True, error_kind=ERROR_NETWORK, error=f"network {KEY}")

    manager = env.new_manager({"A": run})
    conv = env.conv()
    worker = manager.start_stream(env.request(conv, "A"))
    env.settle(worker)
    [(_, result)] = env.rec.get("turn_finished")
    assert result.error == "network [key removed]"


def test_repr_never_shows_the_key(env):
    manager = env.new_manager({"A": Blocking("text")})
    conv = env.conv()
    request = env.request(conv, "A")
    worker = manager.start_stream(request)
    assert KEY not in repr(request)
    assert KEY not in repr(worker)
    assert KEY not in repr(manager)
    manager.cancel_all(WAIT_MS)


# --- Empty replies --------------------------------------------------------

def test_cancel_before_output_stores_empty_model_and_unknown_cost(env):
    def run(turns, **_):
        return reply("", partial=True, error_kind=ERROR_CANCELLED, replied="", cost=None,
                     usage=Usage())

    manager = env.new_manager({"A": run})
    conv = env.conv()
    worker = manager.start_stream(env.request(conv, "A"))
    env.settle(worker)

    turn = env.store.read(conv).turns[-1]
    assert turn.role == "assistant" and turn.model == "" and turn.partial
    assert turn.cost is None and turn.text == ""
    assert "=== ASSISTANT | model:  | in: 0 | out: 0 | cost: unknown | partial ===" \
        in env.txt_text(conv)
    [row] = env.ledger_rows()
    assert row["replied_model"] == "" and row["cost_usd"] == "" and row["partial"] == "true"
    spend = env.ledger.total_spend()
    assert (spend.total, spend.skipped_rows, spend.blank_cost_rows) == (Decimal("0"), 0, 1)
    replay = env.store.replay(conv, "anthropic", HAIKU)
    assert [m.role for m in build_messages(replay)] == ["user"]


def test_real_adapter_cancelled_before_send_returns_empty_partial(env):
    cancel = StreamCancel()
    cancel.cancel()
    result = stream_chat(
        [ReplayTurn(role="user", text="hi", raw_content=None)],
        spec=SPEC, api_key=KEY, effort="medium", cancel=cancel, client=NoSendClient(),
    )
    assert result.partial and result.error_kind == ERROR_CANCELLED
    assert result.replied_model == "" and result.cost_usd is None


# --- Review fixes ---------------------------------------------------------

def test_turn_finished_slot_sees_the_stream_as_finished(env):
    """Fails on the old code: the signal left while the thread still ran."""
    ready = env.hold(threading.Event())
    seen = {}

    def stream(turns, **_):
        assert ready.wait(WAIT_S)
        return reply("done")

    manager = env.new_manager(stream_fn=stream)
    conv = env.conv()
    worker = manager.start_stream(env.request(conv, "A"))

    def record(conv_id, *_):
        seen["running"] = manager.is_running(conv_id)
        seen["count"] = manager.active_count()

    worker.turn_finished.connect(record, Qt.ConnectionType.DirectConnection)
    ready.set()
    env.settle(worker)
    assert seen == {"running": False, "count": 0}


def test_turn_failed_slot_sees_the_stream_as_finished(env):
    """Fails on the old code: the signal left while the thread still ran."""
    ready = env.hold(threading.Event())
    seen = {}

    def stream(turns, **_):
        assert ready.wait(WAIT_S)
        raise ProviderError(ERROR_NETWORK, "The stream broke.")

    manager = env.new_manager(stream_fn=stream)
    conv = env.conv()
    worker = manager.start_stream(env.request(conv, "A"))

    def record(conv_id, *_):
        seen["running"] = manager.is_running(conv_id)
        seen["count"] = manager.active_count()

    worker.turn_failed.connect(record, Qt.ConnectionType.DirectConnection)
    ready.set()
    env.settle(worker)
    assert seen == {"running": False, "count": 0}


def test_active_changed_reports_start_and_end(env):
    """Fails on the old code: there was no active_changed signal."""
    manager = env.new_manager({"A": finishing("x")})
    changes = []
    manager.active_changed.connect(lambda count: changes.append(count),
                                   Qt.ConnectionType.DirectConnection)
    worker = manager.start_stream(env.request(env.conv(), "A"))
    env.settle(worker)
    assert changes == [1, 0]


def test_cancel_all_waits_for_a_replaced_worker_that_still_runs(env):
    """Fails on the old code: start_stream refused B while A still ran."""
    a_ready = env.hold(threading.Event())
    a_in_slot = env.hold(threading.Event())
    a_go = env.hold(threading.Event())

    def stream_a(turns, **_):
        assert a_ready.wait(WAIT_S)
        return reply("a")

    manager = env.new_manager({"A": stream_a, "B": finishing("b")})
    conv = env.conv()
    worker_a = manager.start_stream(env.request(conv, "A"))

    def hold_in_slot(conv_id, *_):
        a_in_slot.set()
        a_go.wait(WAIT_S)

    worker_a.turn_finished.connect(hold_in_slot, Qt.ConnectionType.DirectConnection)
    a_ready.set()
    assert a_in_slot.wait(WAIT_S)
    assert not manager.is_running(conv)  # A is settled, but its thread is still in the slot

    worker_b = manager.start_stream(env.request(conv, "B"))
    assert worker_b.wait(WAIT_MS)
    assert manager.cancel_all(50) is False  # A still runs, so cancel_all must wait for it

    a_go.set()
    assert manager.cancel_all(WAIT_MS) is True


def test_unsupported_provider_is_refused_before_any_write(env):
    """Fails on the old code: the user turn was written before the provider check."""
    manager = WorkerManager(env.store, env.ledger)  # the default stream function
    env.manager = manager
    conv = env.conv()
    before = env.snapshot(conv)
    spec = replace(SPEC, provider="mistral")  # no adapter exists for this provider
    with pytest.raises(UnsupportedProviderError):
        manager.start_stream(replace(env.request(conv, "A"), spec=spec))
    assert env.snapshot(conv) == before


def test_replay_failure_before_the_write_leaves_no_user_turn(env, monkeypatch):
    """Fails on the old code: the write came first, then the read failed."""

    def broken(conv_id, provider, model):
        raise OSError("read failed")

    monkeypatch.setattr(env.store, "replay", broken)
    manager = env.new_manager({"A": finishing("x")})
    conv = env.conv()
    before = env.snapshot(conv)
    with pytest.raises(OSError):
        manager.start_stream(env.request(conv, "A"))
    assert env.snapshot(conv) == before


def test_second_read_failure_keeps_the_user_turn(env, monkeypatch):
    """Fails on the old code: only one read happened, so nothing raised."""
    real = env.store.replay
    reads = []

    def flaky(conv_id, provider, model):
        reads.append(conv_id)
        if len(reads) == 2:
            raise OSError("read failed")
        return real(conv_id, provider, model)

    monkeypatch.setattr(env.store, "replay", flaky)
    manager = env.new_manager({"A": finishing("x")})
    conv = env.conv()
    with pytest.raises(OSError):
        manager.start_stream(env.request(conv, "A"))
    assert [t.text for t in env.store.read(conv).turns] == ["A"]


def test_worker_is_released_when_its_thread_ends(env):
    """Fails on the old code: the module set kept the worker until the next start."""
    manager = env.new_manager({"A": finishing("x")})
    worker = manager.start_stream(env.request(env.conv(), "A"))
    ref = weakref.ref(worker)
    env.settle(worker)
    assert worker._request.api_key == ""  # the key reference is cleared
    del worker
    gc.collect()
    assert ref() is None


def test_unexpected_error_after_deltas_saves_partial_text_and_estimate(env, caplog):
    """Fails on the old code: the text that arrived was lost."""
    caplog.set_level(logging.DEBUG)

    def run(turns, *, on_delta, **_):
        on_delta("thinking", "I think")
        on_delta("text", "partial so far")
        raise RuntimeError(f"boom {KEY}")

    manager = env.new_manager({"A": run})
    conv = env.conv()
    worker = manager.start_stream(env.request(conv, "A"))
    env.settle(worker)

    assert env.rec.get("turn_failed") == [
        (conv, ERROR_API, "Unexpected error: RuntimeError.")]
    turn = env.store.read(conv).turns[-1]
    assert turn.role == "assistant" and turn.partial
    assert turn.text == "partial so far" and turn.thinking == "I think"
    assert turn.raw_content is None
    [row] = env.ledger_rows()
    expected = math.ceil((len("partial so far") + len("I think")) / CHARS_PER_TOKEN)
    assert row["partial"] == "true" and row["estimated"] == "true"
    assert row["cost_usd"] == "" and row["input_tokens"] == "0"
    assert row["output_tokens"] == str(expected)
    assert KEY not in caplog.text


def test_unexpected_error_without_deltas_writes_only_the_user_turn(env):
    """Passes on the old code too. It guards the no-output case."""
    manager = env.new_manager({"A": failing(RuntimeError("boom"))})
    conv = env.conv()
    worker = manager.start_stream(env.request(conv, "A"))
    env.settle(worker)
    assert [t.role for t in env.store.read(conv).turns] == ["user"]
    assert env.ledger_rows() == []
    assert env.rec.get("turn_failed") == [(conv, ERROR_API, "Unexpected error: RuntimeError.")]


# --- Attachments (item 1) and stop during upload (item 2) --------------------

PDF_BYTES = b"%PDF-1.4\n%%EOF\n"
FILE_SPEC = replace(SPEC, vision=True, pdf=True)


def _png_bytes() -> bytes:
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QColor, QImage

    img = QImage(8, 8, QImage.Format.Format_RGB32)
    img.fill(QColor("seagreen"))
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    assert img.save(buf, "PNG", -1)
    data = bytes(buf.data().data())
    buf.close()
    return data


def _stored(env, conv: str, name: str, data: bytes) -> str:
    """Put a file in the chat folder, as the UI does after staging. Return its name."""
    folder = env.store.attachments_dir(conv)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(data)
    return name


def _file_request(conv: str, text: str, names, spec=FILE_SPEC) -> StreamRequest:
    return StreamRequest(conv_id=conv, user_text=text, spec=spec, effort="medium",
                         api_key=KEY, files=tuple(names))


def _ok_stream(turns, *, on_delta, **_):
    on_delta("text", "done")
    return reply("done")


def test_stored_file_is_saved_on_the_user_turn_and_sent(env):
    conv = env.conv()
    _stored(env, conv, "notes.md", b"# notes\n")
    seen = []

    def run(turns, **_):
        seen.append(turns)
        return reply("ok")

    manager = env.new_manager(stream_fn=run)
    worker = manager.start_stream(_file_request(conv, "read it", ["notes.md"]))
    env.settle(worker)
    assert env.store.read(conv).turns[0].files == ["notes.md"]
    assert seen[0][-1].files == (env.store.attachments_dir(conv) / "notes.md",)


def test_empty_text_with_a_file_is_allowed(env):
    conv = env.conv()
    _stored(env, conv, "notes.md", b"# notes\n")
    manager = env.new_manager(stream_fn=_ok_stream)
    worker = manager.start_stream(_file_request(conv, "", ["notes.md"]))
    env.settle(worker)
    assert [t.role for t in env.store.read(conv).turns] == ["user", "assistant"]


def test_empty_text_without_a_file_is_still_refused(env):
    manager = env.new_manager(stream_fn=_ok_stream)
    conv = env.conv()
    before = env.snapshot(conv)
    with pytest.raises(ValueError, match="empty"):
        manager.start_stream(_file_request(conv, " ", []))
    assert env.snapshot(conv) == before


def test_missing_file_is_refused_before_any_write(env):
    """Fails on the old code: every file was refused with a generic message."""
    manager = env.new_manager(stream_fn=_ok_stream)
    conv = env.conv()
    before = env.snapshot(conv)
    with pytest.raises(AttachmentError) as info:
        manager.start_stream(_file_request(conv, "A", ["gone.txt"]))
    assert info.value.kind == MISSING
    assert env.snapshot(conv) == before


def test_path_escape_name_is_refused_before_any_write(env):
    manager = env.new_manager(stream_fn=_ok_stream)
    conv = env.conv()
    before = env.snapshot(conv)
    with pytest.raises(AttachmentError) as info:
        manager.start_stream(_file_request(conv, "A", ["..\\..\\keys.dat"]))
    assert info.value.kind == UNSAFE
    assert env.snapshot(conv) == before


def test_linked_file_is_refused_before_any_write(env, monkeypatch):
    from app.core import storage
    from app.core.storage import UnsafePathError

    real_check = storage.check_not_link

    def refuse(path):
        if path.name == "linked.md":
            raise UnsafePathError("a link")
        real_check(path)

    monkeypatch.setattr(storage, "check_not_link", refuse)
    manager = env.new_manager(stream_fn=_ok_stream)
    conv = env.conv()
    _stored(env, conv, "linked.md", b"x")
    before = env.snapshot(conv)
    with pytest.raises(AttachmentError) as info:
        manager.start_stream(_file_request(conv, "A", ["linked.md"]))
    assert info.value.kind == UNSAFE
    assert env.snapshot(conv) == before


def test_model_without_vision_refuses_an_image_before_any_write(env):
    manager = env.new_manager(stream_fn=_ok_stream)
    conv = env.conv()
    _stored(env, conv, "shot.png", _png_bytes())
    before = env.snapshot(conv)
    with pytest.raises(AttachmentError) as info:
        manager.start_stream(_file_request(conv, "A", ["shot.png"], spec=replace(FILE_SPEC, vision=False)))
    assert info.value.kind == files.NO_VISION
    assert env.snapshot(conv) == before


def test_text_file_over_the_cap_is_refused_before_any_write(env):
    manager = env.new_manager(stream_fn=_ok_stream)
    conv = env.conv()
    _stored(env, conv, "big.txt", b"a" * (files.MAX_TEXT_BYTES + 1))
    before = env.snapshot(conv)
    with pytest.raises(AttachmentError) as info:
        manager.start_stream(_file_request(conv, "A", ["big.txt"]))
    assert info.value.kind == TOO_LARGE
    assert env.snapshot(conv) == before


def test_inline_budget_refuses_a_large_message_before_any_write(env, monkeypatch):
    monkeypatch.setitem(files.INLINE_BUDGET_BYTES, "anthropic", 100)
    manager = env.new_manager(stream_fn=_ok_stream)
    conv = env.conv()
    _stored(env, conv, "report.pdf", PDF_BYTES * 7)  # 105 bytes: 140 as base64
    before = env.snapshot(conv)
    with pytest.raises(AttachmentError) as info:
        manager.start_stream(_file_request(conv, "A", ["report.pdf"]))
    assert info.value.kind == TOO_LARGE
    assert env.snapshot(conv) == before


def test_file_cache_is_passed_to_a_stream_function_that_accepts_it(env):
    seen = {}

    def run(turns, *, file_cache=None, **_):
        seen["cache"] = file_cache
        return reply("ok")

    manager = env.new_manager(stream_fn=run)
    conv = env.conv()
    worker = manager.start_stream(env.request(conv, "hi"))
    env.settle(worker)
    assert isinstance(seen["cache"], FileCache)
    assert seen["cache"].csv_path == env.root / "files_cache.csv"


def test_stream_function_without_file_cache_still_runs_with_files(env):
    conv = env.conv()
    _stored(env, conv, "notes.md", b"x")

    def old_run(turns, *, spec, api_key, system_prompt, prompt_caching, effort, cancel, on_delta, registry):
        on_delta("text", "ok")
        return reply("ok")

    manager = env.new_manager(stream_fn=old_run)
    worker = manager.start_stream(_file_request(conv, "read", ["notes.md"], spec=SPEC))
    env.settle(worker)
    assert env.store.read(conv).turns[-1].text == "ok"


class UploadClient:
    """Fake Anthropic client. Its upload blocks until the adapter closes the client, or raises ``error`` at once."""

    def __init__(self, error: Exception | None = None):
        self.started = threading.Event()
        self.release = threading.Event()
        self.error = error
        self.creates = 0
        self.files = self
        self.messages = self

    def upload(self, *, file, expires_in_seconds=None):
        self.started.set()
        if self.error is not None:
            raise self.error
        self.release.wait(WAIT_S)
        raise RuntimeError("the connection closed")

    def list(self, *, ids):
        return []

    def create(self, **params):
        self.creates += 1
        raise AssertionError("no message may be sent in this test")

    def close(self):
        self.release.set()


def test_stop_during_an_upload_ends_the_reply_and_keeps_the_user_turn(env):
    conv = env.conv()
    _stored(env, conv, "report.pdf", PDF_BYTES)
    client = UploadClient()
    manager = env.new_manager(stream_fn=partial(stream_chat, client=client))
    worker = manager.start_stream(_file_request(conv, "read it", ["report.pdf"]))
    assert client.started.wait(WAIT_S)
    assert manager.cancel(conv) is True
    env.settle(worker)
    turns = env.store.read(conv).turns
    assert [t.role for t in turns] == ["user", "assistant"]
    assert turns[0].files == ["report.pdf"] and turns[0].text == "read it"
    assert turns[1].partial
    assert client.creates == 0
    [(_, result)] = env.rec.get("turn_finished")
    assert result.partial and result.error_kind == ERROR_CANCELLED


def test_upload_error_has_no_key_and_keeps_the_user_turn(env, caplog):
    caplog.set_level(logging.DEBUG)
    conv = env.conv()
    _stored(env, conv, "report.pdf", PDF_BYTES)
    client = UploadClient(error=RuntimeError(f"upload refused {KEY}"))
    manager = env.new_manager(stream_fn=partial(stream_chat, client=client))
    worker = manager.start_stream(_file_request(conv, "read it", ["report.pdf"]))
    env.settle(worker)
    [(_, _kind, message)] = env.rec.get("turn_failed")
    assert KEY not in message
    assert KEY not in caplog.text
    assert [t.role for t in env.store.read(conv).turns] == ["user"]
    assert client.creates == 0
