"""Offline tests of the shell and the chat. A fake stream function replaces the provider."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import gc
import json
import subprocess
import sys
import threading
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest
from PySide6.QtCore import QEventLoop, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from app import main as main_module
from app.core.costs import Usage
from app.core.ledger import Ledger, LedgerEntry
from app.core.providers.base import ERROR_BAD_KEY, ERROR_CANCELLED, ERROR_NETWORK, ProviderError
from app.core.registry import load_registry
from app.core.secrets_store import SecretsStore
from app.core.storage import ConversationStore, Turn
from app.core.workers import StreamRequest
from app.ui.chat_tab import NO_REPLY
from app.ui.main_window import MainWindow
from tests.test_secrets_store import FakeCipher
from tests.test_workers import Blocking, Stubborn, dispatch, failing, finishing, reply

KEY = "test-key-not-real-0001"
REGISTRY = load_registry(Path(main_module.__file__).with_name("models.json"))
SONNET = "claude-sonnet-5-5"


@pytest.fixture(scope="module", autouse=True)
def qapp():
    yield QApplication.instance() or QApplication([])


def wait(condition, ms=5000):
    if condition():
        return
    loop, tick, limit = QEventLoop(), QTimer(), QTimer()
    tick.timeout.connect(lambda: loop.quit() if condition() else None)
    limit.setSingleShot(True)
    limit.timeout.connect(loop.quit)
    tick.start(5)
    limit.start(ms)
    loop.exec()
    tick.stop()
    assert condition(), "the condition did not become true"


class Env:
    def __init__(self, root):
        self.root = root
        self.secrets = SecretsStore(root, FakeCipher())
        self.windows = []
        self.gates = []

    def open(self, stream_fn=None, key=True, options=None, wait_ms=5000, **scripts):
        if key:
            self.secrets.save_key("anthropic", KEY)
        for item in scripts.values():
            if hasattr(item, "release"):
                self.gates.append(item.release)
        window = MainWindow(REGISTRY, self.root, self.secrets, stream_fn or dispatch(scripts),
                            close_wait_ms=20, close_retry_ms=20, **(options or {}))
        self.windows.append(window)
        window.show()
        wait(lambda: not window.jobs.busy(), wait_ms)
        return window

    def finish(self):
        for gate in self.gates:
            gate.set()
        for window in self.windows:
            assert window.manager.cancel_all(5000)
            QApplication.processEvents()
            wait(lambda w=window: not w.jobs.busy())
            window._ended = True
            window._close_retry.stop()
            window.jobs.close()
            window.close()
            window.deleteLater()
        QApplication.processEvents()


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    env = Env(root)
    yield env
    env.finish()


def send(window, text):
    window.tab.composer.edit.setPlainText(text)
    QTest.keyClick(window.tab.composer.edit, Qt.Key.Key_Return)


def idle(window):
    wait(lambda: not window.tab.running and not window.jobs.busy())


def labels(window):
    return [x.text() for x in window.tab.findChildren(QLabel) if not x.isHidden()]


def add_row(root, provider, cost):
    Ledger(root / "usage_ledger.csv").append(LedgerEntry(
        timestamp="2026-01-01T00:00:00+00:00", conv_id="x", provider=provider,
        requested_model="m", replied_model="m", effort="", usage=Usage(), cost_usd=cost))


# --- stream

def test_live_thinking_and_text_then_finish(env):
    gate = threading.Event()
    env.gates.append(gate)

    def stream(turns, *, on_delta, **_):
        on_delta("thinking", "I think")
        on_delta("text", "Hello ")
        gate.wait(5)
        on_delta("text", "world")
        return reply("Hello world", thinking="I think")

    w = env.open(stream)
    send(w, "hi")
    card = w.tab._cards[-1]
    wait(lambda: card.source_text() == "Hello ")
    assert card.thinking_text() == "I think"
    assert card.state == "streaming"
    assert w.tab.composer.text() == ""
    assert w.tab.composer.stop_button.isEnabled()
    assert not w.tab.provider.isEnabled()
    assert w.new_button.isEnabled()
    assert "1 running" in w.badge.text()
    gate.set()
    idle(w)
    assert card.state == "complete"
    assert card.source_text() == "Hello world"
    assert w.badge.text() == ""
    assert [t.role for t in w.store.read(w.tab.conv_id).turns] == ["user", "assistant"]


def test_signals_of_another_chat_are_ignored(env):
    w = env.open(a=Blocking("mine"))
    send(w, "a")
    wait(lambda: w.tab._cards[-1].source_text() == "mine")
    other = "2026-01-01_0000_abcd"
    w.manager.text_chunk.emit(other, "other")
    w.manager.turn_failed.emit(other, ERROR_NETWORK, "other")
    w.manager.save_failed.emit(other, "assistant", "other")
    assert w.tab._cards[-1].source_text() == "mine"
    assert w.tab.running
    assert w.tab.notices.text("save-assistant") == ""


def test_follow_up_sends_the_earlier_turns_with_raw_blocks(env):
    seen = []

    def stream(turns, *, spec, effort, system_prompt, **_):
        seen.append((list(turns), spec.id, effort, system_prompt))
        return replace(reply("answer one"), requested_model=spec.id, replied_model=spec.id)

    w = env.open(stream)
    w.tab.prompt.setPlainText("Be short.")
    for text in ("first", "second"):
        send(w, text)
        idle(w)
    turns, model, effort, prompt = seen[1]
    assert [(t.role, t.text) for t in turns] == [
        ("user", "first"), ("assistant", "answer one"), ("user", "second")]
    assert turns[1].raw_content == [{"type": "text", "text": "answer one"}]
    assert (model, effort, prompt) == (SONNET, "high", "Be short.")


def test_stop_keeps_the_partial_text(env):
    w = env.open(a=Blocking("part"))
    send(w, "a")
    card = w.tab._cards[-1]
    wait(lambda: card.source_text() == "part")
    QTest.mouseClick(w.tab.composer.stop_button, Qt.MouseButton.LeftButton)
    assert w.tab.composer.stop_button.text() == "Stopping..."
    w.tab.composer.edit.setPlainText("next")
    assert not w.tab.composer.stop_button.isEnabled()
    idle(w)
    assert card.state == "partial"
    assert "You stopped" in card.detail.text()
    assert w.store.read(w.tab.conv_id).turns[-1].partial
    assert w.tab.composer.text() == "next"
    assert w.tab.composer.send_button.isEnabled()


def test_stop_before_output_shows_no_reply(env):
    w = env.open(a=failing(ProviderError(ERROR_CANCELLED, "cancelled")))
    send(w, "a")
    idle(w)
    assert w.tab._cards[-1].state == "partial"
    assert any(NO_REPLY in t for t in labels(w))


@pytest.mark.parametrize("stop", ["max_tokens", "refusal"])
def test_stop_reason_is_shown(env, stop):
    w = env.open(lambda turns, **_: replace(reply("x"), stop_reason=stop))
    send(w, "a")
    idle(w)
    assert w.tab._cards[-1].state == stop


def test_provider_error_is_shown_without_the_key(env):
    w = env.open(a=failing(ProviderError(ERROR_BAD_KEY, f"bad {KEY}")))
    send(w, "a")
    idle(w)
    assert w.tab._cards[-1].state == "error"
    assert "refused the API key" in w.tab._cards[-1].detail.text()
    assert any(NO_REPLY in t for t in labels(w))
    assert not any(KEY in t for t in labels(w))


def test_broken_stream_with_text_is_an_error(env):
    w = env.open(lambda turns, **_: reply("half", partial=True, error_kind=ERROR_NETWORK,
                                          error="connection lost"))
    send(w, "a")
    idle(w)
    assert w.tab._cards[-1].state == "error"
    assert "connection lost" in w.tab._cards[-1].detail.text()


# --- refused send

def test_no_key_keeps_the_text_and_makes_no_file(env):
    w = env.open(key=False, a=finishing("x"))
    send(w, "a")
    assert w.tab.composer.text() == "a"
    assert "Open Settings" in w.tab.notices.text("send")
    assert not list((env.root / "conversations").iterdir())
    env.secrets.save_key("anthropic", KEY)
    send(w, "a")
    idle(w)
    assert w.tab.notices.text("send") == ""
    assert w.tab.composer.text() == ""


def test_provider_with_no_adapter_cannot_send(env):
    w = env.open(options={"providers": frozenset({"anthropic"})}, a=finishing("x"))
    w.tab.provider.setCurrentIndex(w.tab.provider.findData("openai"))
    send(w, "a")
    assert w.tab.composer.text() == "a"
    assert "cannot send to OpenAI yet" in w.tab.blocked.text()
    assert not w.tab.composer.send_button.isEnabled()
    assert w.tab.conv_id == ""


def test_refused_start_keeps_the_text(env, monkeypatch):
    w = env.open(a=finishing("x"))

    def refuse(_request):
        raise OSError(f"disk is full {KEY}")
    monkeypatch.setattr(w.manager, "start_stream", refuse)
    send(w, "a")
    assert w.tab.composer.text() == "a"
    assert "disk is full" in w.tab.notices.text("send")
    assert KEY not in w.tab.notices.text("send")
    assert not w.tab.running


def test_saved_user_turn_of_a_refused_start_is_visible(env, monkeypatch):
    w = env.open(a=finishing("x"))
    real, calls = w.store.replay, []

    def second_fails(*args):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("read failed")
        return real(*args)
    monkeypatch.setattr(w.store, "replay", second_fails)
    send(w, "a")
    assert w.tab.composer.text() == "a"
    assert "twice" in w.tab.notices.text("send")
    assert [c.source_text() for c in w.tab._cards] == ["a"]
    assert any(NO_REPLY in t for t in labels(w))


def test_the_window_keeps_no_request_and_no_key(env):
    text = "a text that only this test sends"
    w = env.open(**{text: finishing("x")})
    send(w, text)
    idle(w)
    wait(lambda: not w.manager._live)
    gc.collect()
    for owner in (w, w.tab, w.tab.composer, w.manager, w.jobs):
        assert KEY not in repr(vars(owner))
    assert not [o for o in gc.get_objects()
                if isinstance(o, StreamRequest) and o.user_text == text and o.api_key]


# --- saved chats

def test_settings_are_saved_in_the_header_and_open_again(env):
    w = env.open(a=finishing("x"))
    send(w, "a")
    idle(w)
    w.tab.model.setCurrentIndex(w.tab.model.findData("claude-haiku-5-5"))
    w.tab.effort.setCurrentIndex(w.tab.effort.findData("off"))
    w.tab.prompt.setPlainText("New prompt")
    w.tab.save_settings()
    wait(lambda: not w.jobs.busy())
    header = w.store.read(w.tab.conv_id).header
    assert (header.model, header.effort, header.system_prompt) == (
        "claude-haiku-5-5", "off", "New prompt")
    again = env.open()
    assert again.tab.conv_id == w.tab.conv_id
    assert again.tab.model.currentData() == "claude-haiku-5-5"
    assert again.tab.effort.currentData() == "off"
    assert again.tab.prompt.toPlainText() == "New prompt"
    assert [c.source_text() for c in again.tab._cards] == ["a", "x"]


def test_efforts_come_from_the_model(env):
    w = env.open()
    for spec in REGISTRY.models:
        w.tab.provider.setCurrentIndex(w.tab.provider.findData(spec.provider))
        w.tab.model.setCurrentIndex(w.tab.model.findData(spec.id))
        shown = [w.tab.effort.itemData(i) for i in range(w.tab.effort.count())]
        assert shown == list(spec.efforts)
        assert w.tab.effort.currentData() in spec.efforts


def test_unknown_saved_model_stays_and_cannot_send(env):
    ConversationStore(env.root).create(provider="anthropic", model="old-model", effort="high")
    w = env.open()
    assert w.tab.model.currentData() == "old-model"
    assert "not in models.json" in w.tab.blocked.text()


def test_user_turn_with_no_reply_is_visible(env):
    store = ConversationStore(env.root)
    conv = store.create(provider="anthropic", model=SONNET, effort="high").id
    store.append_turns(conv, [Turn("user", "one"), Turn("user", "two")])
    w = env.open()
    assert sum(NO_REPLY in t for t in labels(w)) == 2


def test_damaged_body_is_shown_and_not_changed(env):
    store = ConversationStore(env.root)
    conv = store.create(provider="anthropic", model=SONNET, effort="high").id
    path = env.root / "conversations" / f"{conv}.txt"
    path.write_bytes(path.read_bytes() + b"not a block\n")
    before = path.read_bytes()
    w = env.open()
    assert "is damaged" in w.tab.notices.text("damaged")
    w.tab.composer.edit.setPlainText("a")
    assert not w.tab.composer.send_button.isEnabled()
    w.new_chat()
    wait(lambda: not w.jobs.busy())
    assert w.tab.conv_id == ""
    assert path.read_bytes() == before


def test_damaged_header_is_shown(env):
    folder = env.root / "conversations"
    folder.mkdir()
    (folder / "2026-01-01_0000_abcd.txt").write_text("bad")
    w = env.open()
    assert "2026-01-01_0000_abcd" in w.notices.text("chats")


def test_damaged_settings_file_is_shown(env):
    (env.root / "settings.json").write_text("{bad")
    w = env.open()
    assert "settings file" in w.notices.text("app-settings")
    assert w._endpoints == REGISTRY.local_endpoints


@pytest.mark.parametrize("stage", ["assistant", "ledger"])
def test_failed_save_of_a_reply_is_shown(env, monkeypatch, stage):
    w = env.open(a=finishing("x"))
    real = w.store.append_turns

    def append(conv, turns):
        if turns[0].role == "assistant":
            raise OSError("disk is full")
        return real(conv, turns)

    def ledger(_entry):
        raise OSError("disk is full")
    if stage == "assistant":
        monkeypatch.setattr(w.store, "append_turns", append)
    else:
        monkeypatch.setattr(w.ledger, "append", ledger)
    send(w, "a")
    idle(w)
    assert "disk is full" in w.tab.notices.text(f"save-{stage}")


# --- meter

def test_meter_counts_only_anthropic(env):
    add_row(env.root, "anthropic", Decimal("12.34"))
    add_row(env.root, "openai", Decimal("3"))
    add_row(env.root, "google", Decimal("2"))
    add_row(env.root, "openai", None)
    w = env.open()
    assert w.meter.label.text() == "Anthropic Credit: $12.34 / $100.00"
    assert w.meter.state.text() == "spent"
    assert w.meter.bar.value() == 1234
    tip = w.meter.toolTip()
    for part in ("OpenAI: $3.00", "Gemini: $2.00", "Local: $0", "not counted: 1 (Anthropic: 0)"):
        assert part in tip


def test_meter_unknown_cost_and_over_limit(env):
    add_row(env.root, "anthropic", Decimal("120"))
    add_row(env.root, "anthropic", None)
    w = env.open()
    assert w.meter.bar.value() == 10000
    assert w.meter.state.text() == "⚠ spent, over limit, incomplete"


def test_meter_updates_after_a_reply(env):
    w = env.open(lambda turns, **_: reply("x", cost=Decimal("1.50")))
    assert "$0.00 /" in w.meter.label.text()
    send(w, "a")
    idle(w)
    assert "$1.50 /" in w.meter.label.text()


def test_damaged_ledger_is_shown(env):
    (env.root / "usage_ledger.csv").write_text("wrong,header\n" * 60)
    w = env.open()
    assert "not available" in w.meter.state.text()
    assert "usage file" in w.notices.text("usage")


# --- settings dialog

def test_settings_dialog_gets_the_shared_stores(env, monkeypatch):
    seen = []

    class Dialog:
        def __init__(self, secrets, endpoints, save, parent, **_font):
            seen.append((secrets, endpoints))
            save(list(endpoints)[:1])

        def exec(self):
            pass

        def deleteLater(self):
            pass
    monkeypatch.setattr("app.ui.main_window.SettingsDialog", Dialog)
    w = env.open()
    w.settings_button.click()
    assert seen == [(env.secrets, REGISTRY.local_endpoints)]
    assert len(json.loads((env.root / "settings.json").read_text())["local_endpoints"]) == 1


# --- close

def test_close_waits_for_a_stuck_thread(env):
    stuck = Stubborn("late")
    w = env.open(a=stuck)
    ended = []
    w.closed.connect(lambda: ended.append(1))
    send(w, "a")
    assert stuck.started.wait(5)
    worker = next(iter(w.manager._live))
    assert not w.close()
    assert w.isVisible()
    assert "does not stop" in w.notices.text("close")
    assert not w.close()
    assert worker.isRunning()
    stuck.release.set()
    wait(lambda: ended)
    assert worker.isFinished()
    assert not w.isVisible()
    assert ended == [1]
    assert w.store.read(w.tab.conv_id).turns[-1].text == "late"


def test_close_stops_a_running_reply_and_saves_it(env):
    w = env.open(a=Blocking("part"))
    send(w, "a")
    wait(lambda: w.tab._cards[-1].source_text() == "part")
    w.close()
    wait(lambda: w._ended)
    last = w.store.read(w.tab.conv_id).turns[-1]
    assert last.partial and last.text == "part"


def test_failed_save_during_close_keeps_the_window(env, monkeypatch):
    w = env.open(a=Blocking("part"))
    send(w, "a")
    wait(lambda: w.tab._cards[-1].source_text() == "part")

    def fail(*_):
        raise OSError("disk is full")
    monkeypatch.setattr(w.store, "append_turns", fail)
    w.close()
    wait(lambda: "The last reply is not saved" in w.notices.text("close"))
    assert w.isVisible()
    w.close()
    wait(lambda: w._ended)


def test_failed_settings_save_at_close_keeps_the_window(env, monkeypatch):
    w = env.open(a=finishing("x"), b=finishing("y"))
    send(w, "a")
    idle(w)

    def fail(*_, **__):
        raise OSError("disk is full")
    monkeypatch.setattr(w.store, "update_settings", fail)
    w.tab.prompt.setPlainText("x")
    w.close()
    wait(lambda: "Close the window again" in w.notices.text("close"))
    assert w.isVisible()
    send(w, "b")  # the app stays usable
    idle(w)
    assert w.tab.notices.text("send") == ""
    assert [c.source_text() for c in w.tab._cards[-2:]] == ["b", "y"]
    assert w.tab._cards[-1].state == "complete"
    w.close()
    wait(lambda: w._ended)


def test_close_writes_a_pending_system_prompt(env):
    w = env.open(a=finishing("x"))
    send(w, "a")
    idle(w)
    w.tab.prompt.setPlainText("last words")
    w.close()
    wait(lambda: w._ended)
    assert w.store.read(w.tab.conv_id).header.system_prompt == "last words"


# --- entry point

@pytest.mark.parametrize("text", ["{bad", '{"models": []}'])
def test_bad_models_file_shows_a_message(tmp_path, monkeypatch, text):
    shown = []
    monkeypatch.setattr(main_module, "show_fatal", shown.append)
    models = tmp_path / "models.json"
    models.write_text(text)
    assert main_module.create_window(tmp_path / "data", models) is None
    assert "models.json is not valid" in shown[0]
    assert not (tmp_path / "data").exists()


PROCESS = """
import sys
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from app import main
app = QApplication([])
def stop():
    [w.close() for w in app.topLevelWidgets() if w.windowTitle() == "Basictalk"]
QTimer.singleShot(300, stop)
sys.exit(main.run(app, Path(sys.argv[1])))
"""


def test_closing_the_window_ends_the_process(tmp_path):
    done = subprocess.run([sys.executable, "-c", PROCESS, str(tmp_path / "data")], timeout=60,
                          cwd=Path(main_module.__file__).parents[1], capture_output=True, text=True,
                          env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert done.returncode == 0, done.stderr
