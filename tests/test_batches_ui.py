"""Offline tests of the Batches tab. The fake batch server replaces Anthropic."""
import os
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QIcon
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app import main as main_module
from app.core.batch_import import ImportDefaults
from app.core.batches import ARCHIVED_ERROR, BatchEngine
from app.core.ledger import Ledger
from app.core.storage import ConversationStore
from app.ui import batches_tab, theme
from app.core.batches import QUEUE_CHANGED
from app.ui.batches import FAILED, NO_KEY, NONE, READY, BatchController, Snapshot
from app.ui.batches_tab import BatchesTab, batch_row
from app.ui.tray import AppTray
from tests.test_batches import HAIKU, FakeServer
from tests.test_main_window import KEY, REGISTRY, env, qapp, send, wait  # noqa: F401
from tests.test_workers import finishing


class Bench:
    def __init__(self, env):
        self.env, self.server, self.windows, self.engines = env, FakeServer(), [], []
        self.gates = []

    def open(self, key=True, poll=60_000, **scripts):
        w = self.env.open(key=key, options={"batch_client": self.server.client,
                                            "batch_poll_ms": poll}, **scripts)
        self.windows.append(w)
        idle(w)
        return w

    def engine(self):
        root = self.env.root
        engine = BatchEngine(root, store=ConversationStore(root),
                             ledger=Ledger(root / "usage_ledger.csv"), registry=REGISTRY,
                             api_key=KEY, client_factory=self.server.client)
        self.engines.append(engine)
        return engine

    def gate(self):
        gate = threading.Event()
        self.gates.append(gate)
        return gate

    def finish(self):
        for gate in self.gates:
            gate.set()
        for w in self.windows:
            wait(lambda w=w: w.batches.stop())
            w.batches.close()
        for engine in self.engines:
            engine.close()


@pytest.fixture
def bench(env):  # noqa: F811
    bench = Bench(env)
    yield bench
    bench.finish()


@pytest.fixture
def yes(monkeypatch):
    calls = []
    monkeypatch.setattr(batches_tab, "ask", lambda _p, title, text, _a: calls.append(
        (title, text)) or True)
    return calls


def idle(w):
    wait(lambda: not w.batches.busy() and not w.jobs.busy())


def show(w):
    w.open_batches()
    idle(w)
    return w.tab


def add(w, *texts):
    for text in texts:
        assert w.batches.enqueue(text, model=HAIKU, effort="medium")
    idle(w)


def pick(view, *rows):
    view.clearSelection()
    for row in rows:
        view.selectionModel().select(view.model().index(row, 0),
                                     view.selectionModel().SelectionFlag.Select)


def sent(w, *texts):
    tab = show(w)
    add(w, *texts)
    tab.submit_button.click()
    idle(w)
    return tab


def unknown(bench, w, *texts):
    bench.server.lose_next_reply = True
    tab = sent(w, *(texts or ("lost",)))
    pick(tab.batches, 0)
    dialog = tab.resolve()
    idle(w)
    return tab, dialog


def states(w):
    return sorted(i.state for i in w.batches.snapshot.items)


# --- the tab and the engine

def test_the_engine_opens_only_when_needed(bench):
    w = bench.open()
    assert w.batches.state == NONE and not (bench.env.root / "batches").exists()
    tab = show(w)
    assert isinstance(tab, BatchesTab) and w.batches.state == READY
    assert not tab.empty.isHidden() and tab.queue.isHidden()
    assert not tab.submit_button.isEnabled()
    w.new_chat()
    w.open_batches()
    assert w.tab is tab and sum(isinstance(t, BatchesTab) for t in w._tabs) == 1


def test_shortcut_close_and_open_again(bench):
    w = bench.open()
    w.activateWindow()
    QTest.keyClick(w, Qt.Key.Key_B, Qt.KeyboardModifier.ControlModifier)
    idle(w)
    tab = w.tab
    assert isinstance(tab, BatchesTab)
    w.close_tab(tab)
    assert not any(isinstance(t, BatchesTab) for t in w._tabs) and not w._new_drafts
    add(w, "one")  # a closed tab gets no signals
    assert show(w).queue.model().rowCount() == 1


def test_the_batches_tab_can_be_the_last_tab(bench):
    w = bench.open()
    tab = show(w)
    w.close_tab(next(t for t in w._tabs if t is not tab))
    assert w._tabs == [tab]
    w.close_tab(tab)
    assert len(w._tabs) == 1 and w.tab.untouched()


def test_split_view_and_font(bench):
    w = bench.open()
    tab = show(w)
    add(w, "one")
    w.split_button.click()
    other = w.panes[1].currentWidget()
    assert w.panes[0].currentWidget() is tab and other is not tab
    w.move_tab(tab) if w.can_move(tab) else w._activate(other)
    w._other_side()
    for size in (8, 16):
        w.show_font(size)
        for _ in range(3):
            w.resize(100, 100)
            QTest.qWait(40)
        assert tab.bar.rows() <= 2 and not tab.font_pending()
        for button in (tab.import_button, tab.submit_button, tab.refresh_button,
                       tab.open_button, tab.remove_button):
            assert button.width() >= button.minimumSizeHint().width()
    w.show_font(theme.FONT_PT)


def test_a_reply_continues_beside_the_tab(bench):
    w = bench.open(a=finishing("ok"))
    chat = w.tab
    send(w, "a")
    show(w)
    wait(lambda: not chat.running and not w.jobs.busy())
    assert chat._cards[-1].source_text() and isinstance(w.tab, BatchesTab)


def test_calls_run_off_the_ui_thread(bench, monkeypatch):
    threads = []
    for name in ("__init__", "enqueue", "submit_queued", "refresh", "cancel", "remove",
                 "candidates", "resolve_unknown", "close"):
        real = getattr(BatchEngine, name)

        def spy(self, *a, _real=real, _name=name, **k):
            threads.append((_name, threading.current_thread()))
            return _real(self, *a, **k)
        monkeypatch.setattr(BatchEngine, name, spy)
    w = bench.open()
    show(w)
    add(w, "one")
    c = w.batches
    c.submit(c.snapshot.queued)
    idle(w)
    c.refresh()
    c.cancel("msgbatch_001")
    c.remove(["x"])
    c.candidates("x")
    c.confirm_not_sent("x")
    idle(w)
    w.close()
    wait(lambda: w._ended)
    c.remove(["x"])
    assert {n for n, _ in threads} >= {"__init__", "enqueue", "submit_queued", "refresh",
                                       "cancel", "candidates", "resolve_unknown", "close"}
    assert threading.main_thread() not in {t for _, t in threads}


# --- key and lock

def test_no_key_then_a_key(bench):
    w = bench.open(key=False)
    tab = show(w)
    assert w.batches.state == NO_KEY and "API key" in tab.status.text()
    assert not tab.import_button.isEnabled() and tab.refresh_button.text() == "Try again"
    w.secrets.save_key("anthropic", KEY)
    w.batches.key_changed()
    idle(w)
    assert w.batches.state == READY and tab.import_button.isEnabled()


def test_a_changed_key_opens_a_new_engine(bench):
    w = bench.open()
    show(w)
    add(w, "one")
    old = w.batches._engine
    w.batches.key_changed()
    idle(w)
    assert w.batches._engine is old
    w.secrets.save_key("anthropic", "test-key-not-real-0002")
    w.batches.key_changed()
    idle(w)
    assert w.batches._engine is not old and old.closed
    assert states(w) == ["queued"]
    w.secrets.remove_key("anthropic")
    w.batches.key_changed()
    idle(w)
    assert w.batches.state == NO_KEY and w.batches._engine is None


def test_a_key_change_waits_for_a_submit(bench, yes):
    w = bench.open()
    tab = show(w)
    add(w, "one")
    gate = bench.server.gate = bench.gate()
    tab.submit_button.click()
    wait(lambda: bench.server.attempts == 1)
    w.secrets.save_key("anthropic", "test-key-not-real-0002")
    w.batches.key_changed()
    add_token = w.batches.enqueue("two", model=HAIKU, effort="medium")
    wait(lambda: add_token not in w.batches._running)  # a local change does not wait
    assert w.batches.busy("submit") and not w.batches._engine.closed
    gate.set()
    idle(w)
    assert states(w) == ["queued", "submitted"]


def test_lock_held_by_a_second_process(bench):
    other = bench.engine()
    w = bench.open()
    tab = show(w)
    assert w.batches.state == FAILED and "Another Basictalk" in tab.status.text()
    assert not tab.submit_button.isEnabled()
    other.close()
    tab.refresh_button.click()
    idle(w)
    assert w.batches.state == READY


# --- queue

def test_open_shows_the_queue_of_an_earlier_session(bench):
    engine = bench.engine()
    engine.enqueue("<b>old</b>", model=HAIKU, effort="medium")
    engine.close()
    w = bench.open()
    assert w.batches.state == READY
    index = show(w).queue.model().index(0, 0)
    assert index.data() == "<b>old</b>" and "<b>" not in index.data(Qt.ItemDataRole.ToolTipRole)


def test_enqueue_error_goes_to_its_token(bench):
    w = bench.open()
    got = []
    w.batches.finished.connect(lambda *a: got.append(a))
    token = w.batches.enqueue("x", model="gone", effort="medium")
    idle(w)
    assert got[-1][:2] == (token, "enqueue") and "not an Anthropic model" in got[-1][3]


def test_remove_asks_and_keeps_sent_items(bench, yes):
    w = bench.open()
    tab = sent(w, "sent")
    add(w, "a", "b")
    tab.queue.selectAll()
    tab.remove_button.click()
    idle(w)
    assert yes[-1][0] == "Remove requests" and states(w) == ["submitted"]
    assert "cannot be removed" in tab.notices.text("batch")


def test_remove_can_be_refused(bench, monkeypatch):
    monkeypatch.setattr(batches_tab, "ask", lambda *_: False)
    w = bench.open()
    tab = show(w)
    add(w, "a")
    pick(tab.queue, 0)
    tab.remove_button.click()
    tab.submit_button.click()
    idle(w)
    assert states(w) == ["queued"] and bench.server.attempts == 0


def test_selection_stays_after_a_change(bench):
    w = bench.open()
    tab = show(w)
    add(w, "a", "b")
    pick(tab.queue, 1)
    key = tab.queue.chosen()[0].custom_id
    add(w, "c")
    assert [i.custom_id for i in tab.queue.chosen()] == [key]


def test_a_large_queue_shows_fast(bench):
    import time
    w = bench.open()
    tab = show(w)
    add(w, "a")
    item = w.batches.snapshot.items[0]
    items = tuple(replace(item, custom_id=f"c{i}") for i in range(100_000))
    spent = []
    for _ in range(3):  # another program can delay one run
        tab.queue.show_rows(())
        start = time.perf_counter()
        tab.queue.show_rows(items)
        QApplication.processEvents()
        spent.append(time.perf_counter() - start)
    assert min(spent) < 0.1


# --- import

def test_import_shows_line_errors_first(bench, tmp_path):
    path = tmp_path / "prompts.jsonl"
    path.write_text('{"text": "good"}\n{"text": ""}\nnot json\n', "utf-8")
    w = bench.open()
    tab = show(w)
    dialog = tab.show_import(path)
    idle(w)
    shown = dialog.errors.toPlainText()
    assert "Line 2" in shown and "Line 3" in shown and states(w) == []
    assert dialog.add_button.text() == "Import 1 valid"
    dialog.add_button.click()
    idle(w)
    assert states(w) == ["queued"] and "2 lines not imported" in tab.notices.text("batch")


def test_import_uses_the_chosen_model_and_can_be_cancelled(bench, tmp_path):
    path = tmp_path / "prompts.csv"
    path.write_text("text\nhello\n", "utf-8")
    w = bench.open()
    tab = show(w)
    dialog = tab.show_import(path)
    row = next(i for i in range(dialog.model.count()) if dialog.model.itemData(i).id == HAIKU)
    dialog.model.setCurrentIndex(row)
    idle(w)
    assert dialog._parsed.rows[0].model == HAIKU
    dialog.close_button.click()
    idle(w)
    assert states(w) == []


@pytest.mark.parametrize("name, text", [("a.csv", "nope\n1\n"), ("a.txt", "x"), ("b.csv", "")])
def test_a_bad_import_file_is_explained(bench, tmp_path, name, text):
    (tmp_path / name).write_text(text, "utf-8")
    w = bench.open()
    dialog = show(w).show_import(tmp_path / name)
    idle(w)
    assert dialog.status.text().startswith("⚠  Nothing is imported.")
    assert not dialog.add_button.isEnabled()
    dialog.close_button.click()


def test_a_failed_import_adds_nothing(bench, tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text('{"text": "x", "files": [["2026-11-30_1000_abcd", "gone.txt"]]}\n', "utf-8")
    w = bench.open()
    dialog = show(w).show_import(path)
    idle(w)
    dialog.add_button.click()
    idle(w)
    assert "missing" in dialog.status.text() and states(w) == []
    assert dialog.close_button.isEnabled()
    dialog.close_button.click()


# --- submit, refresh, cancel

def test_submit_asks_about_the_cost(bench, yes):
    w = bench.open()
    tab = sent(w, "a", "b")
    title, text = yes[0]
    assert title == "Submit queue" and "2 requests" in text and "costs Anthropic credit" in text
    assert states(w) == ["submitted"] * 2 and "1 batch sent" in tab.notices.text("batch")
    assert w.batches.polling()


def test_a_queue_that_changed_is_not_sent(bench):
    w = bench.open()
    show(w)
    add(w, "a")
    confirmed, got = w.batches.snapshot.queued, []
    w.batches.finished.connect(lambda *a: got.append(a[3]))
    add(w, "b")
    w.batches.submit(confirmed)
    idle(w)
    assert got[-1] == QUEUE_CHANGED and bench.server.attempts == 0


def test_results_show_in_the_sidebar_and_open_in_a_tab(bench, yes):
    w = bench.open()
    tab = sent(w, "a question")
    bench.server.finish_all()
    tab.refresh_button.click()
    idle(w)
    item = w.batches.snapshot.items[0]
    assert item.state == "done" and item.conv_id in w.sidebar.ids()
    assert not w.batches.polling() and "Ended" in batch_row(w.batches.snapshot.batches[0]).detail
    pick(tab.queue, 0)
    tab.open_button.click()
    wait(lambda: w.tab.conv_id == item.conv_id and not w.jobs.busy())
    wait(lambda: len(w.tab._cards) == 2)
    assert tab in w._tabs


def test_the_poll_runs_only_with_an_open_batch(bench, yes):
    w = bench.open(poll=30)
    show(w)
    add(w, "a")
    assert not w.batches.polling()
    w.tab.submit_button.click()
    wait(lambda: bench.server.batches and not w.batches.busy("submit"))
    bench.server.finish_all()
    wait(lambda: states(w) == ["done"])
    idle(w)
    assert not w.batches.polling()


def test_a_start_reads_the_open_batches(bench):
    engine = bench.engine()
    engine.enqueue("a", model=HAIKU, effort="medium")
    engine.submit_queued()
    engine.close()
    bench.server.finish_all()
    w = bench.open()
    wait(lambda: states(w) == ["done"])
    idle(w)
    assert w.batches.snapshot.items[0].conv_id in w.sidebar.ids()


def test_a_refresh_error_is_shown_and_the_poll_continues(bench, yes):
    w = bench.open()
    tab = sent(w, "a")
    bench.server.fail_retrieve.add("msgbatch_001")
    tab.refresh_button.click()
    idle(w)
    batch = w.batches.snapshot.batches[0]
    assert batch.status == "error" and "The last refresh failed" in batch_row(batch).detail
    assert batch.error and "could not be read" in tab.notices.text("batch")
    assert w.batches.polling()


def test_an_engine_status_error_is_shown(bench, yes, monkeypatch):
    w = bench.open()
    sent(w, "a")
    monkeypatch.setattr(BatchEngine, "refresh", lambda self, bid=None: {bid: "error"})
    w.batches.refresh()
    idle(w)
    assert w.batches.snapshot.batches[0].status == "error"


def test_an_archived_batch_has_no_cost_row(bench, yes):
    w = bench.open()
    tab = sent(w, "a")
    bench.server.archived.add("msgbatch_001")
    tab.refresh_button.click()
    idle(w)
    batch = w.batches.snapshot.batches[0]
    assert batch.status == "archived" and batch.lost == 1
    assert "no local cost row" in batch_row(batch).detail
    assert "no local cost row" in tab.notices.text("batch")
    assert w.batches.snapshot.items[0].error == ARCHIVED_ERROR
    assert not (bench.env.root / "usage_ledger.csv").exists()


def test_cancel_asks_and_is_sent_once(bench, yes):
    w = bench.open()
    tab = sent(w, "a")
    pick(tab.batches, 0)
    assert tab.cancel_button.isEnabled()
    tab.cancel_button.click()
    idle(w)
    assert bench.server.cancels == ["msgbatch_001"] and yes[-1][0] == "Cancel batch"
    assert w.batches.snapshot.batches[0].status == "cancel requested"
    assert not tab.cancel_button.isEnabled()


def test_rejected_requests_are_named(bench, yes, monkeypatch):
    w = bench.open()
    tab = show(w)
    add(w, "a")

    def refuse(*_a, **_k):
        from app.core.batches import BatchError
        raise BatchError("too large")
    monkeypatch.setattr(BatchEngine, "_request", refuse)
    tab.submit_button.click()
    idle(w)
    assert states(w) == ["rejected"] and "No batch was sent" in tab.notices.text("batch")


# --- unknown submit

def test_an_unknown_submit_is_marked_and_never_sent_again(bench, yes):
    w = bench.open()
    bench.server.lose_next_reply = True
    tab = sent(w, "lost")
    assert states(w) == ["unknown"] and not tab.warning.isHidden()
    assert w.batches_button.text().startswith("⚠") and tab.notices.text("batch")
    assert not tab.submit_button.isEnabled() and bench.server.attempts == 1


def test_the_owner_adopts_the_batch(bench, yes):
    w = bench.open()
    tab, dialog = unknown(bench, w)
    assert [bid for _, bid in dialog.choices] == ["msgbatch_001"]
    assert not dialog.adopt_button.isEnabled() and not dialog.none_button.isEnabled()
    created = bench.server.batches["msgbatch_001"]["created"].astimezone()  # UTC at the server
    assert created.strftime("%Y-%m-%d %H:%M:%S") in dialog.choices[0][0].text()
    dialog.choices[0][0].click()
    assert dialog.adopt_button.isEnabled()
    dialog.sure.click()  # the two answers exclude each other
    assert not dialog.adopt_button.isEnabled() and not dialog.none_button.isEnabled()
    dialog.sure.click()
    dialog.adopt_button.click()
    idle(w)
    assert states(w) == ["submitted"] and bench.server.attempts == 1
    assert tab.warning.isHidden() and w.batches_button.text() == "Batches"
    assert w.batches.polling()


def test_the_owner_confirms_that_none_was_sent(bench, yes):
    w = bench.open()
    bench.server.fail_next_create = ConnectionError("no network")
    tab = sent(w, "a")
    pick(tab.batches, 0)
    dialog = tab.resolve()
    idle(w)
    assert not dialog.choices and "not a proof" in dialog.status.text()
    assert not dialog.none_button.isEnabled()
    dialog.sure.click()
    dialog.none_button.click()
    idle(w)
    assert states(w) == ["queued"] and bench.server.attempts == 1


def test_a_failed_search_permits_no_answer(bench, yes, monkeypatch):
    w = bench.open()
    bench.server.lose_next_reply = True
    tab = sent(w, "a")

    def down(limit):
        raise ConnectionError("down")
    monkeypatch.setattr(bench.server, "list", down)
    pick(tab.batches, 0)
    dialog = tab.resolve()
    idle(w)
    assert "search failed" in dialog.status.text()
    assert not dialog.sure.isEnabled() and not dialog.none_button.isEnabled()
    monkeypatch.undo()
    dialog.again_button.click()
    idle(w)
    assert dialog.choices and dialog.sure.isEnabled()
    dialog.close_button.click()
    assert states(w) == ["unknown"]


# --- close

def test_a_close_ends_a_blocked_refresh_and_frees_the_lock(bench, yes):
    w = bench.open()
    sent(w, "a")
    bench.server.block_retrieve = True
    w.batches.refresh()
    QTest.qWait(50)
    w.close()
    wait(lambda: w._ended, 3000)
    assert bench.engine().items()[0].state == "submitted"


def test_a_close_waits_for_a_submit(bench, yes):
    w = bench.open()
    tab = show(w)
    add(w, "a")
    gate = bench.server.gate = bench.gate()
    tab.submit_button.click()
    wait(lambda: bench.server.attempts == 1)
    w.close()
    QTest.qWait(100)
    assert not w._ended and "batch requests" in w.notices.text("close")
    assert w.batches.refresh() == 0  # no new command
    gate.set()
    wait(lambda: w._ended)
    item = bench.engine().items()[0]
    assert item.state == "submitted" and item.batch_id == "msgbatch_001"


def test_the_controller_continues_when_the_window_stays(bench):
    w = bench.open()
    show(w)
    w.batches.hold()
    assert w.batches.enqueue("x", model=HAIKU, effort="medium") == 0
    w.batches.resume()
    add(w, "x")
    assert states(w) == ["queued"]
    wait(lambda: w.batches.stop())
    w.batches.resume()
    w.batches.open()
    idle(w)
    assert w.batches.state == READY and states(w) == ["queued"]


def test_an_old_snapshot_does_not_replace_a_new_one(bench):
    w = bench.open()
    show(w)
    add(w, "a")
    from app.ui.batches import _Outcome
    w.batches._done(0, "enqueue", _Outcome(None, "", READY, Snapshot(number=1)), None)
    assert states(w) == ["queued"]


def test_the_key_is_in_no_file_and_no_status(bench, yes):
    w = bench.open()
    sent(w, "a")
    w.batches.parse(bench.env.root / "none.csv", ImportDefaults(HAIKU, "medium"))
    idle(w)
    for path in (bench.env.root / "batches").rglob("*"):
        if path.is_file() and path.name != ".lock":
            assert KEY.encode() not in path.read_bytes()


# --- the switch of the composer

def queue_mode(w, text="", tab=None):
    tab = tab or w.tab
    tab.composer.batch_button.click()
    tab.composer.edit.setPlainText(text)
    return tab


def attach(w, tab, path):
    path.write_text("notes", "utf8")
    tab.add_files([path])
    wait(lambda: not tab.unsent.waiting() and not w.files_jobs.busy())


def test_the_queue_gets_the_message_with_its_settings_and_files(bench, tmp_path):
    w = bench.open()
    tab = queue_mode(w, "hello")
    tab.model.setCurrentIndex(tab.model.findData(HAIKU))
    tab.prompt.setPlainText("Be short.")
    tab.caching.setChecked(True)
    attach(w, tab, tmp_path / "notes.txt")
    copy = tab.unsent.items[0].path
    QTest.keyClick(tab.composer.edit, Qt.Key.Key_Return)
    assert tab.composer.text() == "hello" and tab.unsent.items  # until the queue has it
    idle(w)
    wait(lambda: not w.files_jobs.busy())
    item, = w.batches.snapshot.items
    assert (item.text, item.model, item.effort) == ("hello", HAIKU, tab.effort.currentData())
    assert (item.system_prompt, item.prompt_caching) == ("Be short.", True)
    assert len(item.own_files) == 1 and not copy.exists()
    assert tab.composer.text() == "" and not tab.unsent.items and not tab.conv_id
    assert bench.server.attempts == 0 and not w.manager._live
    assert "batch queue" in tab.notices.text("send") and tab.batch


def test_a_refused_message_keeps_the_text_and_the_files(bench, tmp_path, monkeypatch):
    w = bench.open(key=False)
    tab = queue_mode(w, "hello")
    attach(w, tab, tmp_path / "notes.txt")
    tab.composer.send_button.click()
    idle(w)
    assert "API key" in tab.notices.text("send")
    monkeypatch.setattr(w.batches, "enqueue", lambda *a, **k: 0)
    tab.composer.send_button.click()
    assert "closes" in tab.notices.text("send") and not tab.sending
    assert tab.composer.text() == "hello" and tab.unsent.items[0].path.exists()


def test_one_send_at_a_time_and_only_its_own_result_counts(bench, monkeypatch):
    w = bench.open()
    tab = queue_mode(w, "hello")
    calls = []
    monkeypatch.setattr(w.batches, "enqueue", lambda *a, **k: calls.append(a) or 77)
    for _ in range(2):
        tab._send("hello")
    assert len(calls) == 1 and tab.composer.edit.isReadOnly()
    assert tab.composer.send_button.text() == "Queueing..."
    assert not tab.composer.batch_button.isEnabled()
    w.batches.finished.emit(76, "enqueue", None, "")
    w.close_tab(tab)
    assert tab in w._tabs and "batch queue" in w.notices.text("list")
    assert tab.sending and tab.composer.text() == "hello"
    w.batches.finished.emit(77, "enqueue", None, "the disk is full")
    assert "disk is full" in tab.notices.text("send") and tab.composer.text() == "hello"
    assert tab.composer.send_button.isEnabled()


def test_only_claude_models_have_the_switch(bench):
    w = bench.open()
    tab, composer = w.tab, w.tab.composer
    assert not composer.mode_part.isHidden() and composer.note_area.isHidden()
    queue_mode(w)
    assert composer.send_button.text() == "Queue" and not composer.note_area.isHidden()
    tab.model.setCurrentIndex(tab.model.findData(HAIKU))
    assert tab.batch
    tab.provider.setCurrentIndex(tab.provider.findData("openai"))
    assert not tab.batch and composer.mode_part.isHidden() and composer.note_area.isHidden()
    assert composer.send_button.text() == "Send"
    tab.provider.setCurrentIndex(tab.provider.findData("anthropic"))
    assert not tab.batch and composer.live_button.isChecked()


def test_the_switch_is_per_tab_and_works_with_the_keyboard(bench):
    w = bench.open()
    first = w.tab
    QTest.keyClick(first.composer.batch_button, Qt.Key.Key_Space)
    assert first.batch and not first.untouched()
    w.new_chat()
    assert w.tab is not first and not w.tab.batch
    first.composer.live_button.click()
    assert not first.batch and first.composer.send_button.text() == "Send"


def test_a_chat_with_messages_shows_that_they_are_not_sent(bench):
    w = bench.open(a=finishing("ok"), b=finishing("live"))
    queue_mode(w)
    assert "earlier messages" not in w.tab.composer.note.text()
    w.tab.composer.live_button.click()
    send(w, "a")
    wait(lambda: not w.tab.running and not w.jobs.busy())
    queue_mode(w, "next")
    assert "⚠" in w.tab.composer.note.text()
    assert "new chat" in w.tab.composer.note.accessibleName()
    conv = w.tab.conv_id
    w.tab.composer.send_button.click()
    idle(w)
    assert len(w.store.read(conv).turns) == 2 and w.tab.composer.text() == ""
    w.tab.composer.live_button.click()
    send(w, "b")
    wait(lambda: not w.tab.running and not w.jobs.busy())
    assert len(w.store.read(conv).turns) == 4


def test_a_closed_tab_keeps_the_mode_of_its_draft(bench):
    w = bench.open(a=finishing("ok"))
    send(w, "a")
    wait(lambda: not w.tab.running and not w.jobs.busy())
    conv = w.tab.conv_id
    w.close_tab(queue_mode(w, "later"))
    idle(w)
    w.open_chat(conv)
    idle(w)
    assert w.tab.batch and w.tab.composer.text() == "later"
    w.tab.composer.send_button.click()
    idle(w)
    w.close_tab(w.tab)
    assert conv not in w._drafts
    w.new_chat()
    w.close_tab(queue_mode(w, "new"))
    w.new_chat()
    assert w.tab.batch and w.tab.composer.text() == "new"


def test_a_message_that_the_queue_refuses_stops_the_close(bench, monkeypatch):
    w = bench.open()
    tab = queue_mode(w, "hello")
    gate = bench.gate()

    def fail(*_a, **_k):
        gate.wait(5)
        raise OSError("disk is full")
    monkeypatch.setattr(BatchEngine, "enqueue", fail)
    tab.composer.send_button.click()
    assert not w.close()
    gate.set()
    wait(lambda: "disk is full" in w.notices.text("close"))
    assert not w._ended and tab.composer.text() == "hello"
    w.close()
    wait(lambda: w._ended)


def test_the_switch_fits_in_a_narrow_split(bench):
    w = bench.open()
    w.split_button.click()
    for pane in w.panes:
        queue_mode(w, tab=pane.currentWidget())
    for size in (8, 10, 16):
        w.show_font(size)
        for _ in range(3):
            w.resize(100, 100)
            QTest.qWait(40)
        for pane in w.panes:
            composer = pane.currentWidget().composer
            for alone in (False, True):
                composer.set_mode(True, True, alone)
                QTest.qWait(40)
                assert composer.note_area.verticalScrollBar().maximum() == 0
            for button in (composer.live_button, composer.batch_button, composer.send_button):
                assert button.width() >= button.minimumSizeHint().width()
                place = button.mapTo(composer, button.rect().topLeft())
                assert composer.rect().contains(button.rect().translated(place))
    w.show_font(theme.FONT_PT)


# --- the tray

class FakeTray(QObject):
    activated = Signal(object)
    messageClicked = Signal()
    available = True

    def __init__(self, _icon, parent):
        super().__init__(parent)
        self.messages, self.tip, self.shown, self.menu = [], "", False, None

    @classmethod
    def isSystemTrayAvailable(cls):
        return cls.available

    def show(self):
        self.shown = True

    def hide(self):
        self.shown = False

    def isVisible(self):
        return self.shown

    def setContextMenu(self, menu):
        self.menu = menu

    def toolTip(self):
        return self.tip

    def setToolTip(self, tip):
        self.tip = tip

    def showMessage(self, title, text, *_):
        self.messages.append((title, text))


@pytest.fixture
def tray(monkeypatch):
    monkeypatch.setattr(FakeTray, "available", True)
    return lambda w: AppTray(w, QIcon(), FakeTray)


def finish_batches(bench, w):
    bench.server.finish_all()
    w.batches.refresh()
    idle(w)


def test_a_close_hides_the_window_only_while_a_batch_is_open(bench, yes, tray):
    w = bench.open()
    t = tray(w)
    sent(w, "secret text", "two")
    assert not w.close() and w.isHidden() and not w._ended and not w._closing
    assert w.batches.polling() and "1 open batch" in t.icon.tip
    finish_batches(bench, w)
    assert w.isHidden() and not w._ended and t.icon.shown and not w.batches.polling()
    assert t.icon.messages == [("Basictalk", "A batch ended: 2 requests. 2 done.")]
    assert "2 done" in t.icon.tip and "2 done" in w.notices.text("batch-end")
    t.menu.actions()[0].trigger()
    assert w.isVisible() and "2 done" not in t.icon.tip
    w.close()
    wait(lambda: w._ended)
    assert not t.icon.shown


def test_exit_ends_the_app_with_an_open_batch(bench, yes, tray):
    w = bench.open()
    t = tray(w)
    sent(w, "one")
    w.close()
    assert [a.text() for a in t.menu.actions()] == ["Open", "Exit"] and w.isHidden()
    t.menu.actions()[1].trigger()
    wait(lambda: w._ended)
    assert w.isHidden() and not t.icon.shown


def test_exit_waits_for_a_submit(bench, yes, tray):
    w = bench.open()
    t = tray(w)
    tab = sent(w, "one")
    add(w, "two")
    gate = bench.server.gate = bench.gate()
    tab.submit_button.click()
    wait(lambda: bench.server.attempts == 2)
    t.exit()
    QTest.qWait(80)  # the retries of the close do not hide the window
    assert w.isVisible() and not w._ended
    gate.set()
    wait(lambda: w._ended)
    assert all(i.state == "submitted" for i in bench.engine().items())


@pytest.mark.parametrize("when", ["no tray", "gone", "no batch", "session end"])
def test_a_close_ends_the_app(bench, yes, tray, monkeypatch, when):
    if when == "no tray":
        monkeypatch.setattr(FakeTray, "available", False)
    w = bench.open()
    t = tray(w)
    if when != "no batch":
        sent(w, "one")
    if when == "gone":
        monkeypatch.setattr(FakeTray, "available", False)
    if when == "session end":
        t.prepare_exit()
    w.close()
    wait(lambda: w._ended)


def test_a_failed_exit_permits_a_hide_again(bench, yes, tray):
    w = bench.open()
    t = tray(w)
    sent(w, "one")
    w._retired_error = "the settings are not saved"
    t.exit()
    wait(lambda: "Exit in the tray menu again" in w.notices.text("close"))
    assert not w.close() and w.isHidden() and not w._closing
    t.exit()
    wait(lambda: w._ended)


def test_each_batch_is_reported_once_with_its_counts(bench, yes, tray):
    w = bench.open()
    t = tray(w)
    tab = sent(w, "good", "bad")
    items = {i.text: i.custom_id for i in w.batches.snapshot.items}
    bench.server.outcomes[items["bad"]] = "errored"
    finish_batches(bench, w)
    w.batches.refresh()
    add(w, "more")
    assert [m[1] for m in t.icon.messages] == ["A batch ended: 2 requests. 1 done, 1 failed."]
    tab.submit_button.click()
    idle(w)
    finish_batches(bench, w)
    assert t.icon.messages[1:] == [("Basictalk", "A batch ended: 1 request. 1 done.")]
    assert w.notices.text("batch-end").startswith("2 batches ended: 3 requests.")


def test_a_start_reports_a_batch_that_ended_before(bench, tray, monkeypatch):
    engine = bench.engine()
    engine.enqueue("secret text", model=HAIKU, effort="medium")
    engine.submit_queued()
    engine.close()
    bench.server.finish_all()
    made = []
    start = BatchController.start
    monkeypatch.setattr(BatchController, "start",
                        lambda c: QTimer.singleShot(0, lambda: made.append(tray(w_of(c)))
                                                    or start(c)) or 1)

    def w_of(controller):
        return controller.parent()
    w = bench.open()
    wait(lambda: made and w.notices.text("batch-end"))
    assert [m[1] for m in made[0].icon.messages] == ["A batch ended: 1 request. 1 done."]
    monkeypatch.undo()
    assert w.notices.text("batch-end") == "A batch ended: 1 request. 1 done."
    w.close()
    wait(lambda: w._ended)
    second = bench.open()  # an old batch is not new
    t = tray(second)
    idle(second)
    assert not t.icon.messages and not second.notices.text("batch-end")


def test_a_click_on_the_message_shows_the_batches_tab(bench, yes, tray):
    w = bench.open()
    t = tray(w)
    sent(w, "one")
    w.new_chat()
    w.close()
    finish_batches(bench, w)
    t.icon.messageClicked.emit()
    assert w.isVisible() and isinstance(w.tab, BatchesTab)
    assert not w.notices.text("batch-end")
    w.new_chat()
    w._starting = True
    t.icon.messageClicked.emit()
    assert not isinstance(w.tab, BatchesTab)
    w._found_chats(None, OSError("x"))
    assert isinstance(w.tab, BatchesTab)


def test_a_quit_with_no_close_event_closes_the_engine(bench, yes):
    w = bench.open()
    sent(w, "one")
    old = w.batches._engine
    bench.server.block_retrieve = True
    w.batches.refresh()
    main_module.finish(w)
    assert old.closed and w.batches._engine is None
    assert bench.engine().items()  # the lock is free


QUIT = """
import sys
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from app import main
from app.core.secrets_store import SecretsStore
from app.ui import main_window
from tests.test_batches import FakeServer, HAIKU
from tests.test_secrets_store import FakeCipher
real, made = main_window.MainWindow, []
def make(registry, data):
    secrets = SecretsStore(data, FakeCipher())
    secrets.save_key("anthropic", "test-key-not-real-0001")
    w = real(registry, data, secrets, batch_client=FakeServer().client)
    w.batches.enqueue("x", model=HAIKU, effort="medium")
    made.append(w)
    return w
main.MainWindow = make
app = QApplication([])
def stop():
    if made[0].batches.busy():
        QTimer.singleShot(50, stop)
        return
    made.append(made[0].batches._engine)
    app.exit(3)
QTimer.singleShot(50, stop)
code = main.run(app, Path(sys.argv[1]))
assert not made[0]._ended and made[1].closed
main.leave(code)
sys.exit(code)
"""


def test_the_process_ends_after_a_quit_with_no_close_event(tmp_path):
    (tmp_path / "data").mkdir()
    done = subprocess.run([sys.executable, "-c", QUIT, str(tmp_path / "data")], timeout=60,
                          cwd=Path(main_module.__file__).parents[1], capture_output=True, text=True,
                          env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert done.returncode == 3, done.stderr
