"""Offline tests of the chat list. No test opens Explorer or a dialog."""
import threading

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QContextMenuEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QLineEdit, QMessageBox, QPushButton

from app.core.providers.base import StreamResult
from app.core.storage import ConversationStore, Turn
from app.ui import main_window, sidebar
from app.ui.main_window import Draft
from tests.test_main_window import SONNET, env, idle, qapp, send, wait  # noqa: F401
from tests.test_workers import Blocking, finishing, reply


def make(env, *titles):  # noqa: F811
    """Create chats. The first title is the oldest chat. The last chat opens at the start."""
    store, ids = ConversationStore(env.root), []
    for i, title in enumerate(titles):
        conv = store.create(title=title, provider="anthropic", model=SONNET, effort="high").id
        store.append_turns(conv, [Turn("user", f"question {title}"),
                                  Turn("assistant", f"answer {title}", model=SONNET)])
        new = f"2026-01-{i + 1:02}_0900_00{i:02x}"
        folder = env.root / "conversations"
        path = folder / f"{conv}.txt"
        text = path.read_text("utf-8").replace(f"id: {conv}", f"id: {new}")
        at = text.index("updated_at: ")
        end = text.index("\n", at)
        text = text[:at] + f"updated_at: 2026-01-{i + 1:02}T09:00:00+00:00" + text[end:]
        (folder / f"{new}.txt").write_bytes(text.encode())
        (folder / f"{conv}.jsonl").rename(folder / f"{new}.jsonl")
        path.unlink()
        ids.append(new)
    return ids


def done(w):
    wait(lambda: not w.jobs.busy())


def txt(env, conv):  # noqa: F811
    return env.root / "conversations" / f"{conv}.txt"


def click(w, conv):
    item = w.sidebar._items[conv]
    w.sidebar.list.scrollToItem(item)
    QTest.mouseClick(w.sidebar.list.viewport(), Qt.MouseButton.LeftButton,
                     pos=w.sidebar.list.visualItemRect(item).center())


def key(w, conv, code, modifier=Qt.KeyboardModifier.NoModifier):
    w.sidebar.list.setCurrentItem(w.sidebar._items[conv])
    QTest.keyClick(w.sidebar.list, code, modifier)


def texts(w):
    return [c.source_text() for c in w.tab._cards]


@pytest.fixture
def answers(monkeypatch):
    """Answer the dialogs. Each call is kept."""
    state = {"delete": True, "title": "new title", "calls": []}

    def delete(_parent, title, draft):
        state["calls"].append((title, draft))
        return state["delete"]

    def ask(_parent, title):
        state["calls"].append(title)
        return state["title"]
    monkeypatch.setattr(sidebar, "confirm_delete", delete)
    monkeypatch.setattr(sidebar, "ask_title", ask)
    return state


# --- list

def test_list_is_newest_first_and_read_off_the_ui_thread(env, monkeypatch):  # noqa: F811
    ids = make(env, "one", "two", "three")
    threads, real = [], main_window.scan_chats
    monkeypatch.setattr(main_window, "scan_chats",
                        lambda *a: threads.append(threading.current_thread()) or real(*a))
    w = env.open()
    assert w.sidebar.ids() == ids[::-1]
    assert threads and threading.main_thread() not in threads
    assert w.sidebar.selected() == w.tab.conv_id == ids[2]


def test_empty_and_error_states(env, monkeypatch):  # noqa: F811
    w = env.open()
    assert w.sidebar.status.text() == "No chats."

    def fail(*_):
        raise OSError("disk error")
    monkeypatch.setattr(w.store, "list_headers", fail)
    w.refresh_chats()
    done(w)
    assert "disk error" in w.sidebar.status.text()


def test_loading_state(env):  # noqa: F811
    w = sidebar.Sidebar()
    assert w.status.text() == "Loading chats..."
    w.deleteLater()


def test_titles_are_plain_text(env):  # noqa: F811
    ids = make(env, "<b>x</b><img src=y>")
    w = env.open()
    assert w.sidebar.title(ids[0]) == "<b>x</b><img src=y>"
    assert "<img" not in w.sidebar._items[ids[0]].toolTip()


# --- filter

def test_filter_while_typing(env):  # noqa: F811
    ids = make(env, "Alpha", "beta [x]", "alphabet")
    w = env.open()
    QTest.keyClicks(w.sidebar.filter, "ALPHA")
    assert w.sidebar.ids() == [ids[2], ids[0]]
    assert w.sidebar.status.text() == "2 of 3 chats"
    w.sidebar.filter.setText("[x]")
    assert w.sidebar.ids() == [ids[1]]
    w.sidebar.filter.setText("zzz")
    assert w.sidebar.status.text() == "No title has this text."
    QTest.keyClick(w.sidebar.filter, Qt.Key.Key_Escape)
    assert len(w.sidebar.ids()) == 3


def test_a_hidden_chat_is_not_a_target(env, answers):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open()
    w.sidebar.filter.setText("one")
    assert w.sidebar.selected() == ids[1]
    QTest.keyClick(w.sidebar.list, Qt.Key.Key_Delete)
    assert answers["calls"] == []
    QTest.keyClick(w.sidebar.filter, Qt.Key.Key_Down)
    QTest.keyClick(w.sidebar.list, Qt.Key.Key_Return)
    done(w)
    assert w.tab.conv_id == ids[0]


# --- open

@pytest.mark.parametrize("how", ["click", "enter"])
def test_open_shows_history_and_settings(env, how):  # noqa: F811
    ids = make(env, "one", "two")
    ConversationStore(env.root).update_settings(ids[0], effort="low", system_prompt="Be short.")
    text = txt(env, ids[0]).read_text("utf-8")
    at = text.index("updated_at: ")
    txt(env, ids[0]).write_bytes(
        (text[:at] + "updated_at: 2025" + text[text.index("\n", at):]).encode())
    w = env.open()
    assert w.tab.conv_id == ids[1]
    click(w, ids[0]) if how == "click" else key(w, ids[0], Qt.Key.Key_Return)
    done(w)
    assert texts(w) == ["question one", "answer one"]
    assert w.tab.effort.currentData() == "low"
    assert w.tab.prompt.toPlainText() == "Be short."
    assert w.sidebar.selected() == ids[0]


def test_arrow_keys_do_not_open(env):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open()
    key(w, ids[1], Qt.Key.Key_Down)
    assert w.sidebar.selected() == ids[0]
    assert w.tab.conv_id == ids[1]


def test_open_chat_is_only_focused(env):  # noqa: F811
    ids = make(env, "one")
    w = env.open()
    tab = w.tab
    click(w, ids[0])
    assert w.tab is tab


def test_settings_save_of_the_old_chat_survives_a_switch(env):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open()
    w.tab.prompt.setPlainText("kept")
    w.open_chat(ids[0])
    done(w)
    assert w.store.read(ids[1]).header.system_prompt == "kept"
    assert w.notices.text("chats") == ""


def test_switch_is_possible_while_a_reply_runs(env):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open(a=Blocking("part"))
    send(w, "a")
    running = w.tab
    click(w, ids[0])
    done(w)
    assert w.tab.conv_id == ids[0] == w.sidebar.selected()
    assert w.notices.text("list") == ""
    assert running.running and w.manager.is_running(ids[1])
    click(w, ids[1])
    assert w.tab is running
    w.tab._stop()
    idle(w)


# --- unsent text

def test_unsent_text_survives_a_switch(env):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open()
    w.tab.composer.edit.setPlainText("draft two")
    w.open_chat(ids[0])
    done(w)
    assert w.tab.composer.text() == ""
    assert "Unsent" in w.sidebar.detail(ids[1])
    w.open_chat(ids[1])
    done(w)
    assert w.tab.composer.text() == "draft two"
    assert "Unsent" not in w.sidebar.detail(ids[1])


def test_unsent_new_chat_survives_a_switch(env):  # noqa: F811
    ids = make(env, "one")
    w = env.open()
    w.new_chat()
    w.tab.model.setCurrentIndex(w.tab.model.findData("claude-haiku-5-5"))
    w.tab.prompt.setPlainText("Be short.")
    w.tab.composer.edit.setPlainText("draft")
    draft = w.tab
    w.new_chat()
    assert w.tab is not draft and w.tab.untouched()
    w.open_chat(ids[0])
    assert draft.composer.text() == "draft"
    w.close_tab(draft)
    done(w)
    assert "unsent" in w.new_button.text()
    w.new_button.click()
    assert (w.tab.composer.text(), w.tab.prompt.toPlainText(), w.tab.model.currentData()) == (
        "draft", "Be short.", "claude-haiku-5-5")
    assert w.new_button.text() == "New chat"


# --- rename

def test_rename_by_key_keeps_selection_and_filter(env, answers):  # noqa: F811
    ids = make(env, "one", "two", "three")
    w = env.open()
    w.sidebar.filter.setText("t")
    answers["title"] = "two renamed"
    key(w, ids[1], Qt.Key.Key_F2)
    done(w)
    assert w.store.read(ids[1]).header.title == "two renamed"
    assert w.sidebar.title(ids[1]) == "two renamed"
    assert w.sidebar.selected() == ids[1]
    assert w.sidebar.ids() == [ids[2], ids[1]]


def test_cancelled_rename_and_failed_rename(env, answers):  # noqa: F811
    ids = make(env, "one")
    w = env.open()
    answers["title"] = None
    w.rename_chat(ids[0])
    assert not w.jobs.busy()
    answers["title"] = "x"
    txt(env, ids[0]).unlink()
    w.rename_chat(ids[0])
    done(w)
    assert "not renamed" in w.notices.text("list")


def test_rename_dialog(env):  # noqa: F811
    results = []

    def type_text(text):
        from PySide6.QtCore import QTimer

        def act():
            box = QApplication.activeModalWidget()
            assert isinstance(box, QInputDialog)
            box.findChild(QLineEdit).setText(text)
            box.accept()
        QTimer.singleShot(0, act)
        results.append(sidebar.ask_title(None, "old"))
    type_text("  new  ")
    type_text("   ")
    assert results == ["new", None]


# --- delete

def test_delete_other_chat(env, answers):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open()
    key(w, ids[0], Qt.Key.Key_Delete)
    done(w)
    assert answers["calls"] == [("one", False)]
    assert not txt(env, ids[0]).exists()
    assert w.sidebar.ids() == [ids[1]]
    assert w.tab.conv_id == ids[1] == w.sidebar.selected()


def test_cancelled_delete_changes_nothing(env, answers):  # noqa: F811
    ids = make(env, "one")
    w = env.open()
    answers["delete"] = False
    w.delete_chat(ids[0])
    done(w)
    assert txt(env, ids[0]).exists()
    assert w.tab.conv_id == ids[0]


def test_delete_open_chat_with_a_pending_save(env, answers):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open()
    old = w.tab
    old.prompt.setPlainText("pending")
    assert old._save_timer.isActive()
    w.delete_chat(ids[1])
    assert not w.open_chat(ids[1])
    done(w)
    QTest.qWait(800)  # longer than the save delay
    done(w)
    assert w.tab.conv_id == "" and w.tab.isEnabled()
    assert not list((env.root / "conversations").glob(f"{ids[1]}*"))
    assert w.sidebar.ids() == [ids[0]]
    assert w.sidebar.selected() == ""
    for area in (w.notices, w.tab.notices):
        assert area._texts in ({}, {"list": "The chat is not opened. "
                                            "Basictalk deletes this chat."})


def test_failed_save_of_a_deleted_chat_shows_no_error(env, answers, monkeypatch):  # noqa: F811
    ids = make(env, "one")
    w = env.open()

    def fail(*_, **__):
        raise OSError("disk is full")
    monkeypatch.setattr(w.store, "update_settings", fail)
    w.tab.prompt.setPlainText("pending")
    w.delete_chat(ids[0])
    done(w)
    assert w.notices._texts == {}
    assert not txt(env, ids[0]).exists()


def test_failed_delete_keeps_the_chat_and_its_text(env, answers, monkeypatch):  # noqa: F811
    ids = make(env, "one")
    w = env.open()

    def fail(*_):
        raise OSError("file is in use")
    monkeypatch.setattr(w.store, "delete", fail)
    w.tab.composer.edit.setPlainText("draft")
    w.delete_chat(ids[0])
    done(w)
    assert answers["calls"] == [("one", True)]
    assert "file is in use" in w.notices.text("list")
    assert w._drafts == {ids[0]: Draft("draft")}
    assert w.open_chat(ids[0])


def test_delete_of_a_missing_file_removes_the_row(env, answers):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open()
    txt(env, ids[0]).unlink()
    w.delete_chat(ids[0])
    done(w)
    assert w.notices.text("list") == ""
    assert w.sidebar.ids() == [ids[1]]


def test_rename_and_delete_are_refused_while_a_reply_runs(env, answers):  # noqa: F811
    ids = make(env, "one", "two")
    script = Blocking("part")
    w = env.open(a=script)
    send(w, "a")
    wait(script.streamed.is_set)  # a Stop before the text gives an empty reply
    for action, word in ((w.rename_chat, "renamed"), (w.delete_chat, "deleted")):
        action(ids[1])
        assert f"not {word}" in w.notices.text("list")
    assert answers["calls"] == []
    w.delete_chat(ids[0])  # another chat has no running reply
    done(w)
    assert not txt(env, ids[0]).exists()
    w.tab._stop()
    idle(w)
    assert w.store.read(ids[1]).turns[-1].text == "part"


@pytest.mark.parametrize("name, word", [("ask_title", "renamed"), ("confirm_delete", "deleted")])
def test_a_reply_that_starts_during_the_dialog_is_safe(env, monkeypatch, name, word):  # noqa: F811
    ids = make(env, "one")
    w = env.open(a=Blocking("part"))

    def dialog(*_):
        send(w, "a")
        return "yes"
    monkeypatch.setattr(sidebar, name, dialog)
    (w.rename_chat if word == "renamed" else w.delete_chat)(ids[0])
    assert f"not {word}" in w.notices.text("list")
    w.tab._stop()
    idle(w)
    assert w.store.read(ids[0]).header.title == "one"


def test_confirm_dialog_defaults_to_cancel(env):  # noqa: F811
    from PySide6.QtCore import QTimer
    seen = []

    def press(name):
        def act():
            box = QApplication.activeModalWidget()
            assert isinstance(box, QMessageBox)
            seen.append((box.textFormat(), box.defaultButton().text(), box.text()))
            if name is None:
                QTest.keyClick(box, Qt.Key.Key_Escape)
            else:
                next(b for b in box.findChildren(QPushButton) if b.text() == name).click()
        QTimer.singleShot(0, act)
        return sidebar.confirm_delete(None, "<b>t</b>", True)
    assert press("Delete chat") is True
    assert press(None) is False
    assert seen[0][0] == Qt.TextFormat.PlainText
    assert "Cancel" in seen[0][1]
    assert "<b>t</b>" in seen[0][2] and "unsent text" in seen[0][2]


# --- Explorer and menu

def test_explorer_gets_a_list_of_arguments(env, monkeypatch):  # noqa: F811
    ids = make(env, "one")
    calls = []
    monkeypatch.setattr(sidebar.subprocess, "Popen", lambda *a, **k: calls.append((a, k)))
    w = env.open()
    key(w, ids[0], Qt.Key.Key_E, Qt.KeyboardModifier.ControlModifier)
    done(w)
    ((args,), options), = calls
    assert args[0].lower().endswith("explorer.exe")
    assert args[1:] == ["/select,", str(txt(env, ids[0]).resolve())]
    assert options == {}
    txt(env, ids[0]).unlink()
    w.show_file(ids[0])
    done(w)
    assert len(calls) == 1
    assert "does not exist" in w.notices.text("list")


def test_menu_by_keyboard_and_mouse(env):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open()
    places = []
    w.sidebar.list.menu.disconnect()
    w.sidebar.list.menu.connect(places.append)
    w.sidebar.list.setCurrentItem(w.sidebar._items[ids[0]])
    rect = w.sidebar.list.visualItemRect(w.sidebar._items[ids[0]])
    for reason, pos in ((QContextMenuEvent.Reason.Keyboard, QPoint()),
                        (QContextMenuEvent.Reason.Mouse, QPoint(5, 5)),
                        (QContextMenuEvent.Reason.Mouse, QPoint(5, 400))):  # no row here
        w.sidebar.list.contextMenuEvent(QContextMenuEvent(reason, pos, QPoint(7, 7)))
    assert places == [w.sidebar.list.viewport().mapToGlobal(rect.center()), QPoint(7, 7)]
    seen = []
    for name in ("rename", "show", "delete"):
        signal = getattr(w.sidebar, f"{name}_requested")
        signal.disconnect()
        signal.connect(lambda conv, n=name: seen.append((n, conv)))
    menu = w.sidebar.make_menu(ids[0])
    for action in menu.actions():
        action.trigger()
    assert seen == [(n, ids[0]) for n in ("rename", "show", "delete")]


# --- updates

def test_new_chat_and_reply_update_the_list(env):  # noqa: F811
    ids = make(env, "one")
    w = env.open(hello=finishing("x"))
    w.sidebar.filter.setText("e")
    w.new_chat()
    assert w.sidebar.selected() == ""
    before = w.sidebar.ids()
    send(w, "hello")
    idle(w)
    assert before == [ids[0]]
    assert w.sidebar.ids() == [w.tab.conv_id, ids[0]]
    assert w.sidebar.selected() == w.tab.conv_id
    assert w.sidebar.filter.text() == "e"
    assert w.sidebar.title(w.tab.conv_id) == "hello"


def test_reply_updates_the_date(env):  # noqa: F811
    ids = make(env, "one")
    w = env.open(lambda turns, **_: reply("x"))
    old = w.sidebar.detail(ids[0])
    send(w, "a")
    idle(w)
    assert w.sidebar.detail(ids[0]) != old
    assert isinstance(reply("x"), StreamResult)


def test_refused_first_send_adds_the_chat(env, monkeypatch):  # noqa: F811
    w = env.open(a=finishing("x"))

    def refuse(_request):
        raise OSError("no")
    monkeypatch.setattr(w.manager, "start_stream", refuse)
    send(w, "a")
    done(w)
    assert w.sidebar.ids() == [w.tab.conv_id]


def test_requests_during_a_read_cause_one_more_read(env, monkeypatch):  # noqa: F811
    w = env.open()
    calls, real = [], main_window.scan_chats
    monkeypatch.setattr(main_window, "scan_chats", lambda *a: calls.append(1) or real(*a))
    for _ in range(5):
        w.refresh_chats()
    done(w)
    assert len(calls) == 2


# --- damaged

def test_damaged_header(env, answers):  # noqa: F811
    ids = make(env, "one", "two")
    txt(env, ids[0]).write_text("bad")
    w = env.open()
    assert w.sidebar.ids() == ids[::-1]
    assert "⚠ Cannot be read" in w.sidebar.detail(ids[0])
    assert not w.sidebar.make_menu(ids[0]).actions()[0].isEnabled()
    key(w, ids[0], Qt.Key.Key_F2)
    assert answers["calls"] == []
    click(w, ids[0])
    done(w)
    assert "damaged" in w.tab.notices.text("damaged")
    assert txt(env, ids[0]).read_text() == "bad"
    w.delete_chat(ids[0])
    done(w)
    assert w.sidebar.ids() == [ids[1]]


def test_damaged_body_is_marked_after_open(env):  # noqa: F811
    ids = make(env, "one", "two")
    good = txt(env, ids[0]).read_bytes()
    txt(env, ids[0]).write_bytes(good + b"=== bad ===\n")
    w = env.open()
    w.open_chat(ids[0])
    done(w)
    assert "Cannot be read" in w.sidebar.detail(ids[0])
    txt(env, ids[0]).write_bytes(good)
    w.open_chat(ids[1])
    w.open_chat(ids[0])
    done(w)
    assert "Cannot be read" not in w.sidebar.detail(ids[0])


# --- close

def test_list_commands_are_refused_during_close(env, answers):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open()
    w._closing = True
    assert not w.open_chat(ids[0])
    w.delete_chat(ids[0])
    w.rename_chat(ids[0])
    assert answers["calls"] == []
    assert "closes" in w.notices.text("list")


def test_close_waits_for_a_delete(env, answers):  # noqa: F811
    ids = make(env, "one")
    w = env.open()
    w.delete_chat(ids[0])
    w.close()
    wait(lambda: w._ended)
    assert not txt(env, ids[0]).exists()


def test_500_chats(env):  # noqa: F811
    store = ConversationStore(env.root)
    for i in range(500):
        store.create(title=f"chat {i}", provider="anthropic", model=SONNET, effort="high")
    w = env.open(wait_ms=30_000)
    assert len(w.sidebar.ids()) == 500
    w.sidebar.filter.setText("chat 499")
    assert len(w.sidebar.ids()) == 1


def test_a_list_read_does_not_delay_the_close(env, monkeypatch):  # noqa: F811
    w = env.open()
    gate, started, real = threading.Event(), threading.Event(), main_window.scan_chats
    env.gates.append(gate)

    def slow(*args):
        started.set()
        gate.wait(5)
        return real(*args)
    monkeypatch.setattr(main_window, "scan_chats", slow)
    w.refresh_chats()
    w.refresh_chats()  # one more read waits: it must not start after the close
    assert started.wait(5)
    assert w.jobs.busy() and not w.jobs.must_wait()
    monkeypatch.setattr(w.jobs, "close", lambda: None)
    assert w.close()
    gate.set()
    wait(lambda: not w.jobs.busy())
    assert w.notices.text("close") == ""
