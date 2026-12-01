"""Offline tests of the tabs and Split View. Fake streams replace the provider."""
import threading
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton, QTabBar

from app.core.providers.local_models import DiscoveryResult, LocalModel
from app.core.storage import ConversationStore, Turn
from app.ui import panes, sidebar, theme
from tests.test_main_window import REGISTRY, SONNET, env, qapp, send, wait  # noqa: F401
from tests.test_sidebar import make, txt
from tests.test_workers import Blocking, Stubborn, finishing, reply


@pytest.fixture
def confirm(monkeypatch):
    state = SimpleNamespace(yes=True, calls=[])

    def ask(_parent, title, running):
        state.calls.append((title, running))
        return state.yes
    monkeypatch.setattr(panes, "confirm_close", ask)
    return state


def fail(*_, **__):
    raise OSError("disk is full")


def done(w):
    wait(lambda: not w.jobs.busy())


def start(w, *texts):
    """Start each text in its own tab. Wait until each tab shows its first output."""
    tabs = []
    for text in texts:
        w.new_chat()
        send(w, text)
        tabs.append(w.tab)
    for tab in tabs:
        wait(lambda t=tab: t._cards[-1].source_text())
    done(w)
    return tabs


def ended(w, *tabs):
    wait(lambda: not any(t.running for t in tabs) and not w.jobs.busy())


def bar_text(w, tab):
    pane = w.panes[w._side(tab)]
    return pane.tabText(pane.indexOf(tab))


def click_tab(w, tab, close=False):
    pane = w.panes[w._side(tab)]
    bar, index = pane.tabBar(), pane.indexOf(tab)
    if close:
        button = bar.tabButton(index, QTabBar.ButtonPosition.RightSide)
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    else:
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(index).center())


def last(w, tab):
    return w.store.read(tab.conv_id).turns[-1]


def held(gate, first="one ", second="two"):
    def stream(turns, *, on_delta, **_):
        on_delta("text", first)
        gate.wait(20)
        on_delta("text", second)
        return reply(first + second)
    return stream


@pytest.fixture
def gate(env):  # noqa: F811
    event = threading.Event()
    env.gates.append(event)
    return event


# --- tabs

def test_new_chat_opens_a_tab_and_uses_an_untouched_one_again(env):  # noqa: F811
    w = env.open()
    first = w.tab
    w.new_button.click()
    assert w._tabs == [first]
    first.composer.edit.setPlainText("draft")
    w.new_button.click()
    assert len(w._tabs) == 2 and w.tab is not first
    assert first.composer.text() == "draft"


def test_a_chat_has_one_tab_only(env):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open()
    for conv in (ids[0], ids[1], ids[0]):
        w.open_chat(conv)
    done(w)
    assert [t.conv_id for t in w._tabs] == [ids[1], ids[0]]
    assert w.tab.conv_id == ids[0] == w.sidebar.selected()


def test_a_click_on_a_tab_marks_its_chat_in_the_sidebar(env):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open()
    first = w.tab
    w.open_chat(ids[0])
    done(w)
    click_tab(w, first)
    assert w.tab is first and w.sidebar.selected() == ids[1]


def test_rename_changes_the_tab_title(env, monkeypatch):  # noqa: F811
    ids = make(env, "one")
    w = env.open()
    assert bar_text(w, w.tab) == "one"
    monkeypatch.setattr(sidebar, "ask_title", lambda *_: "R & D <b>")
    w.rename_chat(ids[0])
    done(w)
    assert bar_text(w, w.tab) == "R && D <b>"
    assert "<b>" not in w.panes[0].tabToolTip(0)


def test_rename_of_a_running_background_chat_is_refused(env, monkeypatch):  # noqa: F811
    asked = []
    monkeypatch.setattr(sidebar, "ask_title", lambda *a: asked.append(a))
    w = env.open(a=Blocking("A"))
    a, = start(w, "a")
    w.new_chat()
    w.rename_chat(a.conv_id)
    assert "not renamed" in w.notices.text("list") and asked == []


# --- several replies

def test_three_chats_at_the_same_time(env):  # noqa: F811
    barrier = threading.Barrier(3)
    scripts = {t: Blocking(t.upper() * 3, barrier=barrier) for t in "abc"}
    w = env.open(**scripts)
    a, b, c = start(w, "a", "b", "c")
    assert w.badge.text() == "●  3 running"
    assert all(bar_text(w, t).startswith("●") for t in (a, b, c))
    for tab in (a, b, c, a):
        w._activate(tab)
    assert [t._cards[-1].source_text() for t in (a, b, c)] == ["AAA", "BBB", "CCC"]
    w._activate(b)
    QTest.mouseClick(b.composer.stop_button, Qt.MouseButton.LeftButton)
    ended(w, b)
    assert a.running and c.running and w.tab is b
    assert bar_text(w, b) == "b" and bar_text(w, a) == "●  a"
    wait(lambda: w.badge.text() == "●  2 running")
    scripts["c"].release.set()
    ended(w, c)
    assert (b._cards[-1].state, c._cards[-1].state) == ("partial", "complete")
    a.stop()
    ended(w, a)
    assert w.badge.text() == ""
    for tab, text in ((a, "AAA"), (b, "BBB"), (c, "CCC")):
        assert [t.text for t in w.store.read(tab.conv_id).turns][1:] == [text]


def test_text_for_a_background_tab_arrives(env, gate):  # noqa: F811
    w = env.open(a=held(gate))
    a, = start(w, "a")
    w.new_chat()
    gate.set()
    ended(w, a)
    assert a._cards[-1].source_text() == "one two"
    assert w.tab.untouched()


# --- close of a tab

def test_close_of_a_tab_without_a_reply_asks_nothing(env, confirm):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open()
    w.open_chat(ids[0])
    done(w)
    click_tab(w, w.tab, close=True)
    done(w)
    assert [t.conv_id for t in w._tabs] == [ids[1]] and confirm.calls == []
    assert txt(env, ids[0]).exists()


def test_close_of_the_last_tab_opens_a_new_chat(env):  # noqa: F811
    make(env, "one")
    w = env.open()
    w.close_tab(w.tab)
    assert len(w._tabs) == 1 and w.tab.untouched()
    done(w)


def test_cancelled_close_keeps_the_tab_and_its_reply(env, confirm):  # noqa: F811
    confirm.yes = False
    w = env.open(a=Blocking("A"))
    a, = start(w, "a")
    click_tab(w, a, close=True)
    assert confirm.calls == [("a", True)]
    assert a in w._tabs and a.running and a.composer.stop_button.isEnabled()


def test_close_stops_only_that_reply_and_saves_the_partial(env, confirm):  # noqa: F811
    w = env.open(a=Blocking("A"), b=Blocking("B"))
    a, b = start(w, "a", "b")
    conv = a.conv_id
    click_tab(w, a, close=True)
    wait(lambda: a not in w._tabs and not w.jobs.busy())
    assert b.running and w.tab is b
    turn = w.store.read(conv).turns[-1]
    assert turn.partial and turn.text == "A"
    w.open_chat(conv)
    done(w)
    assert w.tab._cards[-1].source_text() == "A"


def test_a_running_tab_stays_until_a_slow_reply_stops(env, confirm):  # noqa: F811
    stuck = Stubborn("late")
    w = env.open(a=stuck)
    send(w, "a")
    tab, conv = w.tab, w.tab.conv_id
    assert stuck.started.wait(5)
    w.close_tab(tab)
    w.close_tab(tab)
    assert len(confirm.calls) == 1 and tab in w._tabs
    assert tab.composer.stop_button.text() == "Stopping..."
    stuck.release.set()
    wait(lambda: tab not in w._tabs and not w.jobs.busy())
    assert w.store.read(conv).turns[-1].text == "late"


def test_a_reply_that_ends_during_the_dialog(env, monkeypatch):  # noqa: F811
    script = Blocking("A")
    w = env.open(a=script)
    a, = start(w, "a")

    def ask(*_):
        script.release.set()
        wait(lambda: not a.running)
        return True
    monkeypatch.setattr(panes, "confirm_close", ask)
    w.close_tab(a)
    assert a not in w._tabs and w._stopping == set()
    done(w)


@pytest.mark.parametrize("stage", ["assistant", "ledger"])
def test_failed_save_at_the_close_of_a_tab_is_shown(env, confirm, monkeypatch,  # noqa: F811
                                                    stage):
    w = env.open(a=Blocking("A"))
    a, = start(w, "a")
    if stage == "assistant":
        monkeypatch.setattr(w.store, "append_turns", fail)
    else:
        monkeypatch.setattr(w.ledger, "append", fail)
    w.close_tab(a)
    wait(lambda: w.notices.text("close-tab") and not w.jobs.busy())
    if stage == "ledger":
        assert a not in w._tabs and "disk is full" in w.notices.text("close-tab")
        return
    assert a in w._tabs and a._cards[-1].source_text() == "A"
    assert bar_text(w, a).startswith("⚠")
    w.close_tab(a)  # the owner can close it after a second question
    assert confirm.calls == [("a", True), ("a", False)] and a not in w._tabs


def test_failed_save_during_the_dialog_keeps_the_tab(env, monkeypatch):  # noqa: F811
    script = Blocking("A")
    w = env.open(a=script)
    a, = start(w, "a")

    def ask(*_):
        monkeypatch.setattr(w.store, "append_turns", fail)
        script.release.set()
        wait(lambda: not a.running)
        return True
    monkeypatch.setattr(panes, "confirm_close", ask)
    w.close_tab(a)
    assert a in w._tabs and a.unsaved


def test_drafts_of_closed_tabs_come_back(env):  # noqa: F811
    ids = make(env, "one")
    w = env.open()
    w.tab.composer.edit.setPlainText("saved chat")
    for text in ("first", "second"):
        w.new_chat()
        w.tab.composer.edit.setPlainText(text)
    for tab in list(w._tabs):
        w.close_tab(tab)
    done(w)
    assert "Unsent" in w.sidebar.detail(ids[0]) and "unsent" in w.new_button.text()
    texts = []
    for _ in range(2):
        w.new_chat()
        texts.append(w.tab.composer.text())
    assert sorted(texts) == ["first", "second"]
    w.open_chat(ids[0])
    assert w.tab.composer.text() == "saved chat"
    done(w)


def test_failed_settings_save_of_a_closed_tab_is_shown(env, monkeypatch):  # noqa: F811
    make(env, "one")
    w = env.open()
    monkeypatch.setattr(w.store, "update_settings", fail)
    w.tab.prompt.setPlainText("new")
    w.close_tab(w.tab)
    w.close()
    wait(lambda: "Close the window again" in w.notices.text("close"))
    assert w.isVisible() and "disk is full" in w.notices.text("chats")


@pytest.mark.parametrize("running", [True, False])
def test_confirm_dialog_defaults_to_cancel(env, running):  # noqa: F811
    seen = []

    def press(name):
        def act():
            box = QApplication.activeModalWidget()
            assert isinstance(box, QMessageBox)
            seen.append((box.textFormat(), box.defaultButton().text(), box.text()))
            if name:
                next(b for b in box.findChildren(QPushButton) if b.text() == name).click()
            else:
                QTest.keyClick(box, Qt.Key.Key_Escape)
        QTimer.singleShot(0, act)
        return panes.confirm_close(None, "<b>t</b>", running)
    assert press("Stop and close" if running else "Close without a save")
    assert not press("")
    assert seen[0][0] == Qt.TextFormat.PlainText and "Cancel" in seen[0][1]
    assert "<b>t</b>" in seen[0][2]


# --- delete

def test_delete_of_a_background_chat(env, monkeypatch):  # noqa: F811
    asked = []
    monkeypatch.setattr(sidebar, "confirm_delete", lambda *a: asked.append(a[1:]) or True)
    ids = make(env, "one", "two")
    w = env.open(a=Blocking("A"))
    two = w.tab
    two.composer.edit.setPlainText("unsent")
    w.open_chat(ids[0])
    done(w)
    two.prompt.setPlainText("pending")
    send(w, "a")
    one = w.tab
    wait(lambda: one._cards[-1].source_text() == "A")
    w.delete_chat(ids[1])
    done(w)
    assert asked == [("two", True)]
    assert w._tabs == [one] and w.tab is one and one.running
    assert not list((env.root / "conversations").glob(f"{ids[1]}*"))
    assert w._drafts == {}
    w.new_chat()
    w.delete_chat(ids[0])
    assert "not deleted" in w.notices.text("list") and one.running


# --- Split View

def test_split_shows_the_last_used_chat_and_marks_the_active_side(env):  # noqa: F811
    ids = make(env, "one", "two", "three")
    w = env.open()
    w.open_chat(ids[1])
    w.open_chat(ids[0])
    done(w)
    w.split_button.click()
    assert w.split_button.text() == "Split View: on"
    assert w.tab.conv_id == ids[0]
    assert w.panes[1].currentWidget().conv_id == ids[1]
    assert not w.panes[0].mark.isHidden() and w.panes[1].mark.isHidden()
    w._other_side()
    assert w.tab.conv_id == ids[1] == w.sidebar.selected()
    assert w.panes[0].mark.isHidden() and w.panes[1].mark.text() == panes.ACTIVE
    w.open_chat(ids[2])  # it is open on the left side
    assert w._active == 0 and w.tab.conv_id == ids[2] and len(w._tabs) == 3
    w.split_button.click()
    assert w.panes[1].count() == 0 and w.panes[1].isHidden()
    assert w.panes[0].tabs() == w._tabs and w.tab.conv_id == ids[2]


def test_split_with_one_tab_opens_a_new_chat_beside_it(env):  # noqa: F811
    ids = make(env, "one")
    w = env.open()
    w.split_button.click()
    assert w.tab.conv_id == ids[0] and w.panes[1].currentWidget().untouched()


def test_focus_and_click_select_the_side(env):  # noqa: F811
    ids = make(env, "one", "two", "three")
    w = env.open()
    w.open_chat(ids[0])
    done(w)
    w.split_button.click()
    right = w.panes[1].currentWidget()
    right.composer.edit.setFocus()
    wait(lambda: w.tab is right)
    w.open_chat(ids[1])
    done(w)
    assert w._side(w.tab) == 1
    click_tab(w, w.panes[0].currentWidget())
    assert w._active == 0 and w.tab.isAncestorOf(QApplication.focusWidget())


def test_send_by_button_keeps_the_active_side(env):  # noqa: F811
    ids = make(env, "one", "two")
    w = env.open(a=Blocking("A"))
    w.open_chat(ids[0])
    done(w)
    w.split_button.click()
    for tab in (w.panes[1].currentWidget(), w.panes[0].currentWidget()):
        w._activate(tab)
        tab.composer.edit.setPlainText("a")
        tab.composer.send_button.setFocus()
        tab.composer.send_button.click()  # the button goes off, so Qt moves the focus
        assert w.tab is tab and tab.isAncestorOf(QApplication.focusWidget())


def long_chat(env, title):  # noqa: F811
    store = ConversationStore(env.root)
    conv = store.create(title=title, provider="anthropic", model=SONNET, effort="high").id
    text = "\n\n".join(f"Paragraph {i}. " + "Some words that wrap in a narrow view. " * 8
                       for i in range(60))
    store.append_turns(conv, [Turn("user", "q"), Turn("assistant", text, model=SONNET)])


def still(bar):
    """Return a condition: the scroll bar has the same state in ten checks."""
    seen = []

    def check():
        seen.append((bar.value(), bar.maximum()))
        return len(seen) > 10 and len(set(seen[-10:])) == 1
    return check


def test_split_keeps_stream_draft_and_scroll(env, gate):  # noqa: F811
    long_chat(env, "long")
    w = env.open(a=held(gate))
    w.resize(2000, 700)  # the offscreen font is wide, and Split View must not widen the window
    view, bar = w.tab, w.tab.feed.verticalScrollBar()
    wait(lambda: all(c.view.is_settled for c in view._cards))
    wait(still(bar))
    bar.setValue(bar.maximum() // 2)
    place, height, anchor = bar.value(), bar.maximum(), view._anchor
    assert anchor is not None and anchor[1] > 0
    view.composer.edit.setPlainText("draft text")
    a, = start(w, "a")
    a.composer.edit.setPlainText("next")
    for _ in range(3):
        w.split_button.click()
        assert w.panes[1].currentWidget() is view
        wait(lambda: bar.maximum() > height)
        wait(still(bar))
        assert view._anchor == anchor and not view._follow
        assert bar.value() == view._anchor_value()  # the same text is at the top
        assert bar.value() > place  # the narrow text is longer
        w.split_button.click()
        w._activate(view)
        wait(lambda: bar.maximum() == height)
        wait(still(bar))
        assert bar.value() == place
        w._activate(a)
    assert view.composer.text() == "draft text" and a.composer.text() == "next"
    assert a.running and a._cards[-1].source_text() == "one "
    w.split_button.click()
    gate.set()
    ended(w, a)
    assert a._cards[-1].source_text() == "one two" == last(w, a).text


def test_both_sides_stream_and_stop_separately(env):  # noqa: F811
    w = env.open(a=Blocking("A"), b=Blocking("B"))
    a, b = start(w, "a", "b")
    w.split_button.click()
    assert (w._side(a), w._side(b)) == (1, 0)
    QTest.mouseClick(a.composer.stop_button, Qt.MouseButton.LeftButton)
    ended(w, a)
    assert b.running and last(w, a).text == "A"
    w.split_button.click()
    assert b.running and b._cards[-1].source_text() == "B"


def test_close_of_the_last_tab_of_a_side_ends_split(env, confirm):  # noqa: F811
    w = env.open(a=Blocking("A"), b=Blocking("B"))
    a, b = start(w, "a", "b")
    w.split_button.click()
    w.close_tab(a)
    wait(lambda: not w.is_split and not w.jobs.busy())
    assert w.tab is b and not w.split_button.isChecked()
    w.split_button.click()
    w.close_tab(b)  # the left side becomes empty
    wait(lambda: not w.is_split and not w.jobs.busy())
    assert w.panes[0].tabs() == w._tabs and w.tab.untouched()


def test_move_by_menu(env):  # noqa: F811
    ids = make(env, "one", "two", "three")
    w = env.open()
    three = w.tab
    assert not w.can_move(three)
    w.open_chat(ids[1])
    two = w.tab
    w.open_chat(ids[0])
    done(w)
    menu = w.make_tab_menu(three)
    assert menu.actions()[0].text() == "Open in Split View"
    menu.actions()[0].trigger()
    assert w.is_split and w.tab is three and w._side(three) == 1
    assert not w.can_move(three)
    w.make_tab_menu(two).actions()[0].trigger()
    assert w.panes[1].tabs() == [three, two] and w.tab is two
    w.make_tab_menu(two).actions()[0].trigger()
    assert w._side(two) == 0


# --- window

def test_sidebar_width_changes(env):  # noqa: F811
    w = env.open()
    w.resize(1100, 700)
    total = sum(w.body.sizes())
    assert w.sidebar.width() == theme.SIDEBAR_WIDTH
    for wanted, width in ((300, 300), (1, theme.SIDEBAR_MIN_WIDTH),
                          (total, theme.SIDEBAR_MAX_WIDTH)):
        w.body.moveSplitter(wanted, 1)
        assert w.sidebar.width() == width
    assert not (env.root / "settings.json").exists()


@pytest.mark.parametrize("split", [False, True])
def test_window_close_saves_every_running_reply(env, split):  # noqa: F811
    w = env.open(a=Blocking("A"), b=Blocking("B"), c=Blocking("C"))
    tabs = start(w, "a", "b", "c")
    w.split_button.setChecked(split)
    w.close()
    wait(lambda: w._ended)
    for tab, text in zip(tabs, "ABC"):
        assert last(w, tab).partial and last(w, tab).text == text


def test_window_close_during_a_tab_close(env, confirm):  # noqa: F811
    stuck = Stubborn("late")
    w = env.open(a=stuck)
    send(w, "a")
    tab = w.tab
    assert stuck.started.wait(5)
    w.close_tab(tab)
    assert not w.close()
    assert not w.open_chat("2026-01-01_0000_abcd")
    stuck.release.set()
    wait(lambda: w._ended)
    assert last(w, tab).text == "late"


@pytest.mark.parametrize("good", [True, False])
def test_window_close_saves_the_settings_of_a_background_tab(env, monkeypatch,  # noqa: F811
                                                             good):
    ids = make(env, "one", "two")
    w = env.open()
    two = w.tab
    w.open_chat(ids[0])
    done(w)
    if not good:
        monkeypatch.setattr(w.store, "update_settings", fail)
    two.prompt.setPlainText("background")
    w.close()
    if good:
        wait(lambda: w._ended)
        assert w.store.read(ids[1]).header.system_prompt == "background"
    else:
        wait(lambda: "Close the window again" in w.notices.text("close"))
        assert "two" in w.notices.text("close") and w.isVisible()


def test_local_refresh_reaches_each_tab(env):  # noqa: F811
    endpoint = REGISTRY.local_endpoints[0]
    result = DiscoveryResult((LocalModel(endpoint.name, endpoint.base_url, endpoint.api_key,
                                         "qwen-test"),), {})
    w = env.open(options={"discover": lambda _e: result})
    tabs = []
    for _ in range(3):
        w.new_chat()
        w.tab.provider.setCurrentIndex(w.tab.provider.findData("local"))
        tabs.append(w.tab)
    assert len(set(tabs)) == 3
    w.split_button.click()
    w.refresh_button.click()
    wait(lambda: not w.refresh.running())
    for tab in tabs:
        assert any("qwen-test" in tab.model.itemText(i) for i in range(tab.model.count()))
