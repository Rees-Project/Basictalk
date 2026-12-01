"""Offline tests of a long chat that opens in slices. They use counts and order, not time."""
import pytest
from PySide6.QtCore import QEvent, QObject, QPoint
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel

from app.core.storage import ConversationStore, Turn
from app.ui import chat_tab, sidebar, theme
from app.ui.chat_tab import LOAD_FIRST, _Note
from tests.test_main_window import SONNET, env, idle, qapp, send, wait  # noqa: F401
from tests.test_tabs import done, gate, held, still  # noqa: F401

TEXT = "# Title\n\nSome text\n\n```python\nx = 1\n```\n\n" + "A paragraph with words. " * 20


@pytest.fixture(autouse=True)
def size():
    theme.set_font_pt(10)
    yield
    theme.set_font_pt(10)


@pytest.fixture
def manual(monkeypatch):
    """The test makes each load step."""
    monkeypatch.setattr(chat_tab, "LOAD_MS", 10_000_000)


def turns(pairs=8, text=TEXT):
    made = []
    for i in range(pairs):
        made += [Turn("user", f"q{i}", files=(f"file{i}.txt",) if i % 2 else ()),
                 Turn("assistant", f"a{i}\n\n{text}", model=SONNET, thinking=f"t{i}",
                      input_tokens=9, output_tokens=2, cache_read_tokens=1000 + i)]
        if i % 3 == 0:
            made.append(Turn("user", f"lost{i}"))
    return made


def make(env, pairs=8, text=TEXT, title="long"):  # noqa: F811
    store = ConversationStore(env.root)
    conv = store.create(title=title, provider="anthropic", model=SONNET, effort="high").id
    store.append_turns(conv, turns(pairs, text))
    return conv


def want(pairs=8, text=TEXT):
    rows = []
    for turn in turns(pairs, text):
        rows.append((turn.role, turn.text))
        if turn.text.startswith("lost"):
            rows.append(("note", ""))
    return rows


def shown(tab):
    """Return the rows of the layout, from the top to the bottom."""
    box = tab._feed_box
    items = [box.itemAt(i).widget() for i in range(box.count() - 1)]
    assert items == tab._items
    assert [i for i in items if not isinstance(i, _Note)] == tab._cards
    return [("note", "") if isinstance(i, _Note) else (i.role, i.source_text()) for i in items]


def settle(tab):
    wait(lambda: all(c.is_rendered() for c in tab._cards if c is not tab._reply), 20_000)


def loaded(tab):
    wait(lambda: not tab._adding, 20_000)


def finish(tab):
    """Make all load steps."""
    while tab._older:
        tab._load_step()
        settle(tab)


class Watch(QObject):
    """Record the place of a message at each paint of the feed."""

    def __init__(self, tab, widget):
        super().__init__(tab)
        self.view, self.widget, self.places = tab.feed.viewport(), widget, []
        self.view.installEventFilter(self)

    def place(self):
        return self.widget.mapTo(self.view, QPoint()).y()

    def eventFilter(self, _object, event):
        if event.type() == QEvent.Type.Paint:
            self.places.append(self.place())
        return False


# --- order

def test_the_newest_messages_come_first_and_none_is_lost(env, manual):  # noqa: F811
    make(env)
    w = env.open()
    tab, rows = w.tab, want()
    assert len(tab._items) == LOAD_FIRST and shown(tab) == rows[-LOAD_FIRST:]
    before = LOAD_FIRST
    settle(tab)
    while tab._older:
        tab._load_step()
        settle(tab)
        assert len(tab._items) - before in (0, 1)  # one step adds one message at most
        before = len(tab._items)
        assert shown(tab) == rows[-before:]
    assert shown(tab) == rows


def test_names_counts_and_drawers_are_in_the_cards(env):  # noqa: F811
    make(env)
    w = env.open()
    loaded(w.tab)
    assert shown(w.tab) == want()
    cards = {c.source_text().split("\n")[0]: c for c in w.tab._cards}
    for i in range(8):
        assert cards[f"q{i}"].files_label.text() == (f"Attached:  file{i}.txt" if i % 2 else "")
        answer = cards[f"a{i}"]
        assert f"{1000 + i:,} cache read" in answer.usage_label.text()
        assert answer.thinking_text() == f"t{i}" and answer.drawer.isHidden()
        assert answer.state == "complete" and answer.is_rendered()


def test_the_tab_key_follows_the_order_of_the_messages(env):  # noqa: F811
    make(env)
    w = env.open()
    loaded(w.tab)
    buttons = {c.copy_button: i for i, c in enumerate(w.tab._cards)}
    first = widget = w.tab._cards[0].copy_button
    seen = []
    for _ in range(5000):
        if widget in buttons:
            seen.append(buttons[widget])
        widget = widget.nextInFocusChain()
        if widget is first:
            break
    assert seen == list(range(len(buttons)))


def test_two_chats_load_at_the_same_time(env):  # noqa: F811
    for title in ("one", "two"):
        make(env, title=title)
    w = env.open()
    for conv in w.sidebar.ids():
        w.open_chat(conv)
    done(w)
    assert len(w._tabs) == 2
    for tab in w._tabs:
        loaded(tab)
        assert shown(tab) == want()


# --- first view

def test_a_short_chat_shows_at_once(env, manual):  # noqa: F811
    store = ConversationStore(env.root)
    conv = store.create(title="s", provider="anthropic", model=SONNET, effort="high").id
    store.append_turns(conv, [Turn("user", "a"), Turn("assistant", "b")])
    w = env.open()
    assert len(w.tab._cards) == 2 and w.tab.cover.isHidden() and not w.tab._older


def test_the_cover_goes_when_the_view_is_full(env, manual):  # noqa: F811
    make(env)
    w = env.open()
    w.resize(1200, 600)
    tab = w.tab
    assert not tab.cover.isHidden() and tab.cover.text() == "Loading chat..."
    settle(tab)
    wait(lambda: tab.feed.verticalScrollBar().maximum() > 0)
    tab._load_step()
    assert tab.cover.isHidden() and tab._older


def test_the_cover_stays_until_short_messages_are_in_place(env, manual):  # noqa: F811
    make(env, 2, "x")
    w = env.open()
    w.resize(1200, 3000)
    tab = w.tab
    while tab._older:
        assert not tab.cover.isHidden()
        tab._load_step()
        settle(tab)
    tab._load_step()
    assert tab.cover.isHidden() and shown(tab) == want(2, "x")


@pytest.mark.parametrize("place", ["end", "middle", "top"])
def test_the_view_does_not_jump(env, manual, place):  # noqa: F811
    make(env, 14)
    w = env.open()
    w.resize(1200, 700)
    tab, bar = w.tab, w.tab.feed.verticalScrollBar()
    settle(tab)
    while len(tab._items) < 12:
        tab._load_step()
        settle(tab)
    wait(lambda: bar.maximum() > 0)
    wait(still(bar))
    assert bar.value() == bar.maximum() and tab._older
    if place != "end":
        bar.setValue(0 if place == "top" else bar.maximum() // 2)
    eye = Watch(tab, tab._cards[-1] if place == "end" else tab._anchor[0])
    first = eye.place()
    while tab._older:
        tab._load_step()
        eye.view.repaint()
        QTest.qWait(1)
        settle(tab)
    wait(still(bar))
    assert len(eye.places) > 10 and all(abs(y - first) <= 1 for y in eye.places)
    assert (bar.value() == bar.maximum()) == (place == "end") and bar.value() > 0


# --- slices

def test_few_messages_render_in_the_feed_together(env, monkeypatch):  # noqa: F811
    running = []
    step = chat_tab.ChatTab._load_step

    def counted(tab):
        step(tab)
        running.append(sum(not c.is_rendered() for c in tab._cards))
    monkeypatch.setattr(chat_tab.ChatTab, "_load_step", counted)
    make(env, 12)
    w = env.open()
    loaded(w.tab)
    assert shown(w.tab) == want(12) and max(running) <= LOAD_FIRST


def test_a_long_message_goes_to_the_feed_before_its_render_ends(env, manual,  # noqa: F811
                                                                monkeypatch):
    monkeypatch.setattr(chat_tab, "LOAD_SLICE_S", 0)
    make(env, 8, TEXT * 60)
    w = env.open()
    tab = w.tab
    settle(tab)
    for _ in range(200):
        tab._load_step()
        if tab._rendering:
            break
    card = tab._rendering[0]
    assert card in tab._cards and not card.is_rendered()
    settle(tab)
    assert card.is_rendered() and shown(tab) == want(8, TEXT * 60)[-len(tab._items):]


# --- work during the load

def test_a_send_and_a_stream_during_the_load(env, gate, manual):  # noqa: F811
    make(env)
    w = env.open(held(gate))
    tab = w.tab
    users = sum(t.role == "user" for t in turns())
    assert tab._user_count == users and len(tab._items) == LOAD_FIRST
    send(w, "go")
    assert tab.running and tab.cover.isHidden()
    wait(lambda: tab._cards[-1].source_text() == "one ")
    finish(tab)
    gate.set()
    idle(w)
    assert shown(tab) == [*want(), ("user", "go"), ("assistant", "one two")]
    assert tab._user_count == users + 1
    saved = w.store.read(tab.conv_id).turns
    assert [t.text for t in saved] == [*(t.text for t in turns()), "go", "one two"]


def test_a_refused_send_during_the_load_adds_no_message(env, manual):  # noqa: F811
    make(env)
    w = env.open(key=False)
    send(w, "go")
    assert any("No Anthropic API key" in x.text() for x in w.tab.findChildren(QLabel))
    assert len(w.tab._items) == LOAD_FIRST and w.tab.composer.text() == "go"
    finish(w.tab)
    assert shown(w.tab) == want()


def test_a_refused_send_shows_a_saved_message_one_time(env, manual, monkeypatch):  # noqa: F811
    make(env)
    w = env.open()

    def start(request):
        w.store.append_turns(request.conv_id, [Turn("user", request.user_text)])
        raise OSError("disk is full")
    monkeypatch.setattr(w.manager, "start_stream", start)
    send(w, "go")
    finish(w.tab)
    assert shown(w.tab) == [*want(), ("user", "go"), ("note", "")]


def test_close_during_the_load_adds_nothing(env, manual):  # noqa: F811
    make(env)
    w = env.open()
    tab = w.tab
    settle(tab)
    tab._load_step()
    count = len(tab._items)
    w.close_tab(tab)
    assert not tab._load_timer.isActive() and not tab._older and tab._ready is None
    tab._load_step()
    assert len(tab._items) == count
    done(w)
    assert not any(t.conv_id for t in w._tabs)


def test_a_tab_that_closed_before_the_read_gets_no_cards(env):  # noqa: F811
    conv = make(env)
    w = env.open()
    tab = w._make_tab()
    tab.retire()
    tab._loaded(w.store.read(conv), None)
    assert not tab._cards and not tab._older and not tab._load_timer.isActive()
    tab.deleteLater()


def test_delete_during_the_load(env, manual, monkeypatch):  # noqa: F811
    conv = make(env)
    w = env.open()
    settle(w.tab)
    w.tab._load_step()
    monkeypatch.setattr(sidebar, "confirm_delete", lambda *_: True)
    w.delete_chat(conv)
    done(w)
    assert conv not in w.sidebar.ids() and not any(t.conv_id for t in w._tabs)


def test_split_view_during_the_load(env):  # noqa: F811
    make(env, 10)
    w = env.open()
    tab = w.tab
    assert tab._older
    w.new_chat()
    for _ in range(2):
        w.split_button.click()
    w._activate(tab)
    loaded(tab)
    bar = tab.feed.verticalScrollBar()
    wait(still(bar))
    assert shown(tab) == want(10) and tab.cover.isHidden()
    assert tab.isVisible() and bar.value() == bar.maximum() > 0


def test_a_hidden_tab_loads_and_shows_the_end(env):  # noqa: F811
    make(env, 10)
    w = env.open()
    tab = w.tab
    w.new_chat()
    assert not tab.isVisible()
    loaded(tab)
    assert tab.cover.isHidden() and shown(tab) == want(10)
    w._activate(tab)
    bar = tab.feed.verticalScrollBar()
    wait(lambda: bar.maximum() > 0)
    wait(still(bar))
    assert bar.value() == bar.maximum()


def test_a_font_change_during_the_load(env, manual):  # noqa: F811
    make(env)
    w = env.open()
    tab = w.tab
    settle(tab)
    tab._ready = tab._saved_card(tab._older[-1])  # it has the old size and is not in the feed
    w.show_font(16)
    finish(tab)
    wait(lambda: not tab.font_pending())
    assert {i.font_pt for i in tab._items} == {16} and shown(tab) == want()


def test_a_selection_and_copy_stay_correct(env, manual, monkeypatch):  # noqa: F811
    copied = []

    class Board:
        def setText(self, text):
            copied.append(text)
    monkeypatch.setattr(QGuiApplication, "clipboard", staticmethod(Board))
    make(env)
    w = env.open()
    tab = w.tab
    settle(tab)
    block = tab._cards[-1].view.blocks[0]
    block.selectAll()
    text = block.textCursor().selectedText()
    finish(tab)
    assert text and block.textCursor().selectedText() == text
    tab._cards[0].copy_button.click()
    assert copied == ["q0"]
