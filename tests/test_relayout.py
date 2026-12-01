"""Offline tests of a new width in slices. They use counts and geometry, not time."""
import pytest
from PySide6.QtCore import QEvent, QObject, QPoint
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QTextBrowser

from app.ui import chat_tab, theme
from app.ui.chat_tab import MessageCard
from tests.test_chat_load import finish, make, manual, settle  # noqa: F401
from tests.test_font_size import default_font, many, open_two, top_text  # noqa: F401
from tests.test_main_window import env, qapp, send, wait  # noqa: F401
from tests.test_tabs import done, ended, gate, held, last, still  # noqa: F401

CASES = ["sidebar", "font", "split"]


@pytest.fixture
def slow(monkeypatch):
    """The test makes each step of the layout. Each step gives one message its width."""
    monkeypatch.setattr(chat_tab, "FLOW_SLICE_S", 0)

    def stop():
        monkeypatch.setattr(chat_tab, "FLOW_MS", 10_000_000)
        monkeypatch.setattr(chat_tab, "LOAD_MS", 10_000_000)
    return stop


def drag(w, pixels):
    a, b = w.body.sizes()
    w.body.setSizes([a + pixels, b - pixels])


def quiet(tab):
    def idle():
        return not (tab.font_pending() or tab.flow_pending() or tab._holding
                    or tab._body.flowing)
    bar = tab.feed.verticalScrollBar()
    for _ in range(10):
        wait(idle, 20_000)
        wait(still(bar))
        if idle():  # a late resize can start the work again during the wait
            return bar
    raise AssertionError("The layout does not become idle.")


def steps(tab):
    count = 0
    while tab._body.flowing:
        tab._flow_step()
        count += 1
        assert count < 500
    return count


def geometry(tab):
    """Return each size that the owner can see."""
    body = tab.feed.widget()
    out = [body.size().toTuple()]
    for item in tab._items:
        out.append(item.geometry().getRect())
        assert item.minimumSize().toTuple() == (0, 0) and item.maximumWidth() > 10_000
        for view in item.findChildren(QTextBrowser):
            if view.isVisibleTo(body):
                assert view.height() >= view.document().size().height()
                out.append((view.size().toTuple(), view.mapTo(body, QPoint()).toTuple(),
                            view.document().size().toTuple()))
    return out


def direct(w, tab):
    """Give a new width to all messages at once, and back. Return the geometry."""
    tab.feed.rewidth.disconnect(tab._freeze)
    for pixels in (30, -30):
        drag(w, pixels)
        QTest.qWait(50)
    assert not tab.flow_pending()
    wait(still(tab.feed.verticalScrollBar()))
    tab.feed.rewidth.connect(tab._freeze)
    return geometry(tab)


def change(w, case):
    if case == "split":
        w.split_button.click()
    elif case == "font":
        w.show_font(16)
    else:
        drag(w, 100)


def view_is_exact(tab):
    """Each message in view has the width of the feed."""
    room = tab.feed.viewport().width() - 2 * theme.PAD
    seen = [c for c in tab._cards if tab._in_view(c)]
    return bool(seen) and all(c.width() == room for c in seen)


class Eye(QObject):
    """At each paint of the feed, record if the messages in view have the new width."""

    def __init__(self, tab):
        super().__init__(tab)
        self.tab, self.good = tab, []
        tab.feed.viewport().installEventFilter(self)

    def eventFilter(self, _object, event):
        if event.type() == QEvent.Type.Paint:
            self.good.append(view_is_exact(self.tab))
        return False


def both(w):
    """Show two long chats in Split View."""
    w.split_button.click()
    tabs = [t for t in w._tabs if t.isVisible()]
    assert len(tabs) == 2
    for tab in tabs:
        quiet(tab)
    return tabs


# --- result

@pytest.mark.parametrize("case", CASES)
def test_the_result_equals_a_direct_layout(env, case):  # noqa: F811
    w, shown, hidden = open_two(env, 12)
    w.resize(2000, 700)
    quiet(shown)
    if case != "split":
        both(w)
    frozen = []
    for tab in (shown, hidden):
        tab.feed.rewidth.connect(lambda t=tab: frozen.append(t) if t.flow_pending() else None)
    change(w, case)
    for tab in (shown, hidden):
        quiet(tab)
    assert set(frozen) == {shown, hidden}
    for tab in (shown, hidden):
        assert geometry(tab) == direct(w, tab)


def test_split_off_gives_the_wide_layout_in_each_tab(env):  # noqa: F811
    w, shown, hidden = open_two(env, 12)
    w.resize(2000, 700)
    both(w)
    w.split_button.click()
    for tab in (shown, hidden):
        w._activate(tab)
        quiet(tab)
        assert view_is_exact(tab) and geometry(tab) == direct(w, tab)


# --- slices

def test_only_the_view_gets_the_width_at_once(env, slow):  # noqa: F811
    w, tab, _ = open_two(env, 15)
    slow()
    drag(w, 100)
    QTest.qWait(20)
    left = tab.flow_pending()
    assert left > 15 and view_is_exact(tab)
    while tab._body.flowing:
        tab._flow_step()
        assert view_is_exact(tab)
        assert left - tab.flow_pending() == 1 or not left
        left = tab.flow_pending()
    assert geometry(tab) == direct(w, tab)


def test_the_width_returns_before_the_end(env, slow):  # noqa: F811
    w, tab, _ = open_two(env, 15)
    bar = quiet(tab)
    bar.setValue(bar.maximum() // 2)
    before, value = geometry(tab), bar.value()
    slow()
    drag(w, 100)
    for _ in range(4):
        tab._flow_step()
    assert tab.flow_pending()
    drag(w, -100)
    QTest.qWait(20)
    assert tab.flow_pending() and view_is_exact(tab)
    steps(tab)
    wait(still(bar))
    assert geometry(tab) == before and abs(bar.value() - value) <= 1


@pytest.mark.parametrize("second", CASES)
def test_a_second_change_during_the_work(env, slow, second):  # noqa: F811
    w, tab, hidden = open_two(env, 15)
    w.resize(2000, 700)
    quiet(tab)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(chat_tab, "FLOW_MS", 10_000_000)
        drag(w, 60)
        tab._flow_step()
        assert tab.flow_pending()
    change(w, second)
    for shown in (t for t in w._tabs if t.isVisible()):
        quiet(shown)
        assert view_is_exact(shown) and geometry(shown) == direct(w, shown)


def test_many_fast_changes_end_with_the_last_one(env):  # noqa: F811
    w, tab, _ = open_two(env, 15)
    for pixels in (20, 30, -40, 60, -10, -30, 50):
        drag(w, pixels)
        QTest.qWait(1)
    quiet(tab)
    assert geometry(tab) == direct(w, tab)


# --- place

@pytest.mark.parametrize("pixels", [120, -60])
@pytest.mark.parametrize("part", [0.0, 0.4, 1.0])
def test_the_place_stays_and_no_paint_shows_an_old_width(env, slow, part, pixels):  # noqa: F811
    w, tab, _ = open_two(env, 15)
    w.resize(1600, 700)
    bar = quiet(tab)
    bar.setValue(int(bar.maximum() * part))
    top, anchor, follow = (top_text(tab) if part else None), tab._anchor, tab._follow
    eye = Eye(tab)
    slow()
    drag(w, pixels)
    QTest.qWait(20)
    assert tab.flow_pending()
    while tab._body.flowing:
        tab._flow_step()
        tab.feed.viewport().repaint()
        QTest.qWait(1)
        if part == 0.4:
            assert top_text(tab) == top
    wait(still(bar))
    assert len(eye.good) > 3 and all(eye.good)
    assert tab._follow == follow and tab._anchor == anchor
    if part == 1.0:
        assert bar.value() == bar.maximum() > 0
    elif part:
        assert top_text(tab) == top
    else:
        assert bar.value() == 0


def test_split_keeps_the_place_in_each_pane(env):  # noqa: F811
    w, shown, hidden = open_two(env, 15)
    w.resize(2000, 700)
    places = {}
    for tab in (hidden, shown):
        w._activate(tab)
        bar = quiet(tab)
        bar.setValue(bar.maximum() // 3)
        places[tab] = top_text(tab), tab._anchor
    for _ in range(4):
        w.split_button.click()
        for tab in (t for t in w._tabs if t.isVisible()):
            quiet(tab)
            assert (top_text(tab), tab._anchor) == places[tab]


@pytest.mark.parametrize("part", [0.0, 0.5])
def test_the_owner_scrolls_during_the_work(env, slow, part):  # noqa: F811
    w, tab, _ = open_two(env, 15)
    slow()
    drag(w, 100)
    bar = tab.feed.verticalScrollBar()
    bar.setValue(int(bar.maximum() * part))
    QTest.qWait(20)
    assert tab.flow_pending() and view_is_exact(tab) and not tab._follow
    top = top_text(tab) if part else None
    steps(tab)
    wait(still(bar))
    assert view_is_exact(tab) and (top_text(tab) == top if part else bar.value() == 0)


def test_a_selection_stays(env):  # noqa: F811
    w, tab, _ = open_two(env, 15)
    replies = [c for c in tab._cards if c.role == "assistant"]
    views = [c.view.blocks[0] for c in (replies[0], replies[-1])]  # out of view, in view
    for view in views:
        view.selectAll()
    texts = [v.textCursor().selectedText() for v in views]
    drag(w, 100)
    assert replies[0] in tab._frozen
    quiet(tab)
    assert all(texts) and [v.textCursor().selectedText() for v in views] == texts


# --- other work at the same time

@pytest.mark.parametrize("case", CASES)
def test_streams_in_both_panes(env, gate, case):  # noqa: F811
    many(env, "one", 12)
    many(env, "two", 12)
    w = env.open(**{name: held(gate, "# One\n\n" + "word " * 50, "two " * 200)
                    for name in ("a", "b")})
    w.resize(2000, 700)
    for conv in w.sidebar.ids():
        w.open_chat(conv)
        done(w)
    tabs = list(w._tabs)
    for name, tab in zip(("a", "b"), tabs):
        w._activate(tab)
        wait(lambda t=tab: not t._adding and not t._older, 20_000)
        send(w, name)
        wait(lambda t=tab: "word" in t._cards[-1].source_text())
        quiet(tab)
    if case != "split":
        both(w)
    frozen = []
    for tab in tabs:
        tab.feed.rewidth.connect(
            lambda t=tab: frozen.append((t, t._reply in t._frozen)) if t._frozen else None)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(chat_tab, "FLOW_MS", 10_000_000)  # the layout waits for the stream
        change(w, case)
        QTest.qWait(20)
        gate.set()
        ended(w, *tabs)
    assert {t for t, _ in frozen} == set(tabs) and not any(reply for _, reply in frozen)
    for tab in tabs:
        tab._flow_timer.start(0)
        wait(lambda t=tab: t._cards[-1].is_rendered())
        bar = quiet(tab)
        assert tab._cards[-1].source_text() == last(w, tab).text
        assert tab._follow and bar.value() == bar.maximum()
        assert geometry(tab) == direct(w, tab)


def test_a_tab_switch_during_the_work(env, slow):  # noqa: F811
    w, tab, other = open_two(env, 15)
    bar = quiet(tab)
    bar.setValue(bar.maximum() // 2)
    top = top_text(tab)
    slow()
    drag(w, 100)
    tab._flow_step()
    left = tab.flow_pending()
    w._activate(other)
    QTest.qWait(20)
    tab._flow_step()  # no work while it is hidden
    assert left and tab.flow_pending() == left
    tab._flow_timer.stop()
    w._activate(tab)
    assert tab._flow_timer.isActive()
    steps(tab)
    wait(still(bar))
    assert top_text(tab) == top and geometry(tab) == direct(w, tab)


def test_a_tab_closes_during_the_work(env, slow):  # noqa: F811
    w, tab, other = open_two(env, 15)
    slow()
    drag(w, 100)
    assert tab.flow_pending() and tab._flow_timer.isActive()
    w.close_tab(tab)
    assert not tab._flow_timer.isActive()
    done(w)
    assert tab not in w._tabs and w.tab is other


def test_a_width_change_during_the_load(env, manual):  # noqa: F811
    make(env, 14)
    w = env.open()
    w.resize(1200, 700)
    tab = w.tab
    settle(tab)
    while len(tab._items) < 14:
        tab._load_step()
        settle(tab)
    drag(w, 100)
    assert tab.flow_pending()
    finish(tab)
    tab._load_step()
    steps(tab)
    QTest.qWait(20)  # the last layout events
    wait(still(tab.feed.verticalScrollBar()))
    assert not tab._adding and geometry(tab) == direct(w, tab)


def test_a_message_that_still_renders_is_not_frozen(env, slow):  # noqa: F811
    w, tab, _ = open_two(env, 10)
    card = MessageCard("assistant")
    card.append_text("text " * 50)
    tab._cards.insert(0, card)
    tab._items.insert(0, card)
    tab._feed_box.insertWidget(0, card)
    card.show()
    QTest.qWait(20)
    slow()
    drag(w, 100)
    assert tab.flow_pending() and card not in tab._frozen and not tab._in_view(card)


def test_a_drawer_that_opens_during_the_work_has_its_full_height(env, slow):  # noqa: F811
    w, tab, _ = open_two(env, 15)
    slow()
    drag(w, 100)
    card = next(c for c in tab._cards if c in tab._frozen and c.role == "assistant")
    card.drawer_button.setChecked(True)
    steps(tab)
    QTest.qWait(20)
    assert not card.drawer.isHidden() and geometry(tab) == direct(w, tab)
