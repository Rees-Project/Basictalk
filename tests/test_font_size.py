"""Offline tests of the font size setting."""
import json
import threading

import pytest
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QFontMetrics, QTextCursor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QLabel, QMessageBox,
                               QTextBrowser, QToolTip, QWidget)

from app.core import settings as settings_module
from app.core.registry import LocalEndpoint
from app.core.settings import (FONT_SIZE_DEFAULT, FONT_SIZE_MAX, FONT_SIZE_MIN, SettingsError,
                               SettingsReadError, SettingsStore)
from app.core.storage import ConversationStore, Turn
from app.ui import bars, chat_tab, theme
from app.ui.settings_dialog import EndpointDialog, SettingsDialog
from tests.test_main_window import SONNET, env, qapp, send, wait  # noqa: F401
from tests.test_sidebar import make
from tests.test_tabs import done, ended, held, last, long_chat, start, still

EP = LocalEndpoint("Main", "http://localhost:1234/v1", "local")


@pytest.fixture(autouse=True)
def default_font(qapp):  # noqa: F811
    yield
    theme.set_font_pt(FONT_SIZE_DEFAULT)
    bars.apply_app_font()


@pytest.fixture
def gate(env):  # noqa: F811
    event = threading.Event()
    env.gates.append(event)
    return event


@pytest.fixture
def store(tmp_path):
    return SettingsStore(tmp_path)


def fail(*_, **__):
    raise OSError("disk is full")


def read(store):
    return json.loads(store.path.read_text(encoding="utf-8"))


# --- file

@pytest.mark.parametrize("size", [FONT_SIZE_MIN, 13, FONT_SIZE_MAX])
def test_saved_size_comes_back(store, size):
    store.save_font_size(size)
    assert store.load_font_size() == size


@pytest.mark.parametrize("text", [
    None, "", "{", "[]", "{}", "[" * 100000, "1" * 5000, b"\xff",
    *(json.dumps({"font_size": v}) for v in (
        True, None, "12", 12.0, 12.5, 0, -1, FONT_SIZE_MIN - 1, FONT_SIZE_MAX + 1, [], {})),
    '{"font_size": NaN}', '{"font_size": 1e999}'])
def test_bad_or_missing_value_gives_the_default_and_changes_no_file(store, text):
    if text is not None:
        store.path.write_bytes(text if isinstance(text, bytes) else text.encode())
        before = store.path.read_bytes()
    assert store.load_font_size() == FONT_SIZE_DEFAULT
    if text is not None:
        assert store.path.read_bytes() == before


@pytest.mark.parametrize("size", [True, 12.0, "12", None, FONT_SIZE_MIN - 1, FONT_SIZE_MAX + 1])
def test_a_bad_size_is_not_saved(store, size):
    with pytest.raises(SettingsError):
        store.save_font_size(size)
    assert not store.path.exists()


def test_each_save_keeps_the_other_keys(store):
    store.path.write_text('{"other": {"a": ["\u00e9", 1]}}', encoding="utf-8")
    store.save_endpoints([EP])
    store.save_font_size(14)
    assert store.load_endpoints(()) == (EP,)
    store.save_endpoints([])
    assert read(store) == {"other": {"a": ["\u00e9", 1]}, "local_endpoints": [], "font_size": 14}


def test_a_font_save_keeps_a_bad_endpoint_list(store):
    bad = [{"name": "x", "base_url": "http://8.8.8.8/v1", "api_key": "local"}, 5]
    store.path.write_text(json.dumps({"local_endpoints": bad}), encoding="utf-8")
    store.save_font_size(12)
    assert read(store) == {"local_endpoints": bad, "font_size": 12}


def test_an_endpoint_save_keeps_the_size_beside_a_bad_list(store):
    store.path.write_text('{"local_endpoints": 5, "font_size": 12}', encoding="utf-8")
    store.save_endpoints([EP])
    assert store.load_font_size() == 12 and store.load_endpoints(()) == (EP,)


def test_a_font_save_does_not_replace_a_damaged_file(store, tmp_path):
    store.path.write_text('{"local_endpoints": [', encoding="utf-8")
    with pytest.raises(SettingsError):
        store.save_font_size(12)
    assert store.path.read_text(encoding="utf-8") == '{"local_endpoints": ['
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


def test_failed_write_and_failed_read_keep_the_file(store, tmp_path, monkeypatch):
    store.save_endpoints([EP])
    before = store.path.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(settings_module, "_atomic_write", fail)
        with pytest.raises(SettingsError):
            store.save_font_size(12)
    with monkeypatch.context() as m:
        m.setattr(type(store.path), "read_text", fail)
        with pytest.raises(SettingsReadError):
            store.save_font_size(12)
        assert store.load_font_size() == FONT_SIZE_DEFAULT
    assert store.path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


def test_saves_at_the_same_time_keep_both_keys(tmp_path):
    errors = []

    def run(action):
        try:
            for i in range(25):
                action(SettingsStore(tmp_path), i)
        except Exception as exc:
            errors.append(exc)
    threads = [threading.Thread(target=run, args=(a,)) for a in (
        lambda s, i: s.save_font_size(FONT_SIZE_MIN + i % 5),
        lambda s, i: s.save_endpoints([LocalEndpoint(f"n{i}", EP.base_url, "local")]))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    store = SettingsStore(tmp_path)
    assert not errors
    assert store.load_font_size() == FONT_SIZE_MIN + 24 % 5
    assert store.load_endpoints(())[0].name == "n24"


# --- dialog

class Calls(list):
    def dialog(self, env, save=None, size=FONT_SIZE_DEFAULT):  # noqa: F811
        return SettingsDialog(env.secrets, [EP], lambda e: None, font_size=size,
                              show_font=lambda s: self.append(("show", s)),
                              save_font=save or (lambda s: self.append(("save", s))))


def choose(d, size):
    d.size_box.setCurrentIndex(d.size_box.findData(size))


def test_range_and_default_button(env):  # noqa: F811
    calls = Calls()
    d = calls.dialog(env, size=14)
    box = d.size_box
    assert [box.itemData(i) for i in range(box.count())] == list(range(8, 17))
    assert box.currentText() == "14 pt"
    d.default_size.click()
    assert box.currentText() == "10 pt" and calls == [("show", 10)]
    d.accept()
    assert calls == [("show", 10), ("save", 10)]
    d.deleteLater()


def test_cancel_restores_and_saves_nothing(env):  # noqa: F811
    calls = Calls()
    d = calls.dialog(env)
    choose(d, 16)
    d.reject()
    assert calls == [("show", 16), ("show", 10)]
    d.deleteLater()


def test_no_change_saves_nothing(env):  # noqa: F811
    calls = Calls()
    d = calls.dialog(env)
    d.accept()
    assert calls == []
    d.deleteLater()


def test_failed_save_shows_a_message_and_stays_open(env):  # noqa: F811
    calls = Calls()

    def bad(_size):
        raise SettingsError("no write key-secret-1")
    d = calls.dialog(env, bad)
    d.show()
    d.rows["openai"].field.setText("key-secret-1")
    choose(d, 12)
    d.accept()
    assert d.isVisible()
    assert "The font size is not saved." in d.error.text()
    assert "key-secret-1" not in d.error.text()
    d.reject()
    assert calls[-1] == ("show", 10)
    d.deleteLater()


def test_a_wheel_does_not_change_the_size(env):  # noqa: F811
    d = Calls().dialog(env)
    d.show()
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QWheelEvent
    QApplication.sendEvent(d.size_box, QWheelEvent(
        QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
    assert d.size_box.currentText() == "10 pt"
    d.done(0)
    d.deleteLater()


def test_the_dialog_shows_the_size_at_once(env):  # noqa: F811
    w = env.open()
    d = SettingsDialog(env.secrets, [EP], lambda e: None, w, show_font=w.show_font)
    d.show()
    choose(d, 16)
    assert d.default_size.font().pointSize() == 16
    assert all(x.font().pointSize() in (15, 16, 19) for x in d.sections.findChildren(QLabel))
    assert d.sections.minimumSizeHint().width() <= d.scroll.viewport().width()
    e = EndpointDialog(None, [], d)
    e.ensurePolished()
    e.name.ensurePolished()
    assert e.name.font().pointSize() == 16
    d.reject()
    assert theme.font_pt() == 10 and w.new_button.font().pointSize() == 10
    d.deleteLater()


# --- window

def run_dialog(monkeypatch, *steps):
    monkeypatch.setattr(SettingsDialog, "exec", lambda d: [s(d) for s in steps])


def test_settings_change_is_saved_and_used_at_the_next_start(env, monkeypatch):  # noqa: F811
    w = env.open()
    w.settings.save_endpoints([EP])
    run_dialog(monkeypatch, lambda d: choose(d, 14), lambda d: d.accept())
    w.settings_button.click()
    assert read(w.settings)["font_size"] == 14
    assert w.settings.load_endpoints(()) == (EP,)
    w._save_endpoints([])
    assert w.settings.load_font_size() == 14
    theme.set_font_pt(10)
    again = env.open()
    assert theme.font_pt() == 14 and again.new_button.font().pointSize() == 14


def test_failed_save_in_the_window_then_cancel(env, monkeypatch):  # noqa: F811
    w = env.open()
    seen = []
    monkeypatch.setattr(settings_module, "_atomic_write", fail)
    run_dialog(monkeypatch, lambda d: choose(d, 14), lambda d: d.accept(),
               lambda d: seen.append(d.error.text()), lambda d: d.reject())
    w.settings_button.click()
    assert "The font size is not saved." in seen[0]
    assert theme.font_pt() == 10 and not w.settings.path.exists()


def test_a_damaged_file_starts_with_the_default(env):  # noqa: F811
    (env.root / "settings.json").write_text("{", encoding="utf-8")
    theme.set_font_pt(16)
    w = env.open()
    assert theme.font_pt() == 10 and "settings file" in w.notices.text("app-settings")


def test_a_bad_endpoint_list_does_not_block_the_size(env):  # noqa: F811
    (env.root / "settings.json").write_text('{"local_endpoints": 5, "font_size": 13}')
    env.open()
    assert theme.font_pt() == 13


def test_load_runs_off_the_ui_thread(env, monkeypatch):  # noqa: F811
    threads = []
    monkeypatch.setattr(SettingsStore, "load_font_size",
                        lambda self: threads.append(threading.current_thread()) or 12)
    env.open()
    assert threads and threading.main_thread() not in threads
    assert theme.font_pt() == 12


MD = "# Head\n\ntext `code`\n\n- item\n\n```python\nx = 1  # c\n```\n\n| a |\n|---|\n| b |\n"


def sizes(w):
    """Return the font size of each text part."""
    out = {}
    for name, widget in (("new", w.new_button), ("badge", w.badge), ("meter", w.meter.label),
                         ("split", w.split_button), ("refresh", w.refresh_button),
                         ("settings", w.settings_button), ("filter", w.sidebar.filter),
                         ("list", w.sidebar.list), ("status", w.sidebar.status)):
        out[name] = widget.font().pointSize()
    for pane in w.panes:
        out[pane.accessibleName()] = pane.tabBar().font().pointSize()
    for i, tab in enumerate(w._tabs):
        for name in ("provider", "model", "effort", "caching", "prompt_button", "prompt",
                     "blocked", "empty"):
            out[f"{i}{name}"] = getattr(tab, name).font().pointSize()
        out[f"{i}edit"] = tab.composer.edit.font().pointSize()
        out[f"{i}send"] = tab.composer.send_button.font().pointSize()
        for label in tab.notices.findChildren(QLabel):
            out[f"{i}notice"] = label.font().pointSize()
        for k, card in enumerate(tab._cards):
            for label in card.findChildren(QLabel):
                out[f"{i}{k}label{label.objectName()}"] = label.font().pointSize()
            out[f"{i}{k}copy"] = card.copy_button.font().pointSize()
            out[f"{i}{k}drawer"] = card.drawer_button.font().pointSize()
            for view in (card.view, card.thinking_view):
                for n, block in enumerate([*view.blocks, view.live]):
                    browser = getattr(block, "view", block)
                    out[f"{i}{k}doc{n}"] = browser.document().defaultFont().pointSize()
    return out


def test_the_size_reaches_each_text_in_shown_and_hidden_tabs(env):  # noqa: F811
    make(env, "one", "two")
    w = env.open(a=finishing_md())
    start(w, "a")
    ended(w, w.tab)
    w.new_chat()
    w.split_button.click()
    for tab in w._tabs:
        tab.notices.post("x", "note")
    assert any(not t.isVisible() for t in w._tabs)
    before = sizes(w)
    for size in (16, 8, 10):
        w.show_font(size)
        show_each_tab(w)
        now = sizes(w)
        assert now.keys() == before.keys()
        wrong = {k: v for k, v in now.items() if v != before[k] + size - 10}
        assert not wrong
    tab, card = next((t, c) for t in w._tabs for c in t._cards if c.source_text() == MD)
    w._activate(tab)
    card.flush()
    segment = card.view.blocks[0]
    heights = []
    for size in (10, 16):
        w.show_font(size)
        QTest.qWait(50)
        # Do not read a QTextLine of the text here. Qt makes the lines of a text only when
        # it shows the text. Before that time, QTextLayout.lineAt gives a line that is not
        # valid, and QTextLine.naturalTextWidth of such a line stops the process.
        cursor = QTextCursor(segment.document())  # in the heading
        heights.append(segment.cursorRect(cursor).height())
    assert heights[1] > 1.4 * heights[0] > 0


def show_each_tab(w):
    """A hidden tab changes its messages when it shows. Show each tab until it is complete."""
    active = w.tab
    for tab in [*w._tabs, active]:
        w._activate(tab)
        wait(lambda t=tab: not t.font_pending())


# --- speed of a change. No test here measures time: a count does not depend on the PC.

def shows(item, size):
    """Return True if a message of the feed shows this font size."""
    texts = item.findChildren(QTextBrowser) if isinstance(item, chat_tab.MessageCard) else [item]
    return item.font_pt == size and all(x.font().pointSize() == size for x in texts)


def many(env, title, pairs):  # noqa: F811
    """Make a chat with ``pairs`` questions and replies, and one question with no reply."""
    store = ConversationStore(env.root)
    conv = store.create(title=title, provider="anthropic", model=SONNET, effort="high").id
    turns = []
    for i in range(pairs):
        turns += [Turn("user", f"question {i}"), Turn("assistant", f"# Reply {i}\n\n{MD}",
                                                      model=SONNET, thinking="I think")]
    store.append_turns(conv, [*turns, Turn("user", "last question")])
    return conv


def open_two(env, pairs=30):  # noqa: F811
    """Open two long chats. Return the window, the shown tab and the hidden tab."""
    many(env, "one", pairs)
    many(env, "two", pairs)
    w = env.open()
    w.resize(1400, 700)
    for conv in w.sidebar.ids():
        w.open_chat(conv)
        done(w)
    shown = w.tab
    hidden, = (t for t in w._tabs if t is not shown)
    for tab in (shown, hidden):  # the cards and the "no reply" line
        wait(lambda t=tab: len(t._items) == 2 * pairs + 2)
    wait(lambda: all(c.view.is_settled for c in shown._cards))
    settle(shown)
    return w, shown, hidden


def test_a_change_gives_no_new_style_sheet_to_the_messages(env):  # noqa: F811
    """A new style sheet polishes each widget below it. That stopped the window for seconds."""
    w, shown, hidden = open_two(env)
    sheets = {x: x.styleSheet() for x in (w, w.centralWidget(), w.body, w.split, *w.panes,
                                          *w._tabs, *(t.feed for t in w._tabs),
                                          *(i for t in w._tabs for i in t._items))}
    for size in (16, 10):
        w.show_font(size)
        show_each_tab(w)
    assert all(x.styleSheet() == sheet for x, sheet in sheets.items())
    for name in ("card_qss", "app_qss"):
        text = getattr(theme, name)()
        theme.set_font_pt(16)
        assert getattr(theme, name)() == text and "font" not in text
        theme.set_font_pt(10)
    for tab in w._tabs:  # no part of the feed has the sheet with the fonts
        feed = tab.feed
        assert not [x for x in [feed, *feed.findChildren(QWidget)] if x.styleSheet()
                    and not isinstance(x, chat_tab.MessageCard)]
    assert theme.font_qss() != "" and shown.composer.styleSheet() == theme.font_qss()


def test_the_change_call_changes_only_the_messages_in_view(env):  # noqa: F811
    w, shown, hidden = open_two(env)
    total = len(shown._items)
    in_view = [i for i in shown._items if shown._in_view(i)]
    assert 0 < len(in_view) < total / 4
    w.show_font(16)
    # At once: the bars and the messages that the owner sees. Not the rest, not a hidden tab.
    assert shown.provider.font().pointSize() == 16
    assert all(i.font_pt == 16 for i in in_view)
    assert shown.font_pending() == total - len(in_view)
    assert all(i.font_pt == 10 for i in hidden._items)
    assert hidden.font_pending() == total + 1  # and its bars
    wait(lambda: not shown.font_pending())
    assert all(shows(i, 16) for i in shown._items)
    wait(lambda: hidden.font_pending() == total)  # the bars of a hidden tab, in a later step
    assert hidden.provider.font().pointSize() == 16
    QTest.qWait(100)
    assert all(i.font_pt == 10 for i in hidden._items)  # no work for messages that are hidden
    w._activate(hidden)
    assert [i for i in hidden._items if hidden._in_view(i)]
    assert all(i.font_pt == 16 for i in hidden._items if hidden._in_view(i))
    wait(lambda: not hidden.font_pending())
    note = hidden._items[-1]
    assert not isinstance(note, chat_tab.MessageCard) and shows(note, 16)


def test_the_messages_change_in_slices_and_the_window_gets_control(env, monkeypatch):  # noqa: F811
    """With no work time, each step changes one message. Between two steps, events run."""
    w, shown, hidden = open_two(env)
    monkeypatch.setattr(chat_tab, "FONT_SLICE_S", 0)
    turns, steps = [0], []
    ticker = QTimer()
    ticker.timeout.connect(lambda: turns.__setitem__(0, turns[0] + 1))
    ticker.start(0)
    step = shown._font_step

    def counted():
        before = shown.font_pending()
        step()
        steps.append((before - shown.font_pending(), turns[0]))
    shown._font_timer.timeout.disconnect()
    shown._font_timer.timeout.connect(counted)
    for size in (16, 10):  # the preview and Cancel
        steps.clear()
        w.show_font(size)
        left = shown.font_pending()
        assert left > 40
        wait(lambda: not shown.font_pending())
        assert [n for n, _ in steps] == [1] * left
        seen = [t for _, t in steps]
        assert all(b > a for a, b in zip(seen, seen[1:]))  # the event loop ran each time
    ticker.stop()


def test_a_reply_continues_while_the_messages_change(env, gate):  # noqa: F811
    many(env, "long", 40)
    w = env.open(a=held(gate))
    w.resize(2000, 700)
    done(w)
    long = w.tab
    wait(lambda: len(long._items) == 82)
    wait(lambda: all(c.view.is_settled for c in long._cards))
    a, = start(w, "a")
    w.split_button.click()
    assert long.isVisible() and a.isVisible()
    settle(long)
    step = long._font_step
    long._font_timer.timeout.disconnect()  # the messages of the long chat wait for the reply
    w.show_font(16)
    assert long.font_pending() > 40
    gate.set()
    ended(w, a)
    wait(lambda: a._cards[-1].view.is_settled)
    assert a._cards[-1].source_text() == "one two" == last(w, a).text
    assert a._cards[-1].font_pt == 16 and long.font_pending() > 40
    long._font_timer.timeout.connect(step)
    long._font_timer.start(0)
    wait(lambda: not long.font_pending())


def test_fast_changes_end_with_the_last_size(env):  # noqa: F811
    w, shown, hidden = open_two(env)
    for size in (16, 8, 13, 16, 9, 12):
        w.show_font(size)
        QApplication.processEvents()
    show_each_tab(w)
    for tab in (shown, hidden):
        assert all(shows(i, 12) for i in tab._items)
        assert tab.composer.edit.font().pointSize() == 12


def finishing_md():
    def stream(turns, *, on_delta, **_):
        from tests.test_workers import reply
        on_delta("thinking", "I think")
        on_delta("text", MD)
        return reply(MD, thinking="I think")
    return stream


def test_code_keeps_its_text_and_colors(env):  # noqa: F811
    w = env.open(a=finishing_md())
    start(w, "a")
    ended(w, w.tab)
    card = w.tab._cards[-1]
    card.flush()
    code = next(b for b in card.view.blocks if hasattr(b, "code"))
    layout = code.view.document().begin().layout()

    def colors():
        return [(f.start, f.length, f.format.foreground().color().name())
                for f in layout.formats()]
    before = colors()
    assert before
    w.show_font(16)
    assert colors() == before and code.code() == "x = 1  # c"
    assert code.view.horizontalScrollBar().isVisibleTo(code) is False


def test_dialogs_menus_and_tooltips_follow(env):  # noqa: F811
    base = QApplication.font().pointSize()
    w = env.open()
    menu = w.sidebar.make_menu("x")
    w.show_font(16)
    menu.ensurePolished()
    assert menu.font().pointSize() == 16
    for cls in ("QMessageBox", "QInputDialog", "QLabel", "QPushButton", "QLineEdit"):
        assert QApplication.font(cls).pointSize() == base + 6
    assert QToolTip.font().pointSize() == base + 6
    box = QMessageBox(w)
    assert box.font().pointSize() == base + 6
    box.deleteLater()


def test_new_tabs_and_notices_use_the_size(env):  # noqa: F811
    w = env.open(a=finishing_md())
    w.show_font(16)
    start(w, "a")
    ended(w, w.tab)
    w.tab._cards[-1].flush()
    assert w.tab._cards[-1].view.blocks[0].document().defaultFont().pointSize() == 16
    assert w.tab.composer.edit.font().pointSize() == 16


@pytest.mark.parametrize("split", [False, True])
def test_stream_draft_drawer_and_focus_stay(env, gate, split):  # noqa: F811
    from tests.test_workers import reply

    def stream(turns, *, on_delta, **_):
        on_delta("thinking", "I think")
        on_delta("text", "# One\n\nsome **te")
        gate.wait(20)
        on_delta("text", "xt**")
        return reply("# One\n\nsome **text**", thinking="I think")
    w = env.open(a=stream, b=stream)
    a, b = start(w, "a", "b")
    w.new_chat()
    if split:
        w.split_button.click()
    for tab in (a, b):
        tab.composer.edit.setPlainText("draft " * 40)
        cursor = tab.composer.edit.textCursor()
        cursor.setPosition(9)
        tab.composer.edit.setTextCursor(cursor)
    focus = QApplication.focusWidget()
    for size in (16, 8, 13):
        w.show_font(size)
        QTest.qWait(20)
    for tab in (a, b):
        card = tab._cards[-1]
        assert tab.running and card.state == "streaming"
        assert card.drawer_button.isChecked() and not card.drawer.isHidden()
        assert card.drawer_button.text().startswith("▾")
        assert tab.composer.text() == "draft " * 40
        assert tab.composer.edit.textCursor().position() == 9
    assert QApplication.focusWidget() is focus
    gate.set()
    ended(w, a, b)
    for tab in (a, b):
        assert tab._cards[-1].source_text() == "# One\n\nsome **text**" == last(w, tab).text
        assert not last(w, tab).partial


def open_drawer(tab):
    tab._cards[-1].drawer_button.setChecked(True)


def test_an_opened_drawer_and_a_selection_stay(env):  # noqa: F811
    w = env.open(a=finishing_md())
    start(w, "a")
    ended(w, w.tab)
    card = w.tab._cards[-1]
    card.flush()
    open_drawer(w.tab)
    block = card.view.blocks[0]
    block.selectAll()
    chosen = block.textCursor().selectedText()
    w.show_font(16)
    QTest.qWait(50)
    assert card.drawer_button.isChecked() and not card.drawer.isHidden()
    assert chosen and block.textCursor().selectedText() == chosen


def settle(tab):
    bar = tab.feed.verticalScrollBar()
    wait(lambda: not tab._holding)
    wait(still(bar))
    return bar


def top_text(tab):
    """Return the block and the paragraph at the top of the view."""
    anchor = tab._find_anchor(tab.feed.verticalScrollBar().value())
    if anchor[1] < 0:
        return anchor[0], -1
    return anchor[0], anchor[0].document().findBlock(anchor[1]).blockNumber()


@pytest.mark.parametrize("part", [0.02, 0.5, 0.98])
def test_the_reader_keeps_the_place(env, part):  # noqa: F811
    long_chat(env, "long")
    w = env.open()
    w.resize(1400, 700)
    tab = w.tab
    wait(lambda: all(c.view.is_settled for c in tab._cards))
    bar = settle(tab)
    bar.setValue(int(bar.maximum() * part))
    value, anchor, top = bar.value(), tab._anchor, top_text(tab)
    assert not tab._follow
    for size in (16, 8, 12, 16, 8, 10):
        w.show_font(size)
        settle(tab)
        assert tab._anchor == anchor and not tab._follow
        if part < 0.9:  # with a small font, the end of the text limits the scroll
            assert top_text(tab) == top
    assert abs(bar.value() - value) <= 1


def test_fast_changes_keep_the_place(env):  # noqa: F811
    long_chat(env, "long")
    w = env.open()
    w.resize(1400, 700)
    tab = w.tab
    bar = settle(tab)
    bar.setValue(bar.maximum() // 2)
    value, anchor = bar.value(), tab._anchor
    for size in (*range(11, 17), *range(15, 7, -1), 9, 10):
        w.show_font(size)
        QApplication.processEvents()
    settle(tab)
    assert tab._anchor == anchor and abs(bar.value() - value) <= 1


def test_a_hidden_tab_and_each_split_side_keep_the_place(env):  # noqa: F811
    long_chat(env, "long one")
    long_chat(env, "long two")
    w = env.open()
    w.resize(2000, 700)
    for conv in w.sidebar.ids():
        w.open_chat(conv)
        done(w)
        settle(w.tab)
    one, two = w._tabs
    w.split_button.click()
    places = {}
    for tab in (one, two):
        bar = settle(tab)
        bar.setValue(bar.maximum() // 3)
        places[tab] = top_text(tab)
    w.show_font(16)
    for tab in (one, two):
        settle(tab)
        assert top_text(tab) == places[tab]
    w.show_font(10)
    w.split_button.click()
    hidden = next(t for t in (one, two) if not t.isVisible())
    w.show_font(16)
    QTest.qWait(400)
    w.show_font(14)
    w._activate(hidden)
    settle(hidden)
    assert top_text(hidden) == places[hidden] and not hidden._follow


def test_the_end_stays_at_the_end(env, gate):  # noqa: F811
    w = env.open(a=held(gate, "word " * 3000 + "\n\n", "more " * 500))
    a, = start(w, "a")
    for size in (16, 8):
        w.show_font(size)
        bar = settle(a)
        assert a._follow and bar.value() == bar.maximum()
    gate.set()
    ended(w, a)
    wait(lambda: a._cards[-1].view.is_settled)
    bar = settle(a)
    assert a._follow and bar.value() == bar.maximum()


def test_the_owner_can_scroll_during_the_change(env):  # noqa: F811
    long_chat(env, "long")
    w = env.open()
    bar = settle(w.tab)
    bar.setValue(bar.maximum() // 2)
    w.show_font(16)
    bar.triggerAction(bar.SliderAction.SliderToMinimum)
    assert not w.tab._holding and bar.value() == 0
    QTest.qWait(400)
    assert bar.value() == 0


@pytest.mark.parametrize("live", [False, True])
def test_the_reader_of_the_thinking_keeps_the_place(env, gate, live):  # noqa: F811
    from tests.test_workers import reply
    text = "".join(f"Line {i} of one long open block that wraps in the window.\n"
                   for i in range(150)) if live else "\n\n".join(
        f"Paragraph {i} with some words." for i in range(150))

    def stream(turns, *, on_delta, **_):
        on_delta("thinking", text)
        on_delta("text", "answer")
        gate.wait(20)
        return reply("answer", thinking=text)
    w = env.open(a=stream)
    a, = start(w, "a")
    card = a._cards[-1]
    wait(lambda: not card.thinking_view.live.isHidden() or card.thinking_view.blocks)
    bar = settle(a)
    bar.setValue(bar.maximum() // 2)

    def at_top():
        block, char, _ = a._find_anchor(bar.value(), live=True)
        return block, char
    block, char = at_top()
    assert char > 0 and card.thinking_view.isAncestorOf(block)
    for size in (16, 8, 10):
        w.show_font(size)
        settle(a)
        assert block is at_top()[0] and abs(at_top()[1] - char) <= 160
    gate.set()
    ended(w, a)


# --- size of the window

def cut(w):
    """Return the shown buttons, labels and selectors that have too little space."""
    out = []
    for x in w.findChildren(QAbstractButton) + w.findChildren(QLabel) + w.findChildren(QComboBox):
        if not x.isVisible() or x.objectName().startswith("Scroll"):  # arrows, no text
            continue
        if isinstance(x, QComboBox):
            fits = x.height() >= QFontMetrics(x.font()).height()
        elif isinstance(x, QLabel) and x.wordWrap():
            fits = x.height() >= x.heightForWidth(x.width())
        else:
            hint = x.minimumSizeHint()
            fits = x.width() >= hint.width() and x.height() >= min(
                hint.height(), QFontMetrics(x.font()).height())
        if not fits:
            out.append((type(x).__name__, x.objectName(), x.size(), x.minimumSizeHint()))
    return out


def calm():
    for _ in range(3):
        QTest.qWait(30)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("size", [FONT_SIZE_MIN, FONT_SIZE_MAX])
def test_no_text_is_cut(env, gate, size, split):  # noqa: F811
    w = env.open(a=held(gate))
    start(w, "a")
    if split:
        w.split_button.click()
    w.show_font(size)
    for width, height in ((1100, 700), (100, 100)):
        for _ in range(4):
            w.resize(width, height)
            calm()
        assert not cut(w)
        for bar in (w.top_bar, *(t.bar for t in w._tabs if t.isVisible())):
            assert bar.rows() <= bars.MAX_ROWS
    gate.set()
    ended(w, *w._tabs)


def test_many_messages_keep_the_window_low(env):  # noqa: F811
    w = env.open()
    w.split_button.click()
    w.show_font(FONT_SIZE_MAX)
    w.resize(1350, 690)
    w.notices.post("x", "long text " * 60)
    for tab in w._tabs:
        tab.notices.post("y", "long text " * 60)
        tab.prompt_button.setChecked(True)
        tab.blocked.setText("long text " * 30)
        tab.blocked.show()
        tab.blocked_area.show()
        tab.blocked_area.fit()
    calm()
    assert w.minimumSizeHint().height() <= 900  # the offscreen font is larger than Segoe UI
    note = w.notices
    assert note.verticalScrollBar().maximum() > 0  # the rest scrolls
    assert note.focusPolicy() == Qt.FocusPolicy.StrongFocus
    note.clear("x")
    assert note.isHidden()


def test_the_refresh_button_gets_small_again(env):  # noqa: F811
    w = env.open()
    before = w.refresh_button.minimumWidth()
    w.show_font(16)
    assert w.refresh_button.minimumWidth() > before
    w.show_font(10)
    assert w.refresh_button.minimumWidth() == before


def test_wrap_keeps_the_focus(env):  # noqa: F811
    w = env.open()
    w.resize(1100, 700)
    w.settings_button.setFocus()
    w.show_font(16)
    calm()
    assert w.top_bar.rows() == 2 and QApplication.focusWidget() is w.settings_button
