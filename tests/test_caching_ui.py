"""Offline tests of the prompt caching switch and the cache counts in the footer."""
from dataclasses import replace

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from app.core.costs import Usage
from app.core.storage import Turn
from app.ui import bars, theme
from app.ui.message_card import MessageCard
from tests.test_main_window import SONNET, env, idle, qapp, send  # noqa: F401
from tests.test_sidebar import make, txt
from tests.test_tabs import done, ended, gate, held, start  # noqa: F401
from tests.test_workers import reply


@pytest.fixture(autouse=True)
def default_font(qapp):  # noqa: F811
    yield
    theme.set_font_pt(theme.FONT_PT)
    bars.apply_app_font()


def pick(tab, provider):
    tab.provider.setCurrentIndex(tab.provider.findData(provider))


def recorder(seen, usage=None):
    def stream(turns, *, spec, prompt_caching, on_delta, **_):
        seen.append((spec.provider, prompt_caching))
        on_delta("text", "answer")
        return replace(reply("answer", usage=usage), requested_model=spec.id,
                       replied_model=spec.id)
    return stream


def saved(w, tab):
    return w.store.read(tab.conv_id).header.prompt_caching


def settle(w):
    """Let the save timer run. Wait for the write."""
    QTest.qWait(30)
    done(w)


# --- switch

def test_a_new_chat_starts_off_and_sends_false(env):  # noqa: F811
    seen = []
    w = env.open(recorder(seen))
    box = w.tab.caching
    assert box.isVisible() and box.isEnabled() and not box.isChecked() and box.text() == "Off"
    send(w, "a")
    idle(w)
    assert seen == [("anthropic", False)] and saved(w, w.tab) is False


def test_the_value_before_the_first_send_is_saved_and_sent(env):  # noqa: F811
    seen = []
    w = env.open(recorder(seen))
    w.tab.caching.click()
    assert w.tab.caching.text() == "On"
    send(w, "a")
    idle(w)
    assert seen == [("anthropic", True)] and saved(w, w.tab) is True


def test_a_change_is_saved_and_shown_again(env):  # noqa: F811
    ids = make(env, "one")
    w = env.open()
    for on in (True, False, True):
        w.tab.caching.click()
        settle(w)
        assert saved(w, w.tab) is on
    w2 = env.open()
    w2.open_chat(ids[0])
    done(w2)
    assert w2.tab.caching.isChecked() and w2.tab.caching.text() == "On"


def test_open_does_not_write_the_chat(env):  # noqa: F811
    ids = make(env, "one", "two")
    path = txt(env, ids[0])
    old, new = b"prompt_caching: false", b"prompt_caching: true"
    assert old in path.read_bytes()
    path.write_bytes(path.read_bytes().replace(old, new))
    before = path.read_bytes()
    w = env.open()
    w.open_chat(ids[0])
    done(w)
    settle(w)
    assert w.tab.caching.isChecked() and path.read_bytes() == before


def test_the_next_send_uses_the_new_value(env):  # noqa: F811
    seen = []
    w = env.open(recorder(seen))
    for _ in range(3):
        send(w, "a")
        idle(w)
        w.tab.caching.click()
    assert [on for _, on in seen] == [False, True, False]


def test_a_running_stream_keeps_its_value(env, gate):  # noqa: F811
    seen = []
    slow = held(gate)

    def stream(turns, *, prompt_caching, **kw):
        seen.append(prompt_caching)
        return slow(turns, **kw)
    w = env.open(stream)
    tab, = start(w, "a")
    assert tab.running and tab.caching.isEnabled()
    tab.caching.click()
    settle(w)
    assert saved(w, tab) is True
    assert tab.running and seen == [False]
    gate.set()
    ended(w, tab)
    assert tab.caching.isChecked() and saved(w, tab) is True
    assert len(w.store.read(tab.conv_id).turns) == 2
    send(w, "b")
    ended(w, tab)
    assert seen == [False, True]


def test_a_draft_keeps_the_value(env):  # noqa: F811
    w = env.open()
    w.tab.caching.click()
    w.tab.composer.edit.setPlainText("draft")
    w._keep_draft(w.tab)
    draft = w._new_drafts.pop()
    assert draft.settings["prompt_caching"] is True
    tab = w._make_tab()
    tab.show_settings(draft.settings, draft.local)
    assert tab.caching.isChecked() and tab.caching.text() == "On"
    tab.deleteLater()


def test_provider_change_hides_the_switch_and_keeps_the_value(env):  # noqa: F811
    env.secrets.save_key("openai", "test-key-not-real-0002")
    seen = []
    w = env.open(recorder(seen))
    tab = w.tab
    tab.caching.click()
    for provider in ("openai", "google", "local"):
        pick(tab, provider)
        assert tab.caching_part.isHidden()
    pick(tab, "openai")
    send(w, "a")
    idle(w)
    assert seen == [("openai", False)] and saved(w, tab) is True
    pick(tab, "anthropic")
    assert tab.caching.isVisible() and tab.caching.isChecked()
    send(w, "b")
    idle(w)
    assert seen[-1] == ("anthropic", True)


def test_a_chat_of_another_provider_opens_without_the_switch(env):  # noqa: F811
    w = env.open()
    conv = w.store.create(title="x", provider="openai", model="gone", effort="").id
    w.open_chat(conv)
    done(w)
    assert w.tab.conv_id == conv and w.tab.caching_part.isHidden()


def test_a_damaged_chat_cannot_change_the_switch(env):  # noqa: F811
    w = env.open()
    tab = w._make_tab()
    tab.load("2026-01-01_0000_dead")
    assert not tab.caching.isEnabled()  # it loads
    done(w)
    assert tab.unreadable() and not tab.caching.isEnabled()
    tab.deleteLater()


def test_two_tabs_have_their_own_value(env):  # noqa: F811
    make(env, "one")
    w = env.open()
    first = w.tab
    w.new_chat()
    second = w.tab
    assert second is not first
    second.caching.click()
    assert not first.caching.isChecked()
    send(w, "a")
    ended(w, second)
    assert saved(w, second) is True and saved(w, first) is False
    pick(second, "openai")
    assert second.caching_part.isHidden() and not first.caching_part.isHidden()


def test_keyboard_name_and_tooltip(env):  # noqa: F811
    w = env.open()
    box = w.tab.caching
    assert box.accessibleName() == "Prompt caching"
    w.activateWindow()
    w.tab.effort.setFocus()
    QTest.keyClick(w.tab.effort, Qt.Key.Key_Tab)
    assert box.hasFocus()
    QTest.keyClick(box, Qt.Key.Key_Space)
    assert box.isChecked()
    QTest.keyClick(box, Qt.Key.Key_Tab)
    assert w.tab.prompt_button.hasFocus()
    tip = box.toolTip()
    for text in ("can lower", "cache write costs more", "Short prompts", "model change"):
        assert text in tip
    assert "%" not in tip


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("size", [8, 16])
def test_the_text_fits_with_each_value(env, size, split):  # noqa: F811
    w = env.open()
    if split:
        w.split_button.click()
    w.show_font(size)
    for provider in ("anthropic", "openai", "anthropic"):
        pick(w.tab, provider)
        for _ in range(2):
            w.tab.caching.toggle()
            for _ in range(4):
                w.resize(100, 100)
                QTest.qWait(20)
            assert w.tab.bar.rows() <= bars.MAX_ROWS
            for box in (w.tab.effort, w.tab.caching, w.tab.prompt_button):
                if box.isVisible():
                    assert box.width() >= box.minimumSizeHint().width()
    assert w.tab.caching.font().pointSize() == size


@pytest.mark.parametrize("size", [8, 10, 16])
def test_the_empty_text_does_not_cut_the_bar(env, size):  # noqa: F811
    w = env.open()
    w.split_button.click()
    w.show_font(size)
    for _ in range(4):
        w.resize(100, 100)
        QTest.qWait(40)
    for tab in w._tabs:
        assert tab.empty.heightForWidth(tab.empty.width()) <= tab.empty.height()
        assert tab.bar.height() >= tab.bar.minimumSizeHint().height()


# --- footer

@pytest.mark.parametrize("read, write, shown", [
    (None, None, ""), (0, 0, ""),
    (1200, 0, "1,200 cache read  ·  "), (None, 300, "300 cache write  ·  "),
    (1200, 300, "1,200 cache read  ·  300 cache write  ·  ")])
def test_footer_counts(read, write, shown):
    card = MessageCard("assistant")
    card.append_text("x")
    card.finish(model="m", tokens_in=9000, tokens_out=5, cache_read=read, cache_write=write)
    assert card.usage_label.text() == f"m  ·  9,000 in  ·  5 out  ·  {shown}cost unknown"


def test_the_footer_is_the_same_live_and_reopened(env):  # noqa: F811
    usage = Usage(uncached_input=40, cache_read=1200, cache_write_5m=300, cache_write_1h=60,
                  output=15)
    w = env.open(recorder([], usage))
    send(w, "a")
    idle(w)
    live = w.tab._cards[-1].usage_label.text()
    assert "1,600 in  ·  15 out  ·  1,200 cache read  ·  360 cache write  ·  $" in live
    w2 = env.open()
    w2.open_chat(w.tab.conv_id)
    done(w2)
    assert w2.tab._cards[-1].usage_label.text() == live


def test_an_old_turn_shows_no_cache_counts(env):  # noqa: F811
    w = env.open()
    conv = w.store.create(title="x", provider="anthropic", model=SONNET, effort="high").id
    w.store.append_turns(conv, [Turn("user", "q"), Turn(
        "assistant", "a", model=SONNET, input_tokens=10, output_tokens=2)])
    w.open_chat(conv)
    done(w)
    text = w.tab._cards[-1].usage_label.text()
    assert "10 in" in text and "cache" not in text
