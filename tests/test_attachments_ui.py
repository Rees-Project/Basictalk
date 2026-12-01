"""Offline tests of the attached files in the window. No test uses the system clipboard."""
import threading

import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.core.files import AttachmentError, AttachmentStore
from app.core.providers.local_models import DiscoveryResult, LocalModel
from app.core.registry import LocalEndpoint
from app.core.settings import SettingsStore
from app.ui import attachments, bars, sidebar, theme
from tests.test_font_size import calm, cut, default_font  # noqa: F401
from tests.test_main_window import env, idle, labels, qapp, send, wait  # noqa: F401
from tests.test_sidebar import make, txt
from tests.test_workers import Blocking, finishing, reply

URL = "http://127.0.0.1:1/v1"


def settle(w):
    wait(lambda: not w.files_jobs.busy() and not w.jobs.busy())


def image(size=40):
    out = QImage(size, size, QImage.Format.Format_RGB32)
    out.fill(QColor("red"))
    return out


@pytest.fixture
def src(tmp_path):
    folder = tmp_path / "src"
    folder.mkdir()
    (folder / "a.txt").write_text("text a", encoding="utf-8")
    (folder / "bad.bin").write_bytes(b"\0\1\2")
    (folder / "doc.pdf").write_bytes(b"%PDF-1.4 fake")
    assert image().save(str(folder / "pic.png"))
    return folder


def add(w, *paths):
    w.tab.add_files(list(paths))
    settle(w)


def names(tab):
    return [i.name for i in tab.unsent.items]


def recorder():
    seen = []

    def stream(turns, **kwargs):
        seen.append((list(turns), kwargs))
        return reply("x")
    stream.seen = seen
    return stream


def chats(env):  # noqa: F811
    return sorted((env.root / "conversations").glob("*.txt"))


def stored(env):  # noqa: F811
    return sorted(p for p in (env.root / "attachments").rglob("*") if p.is_file())


def unsent(env):  # noqa: F811
    return sorted(p for p in (env.root / "unsent").rglob("*")
                  if p.is_file() and p.name != "lock")


def enter(w):
    QTest.keyClick(w.tab.composer.edit, Qt.Key.Key_Return)
    wait(lambda: not w.tab.sending)
    idle(w)


def mime(*paths, text=None, pic=None):
    out = QMimeData()
    if paths:
        out.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
    if text is not None:
        out.setText(text)
    if pic is not None:
        out.setImageData(pic)
    return out


@pytest.fixture
def held_stage(env, monkeypatch):  # noqa: F811
    """The copy of each file waits for this gate. ``threads`` has the threads of the work."""
    gate, real, gate_threads = threading.Event(), AttachmentStore.stage, []
    env.gates.append(gate)

    def slow(*args):
        gate_threads.append(threading.current_thread())
        gate.wait(10)
        return real(*args)
    monkeypatch.setattr(AttachmentStore, "stage", slow)
    gate.threads = gate_threads
    return gate


# --- tray

def test_chips_show_name_type_size_and_remove(env, src):  # noqa: F811
    w = env.open()
    assert w.tab.composer.tray.isHidden()
    add(w, src / "a.txt", src / "pic.png", src / "doc.pdf")
    tray = w.tab.composer.tray
    assert names(w.tab) == ["a.txt", "pic.png", "doc.pdf"] and not tray.isHidden()
    a, pic, doc = tray.chips()
    assert a.kind.text() == "TXT" and "6 B" in a.info.text()
    assert not pic.kind.pixmap().isNull() and "PNG" in pic.info.text()
    assert doc.kind.text() == "PDF"
    assert [c.remove.accessibleName() for c in (a, pic)] == ["Remove a.txt", "Remove pic.png"]
    pic.remove.click()
    settle(w)
    assert names(w.tab) == ["a.txt", "doc.pdf"]
    assert [p.name for p in unsent(env)] == ["a.txt", "doc.pdf"]
    assert (src / "pic.png").exists()


def test_attach_button_uses_the_dialog(env, src, monkeypatch):  # noqa: F811
    monkeypatch.setattr(attachments, "ask_files", lambda _parent: [src / "a.txt"])
    w = env.open()
    w.tab.composer.attach_button.click()
    settle(w)
    assert names(w.tab) == ["a.txt"]


def test_a_bad_file_shows_its_error_and_does_not_block_the_others(env, src):  # noqa: F811
    w = env.open()
    add(w, src / "bad.bin", src / "none.txt", src, src / "a.txt")
    assert names(w.tab) == ["a.txt"]
    shown = " ".join(labels(w))
    for text in ("bad.bin: binary files are not supported", "The file was not found: none.txt",
                 "is a folder"):
        assert text in shown
    assert w.tab.composer.send_button.isEnabled()


def test_the_work_runs_off_the_ui_thread_and_send_waits(env, src, held_stage, monkeypatch):  # noqa: F811
    thumb = attachments.thumbnail

    def small(item):
        held_stage.threads.append(threading.current_thread())
        return thumb(item)
    monkeypatch.setattr(attachments, "thumbnail", small)
    w = env.open(recorder())
    w.tab.add_files([src / "pic.png"])
    w.tab.composer.edit.setPlainText("hi")
    assert not w.tab.composer.send_button.isEnabled()
    assert "Adding" in w.tab.composer.tray.chips()[0].info.text()
    assert not w.jobs.busy()  # a slow file does not delay a save
    held_stage.set()
    settle(w)
    assert w.tab.composer.send_button.isEnabled()
    assert threading.main_thread() not in held_stage.threads and len(held_stage.threads) == 2


def test_a_file_removed_while_it_is_added_leaves_no_copy(env, src, held_stage):  # noqa: F811
    w = env.open()
    w.tab.add_files([src / "a.txt"])
    w.tab.composer.tray.chips()[0].remove.click()
    held_stage.set()
    settle(w)
    assert names(w.tab) == [] and unsent(env) == []


def test_each_tab_has_its_tray_after_a_switch_and_in_split_view(env, src):  # noqa: F811
    w = env.open()
    first = w.tab
    add(w, src / "a.txt")
    w.new_button.click()  # a tab with a file is not an untouched one
    second = w.tab
    assert second is not first and names(second) == []
    add(w, src / "pic.png")
    w._activate(first)
    w.split_button.click()
    assert (names(first), names(second)) == (["a.txt"], ["pic.png"])


def test_the_tray_stays_during_a_stream(env, src):  # noqa: F811
    w = env.open(a=Blocking("part"))
    send(w, "a")
    wait(lambda: w.tab._cards[-1].source_text() == "part")
    add(w, src / "a.txt")
    assert names(w.tab) == ["a.txt"] and not w.tab.composer.send_button.isEnabled()
    w.tab.stop()
    idle(w)
    assert names(w.tab) == ["a.txt"] and w.tab.composer.send_button.isEnabled()


# --- drop

def drop_on(tab, widget, data):
    at = widget.rect().center()
    actions = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction
    button, key = Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier
    over = QDragEnterEvent(at, actions, data, button, key)
    over.ignore()
    QApplication.sendEvent(widget, over)
    shown = not tab.drop_hint.isHidden()
    event = QDropEvent(QPointF(at), actions, data, button, key)
    event.ignore()
    if shown:  # without a target, Qt sends no drop
        QApplication.sendEvent(widget, event)
    return shown, event


def test_a_drop_on_each_child_goes_to_the_tray(env, src):  # noqa: F811
    w = env.open(a=finishing("answer\n\n```python\nx = 1\n```"))
    send(w, "a")
    idle(w)
    w.tab.prompt_button.setChecked(True)
    w.tab._cards[-1].flush()
    calm()
    tab = w.tab
    block = tab._blocks(tab._cards[-1], False)[0]
    targets = [tab, tab.composer.edit.viewport(), tab.prompt.viewport(), block.viewport(),
               tab.feed.viewport(), tab.composer.attach_button, tab.model]
    for widget in targets:
        shown, event = drop_on(tab, widget, mime(src / "a.txt"))
        assert shown, widget
        assert event.isAccepted() and event.dropAction() == Qt.DropAction.CopyAction
        assert tab.drop_hint.isHidden()
    settle(w)
    assert len(tab.unsent.items) == len(targets)
    assert tab.composer.text() == "" and tab.prompt.toPlainText() == ""


def test_a_text_or_web_drag_is_not_a_file_drop(env):  # noqa: F811
    w = env.open()
    web = QMimeData()
    web.setUrls([QUrl("https://example.invalid/a.png")])
    for data in (mime(text="hello"), web):
        shown, _ = drop_on(w.tab, w.tab.empty, data)
        assert not shown
    assert names(w.tab) == []


# --- paste

def test_paste_of_an_image_a_file_and_text(env, src):  # noqa: F811
    w = env.open()
    edit = w.tab.composer.edit
    edit.insertFromMimeData(mime(pic=image()))
    settle(w)
    assert names(w.tab) == ["snip.png"] and edit.toPlainText() == ""
    edit.insertFromMimeData(mime(src / "a.txt"))
    settle(w)
    assert names(w.tab) == ["snip.png", "a.txt"] and edit.toPlainText() == ""
    edit.insertFromMimeData(mime(text="plain", pic=image()))  # an office program gives both
    settle(w)
    assert len(names(w.tab)) == 2 and edit.toPlainText() == "plain"
    assert edit.canInsertFromMimeData(mime(pic=image()))


# --- send

def test_files_go_in_the_turn_and_the_card_shows_them(env, src):  # noqa: F811
    stream = recorder()
    w = env.open(stream)
    add(w, src / "a.txt", src / "pic.png", src / "a.txt")
    w.tab.composer.edit.setPlainText("look")
    enter(w)
    turn = w.store.read(w.tab.conv_id).turns[0]
    assert (turn.text, turn.files) == ("look", ["a.txt", "pic.png", "a-2.txt"])
    sent = stream.seen[0][0][-1].files
    assert [p.name for p in sent] == turn.files and all(p.is_file() for p in sent)
    assert names(w.tab) == [] and unsent(env) == [] and w.tab.composer.text() == ""
    first = w.tab.conv_id
    add(w, src / "a.txt")  # the next message gets a free name
    enter(w)
    assert w.store.read(first).turns[2].files[0] not in turn.files
    expected = ["Attached:  a.txt  ·  pic.png  ·  a-2.txt",
                "Attached:  " + w.store.read(first).turns[2].files[0]]

    def shown():
        return [c.files_label.text() for c in w.tab._cards if c.role == "user"]
    assert shown() == expected
    w.close_tab(w.tab)
    w.open_chat(first)
    idle(w)
    assert shown() == expected


def test_a_file_with_no_text_is_allowed(env, src):  # noqa: F811
    w = env.open(recorder())
    add(w, src / "a.txt")
    enter(w)
    assert w.tab.title == "a.txt"
    assert w.store.read(w.tab.conv_id).turns[0].files == ["a.txt"]
    assert w.tab._cards[0].detail.text() == ""


def test_the_check_runs_first_off_the_ui_thread(env, src, monkeypatch):  # noqa: F811
    gate, threads = threading.Event(), []
    env.gates.append(gate)

    def check(*_):
        threads.append(threading.current_thread())
        gate.wait(10)
        raise AttachmentError("too_large", "a.txt is refused.")
    monkeypatch.setattr(attachments, "check_send_files", check)
    w = env.open(recorder())
    add(w, src / "a.txt")
    send(w, "hi")
    tab = w.tab
    assert tab.sending and tab.composer.edit.isReadOnly() and not tab.model.isEnabled()
    assert not tab.composer.send_button.isEnabled()
    w.close_tab(tab)
    assert tab in w._tabs
    gate.set()
    wait(lambda: not tab.sending)
    assert threads[0] is not threading.main_thread()
    assert "a.txt is refused." in tab.notices.text("send")
    assert names(tab) == ["a.txt"] and tab.composer.text() == "hi"
    assert chats(env) == [] and stored(env) == [] and not tab.composer.edit.isReadOnly()


def test_a_missing_key_keeps_the_tray(env, src):  # noqa: F811
    w = env.open(key=False)
    add(w, src / "a.txt")
    enter(w)
    assert "API key" in w.tab.notices.text("send")
    assert names(w.tab) == ["a.txt"] and chats(env) == []


@pytest.mark.parametrize("new", [True, False])
def test_a_refused_start_keeps_the_tray_and_can_be_sent_again(env, src, monkeypatch, new):  # noqa: F811
    if not new:
        make(env, "one")
    w = env.open(recorder())
    add(w, src / "a.txt", src / "pic.png")
    real = w.manager.start_stream

    def fail(_request):
        raise OSError("disk is full")
    monkeypatch.setattr(w.manager, "start_stream", fail)
    enter(w)
    assert "disk is full" in w.tab.notices.text("send")
    assert names(w.tab) == ["a.txt", "pic.png"]
    monkeypatch.setattr(w.manager, "start_stream", real)
    enter(w)
    assert w.store.read(w.tab.conv_id).turns[-2].files == ["a.txt", "pic.png"]
    assert len(stored(env)) == 2 and names(w.tab) == []


def test_a_saved_message_keeps_its_file_when_the_chip_is_removed(env, src, monkeypatch):  # noqa: F811
    w = env.open(recorder())
    add(w, src / "a.txt")
    calls, real = [], w.store.replay

    def second_fails(*args):
        calls.append(args)
        if len(calls) == 2:
            raise OSError("read failed")
        return real(*args)
    monkeypatch.setattr(w.store, "replay", second_fails)
    enter(w)
    assert "chat file has the message" in w.tab.notices.text("send")
    assert "a.txt" in w.tab._cards[0].files_label.text()
    w.tab.composer.tray.chips()[0].remove.click()
    settle(w)
    assert [p.name for p in stored(env)] == ["a.txt"]


def test_a_failed_move_leaves_no_chat(env, src, monkeypatch):  # noqa: F811
    w = env.open(recorder())
    add(w, src / "a.txt", src / "pic.png")
    real, calls = attachments.move_new, []

    def second_fails(*args):
        calls.append(args)
        if len(calls) == 2:
            raise OSError("disk is full")
        return real(*args)
    monkeypatch.setattr(attachments, "move_new", second_fails)
    enter(w)
    assert "disk is full" in w.tab.notices.text("send")
    assert chats(env) == [] and stored(env) == [] and w.tab.conv_id == ""
    monkeypatch.setattr(attachments, "move_new", real)
    enter(w)
    assert w.store.read(w.tab.conv_id).turns[0].files == ["a.txt", "pic.png"]


def test_a_text_message_stays_direct(env):  # noqa: F811
    w = env.open(recorder())
    send(w, "hi")
    assert w.tab.running and not w.tab.sending
    idle(w)


# --- abandoned files

def test_an_abandoned_tray_leaves_no_chat_and_no_copy(env, src):  # noqa: F811
    w = env.open()
    add(w, src / "a.txt")
    assert len(unsent(env)) == 1
    w.close()
    wait(lambda: w._ended)
    assert chats(env) == [] and stored(env) == [] and unsent(env) == []


def test_a_closed_tab_gives_its_files_back(env, src):  # noqa: F811
    w = env.open(recorder())
    add(w, src / "a.txt")
    w.close_tab(w.tab)
    settle(w)
    assert "unsent" in w.new_button.text() and chats(env) == []
    w.new_chat()
    assert names(w.tab) == ["a.txt"] and len(w.tab.composer.tray.chips()) == 1
    enter(w)
    assert w.store.read(w.tab.conv_id).turns[0].files == ["a.txt"]


def test_a_tab_that_closes_during_the_work_keeps_the_result(env, src, held_stage):  # noqa: F811
    w = env.open()
    w.tab.add_files([src / "a.txt", src / "bad.bin"])
    w.close_tab(w.tab)
    held_stage.set()
    settle(w)
    w.new_chat()
    assert names(w.tab) == ["a.txt"]
    assert any("bad.bin" in x for x in labels(w))


def test_a_deleted_chat_removes_its_unsent_files(env, src, monkeypatch):  # noqa: F811
    ids = make(env, "one")
    asked = []
    monkeypatch.setattr(sidebar, "confirm_delete", lambda _p, _t, d: asked.append(d) or True)
    w = env.open()
    add(w, src / "a.txt")
    w.delete_chat(ids[0])
    settle(w)
    settle(w)
    assert asked == [True] and unsent(env) == [] and not txt(env, ids[0]).exists()


def test_the_next_start_removes_old_copies_but_not_those_of_a_running_app(env, src):  # noqa: F811
    old = env.root / "unsent" / "s-old"
    old.mkdir(parents=True)
    (old / "lock").write_text("")
    (old / "x.txt").write_text("x")
    w = env.open()
    settle(w)
    assert not old.exists()
    add(w, src / "a.txt")
    other = env.open()
    settle(other)
    assert [p.name for p in unsent(env)] == ["a.txt"]


# --- local switch

@pytest.fixture
def local(env):  # noqa: F811
    def go(stream=None):
        SettingsStore(env.root).save_endpoints((LocalEndpoint("Desk", URL, "ollama"),))
        found = DiscoveryResult((LocalModel("Desk", URL, "ollama", "eye"),
                                 LocalModel("Desk", URL, "ollama", "blind")), {})
        w = env.open(stream or recorder(), options={"discover": lambda _e: found})
        w.refresh_button.click()
        wait(lambda: not w.refresh.running())
        pick(w, "eye")
        return w
    return go


def pick(w, name):
    w.tab.provider.setCurrentIndex(w.tab.provider.findData("local"))
    w.tab.model.setCurrentIndex(w.tab.model.findData(name))


def test_the_switch_is_for_the_exact_local_model_and_is_saved(env, local):  # noqa: F811
    w = local()
    tab = w.tab
    assert tab.vision_part.isVisible() and tab.vision.text() == "Off"
    assert tab.vision.accessibleName() == "Can read images"
    tab.vision.click()
    settle(w)
    assert tab.vision.text() == "On" and tab.spec().vision
    assert SettingsStore(env.root).load_vision() == {(URL, "eye")}
    pick(w, "blind")
    assert tab.vision.text() == "Off" and not tab.spec().vision
    tab.provider.setCurrentIndex(tab.provider.findData("anthropic"))
    assert not tab.vision_part.isVisible()


def test_the_switch_is_read_at_the_start_and_shows_in_each_tab(env, local):  # noqa: F811
    SettingsStore(env.root).save_vision(URL, "eye", True)
    w = local()
    first = w.tab
    assert first.vision.isChecked()
    w.new_chat()
    assert w.tab is not first
    pick(w, "eye")
    w.tab.vision.click()
    settle(w)
    assert first.vision.text() == "Off"


def test_a_failed_switch_goes_back_and_shows_the_error(env, local, monkeypatch):  # noqa: F811
    w = local()

    def bad(*_):
        raise OSError("disk is full")
    monkeypatch.setattr(w.settings, "save_vision", bad)
    w.tab.vision.click()
    settle(w)
    assert w.tab.vision.text() == "Off" and not w.tab.spec().vision
    assert "disk is full" in w.notices.text("vision")


def test_an_image_needs_the_switch(env, src, local):  # noqa: F811
    stream = recorder()
    w = local(stream)
    add(w, src / "pic.png")
    enter(w)
    assert "cannot read images" in w.tab.notices.text("send") and names(w.tab) == ["pic.png"]
    w.tab.vision.click()
    settle(w)
    enter(w)
    assert stream.seen[0][1]["spec"].vision and names(w.tab) == []


# --- layout

@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("size", [8, 10, 16])
def test_no_text_is_cut_with_a_tray(env, src, local, size, split):  # noqa: F811
    w = local()
    long = src / ("a_long_file_name_" * 6 + ".txt")
    long.write_text("x", encoding="utf-8")
    add(w, long, src / "bad.bin")
    enter(w)
    add(w, src / "pic.png", src / "doc.pdf", long, src / "a.txt")
    if split:
        w.split_button.click()
    w.show_font(size)
    for width, height in ((1100, 700), (100, 100)):
        for _ in range(4):
            w.resize(width, height)
            calm()
        assert not cut(w)
        for tab in (t for t in w._tabs if t.isVisible()):
            assert tab.bar.rows() <= bars.MAX_ROWS
            tray = tab.composer.tray
            if tray.isVisible():
                assert tray.widget().width() <= tray.viewport().width()
                assert tray.viewport().height() >= tray.chips()[0].height()
                assert tray.chips()[0].width() == theme.px(theme.CHIP_WIDTH)
        assert w.height() <= max(height, 900)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("size", [8, 10, 16])
def test_the_message_hint_is_not_cut(env, size, split):  # noqa: F811
    full = "Message. Enter sends. Shift+Enter adds a line."
    w = env.open()
    if split:
        w.split_button.click()
    w.show_font(size)
    for width in (100, 2400, 100):
        for _ in range(4):
            w.resize(width, 700)
            calm()
        for edit in (t.composer.edit for t in w._tabs if t.isVisible()):
            hint = edit.placeholderText()
            area = edit.viewport().rect().adjusted(4, 4, -4, 0)
            need = edit.fontMetrics().boundingRect(area.adjusted(0, 0, 0, 10000),
                                                   Qt.TextFlag.TextWordWrap, hint)
            assert need.width() <= area.width() and need.height() <= area.height()
            assert hint.startswith("Message") and full in (hint, edit.toolTip())
            if width > 100:  # the full hint has space here
                assert (hint, edit.toolTip()) == (full, "")


def test_the_badge_shows_again_in_a_full_top_bar(env):  # noqa: F811
    w = env.open(finishing("x"))
    send(w, "hi")
    idle(w)
    w.show_font(16)
    for _ in range(4):
        w.resize(100, 100)
        calm()
    assert not cut(w) and w.badge.text() == ""
    w.badge.setText("1 running")
    calm()
    assert not cut(w) and w.badge.width() >= w.badge.minimumSizeHint().width()
    assert not w.badge.geometry().intersects(w.meter.geometry())


def test_open_chips_follow_the_font(env, src):  # noqa: F811
    w = env.open()
    add(w, src / "pic.png")
    chip = w.tab.composer.tray.chips()[0]
    before = chip.width()
    w.show_font(16)
    calm()
    assert chip.width() > before and chip.name.font().pointSize() == 16


def test_tab_key_reaches_the_remove_buttons(env, src):  # noqa: F811
    w = env.open()
    add(w, src / "pic.png", src / "a.txt")
    w.activateWindow()
    chips = w.tab.composer.tray.chips()
    widget, seen = w.tab.composer.edit, []
    for _ in range(400):
        widget = widget.nextInFocusChain()
        if widget in (chips[0].remove, chips[1].remove, w.tab.composer.edit):
            seen.append(widget)
    assert seen[:3] == [chips[0].remove, chips[1].remove, w.tab.composer.edit]
    chips[0].remove.setFocus()
    chips[0].remove.click()
    assert w.tab.composer.tray.chips()[0].remove.hasFocus()
    chips[1].remove.click()
    assert w.tab.composer.edit.hasFocus()
