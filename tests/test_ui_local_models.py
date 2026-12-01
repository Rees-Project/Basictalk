"""Offline tests of the local models in the window. A loopback server or a fake is the server."""
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from app import main as main_module
from app.core.providers import local_adapter, stream_chat
from app.core.providers.local_models import DiscoveryResult, LocalModel, discover_local_models
from app.core.registry import LocalEndpoint
from app.core.settings import SettingsStore
from app.core.storage import ConversationStore
from app.core.workers import StreamBusyError
from app.ui.local_models import LocalRef, LocalRefresh, result_text
from tests.loopback_server import LoopbackServer, Reply
from tests.test_main_window import (KEY, REGISTRY, SONNET, env, idle, qapp,  # noqa: F401
                                    send, wait)
from tests.test_providers_local import _chunk
from tests.test_workers import reply

A = LocalEndpoint("Desk", "http://127.0.0.1:1/v1", "ollama")
B = LocalEndpoint("Lab", "http://127.0.0.1:2/v1", "local")
STATIC = next(m for m in REGISTRY.models if m.provider == "local")


def model(endpoint, name):
    return LocalModel(endpoint.name, endpoint.base_url, endpoint.api_key, name)


def found(*models, **errors):
    return DiscoveryResult(tuple(models), errors)


class Fake:
    """A discovery that returns the next result. A held one waits for the gate."""

    def __init__(self, *results):
        self.results, self.calls, self.threads = list(results), [], []
        self.gate = threading.Event()
        self.gate.set()

    def __call__(self, endpoints):
        self.calls.append(endpoints)
        self.threads.append(threading.current_thread())
        self.gate.wait(20)
        result = self.results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def start(env):  # noqa: F811
    def go(fake, stream=None, endpoints=(A, B), key=False):
        SettingsStore(env.root).save_endpoints(endpoints)
        if isinstance(fake, Fake):
            env.gates.append(fake.gate)
        return env.open(stream or (lambda *a, **k: reply("x")), key=key,
                        options={"discover": fake,
                                 "providers": frozenset({"anthropic", "local"})})
    return go


def refresh(w):
    w.refresh_button.click()
    wait(lambda: not w.refresh.running())


def local(w):
    w.tab.provider.setCurrentIndex(w.tab.provider.findData("local"))


def names(w):
    return [w.tab.model.itemText(i) for i in range(w.tab.model.count())]


def pick(w, text):
    w.tab.model.setCurrentIndex(names(w).index(text))


def recorder():
    out = []

    def stream(turns, **kwargs):
        out.append(kwargs)
        return reply("x")
    return out, stream


# --- providers and keys

def test_injected_providers(start):
    w = start(Fake())
    texts = {w.tab.provider.itemData(i): w.tab.provider.itemText(i)
             for i in range(w.tab.provider.count())}
    assert texts["local"] == "Local"
    assert texts["openai"] == "OpenAI (not ready)"


def test_local_reads_no_key_and_sends_no_cloud_key(start, env, monkeypatch):  # noqa: F811
    for name in ("anthropic", "openai"):
        env.secrets.save_key(name, KEY)
    seen, stream = recorder()
    w = start(Fake(), stream)
    asked = []
    monkeypatch.setattr(env.secrets, "get_key", lambda p: asked.append(p) or KEY)
    local(w)
    send(w, "hi")
    idle(w)
    assert asked == []
    assert seen[0]["api_key"] == ""
    assert w.tab._cards[-1].state == "complete"


def test_cloud_still_needs_a_key(start):
    w = start(Fake())
    send(w, "hi")
    assert "No Anthropic API key" in w.tab.notices.text("send")


def test_local_failure_text_is_readable(start, monkeypatch):
    w = start(Fake())
    local(w)

    def busy(_request):
        raise StreamBusyError("The chat is busy.")
    monkeypatch.setattr(w.manager, "start_stream", busy)
    send(w, "hi")
    assert w.tab.notices.text("send") == "Not sent. The chat is busy."


# --- refresh

def test_refresh_uses_the_saved_endpoints_off_the_ui_thread(start):
    fake = Fake(found(model(A, "qwen3")))
    w = start(fake)
    refresh(w)
    assert fake.calls == [(A, B)]
    assert fake.threads[0] is not threading.main_thread()
    assert w.notices.text("local-models") == "Local models found: 1."


def test_refresh_uses_endpoints_saved_in_this_session(start):
    fake = Fake(found())
    w = start(fake)
    w._save_endpoints([B])
    refresh(w)
    assert fake.calls == [(B,)]


def test_no_refresh_before_a_click(start):
    fake = Fake()
    start(fake)
    assert fake.calls == []


def test_one_refresh_at_a_time_and_jobs_do_not_wait(start):
    fake = Fake(found(), found())
    fake.gate.clear()
    w = start(fake)
    w.refresh_button.click()
    assert not w.refresh_button.isEnabled()
    assert "Refreshing" in w.refresh_button.text()
    w.refresh_local()
    done = []
    w.jobs.submit(lambda: 1, lambda *a: done.append(a))
    wait(lambda: done)
    assert len(fake.calls) == 1 and w.refresh.running()
    fake.gate.set()
    wait(lambda: not w.refresh.running())
    assert w.refresh_button.isEnabled()
    refresh(w)
    assert len(fake.calls) == 2


def test_close_does_not_wait_for_a_refresh(start):
    fake = Fake(found(model(A, "late")))
    fake.gate.clear()
    w = start(fake)
    w.refresh_button.click()
    wait(lambda: fake.calls)
    assert w.close()
    assert not w.refresh.running()
    fake.gate.set()
    fake.threads[0].join(5)
    assert w.catalog.labels().keys() == {LocalRef(STATIC.base_url, STATIC.id)}


def test_a_deleted_refresh_is_safe():
    fake = Fake(found())
    fake.gate.clear()
    item = LocalRefresh(fake)
    item.start(())
    wait(lambda: fake.threads)
    del item
    fake.gate.set()
    fake.threads[0].join(5)
    assert not fake.threads[0].is_alive()


PROCESS = """
import sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from app import main
from app.core.providers.local_models import THREAD_PREFIX
from app.ui import main_window
gate = threading.Event()
def slow(endpoints):
    ThreadPoolExecutor(1, thread_name_prefix=THREAD_PREFIX).submit(gate.wait, 300).result()
app = QApplication([])
main.apply_theme(app)
w = main_window.MainWindow(main.load_registry(), Path(sys.argv[1]), discover=slow)
def go():
    w.refresh_local()
    QTimer.singleShot(300, w.close)
w.closed.connect(lambda: app.exit(0))
w.show()
QTimer.singleShot(300, go)
code = app.exec()
assert main.probe_runs()
print("closed")
main.leave(code)
"""


def test_the_process_ends_while_a_probe_hangs(tmp_path):
    done = subprocess.run([sys.executable, "-c", PROCESS, str(tmp_path / "data")], timeout=60,
                          cwd=Path(main_module.__file__).parents[1], capture_output=True, text=True,
                          env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert (done.returncode, done.stdout.strip()) == (0, "closed"), done.stderr


# --- result

def test_result_shows_the_failed_servers(start):
    w = start(Fake(found(model(A, "qwen3"), Lab="no answer within 3 seconds")))
    refresh(w)
    text = w.notices.text("local-models")
    assert "found: 1." in text and "Lab: no answer within 3 seconds." in text


def test_crash_of_the_discovery_is_shown_and_keeps_the_list(start):
    w = start(Fake(found(model(A, "qwen3")), RuntimeError("secret")))
    refresh(w)
    refresh(w)
    assert "not refreshed. RuntimeError" in w.notices.text("local-models")
    local(w)
    assert "Desk: qwen3" in names(w)


def test_result_text_limits():
    errors = {f"{'n' * 60}{i}": "no answer" for i in range(9)}
    text, problem = result_text(0, DiscoveryResult((), errors), False)
    assert problem and "4 more." in text and "n" * 41 not in text
    assert result_text(0, found(), False)[1]
    assert not result_text(2, found(), False)[1]
    assert "Refresh again" in result_text(2, found(), True)[0]


# --- list

def test_found_models_join_the_list_without_a_change_of_the_selection(start, env):  # noqa: F811
    w = start(Fake(found(model(A, "qwen3"), LocalModel("X", STATIC.base_url, "ollama",
                                                       STATIC.id))))
    local(w)
    refresh(w)
    assert names(w) == [STATIC.label, "Desk: qwen3"]
    assert w.tab.model.currentText() == STATIC.label


def test_a_refresh_saves_nothing_and_keeps_a_cloud_selection(start):
    w = start(Fake(found(model(A, "qwen3"))))
    before = w.tab.settings()
    w.tab.load(w.store.create(title="t", **before).id)
    idle(w)
    refresh(w)
    assert w.tab.settings() == before
    assert not w.tab._dirty


def test_same_id_on_two_servers_goes_to_the_correct_url(start):
    seen, stream = recorder()
    w = start(Fake(found(model(A, "same"), model(B, "same"))), stream)
    local(w)
    refresh(w)
    assert names(w)[1:] == ["Desk: same", "Lab: same"]
    for name, endpoint in (("Lab: same", B), ("Desk: same", A)):
        pick(w, name)
        send(w, "hi")
        idle(w)
        call = seen[-1]
        assert (call["spec"].base_url, call["spec"].id) == (endpoint.base_url, "same")
        assert local_adapter._endpoint_key(call["spec"], call["registry"]) == endpoint.api_key


def test_equal_labels_show_the_url(start):
    twin = LocalEndpoint("Desk", "http://127.0.0.1:3/v1", "local")
    w = start(Fake(found(model(A, "m"), model(twin, "m"))), endpoints=(A, twin))
    local(w)
    refresh(w)
    assert names(w)[1:] == [f"Desk: m ({A.base_url})", f"Desk: m ({twin.base_url})"]


def test_missing_model_is_removed_but_a_selected_one_stays(start):
    both = found(model(A, "one"), model(A, "two"))
    w = start(Fake(both, found(model(A, "new")), both))
    local(w)
    refresh(w)
    pick(w, "Desk: two")
    refresh(w)
    assert names(w) == [STATIC.label, "Desk: new", "Not available: two"]
    assert w.tab.model.currentText() == "Not available: two"
    assert "not available" in w.tab.blocked.text()
    assert not w.tab.composer.send_button.isEnabled()
    send(w, "hi")
    assert w.tab.composer.text() == "hi" and w.tab.conv_id == ""
    refresh(w)
    assert w.tab.model.currentText() == "Desk: two"
    assert w.tab.composer.send_button.isEnabled()


def test_the_same_id_on_another_server_does_not_replace_the_selected_one(start):
    w = start(Fake(found(model(A, "same")), found(model(B, "same"))))
    local(w)
    refresh(w)
    pick(w, "Desk: same")
    refresh(w)
    assert w.tab.local_ref() == LocalRef(A.base_url, "same")
    assert w.tab.spec() is None


def test_a_removed_server_removes_its_models(start):
    w = start(Fake(found(model(A, "one"), model(B, "two"))))
    local(w)
    refresh(w)
    assert "Desk: one" in names(w)
    w._save_endpoints([B])
    assert names(w) == [STATIC.label, "Lab: two"]


def test_a_server_removed_during_the_refresh_adds_nothing(start):
    fake = Fake(found(model(A, "one"), model(B, "two")))
    fake.gate.clear()
    w = start(fake)
    local(w)
    w.refresh_button.click()
    w._save_endpoints([B])
    fake.gate.set()
    wait(lambda: not w.refresh.running())
    assert names(w) == [STATIC.label, "Lab: two"]
    assert "Refresh again" in w.notices.text("local-models")


def test_refresh_during_a_reply(start):
    gate = threading.Event()
    w = start(Fake(found()), lambda *a, **k: gate.wait(10) and reply("x"))
    local(w)
    send(w, "hi")
    refresh(w)
    assert w.tab.running and w.tab.model.currentText() == STATIC.label
    gate.set()
    idle(w)
    assert w.tab._cards[-1].state == "complete"


# --- open again

def saved(env, name):  # noqa: F811
    return ConversationStore(env.root).create(title="t", provider="local", model=name,
                                              effort="off").id


@pytest.mark.parametrize("name", ["qwen3", STATIC.id])
def test_after_restart_the_server_is_not_guessed(start, env, name):  # noqa: F811
    conv = saved(env, name)
    seen, stream = recorder()
    w = start(Fake(found(model(A, name))), stream)
    assert w.tab.model.currentText() == f"Select a server: {name}"
    refresh(w)
    assert w.tab.spec() is None
    assert "does not record the local server" in w.tab.blocked.text()
    send(w, "hi")
    assert seen == []
    assert w.store.read(conv).header.model == name
    pick(w, f"Desk: {name}")
    assert w.tab.composer.send_button.isEnabled()
    send(w, "hi")
    idle(w)
    assert seen[0]["spec"].base_url == A.base_url


def test_in_one_session_a_chat_opens_with_its_server(start):
    w = start(Fake(found(model(A, "same"), model(B, "same"))))
    local(w)
    refresh(w)
    pick(w, "Lab: same")
    send(w, "hi")
    idle(w)
    conv = w.tab.conv_id
    w.new_chat()
    assert w.open_chat(conv)
    idle(w)
    assert w.tab.local_ref() == LocalRef(B.base_url, "same")
    assert w.tab.spec().base_url == B.base_url
    assert w.store.read(conv).header.model == "same"


def test_a_new_chat_draft_keeps_its_server(start, env):  # noqa: F811
    conv = saved(env, "other")
    w = start(Fake(found(model(A, "same"), model(B, "same"))))
    w.new_chat()
    local(w)
    refresh(w)
    pick(w, "Lab: same")
    w.tab.composer.edit.setPlainText("draft")
    w.close_tab(w.tab)
    assert w.open_chat(conv)
    idle(w)
    w.new_chat()
    assert w.tab.local_ref() == LocalRef(B.base_url, "same")


def test_a_saved_server_opens_after_a_restart(start, env):  # noqa: F811
    conv = ConversationStore(env.root).create(provider="local", model="same", effort="off",
                            server_url=B.base_url).id
    seen, stream = recorder()
    w = start(Fake(found(model(A, "same"), model(B, "same"))), stream)
    assert w.open_chat(conv)
    idle(w)
    assert w.tab.local_ref() == LocalRef(B.base_url, "same")
    assert w.tab.spec() is None  # not found yet, so it cannot send
    refresh(w)
    send(w, "hi")
    idle(w)
    assert [s["spec"].base_url for s in seen] == [B.base_url]
    assert w.tab.spec().base_url == B.base_url


def test_a_saved_server_that_is_not_in_settings_gets_no_request(start, env):  # noqa: F811
    conv = ConversationStore(env.root).create(provider="local", model="same", effort="off",
                            server_url="http://evil.example/v1").id
    seen, stream = recorder()
    w = start(Fake(found(model(A, "same"))), stream)
    refresh(w)
    assert w.open_chat(conv)
    idle(w)
    assert w.tab.spec() is None
    send(w, "hi")
    idle(w)
    assert seen == []


def test_the_selection_is_saved_in_the_header(start, env):  # noqa: F811
    conv = saved(env, "same")
    w = start(Fake(found(model(A, "same"))))
    assert w.open_chat(conv)
    idle(w)
    refresh(w)
    pick(w, "Desk: same")
    wait(lambda: w.store.read(conv).header.server_url == A.base_url)
    w.tab.provider.setCurrentIndex(w.tab.provider.findData("anthropic"))
    wait(lambda: w.store.read(conv).header.server_url == "")
    assert w.tab.model.currentData() == SONNET


# --- the real adapter and the real discovery, with a loopback server

@pytest.mark.parametrize("placeholder", ["ollama", "local"])
def test_user_endpoint_from_the_list_to_the_reply(start, env, placeholder):  # noqa: F811
    env.secrets.save_key("openai", KEY)
    with LoopbackServer() as server:
        server.replies = [
            Reply(body=json.dumps({"data": [{"id": "qwen3"}]}).encode()),
            Reply(events=[_chunk({"content": "Hello"}), _chunk(finish="stop")])]
        mine = LocalEndpoint("Mine", server.url + "/v1/", placeholder)
        w = start(discover_local_models, stream_chat, endpoints=(mine,))
        local(w)
        refresh(w)
        pick(w, "Mine: qwen3")
        send(w, "hi")
        idle(w)
        assert w.tab._cards[-1].source_text() == "Hello"
        assert [r.path for r in server.requests] == ["/v1/models", "/v1/chat/completions"]
        for request in server.requests:
            assert request.headers["authorization"] == f"Bearer {placeholder}"
        assert KEY not in repr(server.requests)
