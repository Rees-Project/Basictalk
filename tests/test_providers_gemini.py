"""Tests for the Gemini generateContent adapter. Offline: a loopback server or a fake client.

No test calls the Gemini API. An autouse fixture fails a test that builds a client
for the real host. The key below is a fake key.
"""
from __future__ import annotations

import base64
import importlib.util
import json
import math
import threading
from decimal import Decimal
from typing import Any

import httpx2
import pytest

from app.core.costs import Usage
from app.core.providers import ProviderError, StreamCancel, StreamResult, stream_chat
from app.core.providers import gemini_adapter
from app.core.providers.base import (
    ERROR_API,
    ERROR_BAD_KEY,
    ERROR_BAD_REQUEST,
    ERROR_CANCELLED,
    ERROR_NETWORK,
    ERROR_OVERLOADED,
    ERROR_RATE_LIMIT,
    STOP_MAX_TOKENS,
    STOP_REFUSAL,
    Message,
    make_turns,
)
from app.core.registry import Registry, parse_registry
from app.core.storage import ConversationStore, ReplayTurn
from tests import loopback_server
from tests.loopback_server import LoopbackServer, Reply

TEST_KEY = "test-key-not-real-0001"
NEON = "gemini-4-neon"
HYDROGEN = "gemini-4-hydrogen"
REAL_NEW_CLIENT = gemini_adapter.new_client
SIG_A = base64.b64encode(b"\x00\xffsig-one").decode("ascii")  # bytes with high bit set
SIG_B = base64.b64encode(b"sig-two").decode("ascii")
USAGE = {
    "promptTokenCount": 1000, "cachedContentTokenCount": 400, "candidatesTokenCount": 200,
    "thoughtsTokenCount": 50, "totalTokenCount": 1250,
}
ENV_BAD = {
    "GOOGLE_API_KEY": "env-key-bad-1", "GEMINI_API_KEY": "env-key-bad-2",
    "GOOGLE_GENAI_USE_VERTEXAI": "true", "GOOGLE_GENAI_USE_ENTERPRISE": "true",
    "GOOGLE_CLOUD_PROJECT": "bad-project", "GOOGLE_CLOUD_LOCATION": "us-central1",
    "GOOGLE_GENAI_API_VERSION": "v2beta", "GOOGLE_GEMINI_BASE_URL": "https://evil.example/",
    "GOOGLE_VERTEX_BASE_URL": "https://evil.example/", "GOOGLE_GENAI_CLIENT_MODE": "replay",
    "GOOGLE_GENAI_REPLAY_ID": "missing", "GOOGLE_GENAI_HTTP_CLIENT": "httpx2",
}


def _doc(provider_model: str, **prices: Any) -> dict[str, Any]:
    base = {
        "provider": "google", "id": provider_model, "label": provider_model,
        "input_per_mtok": 3.0, "output_per_mtok": 15.0, "cache_read_per_mtok": 0.15,
        "cache_write_per_mtok": {}, "price_tiers": [], "efforts": ["low", "medium", "high", "xhigh"],
        "default_effort": "high", "thinking_always_on": True,
    }
    base.update(prices)
    return base


@pytest.fixture
def registry() -> Registry:
    doc = {"models": [_doc(NEON), _doc(HYDROGEN, input_per_mtok=1.5, output_per_mtok=7.5,
                                      cache_read_per_mtok=0.075)]}
    return parse_registry(json.dumps(doc), "test-models.json")


@pytest.fixture
def spec(registry):
    return registry.get("google", NEON)


@pytest.fixture(autouse=True)
def no_real_client(monkeypatch):
    """Fail a test that reaches the fixed Google host. Tests pass a loopback client instead."""

    def refuse(api_key):
        raise AssertionError("a test must pass a loopback client")

    monkeypatch.setattr(gemini_adapter, "new_client", refuse)


_send_json_reply = loopback_server._send


def _send_gemini_stream(handler, reply: Reply) -> None:
    """Send the events as ``data:`` lines only, as Gemini does. JSON replies use the shared sender.

    The shared sender adds an ``event:`` line and a ``[DONE]`` line. The Gemini SDK
    reads only ``data:`` lines and does not expect ``[DONE]``.
    """
    if reply.events is None:
        _send_json_reply(handler, reply)
        return
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()
    for _name, data in reply.events:
        loopback_server._chunk(handler, f"data: {json.dumps(data)}\n\n")
    if reply.hold is not None:
        reply.hold.wait(loopback_server.WAIT_LIMIT_S)
    handler.wfile.write(b"0\r\n\r\n")
    handler.wfile.flush()


@pytest.fixture(autouse=True)
def gemini_sse(monkeypatch):
    monkeypatch.setattr(loopback_server, "_send", _send_gemini_stream)


def _chunk(parts=None, finish=None, usage=None, model=NEON):
    candidate: dict[str, Any] = {"index": 0}
    if parts is not None:
        candidate["content"] = {"role": "model", "parts": parts}
    if finish is not None:
        candidate["finishReason"] = finish
    doc: dict[str, Any] = {"candidates": [candidate], "modelVersion": model}
    if usage is not None:
        doc["usageMetadata"] = usage
    return ("message", doc)


def _run(loop: LoopbackServer, spec, *, turns=None, effort="high", on_delta=None, cancel=None,
         registry=None, system_prompt=""):
    client, transport = gemini_adapter._build_client(TEST_KEY, loop.url)
    try:
        return stream_chat(
            turns or [ReplayTurn("user", "hi", None)], spec=spec, api_key=TEST_KEY,
            system_prompt=system_prompt, effort=effort, cancel=cancel, on_delta=on_delta,
            registry=registry, client=client,
        )
    finally:
        transport.close()


def _body(turns, spec, effort="high", system_prompt=""):
    """Return the JSON body that the SDK sent, using a loopback server."""
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "ok"}], "STOP")])]
        _run(loop, spec, turns=turns, effort=effort, system_prompt=system_prompt)
        return loop.last.body


# --- request building -----------------------------------------------------------------

@pytest.mark.parametrize("effort, level", [
    ("low", "LOW"), ("medium", "MEDIUM"), ("high", "HIGH"), ("xhigh", "XHIGH"),
])
def test_each_effort_sends_its_thinking_level(spec, effort, level):
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "ok"}], "STOP")])]
        _run(loop, spec, effort=effort)
        config = loop.last.body["generationConfig"]["thinkingConfig"]
    # The SDK writes the thinking fields in snake_case. The vendor JSON parser accepts that form.
    assert config == {"include_thoughts": True, "thinking_level": level}


def test_the_request_never_sends_a_thinking_budget(spec):
    body = _body([ReplayTurn("user", "hi", None)], spec)
    assert "thinking_budget" not in json.dumps(body)
    assert "thinkingBudget" not in json.dumps(body)


def test_off_and_unlisted_efforts_are_refused(spec):
    turns = [ReplayTurn("user", "hi", None)]
    for effort in ("off", "minimal"):
        with pytest.raises(ValueError):
            gemini_adapter.build_params(turns, spec, system_prompt="", prompt_caching=False, effort=effort)


def test_system_prompt_and_roles_are_sent(spec):
    turns = [ReplayTurn("user", "A", None), ReplayTurn("assistant", "B", None),
             ReplayTurn("user", "C", None)]
    body = _body(turns, spec, system_prompt="Be brief.")
    assert body["systemInstruction"]["parts"][0]["text"] == "Be brief."
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["contents"][1]["parts"] == [{"text": "B"}]


def test_the_key_is_a_header_and_never_part_of_the_url(spec):
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "ok"}], "STOP")])]
        _run(loop, spec)
        request = loop.last
    assert request.headers["x-goog-api-key"] == TEST_KEY
    assert TEST_KEY not in request.path
    assert "key=" not in request.path


def test_attachments_are_refused():
    with pytest.raises(ValueError, match="attachments"):
        gemini_adapter._wire_parts(Message(role="user", text="x", attachments=("image",)))


# --- streamed output ------------------------------------------------------------------

def test_text_and_thinking_are_streamed_in_order(spec):
    deltas: list[tuple[str, str]] = []
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[
            _chunk([{"text": "Plan", "thought": True}]),
            _chunk([{"text": "He"}]),
            _chunk([{"text": "llo"}], "STOP", USAGE),
        ])]
        result = _run(loop, spec, on_delta=lambda kind, text: deltas.append((kind, text)))
    assert deltas == [("thinking", "Plan"), ("text", "He"), ("text", "llo")]
    assert result.text == "Hello"
    assert result.thinking == "Plan"
    assert result.partial is False
    assert result.stop_reason == "STOP"


def test_usage_is_exact_and_output_adds_thoughts(spec):
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "ok"}], "STOP", USAGE)])]
        result = _run(loop, spec)
    assert result.usage == Usage(uncached_input=600, cache_read=400, output=250)
    assert result.estimated is False
    assert result.cost_usd == Decimal("0.00561")  # 600*3 + 400*0.15 + 250*15, per million


def test_a_reply_with_no_usage_has_no_cost_and_is_estimated(spec):
    text = "abcdefghij"  # 10 characters
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": text}], "STOP")])]
        result = _run(loop, spec)
    assert result.estimated is True
    assert result.cost_usd is None
    assert result.usage.output == math.ceil(len(text) / 4)


def test_usage_whose_counts_do_not_add_up_is_estimated(spec):
    bad = dict(USAGE, totalTokenCount=9999)
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "ok"}], "STOP", bad)])]
        result = _run(loop, spec)
    assert result.estimated is True
    assert result.cost_usd is None


def test_an_unknown_replied_model_has_no_cost_and_a_known_one_is_priced(spec, registry):
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "ok"}], "STOP", USAGE, model="gemini-4-neon-001")])]
        unknown = _run(loop, spec, registry=registry)
    assert unknown.cost_usd is None
    assert unknown.estimated is False
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "ok"}], "STOP", USAGE, model=HYDROGEN)])]
        known = _run(loop, spec, registry=registry)
    assert known.replied_model == HYDROGEN
    assert known.cost_usd == Decimal("600") * Decimal("1.5") / 10**6 + Decimal("400") * Decimal("0.075") / 10**6 \
        + Decimal("250") * Decimal("7.5") / 10**6


def test_a_partial_reply_has_no_cost_and_no_raw_content(spec):
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "Hi"}], None, USAGE)])]  # no finish reason
        result = _run(loop, spec)
    assert result.partial is True
    assert result.error_kind == ERROR_NETWORK
    assert result.text == "Hi"
    assert result.cost_usd is None
    assert result.raw_content is None


def test_max_tokens_maps_to_the_app_stop_reason(spec):
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "cut"}], "MAX_TOKENS", USAGE)])]
        result = _run(loop, spec)
    assert result.stop_reason == STOP_MAX_TOKENS
    assert result.text == "cut"


def test_a_safety_finish_without_text_shows_a_refusal(spec):
    deltas: list[tuple[str, str]] = []
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk(None, "SAFETY", USAGE)])]
        result = _run(loop, spec, on_delta=lambda kind, text: deltas.append((kind, text)))
    assert result.stop_reason == STOP_REFUSAL
    assert "refused" in result.text and "SAFETY" in result.text
    assert deltas == [("text", result.text)]
    assert result.partial is False


def test_a_safety_finish_keeps_the_text_that_arrived(spec):
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "partial answer"}], "SAFETY", USAGE)])]
        result = _run(loop, spec)
    assert result.stop_reason == STOP_REFUSAL
    assert result.text == "partial answer"


def test_a_blocked_prompt_is_a_refusal_with_visible_text_and_no_error(spec):
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[
            ("message", {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}, "modelVersion": NEON}),
        ])]
        result = _run(loop, spec)
    assert result.stop_reason == STOP_REFUSAL
    assert "PROHIBITED_CONTENT" in result.text
    assert result.partial is False
    assert result.error_kind is None


def test_empty_candidates_and_missing_content_do_not_crash(spec):
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[
            ("message", {"candidates": [], "modelVersion": NEON}),
            ("message", {"candidates": [{"index": 0}], "modelVersion": NEON}),
            ("message", {"candidates": [{"index": 0, "content": {"role": "model"}, "finishReason": "STOP"}]}),
        ])]
        result = _run(loop, spec)
    assert result.text == ""
    assert result.stop_reason == "STOP"
    assert result.partial is False


@pytest.mark.filterwarnings("ignore:.*is not a valid FinishReason")
def test_an_unknown_finish_reason_passes_through(spec):
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "ok"}], "NEW_VENDOR_REASON", USAGE)])]
        result = _run(loop, spec)
    assert result.stop_reason == "NEW_VENDOR_REASON"


# --- raw content and replay -----------------------------------------------------------

def test_signatures_and_text_survive_save_and_replay_unchanged(tmp_path, spec):
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[
            _chunk([{"text": "Thinking", "thought": True, "thoughtSignature": SIG_A}]),
            _chunk([{"text": "Hel"}]),
            _chunk([{"text": "lo"}]),
            _chunk([{"text": "", "thoughtSignature": SIG_B}], "STOP", USAGE),
        ])]
        result = _run(loop, spec)
    expected = [
        {"type": "gemini_part", "part": {"text": "Thinking", "thought": True, "thought_signature": SIG_A}},
        {"type": "gemini_part", "part": {"text": "Hello"}},
        {"type": "gemini_part", "part": {"text": "", "thought_signature": SIG_B}},
    ]
    assert result.raw_content == expected
    assert json.loads(json.dumps(result.raw_content)) == expected

    store = ConversationStore(tmp_path / "data")
    conv = store.create(provider="google", model=NEON, effort="high").id
    store.append_turns(conv, make_turns(result, user_text="hi"))
    turns = store.replay(conv, "google", NEON)
    assert turns[1].raw_content == expected

    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "ok"}], "STOP")])]
        _run(loop, spec, turns=turns + [ReplayTurn("user", "again", None)])
        contents = loop.last.body["contents"]
    assert contents[1]["role"] == "model"
    assert contents[1]["parts"] == [
        {"text": "Thinking", "thought": True, "thoughtSignature": SIG_A},
        {"text": "Hello"},
        {"text": "", "thoughtSignature": SIG_B},
    ]


def test_a_foreign_raw_block_is_never_sent(spec):
    foreign = [
        {"type": "text", "text": "from another provider", "citations": ["secret-cite"]},
        {"type": "thinking", "thinking": "secret-thought", "signature": "secret-sig"},
    ]
    turns = [ReplayTurn("user", "A", None),
             ReplayTurn("assistant", "from another provider", foreign),
             ReplayTurn("user", "B", None)]
    body = _body(turns, spec)
    wire = json.dumps(body)
    assert "secret" not in wire
    assert body["contents"][1]["parts"] == [{"text": "from another provider"}]


def test_an_openai_reasoning_block_is_never_sent(spec):
    foreign = [{"type": "reasoning", "encrypted_content": "enc-blob"},
               {"type": "message", "content": [{"type": "output_text", "text": "x"}]}]
    turns = [ReplayTurn("user", "A", None), ReplayTurn("assistant", "plain", foreign),
             ReplayTurn("user", "B", None)]
    body = _body(turns, spec)
    assert "enc-blob" not in json.dumps(body)
    assert body["contents"][1]["parts"] == [{"text": "plain"}]


# --- errors ---------------------------------------------------------------------------

def _error_reply(status: int, message: str) -> Reply:
    body = json.dumps({"error": {"code": status, "message": message, "status": "ERR"}}).encode()
    return Reply(status=status, body=body, headers={"Content-Type": "application/json"})


@pytest.mark.parametrize("status, kind, shows_detail", [
    (400, ERROR_BAD_REQUEST, True),
    (401, ERROR_BAD_KEY, False),
    (403, ERROR_BAD_KEY, False),
    (404, ERROR_BAD_REQUEST, True),
    (429, ERROR_RATE_LIMIT, False),
    (500, ERROR_API, True),
    (503, ERROR_OVERLOADED, False),
])
def test_an_error_before_output_raises_the_mapped_kind(spec, status, kind, shows_detail):
    with LoopbackServer() as loop:
        loop.replies = [_error_reply(status, "provider detail text")]
        with pytest.raises(ProviderError) as info:
            _run(loop, spec)
    assert info.value.kind == kind
    assert ("provider detail text" in info.value.message) is shows_detail
    assert TEST_KEY not in info.value.message


def test_a_provider_message_that_echoes_the_key_is_cleaned(spec):
    with LoopbackServer() as loop:
        loop.replies = [_error_reply(400, f"bad key {TEST_KEY} here")]
        with pytest.raises(ProviderError) as info:
            _run(loop, spec)
    assert TEST_KEY not in info.value.message
    assert "[key removed]" in info.value.message


def test_no_sdk_retry_happens_on_a_503(spec):
    with LoopbackServer() as loop:
        loop.replies = [_error_reply(503, "busy")]
        with pytest.raises(ProviderError) as info:
            _run(loop, spec)
    assert info.value.kind == ERROR_OVERLOADED
    assert loop.count == 1


def test_an_error_after_output_is_a_partial_result(spec):
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[
            _chunk([{"text": "Hi"}]),
            ("message", {"error": {"code": 500, "message": "boom", "status": "INTERNAL"}}),
        ])]
        result = _run(loop, spec)
    assert result.partial is True
    assert result.error_kind == ERROR_API
    assert result.text == "Hi"
    assert result.cost_usd is None


def test_a_redirect_is_not_followed(spec):
    with LoopbackServer() as loop:
        loop.replies = [Reply(status=302, body=b"", headers={"Location": loop.url + "/elsewhere"})]
        with pytest.raises(ProviderError):
            _run(loop, spec)
        paths = [r.path for r in loop.requests]
    assert len(paths) == 1
    assert "/elsewhere" not in paths[0]


def test_a_connection_error_is_a_network_error(spec):
    client, transport = gemini_adapter._build_client(TEST_KEY, "http://127.0.0.1:9")
    try:
        with pytest.raises(ProviderError) as info:
            stream_chat([ReplayTurn("user", "hi", None)], spec=spec, api_key=TEST_KEY,
                        effort="high", client=client)
    finally:
        transport.close()
    assert info.value.kind == ERROR_NETWORK


def test_an_empty_key_is_refused_before_any_request(spec):
    with pytest.raises(ProviderError) as info:
        stream_chat([ReplayTurn("user", "hi", None)], spec=spec, api_key="", effort="high")
    assert info.value.kind == ERROR_BAD_KEY


# --- cancel ---------------------------------------------------------------------------

def _run_in_thread(target):
    box: dict[str, Any] = {}

    def work():
        try:
            box["result"] = target()
        except BaseException as exc:  # reported to the test below
            box["error"] = exc

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread, box


def test_a_cancel_mid_stream_stops_a_blocked_read(spec):
    first_delta = threading.Event()
    release = threading.Event()
    cancel = StreamCancel()
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "start"}])], hold=release)]
        thread, box = _run_in_thread(lambda: _run(
            loop, spec, cancel=cancel,
            on_delta=lambda kind, text: first_delta.set()))
        assert first_delta.wait(10)
        cancel.cancel()
        thread.join(5)
        release.set()
    assert not thread.is_alive(), "the blocked read did not stop after cancel"
    assert "error" not in box
    result: StreamResult = box["result"]
    assert result.partial is True
    assert result.error_kind == ERROR_CANCELLED
    assert result.text == "start"
    assert result.cost_usd is None


def test_a_cancel_before_the_headers_stops_the_call(spec):
    cancel = StreamCancel()
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "late"}], "STOP")], delay_s=5)]
        timer = threading.Timer(0.3, cancel.cancel)
        timer.start()
        try:
            thread, box = _run_in_thread(lambda: _run(loop, spec, cancel=cancel))
            thread.join(5)
        finally:
            timer.cancel()
    assert not thread.is_alive(), "the call waited for the headers after cancel"
    assert "error" not in box
    assert box["result"].error_kind == ERROR_CANCELLED
    assert box["result"].partial is True


def test_a_cancel_before_the_start_sends_nothing(spec):
    cancel = StreamCancel()
    cancel.cancel()
    with LoopbackServer() as loop:
        result = _run(loop, spec, cancel=cancel)
        assert loop.count == 0
    assert result.error_kind == ERROR_CANCELLED
    assert result.partial is True


# --- environment isolation ------------------------------------------------------------

@pytest.fixture
def real_client(monkeypatch):
    monkeypatch.setattr(gemini_adapter, "new_client", REAL_NEW_CLIENT)


def test_the_environment_cannot_change_the_key_host_mode_or_redirects(monkeypatch, tmp_path, real_client):
    for name, value in ENV_BAD.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("GOOGLE_GENAI_REPLAYS_DIRECTORY", str(tmp_path))
    client, transport = gemini_adapter.new_client(TEST_KEY)
    try:
        api = client._api_client
        assert type(api).__name__ == "BaseApiClient"
        assert api.vertexai is False
        assert api.api_key == TEST_KEY
        assert api.project is None
        assert api.location is None
        assert api._http_options.base_url == gemini_adapter.API_URL
        assert api._http_options.api_version == "v1beta"
        assert api._httpx_client is transport
        assert transport.follow_redirects is False
        assert isinstance(transport, httpx2.Client)
        debug = client._debug_config
        assert (debug.client_mode, debug.replays_directory, debug.replay_id) == (None, None, None)
        headers = api._http_options.headers
        assert headers["x-goog-api-key"] == TEST_KEY
        assert [k for k in headers if "key" in k.lower()] == ["x-goog-api-key"]
    finally:
        transport.close()


def test_the_retry_setting_is_one_attempt(monkeypatch, real_client):
    client, transport = gemini_adapter.new_client(TEST_KEY)
    try:
        assert client._api_client._http_options.retry_options.attempts == 1
    finally:
        transport.close()


def test_an_httpx_backend_request_without_the_package_is_refused(monkeypatch, real_client):
    if importlib.util.find_spec("httpx") is not None:
        pytest.skip("httpx is installed here, so the SDK can start with that backend")
    monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", "httpx")
    with pytest.raises(ImportError):
        gemini_adapter.new_client(TEST_KEY)


def test_no_key_appears_in_a_repr_or_a_result(spec):
    client, transport = gemini_adapter._build_client(TEST_KEY, "http://127.0.0.1:9")
    try:
        assert TEST_KEY not in repr(client) and TEST_KEY not in repr(client._api_client)
        assert TEST_KEY not in repr(transport)
    finally:
        transport.close()
    with LoopbackServer() as loop:
        loop.replies = [Reply(events=[_chunk([{"text": "ok"}], "STOP", USAGE)])]
        result = _run(loop, spec)
    assert TEST_KEY not in repr(result)


def test_a_client_built_by_the_module_is_closed_with_its_transport(spec):
    client, transport = gemini_adapter._build_client(TEST_KEY, "http://127.0.0.1:9")
    assert gemini_adapter._transport_of(client) is transport
    assert gemini_adapter._transport_of(object()) is None
