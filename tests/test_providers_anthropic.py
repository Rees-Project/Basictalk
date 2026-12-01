"""Tests for app.core.providers. Offline: a local fake HTTP server replays scripted SSE.

No test calls a real Anthropic API. The fake key below is not a real key.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import dataclass, field
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from pathlib import Path

import anthropic
import pytest

from app.core.providers import ProviderError, StreamCancel, StreamResult, stream_chat
from app.core.providers import anthropic_adapter
from app.core.providers.anthropic_adapter import build_params
from app.core.registry import ModelSpec, parse_registry
from app.core.storage import ReplayTurn
from tests.loopback_server import LoopbackServer, Reply as LoopReply

TEST_KEY = "test-key-not-real-0001"
HAIKU = "claude-haiku-5-5"
OPUS = "claude-opus-5-5"
ALL_EFFORTS = ["off", "low", "medium", "high", "xhigh", "max"]
HAIKU_PRICES = {
    "input_per_mtok": 0.1, "output_per_mtok": 0.5, "cache_read_per_mtok": 0.01,
    "cache_write_per_mtok": {"5m": 0.125, "1h": 0.2}, "price_tiers": [],
}
OPUS_PRICES = {
    "input_per_mtok": 4.0, "output_per_mtok": 20.0, "cache_read_per_mtok": 0.2,
    "cache_write_per_mtok": {"5m": 5.0, "1h": 8.0}, "price_tiers": [],
}


def _model(model_id: str, efforts: list[str], default: str, prices: dict,
           off: Any = None, always_on: bool = False) -> dict:
    doc = {"provider": "anthropic", "id": model_id, "label": model_id, **prices,
           "efforts": efforts, "default_effort": default, "thinking_always_on": always_on}
    if off is not None:
        doc["off"] = off
    return doc


REGISTRY_TEXT = json.dumps({"models": [
    _model(HAIKU, ALL_EFFORTS, "medium", HAIKU_PRICES, {"thinking": {"type": "disabled"}}),
    _model(OPUS, ["low", "medium", "high", "xhigh", "max"], "medium", OPUS_PRICES, always_on=True),
    _model("claude-max-off", ALL_EFFORTS, "max", HAIKU_PRICES, {"thinking": {"type": "disabled"}}),
    _model("claude-empty-off", ["off", "low", "high"], "low", HAIKU_PRICES, {}),
    _model("claude-effort-off", ["off", "low"], "low", HAIKU_PRICES, {"effort": "low"}),
]})


# Every environment variable that the anthropic SDK reads for credentials, routing,
# headers, webhooks, federation or telemetry. The tests clear each one.
SDK_ENV = (
    "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
    "ANTHROPIC_CUSTOM_HEADERS", "ANTHROPIC_WEBHOOK_SIGNING_KEY", "ANTHROPIC_PROFILE",
    "ANTHROPIC_IDENTITY_TOKEN", "ANTHROPIC_IDENTITY_TOKEN_FILE",
    "ANTHROPIC_FEDERATION_RULE_ID", "ANTHROPIC_ORGANIZATION_ID",
    "ANTHROPIC_OPEN_TELEMETRY", "ANTHROPIC_OPEN_TELEMETRY_PROPAGATION",
    "ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE",
    "ANTHROPIC_OPEN_TELEMETRY_TRACES_MAX_CONTENT_BYTES",
)


@pytest.fixture(autouse=True)
def _no_env_credentials(monkeypatch, tmp_path):
    """Clear the SDK environment. The config dir is a temp folder. The real builder
    points at a closed port unless a test uses the ``real_client`` loopback fixture."""
    for name in SDK_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "anthropic-config"))
    monkeypatch.setattr(anthropic_adapter, "API_URL", "http://127.0.0.1:9")


@pytest.fixture
def registry():
    return parse_registry(REGISTRY_TEXT, "test-models.json")


def _spec(registry, model_id: str = HAIKU) -> ModelSpec:
    return registry.get("anthropic", model_id)


# --- Fake server ----------------------------------------------------------

@dataclass
class Reply:
    status: int = 200
    body: bytes = b""
    events: list[tuple[str, dict]] = field(default_factory=list)
    wait_before: threading.Event | None = None  # hold the response headers
    wait_after: threading.Event | None = None  # hold after the events
    end_stream: bool = True  # send the chunked end marker


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # cancelled sockets are expected
        pass


class FakeServer:
    """Replays queued replies in order. The last reply repeats. Records each request body."""

    def __init__(self) -> None:
        self.replies: list[Reply] = [Reply()]
        self.requests: list[dict[str, Any]] = []
        self.seen = threading.Event()
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                reply = outer._record(raw)
                try:
                    outer._send(self, reply)
                except OSError:  # the client closed the connection
                    pass

        self._httpd = _QuietServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def _record(self, raw: bytes) -> Reply:
        with self._lock:
            self.requests.append({"body": json.loads(raw)})
            index = min(len(self.requests) - 1, len(self.replies) - 1)
            reply = self.replies[index]
        self.seen.set()
        return reply

    def _send(self, handler: BaseHTTPRequestHandler, reply: Reply) -> None:
        if reply.wait_before is not None:
            reply.wait_before.wait(20)
        if reply.status != 200:
            handler.send_response(reply.status)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(reply.body)))
            handler.end_headers()
            handler.wfile.write(reply.body)
            return
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        for name, data in reply.events:
            _chunk(handler, f"event: {name}\ndata: {json.dumps(data)}\n\n")
        if reply.wait_after is not None:
            reply.wait_after.wait(20)
        if reply.end_stream:
            handler.wfile.write(b"0\r\n\r\n")
            handler.wfile.flush()
        else:
            handler.close_connection = True  # drop the connection without the chunk end

    @property
    def count(self) -> int:
        return len(self.requests)

    @property
    def last_body(self) -> dict[str, Any]:
        return self.requests[-1]["body"]

    def client(self) -> anthropic.Anthropic:
        return anthropic.Anthropic(
            api_key=TEST_KEY, base_url=self.url, max_retries=0,
            timeout=anthropic.Timeout(connect=5.0, read=10.0, write=5.0, pool=5.0),
        )

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def _chunk(handler: BaseHTTPRequestHandler, text: str) -> None:
    data = text.encode("utf-8")
    handler.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
    handler.wfile.flush()


@pytest.fixture
def server():
    fake = FakeServer()
    yield fake
    fake.close()


# --- Event builders -------------------------------------------------------

def msg_start(model: str = HAIKU, input_tokens: int = 25, cache_read: int = 0,
              cache_5m: int = 0, cache_1h: int = 0, split: bool = True) -> tuple[str, dict]:
    usage: dict[str, Any] = {
        "input_tokens": input_tokens, "output_tokens": 1,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_5m + cache_1h,
    }
    if split:
        usage["cache_creation"] = {"ephemeral_5m_input_tokens": cache_5m,
                                   "ephemeral_1h_input_tokens": cache_1h}
    message = {"id": "msg_1", "type": "message", "role": "assistant", "model": model,
               "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}
    return "message_start", {"type": "message_start", "message": message}


def block_start(index: int, block: dict) -> tuple[str, dict]:
    return "content_block_start", {"type": "content_block_start", "index": index,
                                   "content_block": block}


def block_delta(index: int, delta: dict) -> tuple[str, dict]:
    return "content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta}


def block_stop(index: int) -> tuple[str, dict]:
    return "content_block_stop", {"type": "content_block_stop", "index": index}


def msg_delta(stop_reason: str | None = "end_turn", output: int = 15,
              **extra: int) -> tuple[str, dict]:
    usage = {"output_tokens": output, **extra}
    return "message_delta", {"type": "message_delta",
                             "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                             "usage": usage}


def msg_stop() -> tuple[str, dict]:
    return "message_stop", {"type": "message_stop"}


def stream_error(error_type: str, message: str) -> tuple[str, dict]:
    return "error", {"type": "error", "error": {"type": error_type, "message": message}}


def json_error(status: int, error_type: str, message: str) -> Reply:
    body = {"type": "error", "error": {"type": error_type, "message": message}}
    return Reply(status=status, body=json.dumps(body).encode("utf-8"))


def full_reply(model: str = HAIKU) -> Reply:
    """A complete reply with thinking, text, cache writes split by TTL, and usage."""
    return Reply(events=[
        msg_start(model=model, input_tokens=25, cache_read=100, cache_5m=40, cache_1h=60),
        block_start(0, {"type": "thinking", "thinking": "", "signature": ""}),
        block_delta(0, {"type": "thinking_delta", "thinking": "Let me think."}),
        block_delta(0, {"type": "signature_delta", "signature": "sig-abc"}),
        block_stop(0),
        block_start(1, {"type": "text", "text": "", "citations": None}),
        block_delta(1, {"type": "text_delta", "text": "Hello there"}),
        block_stop(1),
        msg_delta("end_turn", output=15),
        msg_stop(),
    ])


def _user(text: str = "hi") -> ReplayTurn:
    return ReplayTurn(role="user", text=text, raw_content=None)


def _call(client, registry, *, model: str = HAIKU, effort: str = "medium",
          turns=None, **kwargs) -> StreamResult:
    return stream_chat(
        turns if turns is not None else [_user()],
        spec=_spec(registry, model), api_key=TEST_KEY, effort=effort,
        client=client, registry=registry, **kwargs,
    )


# --- Request building -----------------------------------------------------

def test_adaptive_thinking_request_has_exact_fields(registry):
    params = build_params([_user()], _spec(registry), system_prompt="Be short.",
                          prompt_caching=True, effort="high")
    assert params == {
        "model": HAIKU,
        "max_tokens": 32000,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}},
        ]}],
        "output_config": {"effort": "high"},
        "stream": True,
        "thinking": {"type": "adaptive", "display": "summarized"},
        "system": [{"type": "text", "text": "Be short.",
                    "cache_control": {"type": "ephemeral"}}],
    }


@pytest.mark.parametrize("effort, max_tokens", [
    ("low", 16000), ("medium", 16000), ("high", 32000), ("xhigh", 32000), ("max", 32000),
])
def test_max_tokens_follow_effort(registry, effort, max_tokens):
    params = build_params([_user()], _spec(registry), system_prompt="", prompt_caching=False,
                          effort=effort)
    assert params["max_tokens"] == max_tokens


def test_no_sampling_or_fallback_fields_are_sent(registry):
    params = build_params([_user()], _spec(registry), system_prompt="", prompt_caching=False,
                          effort="low")
    for name in ("temperature", "top_p", "top_k", "fallbacks", "cache_control", "system"):
        assert name not in params


def test_off_sends_registry_fragment_and_clamped_default_effort(registry):
    params = build_params([_user()], _spec(registry, "claude-max-off"), system_prompt="",
                          prompt_caching=False, effort="off")
    assert params["thinking"] == {"type": "disabled"}
    assert params["output_config"] == {"effort": "high"}  # default max, limited to high
    assert params["max_tokens"] == 16000


def test_off_with_model_default_below_high_keeps_default(registry):
    params = build_params([_user()], _spec(registry), system_prompt="", prompt_caching=False,
                          effort="off")
    assert params["output_config"] == {"effort": "medium"}
    assert params["thinking"] == {"type": "disabled"}


def test_off_with_empty_rule_sends_no_thinking_field(registry):
    params = build_params([_user()], _spec(registry, "claude-empty-off"), system_prompt="",
                          prompt_caching=False, effort="off")
    assert "thinking" not in params
    assert params["output_config"] == {"effort": "low"}


def test_off_rule_with_effort_key_is_refused(registry):
    with pytest.raises(ValueError, match="effort key"):
        build_params([_user()], _spec(registry, "claude-effort-off"), system_prompt="",
                     prompt_caching=False, effort="off")


def test_effort_not_offered_by_model_is_refused(registry):
    with pytest.raises(ValueError, match="not offered"):
        build_params([_user()], _spec(registry, OPUS), system_prompt="",
                     prompt_caching=False, effort="off")


def test_raw_blocks_with_signature_are_sent_unchanged(registry):
    raw = [
        {"type": "thinking", "thinking": "", "signature": "sig-empty-summary"},
        {"type": "redacted_thinking", "data": "opaque"},
        {"type": "text", "text": "Hello"},
    ]
    turns = [_user("one"),
             ReplayTurn(role="assistant", text="Hello", raw_content=raw),
             _user("two")]
    params = build_params(turns, _spec(registry), system_prompt="", prompt_caching=False,
                          effort="low")
    assert params["messages"][1] == {"role": "assistant", "content": raw}


def test_partial_assistant_turn_is_sent_as_text(registry):
    turns = [_user("one"), ReplayTurn(role="assistant", text="cut off", raw_content=None),
             _user("two")]
    params = build_params(turns, _spec(registry), system_prompt="", prompt_caching=False,
                          effort="low")
    assert params["messages"][1] == {"role": "assistant",
                                     "content": [{"type": "text", "text": "cut off"}]}


def test_empty_assistant_turn_is_skipped_and_users_are_merged(registry):
    turns = [_user("one"), ReplayTurn(role="assistant", text="  ", raw_content=None),
             _user("two")]
    params = build_params(turns, _spec(registry), system_prompt="", prompt_caching=False,
                          effort="low")
    assert len(params["messages"]) == 1
    assert params["messages"][0]["content"] == [{"type": "text", "text": "one\n\ntwo"}]


def test_leading_assistant_turn_is_dropped(registry):
    turns = [ReplayTurn(role="assistant", text="old", raw_content=None), _user("new")]
    params = build_params(turns, _spec(registry), system_prompt="", prompt_caching=False,
                          effort="low")
    assert [m["role"] for m in params["messages"]] == ["user"]


def test_last_message_must_be_user(registry):
    turns = [_user("one"), ReplayTurn(role="assistant", text="done", raw_content=None)]
    with pytest.raises(ValueError, match="last message"):
        build_params(turns, _spec(registry), system_prompt="", prompt_caching=False, effort="low")


def test_unknown_role_is_refused(registry):
    with pytest.raises(ValueError, match="role"):
        build_params([ReplayTurn(role="system", text="x", raw_content=None)], _spec(registry),
                     system_prompt="", prompt_caching=False, effort="low")


def test_attachments_are_not_sent_yet(monkeypatch, registry):
    from app.core.providers import base

    original = base.build_messages

    def with_attachment(turns):
        messages = original(turns)
        return [base.Message(m.role, m.text, ("image",), m.raw_content) for m in messages]

    monkeypatch.setattr("app.core.providers.anthropic_adapter.build_messages", with_attachment)
    with pytest.raises(ValueError, match="attachments"):
        build_params([_user()], _spec(registry), system_prompt="", prompt_caching=False,
                     effort="low")


# --- Streaming: happy path ----------------------------------------------------

def test_complete_reply_has_text_thinking_raw_usage_and_cost(server, registry):
    server.replies = [full_reply()]
    deltas: list[tuple[str, str]] = []
    result = _call(server.client(), registry, effort="high",
                   on_delta=lambda kind, text: deltas.append((kind, text)))

    assert deltas == [("thinking", "Let me think."), ("text", "Hello there")]
    assert result.text == "Hello there"
    assert result.thinking == "Let me think."
    assert result.raw_content == [
        {"type": "thinking", "thinking": "Let me think.", "signature": "sig-abc"},
        {"type": "text", "text": "Hello there"},
    ]
    assert result.usage.uncached_input == 25
    assert result.usage.cache_read == 100
    assert result.usage.cache_write_5m == 40
    assert result.usage.cache_write_1h == 60
    assert result.usage.output == 15
    assert result.requested_model == HAIKU
    assert result.replied_model == HAIKU
    assert result.stop_reason == "end_turn"
    assert (result.partial, result.estimated, result.error_kind, result.error) == (
        False, False, None, None)
    # haiku: 25*0.1 + 100*0.01 + 40*0.125 + 60*0.2 + 15*0.5 = 28 per million
    assert result.cost_usd == Decimal("0.000028")
    assert server.last_body["thinking"] == {"type": "adaptive", "display": "summarized"}


def test_cost_uses_the_replied_model_prices(server, registry):
    server.replies = [full_reply(model=OPUS)]
    result = _call(server.client(), registry, model=HAIKU)
    assert result.requested_model == HAIKU
    assert result.replied_model == OPUS
    # opus: 25*4 + 100*0.2 + 40*5 + 60*8 + 15*20 = 1100 per million
    assert result.cost_usd == Decimal("0.0011")


def test_unknown_replied_model_has_no_cost(server, registry):
    server.replies = [full_reply(model="claude-mystery-9")]
    result = _call(server.client(), registry)
    assert result.replied_model == "claude-mystery-9"
    assert result.cost_usd is None


def test_refusal_and_max_tokens_are_returned_as_stop_reasons(server, registry):
    for reason in ("refusal", "max_tokens"):
        server.replies = [Reply(events=[
            msg_start(), block_start(0, {"type": "text", "text": "", "citations": None}),
            block_delta(0, {"type": "text_delta", "text": "x"}), block_stop(0),
            msg_delta(reason, output=3), msg_stop(),
        ])]
        result = _call(server.client(), registry)
        assert result.stop_reason == reason
        assert result.partial is False


def test_cache_writes_without_split_count_as_five_minute(server, registry):
    server.replies = [Reply(events=[
        msg_start(input_tokens=5, cache_5m=40, split=False),
        block_start(0, {"type": "text", "text": "", "citations": None}),
        block_delta(0, {"type": "text_delta", "text": "ok"}), block_stop(0),
        msg_delta(output=2), msg_stop(),
    ])]
    result = _call(server.client(), registry)
    assert result.usage.cache_write_5m == 40
    assert result.usage.cache_write_1h == 0


def test_message_delta_overwrites_input_counts_and_output_is_cumulative(server, registry):
    server.replies = [Reply(events=[
        msg_start(input_tokens=25),
        block_start(0, {"type": "text", "text": "", "citations": None}),
        block_delta(0, {"type": "text_delta", "text": "ok"}), block_stop(0),
        msg_delta(output=15, input_tokens=30), msg_stop(),
    ])]
    result = _call(server.client(), registry)
    assert result.usage.uncached_input == 30
    assert result.usage.output == 15


def test_redacted_thinking_and_empty_thinking_keep_their_blocks(server, registry):
    server.replies = [Reply(events=[
        msg_start(),
        block_start(0, {"type": "redacted_thinking", "data": "opaque-data"}),
        block_stop(0),
        block_start(1, {"type": "thinking", "thinking": "", "signature": ""}),
        block_delta(1, {"type": "signature_delta", "signature": "sig-2"}),
        block_stop(1),
        block_start(2, {"type": "text", "text": "", "citations": None}),
        block_delta(2, {"type": "text_delta", "text": "done"}), block_stop(2),
        msg_delta(output=4), msg_stop(),
    ])]
    result = _call(server.client(), registry)
    assert result.raw_content == [
        {"type": "redacted_thinking", "data": "opaque-data"},
        {"type": "thinking", "thinking": "", "signature": "sig-2"},
        {"type": "text", "text": "done"},
    ]
    assert result.thinking == ""


def test_result_repr_never_holds_the_key(server, registry):
    server.replies = [full_reply()]
    result = _call(server.client(), registry)
    assert TEST_KEY not in repr(result)
    assert TEST_KEY not in str(result)


# --- Errors before the first output --------------------------------------------

@pytest.mark.parametrize("status, error_type, kind", [
    (401, "authentication_error", "bad_key"),
    (403, "permission_error", "bad_key"),
    (429, "rate_limit_error", "rate_limit"),
    (529, "overloaded_error", "overloaded"),
    (503, "overloaded_error", "overloaded"),
    (500, "api_error", "api_error"),
])
def test_http_errors_before_output_raise_a_kind(server, registry, status, error_type, kind):
    server.replies = [json_error(status, error_type, "vendor text")]
    with pytest.raises(ProviderError) as info:
        _call(server.client(), registry)
    assert info.value.kind == kind
    assert TEST_KEY not in info.value.message
    assert server.count == 1  # no retry


def test_bad_key_message_never_echoes_the_key(server, registry):
    server.replies = [json_error(401, "authentication_error", f"invalid key {TEST_KEY}")]
    with pytest.raises(ProviderError) as info:
        _call(server.client(), registry)
    assert info.value.kind == "bad_key"
    assert TEST_KEY not in str(info.value)
    assert TEST_KEY not in repr(info.value)


def test_bad_request_shows_details_with_the_key_removed(server, registry):
    server.replies = [json_error(400, "invalid_request_error",
                                 f"max_tokens too large for {TEST_KEY}")]
    with pytest.raises(ProviderError) as info:
        _call(server.client(), registry)
    assert info.value.kind == "bad_request"
    assert "max_tokens too large" in info.value.message
    assert TEST_KEY not in info.value.message


def test_no_key_raises_before_any_network_call(server, registry):
    with pytest.raises(ProviderError) as info:
        stream_chat([_user()], spec=_spec(registry), api_key="", effort="low", registry=registry)
    assert info.value.kind == "bad_key"
    assert server.count == 0


def test_connection_refused_is_a_network_error(registry):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    client = anthropic.Anthropic(api_key=TEST_KEY, base_url=f"http://127.0.0.1:{port}",
                                 max_retries=0, timeout=anthropic.Timeout(5.0))
    with pytest.raises(ProviderError) as info:
        _call(client, registry)
    assert info.value.kind == "network"


def test_cancel_before_the_request_sends_nothing(server, registry):
    cancel = StreamCancel()
    cancel.cancel()
    result = _call(server.client(), registry, cancel=cancel)
    assert result.partial is True
    assert result.error_kind == "cancelled"
    assert result.text == ""
    assert server.count == 0


# --- Errors and cancel after the first output ---------------------------------

def test_error_event_after_output_returns_partial_result(server, registry):
    server.replies = [Reply(events=[
        msg_start(input_tokens=25, cache_read=100),
        block_start(0, {"type": "text", "text": "", "citations": None}),
        block_delta(0, {"type": "text_delta", "text": "Par"}),
        stream_error("overloaded_error", "Overloaded"),
    ])]
    result = _call(server.client(), registry)
    assert result.partial is True
    assert result.estimated is True
    assert result.error_kind == "overloaded"
    assert "overloaded" in result.error
    assert result.text == "Par"
    assert result.raw_content is None
    assert result.usage.uncached_input == 25
    assert result.usage.cache_read == 100
    assert result.usage.output == 1  # estimate: 3 characters, rounded up to 1 token
    assert server.count == 1  # no retry after output


def test_stream_that_ends_without_message_stop_is_a_partial_network_error(server, registry):
    server.replies = [Reply(events=[
        msg_start(),
        block_start(0, {"type": "text", "text": "", "citations": None}),
        block_delta(0, {"type": "text_delta", "text": "half"}),
        block_stop(0),
    ])]
    result = _call(server.client(), registry)
    assert result.partial is True
    assert result.error_kind == "network"
    assert result.text == "half"
    assert result.raw_content is None


def test_connection_dropped_after_output_is_a_partial_network_error(server, registry):
    server.replies = [Reply(events=[
        msg_start(),
        block_start(0, {"type": "text", "text": "", "citations": None}),
        block_delta(0, {"type": "text_delta", "text": "Par"}),
    ], end_stream=False)]
    result = _call(server.client(), registry)
    assert result.partial is True
    assert result.error_kind == "network"
    assert result.text == "Par"
    assert server.count == 1  # no retry after output


def test_connection_dropped_before_output_raises_network(server, registry):
    server.replies = [Reply(events=[], end_stream=False)]
    with pytest.raises(ProviderError) as info:
        _call(server.client(), registry)
    assert info.value.kind == "network"
    assert server.count == 1


def test_error_event_before_any_output_raises(server, registry):
    server.replies = [Reply(events=[stream_error("overloaded_error", "Overloaded")])]
    with pytest.raises(ProviderError) as info:
        _call(server.client(), registry)
    assert info.value.kind == "overloaded"


def test_cancel_stops_a_read_that_is_blocked(server, registry):
    hold = threading.Event()
    server.replies = [Reply(events=[
        msg_start(),
        block_start(0, {"type": "text", "text": "", "citations": None}),
        block_delta(0, {"type": "text_delta", "text": "Hel"}),
    ], wait_after=hold, end_stream=False)]
    cancel = StreamCancel()
    got_text = threading.Event()
    box: dict[str, Any] = {}

    def run():
        box["result"] = _call(server.client(), registry, cancel=cancel,
                              on_delta=lambda kind, text: got_text.set())

    worker = threading.Thread(target=run, daemon=True)
    try:
        worker.start()
        assert got_text.wait(10)
        started = time.monotonic()
        cancel.cancel()
        worker.join(10)
        elapsed = time.monotonic() - started
    finally:
        hold.set()
    assert not worker.is_alive()
    assert elapsed < 5
    result = box["result"]
    assert result.partial is True
    assert result.error_kind == "cancelled"
    assert result.text == "Hel"
    assert result.raw_content is None


def test_cancel_while_waiting_for_headers_returns_without_output(server, registry):
    hold = threading.Event()
    server.replies = [Reply(wait_before=hold)]
    cancel = StreamCancel()
    box: dict[str, Any] = {}

    def run():
        box["result"] = _call(server.client(), registry, cancel=cancel)

    worker = threading.Thread(target=run, daemon=True)
    try:
        worker.start()
        assert server.seen.wait(10)
        started = time.monotonic()
        cancel.cancel()
        worker.join(10)
        elapsed = time.monotonic() - started
    finally:
        hold.set()
    assert not worker.is_alive()
    assert elapsed < 5
    assert box["result"].error_kind == "cancelled"
    assert box["result"].partial is True


def test_cancel_after_complete_reply_keeps_the_complete_result(server, registry):
    server.replies = [full_reply()]
    cancel = StreamCancel()
    result = _call(server.client(), registry, cancel=cancel,
                   on_delta=lambda kind, text: None)
    cancel.cancel()
    assert result.partial is False
    assert result.raw_content is not None


# --- Stream cancel object --------------------------------------------------

def test_stream_cancel_runs_the_closer_and_refuses_late_closers():
    calls = []
    cancel = StreamCancel()
    assert cancel.set_closer(lambda: calls.append("closed")) is True
    cancel.cancel()
    assert calls == ["closed"]
    assert cancel.cancelled
    assert cancel.set_closer(lambda: calls.append("late")) is False
    assert calls == ["closed"]


def test_stream_cancel_swallows_a_closer_error():
    cancel = StreamCancel()

    def broken():
        raise OSError("already closed")

    cancel.set_closer(broken)
    cancel.cancel()  # must not raise
    assert cancel.cancelled


# --- Real client builder over loopback ----------------------------------------
# These tests build the real client with _new_client. API_URL points at a loopback
# server, so no test reaches a vendor host.

@pytest.fixture
def real_client(monkeypatch):
    """A loopback server for the real builder. Proxies are off for 127.0.0.1."""
    with LoopbackServer() as fake:
        monkeypatch.setattr(anthropic_adapter, "API_URL", fake.url)
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        yield fake


def _ok_events() -> list[tuple[str, dict]]:
    return [msg_start(), block_start(0, {"type": "text", "text": "", "citations": None}),
            block_delta(0, {"type": "text_delta", "text": "ok"}), block_stop(0),
            msg_delta(output=1), msg_stop()]


def _call_real(registry, **kwargs) -> StreamResult:
    """Call stream_chat without a client, so the real builder makes the client."""
    return stream_chat([_user()], spec=_spec(registry), api_key=TEST_KEY, effort="low",
                       registry=registry, **kwargs)


# Each variable is set to a fake value. The request must still carry only the given key.
LOOP_ENV_CASES = [
    ("ANTHROPIC_API_KEY", "env-key-fake-0001"),
    ("ANTHROPIC_AUTH_TOKEN", "env-auth-fake-0002"),
    ("ANTHROPIC_BASE_URL", "http://127.0.0.1:9/env-fake"),
    ("ANTHROPIC_WEBHOOK_SIGNING_KEY", "hook-env-fake-0003"),
    ("ANTHROPIC_IDENTITY_TOKEN", "ident-env-fake-0004"),
    ("ANTHROPIC_PROFILE", "env-profile-fake-0005"),
]


@pytest.mark.parametrize("name, value", LOOP_ENV_CASES)
def test_environment_credential_does_not_reach_the_request(real_client, registry, monkeypatch,
                                                           name, value):
    monkeypatch.setenv(name, value)
    real_client.replies = [LoopReply(events=_ok_events())]
    result = _call_real(registry)
    assert result.text == "ok"
    assert real_client.count == 1
    headers = real_client.last.headers
    assert headers["authorization"] == f"Bearer {TEST_KEY}"
    assert "x-api-key" not in headers
    assert value not in json.dumps(headers)


def test_custom_headers_from_the_environment_are_ignored(real_client, registry, monkeypatch):
    """Fails on the old code: the env Authorization line replaced the given key."""
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS",
                       "X-Env-Test: custom-env-fake\nAuthorization: Bearer env-auth-fake")
    real_client.replies = [LoopReply(events=_ok_events())]
    _call_real(registry)
    headers = real_client.last.headers
    assert headers["authorization"] == f"Bearer {TEST_KEY}"
    assert "x-env-test" not in headers
    assert "env-auth-fake" not in json.dumps(headers)


def test_federation_environment_does_not_reach_the_request(real_client, registry, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_FEDERATION_RULE_ID", "fed-rule-fake-0008")
    monkeypatch.setenv("ANTHROPIC_ORGANIZATION_ID", "org-fake-0009")
    monkeypatch.setenv("ANTHROPIC_IDENTITY_TOKEN", "ident-token-fake-0010")
    real_client.replies = [LoopReply(events=_ok_events())]
    _call_real(registry)
    assert real_client.count == 1  # no token exchange request
    headers = real_client.last.headers
    assert headers["authorization"] == f"Bearer {TEST_KEY}"
    assert "fed-rule-fake-0008" not in json.dumps(headers)


def _write_profile(config_dir: Path, name: str) -> None:
    """Write a profile with a fake token, a fake base URL and a fake workspace."""
    (config_dir / "configs").mkdir(parents=True)
    (config_dir / "credentials").mkdir(parents=True)
    (config_dir / "configs" / f"{name}.json").write_text(json.dumps({
        "authentication": {"type": "user_oauth"},
        "base_url": "http://127.0.0.1:9/profile-fake",
        "workspace_id": "wrk_profile_fake",
    }), encoding="utf-8")
    (config_dir / "credentials" / f"{name}.json").write_text(json.dumps({
        "access_token": "profile-token-fake-0007", "expires_at": 4102444800,
    }), encoding="utf-8")


def _assert_profile_ignored(real_client) -> None:
    headers = real_client.last.headers
    assert real_client.count == 1
    assert headers["authorization"] == f"Bearer {TEST_KEY}"
    assert "anthropic-workspace-id" not in headers
    assert "profile-token-fake-0007" not in json.dumps(headers)


def test_profile_named_by_the_environment_is_ignored(real_client, registry, monkeypatch, tmp_path):
    _write_profile(tmp_path / "anthropic-config", "work")
    monkeypatch.setenv("ANTHROPIC_PROFILE", "work")
    real_client.replies = [LoopReply(events=_ok_events())]
    _call_real(registry)
    _assert_profile_ignored(real_client)


def test_default_profile_on_disk_is_ignored(real_client, registry, tmp_path):
    _write_profile(tmp_path / "anthropic-config", "default")
    real_client.replies = [LoopReply(events=_ok_events())]
    _call_real(registry)
    _assert_profile_ignored(real_client)


def test_redirect_is_not_followed_and_the_key_stays_home(real_client, registry):
    """Fails on the old code: the SDK followed the 307 and sent the key to the target."""
    with LoopbackServer() as target:
        real_client.replies = [LoopReply(status=307, headers={
            "Location": target.url + "/v1/messages"})]
        target.replies = [LoopReply(events=_ok_events())]
        with pytest.raises(ProviderError) as info:
            _call_real(registry)
        assert info.value.kind == "api_error"
        assert target.count == 0
        assert real_client.count == 1


def test_cancel_stops_a_blocked_read_with_the_real_builder(real_client, registry):
    hold = threading.Event()
    real_client.replies = [LoopReply(events=[
        msg_start(),
        block_start(0, {"type": "text", "text": "", "citations": None}),
        block_delta(0, {"type": "text_delta", "text": "Hel"}),
    ], hold=hold)]
    cancel = StreamCancel()
    got_text = threading.Event()
    box: dict[str, Any] = {}

    def run():
        box["result"] = _call_real(registry, cancel=cancel,
                                   on_delta=lambda kind, text: got_text.set())

    worker = threading.Thread(target=run, daemon=True)
    try:
        worker.start()
        assert got_text.wait(10)
        started = time.monotonic()
        cancel.cancel()
        worker.join(10)
        elapsed = time.monotonic() - started
    finally:
        hold.set()
    assert not worker.is_alive()
    assert elapsed < 5
    result = box["result"]
    assert result.partial is True
    assert result.error_kind == "cancelled"
    assert result.text == "Hel"


def test_builder_options_are_fixed_and_ignore_the_environment(monkeypatch):
    """Fails on the old code: the webhook key and the telemetry option came from the environment."""
    monkeypatch.setenv("ANTHROPIC_WEBHOOK_SIGNING_KEY", "hook-env-fake-0003")
    monkeypatch.setenv("ANTHROPIC_OPEN_TELEMETRY", "true")
    client = anthropic_adapter._new_client(TEST_KEY)
    try:
        assert client.max_retries == 0
        assert client.timeout == anthropic_adapter.REQUEST_TIMEOUT
        assert client._client.follow_redirects is False
        assert client.webhook_key is None
        assert client._custom_headers == {}
        assert client.open_telemetry["propagation"] is False
        assert client.open_telemetry["traces"]["enabled"] is False
    finally:
        client.close()
