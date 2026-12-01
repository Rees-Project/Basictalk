"""Tests for the local Chat Completions adapter. Offline: a loopback server only.

No test contacts a real local server. Every model in these tests points at a
loopback test server or at a closed loopback port. The key below is not real.
"""
from __future__ import annotations

import json
import math
import socket
import threading
from decimal import Decimal
from typing import Any

import pytest

from app.core.providers import ProviderError, StreamCancel, StreamResult
from app.core.providers import local_adapter
from app.core.providers.base import ERROR_CANCELLED
from app.core.registry import ModelSpec, Registry, parse_registry
from app.core.storage import ReplayTurn
from tests.loopback_server import LoopbackServer, Reply

PLACEHOLDER = "ollama"
REAL_LOOKING_KEY = "sk-real-looking-key-0001"  # must never reach a local server
MODEL = "gemma4:latest"
OPENAI_ENV = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name in OPENAI_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def server():
    with LoopbackServer() as fake:
        yield fake


def _model_doc(base_url: str, off: Any = None, efforts: list[str] | None = None) -> dict:
    doc = {
        "provider": "local", "id": MODEL, "label": "Test model", "base_url": base_url,
        "input_per_mtok": 0.0, "output_per_mtok": 0.0, "cache_read_per_mtok": 0.0,
        "cache_write_per_mtok": {}, "price_tiers": [],
        "efforts": efforts or ["off"], "default_effort": "off",
        "off": {} if off is None else off, "thinking_always_on": False,
    }
    return doc


def _registry(base_url: str, off: Any = None, efforts: list[str] | None = None,
              endpoint_key: str = PLACEHOLDER) -> Registry:
    text = json.dumps({
        "models": [_model_doc(base_url, off, efforts)],
        "local_endpoints": [{"name": "Test server", "base_url": base_url, "api_key": endpoint_key}],
    })
    return parse_registry(text, "test-models.json")


def _spec(base_url: str, **kwargs: Any) -> tuple[ModelSpec, Registry]:
    registry = _registry(base_url, **kwargs)
    return registry.get("local", MODEL), registry


def _user(text: str = "hi") -> list[ReplayTurn]:
    return [ReplayTurn(role="user", text=text, raw_content=None)]


def _chunk(delta: dict[str, Any] | None = None, finish: str | None = None,
           model: str = MODEL) -> tuple[None, dict[str, Any]]:
    choice = {"index": 0, "delta": delta or {}, "finish_reason": finish}
    return None, {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1,
                  "model": model, "choices": [choice]}


def _usage_chunk(prompt: int, completion: int) -> tuple[None, dict[str, Any]]:
    return None, {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1,
                  "model": MODEL, "choices": [],
                  "usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                            "total_tokens": prompt + completion}}


def _stream(spec: ModelSpec, registry: Registry, *, api_key: str = REAL_LOOKING_KEY,
            effort: str = "off", on_delta=None, cancel: StreamCancel | None = None,
            turns: list[ReplayTurn] | None = None) -> StreamResult:
    return local_adapter.stream_chat(
        turns or _user(), spec=spec, api_key=api_key, effort=effort, registry=registry,
        on_delta=on_delta, cancel=cancel,
    )


# --- Request building -------------------------------------------------------

def test_request_asks_for_usage_and_sends_no_reasoning_field():
    spec, _ = _spec("http://127.0.0.1:9/v1")
    params = local_adapter.build_params(_user(), spec, system_prompt="be brief", effort="off")
    assert params == {
        "model": MODEL,
        "messages": [{"role": "system", "content": "be brief"},
                     {"role": "user", "content": "hi"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def test_off_rule_with_an_effort_sends_reasoning_effort():
    spec, _ = _spec("http://127.0.0.1:9/v1", off={"effort": "none"}, efforts=["off", "low"])
    params = local_adapter.build_params(_user(), spec, system_prompt="", effort="off")
    assert params["reasoning_effort"] == "none"


def test_effort_not_offered_is_refused():
    spec, _ = _spec("http://127.0.0.1:9/v1")
    with pytest.raises(ValueError, match="not offered"):
        local_adapter.build_params(_user(), spec, system_prompt="", effort="high")


def test_raw_blocks_are_never_sent():
    spec, _ = _spec("http://127.0.0.1:9/v1")
    turns = [
        ReplayTurn("user", "hi", None),
        ReplayTurn("assistant", "Hello", [{"type": "thinking", "thinking": "secret-thought",
                                           "signature": "sig-x"}, {"type": "text", "text": "Hello"}]),
        ReplayTurn("user", "more", None),
    ]
    params = local_adapter.build_params(turns, spec, system_prompt="", effort="off")
    sent = json.dumps(params["messages"])
    assert "secret-thought" not in sent
    assert "sig-x" not in sent
    assert {"role": "assistant", "content": "Hello"} in params["messages"]


# --- Streaming over the loopback server --------------------------------------

def test_reply_has_text_thinking_usage_and_zero_cost(server, monkeypatch):
    monkeypatch.setenv("OPENAI_ORG_ID", "org-from-environment")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-from-environment")
    server.replies = [Reply(events=[
        _chunk({"reasoning_content": "Th"}),
        _chunk({"content": "Hel"}),
        _chunk({"content": "lo"}),
        _chunk({}, finish="stop"),
        _usage_chunk(30, 12),
    ])]
    spec, registry = _spec(server.url + "/v1")
    result = _stream(spec, registry)
    assert result.text == "Hello"
    assert result.thinking == "Th"
    assert result.replied_model == MODEL
    assert result.stop_reason == "stop"
    assert result.partial is False and result.estimated is False
    assert result.usage.uncached_input == 30 and result.usage.output == 12
    assert result.cost_usd == Decimal("0")
    assert result.raw_content is None
    request = server.last
    assert request.path == "/v1/chat/completions"
    assert request.body["stream_options"] == {"include_usage": True}


def test_only_the_endpoint_placeholder_key_is_sent(server):
    server.replies = [Reply(events=[_chunk({"content": "ok"}), _chunk({}, finish="stop")])]
    spec, registry = _spec(server.url + "/v1")
    _stream(spec, registry, api_key=REAL_LOOKING_KEY)
    request = server.last
    assert request.headers["authorization"] == f"Bearer {PLACEHOLDER}"
    assert "openai-organization" not in request.headers
    assert "openai-project" not in request.headers
    assert REAL_LOOKING_KEY not in json.dumps(server.requests[0].__dict__, default=str)


def test_empty_key_still_streams(server):
    server.replies = [Reply(events=[_chunk({"content": "ok"}), _chunk({}, finish="stop")])]
    spec, registry = _spec(server.url + "/v1")
    result = _stream(spec, registry, api_key="")
    assert result.text == "ok"
    assert result.partial is False


def test_reasoning_field_is_read_as_thinking(server):
    server.replies = [Reply(events=[_chunk({"reasoning": "Plan"}), _chunk({"content": "ok"}),
                                    _chunk({}, finish="stop")])]
    spec, registry = _spec(server.url + "/v1")
    result = _stream(spec, registry)
    assert result.thinking == "Plan"
    assert result.text == "ok"


def test_estimated_usage_when_the_server_sends_none(server):
    server.replies = [Reply(events=[_chunk({"content": "abcdefgh"}), _chunk({}, finish="stop")])]
    spec, registry = _spec(server.url + "/v1")
    result = _stream(spec, registry)
    assert result.estimated is True
    assert result.usage.output == math.ceil(len("abcdefgh") / 4)
    assert result.cost_usd == Decimal("0")


def test_retry_without_stream_options_after_a_400(server):
    server.replies = [
        Reply(status=400, body=json.dumps({"error": {"message": "unknown field"}}).encode()),
        Reply(events=[_chunk({"content": "ok"}), _chunk({}, finish="stop")]),
    ]
    spec, registry = _spec(server.url + "/v1")
    result = _stream(spec, registry)
    assert result.text == "ok"
    assert server.count == 2
    assert "stream_options" in server.requests[0].body
    assert "stream_options" not in server.requests[1].body


def test_a_second_400_is_a_bad_request_after_one_retry(server):
    body = json.dumps({"error": {"message": "bad request"}}).encode()
    server.replies = [Reply(status=400, body=body), Reply(status=400, body=body)]
    spec, registry = _spec(server.url + "/v1")
    with pytest.raises(ProviderError) as caught:
        _stream(spec, registry)
    assert caught.value.kind == "bad_request"
    assert server.count == 2


def test_a_server_error_is_not_retried(server):
    server.replies = [Reply(status=500, body=json.dumps({"error": {"message": "oops"}}).encode())]
    spec, registry = _spec(server.url + "/v1")
    with pytest.raises(ProviderError) as caught:
        _stream(spec, registry)
    assert caught.value.kind == "api_error"
    assert server.count == 1


def test_connection_refused_is_a_network_error():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()  # nothing listens on this port now
    spec, registry = _spec(f"http://127.0.0.1:{port}/v1")
    with pytest.raises(ProviderError) as caught:
        _stream(spec, registry)
    assert caught.value.kind == "network"


def test_cancel_mid_stream_is_partial_with_zero_cost(server):
    cancel = StreamCancel()
    server.replies = [Reply(events=[_chunk({"content": "He"})], hold=threading.Event())]
    spec, registry = _spec(server.url + "/v1")

    def on_delta(kind: str, text: str) -> None:
        cancel.cancel()

    result = _stream(spec, registry, on_delta=on_delta, cancel=cancel)
    assert result.partial is True
    assert result.error_kind == ERROR_CANCELLED
    assert result.text == "He"
    assert result.estimated is True
    assert result.cost_usd == Decimal("0")


def test_stream_without_a_finish_reason_is_a_partial_network_error(server):
    server.replies = [Reply(events=[_chunk({"content": "He"})])]
    spec, registry = _spec(server.url + "/v1")
    result = _stream(spec, registry)
    assert result.partial is True
    assert result.error_kind == "network"
    assert result.text == "He"


def test_a_cancel_before_the_request_sends_nothing(server):
    cancel = StreamCancel()
    cancel.cancel()
    spec, registry = _spec(server.url + "/v1")
    result = _stream(spec, registry, cancel=cancel)
    assert server.count == 0
    assert result.error_kind == ERROR_CANCELLED


def test_length_finish_is_the_max_tokens_stop_reason(server):
    server.replies = [Reply(events=[_chunk({"content": "He"}), _chunk({}, finish="length")])]
    spec, registry = _spec(server.url + "/v1")
    result = _stream(spec, registry)
    assert result.partial is False
    assert result.stop_reason == "max_tokens"


def test_content_filter_finish_is_the_refusal_stop_reason(server):
    server.replies = [Reply(events=[_chunk({"content": "He"}),
                                    _chunk({}, finish="content_filter")])]
    spec, registry = _spec(server.url + "/v1")
    result = _stream(spec, registry)
    assert result.partial is False
    assert result.stop_reason == "refusal"


def test_environment_and_proxy_settings_do_not_reach_a_local_server(server, monkeypatch):
    """Fails on the old code: the proxy took the request and the SDK added org and custom headers."""
    with LoopbackServer() as proxy:
        monkeypatch.setenv("OPENAI_API_KEY", "env-key-fake-0001")
        monkeypatch.setenv("OPENAI_ORG_ID", "org-env-fake")
        monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-env-fake")
        monkeypatch.setenv("OPENAI_ADMIN_KEY", "admin-env-fake")
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Env-Test: custom-env-fake\n"
                                                    "Authorization: Bearer env-auth-fake")
        monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/unused")
        monkeypatch.setenv("HTTP_PROXY", proxy.url)
        monkeypatch.setenv("ALL_PROXY", proxy.url)
        server.replies = [Reply(events=[_chunk({"content": "ok"}), _chunk({}, finish="stop")])]
        spec, registry = _spec(server.url + "/v1")
        result = _stream(spec, registry)
        assert result.text == "ok"
        assert server.count == 1
        assert proxy.count == 0
        headers = server.last.headers
        assert headers["authorization"] == f"Bearer {PLACEHOLDER}"
        assert "openai-organization" not in headers
        assert "openai-project" not in headers
        assert "x-env-test" not in headers
        assert "env-auth-fake" not in json.dumps(headers)


def test_a_local_redirect_is_not_followed(monkeypatch):
    """Fails on the old code: the SDK followed the redirect to another server."""
    with LoopbackServer() as origin, LoopbackServer() as moved:
        origin.replies = [Reply(status=307, headers={"Location": moved.url + "/v1/chat/completions"},
                                body=b"")]
        moved.replies = [Reply(events=[_chunk({"content": "moved"}), _chunk({}, finish="stop")])]
        spec, registry = _spec(origin.url + "/v1")
        try:
            result = _stream(spec, registry)
        except ProviderError:
            result = None
        assert result is None or result.partial is True
        assert moved.count == 0
        assert origin.count == 1
