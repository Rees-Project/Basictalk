"""Tests for the OpenAI Responses adapter. Offline: a loopback server or a fake client.

No test calls the OpenAI API. The guard fixture below fails a test that builds
a real client. The fake key is not a real key.
"""
from __future__ import annotations

import dataclasses
import json
import math
import socket
import threading
import types
from decimal import Decimal
from typing import Any

import openai
import pytest

from app.core.costs import Usage
from app.core.providers import ProviderError, StreamCancel, StreamResult, stream_chat
from app.core.providers import openai_adapter
from app.core.providers.base import ERROR_CANCELLED, make_turns
from app.core.registry import Registry, ModelSpec, parse_registry
from app.core.storage import ConversationStore, ReplayTurn
from tests.loopback_server import LoopbackServer, Reply

TEST_KEY = "test-key-not-real-0001"
SOL = "gpt-6.2-sol"
LUNA = "gpt-6-luna"
PLAIN = "gpt-test-plain"
OPENAI_ENV = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID",
              "OPENAI_ADMIN_KEY", "OPENAI_WEBHOOK_SECRET")

_SOL_DOC = {
    "provider": "openai", "id": SOL, "label": "Sol", "input_per_mtok": 2.0,
    "output_per_mtok": 10.0, "cache_read_per_mtok": 0.10,
    "cache_write_per_mtok": {"30m": 2.50, "12h": 5.0}, "price_tiers": [],
    "efforts": ["low", "medium", "high"], "default_effort": "medium",
    "thinking_always_on": True,
}
_LUNA_DOC = {
    "provider": "openai", "id": LUNA, "label": "Luna", "input_per_mtok": 0.1,
    "output_per_mtok": 0.5, "cache_read_per_mtok": 0.01,
    "cache_write_per_mtok": {"30m": 0.125, "12h": None}, "price_tiers": [],
    "efforts": ["off", "low", "medium"], "default_effort": "low",
    "off": {"effort": "none"}, "thinking_always_on": False,
}
_PLAIN_DOC = {
    "provider": "openai", "id": PLAIN, "label": "Plain", "input_per_mtok": 1.0,
    "output_per_mtok": 1.0, "cache_read_per_mtok": 0.5, "cache_write_per_mtok": {},
    "price_tiers": [], "efforts": ["off", "low"], "default_effort": "low",
    "off": {}, "thinking_always_on": False,
}

USAGE = {
    "input_tokens": 1000, "output_tokens": 200,
    "input_tokens_details": {
        "cached_tokens": 400, "cache_write_tokens": 100,
        "cache_write_tokens_details": {"ttl_30m_tokens": 100, "ttl_12h_tokens": 0},
    },
    "output_tokens_details": {"reasoning_tokens": 50},
}
REASONING_ITEM = {
    "id": "rs_1", "type": "reasoning", "encrypted_content": "enc-blob",
    "summary": [{"type": "summary_text", "text": "Think"}],
}
MESSAGE_ITEM = {
    "id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
    "content": [{"type": "output_text", "text": "Hello", "annotations": []}],
}


REAL_NEW_CLIENT = openai_adapter._new_client
REFUSAL_ITEM = {
    "id": "msg_2", "type": "message", "role": "assistant", "status": "completed",
    "content": [{"type": "refusal", "refusal": "I cannot help with that."}],
}


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """Clear OpenAI environment settings. Fail if a test builds the real vendor client."""
    for name in OPENAI_ENV:
        monkeypatch.delenv(name, raising=False)

    def refuse(api_key: str) -> None:
        raise AssertionError("a test must inject a client")

    monkeypatch.setattr(openai_adapter, "_new_client", refuse)


@pytest.fixture
def real_client(monkeypatch, server):
    """Use the real client builder, with API_URL moved to the loopback server."""
    monkeypatch.setattr(openai_adapter, "_new_client", REAL_NEW_CLIENT)
    monkeypatch.setattr(openai_adapter, "API_URL", server.url + "/v1")
    return server


@pytest.fixture
def server():
    with LoopbackServer() as fake:
        yield fake


def _registry() -> Registry:
    text = json.dumps({"models": [_SOL_DOC, _LUNA_DOC, _PLAIN_DOC]})
    return parse_registry(text, "test-models.json")


@pytest.fixture
def registry() -> Registry:
    return _registry()


def _spec(registry: Registry, model_id: str = SOL) -> ModelSpec:
    return registry.get("openai", model_id)


def _turns(*pairs: tuple[str, str, Any]) -> list[ReplayTurn]:
    return [ReplayTurn(role=r, text=t, raw_content=raw) for r, t, raw in pairs]


def _user(text: str = "hi") -> list[ReplayTurn]:
    return _turns(("user", text, None))


def _ev(kind: str, **fields: Any) -> tuple[str, dict[str, Any]]:
    return kind, {"type": kind, **fields}


def _created(model: str = SOL) -> tuple[str, dict[str, Any]]:
    return _ev("response.created", response={"id": "resp_1", "model": model,
                                             "status": "in_progress", "output": [], "usage": None})


def _text(delta: str) -> tuple[str, dict[str, Any]]:
    return _ev("response.output_text.delta", delta=delta, item_id="msg_1",
               output_index=1, content_index=0)


def _summary(delta: str, index: int = 0) -> tuple[str, dict[str, Any]]:
    return _ev("response.reasoning_summary_text.delta", delta=delta, item_id="rs_1",
               output_index=0, summary_index=index)


def _done(model: str = SOL, usage: Any = USAGE, output: Any = None,
          status: str = "completed", incomplete: Any = None) -> tuple[str, dict[str, Any]]:
    response = {"id": "resp_1", "model": model, "status": status, "usage": usage,
                "output": [REASONING_ITEM, MESSAGE_ITEM] if output is None else output,
                "incomplete_details": incomplete}
    kind = "response.incomplete" if status == "incomplete" else "response.completed"
    return _ev(kind, response=response)


def _stream(server: LoopbackServer, spec: ModelSpec, registry: Registry, *,
            effort: str = "high", on_delta=None, cancel: StreamCancel | None = None,
            api_key: str = TEST_KEY) -> StreamResult:
    client = openai.OpenAI(api_key=api_key, base_url=server.url + "/v1", max_retries=0,
                           timeout=5.0)
    try:
        return stream_chat(_user(), spec=spec, api_key=api_key, effort=effort,
                           registry=registry, client=client, on_delta=on_delta, cancel=cancel)
    finally:
        client.close()


def _convert(value: Any) -> Any:
    if isinstance(value, dict):
        return _Obj(value)
    if isinstance(value, list):
        return [_convert(item) for item in value]
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, _Obj):
        return {key: _plain(item) for key, item in vars(value).items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


class _Obj:
    """A stand-in for a parsed SDK object. Attributes come from a dict."""

    def __init__(self, data: dict[str, Any]) -> None:
        for key, value in data.items():
            setattr(self, key, _convert(value))

    def model_dump(self, **_: Any) -> dict[str, Any]:
        return _plain(self)


class _FakeStream:
    """Yields events. A callable entry runs at that point in the stream."""

    def __init__(self, entries: list[Any]) -> None:
        self.entries = entries
        self.closed = False

    def __iter__(self):
        for entry in self.entries:
            if callable(entry):
                entry()
                continue
            kind, data = entry
            yield _Obj(data)

    def close(self) -> None:
        self.closed = True


class _FakeClient:
    def __init__(self, stream: _FakeStream) -> None:
        self.responses = types.SimpleNamespace(create=lambda **params: self._open(params))
        self.stream = stream
        self.params: dict[str, Any] = {}
        self.closed = False

    def _open(self, params: dict[str, Any]) -> _FakeStream:
        self.params = params
        return self.stream

    def close(self) -> None:
        self.closed = True


def _http_error(status: int, error: dict[str, Any] | None) -> Reply:
    body = json.dumps({"error": error} if error is not None else {}).encode()
    return Reply(status=status, body=body)


# --- Request building -----------------------------------------------------

def test_request_has_the_stateless_fields(registry):
    params = openai_adapter.build_params(_user(), _spec(registry), system_prompt="be brief",
                                         prompt_caching=False, effort="high")
    assert params == {
        "model": SOL,
        "input": [{"role": "user", "content": "hi"}],
        "store": False,
        "stream": True,
        "include": ["reasoning.encrypted_content"],
        "reasoning": {"effort": "high", "summary": "auto"},
        "instructions": "be brief",
    }


def test_off_sends_the_registry_fragment(registry):
    params = openai_adapter.build_params(_user(), _spec(registry, LUNA), system_prompt="",
                                         prompt_caching=False, effort="off")
    assert params["reasoning"] == {"effort": "none"}
    assert "instructions" not in params


def test_off_with_an_empty_rule_sends_no_reasoning_field(registry):
    params = openai_adapter.build_params(_user(), _spec(registry, PLAIN), system_prompt="",
                                         prompt_caching=False, effort="off")
    assert "reasoning" not in params


def test_off_rule_with_a_thinking_key_is_refused(registry):
    spec = dataclasses.replace(_spec(registry, LUNA), off_request={"thinking": {"type": "disabled"}})
    with pytest.raises(ValueError, match="not supported for OpenAI"):
        openai_adapter.build_params(_user(), spec, system_prompt="", prompt_caching=False,
                                    effort="off")


def test_effort_not_offered_by_the_model_is_refused(registry):
    with pytest.raises(ValueError, match="not offered"):
        openai_adapter.build_params(_user(), _spec(registry), system_prompt="",
                                    prompt_caching=False, effort="max")


def test_no_prompt_cache_or_token_cap_field_is_sent(registry):
    params = openai_adapter.build_params(_user(), _spec(registry), system_prompt="",
                                         prompt_caching=True, effort="low")
    assert "max_output_tokens" not in params
    assert not any("cache" in key for key in params)


# --- Replay and neutral input ---------------------------------------------

def test_openai_raw_items_are_replayed_unchanged(registry):
    raw = [REASONING_ITEM, MESSAGE_ITEM]
    turns = _turns(("user", "hi", None), ("assistant", "Hello", raw), ("user", "again", None))
    params = openai_adapter.build_params(turns, _spec(registry), system_prompt="",
                                         prompt_caching=False, effort="high")
    assert params["input"] == [
        {"role": "user", "content": "hi"},
        REASONING_ITEM,
        MESSAGE_ITEM,
        {"role": "user", "content": "again"},
    ]


def test_foreign_raw_block_is_never_sent(registry):
    foreign = [{"type": "thinking", "thinking": "secret-thought", "signature": "sig-1"},
               {"type": "text", "text": "Hi there"}]
    turns = _turns(("user", "hi", None), ("assistant", "Hi there", foreign), ("user", "more", None))
    params = openai_adapter.build_params(turns, _spec(registry), system_prompt="",
                                         prompt_caching=False, effort="high")
    sent = json.dumps(params["input"])
    assert "secret-thought" not in sent
    assert "sig-1" not in sent
    assert params["input"][1] == {"role": "assistant", "content": "Hi there"}


def test_merged_turns_with_a_foreign_block_send_text_only(registry):
    foreign = [{"type": "thinking", "thinking": "hidden", "signature": "s"},
               {"type": "text", "text": "A"}]
    turns = _turns(("user", "hi", None), ("assistant", "A", foreign),
                   ("assistant", "B", None), ("user", "more", None))
    params = openai_adapter.build_params(turns, _spec(registry), system_prompt="",
                                         prompt_caching=False, effort="high")
    sent = json.dumps(params["input"])
    assert "hidden" not in sent
    assert "A" in sent and "B" in sent


def test_attachments_are_refused(registry):
    from app.core.providers.base import Message

    message = Message(role="user", text="hi", attachments=("image",))
    with pytest.raises(ValueError, match="attachments"):
        openai_adapter._wire_items(message)


def test_a_claude_turn_from_the_store_is_text_only_for_openai(tmp_path, registry):
    store = ConversationStore(tmp_path / "data")
    conv = store.create(provider="anthropic", model="claude-haiku-5-5", effort="medium").id
    claude = StreamResult(
        provider="anthropic", requested_model="claude-haiku-5-5", replied_model="claude-haiku-5-5",
        effort="medium", text="Hi", thinking="",
        raw_content=[{"type": "thinking", "thinking": "t", "signature": "sig-claude"},
                     {"type": "text", "text": "Hi"}],
        usage=Usage(uncached_input=1, output=1), stop_reason="end_turn", partial=False,
        estimated=False, cost_usd=Decimal("0"),
    )
    store.append_turns(conv, make_turns(claude, user_text="hello"))
    replayed = store.replay(conv, "openai", SOL)
    params = openai_adapter.build_params(
        replayed + [ReplayTurn("user", "next", None)], _spec(registry), system_prompt="",
        prompt_caching=False, effort="high")
    assert "sig-claude" not in json.dumps(params["input"])
    assert params["input"][1] == {"role": "assistant", "content": "Hi"}


def test_a_replied_snapshot_id_stops_raw_replay_for_the_alias(tmp_path, registry):
    """Not confirmed that OpenAI returns a snapshot id. This test shows the effect if it does."""
    store = ConversationStore(tmp_path / "data")
    conv = store.create(provider="openai", model=SOL, effort="high").id
    result = StreamResult(
        provider="openai", requested_model=SOL, replied_model=f"{SOL}-2026-11-30",
        effort="high", text="Hello", thinking="", raw_content=[REASONING_ITEM, MESSAGE_ITEM],
        usage=Usage(uncached_input=1, output=1), stop_reason="completed", partial=False,
        estimated=False, cost_usd=None,
    )
    store.append_turns(conv, make_turns(result, user_text="hi"))
    assert store.replay(conv, "openai", SOL)[1].raw_content is None
    assert store.replay(conv, "openai", f"{SOL}-2026-11-30")[1].raw_content is not None


# --- Streaming over the loopback server ------------------------------------

def test_complete_reply_has_text_thinking_raw_usage_and_cost(server, registry):
    server.replies = [Reply(events=[_created(), _summary("Think"), _text("He"), _text("llo"),
                                    _done()])]
    result = _stream(server, _spec(registry), registry)
    assert result.text == "Hello"
    assert result.thinking == "Think"
    assert result.raw_content == [REASONING_ITEM, MESSAGE_ITEM]
    assert result.replied_model == SOL
    assert result.partial is False and result.estimated is False
    assert result.stop_reason == "completed"
    assert result.usage == Usage(uncached_input=500, cache_read=400, cache_write_30m=100, output=200)
    # 500 x $2 + 400 x $0.10 + 100 x $2.50 + 200 x $10, per million tokens.
    assert result.cost_usd == Decimal("0.00329")
    request = server.last
    assert request.path == "/v1/responses"
    assert request.headers["authorization"] == f"Bearer {TEST_KEY}"
    assert "openai-organization" not in request.headers
    assert "openai-project" not in request.headers
    assert request.body["store"] is False


def test_reasoning_summary_parts_are_separated(server, registry):
    server.replies = [Reply(events=[_created(), _summary("A", 0), _summary("B", 1), _text("ok"),
                                    _done()])]
    result = _stream(server, _spec(registry), registry)
    assert result.thinking == "A\n\nB"


def test_cost_uses_the_replied_model_prices(server, registry):
    server.replies = [Reply(events=[_created(LUNA), _text("ok"), _done(model=LUNA)])]
    result = _stream(server, _spec(registry), registry)
    assert result.replied_model == LUNA
    # Luna: 500 x $0.10 + 400 x $0.01 + 100 x $0.125 + 200 x $0.50, per million tokens.
    assert result.cost_usd == Decimal("0.0001665")


def test_unknown_replied_model_has_no_cost(server, registry):
    server.replies = [Reply(events=[_created(), _text("ok"), _done(model="gpt-unknown-9")])]
    result = _stream(server, _spec(registry), registry)
    assert result.replied_model == "gpt-unknown-9"
    assert result.cost_usd is None
    assert result.estimated is False


def test_cache_writes_without_a_ttl_split_count_as_30_minutes(registry):
    usage = {"input_tokens": 300, "output_tokens": 5,
             "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 100}}
    stream = _FakeStream([_created(), _text("ok"), _done(usage=usage, output=[MESSAGE_ITEM])])
    client = _FakeClient(stream)
    result = stream_chat(_user(), spec=_spec(registry), api_key=TEST_KEY, effort="low",
                         registry=registry, client=client)
    assert result.usage.cache_write_30m == 100
    assert result.usage.uncached_input == 200


def test_usage_that_does_not_add_up_is_estimated_without_cost(registry):
    usage = {"input_tokens": 100, "output_tokens": 4,
             "input_tokens_details": {"cached_tokens": 900, "cache_write_tokens": 0}}
    client = _FakeClient(_FakeStream([_created(), _text("abcd"), _done(usage=usage)]))
    result = stream_chat(_user(), spec=_spec(registry), api_key=TEST_KEY, effort="low",
                         registry=registry, client=client)
    assert result.partial is False
    assert result.estimated is True
    assert result.cost_usd is None
    assert result.usage.output == math.ceil(len("abcd") / 4)


def test_incomplete_reply_is_finished_with_its_stop_reason(server, registry):
    server.replies = [Reply(events=[
        _created(), _text("partly"),
        _done(status="incomplete", incomplete={"reason": "max_output_tokens"}),
    ])]
    result = _stream(server, _spec(registry), registry)
    assert result.partial is False
    assert result.stop_reason == "max_tokens"  # the app's name for a cut reply
    assert result.usage.output == 200


def test_content_filter_stop_is_the_refusal_stop_reason(server, registry):
    server.replies = [Reply(events=[
        _created(), _text("partly"),
        _done(status="incomplete", incomplete={"reason": "content_filter"}),
    ])]
    result = _stream(server, _spec(registry), registry)
    assert result.partial is False
    assert result.stop_reason == "refusal"


def test_normal_completion_keeps_the_completed_stop_reason(server, registry):
    server.replies = [Reply(events=[_created(), _text("ok"), _done(output=[MESSAGE_ITEM])])]
    result = _stream(server, _spec(registry), registry)
    assert result.stop_reason == "completed"


def _refusal(delta: str) -> tuple[str, dict[str, Any]]:
    return _ev("response.refusal.delta", delta=delta, item_id="msg_2",
               output_index=0, content_index=0)


def test_refusal_is_streamed_as_text_with_the_refusal_stop_reason(server, registry):
    server.replies = [Reply(events=[
        _created(), _refusal("I cannot "), _refusal("help."),
        _done(output=[REFUSAL_ITEM]),
    ])]
    result = _stream(server, _spec(registry), registry)
    assert result.partial is False
    assert result.text == "I cannot help."
    assert result.stop_reason == "refusal"
    assert result.raw_content == [REFUSAL_ITEM]


def test_refusal_message_replays_unchanged(registry):
    turns = _turns(("user", "hi", None), ("assistant", "I cannot help.", [REFUSAL_ITEM]),
                   ("user", "why", None))
    params = openai_adapter.build_params(turns, _spec(registry), system_prompt="",
                                         prompt_caching=False, effort="high")
    assert params["input"][1] == REFUSAL_ITEM


def test_cloud_request_sends_only_the_given_key(real_client, registry, monkeypatch):
    """Fails on the old code: org, project and custom headers came from the environment."""
    monkeypatch.setenv("OPENAI_API_KEY", "env-key-fake-0001")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-env-fake")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-env-fake")
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "admin-env-fake")
    monkeypatch.setenv("OPENAI_WEBHOOK_SECRET", "hook-env-fake")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Env-Test: custom-env-fake\n"
                                                "Authorization: Bearer env-auth-fake")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/unused")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    real_client.replies = [Reply(events=[_created(), _text("ok"), _done(output=[MESSAGE_ITEM])])]
    result = stream_chat(_user(), spec=_spec(registry), api_key=TEST_KEY, effort="low",
                         registry=registry)
    assert result.text == "ok"
    assert real_client.count == 1
    headers = real_client.last.headers
    assert headers["authorization"] == f"Bearer {TEST_KEY}"
    assert "openai-organization" not in headers
    assert "openai-project" not in headers
    assert "x-env-test" not in headers
    assert "env-auth-fake" not in json.dumps(headers)


def test_cloud_key_is_not_sent_to_a_redirect_target(real_client, registry, monkeypatch):
    """Fails on the old code: the SDK followed the redirect and sent the prompt to the target."""
    with LoopbackServer() as target:
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        real_client.replies = [Reply(status=307, headers={"Location": target.url + "/v1/responses"},
                                     body=b"")]
        target.replies = [Reply(events=[_created(), _text("moved"), _done(output=[MESSAGE_ITEM])])]
        try:
            result = stream_chat(_user(), spec=_spec(registry), api_key=TEST_KEY, effort="low",
                                 registry=registry)
        except ProviderError:
            result = None
        assert result is None or result.partial is True
        assert target.count == 0
        assert real_client.count == 1


def test_result_repr_never_holds_the_key(server, registry):
    server.replies = [Reply(events=[_created(), _text("ok"), _done()])]
    result = _stream(server, _spec(registry), registry)
    assert TEST_KEY not in repr(result)
    assert TEST_KEY not in json.dumps(dataclasses.asdict(result), default=str)


def test_stream_without_the_final_response_is_a_partial_network_error(server, registry):
    server.replies = [Reply(events=[_created(), _text("He")])]
    result = _stream(server, _spec(registry), registry)
    assert result.partial is True
    assert result.error_kind == "network"
    assert result.text == "He"
    assert result.cost_usd is None
    assert result.raw_content is None


def test_error_event_before_output_raises(server, registry):
    server.replies = [Reply(events=[
        _ev("error", code="server_error", message="boom", param=None)])]
    with pytest.raises(ProviderError) as caught:
        _stream(server, _spec(registry), registry)
    assert caught.value.kind == "api_error"


def test_failed_response_after_output_is_a_partial_result(server, registry):
    failed = _ev("response.failed", response={
        "id": "resp_1", "model": SOL, "status": "failed", "output": [], "usage": None,
        "error": {"code": "server_error", "message": "upstream down"}})
    server.replies = [Reply(events=[_created(), _text("He"), failed])]
    result = _stream(server, _spec(registry), registry)
    assert result.partial is True
    assert result.error_kind == "api_error"
    assert "upstream down" in result.error
    assert result.cost_usd is None


# --- Errors before output ---------------------------------------------------

@pytest.mark.parametrize(("status", "error", "kind"), [
    (401, {"message": "bad key", "type": "invalid_request_error", "code": "invalid_api_key"},
     "bad_key"),
    (403, {"message": "no access"}, "bad_key"),
    (429, {"message": "slow down", "code": "rate_limit_exceeded"}, "rate_limit"),
    (503, {"message": "busy"}, "overloaded"),
    (500, {"message": "oops"}, "api_error"),
])
def test_http_errors_before_output_raise_a_kind(server, registry, status, error, kind):
    server.replies = [_http_error(status, error)]
    with pytest.raises(ProviderError) as caught:
        _stream(server, _spec(registry), registry)
    assert caught.value.kind == kind
    assert server.count == 1  # max_retries=0: no second request


def test_bad_request_shows_details_with_the_key_removed(server, registry):
    server.replies = [_http_error(400, {"message": f"bad field, key {TEST_KEY}",
                                        "code": "invalid_request_error"})]
    with pytest.raises(ProviderError) as caught:
        _stream(server, _spec(registry), registry)
    assert caught.value.kind == "bad_request"
    assert "bad field" in caught.value.message
    assert TEST_KEY not in caught.value.message


def test_bad_key_message_never_echoes_the_key(server, registry):
    server.replies = [_http_error(401, {"message": f"Incorrect key {TEST_KEY}",
                                        "code": "invalid_api_key"})]
    with pytest.raises(ProviderError) as caught:
        _stream(server, _spec(registry), registry)
    assert TEST_KEY not in caught.value.message


def test_no_key_is_refused_before_any_request(server, registry):
    with pytest.raises(ProviderError) as caught:
        stream_chat(_user(), spec=_spec(registry), api_key="", effort="high", registry=registry)
    assert caught.value.kind == "bad_key"
    assert server.count == 0


def test_connection_refused_is_a_network_error(registry):
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()  # nothing listens on this port now
    client = openai.OpenAI(api_key=TEST_KEY, base_url=f"http://127.0.0.1:{port}/v1",
                           max_retries=0, timeout=3.0)
    try:
        with pytest.raises(ProviderError) as caught:
            stream_chat(_user(), spec=_spec(registry), api_key=TEST_KEY, effort="low",
                        registry=registry, client=client)
    finally:
        client.close()
    assert caught.value.kind == "network"


# --- Cancel -----------------------------------------------------------------

def test_cancel_before_the_request_sends_nothing(server, registry):
    cancel = StreamCancel()
    cancel.cancel()
    result = _stream(server, _spec(registry), registry, cancel=cancel)
    assert server.count == 0
    assert result.partial is True
    assert result.error_kind == ERROR_CANCELLED
    assert result.cost_usd is None


def test_cancel_right_after_created_has_no_cost(registry):
    cancel = StreamCancel()
    stream = _FakeStream([_created(), cancel.cancel, _text("late"), _done()])
    client = _FakeClient(stream)
    result = stream_chat(_user(), spec=_spec(registry), api_key=TEST_KEY, effort="low",
                         registry=registry, client=client, cancel=cancel)
    assert result.partial is True
    assert result.error_kind == ERROR_CANCELLED
    assert result.text == ""
    assert result.cost_usd is None
    assert result.estimated is True
    assert result.raw_content is None
    assert stream.closed is True


def test_cancel_mid_stream_on_a_loopback_server_is_partial(server, registry):
    cancel = StreamCancel()
    server.replies = [Reply(events=[_created(), _text("He")], hold=threading.Event())]

    def on_delta(kind: str, text: str) -> None:
        cancel.cancel()

    result = _stream(server, _spec(registry), registry, on_delta=on_delta, cancel=cancel)
    assert result.partial is True
    assert result.error_kind == ERROR_CANCELLED
    assert result.text == "He"
    assert result.cost_usd is None
    assert result.usage.output == math.ceil(len("He") / 4)


def test_cancel_after_a_complete_reply_keeps_the_result(registry):
    cancel = StreamCancel()
    client = _FakeClient(_FakeStream([_created(), _text("Hi"), _done(output=[MESSAGE_ITEM]),
                                      cancel.cancel]))
    result = stream_chat(_user(), spec=_spec(registry), api_key=TEST_KEY, effort="low",
                         registry=registry, client=client, cancel=cancel)
    assert result.partial is False
    assert result.text == "Hi"
    assert result.cost_usd is not None
