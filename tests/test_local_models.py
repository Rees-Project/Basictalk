"""Tests for local model discovery. Offline: loopback test servers and closed ports only.

No test reads models.json for its endpoints. Every endpoint is a test server.
"""
from __future__ import annotations

import json
import threading
import socket
import time

import pytest

from app.core.providers import local_adapter
from app.core.providers.local_models import LocalModel, discover_local_models
from app.core.registry import LocalEndpoint, ModelSpec, Prices
from app.core.storage import ReplayTurn
from tests.loopback_server import LoopbackServer, Reply

PLACEHOLDER = "ollama"
LISTING = json.dumps({"object": "list", "data": [
    {"id": "gemma4:latest", "object": "model"},
    {"id": "llama3:8b", "object": "model"},
]}).encode()


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        monkeypatch.delenv(name, raising=False)


def _closed_port_url() -> str:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()  # nothing listens on this port now
    return f"http://127.0.0.1:{port}/v1"


def _endpoint(name: str, url: str, key: str = PLACEHOLDER) -> LocalEndpoint:
    return LocalEndpoint(name=name, base_url=url, api_key=key)


def test_models_from_a_live_endpoint_keep_url_and_placeholder_key():
    with LoopbackServer() as server:
        server.replies = [Reply(body=LISTING)]
        result = discover_local_models([_endpoint("Good", server.url + "/v1")])
        assert [m.model_id for m in result.models] == ["gemma4:latest", "llama3:8b"]
        first = result.models[0]
        assert first == LocalModel("Good", server.url + "/v1", PLACEHOLDER, "gemma4:latest")
        assert result.errors == {}
        assert server.last.headers["authorization"] == f"Bearer {PLACEHOLDER}"
        assert "openai-organization" not in server.last.headers


def test_dead_and_slow_endpoints_do_not_stop_the_good_one():
    with LoopbackServer() as good, LoopbackServer() as slow:
        good.replies = [Reply(body=LISTING)]
        slow.replies = [Reply(body=LISTING, delay_s=10.0)]
        endpoints = [
            _endpoint("Slow", slow.url + "/v1"),
            _endpoint("Dead", _closed_port_url()),
            _endpoint("Good", good.url + "/v1"),
        ]
        started = time.monotonic()
        result = discover_local_models(endpoints)
        elapsed = time.monotonic() - started
    assert elapsed < 3.5
    assert [m.endpoint_name for m in result.models] == ["Good", "Good"]
    # Either the probe's own 3 s limit or the deadline reports the slow endpoint.
    assert result.errors["Slow"] in ("no answer within 3 seconds",
                                     "could not list models (network)")
    assert result.errors["Dead"] == "could not list models (network)"


def test_a_refused_key_is_an_error_with_a_kind_only():
    with LoopbackServer() as server:
        server.replies = [Reply(status=401, body=json.dumps(
            {"error": {"message": "bad", "code": "invalid_api_key"}}).encode())]
        result = discover_local_models([_endpoint("Good", server.url + "/v1")])
    assert result.models == ()
    assert result.errors == {"Good": "could not list models (bad_key)"}


def test_duplicate_endpoints_are_probed_once():
    with LoopbackServer() as server:
        server.replies = [Reply(body=LISTING)]
        result = discover_local_models([
            _endpoint("A", server.url + "/v1"),
            _endpoint("B", server.url + "/v1/"),  # the same URL with a trailing slash
        ])
        assert server.count == 1
    assert [m.endpoint_name for m in result.models] == ["A", "A"]


def test_models_already_known_are_not_listed_again():
    with LoopbackServer() as server:
        server.replies = [Reply(body=LISTING)]
        known = ModelSpec(
            provider="local", id="llama3:8b", label="known", prices=Prices(0.0, 0.0, 0.0, {}),
            price_tiers=(), efforts=("off",), default_effort="off", off_request={},
            thinking_always_on=False, base_url=server.url + "/v1",
        )
        result = discover_local_models([_endpoint("Good", server.url + "/v1")], known=[known])
    assert [m.model_id for m in result.models] == ["gemma4:latest"]


def test_a_discovered_model_is_a_local_spec_with_no_thinking_control():
    with LoopbackServer() as server:
        server.replies = [Reply(body=LISTING)]
        model = discover_local_models([_endpoint("Good", server.url + "/v1")]).models[0]
    spec = model.spec()
    assert spec.provider == "local"
    assert spec.id == "gemma4:latest"
    assert spec.efforts == ("off",)
    assert spec.off_request == {}
    assert spec.base_url == server.url + "/v1"
    params = local_adapter.build_params([ReplayTurn("user", "hi", None)], spec,
                                        system_prompt="", effort="off")
    assert "reasoning_effort" not in params


def test_no_endpoints_gives_an_empty_result():
    result = discover_local_models([])
    assert result.models == ()
    assert result.errors == {}


def test_a_listing_with_no_models_is_not_an_error():
    with LoopbackServer() as server:
        server.replies = [Reply(body=json.dumps({"object": "list", "data": []}).encode())]
        result = discover_local_models([_endpoint("Empty", server.url + "/v1")])
    assert result.models == ()
    assert result.errors == {}


def _probe_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("local-discovery")]


def test_unfinished_probes_end_at_the_deadline():
    """Fails on the old code: a server that sends one byte at a time kept the probe thread alive."""
    with LoopbackServer() as server:
        server.replies = [Reply(body=LISTING, trickle_s=0.1)]
        started = time.monotonic()
        result = discover_local_models([_endpoint("Slow", server.url + "/v1")])
        elapsed = time.monotonic() - started
        assert elapsed < 3.5
        assert result.models == ()
        assert result.errors == {"Slow": "no answer within 3 seconds"}
        probes = _probe_threads()
        for thread in probes:
            thread.join(2.0)
        assert [t.name for t in probes if t.is_alive()] == []


def test_discovery_sends_only_the_placeholder_and_ignores_the_environment(monkeypatch):
    """Fails on the old code: the proxy took the request and the SDK added org and custom headers."""
    with LoopbackServer() as server, LoopbackServer() as proxy:
        monkeypatch.setenv("OPENAI_API_KEY", "env-key-fake-0001")
        monkeypatch.setenv("OPENAI_ORG_ID", "org-env-fake")
        monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-env-fake")
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Env-Test: custom-env-fake\n"
                                                    "Authorization: Bearer env-auth-fake")
        monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/unused")
        monkeypatch.setenv("HTTP_PROXY", proxy.url)
        monkeypatch.setenv("ALL_PROXY", proxy.url)
        server.replies = [Reply(body=LISTING)]
        result = discover_local_models([_endpoint("Good", server.url + "/v1")])
        assert [m.model_id for m in result.models] == ["gemma4:latest", "llama3:8b"]
        assert server.count == 1
        assert proxy.count == 0
        headers = server.last.headers
        assert headers["authorization"] == f"Bearer {PLACEHOLDER}"
        assert "openai-organization" not in headers
        assert "openai-project" not in headers
        assert "x-env-test" not in headers
        assert "env-auth-fake" not in json.dumps(headers)


def test_discovery_does_not_follow_a_redirect():
    """Fails on the old code: the SDK followed the redirect and listed the target's models."""
    with LoopbackServer() as origin, LoopbackServer() as moved:
        moved.replies = [Reply(body=LISTING)]
        origin.replies = [Reply(status=307, headers={"Location": moved.url + "/v1/models"},
                                body=b"")]
        result = discover_local_models([_endpoint("Origin", origin.url + "/v1")])
        assert moved.count == 0
        assert result.models == ()
        assert "Origin" in result.errors
