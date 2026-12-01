"""Tests for the provider dispatch in app.core.providers. Offline: the adapters are replaced."""
from __future__ import annotations

import dataclasses
import json

import pytest

from app.core.providers import (
    SUPPORTED_PROVIDERS,
    StreamResult,
    UnsupportedProviderError,
    gemini_adapter,
    local_adapter,
    openai_adapter,
    stream_chat,
)
from app.core.providers import anthropic_adapter
from app.core.registry import ModelSpec, parse_registry
from app.core.storage import ReplayTurn


def _spec(provider: str, model_id: str, base_url: str | None = None) -> ModelSpec:
    doc = {
        "provider": provider, "id": model_id, "label": model_id, "input_per_mtok": 1.0,
        "output_per_mtok": 1.0, "cache_read_per_mtok": 0.1, "cache_write_per_mtok": {},
        "price_tiers": [], "efforts": ["off", "low"], "default_effort": "low",
        "thinking_always_on": False, "off": {},
    }
    if provider == "local":
        doc["base_url"] = base_url or "http://127.0.0.1:9/v1"
    registry = parse_registry(json.dumps({"models": [doc]}), "test-models.json")
    return registry.get(provider, model_id)


def _recorder(monkeypatch, module, sentinel: StreamResult) -> list[dict]:
    calls: list[dict] = []

    def fake(turns, **kwargs):
        calls.append(kwargs)
        return sentinel

    monkeypatch.setattr(module, "stream_chat", fake)
    return calls


@pytest.fixture
def sentinel() -> StreamResult:
    return StreamResult(
        provider="x", requested_model="x", replied_model="x", effort="low", text="", thinking="",
        raw_content=None, usage=None, stop_reason=None, partial=False, estimated=False,
        cost_usd=None,
    )


def test_the_supported_providers_are_anthropic_openai_google_and_local():
    assert SUPPORTED_PROVIDERS == frozenset({"anthropic", "openai", "google", "local"})


def test_openai_models_go_to_the_openai_adapter(monkeypatch, sentinel):
    calls = _recorder(monkeypatch, openai_adapter, sentinel)
    spec = _spec("openai", "gpt-test")
    result = stream_chat([ReplayTurn("user", "hi", None)], spec=spec, api_key="k", effort="low")
    assert result is sentinel
    assert calls[0]["spec"] is spec


def test_google_models_go_to_the_gemini_adapter(monkeypatch, sentinel):
    calls = _recorder(monkeypatch, gemini_adapter, sentinel)
    spec = _spec("google", "gemini-test")
    result = stream_chat([ReplayTurn("user", "hi", None)], spec=spec, api_key="k", effort="low")
    assert result is sentinel
    assert calls[0]["spec"] is spec
    assert calls[0]["api_key"] == "k"


def test_local_models_go_to_the_local_adapter_even_without_a_key(monkeypatch, sentinel):
    calls = _recorder(monkeypatch, local_adapter, sentinel)
    spec = _spec("local", "gemma4:latest")
    result = stream_chat([ReplayTurn("user", "hi", None)], spec=spec, api_key="", effort="off")
    assert result is sentinel
    assert calls[0]["spec"] is spec


def test_anthropic_models_still_go_to_the_anthropic_adapter(monkeypatch, sentinel):
    calls = _recorder(monkeypatch, anthropic_adapter, sentinel)
    spec = _spec("anthropic", "claude-test")
    stream_chat([ReplayTurn("user", "hi", None)], spec=spec, api_key="k", effort="low")
    assert calls[0]["spec"] is spec


def test_a_provider_with_no_adapter_is_refused():
    spec = dataclasses.replace(_spec("openai", "gpt-test"), provider="mistral")
    with pytest.raises(UnsupportedProviderError):
        stream_chat([ReplayTurn("user", "hi", None)], spec=spec, api_key="k", effort="low")
