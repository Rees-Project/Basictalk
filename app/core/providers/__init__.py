"""Streamed chat for each provider. No Qt.

Call ``stream_chat`` from a worker thread. It blocks until the reply ends,
fails or is cancelled. Each provider has its own adapter module. The
``SUPPORTED_PROVIDERS`` set lists the providers that have an adapter.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from app.core.files import FileCache
from app.core.providers import anthropic_adapter, gemini_adapter, local_adapter, openai_adapter
from app.core.providers.base import (
    ERROR_KINDS,
    Message,
    ProviderError,
    StreamCancel,
    StreamResult,
    build_messages,
    ledger_entry,
    make_turns,
)
from app.core.registry import ModelSpec, Registry
from app.core.storage import ReplayTurn

SUPPORTED_PROVIDERS = frozenset({
    anthropic_adapter.PROVIDER,
    openai_adapter.PROVIDER,
    gemini_adapter.PROVIDER,
    local_adapter.PROVIDER,
})


class UnsupportedProviderError(ValueError):
    """The model's provider has no adapter yet."""


def stream_chat(
    turns: Sequence[ReplayTurn],
    *,
    spec: ModelSpec,
    api_key: str,
    system_prompt: str = "",
    prompt_caching: bool = False,
    effort: str,
    cancel: StreamCancel | None = None,
    on_delta: Callable[[str, str], None] | None = None,
    registry: Registry | None = None,
    client: Any = None,
    file_cache: FileCache | None = None,
) -> StreamResult:
    """Stream one reply for ``spec`` and return a StreamResult.

    ``turns`` must end with a user turn. ``effort`` must be one of the
    model's efforts. ``on_delta(kind, text)`` gets text and thinking pieces
    as they arrive. ``file_cache`` is used only by Anthropic, for the Files API
    IDs. See the adapter for the error rules.
    """
    if spec.provider == anthropic_adapter.PROVIDER:
        return anthropic_adapter.stream_chat(
            turns,
            spec=spec,
            api_key=api_key,
            system_prompt=system_prompt,
            prompt_caching=prompt_caching,
            effort=effort,
            cancel=cancel,
            on_delta=on_delta,
            registry=registry,
            client=client,
            file_cache=file_cache,
        )
    if spec.provider == openai_adapter.PROVIDER:
        return openai_adapter.stream_chat(
            turns,
            spec=spec,
            api_key=api_key,
            system_prompt=system_prompt,
            prompt_caching=prompt_caching,
            effort=effort,
            cancel=cancel,
            on_delta=on_delta,
            registry=registry,
            client=client,
        )
    if spec.provider == gemini_adapter.PROVIDER:
        return gemini_adapter.stream_chat(
            turns,
            spec=spec,
            api_key=api_key,
            system_prompt=system_prompt,
            prompt_caching=prompt_caching,
            effort=effort,
            cancel=cancel,
            on_delta=on_delta,
            registry=registry,
            client=client,
        )
    if spec.provider == local_adapter.PROVIDER:
        return local_adapter.stream_chat(
            turns,
            spec=spec,
            api_key=api_key,
            system_prompt=system_prompt,
            prompt_caching=prompt_caching,
            effort=effort,
            cancel=cancel,
            on_delta=on_delta,
            registry=registry,
            client=client,
        )
    raise UnsupportedProviderError(f"provider {spec.provider!r} has no adapter yet")


__all__ = [
    "ERROR_KINDS",
    "SUPPORTED_PROVIDERS",
    "Message",
    "ProviderError",
    "StreamCancel",
    "StreamResult",
    "UnsupportedProviderError",
    "build_messages",
    "ledger_entry",
    "make_turns",
    "stream_chat",
]
