"""Provider-neutral types for streamed chat requests and results.

No Qt. This module uses the standard library and the app storage, costs and
ledger modules. Provider adapters import these types. The UI does not import
an adapter directly.
"""
from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.core.costs import Usage
from app.core.ledger import LedgerEntry
from app.core.storage import ReplayTurn, Turn

ROLES = ("user", "assistant")

# Error kinds. A result or a ProviderError carries one of these values.
ERROR_CANCELLED = "cancelled"
ERROR_BAD_KEY = "bad_key"
ERROR_RATE_LIMIT = "rate_limit"
ERROR_OVERLOADED = "overloaded"
ERROR_NETWORK = "network"
ERROR_BAD_REQUEST = "bad_request"
ERROR_API = "api_error"
# Stop reasons that the app shows. Adapters map the vendor names to these.
STOP_MAX_TOKENS = "max_tokens"
STOP_REFUSAL = "refusal"
ERROR_KINDS = frozenset({
    ERROR_CANCELLED, ERROR_BAD_KEY, ERROR_RATE_LIMIT, ERROR_OVERLOADED,
    ERROR_NETWORK, ERROR_BAD_REQUEST, ERROR_API,
})


class ProviderError(Exception):
    """A request failed before the first output. ``kind`` is one of ERROR_KINDS.

    The message never contains the API key.
    """

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message


@dataclass(frozen=True)
class Message:
    """One message for a request, without provider fields.

    ``attachments`` holds attachment kinds only, for example "image". It is
    refused by every adapter. ``files`` holds the stored copies of the files
    of a user message. Each adapter reads and sends them in its own format.
    ``raw_content`` holds the blocks to send unchanged. None means send ``text``.
    """

    role: str
    text: str = ""
    attachments: tuple[str, ...] = ()
    raw_content: list[Any] | None = None
    files: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"role must be user or assistant, got {self.role!r}")


class StreamCancel:
    """Stop one stream from another thread.

    The stream code gives this object a closer. ``cancel()`` calls the closer.
    A cancel before the closer is set makes the stream stop before it starts.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._closer: Callable[[], None] | None = None

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        """Mark the stream as cancelled and close its connection. Safe to call twice."""
        with self._lock:
            self._cancelled = True
            closer = self._closer
        if closer is not None:
            try:
                closer()
            except Exception:  # the connection may already be closed
                pass

    def set_closer(self, closer: Callable[[], None]) -> bool:
        """Store the function that closes the connection. Return False when already cancelled."""
        with self._lock:
            if self._cancelled:
                return False
            self._closer = closer
            return True


@dataclass(frozen=True)
class StreamResult:
    """The outcome of one streamed reply.

    ``partial`` is True for a cancelled, broken or failed stream. A partial
    result has no raw blocks. Its usage is estimated. ``error_kind`` and
    ``error`` are set when the stream did not finish.
    """

    provider: str
    requested_model: str
    replied_model: str
    effort: str
    text: str
    thinking: str
    raw_content: list[Any] | None
    usage: Usage
    stop_reason: str | None
    partial: bool
    estimated: bool
    cost_usd: Decimal | None
    error_kind: str | None = None
    error: str | None = None


def build_messages(turns: Sequence[ReplayTurn]) -> list[Message]:
    """Convert replay turns to messages that a request can send.

    An assistant turn with no text and no raw blocks is skipped. A turn with
    no text is skipped too, unless it has files. Leading assistant turns are
    dropped. Consecutive turns with the same role are merged. The last message
    must be a user message.
    """
    messages: list[Message] = []
    for turn in turns:
        if turn.role not in ROLES:
            raise ValueError(f"role must be user or assistant, got {turn.role!r}")
        if not turn.raw_content and not turn.text.strip() and not turn.files:
            continue
        message = Message(role=turn.role, text=turn.text, raw_content=turn.raw_content or None,
                          files=tuple(turn.files))
        if messages and messages[-1].role == message.role:
            messages[-1] = _merge(messages[-1], message)
        else:
            messages.append(message)
    while messages and messages[0].role != "user":
        messages.pop(0)
    if not messages or messages[-1].role != "user":
        raise ValueError("The last message must be a user message.")
    return messages


def message_text(message: Message) -> str:
    """Return the plain text of a message. A raw block is never returned.

    Adapters use this when they cannot replay the raw blocks of a message.
    """
    if message.text or message.raw_content is None:
        return message.text
    return "".join(
        block["text"] for block in message.raw_content
        if isinstance(block, dict) and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    )


def _merge(first: Message, second: Message) -> Message:
    """Join two messages with the same role. Text becomes one text block per message."""
    attachments = first.attachments + second.attachments
    files = first.files + second.files
    if first.raw_content is None and second.raw_content is None:
        return Message(first.role, f"{first.text}\n\n{second.text}", attachments, None, files)
    return Message(
        first.role, "", attachments,
        _blocks(first) + _blocks(second), files,
    )


def _blocks(message: Message) -> list[Any]:
    if message.raw_content is not None:
        return list(message.raw_content)
    return [{"type": "text", "text": message.text}]


def make_turns(result: StreamResult, *, user_text: str | None = None,
               files: Sequence[str] = ()) -> list[Turn]:
    """Return the storage turns for one exchange.

    The user turn comes first when ``user_text`` is given. The assistant turn
    holds the text, the thinking summary, the replied model and the counts.
    ``input_tokens`` is the whole prompt, with cache reads and writes.
    ``output_tokens`` includes thinking. ``cache_read_tokens`` and
    ``cache_write_tokens`` hold the cache counts, the write count summed over
    all TTLs. A partial result keeps no raw blocks.
    """
    turns: list[Turn] = []
    if user_text is not None:
        turns.append(Turn(role="user", text=user_text, files=list(files)))
    thinking = result.thinking or None
    turns.append(Turn(
        role="assistant",
        text=result.text,
        thinking=thinking,
        thinking_effort=result.effort if thinking is not None else "",
        provider=result.provider,
        model=result.replied_model,
        input_tokens=result.usage.prompt_tokens,
        output_tokens=result.usage.output,
        cost=None if result.cost_usd is None else float(result.cost_usd),
        partial=result.partial,
        raw_content=None if result.partial else result.raw_content,
        cache_read_tokens=result.usage.cache_read,
        cache_write_tokens=sum(result.usage.cache_write.values()),
    ))
    return turns


def ledger_entry(result: StreamResult, conv_id: str, *, timestamp: str | None = None) -> LedgerEntry:
    """Return the usage ledger row for one result.

    ``timestamp`` defaults to the local time with its UTC offset. The caller
    decides whether a result with no output is written.
    """
    stamp = timestamp or datetime.now().astimezone().isoformat(timespec="seconds")
    return LedgerEntry(
        timestamp=stamp,
        conv_id=conv_id,
        provider=result.provider,
        requested_model=result.requested_model,
        replied_model=result.replied_model,
        effort=result.effort,
        usage=result.usage,
        partial=result.partial,
        estimated=result.estimated,
        cost_usd=result.cost_usd,
    )
