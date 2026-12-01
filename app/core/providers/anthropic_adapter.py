"""Anthropic Messages API adapter for streamed chat. No Qt.

The adapter sends ``stream=True`` through the ``anthropic`` SDK and reads the
raw events itself. It does not use the SDK helper objects. Each raw block
keeps its signature as the server sent it.

Thinking is adaptive with ``display: "summarized"``. The ``off`` effort sends
the thinking fragment from the model registry. An error before the first
output raises ProviderError. An error after the first output returns a partial
StreamResult with the error. The API key never appears in a result, a message
or a repr.
"""
from __future__ import annotations

import copy
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import anthropic

from app.core import files
from app.core.costs import Usage, calc_cost, claude_usage
from app.core.files import AttachmentError, FileCache, PreparedFile
from app.core.providers.base import (
    ERROR_API,
    ERROR_BAD_KEY,
    ERROR_BAD_REQUEST,
    ERROR_CANCELLED,
    ERROR_NETWORK,
    ERROR_OVERLOADED,
    ERROR_RATE_LIMIT,
    Message,
    ProviderError,
    StreamCancel,
    StreamResult,
    build_messages,
)
from app.core.registry import ModelSpec, Registry, UnknownModelError
from app.core.storage import ReplayTurn

PROVIDER = "anthropic"
LIST_IDS_LIMIT = 100  # the Files API takes at most 100 IDs in one list call
# A file uploaded by the app expires after 30 days. The Files API accepts 3,600 to 7,776,000 seconds.
UPLOAD_EXPIRY_SECONDS = 30 * 24 * 60 * 60
# A file that expires sooner than this margin counts as missing, so it is uploaded again.
EXPIRY_MARGIN = timedelta(days=1)
API_URL = "https://api.anthropic.com"
REQUEST_TIMEOUT = anthropic.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
EFFORT_ORDER = ("low", "medium", "high", "xhigh", "max")
LARGE_OUTPUT_EFFORTS = frozenset({"high", "xhigh", "max"})
LARGE_MAX_TOKENS = 32000
SMALL_MAX_TOKENS = 16000
THINKING_ON = {"type": "adaptive", "display": "summarized"}
# Prompt caching. "5m" is the default TTL; the vendor 1-hour TTL costs 2x a base input
# token, and a 5-minute write costs 1.25x. A chat is interactive, so the short TTL is enough.
CACHE_TTL = "5m"
MAX_CACHE_BREAKPOINTS = 4  # the vendor limit of explicit breakpoints per request
_CACHE_TTL_FIELDS = {"5m": {"type": "ephemeral"}, "1h": {"type": "ephemeral", "ttl": "1h"}}
# Only these block types take a breakpoint. Thinking blocks cannot be marked directly.
_CACHEABLE_TYPES = frozenset({"text", "image", "document"})
_FILE_TYPES = frozenset({"image", "document"})
MAX_DETAIL_CHARS = 300
CHARS_PER_TOKEN = 4
TRANSPORT_MODULES = frozenset({"httpx", "httpx2", "httpcore", "httpcore2"})

# Error type names from the error body. Stream error events use the same names.
_TYPE_KIND = {
    "authentication_error": ERROR_BAD_KEY,
    "permission_error": ERROR_BAD_KEY,
    "rate_limit_error": ERROR_RATE_LIMIT,
    "overloaded_error": ERROR_OVERLOADED,
    "invalid_request_error": ERROR_BAD_REQUEST,
    "not_found_error": ERROR_BAD_REQUEST,
    "request_too_large": ERROR_BAD_REQUEST,
    "api_error": ERROR_API,
}
_STATUS_KIND = {
    400: ERROR_BAD_REQUEST,
    401: ERROR_BAD_KEY,
    403: ERROR_BAD_KEY,
    404: ERROR_BAD_REQUEST,
    413: ERROR_BAD_REQUEST,
    422: ERROR_BAD_REQUEST,
    429: ERROR_RATE_LIMIT,
    503: ERROR_OVERLOADED,
    529: ERROR_OVERLOADED,
}
_MESSAGES = {
    ERROR_BAD_KEY: "The API key was refused. Check the key for this provider.",
    ERROR_RATE_LIMIT: "The rate limit was reached. Wait and try again.",
    ERROR_OVERLOADED: "The provider is overloaded. Try again later.",
    ERROR_NETWORK: "A network error stopped the reply. Check the connection.",
    ERROR_BAD_REQUEST: "The provider rejected the request.",
    ERROR_API: "The provider returned an error.",
    ERROR_CANCELLED: "The reply was cancelled.",
}
# Provider detail text is shown only for these kinds. A key error can echo the key.
_DETAIL_KINDS = frozenset({ERROR_BAD_REQUEST, ERROR_API})


@dataclass(frozen=True)
class _Plan:
    thinking: dict[str, Any] | None
    sent_effort: str
    max_tokens: int


def _off_effort(default: str) -> str:
    """Return the effort sent with thinking off: the model default, at most high."""
    if default == "off":
        return "low"
    return EFFORT_ORDER[min(EFFORT_ORDER.index(default), EFFORT_ORDER.index("high"))]


def _plan(spec: ModelSpec, effort: str) -> _Plan:
    """Return the thinking field, the effort and max_tokens for one request.

    max_tokens follows the requested effort. Thinking off uses the smaller value.
    """
    if effort not in spec.efforts:
        raise ValueError(f"effort {effort!r} is not offered by {spec.key}")
    max_tokens = LARGE_MAX_TOKENS if effort in LARGE_OUTPUT_EFFORTS else SMALL_MAX_TOKENS
    if effort != "off":
        return _Plan(dict(THINKING_ON), effort, max_tokens)
    rule = spec.off_request
    if rule is None:
        raise ValueError(f"{spec.key} has no off rule")
    if "effort" in rule:
        raise ValueError(f"{spec.key}: an off rule with an effort key is not supported for Anthropic")
    thinking = copy.deepcopy(rule.get("thinking"))
    return _Plan(thinking, _off_effort(spec.default_effort), max_tokens)


def _file_block(item: PreparedFile, file_ids: Mapping[str, str]) -> dict[str, Any]:
    """Return an image or document block. A file with a Files API ID is sent by ID, else inline."""
    file_id = file_ids.get(item.sha256)
    if file_id is not None:
        source: dict[str, Any] = {"type": "file", "file_id": file_id}
    else:
        source = {"type": "base64", "media_type": item.mime_type, "data": files.base64_text(item.data)}
    if item.kind == "image":
        return {"type": "image", "source": source}
    return {"type": "document", "source": source, "title": item.name}


def _user_content(message: Message, spec: ModelSpec | None, *, final: bool,
                  file_ids: Mapping[str, str], inline: list[PreparedFile]) -> list[dict[str, Any]]:
    """Return the blocks of a user message: the file blocks, then one text block for the text."""
    if not message.files:
        return [{"type": "text", "text": message.text}]
    if spec is None:
        raise ValueError("a model spec is needed to send files")
    blocks: list[dict[str, Any]] = []
    texts: list[str] = []
    for part in files.message_parts(message.files, spec, final=final):
        if part.file is not None:
            blocks.append(_file_block(part.file, file_ids))
            if part.file.sha256 not in file_ids:
                inline.append(part.file)
        elif part.text:
            texts.append(part.text)
    if message.text.strip():
        texts.append(message.text)
    if texts:
        blocks.append({"type": "text", "text": "\n\n".join(texts)})
    return blocks


def _wire_message(message: Message, spec: ModelSpec | None = None, *, final: bool = False,
                  file_ids: Mapping[str, str] | None = None,
                  inline: list[PreparedFile] | None = None) -> dict[str, Any]:
    if message.attachments:
        raise ValueError("attachments are not sent yet")
    if message.raw_content is not None:
        content = copy.deepcopy(message.raw_content)
    else:
        content = _user_content(message, spec, final=final, file_ids=file_ids or {},
                                inline=inline if inline is not None else [])
    return {"role": message.role, "content": content}


def _cache_marker(ttl: str | None = None) -> dict[str, str]:
    """Return a new cache_control field for ``ttl``. None means the TTL in CACHE_TTL."""
    ttl = CACHE_TTL if ttl is None else ttl
    if ttl not in _CACHE_TTL_FIELDS:
        raise ValueError(f"CACHE_TTL must be one of {sorted(_CACHE_TTL_FIELDS)}, got {ttl!r}")
    return dict(_CACHE_TTL_FIELDS[ttl])


def _can_mark(block: dict[str, Any]) -> bool:
    kind = block.get("type")
    if kind not in _CACHEABLE_TYPES:
        return False
    return kind != "text" or bool(block.get("text", "").strip())


def _last_markable(content: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the last block of a message that takes a breakpoint, or None."""
    for block in reversed(content):
        if _can_mark(block):
            return block
    return None


def _last_file_block(wire: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the newest image or document block of the request, or None."""
    for message in reversed(wire):
        for block in reversed(message["content"]):
            if block.get("type") in _FILE_TYPES:
                return block
    return None


def _mark_breakpoints(wire: list[dict[str, Any]], ttl: str | None = None) -> None:
    """Add cache_control to the newest file and to the last two messages.

    The blocks are wire copies. Stored raw blocks are never changed. With the
    system breakpoint, a request holds at most MAX_CACHE_BREAKPOINTS markers.
    """
    targets: list[dict[str, Any]] = []
    file_block = _last_file_block(wire)
    if file_block is not None:
        targets.append(file_block)
    for message in wire[-2:]:
        block = _last_markable(message["content"])
        if block is not None and not any(block is t for t in targets):
            targets.append(block)
    for block in targets:
        block["cache_control"] = _cache_marker(ttl)


def _system_param(system_prompt: str, prompt_caching: bool,
                  ttl: str | None = None) -> str | list[dict[str, Any]]:
    """Return the system value. With caching on, the text is a block that takes a breakpoint."""
    if not prompt_caching or not system_prompt.strip():
        return system_prompt
    return [{"type": "text", "text": system_prompt, "cache_control": _cache_marker(ttl)}]


def build_params(turns: Sequence[ReplayTurn], spec: ModelSpec, *, system_prompt: str,
                 prompt_caching: bool, effort: str,
                 file_ids: Mapping[str, str] | None = None,
                 cache_ttl: str | None = None) -> dict[str, Any]:
    """Return the keyword arguments for ``messages.create``. This makes no network call.

    ``file_ids`` maps a file SHA-256 to its Files API ID. A file without an ID is
    sent inline as base64, and the inline total must fit INLINE_BUDGET_BYTES.
    ``cache_ttl`` sets the TTL of the breakpoints. None means CACHE_TTL.

    With ``prompt_caching`` on, explicit breakpoints mark the system prompt, the
    newest file and the last two messages. Without it, no cache_control is sent.
    Explicit breakpoints are used, not the top-level automatic field, because the
    automatic field marks only the last block, and the system and file points
    need their own breakpoints.
    """
    plan = _plan(spec, effort)
    messages = build_messages(turns)
    inline: list[PreparedFile] = []
    wire = [
        _wire_message(m, spec, final=index == len(messages) - 1, file_ids=file_ids, inline=inline)
        for index, m in enumerate(messages)
    ]
    files.check_inline_budget(PROVIDER, inline)
    params: dict[str, Any] = {
        "model": spec.id,
        "max_tokens": plan.max_tokens,
        "messages": wire,
        "output_config": {"effort": plan.sent_effort},
        "stream": True,
    }
    if plan.thinking is not None:
        params["thinking"] = plan.thinking
    if system_prompt:
        params["system"] = _system_param(system_prompt, prompt_caching, cache_ttl)
    if prompt_caching:
        _mark_breakpoints(wire, cache_ttl)
    return params


def _block_from_start(block: Any) -> dict[str, Any]:
    """Return the param-shaped dict for a block when the server starts it."""
    kind = block.type
    if kind == "text":
        return {"type": "text", "text": block.text}
    if kind == "thinking":
        return {"type": "thinking", "thinking": block.thinking, "signature": block.signature}
    if kind == "redacted_thinking":
        return {"type": "redacted_thinking", "data": block.data}
    return block.model_dump(mode="json", exclude_none=True)


class _Accumulator:
    """Collects the events of one reply. Each event type has one handler."""

    def __init__(self) -> None:
        self.started = False  # message_start received: output may exist now
        self.finished = False  # message_stop received: the reply is complete
        self.replied_model = ""
        self.stop_reason: str | None = None
        self.blocks: dict[int, dict[str, Any]] = {}
        self.counts: dict[str, int] = {}  # input and cache counts, the last value wins
        self.cache_split: dict[str, int] | None = None  # 5m and 1h, from message_start
        self.output_tokens: int | None = None  # from message_delta only

    def apply(self, event: Any, on_delta: Callable[[str, str], None] | None) -> None:
        kind = event.type
        if kind == "message_start":
            self._start(event.message)
        elif kind == "content_block_start":
            self.blocks[event.index] = _block_from_start(event.content_block)
        elif kind == "content_block_delta":
            self._delta(event.index, event.delta, on_delta)
        elif kind == "message_delta":
            if event.delta.stop_reason is not None:
                self.stop_reason = event.delta.stop_reason
            self._counts(event.usage)
            if event.usage.output_tokens is not None:
                self.output_tokens = event.usage.output_tokens
        elif kind == "message_stop":
            self.finished = True

    def _start(self, message: Any) -> None:
        self.started = True
        self.replied_model = message.model
        # message_start output_tokens is a placeholder. Only message_delta sets the output.
        self._counts(message.usage)
        creation = message.usage.cache_creation
        if creation is not None:
            self.cache_split = {
                "5m": creation.ephemeral_5m_input_tokens,
                "1h": creation.ephemeral_1h_input_tokens,
            }

    def _counts(self, usage: Any) -> None:
        """Copy each input or cache count that the event sends. A missing count keeps its value."""
        for name in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            value = getattr(usage, name, None)
            if value is not None:
                self.counts[name] = value

    def _delta(self, index: int, delta: Any, on_delta: Callable[[str, str], None] | None) -> None:
        block = self.blocks[index]
        kind = delta.type
        if kind == "text_delta":
            block["text"] += delta.text
            _notify(on_delta, "text", delta.text)
        elif kind == "thinking_delta":
            block["thinking"] += delta.thinking
            _notify(on_delta, "thinking", delta.thinking)
        elif kind == "signature_delta":
            block["signature"] = delta.signature
        # input_json_delta and citations_delta do not occur. The adapter sends no tools.

    def cache_writes(self) -> dict[str, int]:
        if self.cache_split is not None:
            return dict(self.cache_split)
        # Without a split, the write belongs to the TTL that the request asked for.
        return {CACHE_TTL: self.counts.get("cache_creation_input_tokens", 0)}

    def visible_chars(self) -> int:
        return sum(len(b.get("text", "")) + len(b.get("thinking", "")) for b in self.blocks.values())

    def content(self) -> tuple[str, str, list[dict[str, Any]]]:
        """Return the text, the thinking summary and the blocks in index order."""
        ordered = [self.blocks[i] for i in sorted(self.blocks)]
        text = "".join(b["text"] for b in ordered if b["type"] == "text")
        thinking = "".join(b["thinking"] for b in ordered if b["type"] == "thinking")
        return text, thinking, copy.deepcopy(ordered)

    def usage(self) -> Usage:
        if self.output_tokens is not None:
            output = self.output_tokens
        else:
            # The stream stopped before message_delta. Estimate from the visible text.
            output = math.ceil(self.visible_chars() / CHARS_PER_TOKEN)
        return claude_usage(
            self.counts.get("input_tokens", 0),
            output,
            self.counts.get("cache_read_input_tokens", 0),
            self.cache_writes(),
        )


def _replayable(blocks: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Drop the blocks that the API rejects in the next request. Keep the others unchanged.

    A reply that ends at max_tokens can hold a thinking block with no signature.
    """
    kept = [b for b in blocks
            if not (b["type"] == "thinking" and not b.get("signature"))
            and not (b["type"] == "text" and not b["text"].strip())]
    # Thinking alone, without an answer, is not a useful turn to send back.
    return kept if any(b["type"] == "text" for b in kept) else None


def _notify(on_delta: Callable[[str, str], None] | None, kind: str, text: str) -> None:
    if on_delta is not None and text:
        on_delta(kind, text)


def _cost(replied: str, spec: ModelSpec, registry: Registry | None, usage: Usage) -> Decimal | None:
    """Price the usage with the replied model. An unknown model has no cost."""
    if not replied:
        return None
    if replied == spec.id:
        return calc_cost(spec, usage)
    if registry is None:
        return None
    try:
        replied_spec = registry.get(PROVIDER, replied)
    except UnknownModelError:
        return None
    return calc_cost(replied_spec, usage)


def _classify(exc: BaseException) -> tuple[str, str]:
    """Return (error kind, provider detail). The detail is raw text and must be cleaned."""
    if isinstance(exc, anthropic.APIError):
        body = getattr(exc, "body", None)
        error = body.get("error") if isinstance(body, dict) else None
        if isinstance(error, dict):
            detail = str(error.get("message") or "")
            kind = _TYPE_KIND.get(str(error.get("type")))
            if kind is not None:
                return kind, detail
        else:
            detail = ""
        if isinstance(exc, anthropic.APIConnectionError):
            return ERROR_NETWORK, ""
        status = getattr(exc, "status_code", None)
        return _STATUS_KIND.get(status, ERROR_API), detail
    if type(exc).__module__.split(".")[0] in TRANSPORT_MODULES or isinstance(exc, OSError):
        return ERROR_NETWORK, ""
    return ERROR_API, f"unexpected {type(exc).__name__}"


def _clean(text: str, api_key: str) -> str:
    """Remove the key from text, collapse white space and shorten the text."""
    if api_key:
        text = text.replace(api_key, "[key removed]")
    return " ".join(text.split())[:MAX_DETAIL_CHARS]


def _message(kind: str, detail: str, api_key: str) -> str:
    text = _MESSAGES[kind]
    if detail and kind in _DETAIL_KINDS:
        text += f" Details: {_clean(detail, api_key)}"
    return text


def _isolate_client(client: anthropic.Anthropic) -> anthropic.Anthropic:
    """Clear the settings that the SDK added from the environment or from profile files.

    The given key and the fixed base URL are the only credential and route.
    ANTHROPIC_CUSTOM_HEADERS and the webhook key come from the environment, so they are cleared.
    """
    client.auth_token = None
    client._credential_headers = {}
    client._custom_headers = {}
    client.webhook_key = None
    return client


def _new_client(api_key: str) -> anthropic.Anthropic:
    # max_retries=0: a retry would repeat a request that the user may cancel.
    # follow_redirects=False: a redirect would send the key and the prompt to another host.
    # api_key and base_url are given, so the SDK skips the environment and the profile files.
    # open_telemetry: a dict given here replaces the environment option. No span, no trace header.
    client = anthropic.Anthropic(
        api_key=api_key, base_url=API_URL, max_retries=0, timeout=REQUEST_TIMEOUT,
        open_telemetry={"propagation": False, "traces": {"enabled": False}},
        http_client=anthropic.DefaultHttpxClient(follow_redirects=False),
    )
    return _isolate_client(client)


def _consume(stream: Any, acc: _Accumulator, cancel: StreamCancel,
             on_delta: Callable[[str, str], None] | None) -> None:
    for event in stream:
        if cancel.cancelled:
            break
        acc.apply(event, on_delta)


def _uploads(turns: Sequence[ReplayTurn], spec: ModelSpec) -> dict[str, PreparedFile]:
    """Return the images and PDFs of a request, once per SHA-256. Raise AttachmentError on a bad file."""
    return files.request_files(build_messages(turns), spec)


def _live_ids(client: Any, ids: Sequence[str], cancel: StreamCancel, api_key: str) -> set[str]:
    """Return the IDs that the server still lists and that have not expired.

    One list call checks at most LIST_IDS_LIMIT IDs. The server leaves out an
    ID that does not exist, so a missing file is simply not in the result.
    """
    live: set[str] = set()
    now = datetime.now(timezone.utc)
    for start in range(0, len(ids), LIST_IDS_LIMIT):
        chunk = list(ids[start:start + LIST_IDS_LIMIT])
        try:
            for meta in client.files.list(ids=chunk):
                if meta.expires_at is None or meta.expires_at > now + EXPIRY_MARGIN:
                    live.add(meta.id)
        except Exception as exc:
            if cancel.cancelled:
                break
            kind, detail = _classify(exc)
            raise ProviderError(kind, _message(kind, detail, api_key)) from None
    return live


_LOCK_POLL_SECONDS = 0.1  # a waiter for an upload lock checks for a cancel this often


def _acquire(lock: threading.Lock, cancel: StreamCancel) -> bool:
    """Wait for the lock. Return False when a cancel comes first."""
    while not lock.acquire(timeout=_LOCK_POLL_SECONDS):
        if cancel.cancelled:
            return False
    return True


def _upload_once(sha: str, item: PreparedFile, *, client: Any, cache: FileCache,
                 scope: str, cancel: StreamCancel, api_key: str) -> str | None:
    """Return the ID of one file. Upload it only when no chat has done so already.

    The caller holds the upload lock of the (SHA-256, scope) pair. Return None
    when a cancel stops the upload.
    """
    known = cache.get(sha, PROVIDER, scope)
    if known and known in _live_ids(client, [known], cancel, api_key):
        return known  # another chat uploaded it while this one waited
    if known:
        cache.invalidate(sha, PROVIDER, scope)  # missing or expired on the server
    if cancel.cancelled:
        return None
    try:
        uploaded = client.files.upload(file=(item.name, item.data, item.mime_type),
                                       expires_in_seconds=UPLOAD_EXPIRY_SECONDS)
    except Exception as exc:
        if cancel.cancelled:
            return None
        kind, detail = _classify(exc)
        raise ProviderError(kind, _message(kind, detail, api_key)) from None
    cache.put(sha, item.name, PROVIDER, scope, uploaded.id)
    return uploaded.id


def _file_ids(uploads: Mapping[str, PreparedFile], *, client: Any, cache: FileCache,
              scope: str, cancel: StreamCancel, api_key: str) -> dict[str, str]:
    """Return the Files API ID of each upload.

    A cached ID that the server still lists is reused. Any other file is
    uploaded once per (SHA-256, scope) pair, even when two chats send it at the
    same time. A failed upload lets a waiting chat try. A cancel stops the
    uploads and the waits. The IDs that exist are still cached.
    """
    cached = {sha: cache.get(sha, PROVIDER, scope) for sha in uploads}
    live = _live_ids(client, [known for known in cached.values() if known], cancel, api_key)
    ids: dict[str, str] = {}
    for sha, item in uploads.items():
        known = cached[sha]
        if known and known in live:
            ids[sha] = known
            continue
        lock = files.upload_lock(sha, scope)
        if not _acquire(lock, cancel):
            break
        try:
            file_id = _upload_once(sha, item, client=client, cache=cache, scope=scope,
                                   cancel=cancel, api_key=api_key)
        finally:
            lock.release()
        if file_id is None:
            break
        ids[sha] = file_id
    return ids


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
    client: anthropic.Anthropic | None = None,
    file_cache: FileCache | None = None,
) -> StreamResult:
    """Stream one reply from Anthropic and return the result.

    This call blocks. Run it on a worker thread. ``on_delta(kind, text)`` gets
    each text or thinking piece, with kind "text" or "thinking". It must not
    raise. A cancel closes ``client``. Pass ``client`` only in tests.

    ``file_cache`` turns on the Files API for images and PDFs. Without it, the
    files are sent inline as base64. Each upload runs with the cancel closer set.

    Raises ValueError for a bad effort or bad turns. Raises ProviderError when
    the request fails before the first output, or when a file cannot be sent.
    Returns a partial result for a cancel or an error after the first output.
    """
    _plan(spec, effort)  # a bad effort is refused before any file is read or sent
    try:
        uploads = _uploads(turns, spec)
    except AttachmentError as exc:
        raise ProviderError(ERROR_BAD_REQUEST, str(exc)) from None
    cancel = cancel if cancel is not None else StreamCancel()
    if not api_key:
        raise ProviderError(ERROR_BAD_KEY, _MESSAGES[ERROR_BAD_KEY])
    acc = _Accumulator()
    owns_client = client is None
    if client is None:
        client = _new_client(api_key)
    stream: Any = None
    failure: BaseException | None = None
    try:
        if cancel.set_closer(client.close):
            ids: dict[str, str] = {}
            if file_cache is not None and uploads:
                ids = _file_ids(uploads, client=client, cache=file_cache, scope=files.key_scope(api_key),
                                cancel=cancel, api_key=api_key)
            if not cancel.cancelled:
                params = build_params(turns, spec, system_prompt=system_prompt,
                                      prompt_caching=prompt_caching, effort=effort, file_ids=ids)
                stream = client.messages.create(**params)
                if cancel.set_closer(stream.close):
                    _consume(stream, acc, cancel, on_delta)
    except ProviderError:
        raise  # a file or key problem before the first output
    except AttachmentError as exc:
        raise ProviderError(ERROR_BAD_REQUEST, str(exc)) from None
    except Exception as exc:  # classified below, outside this block
        failure = exc
    finally:
        if stream is not None:
            _close_quietly(stream.close)
        if owns_client:
            _close_quietly(client.close)

    kind: str | None
    detail = ""
    if acc.finished:
        kind = None
    elif cancel.cancelled:
        kind = ERROR_CANCELLED
    elif failure is not None:
        kind, detail = _classify(failure)
    else:
        kind = ERROR_NETWORK  # the stream ended before message_stop
    if kind is not None and not acc.started and kind != ERROR_CANCELLED:
        raise ProviderError(kind, _message(kind, detail, api_key))

    text, thinking, blocks = acc.content()
    partial = kind is not None
    usage = acc.usage()
    replied = acc.replied_model
    return StreamResult(
        provider=PROVIDER,
        requested_model=spec.id,
        replied_model=replied,
        effort=effort,
        text=text,
        thinking=thinking,
        raw_content=None if partial else _replayable(blocks),
        usage=usage,
        stop_reason=acc.stop_reason,
        partial=partial,
        estimated=partial,
        cost_usd=_cost(replied, spec, registry, usage),
        error_kind=kind,
        error=None if kind is None else _message(kind, detail, api_key),
    )


def _close_quietly(closer: Callable[[], None]) -> None:
    try:
        closer()
    except Exception:  # already closed: nothing to release
        pass
