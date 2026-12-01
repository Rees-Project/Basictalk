"""Gemini generateContent adapter for streamed chat. No Qt.

The adapter calls ``models.generate_content_stream`` and reads each chunk. It
stores nothing on the server. The effort sends ``thinking_level``. The thought
summaries come back with ``include_thoughts`` and are shown as thinking. The
text parts of a reply and their thought signatures are kept in the raw content,
so that a later request sends them back unchanged. Each raw block is a JSON
object with the type ``gemini_part``. Its bytes are base64 text.

Error rules match the OpenAI adapter. An error before the first chunk raises
ProviderError. A cancel or an error after the first chunk returns a partial
StreamResult. A partial result has no cost, because its usage is not known.
The API key never appears in a result, a message or a repr.

The SDK reads several environment variables. ``new_client`` sets each value
that the SDK would read from the environment, so the environment cannot change
the key, the host, the mode, the API version or the redirects. The SDK reads
GOOGLE_GENAI_HTTP_CLIENT before it uses the injected client. A value of httpx
with no httpx package raises ImportError when the client starts.
"""
from __future__ import annotations

import base64
import math
import threading
from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import Any

import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from google.genai.client import DebugConfig

from app.core import files
from app.core.costs import Usage, calc_cost, gemini_usage
from app.core.files import AttachmentError, PreparedFile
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
    ProviderError,
    StreamCancel,
    StreamResult,
    build_messages,
    message_text,
)
from app.core.registry import ModelSpec, Registry, UnknownModelError
from app.core.storage import ReplayTurn

PROVIDER = "google"
API_URL = "https://generativelanguage.googleapis.com/"
API_VERSION = "v1beta"
REQUEST_TIMEOUT_MS = 120_000  # the SDK takes milliseconds; it sends this as the per-request timeout
PART_TYPE = "gemini_part"
CHARS_PER_TOKEN = 4
MAX_DETAIL_CHARS = 300
THINKING_LEVELS = {
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
    "xhigh": types.ThinkingLevel.XHIGH,
}
_PART_KEYS = frozenset({"text", "thought", "thought_signature"})
# Vendor finish reasons, mapped to the app's names. Other reasons pass through.
_FINISH_STOP = {"MAX_TOKENS": STOP_MAX_TOKENS}
# Vendor finish reasons that mean the content was blocked: shown as a refusal.
_REFUSAL_FINISH = frozenset({
    "SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "RECITATION", "LANGUAGE",
    "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION",
})
# HTTP status codes from the Gemini API error reference.
_STATUS_KIND = {
    400: ERROR_BAD_REQUEST,
    401: ERROR_BAD_KEY,
    403: ERROR_BAD_KEY,
    404: ERROR_BAD_REQUEST,
    429: ERROR_RATE_LIMIT,
    503: ERROR_OVERLOADED,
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
_REFUSAL_NOTICE = "The provider refused this reply. Reason: {reason}."
_TRANSPORT_MODULES = frozenset({"httpx", "httpx2", "httpcore", "httpcore2"})


def _field(obj: Any, name: str) -> Any:
    """Read a field of an SDK object. A missing field or a None object gives None."""
    return getattr(obj, name, None)


def _name(value: Any) -> str | None:
    """Return the vendor name of an SDK enum member, or None. Unknown names keep their text."""
    if value is None:
        return None
    return str(getattr(value, "value", value))


def _level(spec: ModelSpec, effort: str) -> types.ThinkingLevel:
    """Return the thinking level for an effort. Gemini has no off level, so off is refused."""
    if effort not in spec.efforts:
        raise ValueError(f"effort {effort!r} is not offered by {spec.key}")
    level = THINKING_LEVELS.get(effort)
    if level is None:
        raise ValueError(f"{spec.key}: effort {effort!r} has no thinking level")
    return level


def _replays(block: Any) -> bool:
    """Return True for a gemini_part block that this adapter may send. Other blocks fail this."""
    if not isinstance(block, dict) or block.get("type") != PART_TYPE:
        return False
    part = block.get("part")
    if not isinstance(part, dict) or not set(part) <= _PART_KEYS:
        return False
    if not isinstance(part.get("text", ""), str) or not isinstance(part.get("thought", False), bool):
        return False
    return isinstance(part.get("thought_signature", ""), str)


def _part_from_block(part: dict[str, Any]) -> types.Part:
    """Build an SDK part from a stored part. The signature text becomes bytes again."""
    fields: dict[str, Any] = {"text": part.get("text", "")}
    if part.get("thought"):
        fields["thought"] = True
    if "thought_signature" in part:
        fields["thought_signature"] = base64.b64decode(part["thought_signature"], validate=True)
    return types.Part(**fields)


def _file_parts(message: Message, spec: ModelSpec | None, *, final: bool,
                inline: list[PreparedFile] | None) -> list[types.Part]:
    """Return the file parts, then one text part for the fences and the prompt."""
    if spec is None:
        raise ValueError("a model spec is needed to send files")
    parts: list[types.Part] = []
    texts: list[str] = []
    for part in files.message_parts(message.files, spec, final=final):
        if part.file is not None:
            parts.append(types.Part.from_bytes(data=part.file.data, mime_type=part.file.mime_type))
            if inline is not None:
                inline.append(part.file)
        elif part.text:
            texts.append(part.text)
    if message.text.strip():
        texts.append(message.text)
    if texts:
        parts.append(types.Part.from_text(text="\n\n".join(texts)))
    return parts


def _wire_parts(message: Message, spec: ModelSpec | None = None, *, final: bool = False,
                inline: list[PreparedFile] | None = None) -> list[types.Part]:
    """Return the parts for one message. A foreign raw block is never sent."""
    if message.attachments:
        raise ValueError("attachments are not sent yet")
    if message.files:
        return _file_parts(message, spec, final=final, inline=inline)
    raw = message.raw_content
    if raw is None or not all(_replays(block) for block in raw):
        text = message_text(message)
        return [types.Part(text=text)] if text else []
    return [_part_from_block(block["part"]) for block in raw]


def build_params(turns: Sequence[ReplayTurn], spec: ModelSpec, *, system_prompt: str,
                 prompt_caching: bool, effort: str) -> dict[str, Any]:
    """Return the keyword arguments for ``generate_content_stream``. This makes no network call.

    ``prompt_caching`` has no effect. Gemini caches prompts without a request field.
    The request never sends ``thinking_budget``: Gemini 4 models reject it with a level.
    """
    del prompt_caching  # accepted for the same call shape as the other adapters
    contents: list[types.Content] = []
    messages = build_messages(turns)
    inline: list[PreparedFile] = []
    for index, message in enumerate(messages):
        parts = _wire_parts(message, spec, final=index == len(messages) - 1, inline=inline)
        if parts:
            role = "user" if message.role == "user" else "model"
            contents.append(types.Content(role=role, parts=parts))
    files.check_inline_budget("google", inline)
    config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=_level(spec, effort), include_thoughts=True),
        system_instruction=system_prompt or None,
    )
    return {"model": spec.id, "contents": contents, "config": config}


def _b64(signature: Any) -> str:
    """Return a thought signature as base64 text. The SDK gives bytes."""
    if isinstance(signature, bytes):
        return base64.b64encode(signature).decode("ascii")
    return str(signature)


class _Accumulator:
    """Collects the chunks of one reply. Each chunk field has one handler."""

    def __init__(self) -> None:
        self.started = False  # the server sent a chunk: output or billing may exist
        self.finished = False  # the final chunk arrived: a finish reason or a block reason
        self.replied_model = ""
        self.finish_reason: str | None = None
        self.blocked: str | None = None  # the prompt block reason, when the prompt was blocked
        self.usage: Any = None  # the last usage metadata
        self.text_parts: list[str] = []
        self.thinking_parts: list[str] = []
        self.raw_parts: list[dict[str, Any]] = []

    def apply(self, chunk: Any, on_delta: Callable[[str, str], None] | None) -> None:
        self.started = True
        self.replied_model = str(_field(chunk, "model_version") or self.replied_model)
        block = _name(_field(_field(chunk, "prompt_feedback"), "block_reason"))
        if block is not None:
            self.blocked = block
            self.finished = True
        usage = _field(chunk, "usage_metadata")
        if usage is not None:
            self.usage = usage
        candidates = _field(chunk, "candidates") or []
        if candidates:  # the request asks for one candidate
            self._candidate(candidates[0], on_delta)

    def _candidate(self, candidate: Any, on_delta: Callable[[str, str], None] | None) -> None:
        reason = _name(_field(candidate, "finish_reason"))
        if reason is not None:
            self.finish_reason = reason
            self.finished = True
        content = _field(candidate, "content")  # None when the candidate has no content
        for part in _field(content, "parts") or []:
            self._part(part, on_delta)

    def _part(self, part: Any, on_delta: Callable[[str, str], None] | None) -> None:
        text = _field(part, "text") or ""
        signature = _field(part, "thought_signature")
        if _field(part, "thought"):
            if text:
                self.thinking_parts.append(text)
                _notify(on_delta, "thinking", text)
            if signature is not None:  # a signature is never dropped
                self.raw_parts.append(_raw_block(text, True, _b64(signature)))
            return
        if text:
            self.text_parts.append(text)
            _notify(on_delta, "text", text)
        if not text and signature is None:
            return
        if signature is None and self._can_merge():
            self.raw_parts[-1]["part"]["text"] += text
        else:
            self.raw_parts.append(_raw_block(text, False, None if signature is None else _b64(signature)))

    def _can_merge(self) -> bool:
        """Return True when the last raw block is plain text that a new text piece may extend."""
        if not self.raw_parts:
            return False
        last = self.raw_parts[-1]["part"]
        return "thought_signature" not in last and not last.get("thought")

    def stop_reason(self) -> str | None:
        """Return the app's stop reason. A block of the prompt or of the content is a refusal."""
        if self.blocked is not None:
            return STOP_REFUSAL
        if self.finish_reason is None:
            return None
        if self.finish_reason in _REFUSAL_FINISH:
            return STOP_REFUSAL
        return _FINISH_STOP.get(self.finish_reason, self.finish_reason)

    def refusal_reason(self) -> str:
        return self.blocked or self.finish_reason or "unknown"

    def raw_blocks(self) -> list[dict[str, Any]] | None:
        """Return the raw blocks to replay, or None when there are none."""
        return list(self.raw_parts) or None


def _raw_block(text: str, thought: bool, signature: str | None) -> dict[str, Any]:
    part: dict[str, Any] = {"text": text}
    if thought:
        part["thought"] = True
    if signature is not None:
        part["thought_signature"] = signature
    return {"type": PART_TYPE, "part": part}


def _notify(on_delta: Callable[[str, str], None] | None, kind: str, text: str) -> None:
    if on_delta is not None and text:
        on_delta(kind, text)


def _usage(meta: Any) -> Usage | None:
    """Convert the usage metadata of the last chunk. Return None when the counts do not agree.

    ``total_token_count`` is prompt plus tool-use prompt plus thoughts plus candidates.
    A missing count is read as 0 only when the total agrees. Otherwise the usage is unknown.
    """
    prompt = _field(meta, "prompt_token_count")
    total = _field(meta, "total_token_count")
    if prompt is None or total is None:
        return None
    tool = _field(meta, "tool_use_prompt_token_count") or 0
    candidates = _field(meta, "candidates_token_count") or 0
    thoughts = _field(meta, "thoughts_token_count") or 0
    if total != prompt + tool + candidates + thoughts:
        return None
    try:
        return gemini_usage(prompt, _field(meta, "cached_content_token_count") or 0,
                            candidates, thoughts)
    except ValueError:
        return None


def _estimate(chars: int) -> Usage:
    """Estimate the output of a reply that has no usage. The input is unknown, so it is 0."""
    return Usage(output=math.ceil(chars / CHARS_PER_TOKEN))


def _cost(replied: str, spec: ModelSpec, registry: Registry | None, usage: Usage) -> Decimal | None:
    """Price the usage with the replied model. An unknown model has no cost."""
    if replied == spec.id:
        return calc_cost(spec, usage)
    if registry is None:
        return None
    try:
        replied_spec = registry.get(PROVIDER, replied)
    except UnknownModelError:
        return None
    return calc_cost(replied_spec, usage)


def classify_error(exc: BaseException) -> tuple[str, str]:
    """Return (error kind, provider detail). The detail is raw text and must be cleaned.

    The HTTP status code decides. A transport error is a network error. The
    SDK does not retry, so a retry never repeats a request the user cancelled.
    """
    if isinstance(exc, genai_errors.APIError):
        message = str(exc.message or "")
        # One vendor page gives HTTP 400, not 401, for a key that is not valid.
        if exc.code == 400 and ("API_KEY_INVALID" in str(exc.details)
                                or "api key not valid" in message.lower()):
            return ERROR_BAD_KEY, ""
        return _STATUS_KIND.get(exc.code, ERROR_API), message
    if type(exc).__module__.split(".")[0] in _TRANSPORT_MODULES or isinstance(exc, OSError):
        return ERROR_NETWORK, ""
    return ERROR_API, f"unexpected {type(exc).__name__}"


def clean_text(text: str, api_key: str) -> str:
    """Remove the key from text, collapse white space and shorten the text."""
    if api_key:
        text = text.replace(api_key, "[key removed]")
    return " ".join(text.split())[:MAX_DETAIL_CHARS]


def error_message(kind: str, detail: str, api_key: str) -> str:
    """Return the text for the user. Provider detail is added only for some kinds."""
    text = _MESSAGES[kind]
    if detail and kind in _DETAIL_KINDS:
        text += f" Details: {clean_text(detail, api_key)}"
    return text


class _Transport(httpx2.Client):
    """The HTTP client of one call. It keeps each open response so that a cancel can close it."""

    def __init__(self) -> None:
        super().__init__(
            follow_redirects=False,  # a redirect would send the key and the prompt to another host
            timeout=REQUEST_TIMEOUT_MS / 1000,
            event_hooks={"response": [self._remember]},
        )
        self._open_lock = threading.Lock()
        self._open: list[Any] = []

    def _remember(self, response: Any) -> None:
        with self._open_lock:
            self._open.append(response)

    def close_responses(self) -> None:
        """Close every response of this call. A read that waits on one of them stops."""
        with self._open_lock:
            responses = list(self._open)
        for response in responses:
            _close_quietly(response.close)


def _build_client(api_key: str, base_url: str) -> tuple[genai.Client, _Transport]:
    """Return a client for one key and one base URL, with the environment isolated.

    Each value here overrides an environment read of the SDK. See the module note.
    """
    transport = _Transport()
    client = genai.Client(
        vertexai=False,  # the Gemini API, not Vertex AI: the environment cannot switch it
        api_key=api_key,  # the given key only: GOOGLE_API_KEY and GEMINI_API_KEY are not read
        debug_config=DebugConfig(client_mode=None, replays_directory=None, replay_id=None),
        http_options=types.HttpOptions(
            base_url=base_url,  # the fixed host: GOOGLE_GEMINI_BASE_URL is not read
            api_version=API_VERSION,  # GOOGLE_GENAI_API_VERSION is not read
            timeout=REQUEST_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),  # no SDK retry
            httpx_client=transport,
        ),
    )
    api = client._api_client
    api.project = None  # GOOGLE_CLOUD_PROJECT is read into this field; Vertex only
    api.location = None  # GOOGLE_CLOUD_LOCATION is read into this field; Vertex only
    return client, transport


def new_client(api_key: str) -> tuple[genai.Client, _Transport]:
    """Return a client for the fixed Gemini host and the given key."""
    return _build_client(api_key, API_URL)


def _consume(stream: Any, acc: _Accumulator, cancel: StreamCancel,
             on_delta: Callable[[str, str], None] | None) -> None:
    for chunk in stream:
        if cancel.cancelled:
            break
        acc.apply(chunk, on_delta)


def _outcome(acc: _Accumulator, cancel: StreamCancel,
             failure: BaseException | None) -> tuple[str | None, str]:
    """Return (error kind, detail) for the reply. Kind None means the reply finished."""
    if acc.finished:
        return None, ""
    if cancel.cancelled:
        return ERROR_CANCELLED, ""
    if failure is not None:
        return classify_error(failure)
    return ERROR_NETWORK, ""  # the stream ended before the final chunk


def _settle(acc: _Accumulator, spec: ModelSpec, registry: Registry | None,
            partial: bool) -> tuple[Usage, Decimal | None, bool]:
    """Return (usage, cost, estimated). A partial reply or an unknown usage has no cost."""
    if not partial and acc.usage is not None:
        usage = _usage(acc.usage)
        if usage is not None:
            return usage, _cost(acc.replied_model or spec.id, spec, registry, usage), False
    chars = len("".join(acc.text_parts)) + len("".join(acc.thinking_parts))
    return _estimate(chars), None, True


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
    client: genai.Client | None = None,
) -> StreamResult:
    """Stream one reply from Gemini and return the result.

    This call blocks. Run it on a worker thread. ``on_delta(kind, text)`` gets
    each text or thinking piece, with kind "text" or "thinking". It must not
    raise. A cancel closes the connection of the call. Pass ``client`` only in
    tests. A client made by ``new_client`` is closed when the call ends.

    Raises ValueError for a bad effort or bad turns. Raises ProviderError when
    the request fails before the first chunk. Returns a partial result for a
    cancel or an error after the first chunk. A blocked prompt or a blocked
    reply is a complete refusal with visible text.
    """
    try:
        params = build_params(turns, spec, system_prompt=system_prompt,
                              prompt_caching=prompt_caching, effort=effort)
    except AttachmentError as exc:
        raise ProviderError(ERROR_BAD_REQUEST, str(exc)) from None
    cancel = cancel if cancel is not None else StreamCancel()
    if not api_key:
        raise ProviderError(ERROR_BAD_KEY, _MESSAGES[ERROR_BAD_KEY])
    acc = _Accumulator()
    owns_client = client is None
    transport: _Transport | None
    if client is None:
        try:
            client, transport = new_client(api_key)
        except (ImportError, ValueError):  # for example GOOGLE_GENAI_HTTP_CLIENT names a missing package
            raise ProviderError(ERROR_API, _MESSAGES[ERROR_API]) from None
    else:
        transport = _transport_of(client)
    closer_transport = transport
    stream: Any = None
    failure: BaseException | None = None
    try:
        if cancel.set_closer(lambda: _close_transport(closer_transport)):
            stream = client.models.generate_content_stream(**params)
            _consume(stream, acc, cancel, on_delta)
    except Exception as exc:  # classified below, outside this block
        failure = exc
    finally:
        if stream is not None:
            _close_quietly(stream.close)
        if owns_client and transport is not None:
            _close_quietly(transport.close)

    kind, detail = _outcome(acc, cancel, failure)
    if kind is not None and not acc.started and kind != ERROR_CANCELLED:
        raise ProviderError(kind, error_message(kind, detail, api_key))

    partial = kind is not None
    usage, cost, estimated = _settle(acc, spec, registry, partial)
    text = "".join(acc.text_parts)
    stop = acc.stop_reason()
    if stop == STOP_REFUSAL and not text and not partial:
        text = _REFUSAL_NOTICE.format(reason=acc.refusal_reason())
        _notify(on_delta, "text", text)
    return StreamResult(
        provider=PROVIDER,
        requested_model=spec.id,
        replied_model=acc.replied_model or spec.id,
        effort=effort,
        text=text,
        thinking="".join(acc.thinking_parts),
        raw_content=None if partial else acc.raw_blocks(),
        usage=usage,
        stop_reason=stop,
        partial=partial,
        estimated=estimated,
        cost_usd=cost,
        error_kind=kind,
        error=None if kind is None else error_message(kind, detail, api_key),
    )


def _transport_of(client: Any) -> _Transport | None:
    """Return the transport of a client that this module built. Other clients have none."""
    transport = _field(_field(client, "_api_client"), "_httpx_client")
    return transport if isinstance(transport, _Transport) else None


def _close_transport(transport: _Transport | None) -> None:
    """Close the open responses, then the connections of one call. Safe to call twice."""
    if transport is None:
        return
    transport.close_responses()
    _close_quietly(transport.close)


def _close_quietly(closer: Callable[[], None]) -> None:
    try:
        closer()
    except Exception:  # already closed: nothing to release
        pass
