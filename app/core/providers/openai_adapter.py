"""OpenAI Responses API adapter for streamed chat. No Qt.

The adapter calls ``responses.create`` with ``stream=True`` and reads the raw
events itself. It stores nothing on the server: ``store`` is false, and the
reasoning items come back with their encrypted content. The reasoning summary
is shown as thinking. The ``off`` effort sends the fragment from the model
registry.

Error rules match the Anthropic adapter. An error before the first output
raises ProviderError. A cancel or an error after the first output returns a
partial StreamResult. A partial result has no cost, because its usage is not
known. The API key never appears in a result, a message or a repr.
"""
from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import Any

import openai

from app.core import files
from app.core.costs import Usage, calc_cost, openai_usage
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

PROVIDER = "openai"
API_URL = "https://api.openai.com/v1"
REQUEST_TIMEOUT = openai.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
INCLUDE = ["reasoning.encrypted_content"]
RAW_TYPES = frozenset({"reasoning", "message"})
CHARS_PER_TOKEN = 4
MAX_DETAIL_CHARS = 300
SUMMARY_SEPARATOR = "\n\n"
TRANSPORT_MODULES = frozenset({"httpx", "httpx2", "httpcore", "httpcore2"})
CACHE_WRITE_DEFAULT_TTL = "30m"  # the default lifetime when a write has no TTL field
# Vendor stop reasons from an incomplete response, mapped to the app's names.
_INCOMPLETE_STOP = {"max_output_tokens": STOP_MAX_TOKENS, "content_filter": STOP_REFUSAL}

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
# Error codes from the error body and from error events.
_CODE_KIND = {
    "invalid_api_key": ERROR_BAD_KEY,
    "insufficient_quota": ERROR_RATE_LIMIT,
    "rate_limit_exceeded": ERROR_RATE_LIMIT,
    "context_length_exceeded": ERROR_BAD_REQUEST,
    "invalid_request_error": ERROR_BAD_REQUEST,
    "model_not_found": ERROR_BAD_REQUEST,
    "server_error": ERROR_API,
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


def _reasoning(spec: ModelSpec, effort: str) -> dict[str, Any] | None:
    """Return the ``reasoning`` field, or None when the request sends none."""
    if effort not in spec.efforts:
        raise ValueError(f"effort {effort!r} is not offered by {spec.key}")
    if effort != "off":
        return {"effort": effort, "summary": "auto"}
    rule = spec.off_request
    if rule is None:
        raise ValueError(f"{spec.key} has no off rule")
    if not rule:
        return None
    if set(rule) == {"effort"}:
        return {"effort": rule["effort"]}
    raise ValueError(f"{spec.key}: an off rule with a thinking key is not supported for OpenAI")


def _replays(block: Any, role: str) -> bool:
    """Return True for a block that this adapter may send. Other providers' blocks fail this."""
    if not isinstance(block, dict):
        return False
    kind = block.get("type")
    if kind == "text":
        return isinstance(block.get("text"), str)
    if kind == "reasoning":
        return role == "assistant"
    return kind == "message" and role == "assistant"


def _file_part(item: PreparedFile) -> dict[str, Any]:
    """Return an input_image or input_file part. The file goes inline as a base64 data URL."""
    data_url = f"data:{item.mime_type};base64,{files.base64_text(item.data)}"
    if item.kind == "image":
        return {"type": "input_image", "image_url": data_url, "detail": "auto"}
    return {"type": "input_file", "filename": item.name, "file_data": data_url}


def _file_item(message: Message, spec: ModelSpec | None, *, final: bool,
               inline: list[PreparedFile] | None) -> dict[str, Any]:
    """Return one user item with the text first, then the files in order."""
    if spec is None:
        raise ValueError("a model spec is needed to send files")
    texts: list[str] = []
    content: list[dict[str, Any]] = []
    for part in files.message_parts(message.files, spec, final=final):
        if part.file is not None:
            content.append(_file_part(part.file))
            if inline is not None:
                inline.append(part.file)
        elif part.text:
            texts.append(part.text)
    if message.text.strip():
        texts.append(message.text)
    if texts:
        content.insert(0, {"type": "input_text", "text": "\n\n".join(texts)})
    return {"role": message.role, "content": content}


def _wire_items(message: Message, spec: ModelSpec | None = None, *, final: bool = False,
                inline: list[PreparedFile] | None = None) -> list[dict[str, Any]]:
    """Return the input items for one message. A foreign raw block is never sent."""
    if message.attachments:
        raise ValueError("attachments are not sent yet")
    if message.files:
        return [_file_item(message, spec, final=final, inline=inline)]
    raw = message.raw_content
    if raw is None or not all(_replays(block, message.role) for block in raw):
        return [{"role": message.role, "content": message_text(message)}]
    items: list[dict[str, Any]] = []
    for block in raw:
        if block["type"] == "text":
            items.append({"role": message.role, "content": block["text"]})
        else:
            items.append(copy.deepcopy(block))
    return items


def build_params(turns: Sequence[ReplayTurn], spec: ModelSpec, *, system_prompt: str,
                 prompt_caching: bool, effort: str) -> dict[str, Any]:
    """Return the keyword arguments for ``responses.create``. This makes no network call.

    ``prompt_caching`` has no effect. OpenAI caches prompts without a request field.
    """
    del prompt_caching  # accepted for the same call shape as the other adapters
    input_items: list[dict[str, Any]] = []
    messages = build_messages(turns)
    inline: list[PreparedFile] = []
    for index, message in enumerate(messages):
        input_items.extend(_wire_items(message, spec, final=index == len(messages) - 1, inline=inline))
    files.check_inline_budget("openai", inline)
    params: dict[str, Any] = {
        "model": spec.id,
        "input": input_items,
        "store": False,
        "stream": True,
        "include": list(INCLUDE),
    }
    reasoning = _reasoning(spec, effort)
    if reasoning is not None:
        params["reasoning"] = reasoning
    if system_prompt:
        params["instructions"] = system_prompt
    return params


def _field(obj: Any, name: str) -> Any:
    """Read a field that the SDK type does not declare. Missing fields give None."""
    return getattr(obj, name, None)


def _usage(response: Any) -> Usage | None:
    """Convert the usage of a final response. Cached tokens and cache writes follow the vendor rule.

    ``input_tokens`` includes the cached and written tokens. Without a TTL
    split, all writes count as the default 30-minute lifetime.
    """
    raw = _field(response, "usage")
    if raw is None:
        return None
    details = _field(raw, "input_tokens_details")
    split = _field(details, "cache_write_tokens_details")
    if split is not None:
        writes = {"30m": _field(split, "ttl_30m_tokens") or 0,
                  "12h": _field(split, "ttl_12h_tokens") or 0}
    else:
        writes = {CACHE_WRITE_DEFAULT_TTL: _field(details, "cache_write_tokens") or 0}
    return openai_usage(raw.input_tokens, raw.output_tokens,
                        _field(details, "cached_tokens") or 0, writes)


def _estimate(chars: int) -> Usage:
    """Estimate the output of a reply that has no usage. The input is unknown, so it is 0."""
    return Usage(output=math.ceil(chars / CHARS_PER_TOKEN))


def _replayable(items: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    """Return the output items to replay. A reply with no message item has no useful turn."""
    if not items or not any(item["type"] == "message" for item in items):
        return None
    return items


def _has_refusal_part(response: Any) -> bool:
    """Return True when a message of the final response holds a refusal part."""
    for item in _field(response, "output") or []:
        for part in _field(item, "content") or []:
            if _field(part, "type") == "refusal":
                return True
    return False


def _response_error(response: Any) -> tuple[str, str]:
    """Return (error kind, message) from the error field of a failed response."""
    error = _field(response, "error")
    code = _field(error, "code")
    message = str(_field(error, "message") or "")
    return _CODE_KIND.get(str(code), ERROR_API), message


class _Accumulator:
    """Collects the events of one reply. Each event type has one handler."""

    def __init__(self) -> None:
        self.started = False  # the server accepted the request: output or billing may exist
        self.finished = False  # the final response arrived
        self.replied_model = ""
        self.stop_reason: str | None = None
        self.text_parts: list[str] = []
        self.thinking_parts: list[str] = []
        self.summary_index: int | None = None
        self.refused = False  # a refusal part arrived: the reply is a refusal
        self.response: Any = None  # the final response object
        self.failure: tuple[str, str] | None = None  # (kind, detail) from a failed response or error event

    def apply(self, event: Any, on_delta: Callable[[str, str], None] | None) -> None:
        kind = event.type
        if kind in ("response.created", "response.in_progress"):
            self._start(event.response)
        elif kind == "response.output_text.delta":
            self.started = True
            self.text_parts.append(event.delta)
            _notify(on_delta, "text", event.delta)
        elif kind == "response.refusal.delta":
            self.started = True
            self.refused = True
            self.text_parts.append(event.delta)  # the refusal text is shown as the reply text
            _notify(on_delta, "text", event.delta)
        elif kind == "response.reasoning_summary_text.delta":
            self._summary(event.summary_index, event.delta, on_delta)
        elif kind in ("response.completed", "response.incomplete"):
            self._final(event.response, kind)
        elif kind == "response.failed":
            self.failure = _response_error(event.response)
        elif kind == "error":
            self.failure = (_CODE_KIND.get(str(_field(event, "code")), ERROR_API),
                            str(_field(event, "message") or ""))
        # Other event types carry no text, usage or state that the app uses.

    def _start(self, response: Any) -> None:
        self.started = True
        self.replied_model = str(_field(response, "model") or self.replied_model)

    def _summary(self, index: int, delta: str, on_delta: Callable[[str, str], None] | None) -> None:
        self.started = True
        if self.summary_index is not None and index != self.summary_index and self.thinking_parts:
            self._add_thinking(SUMMARY_SEPARATOR, on_delta)
        self.summary_index = index
        self._add_thinking(delta, on_delta)

    def _add_thinking(self, text: str, on_delta: Callable[[str, str], None] | None) -> None:
        self.thinking_parts.append(text)
        _notify(on_delta, "thinking", text)

    def _final(self, response: Any, kind: str) -> None:
        self.finished = True
        self.response = response
        self.replied_model = str(_field(response, "model") or self.replied_model)
        if kind == "response.incomplete":
            details = _field(response, "incomplete_details")
            reason = str(_field(details, "reason") or "incomplete")
            self.stop_reason = _INCOMPLETE_STOP.get(reason, reason)
        else:
            self.stop_reason = str(_field(response, "status") or "completed")
        if self.refused or _has_refusal_part(response):
            self.stop_reason = STOP_REFUSAL

    def raw_items(self) -> list[dict[str, Any]] | None:
        """Return the output items as plain dicts, or None when an item type is not replayed."""
        if self.response is None:
            return None
        items: list[dict[str, Any]] = []
        for item in _field(self.response, "output") or []:
            dumped = item.model_dump(mode="json", exclude_none=True)
            if dumped.get("type") not in RAW_TYPES:
                return None
            items.append(dumped)
        return items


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


def classify_error(exc: BaseException) -> tuple[str, str]:
    """Return (error kind, provider detail). The detail is raw text and must be cleaned.

    The status code decides first. The error code in the body decides when
    the status has no entry.
    """
    if isinstance(exc, openai.APIStatusError):
        # The SDK keeps the inner error object as the body. Accept the outer form too.
        body = exc.body
        error = body.get("error", body) if isinstance(body, dict) else None
        detail = str(error.get("message") or "") if isinstance(error, dict) else ""
        code = str(error.get("code")) if isinstance(error, dict) else ""
        kind = _STATUS_KIND.get(exc.status_code) or _CODE_KIND.get(code, ERROR_API)
        return kind, detail
    if isinstance(exc, openai.APIConnectionError):
        return ERROR_NETWORK, ""
    if isinstance(exc, openai.APIError):
        return ERROR_API, ""
    if type(exc).__module__.split(".")[0] in TRANSPORT_MODULES or isinstance(exc, OSError):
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


def isolate_client(client: openai.OpenAI) -> openai.OpenAI:
    """Remove the account settings that the SDK read from the environment.

    The SDK fills the organization, project, admin key, webhook secret and
    custom headers from OPENAI_* variables. The app sends only the key it is given.
    """
    client.organization = None
    client.project = None
    client.admin_api_key = None
    client.webhook_secret = None
    client._custom_headers = {}
    client._ambient_authorizations = frozenset()
    return client


def _new_client(api_key: str) -> openai.OpenAI:
    # max_retries=0: a retry would repeat a request that the user may cancel.
    # follow_redirects=False: a redirect would send the key and the prompt to another host.
    # base_url is set, so OPENAI_BASE_URL in the environment cannot change the host.
    return isolate_client(openai.OpenAI(
        api_key=api_key, base_url=API_URL, max_retries=0, timeout=REQUEST_TIMEOUT,
        http_client=openai.DefaultHttpxClient(follow_redirects=False),
    ))


def _consume(stream: Any, acc: _Accumulator, cancel: StreamCancel,
             on_delta: Callable[[str, str], None] | None) -> None:
    for event in stream:
        if cancel.cancelled:
            break
        acc.apply(event, on_delta)


def _outcome(acc: _Accumulator, cancel: StreamCancel,
             failure: BaseException | None) -> tuple[str | None, str]:
    """Return (error kind, detail) for the reply. Kind None means the reply finished."""
    if acc.finished:
        return None, ""
    if cancel.cancelled:
        return ERROR_CANCELLED, ""
    if acc.failure is not None:
        return acc.failure
    if failure is not None:
        return classify_error(failure)
    return ERROR_NETWORK, ""  # the stream ended before the final response


def _settle(acc: _Accumulator, spec: ModelSpec, registry: Registry | None,
             partial: bool) -> tuple[Usage, Decimal | None, bool]:
    """Return (usage, cost, estimated). A partial reply or a reply with no usage has no cost."""
    if not partial and acc.response is not None:
        try:
            usage = _usage(acc.response)
        except ValueError:  # the counts do not agree: treat the usage as unknown
            usage = None
        if usage is not None:
            return usage, _cost(acc.replied_model, spec, registry, usage), False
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
    client: openai.OpenAI | None = None,
) -> StreamResult:
    """Stream one reply from OpenAI and return the result.

    This call blocks. Run it on a worker thread. ``on_delta(kind, text)`` gets
    each text or thinking piece, with kind "text" or "thinking". It must not
    raise. A cancel closes ``client``. Pass ``client`` only in tests.

    Raises ValueError for a bad effort or bad turns. Raises ProviderError when
    the request fails before the first output. Returns a partial result for
    a cancel or an error after the first output.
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
    if client is None:
        client = _new_client(api_key)
    stream: Any = None
    failure: BaseException | None = None
    try:
        if cancel.set_closer(client.close):
            stream = client.responses.create(**params)
            if cancel.set_closer(stream.close):
                _consume(stream, acc, cancel, on_delta)
    except Exception as exc:  # classified below, outside this block
        failure = exc
    finally:
        if stream is not None:
            _close_quietly(stream.close)
        if owns_client:
            _close_quietly(client.close)

    kind, detail = _outcome(acc, cancel, failure)
    if kind is not None and not acc.started and kind != ERROR_CANCELLED:
        raise ProviderError(kind, error_message(kind, detail, api_key))

    partial = kind is not None
    usage, cost, estimated = _settle(acc, spec, registry, partial)
    return StreamResult(
        provider=PROVIDER,
        requested_model=spec.id,
        replied_model=acc.replied_model,
        effort=effort,
        text="".join(acc.text_parts),
        thinking="".join(acc.thinking_parts),
        raw_content=None if partial else _replayable(acc.raw_items()),
        usage=usage,
        stop_reason=acc.stop_reason,
        partial=partial,
        estimated=estimated,
        cost_usd=cost,
        error_kind=kind,
        error=None if kind is None else error_message(kind, detail, api_key),
    )


def _close_quietly(closer: Callable[[], None]) -> None:
    try:
        closer()
    except Exception:  # already closed: nothing to release
        pass
