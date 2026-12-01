"""Chat Completions adapter for local OpenAI-compatible servers. No Qt.

The adapter calls ``chat.completions.create`` with ``stream=True``. It sends
no key from the caller. A local server gets the endpoint placeholder key from
the model registry, or the placeholder "local". Local models cost 0.

Reasoning text comes from the ``reasoning_content`` or ``reasoning`` delta
field, which some local servers add. It is shown as thinking. A bad request
with ``stream_options`` before output is retried once without it.

Error rules match the OpenAI adapter. The API key never appears in a result,
a message or a repr.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import openai

from app.core import files
from app.core.costs import Usage, calc_cost, local_usage
from app.core.files import AttachmentError
from app.core.providers.base import (
    ERROR_BAD_REQUEST,
    ERROR_CANCELLED,
    ERROR_NETWORK,
    STOP_MAX_TOKENS,
    STOP_REFUSAL,
    Message,
    ProviderError,
    StreamCancel,
    StreamResult,
    build_messages,
    message_text,
)
from app.core.providers.openai_adapter import (
    CHARS_PER_TOKEN,
    REQUEST_TIMEOUT,
    classify_error,
    error_message,
    isolate_client,
)
from app.core.registry import LOCAL_API_KEY_PLACEHOLDERS, ModelSpec, Registry
from app.core.storage import ReplayTurn

PROVIDER = "local"
DEFAULT_PLACEHOLDER = "local"
THINKING_FIELDS = ("reasoning_content", "reasoning")
# Chat Completions finish reasons, mapped to the app's stop reasons. Others pass through.
_FINISH_STOP = {"length": STOP_MAX_TOKENS, "content_filter": STOP_REFUSAL}


def _endpoint_key(spec: ModelSpec, registry: Registry | None) -> str:
    """Return the placeholder key of the endpoint that serves this model."""
    if registry is not None:
        wanted = (spec.base_url or "").rstrip("/")
        for endpoint in registry.local_endpoints:
            if endpoint.base_url.rstrip("/") == wanted and endpoint.api_key in LOCAL_API_KEY_PLACEHOLDERS:
                return endpoint.api_key
    return DEFAULT_PLACEHOLDER


def _reasoning_effort(spec: ModelSpec, effort: str) -> str | None:
    """Return the ``reasoning_effort`` value, or None when the request sends none."""
    if effort not in spec.efforts:
        raise ValueError(f"effort {effort!r} is not offered by {spec.key}")
    if effort != "off":
        return effort
    rule = spec.off_request
    if rule is None:
        raise ValueError(f"{spec.key} has no off rule")
    if not rule:
        return None
    if set(rule) == {"effort"}:
        return str(rule["effort"])
    raise ValueError(f"{spec.key}: an off rule with a thinking key is not supported for local models")


def _file_content(message: Message, spec: ModelSpec, *, final: bool) -> list[dict[str, Any]]:
    """Return the content of a user message with files: one text part, then the images.

    A local server takes no PDF. A PDF is refused for the final message, and
    it becomes a text placeholder for an earlier message.
    """
    texts: list[str] = []
    images: list[dict[str, Any]] = []
    for part in files.message_parts(message.files, spec, final=final, pdf_allowed=False):
        if part.file is not None:
            url = f"data:{part.file.mime_type};base64,{files.base64_text(part.file.data)}"
            images.append({"type": "image_url", "image_url": {"url": url}})
        elif part.text:
            texts.append(part.text)
    if message.text.strip():
        texts.append(message.text)
    content: list[dict[str, Any]] = []
    if texts:
        content.append({"type": "text", "text": "\n\n".join(texts)})
    return content + images


def build_params(turns: Sequence[ReplayTurn], spec: ModelSpec, *, system_prompt: str,
                 effort: str) -> dict[str, Any]:
    """Return the keyword arguments for ``chat.completions.create``. This makes no network call.

    A raw block is never sent to a local server. Text and images are sent.
    """
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    replay = build_messages(turns)
    for index, message in enumerate(replay):
        if message.attachments:
            raise ValueError("attachments are not sent yet")
        if message.files:
            content = _file_content(message, spec, final=index == len(replay) - 1)
            messages.append({"role": message.role, "content": content})
        else:
            messages.append({"role": message.role, "content": message_text(message)})
    params: dict[str, Any] = {
        "model": spec.id,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    reasoning_effort = _reasoning_effort(spec, effort)
    if reasoning_effort is not None:
        params["reasoning_effort"] = reasoning_effort
    return params


def _field(obj: Any, name: str) -> Any:
    """Read a field that the SDK type does not declare. Missing fields give None."""
    return getattr(obj, name, None)


class _Accumulator:
    """Collects the chunks of one reply."""

    def __init__(self) -> None:
        self.started = False  # the first chunk arrived: output may exist now
        self.finished = False  # a finish_reason arrived: the reply is complete
        self.replied_model = ""
        self.stop_reason: str | None = None
        self.text_parts: list[str] = []
        self.thinking_parts: list[str] = []
        self.counts: tuple[int | None, int | None] | None = None  # prompt, completion

    def apply(self, chunk: Any, on_delta: Callable[[str, str], None] | None) -> None:
        self.started = True
        self.replied_model = str(_field(chunk, "model") or self.replied_model)
        usage = _field(chunk, "usage")
        if usage is not None:
            self.counts = (_field(usage, "prompt_tokens"), _field(usage, "completion_tokens"))
        for choice in _field(chunk, "choices") or []:  # the usage chunk has no choices
            delta = choice.delta
            content = _field(delta, "content")
            if content:
                self.text_parts.append(content)
                _notify(on_delta, "text", content)
            thinking = next((t for t in (_field(delta, n) for n in THINKING_FIELDS) if t), None)
            if thinking:
                self.thinking_parts.append(thinking)
                _notify(on_delta, "thinking", thinking)
            reason = _field(choice, "finish_reason")
            if reason:
                self.finished = True
                self.stop_reason = _FINISH_STOP.get(str(reason), str(reason))

    def settle(self, spec: ModelSpec, partial: bool) -> tuple[Usage, bool]:
        """Return (usage, estimated). A partial reply or a reply with no usage is estimated."""
        if not partial and self.counts is not None:
            try:
                return local_usage(*self.counts), False
            except ValueError:  # the counts are not usable
                pass
        chars = len("".join(self.text_parts)) + len("".join(self.thinking_parts))
        return Usage(output=math.ceil(chars / CHARS_PER_TOKEN)), True


def _notify(on_delta: Callable[[str, str], None] | None, kind: str, text: str) -> None:
    if on_delta is not None and text:
        on_delta(kind, text)


def _new_client(spec: ModelSpec, key: str) -> openai.OpenAI:
    if not spec.base_url:
        raise ValueError(f"{spec.key} has no base_url")
    # max_retries=0: a retry would repeat a request that the user may cancel.
    # follow_redirects=False and trust_env=False: the request goes to this endpoint only,
    # not to a redirect target and not through a proxy from the environment.
    # isolate_client: OpenAI account headers and settings never reach a local server.
    return isolate_client(openai.OpenAI(
        api_key=key, base_url=spec.base_url, max_retries=0, timeout=REQUEST_TIMEOUT,
        http_client=openai.DefaultHttpxClient(follow_redirects=False, trust_env=False),
    ))


def _open(client: Any, params: dict[str, Any], cancel: StreamCancel) -> Any:
    """Open the stream. Retry once without stream_options after an HTTP 400 that comes before output."""
    try:
        return client.chat.completions.create(**params)
    except openai.BadRequestError:
        if cancel.cancelled or "stream_options" not in params:
            raise
    # Some local servers reject stream_options. The retry is the only extra request.
    retry = {name: value for name, value in params.items() if name != "stream_options"}
    return client.chat.completions.create(**retry)


def _outcome(acc: _Accumulator, cancel: StreamCancel,
             failure: BaseException | None) -> str | None:
    """Return the error kind for the reply, or None when the reply finished."""
    if acc.finished:
        return None
    if cancel.cancelled:
        return ERROR_CANCELLED
    if failure is not None:
        return classify_error(failure)[0]
    return ERROR_NETWORK  # the stream ended before a finish_reason


def stream_chat(
    turns: Sequence[ReplayTurn],
    *,
    spec: ModelSpec,
    api_key: str = "",
    system_prompt: str = "",
    prompt_caching: bool = False,
    effort: str,
    cancel: StreamCancel | None = None,
    on_delta: Callable[[str, str], None] | None = None,
    registry: Registry | None = None,
    client: openai.OpenAI | None = None,
) -> StreamResult:
    """Stream one reply from a local server and return the result.

    ``api_key`` is not sent. It is used only to remove a key from error text.
    ``prompt_caching`` has no effect. This call blocks, so run it on a worker
    thread. ``client`` is for tests only.

    Raises ValueError for a bad effort or bad turns. Raises ProviderError when
    the request fails before the first output. Returns a partial result for
    a cancel or an error after the first output.
    """
    try:
        params = build_params(turns, spec, system_prompt=system_prompt, effort=effort)
    except AttachmentError as exc:
        raise ProviderError(ERROR_BAD_REQUEST, str(exc)) from None
    del prompt_caching  # accepted for the same call shape as the other adapters
    cancel = cancel if cancel is not None else StreamCancel()
    acc = _Accumulator()
    owns_client = client is None
    if client is None:
        client = _new_client(spec, _endpoint_key(spec, registry))
    stream: Any = None
    failure: BaseException | None = None
    try:
        if cancel.set_closer(client.close):
            stream = _open(client, params, cancel)
            if cancel.set_closer(stream.close):
                for chunk in stream:
                    if cancel.cancelled:
                        break
                    acc.apply(chunk, on_delta)
    except Exception as exc:  # classified below, outside this block
        failure = exc
    finally:
        if stream is not None:
            _close_quietly(stream.close)
        if owns_client:
            _close_quietly(client.close)

    kind = _outcome(acc, cancel, failure)
    detail = classify_error(failure)[1] if kind is not None and failure is not None else ""
    if kind is not None and not acc.started and kind != ERROR_CANCELLED:
        raise ProviderError(kind, error_message(kind, detail, api_key))

    partial = kind is not None
    usage, estimated = acc.settle(spec, partial)
    replied = acc.replied_model or spec.id
    return StreamResult(
        provider=PROVIDER,
        requested_model=spec.id,
        replied_model=replied,
        effort=effort,
        text="".join(acc.text_parts),
        thinking="".join(acc.thinking_parts),
        raw_content=None,  # Chat Completions has no raw blocks to replay
        usage=usage,
        stop_reason=acc.stop_reason,
        partial=partial,
        estimated=estimated,
        cost_usd=calc_cost(spec, usage),  # local models are free: always 0
        error_kind=kind,
        error=None if kind is None else error_message(kind, detail, api_key),
    )


def _close_quietly(closer: Callable[[], None]) -> None:
    try:
        closer()
    except Exception:  # already closed: nothing to release
        pass

