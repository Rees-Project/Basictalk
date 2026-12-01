"""Stream workers for the chats. This module imports Qt. The other core modules do not.

One ChatStreamWorker runs one reply for one chat. WorkerManager starts the
workers and forwards their signals. Each signal starts with conv_id.

Rules:
- ``start_stream`` runs on the UI thread. It checks the request and reads the
  conversation before it writes the user turn. A refused request writes nothing.
- The worker thread saves the reply before it marks itself settled. Then it
  emits the terminal signal. Each terminal signal comes after the mark, so a
  slot sees the stream as finished.
- A worker keeps its API key only while its stream runs and while it saves
  the result. The key reference is cleared before the thread ends.
- ``cancel`` sets the cancel flag and closes the connection. It does not wait.
- ``cancel_all`` waits for every thread of the manager with one time limit.
  A running thread is never released or destroyed.
- No signal, message or log line holds the API key.
"""
from __future__ import annotations

import inspect
import logging
import math
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal

from app.core.costs import Usage
from app.core.files import CACHE_FILE_NAME, UNSAFE, AttachmentError, FileCache, check_send_files
from app.core.ledger import Ledger
from app.core.providers import (
    SUPPORTED_PROVIDERS,
    ProviderError,
    StreamCancel,
    StreamResult,
    UnsupportedProviderError,
    ledger_entry,
    make_turns,
    stream_chat,
)
from app.core.providers.anthropic_adapter import CHARS_PER_TOKEN
from app.core.providers.base import ERROR_API, ERROR_BAD_REQUEST
from app.core.registry import ModelSpec, Registry
from app.core.storage import (
    ConversationStore,
    DamagedConversationError,
    ReplayTurn,
    Turn,
    check_conversation_id,
)

__all__ = [
    "ChatStreamWorker",
    "DEFAULT_CANCEL_TIMEOUT_MS",
    "ManagerClosedError",
    "StreamBusyError",
    "StreamRequest",
    "WorkerManager",
]

log = logging.getLogger(__name__)

StreamFn = Callable[..., StreamResult]
DEFAULT_CANCEL_TIMEOUT_MS = 5000
RELEASE_WAIT_MS = 1000
REDACTED = "[key removed]"
STAGE_ASSISTANT = "assistant"
STAGE_LEDGER = "ledger"
_THINKING = "thinking"
_TEXT = "text"

# Every started worker stays referenced here until its thread has ended.
# Without this, a garbage-collected manager could destroy a running QThread.
_KEEP_ALIVE: set[ChatStreamWorker] = set()


class StreamBusyError(RuntimeError):
    """The chat already has a running reply."""


class ManagerClosedError(RuntimeError):
    """``cancel_all`` was called. The manager refuses new streams."""


@dataclass(frozen=True)
class StreamRequest:
    """One user message and the settings for its reply. The API key is not in repr.

    ``files`` holds the stored file names of the message, in the chat folder.
    """

    conv_id: str
    user_text: str
    spec: ModelSpec
    effort: str
    api_key: str = field(repr=False)
    files: tuple[str, ...] = ()
    system_prompt: str = ""
    prompt_caching: bool = False
    registry: Registry | None = None


@dataclass(frozen=True)
class _Failure:
    """A failed stream. ``partial`` holds the text that arrived before the failure, or None."""

    kind: str
    message: str
    partial: StreamResult | None


def _redact(text: str, api_key: str) -> str:
    """Return text with the API key removed."""
    return text.replace(api_key, REDACTED) if api_key else text


def _takes_file_cache(fn: Callable[..., object]) -> bool:
    """Return True when fn accepts a file_cache keyword. An older stream function gets no such keyword."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "file_cache" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _check_files(store: ConversationStore, conv_id: str, names: Sequence[str], spec: ModelSpec) -> None:
    """Raise AttachmentError when a stored file of the new message cannot be sent. Call before any write."""
    if not names:
        return
    paths = []
    for name in names:
        try:
            paths.append(store.attachment_file(conv_id, name))
        except DamagedConversationError:
            raise AttachmentError(UNSAFE, "An attached file name is not valid. Remove the file.") from None
    check_send_files(paths, spec)


def _estimate_usage(visible_chars: int) -> Usage:
    """Estimate the output tokens of a reply that has no usage. Same rule as the adapter.

    The input count is 0, because the provider sent none. The output count is
    the visible characters divided by CHARS_PER_TOKEN, rounded up.
    """
    return Usage(uncached_input=0, output=math.ceil(visible_chars / CHARS_PER_TOKEN))


class ChatStreamWorker(QThread):
    """Run one reply for one chat on a worker thread. Use WorkerManager.start_stream."""

    thinking_chunk = Signal(str, str)     # conv_id, text
    text_chunk = Signal(str, str)         # conv_id, text
    turn_finished = Signal(str, object)   # conv_id, StreamResult (may be partial)
    turn_failed = Signal(str, str, str)   # conv_id, error kind, message
    save_failed = Signal(str, str, str)   # conv_id, stage ("assistant" or "ledger"), message
    settled = Signal(object)              # the worker, sent after the saves, before the terminal signal
    thread_ended = Signal(object)         # the worker, sent as the last step of run()

    def __init__(
        self,
        request: StreamRequest,
        turns: Sequence[ReplayTurn],
        store: ConversationStore,
        ledger: Ledger,
        stream_fn: StreamFn = stream_chat,
        file_cache: FileCache | None = None,
    ) -> None:
        super().__init__()
        self._request = request
        self._turns = list(turns)
        self._store = store
        self._ledger = ledger
        self._stream_fn = stream_fn
        self._file_cache = file_cache
        self._pass_cache = _takes_file_cache(stream_fn)
        self._cancel: StreamCancel | None = StreamCancel()
        self._text_parts: list[str] = []
        self._thinking_parts: list[str] = []
        self._state_lock = threading.Lock()
        self._active = True

    @property
    def conv_id(self) -> str:
        return self._request.conv_id

    def __repr__(self) -> str:
        return f"ChatStreamWorker(conv_id={self.conv_id!r})"

    def is_active(self) -> bool:
        """Return False once the reply is final. The thread may still run for a moment."""
        with self._state_lock:
            return self._active

    def request_cancel(self) -> None:
        """Stop the stream. Return at once. The thread ends later."""
        cancel = self._cancel
        if cancel is not None:
            cancel.cancel()

    def run(self) -> None:
        key = self._request.api_key  # kept for redaction of the messages below
        outcome = self._stream()
        self._forget_secrets()
        result = outcome.partial if isinstance(outcome, _Failure) else outcome
        if result is not None:
            self._save(result, key)
        self._settle()
        if isinstance(outcome, _Failure):
            self.turn_failed.emit(self.conv_id, outcome.kind, outcome.message)
        else:
            self.turn_finished.emit(self.conv_id, self._clean(outcome, key))
        self.thread_ended.emit(self)

    def _stream(self) -> StreamResult | _Failure:
        req = self._request
        extra: dict[str, Any] = {}
        if self._pass_cache and self._file_cache is not None:
            extra["file_cache"] = self._file_cache
        try:
            return self._stream_fn(
                self._turns,
                spec=req.spec,
                api_key=req.api_key,
                system_prompt=req.system_prompt,
                prompt_caching=req.prompt_caching,
                effort=req.effort,
                cancel=self._cancel,
                on_delta=self._on_delta,
                registry=req.registry,
                **extra,
            )
        except ProviderError as exc:
            return self._failure(exc.kind, exc.message, req.api_key)
        except ValueError:
            return self._failure(ERROR_BAD_REQUEST, "The request is not valid.", req.api_key)
        except Exception as exc:
            log.error("Stream failed for chat %s: %s", self.conv_id, type(exc).__name__)
            message = f"Unexpected error: {type(exc).__name__}."
            return self._failure(ERROR_API, message, req.api_key)

    def _failure(self, kind: str, message: str, key: str) -> _Failure:
        message = _redact(message, key)
        return _Failure(kind, message, self._partial(kind, message))

    def _partial(self, kind: str, message: str) -> StreamResult | None:
        """Return a partial result from the deltas that arrived. None when none arrived."""
        if not self._text_parts and not self._thinking_parts:
            return None
        text = "".join(self._text_parts)
        thinking = "".join(self._thinking_parts)
        spec = self._request.spec
        return StreamResult(
            provider=spec.provider,
            requested_model=spec.id,
            replied_model="",
            effort=self._request.effort,
            text=text,
            thinking=thinking,
            raw_content=None,
            usage=_estimate_usage(len(text) + len(thinking)),
            stop_reason=None,
            partial=True,
            estimated=True,
            cost_usd=None,
            error_kind=kind,
            error=message,
        )

    def _on_delta(self, kind: str, text: str) -> None:
        if not text:
            return
        if kind == _THINKING:
            self._thinking_parts.append(text)
            self.thinking_chunk.emit(self.conv_id, text)
        elif kind == _TEXT:
            self._text_parts.append(text)
            self.text_chunk.emit(self.conv_id, text)

    def _forget_secrets(self) -> None:
        """Drop the key and the cancel closer. Later messages use the copy in run()."""
        self._request = replace(self._request, api_key="")
        self._cancel = None

    def _save(self, result: StreamResult, key: str) -> None:
        """Save the reply turn, then the ledger row. A failed write does not stop the other."""
        try:
            self._store.append_turns(self.conv_id, make_turns(result))
        except Exception as exc:
            self._save_failed(STAGE_ASSISTANT, exc, key)
        try:
            self._ledger.append(ledger_entry(result, self.conv_id))
        except Exception as exc:
            self._save_failed(STAGE_LEDGER, exc, key)

    def _save_failed(self, stage: str, exc: Exception, key: str) -> None:
        log.error("Could not save the %s for chat %s: %s", stage, self.conv_id,
                  type(exc).__name__)
        message = _redact(str(exc), key) or "The save failed."
        self.save_failed.emit(self.conv_id, stage, message)

    def _clean(self, result: StreamResult, key: str) -> StreamResult:
        if result.error is None:
            return result
        return replace(result, error=_redact(result.error, key))

    def _settle(self) -> None:
        with self._state_lock:
            self._active = False
        self.settled.emit(self)


class WorkerManager(QObject):
    """Start and stop the stream workers. Forwards each worker signal. Use on the UI thread."""

    thinking_chunk = Signal(str, str)
    text_chunk = Signal(str, str)
    turn_finished = Signal(str, object)
    turn_failed = Signal(str, str, str)
    save_failed = Signal(str, str, str)
    active_changed = Signal(int)          # active reply count, sent on each start and end

    def __init__(
        self,
        store: ConversationStore,
        ledger: Ledger,
        stream_fn: StreamFn = stream_chat,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._store = store
        self._ledger = ledger
        self._stream_fn = stream_fn
        self._file_cache = FileCache(store.data_dir / CACHE_FILE_NAME)
        self._workers: dict[str, ChatStreamWorker] = {}  # the newest worker of each chat
        self._live: set[ChatStreamWorker] = set()        # every worker whose thread is not released
        self._closed = False

    def start_stream(self, request: StreamRequest) -> ChatStreamWorker:
        """Save the user turn, start a worker and return it.

        Checks run before any write. The conversation is read once before the
        write and once after it. If the second read fails, the user turn stays
        on disk and the read error is raised.
        """
        if self._closed:
            raise ManagerClosedError("The app is closing. No new reply starts.")
        if self.is_running(request.conv_id):
            raise StreamBusyError(f"Chat {request.conv_id} already has a running reply.")
        check_conversation_id(request.conv_id)
        if not request.user_text.strip() and not request.files:
            raise ValueError("The message is empty.")
        if request.effort not in request.spec.efforts:
            raise ValueError(f"Effort {request.effort!r} is not valid for this model.")
        spec = request.spec
        if self._stream_fn is stream_chat and spec.provider not in SUPPORTED_PROVIDERS:
            raise UnsupportedProviderError(f"provider {spec.provider!r} has no adapter yet")
        conv = request.conv_id
        _check_files(self._store, conv, request.files, spec)
        self._store.replay(conv, spec.provider, spec.id)
        self._store.append_turns(conv, [Turn(role="user", text=request.user_text, files=list(request.files))])
        turns = self._store.replay(conv, spec.provider, spec.id)
        worker = ChatStreamWorker(request, turns, self._store, self._ledger, self._stream_fn,
                                  file_cache=self._file_cache)
        worker.thinking_chunk.connect(self.thinking_chunk)
        worker.text_chunk.connect(self.text_chunk)
        worker.turn_finished.connect(self.turn_finished)
        worker.turn_failed.connect(self.turn_failed)
        worker.save_failed.connect(self.save_failed)
        worker.settled.connect(self._on_settled)
        worker.thread_ended.connect(self._on_thread_ended)
        self._reap()
        self._workers[conv] = worker
        self._live.add(worker)
        _KEEP_ALIVE.add(worker)
        worker.start()
        self.active_changed.emit(self.active_count())
        return worker

    def is_running(self, conv_id: str) -> bool:
        worker = self._workers.get(conv_id)
        return worker is not None and worker.is_active()

    def active_count(self) -> int:
        return sum(1 for worker in self._live if worker.is_active())

    def cancel(self, conv_id: str) -> bool:
        """Stop one running reply. Return True when a reply was running. Does not wait."""
        if not self.is_running(conv_id):
            return False
        self._workers[conv_id].request_cancel()
        return True

    def cancel_all(self, timeout_ms: int = DEFAULT_CANCEL_TIMEOUT_MS) -> bool:
        """Close the manager, cancel every active reply and wait up to timeout_ms in total.

        Waits for the threads of replaced workers too. Return True when every
        thread of this manager has ended. Refuse new streams from now on.
        """
        self._closed = True
        workers = list(self._live)
        for worker in workers:
            if worker.is_active():
                worker.request_cancel()
        deadline = time.monotonic() + max(0, timeout_ms) / 1000
        for worker in workers:
            remaining_ms = max(0, int((deadline - time.monotonic()) * 1000))
            worker.wait(remaining_ms)
        self._reap()
        return not self._live

    def _on_settled(self, worker: ChatStreamWorker) -> None:
        self.active_changed.emit(self.active_count())

    def _on_thread_ended(self, worker: ChatStreamWorker) -> None:
        """Release the worker once its thread has ended. Runs on the UI thread."""
        if worker.wait(RELEASE_WAIT_MS):
            self._release(worker)

    def _release(self, worker: ChatStreamWorker) -> None:
        if self._workers.get(worker.conv_id) is worker:
            del self._workers[worker.conv_id]
        self._live.discard(worker)
        _KEEP_ALIVE.discard(worker)

    def _reap(self) -> None:
        """Release workers whose threads have ended. Never release a running thread."""
        for worker in list(self._live):
            if worker.isFinished():
                self._release(worker)
