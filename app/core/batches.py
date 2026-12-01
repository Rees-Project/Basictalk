"""Message Batches engine for Anthropic. No Qt.

The engine queues requests, sends them as batches, reads the results back by
``custom_id`` and writes one chat and one ledger row for each billed result.

Rules:
- ``queue.jsonl`` is the only record of what was sent. Each change replaces the
  whole file with an atomic write. One change is one commit point.
- Before a create call, each item moves to ``submitting``. A reply that is lost,
  or a crash in the call, leaves the item ``unknown``. The engine never sends it
  again. The owner adopts a batch or confirms that none was sent.
- A load turns every ``submitting`` item into ``unknown``.
- Results are saved in ``results/<batch_id>.jsonl`` before they are applied.
  Applying is idempotent: the chat is created once, its turns are written only
  when it is empty, and a ledger row is written only when none exists.
- One process holds ``batches/.lock``. The lock is released by the OS on a crash.
- No API key appears in a file, a log line, an error or a repr.
- Files that an item brings with ``enqueue(paths=...)`` are copied to
  ``batches/files/<custom_id>/``. That folder is deleted only by ``remove``, by a
  chat apply, or by the sweep at start. The sweep runs only after a clean load.

Files are sent inline as base64. The Files API is not used by this engine.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import re
import threading
import uuid
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import anthropic
import msvcrt

from app.core.costs import Usage, calc_cost, claude_usage
from app.core.files import AttachmentError, AttachmentStore, copy_checked
from app.core.ledger import Ledger
from app.core.providers import anthropic_adapter as adapter
from app.core.providers.base import (
    STOP_MAX_TOKENS,
    STOP_REFUSAL,
    StreamResult,
    ledger_entry,
    make_turns,
)
from app.core.registry import ModelSpec, Registry, UnknownModelError
from app.core.storage import (
    ConversationStore,
    DamagedConversationError,
    InvalidConversationIdError,
    ReplayTurn,
    UnsafePathError,
    _replace,
    check_file_name,
    check_not_link,
    clean_title,
)

__all__ = [
    "BATCH_CACHE_TTL",
    "BatchEngine",
    "BatchError",
    "BatchItem",
    "BatchPoller",
    "PROVIDER",
]

log = logging.getLogger(__name__)

PROVIDER = adapter.PROVIDER
MB = 1024 * 1024
MAX_REQUESTS = 100_000               # vendor limit of requests in one batch
MAX_BATCH_BYTES = 256 * MB           # vendor limit of the batch size; larger gives 413
PACK_BYTES = 200 * MB                # budget for one batch request, with a margin below the limit
POLL_SECONDS = 60
BATCH_CACHE_TTL = "1h"               # vendor advice: a batch can run longer than 5 minutes
CREATE_TIMEOUT = anthropic.Timeout(connect=10.0, read=120.0, write=600.0, pool=10.0)
LIST_LIMIT = 100
LIST_MAX = 500                       # newest batches read when the owner looks for a lost batch
CREATED_SKEW = timedelta(minutes=5)
FORBIDDEN_KEYS = ("stream", "speed", "fallbacks")
QUEUE_NAME = "queue.jsonl"
ASIDE_NAME = "queue.damaged.txt"
LOCK_NAME = ".lock"
RESULTS_DIR = "results"
FILES_DIR = "files"                  # own files of queued items: batches/files/<custom_id>/
CUSTOM_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
BATCH_ID_RE = re.compile(r"msgbatch_[A-Za-z0-9_-]{1,120}")
CHAT_OUTCOMES = frozenset({"succeeded", STOP_REFUSAL, STOP_MAX_TOKENS})
NO_CHAT_OUTCOMES = frozenset({"errored", "canceled", "expired"})
REMOVABLE_STATES = frozenset({"queued", "rejected", "done"})
STATES = frozenset({"queued", "submitting", "unknown", "submitted", "done", "rejected"})
COUNT_NAMES = ("processing", "succeeded", "errored", "canceled", "expired")
_REQUEST_KEYS = frozenset({"text", "model", "effort", "system_prompt", "prompt_caching", "files", "custom_id"})
ARCHIVED_ERROR ="The provider archived this batch. Its results are no longer available."
MODEL_GONE_NOTE = "The model is not in models.json. The cost is blank."
QUEUE_CHANGED = "The queue changed after you confirmed. Nothing was sent. Confirm again."
EFFORT_GONE_NOTE = "The effort is not in models.json for this model. The cost is kept."


class BatchError(Exception):
    """A batch step failed. The message never holds the API key."""


@dataclass(frozen=True)
class BatchItem:
    """One queued request.

    ``files`` holds (conv_id, file name) pairs of stored attachments. ``own_files``
    holds the names of the copies in the item's own folder, in the order given.
    """

    custom_id: str
    created_at: str
    model: str
    effort: str
    system_prompt: str
    prompt_caching: bool
    text: str
    files: tuple[tuple[str, str], ...] = ()
    state: str = "queued"
    group: str = ""
    intent_at: str = ""
    batch_id: str = ""
    conv_id: str = ""
    result: str = ""
    error: str = ""
    own_files: tuple[str, ...] = ()

    def to_row(self) -> dict[str, Any]:
        row = asdict(self)
        row["files"] = [list(pair) for pair in self.files]
        row["own_files"] = list(self.own_files)
        return row


_ITEM_FIELDS = tuple(f.name for f in fields(BatchItem))
_OPTIONAL_FIELDS = frozenset({"own_files"})  # rows written before this field have none
_TEXT_FIELDS = ("custom_id", "created_at", "model", "effort", "system_prompt", "text", "state",
                "group", "intent_at", "batch_id", "conv_id", "result", "error")


def _item_from_row(row: object) -> BatchItem:
    """Return the item of one queue row. Raise ValueError when the row is damaged."""
    if not isinstance(row, dict) or not (set(_ITEM_FIELDS) - _OPTIONAL_FIELDS) <= set(row) <= set(_ITEM_FIELDS):
        raise ValueError("bad fields")
    for name in _TEXT_FIELDS:
        if not isinstance(row[name], str):
            raise ValueError(f"{name} must be text")
    if not isinstance(row["prompt_caching"], bool):
        raise ValueError("prompt_caching must be true or false")
    raw_files = row["files"]
    if not isinstance(raw_files, list) or not all(
        isinstance(pair, list) and len(pair) == 2 and all(isinstance(v, str) for v in pair)
        for pair in raw_files
    ):
        raise ValueError("files must be a list of pairs")
    if not CUSTOM_ID_RE.fullmatch(row["custom_id"]) or row["state"] not in STATES:
        raise ValueError("bad custom_id or state")
    if row["batch_id"] and not BATCH_ID_RE.fullmatch(row["batch_id"]):
        raise ValueError("bad batch_id")
    if row["state"] == "submitted" and not row["batch_id"]:
        raise ValueError("submitted without batch_id")
    raw_own = row.get("own_files", [])
    if not isinstance(raw_own, list) or not all(isinstance(name, str) for name in raw_own):
        raise ValueError("own_files must be a list of names")
    for name in raw_own:
        check_file_name(name)  # raises ValueError for a path, a drive or a reserved name
    values = {name: row[name] for name in _TEXT_FIELDS}
    return BatchItem(
        prompt_caching=row["prompt_caching"],
        files=tuple((pair[0], pair[1]) for pair in raw_files),
        own_files=tuple(raw_own),
        **values,
    )


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _parse_time(value: object) -> datetime:
    """Return a timezone-aware datetime from text or a datetime. Raise ValueError otherwise."""
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.astimezone()
    if not isinstance(value, str):
        raise ValueError("not a time")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _new_custom_id() -> str:
    return "b" + uuid.uuid4().hex


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read one field of an SDK object or of a dict."""
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _to_dict(obj: Any) -> Any:
    """Return the JSON form of an SDK model. A dict is returned as it is."""
    if isinstance(obj, Mapping):
        return dict(obj)
    return obj.model_dump(mode="json", exclude_none=True)


def _counts(batch: Any) -> dict[str, int]:
    counts = _field(batch, "request_counts")
    return {name: int(_field(counts, name, 0) or 0) for name in COUNT_NAMES}


def _counts_text(batch: Any) -> str:
    return " ".join(f"{name}={value}" for name, value in _counts(batch).items())


def _describe(batch: Any) -> dict[str, Any]:
    """Return the owner view of one batch: its ID, creation time and processing status."""
    return {"id": _field(batch, "id"), "created_at": str(_field(batch, "created_at")),
            "status": str(_field(batch, "processing_status"))}


def _request_size(request: Mapping[str, Any]) -> int:
    return len(json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8"))


def _usage(raw: object) -> Usage:
    if not isinstance(raw, dict):
        raise BatchError("The result has no usage.")
    creation = raw.get("cache_creation")
    if isinstance(creation, dict):
        writes = {"5m": creation.get("ephemeral_5m_input_tokens"),
                  "1h": creation.get("ephemeral_1h_input_tokens")}
    else:
        # No split: the writes belong to the TTL that the batch request asked for.
        writes = {BATCH_CACHE_TTL: raw.get("cache_creation_input_tokens")}
    return claude_usage(raw.get("input_tokens"), raw.get("output_tokens"),
                        raw.get("cache_read_input_tokens"), writes)


def _batch_cost(replied: str, spec: ModelSpec | None, registry: Registry, usage: Usage) -> Decimal | None:
    """Price the usage at the batch rate. No cost when the item's model is gone or the replied model is unknown.

    A removed effort does not stop the price: the model still has its prices.
    """
    if spec is None:
        return None
    if replied == spec.id:
        return calc_cost(spec, usage, batch=True)
    try:
        other = registry.get(PROVIDER, replied)
    except UnknownModelError:
        return None
    return calc_cost(other, usage, batch=True)


def _reply(item: BatchItem, message: Mapping[str, Any], spec: ModelSpec | None,
           registry: Registry) -> StreamResult:
    """Return the reply of one succeeded result, in the shape the chat code uses."""
    content = message.get("content")
    if not isinstance(content, list):
        raise BatchError("The result has no content list.")
    blocks = [copy.deepcopy(b) for b in content if isinstance(b, dict) and isinstance(b.get("type"), str)]
    text = "".join(str(b.get("text", "")) for b in blocks if b["type"] == "text")
    thinking = "".join(str(b.get("thinking", "")) for b in blocks if b["type"] == "thinking")
    usage = _usage(message.get("usage"))
    if isinstance(message.get("model"), str):
        replied = message["model"]
    else:
        replied = spec.id if spec is not None else item.model
    stop = message.get("stop_reason")
    return StreamResult(
        provider=PROVIDER,
        requested_model=spec.id if spec is not None else item.model,
        replied_model=replied,
        effort=item.effort,
        text=text,
        thinking=thinking,
        raw_content=adapter._replayable(blocks),
        usage=usage,
        stop_reason=stop if isinstance(stop, str) else None,
        partial=False,
        estimated=False,
        cost_usd=_batch_cost(replied, spec, registry, usage),
    )


def _error_of(result: Mapping[str, Any]) -> str:
    error = result.get("error")
    inner = error.get("error") if isinstance(error, dict) else None
    if isinstance(inner, dict):
        return f"{inner.get('type', 'error')}: {inner.get('message', '')}"[:300]
    return "The request failed at the provider."


def _read_results(path: Path) -> dict[str, dict[str, Any]]:
    """Return the result rows by custom_id. A damaged line is skipped and logged."""
    rows: dict[str, dict[str, Any]] = {}
    with open(path, "rb") as f:
        for raw in f:
            try:
                row = json.loads(raw.decode("utf-8"))
            except ValueError:
                log.warning("Skipping a damaged result line in %s", path.name)
                continue
            if isinstance(row, dict) and isinstance(row.get("custom_id"), str):
                rows.setdefault(row["custom_id"], row)
    return rows


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        _replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _acquire_process_lock(path: Path) -> int:
    """Lock the batch folder for this process. Raise BatchError when another process holds it."""
    check_not_link(path)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    except OSError:
        os.close(fd)
        raise BatchError("Another Basictalk process uses the batch queue. Close it first.") from None
    return fd


def _release_process_lock(fd: int) -> None:
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass
    finally:
        os.close(fd)


def _close_quietly(closer: Callable[[], None]) -> None:
    try:
        closer()
    except Exception:  # already closed
        pass


def _chunks(prepared: Sequence[tuple[BatchItem, dict[str, Any], int]]) -> list[list[tuple[BatchItem, dict[str, Any]]]]:
    """Split the prepared requests into batches. Each batch keeps to the count and size budgets."""
    chunks: list[list[tuple[BatchItem, dict[str, Any]]]] = []
    current: list[tuple[BatchItem, dict[str, Any]]] = []
    size = 0
    for item, request, n in prepared:
        if current and (len(current) >= MAX_REQUESTS or size + n > PACK_BYTES):
            chunks.append(current)
            current, size = [], 0
        current.append((item, request))
        size += n
    if current:
        chunks.append(current)
    return chunks


class BatchEngine:
    """Queue, send, poll and apply Anthropic message batches for one data folder.

    ``client_factory`` returns an isolated client. Tests pass a fake. The
    default is the adapter's client, with retries off.
    """

    def __init__(
        self,
        data_root: str | os.PathLike[str],
        *,
        store: ConversationStore,
        ledger: Ledger,
        registry: Registry,
        api_key: str,
        client_factory: Callable[[], Any] | None = None,
    ) -> None:
        if not api_key:
            raise BatchError("An API key is needed for batches.")
        self._root = Path(data_root)
        self._dir = self._root / "batches"
        self._dir.mkdir(parents=True, exist_ok=True)
        check_not_link(self._dir)
        self._files_root = self._dir / FILES_DIR
        self._store = store
        self._ledger = ledger
        self._registry = registry
        self._api_key = api_key
        self._factory = client_factory if client_factory is not None else (
            lambda: adapter._new_client(api_key))
        self._guard = threading.RLock()
        self._refresh_lock = threading.Lock()
        self._submit_lock = threading.Lock()  # one submit at a time: no item is sent twice
        self._clients: set[Any] = set()
        self._closed = False
        self._lock_fd = _acquire_process_lock(self._dir / LOCK_NAME)
        try:
            self._items, damaged = self._load()
            self._sweep_own_files(damaged)
        except BaseException:
            _release_process_lock(self._lock_fd)
            raise

    def __repr__(self) -> str:
        return f"BatchEngine(root={self._root.name!r}, closed={self._closed})"

    @property
    def closed(self) -> bool:
        return self._closed

    # Queue file

    def _load(self) -> tuple[dict[str, BatchItem], bool]:
        """Read the queue. Keep damaged lines aside. Turn every submitting item into unknown.

        Return the items and True when this load found a damaged line.
        """
        path = self._dir / QUEUE_NAME
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            return {}, False
        lines = data.split(b"\n")
        tail = lines.pop()  # text after the last line end: a cut line when not empty
        items: dict[str, BatchItem] = {}
        damaged: list[bytes] = [tail] if tail.strip() else []
        for raw in lines:
            if not raw.strip():
                continue
            try:
                item = _item_from_row(json.loads(raw.decode("utf-8")))
            except (ValueError, UnicodeDecodeError):
                damaged.append(raw)
                continue
            if item.custom_id in items:
                damaged.append(raw)
                continue
            items[item.custom_id] = item
        if damaged:
            self._keep_aside(damaged)  # kept before the queue is rewritten without these lines
        changed = bool(damaged)
        for cid, item in list(items.items()):
            if item.state == "submitting":
                items[cid] = replace(item, state="unknown", error="The submit ended without a result.")
                changed = True
        if changed:
            self._save(items)
        return items, bool(damaged)

    def _keep_aside(self, lines: Sequence[bytes]) -> None:
        with open(self._dir / ASIDE_NAME, "ab") as f:
            for raw in lines:
                f.write(raw + b"\n")
            f.flush()
            os.fsync(f.fileno())

    def _save(self, items: Mapping[str, BatchItem]) -> None:
        text = "".join(json.dumps(item.to_row(), ensure_ascii=False, allow_nan=False) + "\n"
                       for item in items.values())
        _atomic_write(self._dir / QUEUE_NAME, text)

    def _commit(self, changes: Mapping[str, BatchItem]) -> None:
        """Write the queue with the changed items. Memory changes only after the write. Call with the guard held."""
        candidate = dict(self._items)
        candidate.update(changes)
        self._save(candidate)
        self._items = candidate

    def _drop(self, custom_id: str) -> None:
        """Write the queue without one item. Memory changes only after the write. Call with the guard held."""
        candidate = dict(self._items)
        del candidate[custom_id]
        self._save(candidate)
        self._items = candidate

    def _check_open(self) -> None:
        if self._closed:
            raise BatchError("The batch engine is closed.")

    def _log(self, batch_id: str, text: str) -> None:
        """Append one line to the batch log. A log error is logged and ignored. The text never holds the key."""
        try:
            with open(self._dir / f"{batch_id}.txt", "a", encoding="utf-8", newline="") as f:
                f.write(f"{_now()} | {text}\n")
                f.flush()
                os.fsync(f.fileno())
        except OSError:
            log.warning("Could not write the batch log for %s", batch_id)

    def _error_text(self, exc: BaseException) -> str:
        kind, detail = adapter._classify(exc)
        return adapter._message(kind, detail, self._api_key)

    def _open_client(self) -> Any:
        with self._guard:
            self._check_open()
            client = self._factory()
            self._clients.add(client)
            return client

    def _close_client(self, client: Any) -> None:
        with self._guard:
            self._clients.discard(client)
        _close_quietly(client.close)

    # Own files folders: batches/files/<custom_id>/

    def _own_path(self, custom_id: str, name: str) -> Path:
        """Return the path of one own file. Raise BatchError for a bad name or a link."""
        try:
            check_file_name(name)
            folder = self._files_root / custom_id
            path = folder / name
            check_not_link(self._files_root)
            check_not_link(folder)
            check_not_link(path)
        except (ValueError, UnsafePathError):
            raise BatchError("An own file cannot be used. Its name is not valid or it is a link.") from None
        return path

    def _own_source(self, custom_id: str, name: str) -> Path | None:
        """Return the own file, or None when it is gone or its name is no longer valid."""
        try:
            path = self._own_path(custom_id, name)
        except BatchError:
            return None
        return path if path.is_file() else None

    def _new_own_folder(self, custom_id: str) -> Path:
        """Make the own files folder of one item. It must not exist yet. Raise BatchError otherwise."""
        try:
            check_not_link(self._files_root)
            self._files_root.mkdir(parents=True, exist_ok=True)
            folder = self._files_root / custom_id
            check_not_link(folder)
            os.mkdir(folder)
        except FileExistsError:
            raise BatchError("The own files folder of this item already exists.") from None
        except (OSError, UnsafePathError):
            raise BatchError("The own files folder cannot be made. Nothing was queued.") from None
        return folder

    def _copy_own_files(self, folder: Path, paths: Sequence[str | os.PathLike[str]]) -> tuple[str, ...]:
        """Copy each file into the folder, in order. Return the stored names. Raise BatchError for a refused file."""
        names: list[str] = []
        for src in paths:
            try:
                names.append(copy_checked(src, folder).name)
            except AttachmentError as exc:
                raise BatchError(str(exc)) from None
        return tuple(names)

    def _remove_own_folder(self, custom_id: str) -> None:
        """Delete the own files folder of one item. Never follow a link. Log a failure. Never raise.

        Only plain files inside the folder are deleted. A link or a folder inside it is refused.
        """
        try:
            if not CUSTOM_ID_RE.fullmatch(custom_id):
                return
            folder = self._files_root / custom_id
            check_not_link(self._files_root)
            check_not_link(folder)
            if not folder.is_dir():
                return
            with os.scandir(folder) as entries:
                children = list(entries)
            for child in children:
                if not child.is_file(follow_symlinks=False):
                    raise UnsafePathError("A folder holds an entry that is not a plain file.")
                os.unlink(child.path)
            os.rmdir(folder)
        except Exception as exc:  # the item is already changed; the next start sweeps the folder
            log.warning("Could not delete the own files of item %s: %s", custom_id, type(exc).__name__)

    def _sweep_own_files(self, damaged: bool) -> None:
        """Delete the own files folders that no queued item needs. Run once at start. Never raise.

        A folder is needed while an item holds it and that item is not done with a chat.
        After damage in the queue, every folder is kept: a damaged line may name one.
        """
        try:
            if damaged or (self._dir / ASIDE_NAME).exists():
                log.warning("The own files folders are kept. The batch queue has damaged lines.")
                return
            check_not_link(self._files_root)
            if not self._files_root.is_dir():
                return
            needed = {i.custom_id.casefold() for i in self._items.values()
                      if not (i.state == "done" and i.conv_id)}
            with os.scandir(self._files_root) as entries:
                names = [e.name for e in entries if e.is_dir(follow_symlinks=False)]
            for name in names:
                if CUSTOM_ID_RE.fullmatch(name) and name.casefold() not in needed:
                    self._remove_own_folder(name)
        except Exception:  # the folders are kept; the next start tries again
            log.warning("The own files sweep failed. The folders are kept.")

    # Queue commands

    # Readers use a snapshot. _commit replaces the dict and never changes it, so no guard is needed.

    def items(self) -> list[BatchItem]:
        return list(self._items.values())

    def item(self, custom_id: str) -> BatchItem:
        try:
            return self._items[custom_id]
        except KeyError:
            raise BatchError(f"No queued item {custom_id!r}.") from None

    def open_batch_ids(self) -> list[str]:
        """Return the batch IDs that hold submitted items and have no applied result yet, in queue order."""
        seen: list[str] = []
        for item in self._items.values():
            if item.state == "submitted" and item.batch_id not in seen:
                seen.append(item.batch_id)
        return seen

    def _submitted_ids(self, batch_id: str) -> list[str]:
        return [i.custom_id for i in self._items.values() if i.state == "submitted" and i.batch_id == batch_id]

    def _spec(self, model: str, effort: str) -> ModelSpec:
        try:
            spec = self._registry.get(PROVIDER, model)
        except UnknownModelError:
            raise BatchError(f"{model!r} is not an Anthropic model in models.json.") from None
        if effort not in spec.efforts:
            raise BatchError(f"Effort {effort!r} is not valid for {model}.")
        return spec

    def _check_file(self, conv_id: str, name: str) -> tuple[str, str]:
        try:
            path = self._store.attachment_file(conv_id, name)
        except (DamagedConversationError, InvalidConversationIdError):
            raise BatchError("An attached file name is not valid.") from None
        if not path.is_file():
            raise BatchError(f"The attached file is missing: {name}.")
        return conv_id, name

    def enqueue(
        self,
        text: str,
        *,
        model: str,
        effort: str,
        system_prompt: str = "",
        prompt_caching: bool = False,
        files: Sequence[tuple[str, str]] = (),
        custom_id: str | None = None,
        paths: Sequence[str | os.PathLike[str]] = (),
    ) -> BatchItem:
        """Add one request to the queue. Nothing is sent. Return the new item.

        ``paths`` are files on disk. Each is copied into the item's own folder before
        the item is queued. A refused copy leaves nothing queued and no folder.
        """
        if isinstance(paths, (str, bytes, os.PathLike)):
            raise BatchError("The own files must be a list of paths.")
        source_paths = tuple(paths)
        with self._guard:
            self._check_open()
            item = self._new_item({}, text, model=model, effort=effort, system_prompt=system_prompt,
                                  prompt_caching=prompt_caching, files=files, custom_id=custom_id,
                                  paths=source_paths)
            if not source_paths:
                self._commit({item.custom_id: item})
                return item
        # The copies run outside the guard. The queue line is written after them.
        folder = self._new_own_folder(item.custom_id)
        try:
            names = self._copy_own_files(folder, source_paths)
            with self._guard:
                self._check_open()
                item = replace(item, own_files=names)
                self._commit({item.custom_id: item})
        except Exception as exc:  # the folder is ours: remove it, then refuse the request
            self._remove_own_folder(item.custom_id)
            if isinstance(exc, BatchError):
                raise
            raise BatchError("The own files could not be queued. Nothing was queued.") from None
        return item

    def enqueue_many(self, requests: Sequence[Mapping[str, Any]]) -> list[BatchItem]:
        """Add several requests in one commit. All or nothing: one refused request adds none.

        Each mapping holds the keyword arguments of ``enqueue`` and a ``text`` key.
        A refused request raises BatchError that names its position, from 1.
        """
        with self._guard:
            self._check_open()
            pending: dict[str, BatchItem] = {}
            for index, req in enumerate(requests, start=1):
                try:
                    if not isinstance(req, Mapping):
                        raise BatchError("The request must be a mapping.")
                    unknown = set(req) - _REQUEST_KEYS
                    if unknown:
                        raise BatchError(f"Unknown field: {sorted(unknown)[0]}.")
                    values = dict(req)
                    if "text" not in values:
                        raise BatchError("The text is missing.")
                    text = values.pop("text")
                    if "model" not in values or "effort" not in values:
                        raise BatchError("The model and the effort are needed.")
                    item = self._new_item(pending, text, **values)
                except BatchError as exc:
                    raise BatchError(f"Request {index}: {exc}") from None
                pending[item.custom_id] = item
            if pending:
                self._commit(pending)
            return list(pending.values())

    def remove(self, custom_id: str) -> None:
        """Remove one queued, rejected or done item. Its own files folder is deleted.

        No attachment, chat or ledger row is deleted. The folder delete never raises:
        a failure is logged. The submit lock is held during the write, so no submit
        runs at the same time. A running submit makes this call raise at once.
        """
        if not self._submit_lock.acquire(blocking=False):
            raise BatchError("A submit is running.")
        try:
            with self._guard:
                self._check_open()
                item = self._items.get(custom_id)
                if item is None:
                    raise BatchError(f"No queued item {custom_id!r}.")
                if item.state not in REMOVABLE_STATES:
                    raise BatchError(f"The item is {item.state}. The batch may already cost money. "
                                     "It cannot be removed.")
                self._drop(custom_id)
                if item.own_files:
                    self._remove_own_folder(custom_id)
        finally:
            self._submit_lock.release()

    def _new_item(
        self,
        pending: Mapping[str, BatchItem],
        text: str,
        *,
        model: str,
        effort: str,
        system_prompt: str = "",
        prompt_caching: bool = False,
        files: Sequence[tuple[str, str]] = (),
        custom_id: str | None = None,
        paths: Sequence[str | os.PathLike[str]] = (),
    ) -> BatchItem:
        """Check one request and return its item. Write nothing. Call with the guard held.

        ``pending`` holds the items of the same call that are not committed yet.
        The returned item has no own files yet: the caller copies ``paths`` and sets them.
        """
        self._spec(model, effort)
        if paths and custom_id is not None:
            raise BatchError("custom_id cannot be given with own files. The engine makes the ID.")
        cid = _new_custom_id() if custom_id is None else custom_id
        if not isinstance(cid, str) or not CUSTOM_ID_RE.fullmatch(cid):
            raise BatchError("custom_id must be 1 to 64 letters, digits, _ or -.")
        if cid in self._items or cid in pending:
            raise BatchError("custom_id is already in the queue.")
        if not isinstance(text, str) or not isinstance(system_prompt, str):
            raise BatchError("The text and the system prompt must be text.")
        if not all(isinstance(p, (str, os.PathLike)) for p in paths):
            raise BatchError("Each own file must be a path.")
        if not text.strip() and not files and not paths:
            raise BatchError("The message is empty.")
        try:
            pairs = tuple(self._check_file(conv, name) for conv, name in files)
        except (TypeError, ValueError):
            raise BatchError("Each attachment is a conversation ID and a file name.") from None
        return BatchItem(custom_id=cid, created_at=_now(), model=model, effort=effort,
                         system_prompt=system_prompt, prompt_caching=bool(prompt_caching),
                         text=text, files=pairs)

    def _request(self, item: BatchItem) -> dict[str, Any]:
        """Return one batch request for the item. Raise BatchError when it cannot be sent."""
        spec = self._spec(item.model, item.effort)
        try:
            paths = tuple(self._store.attachment_file(conv, name) for conv, name in item.files)
            paths += tuple(self._own_path(item.custom_id, name) for name in item.own_files)
            turns = [ReplayTurn(role="user", text=item.text, raw_content=None, files=paths)]
            params = adapter.build_params(
                turns, spec, system_prompt=item.system_prompt, prompt_caching=item.prompt_caching,
                effort=item.effort, file_ids={}, cache_ttl=BATCH_CACHE_TTL,
            )
        except (ValueError, DamagedConversationError, InvalidConversationIdError, AttachmentError) as exc:
            raise BatchError(str(exc) or "The request cannot be built.") from None
        params.pop("stream", None)  # a batch request is never streamed
        for key in FORBIDDEN_KEYS:
            if key in params:
                raise BatchError(f"The batch request must not hold {key!r}.")
        return {"custom_id": item.custom_id, "params": params}

    def _prepare_queued(self, expected: frozenset[str] | None = None) -> list[tuple[BatchItem, dict[str, Any], int]]:
        """Build the request of each queued item. A refused item becomes rejected and is never sent. Call without the guard.

        Only a submit moves an item out of queued, and the submit lock is held. So the snapshot stays valid.
        """
        prepared: list[tuple[BatchItem, dict[str, Any], int]] = []
        rejects: dict[str, BatchItem] = {}
        queued = [i for i in self._items.values() if i.state == "queued"]
        if expected is not None and {i.custom_id for i in queued} != expected:
            raise BatchError(QUEUE_CHANGED)
        for item in queued:
            try:
                request = self._request(item)
                size = _request_size(request)
                if size > PACK_BYTES:
                    raise BatchError("The request is too large for one batch.")
            except BatchError as exc:
                rejects[item.custom_id] = replace(item, state="rejected", error=str(exc))
                continue
            prepared.append((item, request, size))
        if rejects:
            with self._guard:
                self._commit(rejects)
        return prepared

    # Submit

    def submit_queued(self, expected: frozenset[str] | None = None) -> list[str]:
        """Send every queued item as one or more batches. Return the new batch IDs.

        Each batch writes its intent first. When a create call fails, its items
        become unknown and nothing more is sent. The owner decides what happens next.
        A second call while one runs raises BatchError at once.
        ``expected`` holds the custom_ids that the owner agreed to pay for. If the queue
        holds other items, BatchError is raised and nothing is sent.
        """
        if not self._submit_lock.acquire(blocking=False):
            raise BatchError("A submit is running.")
        try:
            with self._guard:
                self._check_open()
            prepared = self._prepare_queued(expected)
            made: list[str] = []
            for chunk in _chunks(prepared):
                made.append(self._send_chunk(chunk))
            return made
        finally:
            self._submit_lock.release()

    def _open_for_send(self) -> Any:
        """Open the client for one create call. Nothing is sent here, so a failure changes no item."""
        try:
            return self._open_client()
        except BatchError:  # the engine is closed
            raise
        except Exception:
            raise BatchError("The client could not open. Nothing was sent.") from None

    def _send_chunk(self, chunk: Sequence[tuple[BatchItem, dict[str, Any]]]) -> str:
        group = uuid.uuid4().hex
        ids = [item.custom_id for item, _ in chunk]
        intent = _now()
        client = self._open_for_send()
        try:
            with self._guard:
                self._check_open()
                if any(self._items[cid].state != "queued" for cid in ids):
                    raise BatchError("An item changed before the send. Nothing was sent.")
                self._commit({cid: replace(self._items[cid], state="submitting", group=group,
                                           intent_at=intent, error="") for cid in ids})
        except BaseException:
            self._close_client(client)
            raise
        try:
            batch = client.messages.batches.create(requests=[req for _, req in chunk],
                                                   timeout=CREATE_TIMEOUT)
        except Exception as exc:  # every create failure stays unknown: the owner decides
            message = self._error_text(exc)
            with self._guard:
                self._commit({cid: replace(self._items[cid], state="unknown", error=message)
                              for cid in ids})
            raise BatchError(f"The batch was not confirmed. The items wait for the owner. {message}") from None
        finally:
            self._close_client(client)
        batch_id = _field(batch, "id")
        if not isinstance(batch_id, str) or not BATCH_ID_RE.fullmatch(batch_id):
            with self._guard:
                self._commit({cid: replace(self._items[cid], state="unknown",
                                           error="The reply had no valid batch ID.") for cid in ids})
            raise BatchError("The reply had no valid batch ID. The items wait for the owner.")
        self._log(batch_id, f"created group={group} requests={len(ids)}")
        with self._guard:
            self._commit({cid: replace(self._items[cid], state="submitted", batch_id=batch_id,
                                       error="") for cid in ids})
        return batch_id

    # Owner decisions for unknown items

    def candidates(self, group: str) -> list[dict[str, Any]]:
        """Return the recent batches that could be the lost batch of this group.

        The API does not find a batch by custom_id. A candidate has a creation
        time after the intent, and its request total equals the group size.
        """
        items = self._items  # snapshot
        members = [i for i in items.values() if i.group == group and i.state == "unknown"]
        if not members:
            raise BatchError("No unknown items have this group.")
        member_ids = {i.custom_id for i in members}
        used = {i.batch_id for i in items.values() if i.batch_id and i.custom_id not in member_ids}
        named = self._logged_batches(group)
        since = _parse_time(members[0].intent_at) - CREATED_SKEW
        total = len(members)
        found: list[dict[str, Any]] = []
        client = self._open_client()
        try:
            if named:  # the log names the batch: no other batch can be the lost one
                for bid in named:
                    if bid not in used:
                        found.append(_describe(client.messages.batches.retrieve(bid)))
                return found
            for index, batch in enumerate(client.messages.batches.list(limit=LIST_LIMIT)):
                if index >= LIST_MAX:
                    break
                if _parse_time(_field(batch, "created_at")) < since:
                    break  # newest first: older batches follow
                if _field(batch, "id") in used:
                    continue
                if sum(_counts(batch).values()) == total:
                    found.append(_describe(batch))
        except Exception as exc:
            raise BatchError(self._error_text(exc)) from None
        finally:
            self._close_client(client)
        return found

    def _logged_batches(self, group: str) -> list[str]:
        """Return the batch IDs whose log has a line 'created group=<group>'. Read the logs only."""
        found: list[str] = []
        for path in sorted(self._dir.glob("msgbatch_*.txt")):
            if not BATCH_ID_RE.fullmatch(path.stem):
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for line in text.splitlines():
                _, sep, body = line.partition(" | ")
                if sep and body.startswith(f"created group={group} "):
                    found.append(path.stem)
                    break
        return found

    def resolve_unknown(self, group: str, *, batch_id: str | None = None,
                        confirm_not_sent: bool = False) -> None:
        """Owner step. Adopt a batch for the group, or confirm that no batch was sent.

        Adopting checks the batch against ``candidates``. Confirming moves the
        items back to queued. Only this call can resend them.
        """
        if batch_id is not None:
            if not BATCH_ID_RE.fullmatch(batch_id):
                raise BatchError("The batch ID is not valid.")
            # The used check comes first: candidates leave out the batches that items use.
            self._check_not_used(batch_id)
            if batch_id not in {c["id"] for c in self.candidates(group)}:
                raise BatchError("That batch is not a candidate for this group.")
            with self._guard:
                self._check_open()
                self._check_not_used(batch_id)
                ids = self._unknown_ids(group)
                self._commit({cid: replace(self._items[cid], state="submitted", batch_id=batch_id,
                                           error="") for cid in ids})
            self._log(batch_id, f"owner adopted group={group}")
            return
        if not confirm_not_sent:
            raise BatchError("Give a batch ID, or confirm that no batch was sent.")
        with self._guard:
            self._check_open()
            ids = self._unknown_ids(group)
            named = self._logged_batches(group)
            if named:  # a log says a batch was created: resending would pay twice
                raise BatchError(f"A batch was created for this group: {', '.join(named)}. "
                                 "Adopt it instead of confirming.")
            self._commit({cid: replace(self._items[cid], state="queued", group="", intent_at="",
                                       error="") for cid in ids})

    def _check_not_used(self, batch_id: str) -> None:
        if any(i.batch_id == batch_id for i in self._items.values()):
            raise BatchError("That batch is already used by another item.")

    def _unknown_ids(self, group: str) -> list[str]:
        ids = [i.custom_id for i in self._items.values() if i.group == group and i.state == "unknown"]
        if not ids:
            raise BatchError("No unknown items have this group.")
        return ids

    # Poll, results and apply

    def refresh(self, batch_id: str | None = None) -> dict[str, str]:
        """Read each open batch, or one batch. Save and apply the results of each ended batch.

        Return the processing status by batch ID. One batch that fails gets the
        status "error" and the other batches still run. A requested batch raises.
        """
        if batch_id is not None and not BATCH_ID_RE.fullmatch(batch_id):
            raise BatchError("The batch ID is not valid.")
        with self._refresh_lock:
            statuses: dict[str, str] = {}
            for bid in self.open_batch_ids():
                if batch_id is not None and bid != batch_id:
                    continue
                if self._closed:
                    break
                if batch_id is not None:
                    statuses[bid] = self._refresh_one(bid)
                    continue
                try:
                    statuses[bid] = self._refresh_one(bid)
                except Exception as exc:  # the other batches still run; the log holds no key
                    text = str(exc) if isinstance(exc, BatchError) else type(exc).__name__
                    log.warning("Batch refresh failed for one batch: %s", text)
                    self._log(bid, f"refresh failed: {text}")
                    statuses[bid] = "error"
            return statuses

    def _results_path(self, batch_id: str) -> Path:
        return self._dir / RESULTS_DIR / f"{batch_id}.jsonl"

    def _refresh_one(self, batch_id: str) -> str:
        """Apply the saved rows. Download again only when a submitted item has no saved row."""
        path = self._results_path(batch_id)
        rows = _read_results(path) if path.exists() else {}
        status = "ended"
        if any(cid not in rows for cid in self._submitted_ids(batch_id)):
            status = self._read_remote(batch_id, path, rows)
            if status == "ended":
                rows = _read_results(path)
            elif status != "archived":
                return status
        self._apply(batch_id, rows)
        return status

    def _read_remote(self, batch_id: str, path: Path, rows: Mapping[str, Any]) -> str:
        """Read the batch status. When it has ended, save its results to ``path``.

        An archived batch has no results. Its submitted items without a saved row expire.
        """
        client = self._open_client()
        try:
            batch = client.messages.batches.retrieve(batch_id)
            status = str(_field(batch, "processing_status"))
            self._log(batch_id, f"status={status} {_counts_text(batch)}")
            if _field(batch, "archived_at") is not None:
                self._expire(batch_id, rows)
                return "archived"
            if status == "ended":
                self._download(client, batch_id, path)
                self._log(batch_id, "results saved")
            return status
        except Exception as exc:
            raise BatchError(self._error_text(exc)) from None
        finally:
            self._close_client(client)

    def _download(self, client: Any, batch_id: str, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        try:
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                for entry in client.messages.batches.results(batch_id):
                    f.write(json.dumps(_to_dict(entry), ensure_ascii=False, allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            _replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def _expire(self, batch_id: str, rows: Mapping[str, Any]) -> None:
        """Mark the submitted items of an archived batch that have no saved row as expired."""
        gone = [cid for cid in self._submitted_ids(batch_id) if cid not in rows]
        with self._guard:
            if gone:
                self._commit({cid: replace(self._items[cid], state="done", result="expired",
                                           error=ARCHIVED_ERROR) for cid in gone})
        self._log(batch_id, f"archived: {len(gone)} item(s) expired")

    def _apply(self, batch_id: str, rows: Mapping[str, Mapping[str, Any]]) -> None:
        """Apply the saved results of one batch. The guard is held for each result. Each step can run again."""
        for cid in self._submitted_ids(batch_id):
            row = rows.get(cid)
            if row is None:
                self._log(batch_id, f"no saved result for {cid}")
                continue
            with self._guard:
                if self._items[cid].state != "submitted":
                    continue
                try:
                    self._apply_one(cid, row)
                except Exception as exc:  # the item stays submitted and is applied again on a later refresh
                    log.warning("Could not apply item %s: %s", cid, type(exc).__name__)
                    self._log(batch_id, f"apply failed for {cid}: {type(exc).__name__}")

    def _apply_one(self, cid: str, row: Mapping[str, Any]) -> None:
        result = row.get("result")
        kind = result.get("type") if isinstance(result, dict) else None
        if kind in NO_CHAT_OUTCOMES:
            error = _error_of(result) if kind == "errored" else ""
            self._commit({cid: replace(self._items[cid], state="done", result=kind, error=error)})
            return
        if kind != "succeeded" or not isinstance(result.get("message"), dict):
            raise BatchError("The result type is not known.")
        message = result["message"]
        stop = message.get("stop_reason")
        outcome = stop if stop in CHAT_OUTCOMES else "succeeded"
        item = self._items[cid]
        spec: ModelSpec | None
        try:
            spec = self._registry.get(PROVIDER, item.model)
        except UnknownModelError:  # the model left models.json: the reply is still saved
            spec = None
        reply = _reply(item, message, spec, self._registry)
        notes: list[str] = []
        if spec is None:
            notes.append(MODEL_GONE_NOTE)
        elif item.effort not in spec.efforts:
            notes.append(EFFORT_GONE_NOTE)
        missing = self._missing_files(item)
        if missing:
            notes.append(f"The attached file is missing, so the reply was saved without it: {', '.join(missing)}.")
        if not item.conv_id:
            header = self._store.create(title=clean_title(item.text)[:60], provider=PROVIDER,
                                        model=reply.requested_model, effort=item.effort,
                                        system_prompt=item.system_prompt,
                                        prompt_caching=item.prompt_caching)
            self._commit({cid: replace(item, conv_id=header.id, result=outcome)})
            item = self._items[cid]
        if not self._store.read(item.conv_id).turns:
            names = self._stage(item)
            self._store.append_turns(item.conv_id, make_turns(reply, user_text=item.text, files=names))
        batch_id = item.batch_id
        if not self._ledger.has_batch_entry(batch_id, cid):
            entry = replace(ledger_entry(reply, item.conv_id), batch=True, batch_id=batch_id, custom_id=cid)
            self._ledger.append(entry)
        self._commit({cid: replace(self._items[cid], state="done", result=outcome, error=" ".join(notes))})
        if self._items[cid].own_files:  # the chat holds its own copies now
            self._remove_own_folder(cid)

    def _source(self, conv: str, name: str) -> Path | None:
        """Return the stored file, or None when it is gone or its name is no longer valid."""
        try:
            path = self._store.attachment_file(conv, name)
        except (DamagedConversationError, InvalidConversationIdError):
            return None
        return path if path.is_file() else None

    def _missing_files(self, item: BatchItem) -> list[str]:
        missing = [name for conv, name in item.files if self._source(conv, name) is None]
        missing += [name for name in item.own_files if self._own_source(item.custom_id, name) is None]
        return missing

    def _stage(self, item: BatchItem) -> list[str]:
        """Copy the attached files that still exist into the new chat folder. Return the stored names.

        The pairs come first, then the own files. Each keeps its order.
        """
        if not item.files and not item.own_files:
            return []
        attachments = AttachmentStore(self._root)
        names: list[str] = []
        for conv, name in item.files:
            source = self._source(conv, name)
            if source is None:
                continue  # gone: the reply is saved without this file
            names.append(attachments.stage(source, item.conv_id).name)
        for name in item.own_files:
            source = self._own_source(item.custom_id, name)
            if source is None:
                continue  # gone: the reply is saved without this file
            names.append(attachments.stage(source, item.conv_id).name)
        return names

    def cancel(self, batch_id: str) -> None:
        """Ask the API to cancel one of the open batches. The result arrives on a later refresh."""
        if not BATCH_ID_RE.fullmatch(batch_id):
            raise BatchError("The batch ID is not valid.")
        with self._guard:
            if not any(i.state == "submitted" and i.batch_id == batch_id for i in self._items.values()):
                raise BatchError("That batch is not open in this queue.")
        client = self._open_client()
        try:
            client.messages.batches.cancel(batch_id)
        except Exception as exc:
            raise BatchError(self._error_text(exc)) from None
        finally:
            self._close_client(client)
        self._log(batch_id, "cancel requested")

    def close(self) -> None:
        """Stop the engine. Close the open clients at once. Wait for a running submit and refresh to end."""
        with self._guard:
            clients = [] if self._closed else list(self._clients)
            self._closed = True
        for client in clients:
            _close_quietly(client.close)
        # The submit lock first: a submit writes the queue, so the lock is released after it.
        with self._submit_lock, self._refresh_lock:
            with self._guard:
                fd, self._lock_fd = self._lock_fd, None
            if fd is not None:
                _release_process_lock(fd)


class BatchPoller:
    """Run ``engine.refresh`` every ``interval`` seconds on one daemon thread.

    ``stop`` wakes the thread at once. Close the engine too, so that a running
    request ends. The thread exits when the engine is closed.
    """

    def __init__(self, engine: BatchEngine, interval: float = POLL_SECONDS) -> None:
        self._engine = engine
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="batch-poller", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> bool:
        """Stop the loop. Return True when the thread has ended."""
        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout)
        return not self._thread.is_alive()

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def _run(self) -> None:
        while not self._stop.is_set() and not self._engine.closed:
            try:
                self._engine.refresh()
            except BatchError as exc:
                log.warning("Batch refresh failed: %s", exc)
            except Exception as exc:  # keep polling; log the type only
                log.warning("Batch refresh failed: %s", type(exc).__name__)
            self._stop.wait(self._interval)
