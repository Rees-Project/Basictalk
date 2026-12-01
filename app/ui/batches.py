"""The batch controller. It owns the BatchEngine and the poll. Each engine call runs off the UI thread."""
from __future__ import annotations

import hashlib
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from app.core.batch_import import (ImportDefaults, ImportFileError, ImportRow, import_rows,
                                   parse_file)
from app.core.batches import (ARCHIVED_ERROR, POLL_SECONDS, PROVIDER, REMOVABLE_STATES,
                              BatchEngine, BatchError, BatchItem)
from app.core.ledger import Ledger
from app.core.registry import Registry
from app.core.secrets_store import SecretsStore
from app.core.storage import ConversationStore
from app.ui.chat_tab import failure_text
from app.ui.jobs import Jobs

# States of the controller.
NONE, READY, NO_KEY, FAILED = "none", "ready", "no-key", "failed"
MAX_REMOVE = 200  # each remove writes the full queue file
NOT_READ = "not read yet"
CLOSES = "Basictalk closes."
NO_KEY_TEXT = "No Anthropic API key is saved. Save a key in Settings to use batches."
ORDER = {"unknown": 0, "submitting": 1, "queued": 2, "rejected": 3, "submitted": 4, "done": 5}


class NoKeyError(BatchError):
    pass


@dataclass(frozen=True)
class Group:
    """A submit with no known result. The owner must decide."""

    id: str
    count: int
    sent_at: str
    error: str


@dataclass(frozen=True)
class Batch:
    id: str
    count: int
    waiting: int    # requests with no applied result
    lost: int       # requests of an archived batch with no result and no ledger row
    status: str     # the API text, or "error", "archived", "cancel requested", NOT_READ
    error: str = ""


@dataclass(frozen=True)
class Snapshot:
    number: int = 0
    items: tuple[BatchItem, ...] = ()
    counts: tuple[tuple[str, int], ...] = ()
    groups: tuple[Group, ...] = ()
    batches: tuple[Batch, ...] = ()   # the newest first
    queued: frozenset[str] = frozenset()
    chats: frozenset[tuple[str, str, str]] = frozenset()

    def count(self, state: str) -> int:
        return dict(self.counts).get(state, 0)

    @property
    def open_batches(self) -> int:
        return sum(1 for batch in self.batches if batch.waiting)


@dataclass(frozen=True)
class _Outcome:
    result: Any
    error: str
    state: str
    snapshot: Snapshot | None


class BatchController(QObject):
    """Each command returns a token, and ``finished`` brings the result. Token 0: refused.

    Two queues: a slow network call does not stop a local change of the queue.
    """

    changed = Signal()                           # a new snapshot, state or busy set
    finished = Signal(int, str, object, str)     # token, command, result, error text or ""
    chats_changed = Signal()                     # new result chats and ledger rows

    def __init__(self, data_dir: Path, store: ConversationStore, ledger: Ledger,
                 registry: Registry, secrets: SecretsStore,
                 client_factory: Callable[[], Any] | None = None,
                 poll_ms: int = POLL_SECONDS * 1000, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._data_dir, self._store, self._ledger = Path(data_dir), store, ledger
        self._registry, self._secrets, self._factory = registry, secrets, client_factory
        self._net, self._local = Jobs(self), Jobs(self)
        # Held for each local task and for an open or a key change. Not for a network call.
        self._slot = threading.RLock()
        self._engine: BatchEngine | None = None
        self._key_hash = b""
        self._snap_lock = threading.Lock()
        self._number = 0
        self._status: dict[str, tuple[str, str]] = {}
        self._stopping = False  # the engine closes: no task opens it again
        self._held = False      # the window closes: no new command
        self._ended = False
        self._token = 0
        self._running: dict[int, str] = {}
        self._known: frozenset[tuple[str, str, str]] | None = None
        self.snapshot = Snapshot()
        self.state, self.problem = NONE, ""
        self._poll = QTimer(self)
        self._poll.setSingleShot(True)
        self._poll.setInterval(poll_ms)
        self._poll.timeout.connect(lambda: self.refresh())

    # --- state

    def busy(self, op: str = "") -> bool:
        return op in self._running.values() if op else bool(self._running)

    def polling(self) -> bool:
        return self._poll.isActive()

    # --- commands

    def start(self) -> int:
        """Open the engine, but only when an earlier session made a queue."""
        path = self._data_dir / "batches" / "queue.jsonl"
        return self._run("start", lambda engine: None, quiet=True, only_if=path.is_file)

    def open(self) -> int:
        return self._run("open", lambda engine: None, quiet=True)

    def key_changed(self) -> int:
        """Call after Settings. Close and open the engine again when the key is different."""
        return self.open() if self.state != NONE else self.start()

    def enqueue(self, text: str, *, model: str, effort: str, system_prompt: str = "",
                prompt_caching: bool = False, files: Sequence[tuple[str, str]] = (),
                paths: Sequence[Path] = ()) -> int:
        """Add one request. Nothing is sent. The result is the BatchItem."""
        pairs, sources = tuple(files), tuple(paths)
        return self._run("enqueue", lambda engine: engine.enqueue(
            text, model=model, effort=effort, system_prompt=system_prompt,
            prompt_caching=prompt_caching, files=pairs, paths=sources), local=True)

    def parse(self, path: Path, defaults: ImportDefaults) -> int:
        """Check an import file. The result is the ParseResult. Nothing is queued."""
        return self._run("parse", lambda engine: parse_file(
            path, defaults, self._registry, {i.custom_id for i in engine.items()}),
            local=True, quiet=True)

    def import_rows(self, rows: Sequence[ImportRow]) -> int:
        """Add checked rows, all or none. The result is their number."""
        return self._run("import", lambda engine: len(import_rows(engine, rows)), local=True)

    def remove(self, ids: Sequence[str]) -> int:
        """Remove rows. The result is (removed, text of the first problem)."""
        wanted = tuple(ids)

        def task(engine: BatchEngine) -> tuple[int, str]:
            done, problem = 0, ""
            for cid in wanted[:MAX_REMOVE]:
                if self._stopping or self._held:
                    problem = problem or CLOSES
                    break
                try:
                    if engine.item(cid).state in REMOVABLE_STATES:
                        engine.remove(cid)
                        done += 1
                    else:
                        problem = problem or "A sent or unknown request cannot be removed."
                except BatchError as exc:
                    problem = problem or str(exc)
            if len(wanted) > MAX_REMOVE:
                problem = problem or f"One command removes {MAX_REMOVE} rows at most."
            return done, problem
        return self._run("remove", task, local=True)

    def submit(self, confirmed: frozenset[str]) -> int:
        """Send the queue. ``confirmed`` holds the custom_ids that the owner agreed to pay for."""
        return self._run("submit", lambda engine: engine.submit_queued(confirmed))

    def refresh(self) -> int:
        """Read each open batch. One refresh at a time."""
        if self.busy("refresh"):
            return 0
        return self._run("refresh", self._refresh, quiet=True)

    def _refresh(self, engine: BatchEngine) -> dict[str, str]:
        statuses: dict[str, str] = {}
        for bid in engine.open_batch_ids():  # one by one: a failure then has its reason
            if self._stopping:
                break
            reason = ""
            try:
                found = engine.refresh(bid)
            except Exception as exc:  # the other batches still run
                found, reason = {bid: "error"}, _text(exc)
            statuses.update(found)
            if bid in found:
                self._set_status(bid, found[bid], reason)
        return statuses

    def cancel(self, batch_id: str) -> int:
        def task(engine: BatchEngine) -> None:
            engine.cancel(batch_id)
            self._set_status(batch_id, "cancel requested")
        return self._run("cancel", task)

    def candidates(self, group: str) -> int:
        """Look for the lost batch. The result is a list of dicts: id, created_at, status."""
        return self._run("candidates", lambda engine: engine.candidates(group), quiet=True)

    def adopt(self, group: str, batch_id: str) -> int:
        return self._run("adopt", lambda engine: engine.resolve_unknown(group, batch_id=batch_id),
                         quiet=True)

    def confirm_not_sent(self, group: str) -> int:
        return self._run("not-sent", lambda engine: engine.resolve_unknown(
            group, confirm_not_sent=True))

    # --- close

    def must_wait(self) -> bool:
        """Return True while a change runs. A close now could lose the ID of a paid batch."""
        return self._net.must_wait() or self._local.must_wait()

    def hold(self) -> None:
        """The window closes: refuse new commands."""
        self._held = True
        self._poll.stop()

    def resume(self) -> None:
        """The window stays open after all."""
        self._held = self._stopping = False
        if self.snapshot.open_batches and self.state != NO_KEY:
            self._poll.start()

    def stop(self) -> bool:
        """Close the engine off the UI thread, which ends a read. True: it is closed."""
        self.hold()
        if not self._stopping:
            self._stopping = True
            if self._running or self._engine is not None:
                self._local.submit(self._close_engine, lambda *_: None)
        return not self._net.busy() and not self._local.busy()

    def close(self) -> None:
        """End the threads. Call it after ``stop`` returned True."""
        self._ended = True
        self._poll.stop()
        self._net.close()
        self._local.close()

    def _close_engine(self) -> None:
        with self._slot:
            engine, self._engine = self._engine, None
        if engine is not None:
            engine.close()

    # --- worker side

    def _ensure(self, check_key: bool) -> BatchEngine:
        """Return the open engine. Only the network queue changes the key: no submit runs then."""
        with self._slot:
            if self._stopping:
                raise BatchError(CLOSES)
            engine = self._engine
            if engine is not None and not check_key:
                return engine
            key = self._secrets.get_key(PROVIDER)
            mark = hashlib.sha256(key.encode()).digest() if key else b""
            if engine is not None and mark == self._key_hash:
                return engine
            if engine is not None:
                self._engine = None
                engine.close()
            if not key:
                raise NoKeyError(NO_KEY_TEXT)
            self._engine = BatchEngine(self._data_dir, store=self._store, ledger=self._ledger,
                                       registry=self._registry, api_key=key,
                                       client_factory=self._factory)
            self._key_hash = mark
            return self._engine

    def _run(self, op: str, task: Callable[[BatchEngine], Any], local: bool = False,
             quiet: bool = False, only_if: Callable[[], bool] | None = None) -> int:
        if self._held or self._ended:
            return 0
        self._token += 1
        token = self._token

        def work() -> _Outcome:
            if only_if is not None and not only_if():
                return _Outcome(None, "", NONE, None)
            if not local:
                return self._work(task, True)
            with self._slot:
                return self._work(task, False)

        self._running[token] = op
        (self._local if local else self._net).submit(
            work, lambda outcome, error: self._done(token, op, outcome, error), quiet)
        self.changed.emit()
        return token

    def _work(self, task: Callable[[BatchEngine], Any], check_key: bool) -> _Outcome:
        try:
            engine = self._ensure(check_key)
        except Exception as exc:
            state = NO_KEY if isinstance(exc, NoKeyError) else FAILED
            return _Outcome(None, _text(exc), state, None)
        result, error = None, ""
        try:
            result = task(engine)
        except Exception as exc:
            error = _text(exc)
        return _Outcome(result, error, READY, self._snap(engine))

    def _set_status(self, batch_id: str, status: str, reason: str = "") -> None:
        with self._snap_lock:
            self._status[batch_id] = (status, reason)

    def _snap(self, engine: BatchEngine) -> Snapshot:
        with self._snap_lock:  # the number and the items belong together
            self._number += 1
            number, items, status = self._number, engine.items(), dict(self._status)
        items.reverse()
        items.sort(key=lambda i: ORDER[i.state])
        groups: dict[str, list[BatchItem]] = {}
        total: Counter[str] = Counter()
        waiting: Counter[str] = Counter()
        lost: Counter[str] = Counter()
        sent: dict[str, str] = {}
        for item in items:
            if item.state == "unknown":
                groups.setdefault(item.group, []).append(item)
            if item.batch_id:
                total[item.batch_id] += 1
                waiting[item.batch_id] += item.state == "submitted"
                lost[item.batch_id] += item.error == ARCHIVED_ERROR
                sent[item.batch_id] = item.intent_at
        batches = []
        for bid in sorted(total, key=lambda b: sent[b], reverse=True):
            name, reason = status.get(bid, (NOT_READ if waiting[bid] else "ended", ""))
            if lost[bid]:
                name, reason = "archived", ""
            elif not waiting[bid] and name != "archived":
                name, reason = "ended", ""
            batches.append(Batch(bid, total[bid], waiting[bid], lost[bid], name, reason))
        return Snapshot(
            number, tuple(items), tuple(Counter(i.state for i in items).items()),
            tuple(Group(g, len(m), m[0].intent_at, m[0].error) for g, m in groups.items()),
            tuple(batches), frozenset(i.custom_id for i in items if i.state == "queued"),
            frozenset((i.custom_id, i.conv_id, i.state) for i in items if i.conv_id))

    # --- UI side

    def _done(self, token: int, op: str, outcome: _Outcome | None,
              error: Exception | None) -> None:
        self._running.pop(token, None)
        if outcome is None:
            outcome = _Outcome(None, _text(error), FAILED, None)
        if self._ended:
            return
        new = False
        if not self._stopping:
            if outcome.state != NONE:
                self.state = outcome.state
                self.problem = "" if outcome.state == READY else outcome.error
            if outcome.snapshot is not None and outcome.snapshot.number > self.snapshot.number:
                self.snapshot = outcome.snapshot
                # The start scan of the window can be older than the first refresh.
                new = self.snapshot.chats != self._known and (
                    self._known is not None or op == "refresh")
                self._known = self.snapshot.chats
            self._next_poll(op)
        self.changed.emit()
        if new:
            self.chats_changed.emit()
        self.finished.emit(token, op, outcome.result, outcome.error)

    def _next_poll(self, op: str) -> None:
        if self._held or self.state == NO_KEY or not self.snapshot.open_batches:
            self._poll.stop()
        elif op in ("start", "open") and self.state == READY and not self.polling():
            self.refresh()
        elif op == "refresh" or not (self.polling() or self.busy("refresh")):
            self._poll.start()


def _text(exc: Exception | None) -> str:
    if isinstance(exc, (BatchError, ImportFileError)):
        return str(exc)
    return failure_text(exc)
