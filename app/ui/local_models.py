"""The found local models and the refresh. A model is known by its URL and its id."""
from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from queue import Empty, SimpleQueue

from PySide6.QtCore import QObject, QTimer, Signal

from app.core.providers.local_models import (THREAD_PREFIX, DiscoveryResult,
                                             discover_local_models, normal_url)
from app.core.registry import LocalEndpoint, ModelSpec, Registry

LOCAL = "local"
POLL_MS = 50
MAX_ERRORS = 5
MAX_NAME = 40
DiscoverFn = Callable[[tuple[LocalEndpoint, ...]], DiscoveryResult]


@dataclass(frozen=True)
class LocalRef:
    url: str
    model: str


def ref_of(spec: ModelSpec) -> LocalRef:
    return LocalRef(normal_url(spec.base_url or ""), spec.id)


class LocalCatalog:
    """The local models of models.json and the found models. Use it on the UI thread only."""

    def __init__(self, registry: Registry) -> None:
        self._registry = registry
        self.endpoints = registry.local_endpoints
        self._found: dict[LocalRef, ModelSpec] = {}
        self._vision: frozenset[tuple[str, str]] = frozenset()

    def urls(self) -> frozenset[str]:
        return frozenset(normal_url(e.base_url) for e in self.endpoints)

    def set_endpoints(self, endpoints: tuple[LocalEndpoint, ...]) -> None:
        self.endpoints = tuple(endpoints)
        urls = self.urls()
        self._found = {ref: spec for ref, spec in self._found.items() if ref.url in urls}

    def set_result(self, result: DiscoveryResult) -> int:
        """Replace the found models. Return how many the current endpoints serve."""
        urls = self.urls()
        specs = [m.spec() for m in result.models]
        self._found = {ref_of(s): s for s in specs if ref_of(s).url in urls}
        return len(self._found)

    def specs(self) -> dict[LocalRef, ModelSpec]:
        """A model of models.json wins over the same model that a server lists."""
        fixed = {ref_of(m): m for m in self._registry.models if m.provider == LOCAL}
        specs = fixed | {ref: s for ref, s in self._found.items() if ref not in fixed}
        return {ref: replace(s, vision=s.vision or (ref.url, ref.model) in self._vision)
                for ref, s in specs.items()}

    def set_all_vision(self, pairs: frozenset[tuple[str, str]]) -> None:
        self._vision = pairs

    def set_vision(self, ref: LocalRef, on: bool) -> None:
        pair = {(ref.url, ref.model)}
        self._vision = self._vision | pair if on else self._vision - pair

    def fixed_vision(self, ref: LocalRef) -> bool:
        """Return True if models.json gives image support. The owner cannot switch it off."""
        return any(m.vision and ref_of(m) == ref for m in self._registry.models
                   if m.provider == LOCAL)

    def labels(self) -> dict[LocalRef, str]:
        """Two equal labels get the URL, so that the owner can see which is which."""
        specs = self.specs()
        count = Counter(s.label for s in specs.values())
        return {ref: s.label if count[s.label] == 1 else f"{s.label} ({ref.url})"
                for ref, s in specs.items()}

    def registry(self) -> Registry:
        """The registry with the current endpoints. The adapter reads the placeholder key there."""
        return replace(self._registry, local_endpoints=self.endpoints)


def _short(text: str) -> str:
    return text if len(text) <= MAX_NAME else text[:MAX_NAME - 3] + "..."


def result_text(count: int, result: DiscoveryResult, stale: bool) -> tuple[str, bool]:
    """Return the text, and True when there is a problem."""
    text = f"Local models found: {count}."
    if not count and not result.errors:
        text += " Check the local servers in Settings."
    if result.errors:
        items = list(result.errors.items())
        text += f" Servers that failed: {len(items)}. "
        text += " ".join(f"{_short(name)}: {why}." for name, why in items[:MAX_ERRORS])
        if len(items) > MAX_ERRORS:
            text += f" {len(items) - MAX_ERRORS} more."
    if stale:
        text += " The server list changed during the refresh. Refresh again."
    return text, bool(result.errors) or stale or not count


class LocalRefresh(QObject):
    """Run one discovery in a daemon thread. The thread touches no QObject, so close is safe."""

    finished = Signal(object, object)  # DiscoveryResult or None, Exception or None

    def __init__(self, discover: DiscoverFn = discover_local_models,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._discover = discover
        self._answer: SimpleQueue | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self._poll)

    def running(self) -> bool:
        return self._answer is not None

    def start(self, endpoints: tuple[LocalEndpoint, ...]) -> bool:
        if self.running():
            return False
        self._answer = answer = SimpleQueue()
        threading.Thread(target=_run, args=(self._discover, endpoints, answer), daemon=True,
                         name=f"{THREAD_PREFIX}-refresh").start()
        self._timer.start()
        return True

    def stop(self) -> None:
        """Forget the result. Do not wait."""
        self._timer.stop()
        self._answer = None

    def _poll(self) -> None:
        try:
            result, error = self._answer.get_nowait()
        except Empty:
            return
        self.stop()
        self.finished.emit(result, error)


def _run(discover: DiscoverFn, endpoints: tuple[LocalEndpoint, ...], answer: SimpleQueue) -> None:
    try:
        answer.put((discover(endpoints), None))
    except Exception as exc:  # the UI shows each error
        answer.put((None, exc))


def probe_runs() -> bool:
    """Return True while a probe thread runs. Python waits for such a thread at exit."""
    return any(t.name.startswith(THREAD_PREFIX) for t in threading.enumerate())
