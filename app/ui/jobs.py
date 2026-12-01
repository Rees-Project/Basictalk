"""Run small file tasks away from the UI thread, one at a time, in order."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from PySide6.QtCore import QObject, Signal

Done = Callable[[Any, "Exception | None"], None]


class Jobs(QObject):
    """``done(result, error)`` runs on the UI thread. Call ``close`` before the app ends."""

    _ended = Signal(int, object, object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="basictalk-files")
        self._done: dict[int, Done] = {}
        self._quiet: set[int] = set()
        self._next = 0
        self._ended.connect(self._finish)

    def submit(self, task: Callable[[], Any], done: Done, quiet: bool = False) -> None:
        """A quiet task only reads. Its result is not necessary when the app closes."""
        self._next += 1
        if quiet:
            self._quiet.add(self._next)
        self._done[self._next] = done
        self._pool.submit(self._run, self._next, task)

    def busy(self) -> bool:
        return bool(self._done)

    def must_wait(self) -> bool:
        """Return True while a task runs that the app must not close before."""
        return bool(self._done.keys() - self._quiet)

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def _run(self, number: int, task: Callable[[], Any]) -> None:
        result, error = None, None
        try:
            result = task()
        except Exception as exc:  # the UI shows each error
            error = exc
        self._ended.emit(number, result, error)

    def _finish(self, number: int, result: Any, error: Exception | None) -> None:
        self._quiet.discard(number)
        self._done.pop(number)(result, error)
