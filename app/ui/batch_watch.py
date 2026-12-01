"""Find the batches that end. Each batch is reported once. No chat text is in a report."""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal

from app.ui.batches import BatchController

NAMES = {"succeeded": "done", "max_tokens": "cut at the token limit", "refusal": "refused",
         "errored": "failed", "canceled": "cancelled", "expired": "expired"}


@dataclass(frozen=True)
class Ended:
    id: str
    results: tuple[tuple[str, int], ...]  # the result name and the number of requests

    @property
    def good(self) -> bool:
        return all(name == "succeeded" for name, _ in self.results)


def ended_text(ended: Sequence[Ended]) -> str:
    total: Counter[str] = Counter()
    for batch in ended:
        total.update(dict(batch.results))
    count = total.total()
    head = "A batch ended" if len(ended) == 1 else f"{len(ended)} batches ended"
    parts = [f"{total[key]} {NAMES[key]}" for key in NAMES if total[key]]
    other = count - sum(total[key] for key in NAMES)
    if other:
        parts.append(f"{other} with a different result")
    return f"{head}: {count} {'request' if count == 1 else 'requests'}. {', '.join(parts)}."


class BatchWatch(QObject):
    """A batch ends when no request waits for a result. The first read after a start counts too."""

    ended = Signal(object)  # tuple[Ended, ...]

    def __init__(self, controller: BatchController, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._number = -1
        self._open: set[str] = set()
        self._told: set[str] = set()
        controller.changed.connect(self._look)

    def _look(self) -> None:
        snap = self._controller.snapshot
        if snap.number == self._number:
            return
        self._number = snap.number
        done = [b.id for b in snap.batches
                if not b.waiting and b.id in self._open and b.id not in self._told]
        self._open = {b.id for b in snap.batches if b.waiting}
        if not done:
            return
        self._told.update(done)
        results: dict[str, Counter[str]] = {bid: Counter() for bid in done}
        for item in snap.items:
            if item.batch_id in results:
                results[item.batch_id][item.result] += 1
        self.ended.emit(tuple(Ended(bid, tuple(results[bid].items())) for bid in done))
