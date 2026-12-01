"""One chat: settings, message feed and composer.

A new chat gets its file at the first Send. The API key exists only inside
``_start``: no widget keeps the key or the StreamRequest.
"""
from __future__ import annotations

import time
from collections import deque
from collections.abc import Sequence
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QTextCursor
from PySide6.QtWidgets import (QComboBox, QFrame, QLabel, QPushButton, QScrollArea,
                               QTextBrowser, QVBoxLayout, QWidget)

from app.core.providers import SUPPORTED_PROVIDERS
from app.core.providers.base import ERROR_CANCELLED, StreamResult
from app.core.registry import ModelSpec, Registry, UnknownModelError
from app.core.secrets_store import SecretsError, SecretsStore
from app.core.storage import (Conversation, ConversationStore, DamagedConversationError,
                              StorageError, Turn, clean_title)
from app.core.workers import (STAGE_LEDGER, ManagerClosedError, StreamBusyError, StreamRequest,
                              WorkerManager)
from app.ui import attachments, theme
from app.ui.attachments import FileDesk, Item, Ready, UnsentFiles, local_files
from app.ui.bars import WrapBar, set_font_sheet
from app.ui.composer import Composer, TextBox
from app.ui.jobs import Jobs
from app.ui.local_models import LOCAL, LocalCatalog, LocalRef, ref_of
from app.ui.message_card import CodeBlock, MessageCard
from app.ui.notices import Notices, ScrollText, plain_label

if TYPE_CHECKING:  # the controller imports this module
    from app.ui.batches import BatchController

REF_ROLE = Qt.ItemDataRole.UserRole + 1  # the LocalRef of a local model item
PROVIDER_NAMES = {"anthropic": "Anthropic", "openai": "OpenAI", "google": "Gemini",
                  "local": "Local"}
SAVE_DELAY_MS = 600
TITLE_CHARS = 60
HOLD_MS = 250  # a new font size has its layout after this time
FONT_SLICE_S = 0.008  # work time on the messages before the UI thread gets control again
FONT_START_MS = 200   # the bars and the messages in view get their layout before the others
FLOW_SLICE_S = 0.008  # layout time before the UI thread gets control again
FLOW_MS = 20          # time after a new width, before the messages out of view get it
TURN_MS = 5           # two chats do not do a slice of layout directly one after the other
LOAD_FIRST = 4        # messages that show at once when a chat opens
LOAD_MS = 5           # time for the owner between two load steps
LOAD_SLICE_S = 0.008  # time for the render in one load step
LOAD_SLICES = 12      # after these steps, a long message goes to the feed and continues there
LOAD_OPEN = 2         # long messages that can render in the feed at the same time
COVER_MS = 500        # longest time that a long message keeps the feed covered
CACHING_PROVIDER = "anthropic"
CACHING_TIP = """Prompt caching. A change applies to the next send.
Caching can lower the cost of repeated input.
A cache write costs more than normal input.
Short prompts do not cache.
A model change starts a new cache."""
BATCH_PROVIDER = "anthropic"
VISION_TIP = """Can this local model read images?
Basictalk sends an image only when this is on.
A change applies to the next send, in each chat with this model."""
NO_REPLY = "No reply: this message has no saved reply."
ERROR_NAMES = {
    "bad_key": "The provider refused the API key", "rate_limit": "Rate limit",
    "overloaded": "The provider is overloaded", "network": "Network error",
    "bad_request": "The provider refused the request", "api_error": "Provider error",
}


def error_text(kind: str | None, message: str | None) -> str:
    name = ERROR_NAMES.get(kind or "", "Error")
    return f"{name}: {message}" if message else name


def failure_text(exc: Exception | None) -> str:
    """Return text for a local failure. An unknown error shows its type only."""
    if isinstance(exc, (StorageError, SecretsError, OSError, ValueError,
                        ManagerClosedError, StreamBusyError)):
        return str(exc) or type(exc).__name__
    return type(exc).__name__


class _Note(QLabel):
    """A line of text in the feed. It follows the font size in the same way as a card."""

    def __init__(self, text: str, name: str) -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setText(text)
        self.setObjectName(name)
        self.setWordWrap(True)
        self.font_pt = 0
        self.apply_font()

    def apply_font(self) -> None:
        if self.font_pt != theme.font_pt():
            self.font_pt = theme.font_pt()
            self.setFont(theme.text_font())


class _FeedBody(QWidget):
    """Its height comes from its width. A minimum height would leave a gap below wrapped text."""

    moved = Signal()  # the messages can have a new place
    flowing = False   # some messages keep an old width: it must not make the body wider

    def minimumSizeHint(self) -> QSize:
        return QSize(0 if self.flowing else super().minimumSizeHint().width(), 0)

    def event(self, event) -> bool:
        done = super().event(event)
        if event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Resize):
            self.moved.emit()
        return done


class _Feed(QScrollArea):
    """The other parts of the chat get their size first."""

    placed = Signal()  # a new place or size
    rewidth = Signal()  # a new width, before the messages get it

    def resizeEvent(self, event) -> None:
        if event.size().width() != event.oldSize().width():
            self.rewidth.emit()
        super().resizeEvent(event)
        self.placed.emit()

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        self.placed.emit()

    def sizeHint(self) -> QSize:
        return self.minimumSizeHint()

    def minimumSizeHint(self) -> QSize:
        return QSize(super().minimumSizeHint().width(), theme.px(theme.FEED_MIN_HEIGHT))


class _ModelCombo(QComboBox):
    """The label of a found model can be long. The minimum keeps the window small."""

    def minimumSizeHint(self) -> QSize:
        size = super().minimumSizeHint()
        return QSize(min(size.width(), theme.px(theme.MODEL_MIN_WIDTH)), size.height())


class ChatTab(QWidget):
    running_changed = Signal(bool)
    reply_ended = Signal()
    created = Signal(str)           # the chat has its file now
    vision_requested = Signal(object, bool)  # LocalRef, on
    load_ended = Signal(str, bool)  # False: the chat cannot be read
    _last_turn = (0, 0.0)  # of all chats: the chat and the end of the last slice of layout

    def __init__(self, registry: Registry, store: ConversationStore, secrets: SecretsStore,
                 manager: WorkerManager, jobs: Jobs, parent: QWidget | None = None,
                 providers: frozenset[str] = SUPPORTED_PROVIDERS,
                 catalog: LocalCatalog | None = None, *, desk: FileDesk,
                 batches: BatchController | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("chatTab")
        self._registry, self._store, self._secrets = registry, store, secrets
        self._manager, self._jobs = manager, jobs
        self._providers = providers
        self._catalog = catalog if catalog is not None else LocalCatalog(registry)
        self.conv_id = ""
        self.running = False
        self.sending = False    # the app checks the files: the reply starts after that
        self.batch = False      # Send adds the message to the batch queue
        self.queue_error = ""   # the reason that the queue refused the last message
        self._batches, self._token = batches, 0
        self._queued_items: tuple[Item, ...] = ()
        self._desk, self._problem_number = desk, count(1)
        self.unsent = UnsentFiles(desk)
        self.unsent.changed = self._files_changed
        self.title = ""         # the saved title; empty for a new chat
        self.save_error = ""
        self.unsaved = False    # a reply of this session is not in the chat file
        self._loading = False
        self._damaged = False
        self._filling = False   # the code, not the owner, changes the selectors
        self._dirty = False
        self._retired = False
        self._cards: list[MessageCard] = []
        self._items: list[MessageCard | _Note] = []  # each widget of the feed that has text
        self._font_timer = QTimer(self)  # the messages get a new font size in slices
        self._font_timer.setSingleShot(True)
        self._font_timer.timeout.connect(self._font_step)
        self._frozen: set[MessageCard] = set()  # they keep an old width, out of the view
        self._flow_timer = QTimer(self)  # they get the new width in slices
        self._flow_timer.setSingleShot(True)
        self._flow_timer.timeout.connect(self._flow_step)
        self._older: deque[Turn | None] = deque()  # not in the feed yet. None: the reply is missing
        self._rendering: list[MessageCard] = []    # loaded messages with a render that runs
        self._load_timer = QTimer(self)
        self._load_timer.setSingleShot(True)
        self._load_timer.timeout.connect(self._load_step)
        self._cover_end = 0.0
        self._ready: MessageCard | None = None  # the next older message: not in the feed yet
        self._slices = 0
        self._adding = False    # older messages come into the feed
        self._reply: MessageCard | None = None
        self._user_count = 0
        self._follow = True
        self._placing = False
        self._anchor: tuple[QWidget, int, int] | None = None  # block, character, pixels
        self._holding = False  # a new font size moves the text: do not read the scroll bar
        self._hold_timer = QTimer(self)
        self._hold_timer.setSingleShot(True)
        self._hold_timer.setInterval(HOLD_MS)
        self._hold_timer.timeout.connect(self._release)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self.save_settings)
        self._place_timer = QTimer(self)
        self._place_timer.setSingleShot(True)
        self._place_timer.setInterval(0)
        self._place_timer.timeout.connect(self._place)
        self._build()
        self._fill_providers()
        default = next((m for m in registry.models if m.provider in providers),
                       registry.models[0])
        self._select(default.provider, default.id, default.default_effort or "",
                     ref_of(default) if default.provider == LOCAL else None)
        manager.thinking_chunk.connect(self._on_thinking)
        manager.text_chunk.connect(self._on_text)
        manager.turn_finished.connect(self._on_finished)
        manager.turn_failed.connect(self._on_failed)
        manager.save_failed.connect(self._on_save_failed)
        if batches is not None:
            batches.finished.connect(self._batch_finished)
        self._update()

    # --- widgets

    def _build(self) -> None:
        bar = self._bar_frame = QFrame()
        bar.setObjectName("chatBar")
        self.provider, self.model, self.effort = QComboBox(), _ModelCombo(), QComboBox()
        self.caching = QPushButton("Off")
        self.caching.setCheckable(True)
        parts: list[QWidget] = []
        for name, widget in (("Provider", self.provider), ("Model", self.model),
                             ("Effort", self.effort), ("Caching", self.caching)):
            widget.setAccessibleName(name)
            widget.setToolTip(name)
            if isinstance(widget, QComboBox):
                widget.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            part = QWidget()
            column = QVBoxLayout(part)
            column.setContentsMargins(0, 0, 0, 0)
            column.setSpacing(2)
            column.addWidget(plain_label(name, "hint"))
            column.addWidget(widget)
            parts.append(part)
        self.caching_part = parts[-1]
        self.caching.setAccessibleName("Prompt caching")
        self.caching.setToolTip(CACHING_TIP)
        self.vision = QPushButton("Off")
        self.vision.setCheckable(True)
        self.vision.setAccessibleName("Can read images")
        self.vision.setToolTip(VISION_TIP)
        self.vision_part = QWidget()
        column = QVBoxLayout(self.vision_part)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(2)
        column.addWidget(plain_label("Can read images", "hint"))
        column.addWidget(self.vision)
        parts.append(self.vision_part)
        self.prompt_button = QPushButton("System prompt")
        self.prompt_button.setCheckable(True)
        parts.append(self.prompt_button)
        self.bar = WrapBar(parts, stretch=5, bottom=5)
        self.bar.layout().setContentsMargins(0, 0, 0, 0)
        self.prompt = TextBox()
        self.prompt.setAccessibleName("System prompt")
        self.prompt.setPlaceholderText("Instructions for the model in this chat.")
        self.prompt.setTabChangesFocus(True)
        self.prompt.hide()
        box = QVBoxLayout(bar)
        box.setContentsMargins(theme.PAD, theme.SPACE, theme.PAD, theme.SPACE)
        box.addWidget(self.bar)
        box.addWidget(self.prompt)

        self.feed = _Feed()
        self.feed.setObjectName("feed")
        self.feed.setFrameShape(QFrame.Shape.NoFrame)
        self.feed.setWidgetResizable(True)
        self.feed.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = self._body = _FeedBody()
        body.setObjectName("feedBody")
        body.moved.connect(self._keep_place)
        self.feed.rewidth.connect(self._freeze)
        self._feed_box = QVBoxLayout(body)
        self._feed_box.setContentsMargins(theme.PAD, theme.PAD, theme.PAD, theme.PAD)
        self._feed_box.setSpacing(theme.SPACE)
        self._feed_box.addStretch()
        self.feed.setWidget(body)
        # While the first view loads, its messages would move. The cover hides them.
        cover = self.cover = plain_label("Loading chat...", "feedCover", wrap=True)
        cover.setParent(self)  # not the feed: Qt raises the scroll bar of the feed
        cover.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cover.hide()
        self.feed.placed.connect(lambda: cover.setGeometry(self.feed.geometry()))
        self.empty = plain_label("", "hint", wrap=True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        scroll = self.feed.verticalScrollBar()
        scroll.rangeChanged.connect(self._range_changed)
        scroll.valueChanged.connect(self._scrolled)
        scroll.actionTriggered.connect(lambda _action: self._end_hold())

        self.notices = Notices()
        self.blocked = plain_label("", "blocked", wrap=True)
        self.blocked.setContentsMargins(theme.PAD, theme.SPACE, theme.PAD, 0)
        self.blocked_area = ScrollText(self.blocked, theme.BLOCKED_MIN_HEIGHT)
        self.composer = Composer()
        self.composer.send.connect(self._send)
        self.composer.stop.connect(self._stop)
        self.composer.attach.connect(self._ask_files)
        self.composer.batch_chosen.connect(self.set_batch)
        self.composer.edit.files_pasted.connect(self.add_files)
        self.composer.edit.image_pasted.connect(lambda image: self.add_files([image]))
        self.composer.tray.remove_requested.connect(self._remove_file)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(bar)
        layout.addWidget(self.empty, 1)
        layout.addWidget(self.feed, 1)
        layout.addWidget(self.notices)
        layout.addWidget(self.blocked_area)
        layout.addWidget(self.composer)

        self.setAcceptDrops(True)
        self.drop_hint = plain_label("＋  Drop files to attach them to this chat", "dropHint",
                                     wrap=True)
        self.drop_hint.setParent(self)
        self.drop_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.drop_hint.hide()
        self.vision.toggled.connect(self._vision_toggled)
        self.provider.currentIndexChanged.connect(self._provider_changed)
        self.model.currentIndexChanged.connect(self._model_changed)
        self.effort.currentIndexChanged.connect(self._settings_changed)
        self.caching.toggled.connect(self._caching_changed)
        self.prompt.textChanged.connect(self._prompt_changed)
        self.prompt_button.toggled.connect(self.prompt.setVisible)
        self._fit()

    def _fit(self) -> None:
        """Set the fonts of the bars and the pixel sizes that belong to the font size."""
        self._bars_pt = theme.font_pt()
        set_font_sheet(self._bar_frame, self.empty, self.notices, self.blocked_area,
                       self.composer, self.drop_hint)
        self.cover.setFont(theme.small_font())
        # The text can need two lines. Without this, it takes the height from the bar.
        self.empty.setMinimumHeight(2 * theme.line_px())
        self.model.setMaximumWidth(theme.px(theme.MODEL_MAX_WIDTH))
        self.prompt.setMinimumHeight(theme.px(theme.PROMPT_MIN_HEIGHT))
        self.prompt.setMaximumHeight(theme.px(theme.PROMPT_HEIGHT))

    def apply_font(self) -> None:
        """Show the present font size. Call ``hold_place`` before the first change.

        The bars and the messages in view change now. The other messages change in short
        slices, so the window and the streams continue. A hidden tab changes its bars in a
        later step, and its messages when it shows.
        """
        if self.isVisible():
            tab, end = ChatTab._last_turn
            if tab != id(self) and time.perf_counter() - end < TURN_MS / 1000:
                # The other pane changed just now. Its layout comes first.
                QTimer.singleShot(TURN_MS, self, self._font_begin)
            else:
                self._font_start()
                self._end_turn()
        else:
            self._font_timer.start(FONT_START_MS)

    def font_pending(self) -> int:
        """Return the number of parts that do not show the present font size."""
        return len(self._stale()) + (self._bars_pt != theme.font_pt())

    def _font_bars(self) -> None:
        if self._bars_pt != theme.font_pt():
            self._fit()
            self.composer.apply_font()

    def _stale(self) -> list[MessageCard | _Note]:
        """Return the messages with an old font size. Those nearest to the view are first."""
        size = theme.font_pt()
        stale = [item for item in self._items if item.font_pt != size]
        if stale:
            stale.sort(key=self._distance)
        return stale

    def _distance(self, item: QWidget) -> int:
        """Return the number of pixels between a message and the view."""
        top = self.feed.verticalScrollBar().value()
        end = top + self.feed.viewport().height()
        return max(item.y() - end, top - item.y() - item.height(), 0)

    def _in_view(self, item: QWidget) -> bool:
        top = self.feed.verticalScrollBar().value()
        return item.y() < top + self.feed.viewport().height() and item.y() + item.height() > top

    def _font_begin(self) -> None:
        if self.isVisible() and not self._retired:
            self._font_start()
            self._end_turn()

    def _font_start(self) -> None:
        self._font_bars()
        for item in self._stale():
            if not self._in_view(item):
                break
            item.apply_font()
        self._font_timer.start(FONT_START_MS)

    def _font_step(self) -> None:
        """Change messages for a short time. Change one message or more in each step."""
        self._font_bars()
        if not self.isVisible():
            return  # showEvent starts the work again
        if self._wait_turn(self._font_timer):
            return
        stale = self._stale()
        deadline = time.perf_counter() + FONT_SLICE_S
        while stale:
            item = stale.pop(0)
            item.apply_font()
            self._thaw(item)
            self._lay_out()  # a new width makes the layout slow, so it counts in the slice
            if time.perf_counter() >= deadline:
                break
        self._lay_out(now=True)
        self._end_turn()
        if stale:
            self._font_timer.start(0)
            return
        if self._body.flowing:
            self._flow_timer.start(FLOW_MS)
        if self._holding:
            self._hold_timer.start()  # the layout of the last messages needs this time

    # --- new width

    def _wait_turn(self, timer: QTimer) -> bool:
        """Return True if the chat in the other pane did a slice just now. Try again later.

        Without this, the window gets no control between the slices of the two chats.
        """
        tab, end = ChatTab._last_turn
        if tab == id(self) or time.perf_counter() - end >= TURN_MS / 1000:
            return False
        timer.start(TURN_MS)
        return True

    def _end_turn(self) -> None:
        ChatTab._last_turn = id(self), time.perf_counter()

    def flow_pending(self) -> int:
        """Return the number of messages that do not have the present width."""
        return len(self._frozen)

    def _freeze(self) -> None:
        """Before a new width: the messages out of view keep their size for a short time.

        A layout of all messages of a long chat would stop the window. A message that a
        stream or a load can still change is never frozen.
        """
        if self._retired:
            return
        for card in self._cards:
            if (card not in self._frozen and card is not self._reply and card.is_rendered()
                    and not card.testAttribute(Qt.WidgetAttribute.WA_PendingResizeEvent)
                    and not self._in_view(card)):
                card.freeze()
                self._frozen.add(card)
        if self._frozen:
            self._body.flowing = True
            self._flow_timer.start(FLOW_MS)

    def _thaw(self, item: MessageCard | _Note) -> None:
        if item in self._frozen:
            self._frozen.discard(item)
            item.thaw()

    def _thaw_view(self) -> None:
        """The owner must not see a message with an old width."""
        for card in [c for c in self._frozen if self._in_view(c)]:
            self._thaw(card)

    def _flow_step(self) -> None:
        """Do the layout of messages for a short time. Those nearest to the view are first."""
        if not self.isVisible() or self._stale():
            return  # showEvent or the last font step starts the work again
        if self._wait_turn(self._flow_timer):
            return
        deadline = time.perf_counter() + FLOW_SLICE_S
        while self._frozen:
            self._thaw(min(self._frozen, key=self._distance))
            self._lay_out()
            if time.perf_counter() >= deadline:
                break
        self._end_turn()
        if self._frozen:
            self._flow_timer.start(LOAD_MS)
            return
        self._body.flowing = False
        self._body.updateGeometry()  # its minimum width counts again
        if not self._holding:
            self._place()

    # --- reading place

    def hold_place(self) -> None:
        """Keep the text that is at the top of the view until the new layout is complete."""
        if not self._holding and not self._follow:
            anchor = self._find_anchor(self.feed.verticalScrollBar().value(), live=True)
            # The old anchor of the same block is exact. Small errors must not collect.
            if self._anchor is None or (anchor is not None and anchor[0] is not self._anchor[0]):
                self._anchor = anchor
        self._holding = True
        self._hold_timer.stop()  # it starts when each message has the new size

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._holding or self.font_pending():
            self._font_start()
        if self._body.flowing:
            self._flow_timer.start(FLOW_MS)

    def _release(self) -> None:
        if not self.isVisible():
            return
        bar = self.feed.verticalScrollBar()
        if self._follow:
            bar.setValue(bar.maximum())
        else:
            self._place()
        self._holding = False

    def _end_hold(self) -> None:
        """The owner scrolls. The new place is correct."""
        self._hold_timer.stop()
        self._holding = False

    # --- settings

    def _fill_providers(self) -> None:
        self._filling = True
        for provider in dict.fromkeys([*(m.provider for m in self._registry.models), LOCAL]):
            name = PROVIDER_NAMES[provider]
            self.provider.addItem(name if provider in self._providers else f"{name} (not ready)", provider)
        self._filling = False

    def _fill_models(self) -> None:
        self.model.clear()
        if self.provider.currentData() == LOCAL:
            for ref, label in self._catalog.labels().items():
                self._add_local(label, ref)
            return
        for spec in self._registry.models:
            if spec.provider == self.provider.currentData():
                self.model.addItem(spec.label, spec.id)

    def _add_local(self, label: str, ref: LocalRef) -> None:
        self.model.addItem(label, ref.model)
        index = self.model.count() - 1
        self.model.setItemData(index, ref, REF_ROLE)
        self.model.setItemData(index, f"{label}\n{ref.url}" if ref.url else label,
                               Qt.ItemDataRole.ToolTipRole)

    def local_ref(self) -> LocalRef | None:
        """Return the URL and the id of the selected local model. No URL: the server is unknown."""
        return self.model.currentData(REF_ROLE) if self.provider.currentData() == LOCAL else None

    def _select_local(self, ref: LocalRef) -> None:
        """Select this exact model. One that is not in the list stays visible, but cannot send."""
        refs = [self.model.itemData(i, REF_ROLE) for i in range(self.model.count())]
        if ref not in refs:
            # The note is first: the box cuts the end of a long text.
            note = "Not available" if ref.url else "Select a server"
            self._add_local(f"{note}: {ref.model}", ref)
            refs.append(ref)
        self.model.setCurrentIndex(refs.index(ref))

    def untouched(self) -> bool:
        """Return True for a new chat with no text and no changed setting."""
        return not (self.conv_id or self.running or self._dirty or self.batch
                    or self.has_draft())

    def has_draft(self) -> bool:
        """Return True for unsent text or files."""
        return bool(self.composer.text().strip() or self.unsent.items)

    # --- files

    def adopt_files(self, unsent: UnsentFiles) -> None:
        """Show the files of a closed tab."""
        self.unsent.changed = None
        self.unsent = unsent
        unsent.changed = self._files_changed
        self._files_changed()

    def release_files(self) -> UnsentFiles | None:
        """Give the files to the window: the tab closes. None: there is nothing to keep."""
        self.unsent.changed = None
        return self.unsent if self.unsent.items or self.unsent.problems else None

    def _can_attach(self) -> bool:
        return not (self._loading or self._damaged or self._retired or self.sending)

    def add_files(self, sources: Sequence[Path | QImage]) -> None:
        if self._can_attach() and sources:
            self.unsent.add(sources)

    def _ask_files(self) -> None:
        self.add_files(attachments.ask_files(self))

    def _remove_file(self, item: Item) -> None:
        if not self.sending and item in self.unsent.items:
            self.unsent.remove(item)

    def _files_changed(self) -> None:
        self.composer.tray.show_items(self.unsent.items)
        self.composer.tray.set_locked(self.sending)
        self.composer.set_files(bool(self.unsent.items), self.unsent.waiting())
        while self.unsent.problems:
            self.notices.post(f"file-{next(self._problem_number)}",
                              f"Not attached. {self.unsent.problems.pop(0)}")

    def dragEnterEvent(self, event) -> None:
        if self._can_attach() and local_files(event.mimeData()):
            # Copy: with a move, Explorer would delete the file of the owner.
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
            self.drop_hint.setGeometry(self.rect())
            self.drop_hint.raise_()
            self.drop_hint.show()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def dragLeaveEvent(self, event) -> None:
        self.drop_hint.hide()

    def dropEvent(self, event) -> None:
        self.drop_hint.hide()
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        self.add_files(local_files(event.mimeData()))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.drop_hint.setGeometry(self.rect())

    def unreadable(self) -> bool:
        return self._damaged and not self.unsaved and not self.running

    def show_local_models(self) -> None:
        """Show the changed local list. The selection and the saved settings do not change."""
        if self.provider.currentData() == LOCAL and not self._loading:
            ref, effort = self.local_ref(), self.effort.currentData()
            self.model.hidePopup()  # a click on an open list must not select a moved model
            self._filling = True
            self._fill_models()
            if ref is not None:
                self._select_local(ref)
            else:  # the list was empty, so nothing was selected
                self.model.setCurrentIndex(-1)
            self._fill_efforts(effort)
            self._filling = False
        self._update()

    def _fill_efforts(self, effort: str | None = None) -> None:
        self.effort.clear()
        spec = self.spec()
        if spec is None:
            if effort:
                self.effort.addItem(effort, effort)
            return
        for value in spec.efforts:
            self.effort.addItem(value, value)
        index = self.effort.findData(effort)
        self.effort.setCurrentIndex(
            index if index >= 0 else self.effort.findData(spec.default_effort))

    def _select(self, provider: str, model: str, effort: str,
                ref: LocalRef | None = None) -> None:
        """Show saved settings. An unknown provider or model stays visible."""
        self._filling = True
        self._select_item(self.provider, provider)
        self._fill_models()
        if provider == LOCAL:
            # An old header has no URL. Do not take the first model with the same id.
            if ref is None or ref.model != model:
                ref = LocalRef("", model)
            self._select_local(ref)
        else:
            self._select_item(self.model, model)
        self._fill_efforts(effort)
        self._filling = False

    @staticmethod
    def _select_item(combo: QComboBox, value: str) -> None:
        if combo.findData(value) < 0:
            combo.addItem(f"{value} (unknown)", value)
        combo.setCurrentIndex(combo.findData(value))

    def spec(self) -> ModelSpec | None:
        if self.provider.currentData() == LOCAL:
            return self._catalog.specs().get(self.local_ref())
        try:
            return self._registry.get(self.provider.currentData(), self.model.currentData())
        except UnknownModelError:
            return None

    def _provider_changed(self) -> None:
        if not self._filling:
            self._filling = True
            self._fill_models()
            self._fill_efforts()
            self._filling = False
            self._check_batch()
            self._settings_changed()

    def _model_changed(self) -> None:
        if not self._filling:
            self._filling = True
            self._fill_efforts(self.effort.currentData())
            self._filling = False
            self._settings_changed()

    def _settings_changed(self) -> None:
        if not self._filling:
            self._dirty = True
            self._save_timer.start(0)
            self._update()

    def set_batch(self, on: bool) -> None:
        """Queue each message for a batch, or send it live."""
        self.batch = on and self._batches is not None
        self._update()

    def _check_batch(self) -> None:
        """Only a Claude model has a batch queue. A different provider goes back to live."""
        self.batch = self.batch and self.provider.currentData() == BATCH_PROVIDER

    def _caching_changed(self, on: bool) -> None:
        self.caching.setText("On" if on else "Off")
        self._settings_changed()

    def _vision_toggled(self, on: bool) -> None:
        ref = self.local_ref()
        if not self._filling and ref is not None:
            self.vision_requested.emit(ref, on)

    def show_vision(self) -> None:
        """Show the image support of the selected local model."""
        ref, spec = self.local_ref(), self.spec()
        self.vision_part.setVisible(ref is not None and bool(ref.url) and spec is not None)
        on = ref is not None and spec is not None and spec.vision
        filling, self._filling = self._filling, True
        self.vision.setChecked(on)
        self._filling = filling
        self.vision.setText("On" if on else "Off")
        self.vision.setEnabled(not (self._loading or self._damaged or self.sending
                                    or ref is None or self._catalog.fixed_vision(ref)))

    def _show_caching(self, on: bool) -> None:
        """Show a saved value. This is not a change by the owner."""
        self._filling = True
        self.caching.setChecked(on)
        self._filling = False

    def _prompt_changed(self) -> None:
        self.prompt_button.setText(
            "System prompt: set" if self.prompt.toPlainText().strip() else "System prompt")
        if not self._filling:
            self._dirty = True
            self._save_timer.start(SAVE_DELAY_MS)

    def settings(self) -> dict[str, str | bool]:
        ref = self.local_ref()
        return {
            "provider": self.provider.currentData() or "",
            "model": self.model.currentData() or "",
            "effort": self.effort.currentData() or "",
            "system_prompt": self.prompt.toPlainText(),
            "prompt_caching": self.caching.isChecked(),
            "server_url": ref.url if ref is not None else "",
        }

    def show_settings(self, values: dict[str, str | bool],
                      ref: LocalRef | None = None) -> None:
        """Show the settings of a chat that has no file."""
        self._select(values["provider"], values["model"], values["effort"], ref)
        self._show_caching(values["prompt_caching"])
        self.prompt.setPlainText(values["system_prompt"])
        self._check_batch()
        self._update()

    def save_settings(self) -> None:
        """Write the settings to the chat header. A chat with no file has nothing to write."""
        self._save_timer.stop()
        if self._retired or not self._dirty or not self.conv_id or self._damaged:
            return
        self._dirty = False
        conv, values = self.conv_id, self.settings()
        self._jobs.submit(lambda: self._store.update_settings(conv, **values), self._saved)

    def retire(self) -> None:
        """Save the settings now. The tab saves nothing after this."""
        self.save_settings()
        if self._batches is not None and not self._retired:
            self._batches.finished.disconnect(self._batch_finished)
        self._retired = True
        self._load_timer.stop()
        self._flow_timer.stop()
        self._adding = False
        self._older.clear()
        self._ready = None

    def _saved(self, _result: object, error: Exception | None) -> None:
        if error is None:
            self.save_error = ""
            self.notices.clear("settings")
            return
        self._dirty = True
        self.save_error = f"The chat settings are not saved. {failure_text(error)}"
        self.notices.post("settings", self.save_error)

    # --- load

    def load(self, conv_id: str) -> None:
        self.conv_id = conv_id
        self._loading = True
        self._update()
        self._jobs.submit(lambda: self._store.read(conv_id), self._loaded)

    def _loaded(self, conv: Conversation | None, error: Exception | None) -> None:
        self._loading = False
        if conv is None:
            self._damaged = True
            what = ("is damaged" if isinstance(error, DamagedConversationError)
                    else "cannot be read")
            self.notices.post("damaged", f"This chat {what}. Basictalk does not "
                                         f"change the file. {failure_text(error)}")
            self._update()
            self.load_ended.emit(self.conv_id, False)
            return
        header = conv.header
        self.title = header.title
        self._show_caching(header.prompt_caching)
        self._select(header.provider, header.model, header.effort,
                     LocalRef(header.server_url, header.model))
        self._filling = True
        self.prompt.setPlainText(header.system_prompt)
        self._filling = False
        self._check_batch()
        spec = self.spec()
        if spec is not None and header.effort not in spec.efforts:
            self.notices.post("effort", f"The saved effort '{header.effort}' is not valid for "
                              f"{spec.label}. Basictalk uses '{spec.default_effort}'.")
            self._settings_changed()
        for i, turn in enumerate(conv.turns):
            self._older.append(turn)
            if turn.role == "user" and (i + 1 == len(conv.turns)
                                        or conv.turns[i + 1].role == "user"):
                self._older.append(None)
        # The count is complete before the cards are: a send can start during the load.
        self._user_count = sum(turn.role == "user" for turn in conv.turns)
        if self._retired:
            self._older.clear()
        for _ in range(min(LOAD_FIRST, len(self._older))):
            self._add_older()
        self._update()
        if self._older:
            self._cover_end = time.perf_counter() + COVER_MS / 1000
            self.cover.setGeometry(self.feed.geometry())
            self.cover.raise_()
            self.cover.show()
        self._adding = bool(self._cards)
        if self._adding:
            self._load_timer.start(LOAD_MS)
        self.load_ended.emit(self.conv_id, True)

    def _add_older(self) -> None:
        """Put the newest message that is not in the feed above the messages of the feed."""
        turn = self._older.pop()
        item = self._no_reply() if turn is None else self._ready or self._saved_card(turn)
        self._ready = None
        if isinstance(item, MessageCard):
            self._cards.insert(0, item)
            if not item.is_rendered():
                self._rendering.append(item)
                for view in (item.view, item.thinking_view):
                    view.worked.connect(self._lay_out)
            item.apply_font()  # the size can be new since the card was made
        self._items.insert(0, item)
        self._feed_box.insertWidget(0, item)
        item.show()  # without this, Qt shows it in a later event

    @staticmethod
    def _saved_card(turn: Turn) -> MessageCard:
        if turn.role == "user":
            return MessageCard("user", turn.text, files=turn.files)
        card = MessageCard("assistant")
        card.append_thinking(turn.thinking or "")
        card.append_text(turn.text)
        card.finish("partial" if turn.partial else "complete", model=turn.model,
                    tokens_in=turn.input_tokens, tokens_out=turn.output_tokens,
                    cost=turn.cost, cache_read=turn.cache_read_tokens,
                    cache_write=turn.cache_write_tokens,
                    detail="" if turn.text or not turn.partial else "The reply has no text.")
        return card

    def _load_step(self) -> None:
        """Make a part of one message, or put it in the feed above the newer messages.

        A message renders before it is in the feed, so its height is final and the layout
        runs one time. A long message goes to the feed early and continues there.
        """
        self._rendering = [c for c in self._rendering if not c.is_rendered()]
        if not self.cover.isHidden() and self._view_ready():
            self.cover.hide()
        more = bool(self._older or self._rendering or not self.cover.isHidden())
        if self._older and len(self._rendering) < LOAD_OPEN:
            if self._older[-1] is None:
                self._add_older()
            else:
                end = time.perf_counter() + LOAD_SLICE_S
                if self._ready is None:
                    self._ready = self._saved_card(self._older[-1])
                    self._ready.hold()
                    self._slices = 0
                self._slices += 1
                # One card can take the full time. Each step does some work.
                left = self._ready.work(max(end - time.perf_counter(), LOAD_SLICE_S / 4))
                if not left or self._slices >= LOAD_SLICES:
                    self._ready.release()
                    self._add_older()
            self._lay_out()
        if more:  # also one step after the last message: its layout must end
            self._load_timer.start(LOAD_MS)
        else:
            self._adding = False
            self._order_focus()

    def _lay_out(self, now: bool = False) -> None:
        """Do the layout and correct the scroll place before the next paint.

        The size of a card goes up one level for each event. A paint between two of these
        events would show the text at a wrong place for a moment.
        """
        if self.isVisible() and (self._adding or self._body.flowing or now):
            QCoreApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
            self._keep_place()

    def _keep_place(self) -> None:
        """During the load or a new width, the text that the owner sees must not move."""
        if (self._adding or self._body.flowing) and not self._holding:
            self._place()
        if self._frozen:
            self._thaw_view()

    def _view_ready(self) -> bool:
        if not self._older and not self._rendering:
            return True
        if not self.isVisible():
            return False  # a hidden feed has no layout
        filled = self.feed.verticalScrollBar().maximum() > 0
        return filled and (not self._rendering or time.perf_counter() >= self._cover_end)

    def _order_focus(self) -> None:
        """Give the Tab key the sequence of the feed. Qt uses the sequence of creation."""
        before = None
        for card in self._cards:
            for widget in card.findChildren(QWidget):
                if widget.focusPolicy() & Qt.FocusPolicy.TabFocus:
                    if before is not None:
                        QWidget.setTabOrder(before, widget)
                    before = widget

    # --- feed

    def _add(self, widget: MessageCard | _Note) -> None:
        self._items.append(widget)
        self._feed_box.insertWidget(self._feed_box.count() - 1, widget)

    def _add_card(self, card: MessageCard) -> MessageCard:
        self._cards.append(card)
        self._add(card)
        return card

    def _add_user(self, text: str, files: Sequence[str] = ()) -> None:
        self._user_count += 1
        self._add_card(MessageCard("user", text, files=files))

    def _add_no_reply(self) -> None:
        self._add(self._no_reply())

    @staticmethod
    def _no_reply() -> _Note:
        return _Note(f"⚠  {NO_REPLY}", "noReply")

    def _range_changed(self, _low: int, high: int) -> None:
        if self._follow:
            self.feed.verticalScrollBar().setValue(high)
        else:
            self._place()
            self._place_timer.start()  # a block can move after its range is known

    def _place(self) -> None:
        """The width or the text changed. Show the same text at the top of the view."""
        if self._anchor is not None and not self._follow:
            self._placing = True
            self.feed.verticalScrollBar().setValue(self._anchor_value())
            self._placing = False

    def _scrolled(self, value: int) -> None:
        if self._frozen:
            self._thaw_view()
        if not self._placing and not self._holding:
            self._follow = value >= self.feed.verticalScrollBar().maximum() - theme.PAD
            self._anchor = None if self._follow else self._find_anchor(value)

    def _find_anchor(self, value: int,
                     live: bool = False) -> tuple[QWidget, int, int] | None:
        """Return the text block at the top of the view and the character in it."""
        body = self.feed.widget()
        fallback = None
        if value <= 0 and not self._adding:
            return None  # the top stays the top
        for card in self._cards:
            if card.y() + card.height() <= value:
                continue
            for block in self._blocks(card, live):
                top = block.mapTo(body, QPoint()).y()
                if value < top + block.height():  # in a gap, the next block is the anchor
                    cursor = block.cursorForPosition(QPoint(0, value - top))
                    return (block, cursor.position(),
                            value - top - block.cursorRect(cursor).top())
            fallback = fallback or (card, -1, value - card.y())
        return fallback

    @staticmethod
    def _blocks(card: MessageCard, live: bool) -> list[QTextBrowser]:
        """Return the shown text widgets. The live ones are only good for a short time."""
        blocks: list[QTextBrowser] = []
        for view, shown in ((card.thinking_view, not card.drawer.isHidden()),
                            (card.view, True)):
            if not shown:
                continue
            for block in view.blocks:
                blocks.append(block.view if isinstance(block, CodeBlock) else block)
            if live and not view.live.isHidden():
                blocks.append(view.live)
        return blocks

    def _anchor_value(self) -> int:
        widget, char, pixels = self._anchor
        if not widget.isVisibleTo(self.feed.widget()):  # for example, the drawer closed
            return self.feed.verticalScrollBar().value()
        top = widget.mapTo(self.feed.widget(), QPoint()).y()
        if char >= 0:
            cursor = QTextCursor(widget.document())
            cursor.setPosition(min(char, max(0, widget.document().characterCount() - 1)))
            top += widget.cursorRect(cursor).top()
        return top + pixels

    def _block_reason(self) -> str:
        if self._damaged:
            return "You cannot send in this chat. Select New chat to continue."
        spec = self.spec()
        if spec is None:
            return self._no_spec_reason()
        if spec.provider not in self._providers:
            return (f"Basictalk cannot send to {PROVIDER_NAMES[spec.provider]} yet. "
                    "Select a different provider to send.")
        return ""

    def _no_spec_reason(self) -> str:
        if self.provider.currentData() != LOCAL:
            return "This model is not in models.json. Select a different model."
        ref = self.local_ref()
        if ref is None:
            return "No local model is selected. Select one, or select Refresh Local Models."
        if not ref.url:
            return ("The chat file does not record the local server. Select the model again in "
                    "the Model list. If it is not there, select Refresh Local Models.")
        return (f"This local model is not available at {ref.url}. Select a different model, or "
                "start the server and select Refresh Local Models.")

    def _update(self) -> None:
        self.model.setToolTip(self.model.currentData(Qt.ItemDataRole.ToolTipRole)
                              or self.model.currentText() or "Model")
        reason = "" if self._loading else self._block_reason()
        self.blocked.setText(f"⚠  {reason}" if reason else "")
        self.blocked.setVisible(bool(reason))
        self.blocked_area.setVisible(bool(reason))
        self.blocked_area.fit()
        for widget in (self.provider, self.model, self.effort, self.prompt):
            widget.setEnabled(not (self.running or self.sending or self._loading
                                   or self._damaged))
        # A running reply has its own value, so the switch stays enabled.
        self.caching.setEnabled(not (self._loading or self._damaged or self.sending))
        self.show_vision()
        self.caching_part.setVisible(self.provider.currentData() == CACHING_PROVIDER)
        self.composer.set_mode(
            self._batches is not None and self.provider.currentData() == BATCH_PROVIDER,
            self.batch, bool(self._user_count or (self._loading and self.conv_id)))
        self.composer.set_state(ready=not reason and not self._loading, running=self.running,
                                sending=self.sending,
                                attach=not (self._loading or self._damaged))
        self.empty.setText("Loading chat..." if self._loading else
                           "This chat cannot be shown." if self._damaged else
                           "No messages. Type a message below to start.")
        self.empty.setVisible(not self._cards)
        self.feed.setVisible(bool(self._cards))

    def _set_running(self, on: bool) -> None:
        self.running = on
        self._update()
        self.running_changed.emit(on)

    # --- send

    def _send(self, text: str) -> None:
        spec = self.spec()
        items = tuple(self.unsent.items)
        if (self.running or self.sending or self._loading or self.unsent.waiting()
                or not (text.strip() or items) or spec is None or self._block_reason()):
            return
        self.notices.clear("send")
        if self.batch:
            self._queue(text, spec, items)
        elif items:
            self._send_files(text, spec, items)
        else:
            self._begin(text, spec, ())

    def _queue(self, text: str, spec: ModelSpec, items: tuple[Item, ...]) -> None:
        """Add the message to the batch queue. The text and the files stay until it is there."""
        self.queue_error = ""
        self._token = self._batches.enqueue(
            text, model=spec.id, effort=self.effort.currentData() or "",
            system_prompt=self.prompt.toPlainText(), prompt_caching=self.caching.isChecked(),
            paths=[item.path for item in items])
        if not self._token:
            self._not_queued("Basictalk closes.")
            return
        self._queued_items = items
        self.sending = True
        self._update()

    def _batch_finished(self, token: int, _op: str, _item: object, error: str) -> None:
        if not token or token != self._token:
            return
        items, self._queued_items, self._token = self._queued_items, (), 0
        self.sending = False
        if error:
            self._not_queued(error)
        else:
            self.composer.accepted()
            for item in items:  # the queue has its own copies
                self.unsent.remove(item)
            self.notices.post("send", "The message is in the batch queue.", "ok")
        self._update()

    def _not_queued(self, problem: str) -> None:
        self.queue_error = f"The message is not queued. {problem}"
        self.notices.post("send", self.queue_error)

    def _send_files(self, text: str, spec: ModelSpec, items: tuple[Item, ...]) -> None:
        """Check and move the files away from the UI thread. Then start the reply."""
        _key, problem = self._key(spec)
        if problem:
            self._refused(problem)
            return
        paths, conv, values = [i.path for i in items], self.conv_id, self.settings()
        title = self._new_title(text, items[0].name)
        self.sending = True
        self._update()
        self._desk.jobs.submit(
            lambda: self._desk.prepare(paths, spec, conv, title, values),
            lambda ready, error: self._files_ready(text, spec, items, title, ready, error))

    def _files_ready(self, text: str, spec: ModelSpec, items: tuple[Item, ...], title: str,
                     ready: Ready | None, error: Exception | None) -> None:
        self.sending = False
        if ready is None:
            self._refused(failure_text(error))
            return
        self.unsent.placed(items, ready)
        if not self.conv_id:
            self._made(ready.conv_id, title)
        self._begin(text, spec, items)

    @staticmethod
    def _new_title(text: str, name: str = "") -> str:
        return (clean_title(text) or clean_title(name))[:TITLE_CHARS]

    def _made(self, conv_id: str, title: str) -> None:
        self.conv_id, self.title = conv_id, title
        self._dirty = False
        self.created.emit(conv_id)

    def _begin(self, text: str, spec: ModelSpec, items: tuple[Item, ...]) -> None:
        names = tuple(item.path.name for item in items)
        problem = self._start(text, spec, names)
        if problem:
            self._refused(problem)
            return
        self.composer.accepted()
        self.unsent.sent(items)
        self.cover.hide()
        self._follow = True
        self._add_user(text, names)
        self._reply = self._add_card(MessageCard("assistant"))
        self._set_running(True)

    def _key(self, spec: ModelSpec) -> tuple[str, str]:
        """Return the key and an error text. One of them, or both, are empty."""
        if spec.provider == LOCAL:  # a cloud key must never reach a local request
            return "", ""
        try:
            key = self._secrets.get_key(spec.provider)
        except SecretsError as exc:
            return "", f"The API key cannot be read. {exc}"
        return key or "", "" if key else (
            f"No {PROVIDER_NAMES[spec.provider]} API key. Open Settings to add one.")

    def _start(self, text: str, spec: ModelSpec, files: tuple[str, ...]) -> str:
        """Start the reply. Return an error text, or an empty string."""
        key, problem = self._key(spec)
        if problem:
            return problem
        try:
            if not self.conv_id:
                title = self._new_title(text)
                self._made(self._store.create(title=title, **self.settings()).id, title)
            self._manager.start_stream(StreamRequest(
                conv_id=self.conv_id, user_text=text, spec=spec,
                effort=self.effort.currentData(), api_key=key, files=files,
                system_prompt=self.prompt.toPlainText(),
                prompt_caching=(spec.provider == CACHING_PROVIDER
                                and self.caching.isChecked()),
                registry=self._catalog.registry()))
        except Exception as exc:  # each refusal must show, and the text must stay
            problem = failure_text(exc)
            return problem.replace(key, "[key removed]") if key else problem
        return ""

    def _refused(self, problem: str) -> None:
        """Keep the text. Show the user turn when it reached the file."""
        note = ""
        if self.conv_id:
            try:
                turns = self._store.read(self.conv_id).turns
                missing = [t for t in turns if t.role == "user"][self._user_count:]
                for turn in missing:
                    self._add_user(turn.text, turn.files)
                    self._add_no_reply()
                if missing:
                    note = " The chat file has the message. If you send it again, it is there twice."
            except DamagedConversationError:
                self._damaged = True
                note = " The chat file is damaged."
            except (StorageError, OSError):
                note = " Basictalk cannot read the chat file."
        self.notices.post("send", f"Not sent. {problem}{note}")
        self._update()

    def stop(self) -> None:
        """Stop the reply of this chat. The text that arrived is saved."""
        self.composer.request_stop()

    def _stop(self) -> None:
        self._manager.cancel(self.conv_id)

    # --- stream signals

    def _mine(self, conv_id: str) -> bool:
        return conv_id == self.conv_id and self._reply is not None

    def _on_thinking(self, conv_id: str, text: str) -> None:
        if self._mine(conv_id):
            self._reply.append_thinking(text)

    def _on_text(self, conv_id: str, text: str) -> None:
        if self._mine(conv_id):
            self._reply.append_text(text)

    def _on_finished(self, conv_id: str, result: StreamResult) -> None:
        if not self._mine(conv_id):
            return
        state, detail = "complete", ""
        if result.error_kind == ERROR_CANCELLED:
            state, detail = "partial", "You stopped this reply."
        elif result.error_kind:
            state, detail = "error", error_text(result.error_kind, result.error)
        elif result.partial:
            state = "partial"
        elif result.stop_reason in ("max_tokens", "refusal"):
            state = result.stop_reason
        self._reply.finish(state, model=result.replied_model,
                           tokens_in=result.usage.prompt_tokens, tokens_out=result.usage.output,
                           cost=result.cost_usd, detail=detail,
                           cache_read=result.usage.cache_read,
                           cache_write=sum(result.usage.cache_write.values()))
        self._end()

    def _on_failed(self, conv_id: str, kind: str, message: str) -> None:
        if not self._mine(conv_id):
            return
        if kind == ERROR_CANCELLED:
            self._reply.finish("partial", detail="You stopped this reply.")
        else:
            self._reply.finish("error", detail=error_text(kind, message))
        if not self._reply.source_text() and not self._reply.thinking_text():
            self._add_no_reply()
        self._end()

    def _on_save_failed(self, conv_id: str, stage: str, message: str) -> None:
        if conv_id == self.conv_id:
            if stage != STAGE_LEDGER:
                self.unsaved = True
            what = ("The usage file does not have this reply. The meter does not count it."
                    if stage == STAGE_LEDGER else
                    "The chat file does not have this reply. Copy it before you close Basictalk.")
            self.notices.post(f"save-{stage}", f"{what} {message}")

    def _end(self) -> None:
        self._reply = None
        self._set_running(False)
        self.reply_ended.emit()
