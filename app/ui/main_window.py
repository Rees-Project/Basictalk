"""The main window: top bar, sidebar area, chat tabs, Split View, usage meter and safe close."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QMainWindow, QMenu,
                               QProgressBar, QPushButton, QSizePolicy, QSplitter, QVBoxLayout,
                               QWidget)

from app.core.batches import POLL_SECONDS
from app.core.ledger import Ledger, SpendSummary
from app.core.providers import SUPPORTED_PROVIDERS, stream_chat
from app.core.providers.local_models import DiscoveryResult, discover_local_models
from app.core.registry import LocalEndpoint, Registry
from app.core.secrets_store import SecretsStore
from app.core.settings import FONT_SIZE_DEFAULT, SettingsStore
from app.core.storage import (ConversationNotFoundError, ConversationStore,
                              check_conversation_id)
from app.core.workers import StreamFn, WorkerManager
from app.ui import panes as panes_ui
from app.ui import sidebar as sidebar_ui
from app.ui import theme
from app.ui.attachments import FileDesk, UnsentFiles
from app.ui.bars import WrapBar, apply_app_font, set_font_sheet
from app.ui.batches import BatchController
from app.ui.batch_watch import BatchWatch, Ended, ended_text
from app.ui.batches_tab import TITLE as BATCHES, BatchesTab
from app.ui.chat_tab import PROVIDER_NAMES, ChatTab, failure_text
from app.ui.jobs import Jobs
from app.ui.local_models import (DiscoverFn, LocalCatalog, LocalRef, LocalRefresh,
                                 result_text)
from app.ui.notices import Notices, plain_label, set_level
from app.ui.panes import Pane
from app.ui.settings_dialog import SettingsDialog
from app.ui.sidebar import ChatList, Sidebar, scan_chats

APP_NAME = "Basictalk"
LEDGER_NAME = "usage_ledger.csv"
CREDIT_USD = Decimal("100")
WARN_USD = Decimal("90")
CLOSE_WAIT_MS = 200      # the UI thread waits this long in each close step
CLOSE_RETRY_MS = 300
NEW_TITLE = "New chat"
SPLIT = "Split View"
REFRESH = "Refresh Local Models"
REFRESH_TIP = "Ask each local server in Settings for its models."
SENDING = "Basictalk checks the files of a message. Try again."
QUEUING = "Basictalk adds a message to the batch queue. Try again."
DELETING = "Basictalk deletes this chat."


def read_usage(ledger: Ledger) -> dict[str, SpendSummary]:
    return {provider: ledger.total_spend(provider) for provider in PROVIDER_NAMES}


class Meter(QWidget):
    """Anthropic spend. The tooltip shows the other providers and the unknown rows."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.label = plain_label(self._amount("-"))
        self.state = plain_label("", "meterState")
        self.bar = QProgressBar()
        self.bar.setObjectName("meterBar")
        self.bar.setAccessibleName("Anthropic credit spent")
        self.bar.setRange(0, 10000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(10)
        self.bar.setMinimumWidth(theme.METER_MIN_WIDTH)  # the bar shrinks in a narrow window
        self.bar.setMaximumWidth(theme.METER_WIDTH)
        box = QHBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(theme.SPACE)
        box.addWidget(self.label)
        box.addWidget(self.state)
        box.addWidget(self.bar)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)

    @staticmethod
    def _amount(value: str) -> str:
        return f"Anthropic Credit: ${value} / ${CREDIT_USD:.2f}"

    def show_usage(self, usage: dict[str, SpendSummary]) -> None:
        claude = usage["anthropic"]
        unknown = sum(s.blank_cost_rows for s in usage.values())
        self.label.setText(self._amount(f"{claude.total:.2f}"))
        self.bar.setValue(int(min(claude.total / CREDIT_USD, Decimal(1)) * 10000))
        incomplete = bool(claude.blank_cost_rows or claude.skipped_rows)
        near = claude.total >= WARN_USD
        text = "spent, over limit" if claude.total > CREDIT_USD else "spent"
        if incomplete:
            text += ", incomplete"
        self.state.setText(f"⚠ {text}" if near or incomplete else text)
        set_level(self.state, "warning" if near or incomplete else "ok")
        set_level(self.bar, "warning" if near else "ok")
        lines = ["The first amount is the money spent on Anthropic."]
        lines += [f"{PROVIDER_NAMES[p]}: ${usage[p].total:.2f} spent"
                  for p in ("openai", "google")]
        lines.append("Local: $0")
        lines.append(f"Rows with unknown cost, not counted: {unknown} "
                     f"(Anthropic: {claude.blank_cost_rows})")
        if claude.skipped_rows:  # the ledger gives the same count for each provider
            lines.append(f"Damaged rows, not counted: {claude.skipped_rows}")
        self.setToolTip("\n".join(lines))

    def show_error(self, message: str) -> None:
        self.label.setText(self._amount("?"))
        self.bar.setValue(0)
        self.state.setText("⚠ not available")
        set_level(self.state, "warning")
        self.setToolTip("The usage file cannot be read.")


@dataclass(frozen=True)
class Draft:
    """Unsent text. For a chat with no file, the settings are here too."""

    text: str
    settings: dict[str, str | bool] | None = None
    local: LocalRef | None = None  # the selected local model
    unsent: UnsentFiles | None = None
    batch: bool = False  # the message is for the batch queue


class _Shell(QWidget):
    """A fixed minimum would replace the minimum of the content, so this uses the larger one."""

    def minimumSizeHint(self) -> QSize:
        size = super().minimumSizeHint()
        return QSize(max(size.width(), theme.window_min_width()), size.height())


class MainWindow(QMainWindow):
    closed = Signal()
    batches_ended = Signal(str)  # the text of a notification, with no chat text
    batches_shown = Signal()     # the owner sees the state of the batches

    def __init__(self, registry: Registry, data_dir: Path | str,
                 secrets: SecretsStore | None = None, stream_fn: StreamFn = stream_chat,
                 close_wait_ms: int = CLOSE_WAIT_MS, close_retry_ms: int = CLOSE_RETRY_MS,
                 providers: frozenset[str] = SUPPORTED_PROVIDERS,
                 discover: DiscoverFn = discover_local_models,
                 batch_client: Callable[[], Any] | None = None,
                 batch_poll_ms: int = POLL_SECONDS * 1000) -> None:
        super().__init__()
        self._registry = registry
        self._data_dir = Path(data_dir)
        self.store = ConversationStore(self._data_dir)
        self.ledger = Ledger(self._data_dir / LEDGER_NAME)
        self.secrets = secrets if secrets is not None else SecretsStore(self._data_dir)
        self.settings = SettingsStore(self._data_dir)
        self.manager = WorkerManager(self.store, self.ledger, stream_fn, parent=self)
        self.jobs = Jobs(self)
        self.files_jobs = Jobs(self)  # a large image must not delay a save
        self.desk = FileDesk(self.store, self.files_jobs)
        self.batches = BatchController(self._data_dir, self.store, self.ledger, registry,
                                       self.secrets, batch_client, batch_poll_ms, self)
        self.batches.changed.connect(self._batches_changed)
        self.batches.chats_changed.connect(self._batch_chats)
        self.watch = BatchWatch(self.batches, self)
        self.watch.ended.connect(self._batches_done)
        self.can_hide: Callable[[], bool] | None = None  # the tray sets it
        self.exiting = False       # the owner selected Exit: do not hide the window
        self._done_batches: tuple[Ended, ...] = ()  # in the message of the window
        self._show_batches = False  # when the chats are read
        self._providers = providers
        self.catalog = LocalCatalog(registry)
        self.refresh = LocalRefresh(discover, self)
        self.refresh.finished.connect(self._refreshed)
        self._asked: frozenset[str] = frozenset()  # the server URLs of the running refresh
        self._settings_ready = False
        self._close_wait_ms = close_wait_ms
        self._close_retry = QTimer(self)
        self._close_retry.setSingleShot(True)
        self._close_retry.setInterval(close_retry_ms)
        self._close_retry.timeout.connect(self.close)
        self._width_timer = QTimer(self)  # after a new font size, the sidebar gets its width
        self._width_timer.setSingleShot(True)
        self._width_timer.setInterval(0)
        self._width_timer.timeout.connect(lambda: self.sidebar.fit_width())
        self._closing = False       # a close waits for a reply or for a file task
        self._save_problem = ""     # failed reply saves since the close began
        self._shown_problem = ""
        self._ended = False
        self._tabs: list[ChatTab] = []        # each open tab, in the order of the tab bar
        self._recent: list[ChatTab] = []      # the shown tabs, the last used tab first
        self._stopping: set[ChatTab] = set()  # these tabs close when their reply ends
        self._retired_error = ""  # a settings save that failed in a closed tab
        self._active = 0          # the side of the active chat: 0 left, 1 right
        self._moving = False      # the code, not the owner, moves the tabs and the focus
        self._drafts: dict[str, Draft] = {}   # the unsent text of closed tabs, by conv_id
        self._new_drafts: list[Draft] = []    # the closed new chats, the last one at the end
        self._deleting: dict[str, str] = {}   # conv_id: the error of its last settings save
        self._starting = False
        self._listing = False
        self._list_again = False
        self.setObjectName("mainWindow")
        self.setWindowTitle(APP_NAME)
        apply_app_font()
        self.setStyleSheet(theme.app_qss())
        self.resize(1100, 760)
        self._build()
        self.manager.active_changed.connect(self._active_changed)
        self.manager.save_failed.connect(self._save_failed)
        self._add_tab("")
        self._load_settings()
        self.refresh_meter()
        self.files_jobs.submit(self.desk.clean, lambda *_: None, quiet=True)
        self.batches.start()
        self._opening(True)
        self.jobs.submit(self._scan, self._found_chats)

    def _build(self) -> None:
        shell = _Shell()
        shell.setObjectName("shell")
        self.badge = plain_label("", "badge")
        self.meter = Meter()
        self.new_button = QPushButton("New chat")
        self.new_button.clicked.connect(lambda: self.new_chat())
        self.split_button = QPushButton(f"{SPLIT}: off")
        self.split_button.setCheckable(True)
        self.split_button.setToolTip("Show a second chat beside the active chat. "
                                     "F6 goes to the other side.")
        self.split_button.toggled.connect(self._split_toggled)
        self.batches_button = QPushButton(BATCHES)
        self.batches_button.setToolTip("Queue and send requests as Anthropic batches (Ctrl+B)")
        self.batches_button.clicked.connect(lambda: self.open_batches())
        self.settings_button = QPushButton("Settings")
        self.settings_button.setEnabled(False)  # until the settings are read
        self.settings_button.clicked.connect(lambda: self.open_settings())
        self.refresh_button = QPushButton(REFRESH)
        self.refresh_button.setToolTip(REFRESH_TIP)
        self.refresh_button.setEnabled(False)  # until the settings are read
        self.refresh_button.clicked.connect(lambda: self.refresh_local())
        self.top_bar = WrapBar([self.new_button, self.badge, self.meter, self.split_button,
                                self.batches_button, self.refresh_button,
                                self.settings_button], stretch=2)
        self.top_bar.setObjectName("topBar")
        self.top_bar.layout().setContentsMargins(theme.PAD, theme.SPACE, theme.PAD, theme.SPACE)
        self.notices = Notices()
        self.sidebar = Sidebar()
        self.sidebar.open_requested.connect(lambda conv: self.open_chat(conv))
        self.sidebar.rename_requested.connect(lambda conv: self.rename_chat(conv))
        self.sidebar.show_requested.connect(lambda conv: self.show_file(conv))
        self.sidebar.delete_requested.connect(lambda conv: self.delete_chat(conv))
        self.panes = (Pane("Left chats"), Pane("Right chats"))
        self.split = QSplitter(Qt.Orientation.Horizontal)
        for side, pane in enumerate(self.panes):
            pane.clicked.connect(lambda s=side: self._clicked(s))
            pane.currentChanged.connect(lambda _i, s=side: self._current_changed(s))
            pane.close_requested.connect(self.close_tab)
            pane.menu_requested.connect(self._tab_menu)
            self.split.addWidget(pane)
        self.panes[1].hide()
        self.split.setChildrenCollapsible(False)
        area = QWidget()
        right = QVBoxLayout(area)
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(0)
        right.addWidget(self.notices)
        right.addWidget(self.split, 1)
        self.body = QSplitter(Qt.Orientation.Horizontal)
        self.body.addWidget(self.sidebar)
        self.body.addWidget(area)
        self.body.setStretchFactor(1, 1)  # a window resize does not change the sidebar
        self.body.setChildrenCollapsible(False)
        self.body.setSizes([theme.SIDEBAR_WIDTH, self.width() - theme.SIDEBAR_WIDTH])
        box = QVBoxLayout(shell)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        box.addWidget(self.top_bar)
        box.addWidget(self.body, 1)
        self.setCentralWidget(shell)
        set_font_sheet(self.top_bar, self.notices)
        close = QShortcut(QKeySequence("Ctrl+W"), self, lambda: self.close_tab(self.tab))
        close.setAutoRepeat(False)  # a held key must not close each tab
        QShortcut(QKeySequence("Ctrl+B"), self, self.open_batches)
        QShortcut(QKeySequence("F6"), self, self._other_side)
        QApplication.instance().focusChanged.connect(self._focus_changed)

    # --- chats

    def _opening(self, on: bool) -> None:
        self._starting = on
        self.split.setEnabled(not on)
        self.split_button.setEnabled(not on)
        self.new_button.setEnabled(not on)
        self.batches_button.setEnabled(not on)

    def _path(self, conv_id: str) -> Path:
        return self._data_dir / "conversations" / f"{check_conversation_id(conv_id)}.txt"

    def _scan(self) -> ChatList:
        return scan_chats(self.store, self._data_dir / "conversations")

    def _found_chats(self, found: ChatList | None, error: Exception | None) -> None:
        self._opening(False)
        if found is None:
            self.notices.post("chats", f"The chats cannot be read. {failure_text(error)}")
            self.sidebar.show_error(failure_text(error))
            self._shown_at_start()
            return
        self.sidebar.show_chats(found)
        bad = found.damaged
        if bad:
            names = ", ".join(bad[:5]) + (", ..." if len(bad) > 5 else "")
            self.notices.post("chats", f"Damaged chat files: {len(bad)}. Basictalk does not "
                                       f"change them. {names}")
        latest = max(found.headers, key=lambda h: h.updated_at, default=None)
        if latest is not None:
            self.tab.load(latest.id)
            self.sidebar.set_open(latest.id)
        self.tab.composer.edit.setFocus()
        self._shown_at_start()

    def refresh_chats(self) -> None:
        """Read the list again. Requests during a read cause one more read."""
        if self._ended:
            return
        if self._listing:
            self._list_again = True
            return
        self._listing = True
        self.jobs.submit(self._scan, self._listed, quiet=True)

    def _listed(self, found: ChatList | None, error: Exception | None) -> None:
        self._listing = False
        if self._list_again:  # this result can be old
            self._list_again = False
            self.refresh_chats()
        elif found is None:
            self.sidebar.show_error(failure_text(error))
        else:
            self.sidebar.show_chats(found)
            self._show_titles()

    # --- tabs

    @property
    def tab(self) -> ChatTab:
        """The active chat: the current tab of the active side."""
        return self.panes[self._active].currentWidget()

    @property
    def is_split(self) -> bool:
        return not self.panes[1].isHidden()

    def _find(self, conv_id: str) -> ChatTab | None:
        return next((t for t in self._tabs if conv_id and t.conv_id == conv_id), None)

    def _side(self, tab: ChatTab) -> int:
        return int(self.panes[1].indexOf(tab) >= 0)

    @staticmethod
    def _sending_text(tab: ChatTab) -> str:
        return QUEUING if tab.batch else SENDING

    def _busy_problem(self) -> str:
        """Return the reason that no tab can open or close now, or an empty string."""
        if self._closing or self._ended:
            return "Basictalk closes."
        return "Basictalk reads the chats." if self._starting else ""

    def open_chat(self, conv_id: str) -> bool:
        """Focus the tab of a chat. If it has no tab, open one on the active side."""
        tab = self._find(conv_id)
        damaged = tab is not None and tab.unreadable() and not self._busy_problem()
        if tab is not None and not damaged:
            self._activate(tab)
            return True
        problem = self._busy_problem()
        if not problem and conv_id in self._deleting:
            problem = DELETING
        if problem:
            self.notices.post("list", f"The chat is not opened. {problem}")
            self.sidebar.select_open()
            return False
        side = self._active if tab is None else self._side(tab)
        if damaged:  # the owner can have corrected the file: read it again
            self._remove(tab)
            side = side if self.is_split else 0
        blank = self.panes[side].currentWidget()
        self._add_tab(conv_id, side)
        if blank.untouched():
            self._remove(blank)
        return True

    def new_chat(self) -> None:
        """Open a tab. Closed unsent text comes back first. An untouched tab is used again."""
        if self._busy_problem():
            return
        blank = next((t for t in self._tabs if t.untouched()), None)
        if blank is None or self._new_drafts:
            self._add_tab("")
        else:
            self._activate(blank)

    def _make_tab(self) -> ChatTab:
        tab = ChatTab(self._registry, self.store, self.secrets, self.manager, self.jobs,
                      providers=self._providers, catalog=self.catalog, desk=self.desk,
                      batches=self.batches)
        tab.vision_requested.connect(self._set_vision)
        tab.reply_ended.connect(lambda: self._reply_ended(tab))
        tab.running_changed.connect(self._running_changed)
        tab.created.connect(lambda conv: self._chat_created(tab, conv))
        tab.load_ended.connect(self._load_ended)
        return tab

    def _add_tab(self, conv_id: str, side: int | None = None) -> None:
        tab = self._make_tab()
        draft = (self._drafts.pop(conv_id, None) if conv_id else
                 self._new_drafts.pop() if self._new_drafts else None)
        if conv_id:
            tab.load(conv_id)
        if draft is not None:
            if draft.settings is not None:
                tab.show_settings(draft.settings, draft.local)
            tab.composer.edit.setPlainText(draft.text)
            tab.set_batch(draft.batch)
            if draft.unsent is not None:
                tab.adopt_files(draft.unsent)
        self._place_tab(tab, side)

    def _place_tab(self, tab: ChatTab | BatchesTab, side: int | None = None) -> None:
        self._moving = True
        self._tabs.append(tab)
        self.panes[self._active if side is None else side].addTab(tab, NEW_TITLE)
        self._moving = False
        self._activate(tab)

    @staticmethod
    def _focus(tab: ChatTab | BatchesTab) -> None:
        if isinstance(tab, BatchesTab):
            tab.focus_main()
        else:
            tab.composer.edit.setFocus()

    def _activate(self, tab: ChatTab, focus: bool = True) -> None:
        self._moving = True
        self._active = self._side(tab)
        self.panes[self._active].setCurrentWidget(tab)
        if focus:
            self._focus(tab)
        self._moving = False
        self._show_active()

    def _show_active(self) -> None:
        tab = self.tab
        if tab in self._recent:
            self._recent.remove(tab)
        if self._recent:
            self._recent[0].save_settings()  # the owner leaves this chat
        self._recent.insert(0, tab)
        for side, pane in enumerate(self.panes):
            pane.show_active(self.is_split, side == self._active)
        self._show_titles()
        self._show_drafts()
        self.sidebar.set_open(tab.conv_id)

    def _clicked(self, side: int) -> None:
        """The owner clicked a tab. The keyboard goes to the same side."""
        if self._ended or not self.is_split or side == self._active:
            return
        self._activate(self.panes[side].currentWidget())

    def _current_changed(self, side: int) -> None:
        if not self._moving and side == self._active and self.tab in self._tabs:
            self._show_active()

    def _other_side(self) -> None:
        if self.is_split and not self._ended:
            self._activate(self.panes[1 - self._active].currentWidget())

    def _focus_changed(self, old: QWidget | None, new: QWidget | None) -> None:
        if self._ended or self._moving or new is None or not self.is_split:
            return
        side = next((i for i, p in enumerate(self.panes) if p.isAncestorOf(new)), self._active)
        if side == self._active:
            return
        if old is not None and not (old.isEnabled() and old.isVisibleTo(self)):
            # Qt moved the focus because a widget went off. The owner did not change the side.
            self._focus(self.tab)
            return
        self._active = side
        self._show_active()

    def _title(self, tab: ChatTab) -> str:
        if isinstance(tab, BatchesTab):
            return BATCHES
        if not tab.conv_id:
            return NEW_TITLE
        shown = self.sidebar.title(tab.conv_id)  # the ID, when the list does not have the chat
        return shown if shown != tab.conv_id else tab.title or sidebar_ui.NO_TITLE

    def _show_titles(self) -> None:
        for tab in self._tabs:
            self.panes[self._side(tab)].show_title(tab, self._title(tab))

    def close_tab(self, tab: ChatTab) -> None:
        """Close a tab. A running reply needs a confirmation, and ends before the tab closes."""
        if tab not in self._tabs or tab in self._stopping or self._busy_problem():
            return
        if tab.sending:
            self.notices.post("list", f"The tab is not closed. {self._sending_text(tab)}")
            return
        if tab.running or tab.unsaved:
            unsaved = tab.unsaved
            if not panes_ui.confirm_close(self, self._title(tab), tab.running):
                return
            # The dialog runs the event loop, so the chat can have a new state now.
            if tab not in self._tabs or tab.sending or self._busy_problem():
                return
            if tab.running:
                self._stopping.add(tab)
                tab.stop()
                return
            if tab.unsaved and not unsaved:
                return  # the save failed during the dialog: the owner must see it
        self._remove(tab)

    def _remove(self, tab: ChatTab) -> None:
        """Remove a tab that has no running reply. Its unsent text stays in memory."""
        active, side = self.tab, self._side(tab)
        # A reply that ends in the background must not take the keyboard from a list or a dialog.
        focus = QApplication.focusWidget()
        keep = focus is not None and (focus.window() is not self
                                      or self.sidebar.isAncestorOf(focus)
                                      or (active is not tab and active.isAncestorOf(focus)))
        self._keep_draft(tab)
        tab.retire()
        self._moving = True
        self._tabs.remove(tab)
        if tab in self._recent:
            self._recent.remove(tab)
        self.panes[side].removeTab(self.panes[side].indexOf(tab))
        tab.setParent(self)
        tab.hide()
        # The tasks run in order, so the tab stays until its last save has ended.
        self.jobs.submit(lambda: None, lambda *_: self._drop(tab))
        self._moving = False
        if not self._tabs:
            draft = self._new_drafts
            self._new_drafts = []  # a closed tab must not come back at once
            self._add_tab("", 0)
            self._new_drafts = draft
            self._show_drafts()
            return
        if self.is_split and not self.panes[side].count():
            self._merge()
            side = 0
        # The last used tab of the same side comes next.
        pane = self.panes[side]
        shown = next((t for t in self._recent + pane.tabs() if pane.indexOf(t) >= 0), None)
        if active is not tab:
            if self._side(active) != side and pane.currentWidget() is not shown:
                self._moving = True
                pane.setCurrentWidget(shown)
                self._moving = False
            shown = active
        self._activate(shown, not keep)

    def _keep_draft(self, tab: ChatTab) -> None:
        if isinstance(tab, BatchesTab):
            return
        text, unsent = tab.composer.text(), tab.release_files()
        if tab.conv_id:
            if text.strip() or unsent:
                self._drafts[tab.conv_id] = Draft(text, unsent=unsent, batch=tab.batch)
        elif text.strip() or unsent or tab.prompt.toPlainText().strip():
            self._new_drafts.append(Draft(text, tab.settings(), tab.local_ref(), unsent,
                                          tab.batch))

    def _show_drafts(self) -> None:
        waiting = {t.conv_id for t in self._tabs
                   if t.conv_id and t is not self.tab and t.has_draft()}
        self.sidebar.set_drafts(frozenset(waiting | self._drafts.keys()))
        self.new_button.setText("✎  New chat (unsent)" if self._new_drafts else NEW_TITLE)

    def _drop(self, tab: ChatTab) -> None:
        if tab.conv_id in self._deleting:  # a deleted chat needs no save error
            self._deleting[tab.conv_id] = tab.save_error
        elif tab.save_error:
            self._retired_error = f"{self._title(tab)}: {tab.save_error}"
            self.notices.post("chats", self._retired_error)
        tab.deleteLater()

    def _running_changed(self, running: bool) -> None:
        self._show_titles()
        if running:
            self.refresh_chats()
        else:
            self.notices.clear("list")

    def _chat_created(self, tab: ChatTab, conv_id: str) -> None:
        if tab is self.tab:
            self.sidebar.set_open(conv_id)
        self._show_titles()
        self.refresh_chats()

    def _load_ended(self, conv_id: str, good: bool) -> None:
        self.sidebar.set_broken(conv_id, not good)
        self._show_titles()

    def _reply_ended(self, tab: ChatTab) -> None:
        self.refresh_meter()
        self.refresh_chats()
        if tab not in self._stopping:
            return
        self._stopping.discard(tab)
        if self._closing or tab not in self._tabs:
            return
        if tab.unsaved:
            self.notices.post("close-tab", f"The tab \"{self._title(tab)}\" stays open. Its reply "
                                           "is not in the chat file. Copy the reply.")
            return
        lost = tab.notices.text("save-ledger")
        if lost:
            self.notices.post("close-tab", f"{self._title(tab)}: {lost}")
        self._remove(tab)

    # --- batches

    def open_batches(self) -> None:
        """Show the Batches tab. There is one for the window."""
        if self._busy_problem():
            return
        self.notices.clear("batch-end")
        self.batches_shown.emit()
        tab = next((t for t in self._tabs if isinstance(t, BatchesTab)), None)
        if tab is not None:
            self._activate(tab)
            return
        tab = BatchesTab(self.batches, self._registry)
        tab.open_requested.connect(lambda conv: self.open_chat(conv))
        self._place_tab(tab)

    def _batches_changed(self) -> None:
        if self._ended:
            return
        unknown = bool(self.batches.snapshot.groups)
        text = f"⚠ {BATCHES}" if unknown else BATCHES
        if self.batches_button.text() != text:
            self.batches_button.setText(text)
            self.batches_button.setAccessibleName(
                f"{BATCHES}, a submit has no known result" if unknown else BATCHES)

    def show_batches(self) -> None:
        """Show the Batches tab now, or when the chats are read."""
        if self._starting:
            self._show_batches = True
        else:
            self.open_batches()

    def _shown_at_start(self) -> None:
        if self._show_batches:
            self._show_batches = False
            self.open_batches()

    def _batches_done(self, ended: tuple[Ended, ...]) -> None:
        """Tell the owner. The message in the window stays until the owner has seen it."""
        if self._ended:
            return
        seen = not self.notices.text("batch-end")
        self._done_batches = ended if seen else self._done_batches + ended
        good = all(e.good for e in self._done_batches)
        self.notices.post("batch-end", ended_text(self._done_batches), "ok" if good else "warning")
        self.batches_ended.emit(ended_text(ended))

    def _batch_chats(self) -> None:
        if not self._ended:
            self.refresh_chats()
            self.refresh_meter()

    # --- Split View

    def _split_toggled(self, on: bool) -> None:
        if on:
            self._split(self.tab, next((t for t in self._recent if t is not self.tab), None))
        else:
            active = self.tab
            self._merge()
            self._activate(active)

    def _split(self, left: ChatTab, right: ChatTab | None) -> None:
        """Show ``right`` beside the other tabs. Without it, the right side has a new chat."""
        self._moving = True
        self.panes[1].show()
        if right is not None:
            self._move(right, 1)
        self.panes[0].setCurrentWidget(left)
        half = max(2, self.split.width()) // 2
        self.split.setSizes([half, half])
        self._moving = False
        self._show_split()
        if right is None:
            self._add_tab("", 1)
        self._activate(left)

    def _move(self, tab: ChatTab, side: int) -> None:
        """Move the widget itself, so its stream, text and scroll position stay."""
        pane = self.panes[side]
        place = [t for t in self._tabs if t is tab or pane.indexOf(t) >= 0].index(tab)
        pane.insertTab(place, tab, NEW_TITLE)

    def _merge(self) -> None:
        self._moving = True
        for tab in self.panes[1].tabs():
            self._move(tab, 0)
        self.panes[1].hide()
        self._active = 0
        self._moving = False
        self._show_split()

    def _show_split(self) -> None:
        on = self.is_split
        self.split_button.blockSignals(True)
        self.split_button.setChecked(on)
        self.split_button.blockSignals(False)
        self.split_button.setText(f"{SPLIT}: {'on' if on else 'off'}")

    def move_tab(self, tab: ChatTab) -> None:
        """Move a tab to the other side. Without Split View, open it on the right side."""
        if not self.can_move(tab):
            return
        if not self.is_split:
            self._split(next(t for t in self._recent + self._tabs if t is not tab), tab)
        else:
            side = self._side(tab)
            self._moving = True
            self._move(tab, 1 - side)
            for other in self._recent:
                if self.panes[side].indexOf(other) >= 0:
                    self.panes[side].setCurrentWidget(other)
                    break
            self._moving = False
        self._activate(tab)

    def can_move(self, tab: ChatTab) -> bool:
        """The last tab of a side cannot move. Each side shows a chat."""
        return (tab in self._tabs and not self._busy_problem()
                and self.panes[self._side(tab)].count() > 1)

    def make_tab_menu(self, tab: ChatTab) -> QMenu:
        menu = QMenu(self)
        menu.setObjectName("chatMenu")
        set_font_sheet(menu)
        text = ("Open in Split View" if not self.is_split else
                "Move to the left side" if self._side(tab) else "Move to the right side")
        move = menu.addAction(text)
        move.triggered.connect(lambda: self.move_tab(tab))
        move.setEnabled(self.can_move(tab))
        menu.addSeparator()
        menu.addAction("Close tab\tCtrl+W").triggered.connect(lambda: self.close_tab(tab))
        return menu

    def _tab_menu(self, tab: ChatTab, position: QPoint) -> None:
        menu = self.make_tab_menu(tab)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.popup(position)

    # --- commands of the list

    def _change_refused(self, conv_id: str, what: str) -> bool:
        """Show the reason that a chat cannot be renamed or deleted. False: it can."""
        tab = self._find(conv_id)
        if self._closing or self._ended:
            problem = "Basictalk closes."
        elif conv_id in self._deleting:
            problem = DELETING
        elif self.manager.is_running(conv_id) or (tab is not None and tab.running):
            problem = "A reply runs in this chat. Stop it first."
        elif tab is not None and tab.sending:
            problem = self._sending_text(tab)
        else:
            return False
        self.notices.post("list", f"The chat is not {what}. {problem}")
        return True

    def rename_chat(self, conv_id: str) -> None:
        if self._change_refused(conv_id, "renamed"):
            return
        old = self.sidebar.title(conv_id)
        title = sidebar_ui.ask_title(self, old)
        # The dialog runs the event loop, so the chat can have a new state now.
        if title is None or title == old or self._change_refused(conv_id, "renamed"):
            return
        self.notices.clear("list")
        self.jobs.submit(lambda: self.store.rename(conv_id, title), self._renamed)

    def _renamed(self, _header: object, error: Exception | None) -> None:
        if error is not None:
            self.notices.post("list", f"The chat is not renamed. {failure_text(error)}")
        self.refresh_chats()

    def show_file(self, conv_id: str) -> None:
        def shown(_result: object, error: Exception | None) -> None:
            if error is not None:
                self.notices.post("list",
                                  f"Explorer does not show the file. {failure_text(error)}")
        if not self._ended:
            self.jobs.submit(lambda: sidebar_ui.show_in_explorer(self._path(conv_id)), shown)

    def _has_draft(self, conv_id: str) -> bool:
        tab = self._find(conv_id)
        return conv_id in self._drafts or (
            tab is not None and tab.has_draft())

    def delete_chat(self, conv_id: str) -> None:
        if self._change_refused(conv_id, "deleted"):
            return
        if (not sidebar_ui.confirm_delete(self, self.sidebar.title(conv_id),
                                          self._has_draft(conv_id))
                or self._change_refused(conv_id, "deleted")):
            return
        self.notices.clear("list")
        self._deleting[conv_id] = ""
        tab = self._find(conv_id)
        if tab is not None:
            # The last settings save of the tab runs before the delete. No save runs after it.
            self._remove(tab)
        self.jobs.submit(lambda: self._delete(conv_id),
                         lambda _result, error: self._deleted(conv_id, error))

    def _delete(self, conv_id: str) -> None:
        try:
            self.store.delete(conv_id)
        except ConversationNotFoundError:
            pass  # the file is already gone

    def _deleted(self, conv_id: str, error: Exception | None) -> None:
        save_error = self._deleting.pop(conv_id)
        if error is None:
            draft = self._drafts.pop(conv_id, None)
            if draft is not None and draft.unsent is not None:
                draft.unsent.clear()
            self._show_drafts()
        else:
            self.notices.post("list", "The chat is not fully deleted. Delete it again to "
                                      f"finish. {failure_text(error)} {save_error}".rstrip())
        self.refresh_chats()

    def _active_changed(self, count: int) -> None:
        self.badge.setText(f"●  {count} running" if count else "")

    # --- meter

    def refresh_meter(self) -> None:
        self.jobs.submit(lambda: read_usage(self.ledger), self._usage_read)

    def _usage_read(self, usage: dict[str, SpendSummary] | None, error: Exception | None) -> None:
        if usage is None:
            message = f"The usage file cannot be read. {failure_text(error)}"
            self.meter.show_error(message)
            self.notices.post("usage", message)
            return
        self.notices.clear("usage")
        self.meter.show_usage(usage)

    # --- settings

    def _load_settings(self) -> None:
        self.jobs.submit(self.settings.load_font_size, self._font_loaded)
        self.jobs.submit(lambda: self.settings.load_endpoints(self._registry.local_endpoints),
                         self._settings_loaded)
        self.jobs.submit(self.settings.load_vision, self._vision_loaded)

    def _vision_loaded(self, pairs: frozenset[tuple[str, str]] | None,
                       _error: Exception | None) -> None:
        self.catalog.set_all_vision(pairs or frozenset())
        self._show_vision()

    def _show_vision(self) -> None:
        for tab in self._tabs:
            tab.show_vision()

    def _set_vision(self, ref: LocalRef, on: bool) -> None:
        """Save the switch of one local model. If that fails, the old value comes back."""
        def saved(_result: object, error: Exception | None) -> None:
            if error is None:
                self.notices.clear("vision")
                return
            self.catalog.set_vision(ref, not on)
            self._show_vision()
            self.notices.post("vision", "The setting 'Can read images' is not saved. "
                                        f"{failure_text(error)}")
        self.catalog.set_vision(ref, on)
        self._show_vision()
        self.jobs.submit(lambda: self.settings.save_vision(ref.url, ref.model, on), saved)

    def _font_loaded(self, size: int | None, _error: Exception | None) -> None:
        self.show_font(size if size is not None else FONT_SIZE_DEFAULT)

    def show_font(self, size: int) -> None:
        """Show a font size at once, in each open tab. Streams and unsent text stay.

        The window keeps its style sheet: a new one polishes each widget of each chat, and
        that stops the window for seconds. Only the bars get new fonts here. Each tab
        changes its messages in short slices (see ChatTab.apply_font). The width of the
        sidebar changes in the next step of the event loop.
        """
        if size == theme.font_pt():
            return
        self.setUpdatesEnabled(False)
        for tab in self._tabs:
            tab.hold_place()
        theme.set_font_pt(size)
        apply_app_font()
        set_font_sheet(self.top_bar, self.notices)
        for tab in self._tabs:
            tab.apply_font()
        for pane in self.panes:
            pane.apply_font()
        self.sidebar.apply_font()
        self._width_timer.start()
        self.refresh_button.setMinimumWidth(0)
        self._show_refresh()
        self.setUpdatesEnabled(True)

    def _settings_loaded(self, endpoints: tuple[LocalEndpoint, ...] | None,
                         error: Exception | None) -> None:
        self._settings_ready = True
        self.settings_button.setEnabled(True)
        self._show_refresh()
        if endpoints is None:
            self.notices.post("app-settings", "The settings file cannot be used. Basictalk uses "
                              f"the default local servers. {failure_text(error)}")
        else:
            self._use_endpoints(endpoints)

    @property
    def _endpoints(self) -> tuple[LocalEndpoint, ...]:
        return self.catalog.endpoints

    def _use_endpoints(self, endpoints: tuple[LocalEndpoint, ...]) -> None:
        self.catalog.set_endpoints(endpoints)
        for tab in self._tabs:
            tab.show_local_models()

    def _save_endpoints(self, endpoints: list[LocalEndpoint]) -> None:
        self.settings.save_endpoints(endpoints)
        self._use_endpoints(tuple(endpoints))
        self.notices.clear("app-settings")

    def open_settings(self) -> None:
        dialog = SettingsDialog(self.secrets, self._endpoints, self._save_endpoints, self,
                                font_size=theme.font_pt(), show_font=self.show_font,
                                save_font=self.settings.save_font_size)
        dialog.exec()
        dialog.deleteLater()
        self.batches.key_changed()  # a worker reads the key and compares it

    # --- local models

    def refresh_local(self) -> None:
        """Ask the local servers. Not in the Jobs queue: a slow server must not delay a save."""
        if self._closing or self._ended or not self._settings_ready:
            return
        if self.refresh.start(self._endpoints):
            self._asked = self.catalog.urls()
            self.notices.clear("local-models")
            self._show_refresh()

    def _show_refresh(self) -> None:
        on, button = self.refresh.running(), self.refresh_button
        button.ensurePolished()  # the text changes, but the width must not
        button.setMinimumWidth(max(button.minimumWidth(), button.sizeHint().width()))
        button.setText("↻  Refreshing..." if on else REFRESH)
        button.setEnabled(self._settings_ready and not on)

    def _refreshed(self, result: DiscoveryResult | None, error: Exception | None) -> None:
        if self._ended:
            return
        self._show_refresh()
        if result is None:  # nothing is known, so the list stays
            self.notices.post("local-models", "The local models are not refreshed. "
                                              f"{failure_text(error)}")
            return
        count = self.catalog.set_result(result)
        text, problem = result_text(count, result, self._asked != self.catalog.urls())
        self.notices.post("local-models", text, "warning" if problem else "ok")
        for tab in self._tabs:
            tab.show_local_models()

    # --- close

    def _save_failed(self, _conv: str, stage: str, message: str) -> None:
        self._save_problem += f" {stage}: {message}"

    def _hides(self) -> bool:
        """A close hides the window while a batch is open. A close that began continues."""
        return bool(not (self._ended or self._closing or self.exiting)
                    and self.can_hide is not None and self.can_hide()
                    and self.batches.snapshot.open_batches)

    def closeEvent(self, event) -> None:
        if self._hides():
            event.ignore()
            for tab in self._tabs:
                tab.save_settings()
            self.hide()
            return
        problem = "" if self._ended else self._close_problem()
        if problem:
            event.ignore()
            self.notices.post("close", problem)
            return
        event.accept()
        if not self._ended:
            self._ended = True
            self.refresh.stop()
            self.files_jobs.submit(self.desk.end, lambda *_: None, quiet=True)
            self.files_jobs.close()
            self.batches.close()
            self.jobs.close()
            self.closed.emit()

    def _close_problem(self) -> str:
        """Return the reason that the window must stay, or an empty string."""
        if not self._closing:
            self._closing = True
            self._save_problem = ""
            for tab in self._tabs:
                tab.save_settings()
                tab.queue_error = ""
        self.batches.hold()
        if self.batches.must_wait():  # a submit that stops now can be paid and have no result
            self._close_retry.start()
            return "Basictalk sends or saves your batch requests and then closes."
        # The files first: a send that waits for them can still make a chat and a save.
        if self.files_jobs.must_wait() or self.jobs.must_wait():  # cancel_all closes the manager: know the save result first
            self._close_retry.start()
            return "Basictalk saves your data and then closes."
        errors = [f"{self._title(t)}: {t.save_error}" for t in self._tabs if t.save_error]
        errors += [f"{self._title(t)}: {t.queue_error}" for t in self._tabs if t.queue_error]
        if self._retired_error:
            errors.append(self._retired_error)
        if errors:
            problem = self._ask_again(" ".join(errors))
            if problem:  # the manager is still open, so the chat stays usable
                return problem
        ended = self.manager.cancel_all(self._close_wait_ms)
        # Deliver the last worker signals: a failed save must show before the window closes.
        QCoreApplication.sendPostedEvents(None, QEvent.Type.MetaCall.value)
        stopped = self.batches.stop()
        if not ended or not stopped or self.files_jobs.must_wait() or self.jobs.must_wait():
            self._close_retry.start()
            return ("Basictalk saves your data and then closes." if ended else
                    "A reply does not stop. Basictalk waits for it and then closes.")
        if self._save_problem:
            return self._ask_again(f"The last reply is not saved.{self._save_problem}")
        return ""

    def _ask_again(self, problem: str) -> str:
        """Return the text one time. The next close with the same problem continues."""
        if problem == self._shown_problem:
            return ""
        self._shown_problem = problem
        self._closing = False
        self.batches.resume()
        self.exiting = False
        if self._hides():  # a close of the window would only hide it
            return f"{problem} Select Exit in the tray menu again to close without a save."
        return f"{problem} Close the window again to close without a save."
