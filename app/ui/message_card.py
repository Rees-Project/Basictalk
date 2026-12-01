"""A chat message card: safe Markdown, incremental streaming, thinking drawer.

All message text is untrusted. Raw HTML shows as text. Nothing loads a resource.

A stream and a one-time render use the same code. A closed top-level block renders
one time. Only the open block at the end renders again. A fenced block becomes its
own widget: lines append to it, and Pygments colors it in time slices after it
closes. No decision depends on the chunk sizes.
"""

from __future__ import annotations

import html
import math
import re
import secrets
import time
from collections import deque
from functools import lru_cache
from urllib.parse import urlsplit

from markdown_it import MarkdownIt
from pygments.lexer import DelegatingLexer
from pygments.lexers import get_lexer_by_name
from pygments.styles import get_style_by_name
from pygments.util import ClassNotFound
from PySide6.QtCore import QByteArray, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QColor, QCursor, QDesktopServices, QFont, QGuiApplication,
                           QTextCharFormat, QTextCursor, QTextLayout)
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QSizePolicy, QTextBrowser,
                               QTextEdit, QToolButton, QToolTip, QVBoxLayout, QWidget)

from app.ui import theme
from app.ui.notices import breakable

RENDER_MS = 60            # shortest time between two renders of a stream
BUDGET_S = 0.008          # work time before the UI thread gets control again
FIRST_WINDOW = 1_500      # characters to parse first; doubles if no block closes
WINDOW = 6_000            # largest block that renders as one unit
MAX_WINDOW = 256_000      # limit for one block with code inside
SEGMENT = 3_000           # target source size of one text widget
LIVE_MAX = 24_000         # a longer open block shows its end as plain text
FENCE_LINES = 100         # code lines to append in one step
LONG_LINE = 2_000         # a longer code line wraps on screen (Copy stays exact)
NESTED_COLOR_MAX = 20_000  # a longer code block in a list has no colors
MAX_SIZE = 16_777_215     # QWIDGETSIZE_MAX: a widget with no size limit
SAFE_SCHEMES = ("http", "https", "mailto")

_FENCE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$", re.S)
# Characters that QTextDocument uses as separators or frame markers.
_DISPLAY = {c: "�" for c in (0, 0x0B, 0x0C, 0x2028, 0x2029, 0xFDD0, 0xFDD1, 0xFFFC)}
_STYLE = get_style_by_name(theme.PYGMENTS_STYLE)
_PRE_STYLE = f"font-family:{theme.MONO_FAMILY}"


def link_allowed(url: str) -> bool:
    """Return True only for a full http, https or mailto address."""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return False
    if parts.scheme.lower() not in SAFE_SCHEMES:
        return False
    if parts.scheme.lower() == "mailto":
        return bool(parts.path)
    return bool(parts.netloc) and "%" not in parts.netloc


@lru_cache(maxsize=64)
def _lexer(language: str):
    try:
        return get_lexer_by_name(language) if language else None
    except ClassNotFound:
        return None


def _code_html(code: str, language: str, color: bool) -> str:
    lexer = _lexer(language) if color and len(code) <= NESTED_COLOR_MAX else None
    if lexer is None:
        return html.escape(code)
    out = []
    for _, token, value in lexer.get_tokens_unprocessed(code):
        color = _STYLE.style_for_token(token)["color"]
        text = html.escape(value)
        out.append(f'<span style="color:#{color}">{text}</span>' if color else text)
    return "".join(out)


def _make_markdown() -> MarkdownIt:
    md = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])
    md.validateLink = link_allowed  # a blocked link stays visible as source text

    def image(tokens, idx, options, env):
        token = tokens[idx]
        return html.escape(f"![{token.content}]({token.attrGet('src') or ''})")

    def code(tokens, idx, options, env):
        token = tokens[idx]
        content = token.content.removesuffix("\n")
        codes = env.setdefault("codes", [])
        codes.append(content)
        language = token.info.split()[0] if token.info.split() else ""
        copy = f'{env.get("nonce", "")}:{len(codes) - 1}'
        return (f'<table width="100%" cellpadding="6" bgcolor="{theme.CODE_BG}"><tr><td>'
                f'<a href="{copy}">Copy</a> '
                f'<span style="color:{theme.MUTED}">{html.escape(language or "code")}</span>'
                f'<pre style="{_PRE_STYLE}">{_code_html(content, language, not env.get("live"))}</pre>'
                '</td></tr></table>')

    def softbreak(tokens, idx, options, env):
        return "<br/>" if env.get("breaks") else "\n"

    def table(tokens, idx, options, env):
        return (f'<table border="1" cellspacing="0" cellpadding="5" '
                f'style="border-collapse:collapse; border-color:{theme.BORDER}">')

    def cell(tokens, idx, options, env):
        style = str(tokens[idx].attrGet("style") or "")
        return f'<{tokens[idx].tag} align="{style.rpartition(":")[2] or "left"}">'

    md.renderer.rules.update(image=image, fence=code, code_block=code, softbreak=softbreak,
                             table_open=table, th_open=cell, td_open=cell)
    return md


_MD = _make_markdown()


class _Browser(QTextBrowser):
    """A text view as high as its content. It never loads a resource."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.setUndoRedoEnabled(False)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setFont(theme.text_font())
        self.document().setDocumentMargin(2)
        self.document().setDefaultStyleSheet(theme.DOC_CSS)
        self.document().documentLayout().documentSizeChanged.connect(self.fit)
        self.anchorClicked.connect(self._clicked)
        self.highlighted.connect(self._hover)

    def loadResource(self, kind, url):
        return QByteArray()

    def _hover(self, url: QUrl):
        text = url.toString()
        self.setToolTip(html.escape(text) if link_allowed(text) else "")

    def _clicked(self, url: QUrl):
        if link_allowed(url.toString()):
            QDesktopServices.openUrl(url)

    def wheelEvent(self, event):
        event.ignore()  # the feed scrolls

    def fit(self, *_):
        bar = self.horizontalScrollBar()
        on = (self.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAsNeeded
              and bar.maximum() > 0)
        height = math.ceil(self.document().size().height()) + 2 + (12 if on else 0)
        if height != self.maximumHeight() or height != self.minimumHeight():
            self.setFixedHeight(height)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()


class _TextSegment(_Browser):
    """One or more closed Markdown blocks, or the open block."""

    def __init__(self, env, parent=None):
        super().__init__(parent)
        self.env = env
        self.parts: list[str] = []
        self.nonce = "c" + secrets.token_hex(8)
        self.codes: list[str] = []
        self.dirty = False

    def size_chars(self) -> int:
        return sum(map(len, self.parts))

    def render_parts(self):
        env = dict(self.env, references=dict(self.env["references"]),
                   codes=[], nonce=self.nonce)
        self.setHtml("".join(_MD.render(part, env) for part in self.parts))
        self.codes = env["codes"]
        self.dirty = False
        self.fit()

    def _clicked(self, url):
        text = url.toString()
        if text.startswith(self.nonce + ":"):
            QGuiApplication.clipboard().setText(self.codes[int(text.rpartition(":")[2])])
            QToolTip.showText(QCursor.pos(), "Copied", self)
        else:
            super()._clicked(url)


def _set_fonts(root: QWidget) -> None:
    """Give each text widget below ``root`` the font of the present size.

    A QFont is much faster than a new style sheet, which polishes each widget again.
    """
    for label in root.findChildren(QLabel):
        name = label.objectName()
        label.setFont(theme.small_font() if name in ("muted", "state")
                      else theme.text_font(bold=name == "role"))
    for button in root.findChildren(QToolButton):
        button.setFont(theme.small_font())
    for view in root.findChildren(_Browser):
        view.setFont(theme.mono_font() if view.objectName() == "code" else theme.text_font())


class _CopyButton(QToolButton):
    def __init__(self, source, name, parent=None):
        super().__init__(parent)
        self.setFont(theme.small_font())
        self._source = source
        self.setText("Copy")
        self.setAccessibleName(name)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._reset = QTimer(self)
        self._reset.setSingleShot(True)
        self._reset.timeout.connect(lambda: self.setText("Copy"))
        self.clicked.connect(self._copy)

    def _copy(self):
        QGuiApplication.clipboard().setText(self._source())
        self.setText("Copied")
        self._reset.start(1500)


class CodeBlock(QFrame):
    """A code block with a Copy button. Copy gives the code with no added newline."""

    def __init__(self, language="", parent=None):
        super().__init__(parent)
        self.setObjectName("codeBlock")
        self.language = language
        self._lines: list[str] = []
        self._empty = True
        self._tokens = None
        self._ranges: dict[int, list] = {}
        self._formats: dict = {}
        self._starts: list[tuple[int, str]] = []
        self._line = 0
        self.view = _Browser(self)
        self.view.setObjectName("code")
        self.view.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.view.horizontalScrollBar().rangeChanged.connect(self.view.fit)
        self.view.document().setDocumentMargin(8)
        self.copy_button = _CopyButton(self.code, "Copy code", self)
        label = QLabel(language[:40] or "code", self)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setObjectName("muted")
        head = QHBoxLayout()
        head.setContentsMargins(8, 2, 4, 0)
        head.addWidget(label)
        head.addStretch()
        head.addWidget(self.copy_button)
        box = QVBoxLayout(self)
        box.setContentsMargins(1, 1, 1, 1)
        box.setSpacing(0)
        box.addLayout(head)
        box.addWidget(self.view)
        _set_fonts(self)

    def code(self) -> str:
        return "\n".join(self._lines)

    def add_lines(self, lines):
        if not lines:
            return
        self._lines += lines
        shown = []
        for line in lines:
            line = line.translate(_DISPLAY)
            shown += [line[i:i + LONG_LINE] for i in range(0, len(line), LONG_LINE)] or [""]
        cursor = QTextCursor(self.view.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(("" if self._empty else "\n") + "\n".join(shown))
        self._empty = False
        self.view.fit()

    def start_color(self) -> bool:
        """Prepare the colors. Return False if the language has no usable lexer."""
        lexer = _lexer.__wrapped__(self.language)  # some lexers keep a state
        size = sum(map(len, self._lines))
        # A delegating lexer reads all text before its first token.
        if lexer is None or (isinstance(lexer, DelegatingLexer) and size > NESTED_COLOR_MAX):
            return False
        pos = 0
        block = self.view.document().begin()
        while block.isValid():
            text = block.text()
            self._starts.append((pos, text))
            pos += len(text) + 1
            block = block.next()
        self._tokens = lexer.get_tokens_unprocessed("\n".join(t for _, t in self._starts))
        return True

    def color_step(self, deadline) -> bool:
        """Color for a short time. Return True while work remains."""
        done = True
        for pos, token, value in self._tokens:
            self._mark(pos, token, value)
            if len(self._ranges) >= 60 or time.perf_counter() > deadline:
                done = False
                break
        document = self.view.document()
        first, last = document.characterCount(), 0
        for number, ranges in self._ranges.items():
            block = document.findBlockByNumber(number)
            block.layout().setFormats(block.layout().formats() + ranges)
            first = min(first, block.position())
            last = max(last, block.position() + block.length())
        if last > first:  # one layout for all lines of this step
            document.markContentsDirty(first, last - first)
        self._ranges = {}
        if done:
            self._tokens, self._starts = None, []
        return not done

    def _format(self, token):
        fmt = self._formats.get(token)
        if fmt is None:
            style = _STYLE.style_for_token(token)
            fmt = self._formats[token] = QTextCharFormat()
            if style["color"]:
                fmt.setForeground(QColor("#" + style["color"]))
            if style["bold"]:
                fmt.setFontWeight(QFont.Weight.Bold)
            fmt.setFontItalic(bool(style["italic"]))
        return fmt

    def _mark(self, pos, token, value):
        fmt = self._format(token)
        starts, line = self._starts, self._line
        while line + 1 < len(starts) and starts[line + 1][0] <= pos:
            line += 1
        while line and starts[line][0] > pos:
            line -= 1
        self._line = line
        for part in value.split("\n"):
            if part and line < len(starts):
                start, text = starts[line]
                item = QTextLayout.FormatRange()
                # Qt counts UTF-16 units.
                item.start = len(text[:pos - start].encode("utf-16-le", "surrogatepass")) // 2
                item.length = len(part.encode("utf-16-le", "surrogatepass")) // 2
                item.format = fmt
                self._ranges.setdefault(line, []).append(item)
            pos += len(part) + 1
            line += 1


class MarkdownView(QWidget):
    """Incremental Markdown. `append` and `finish` give work to short time slices."""

    settled = Signal()
    worked = Signal()  # a time slice ended: the height can be different

    def __init__(self, breaks=False, parent=None):
        super().__init__(parent)
        self.env = {"references": {}, "breaks": breaks}
        self.blocks: list[QWidget] = []
        self.longest_ms = 0.0
        self.is_settled = False
        self._last_used = 0.0
        self._input: list[str] = []
        self._carry = ""
        self._tail = ""
        self._window = FIRST_WINDOW
        self._checked = -1      # input length at the last parse that found no work
        self._fence = None      # (marker, indent) of the open fence
        self._code: CodeBlock | None = None
        self._final = False
        self._live_dirty = False
        self._dirty: list[_TextSegment] = []
        self._color_queue: deque[CodeBlock] = deque()
        self._coloring = None
        self._late: deque | None = None
        self._box = QVBoxLayout(self)
        self._box.setContentsMargins(0, 0, 0, 0)
        self._box.setSpacing(4)
        self.live = _TextSegment(self.env, self)
        self.live.env = dict(self.env, live=True)  # shares the references
        self.live.hide()
        self._box.addWidget(self.live)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._pump)

    # public
    def append(self, text):
        if text and not self._final:
            self._input.append(text)
            # After a slow render, the next render waits longer.
            self._wake(max(RENDER_MS, int(self._last_used * 4)))

    def finish(self):
        if not self._final:
            self._final = True
            self._timer.start(0)

    def flush(self):
        """Do all work now. For tests and screenshots."""
        self._timer.stop()
        while self._slice(math.inf):
            pass

    def work(self, seconds) -> bool:
        """Work for a short time. Return True while work remains."""
        return not self.is_settled and self._slice(time.perf_counter() + seconds)

    def hold(self):
        """The caller does the work with ``work``. The timer continues after ``release``."""
        self._timer.stop()

    def release(self):
        if not self.is_settled:
            self._timer.start(0)

    # scheduler
    def _wake(self, ms):
        if not self._timer.isActive():
            self._timer.start(ms)

    def _pump(self):
        start = time.perf_counter()
        more = self._slice(start + BUDGET_S)
        self._last_used = (time.perf_counter() - start) * 1000
        self.longest_ms = max(self.longest_ms, self._last_used)
        if more:
            self._wake(5)
        self.worked.emit()

    def _slice(self, deadline) -> bool:
        """Work until the deadline. Return True if work remains."""
        self._take_input()
        more = True
        while more and time.perf_counter() <= deadline:
            more = self._step()
        self._render_dirty()
        if more or (self._live_dirty and time.perf_counter() > deadline):
            return True
        if self._live_dirty:
            self._render_live()
        while self._coloring or self._color_queue:
            if time.perf_counter() > deadline:
                return True
            if self._coloring is None:
                block = self._color_queue.popleft()
                self._coloring = block if block.start_color() else None
            elif not self._coloring.color_step(deadline):
                self._coloring = None
        if not self._final or self.is_settled:
            return False
        # A reference definition can come after its use: render these texts again.
        if self._late is None:
            self._late = deque(b for b in self.blocks if self.env["references"]
                               and isinstance(b, _TextSegment)
                               and any("[" in p for p in b.parts))
        while self._late:
            if time.perf_counter() > deadline:
                return True
            self._late.popleft().render_parts()
        self.is_settled = True
        self.settled.emit()
        return False

    def _take_input(self):
        if not self._input and not (self._final and self._carry):
            return
        text = self._carry + "".join(self._input)
        self._input, self._carry = [], ""
        if text.endswith("\r") and not self._final:
            text, self._carry = text[:-1], "\r"  # the next chunk can start with \n
        self._tail += text.replace("\r\n", "\n").replace("\r", "\n").replace("\0", "�")
        self._live_dirty = True

    # splitter
    def _step(self) -> bool:
        """Close one unit of work. Return False if more input is necessary."""
        if self._fence:
            return self._step_fence()
        tail = self._tail
        if not tail:
            return False
        over = len(tail) > self._window
        last = self._final and not over
        complete = len(tail) if over or last else tail.rfind("\n") + 1
        if not complete or (complete == self._checked and not last):
            return False
        text = tail[:complete]
        if over:
            text = tail[:self._window]
            if text.find("\n") < 0 and self._window < WINDOW:
                self._window *= 2
                return True
            # Without a newline, the window holds a part of one very long line.
            text = text[:text.rfind("\n") + 1 or text.rfind(" ") + 1 or len(text)]
        lines = text.split("\n")
        if lines[-1] == "":
            lines.pop()
        tokens: list = []
        _MD.block.parse(text, _MD, {"references": {}}, tokens)
        tops = [t for t in tokens if t.level == 0 and t.nesting >= 0 and t.map]
        special = next((i for i, t in enumerate(tops)
                        if t.type in ("fence", "code_block")), len(tops))
        count = min(special, len(tops) if last else len(tops) - 1)
        line = 0
        for i in range(count):
            end = len(lines)
            if i + 1 < len(tops):
                end = min(tops[i].map[1], tops[i + 1].map[0])
            self._add_text(lines[line:end])
            line = end
        if count == special < len(tops):
            token = tops[special]
            first, after = token.map
            if token.type == "fence":
                self._add_text(lines[line:first])
                words = token.info.split()
                self._code = CodeBlock(words[0] if words else "", self)
                self._add_block(self._code)
                indent, marker, _ = _FENCE.match(lines[first]).groups()
                self._fence = (marker, len(indent))
                line = first + 1
            elif special + 1 < len(tops) or last:
                self._add_text(lines[line:first])
                block = CodeBlock("", self)
                self._add_block(block)
                block.add_lines(token.content.removesuffix("\n").split("\n"))
                line = after
        elif last or (over and not tops):
            self._add_text(lines[line:])
            line = len(lines)
        if not line and over:
            line = self._cut(tops, tokens, lines)
            if not line:
                self._window *= 2
                return True
            self._add_text(lines[:line])
        if not line:
            self._checked = complete
            return False
        size = len(text) if line == len(lines) else sum(len(x) + 1 for x in lines[:line])
        self._tail = tail[size:]
        self._window = FIRST_WINDOW
        self._checked = -1
        self._live_dirty = True
        return True

    def _cut(self, tops, tokens, lines) -> int:
        """One block fills the window. Return the line to cut at, or 0 for a larger window."""
        if self._window < WINDOW:
            return 0
        items = [t.map[0] for t in tokens if t.type == "list_item_open" and t.level == 1]
        if tops[0].type.endswith("list_open") and len(items) > 1:
            return items[-1]
        has_code = any(t.type in ("fence", "code_block") for t in tokens)
        return 0 if has_code and self._window < MAX_WINDOW else len(lines)

    def _step_fence(self) -> bool:
        pos, lines = 0, []
        marker, indent = self._fence
        closed = False
        while len(lines) < FENCE_LINES and not closed:
            end = self._tail.find("\n", pos)
            if end < 0:
                if not self._final or pos >= len(self._tail):
                    break
                end = len(self._tail)
            line = self._tail[pos:end]
            pos = end + 1
            match = _FENCE.match(line)
            if (match and match[2][0] == marker[0] and len(match[2]) >= len(marker)
                    and not match[3].strip(" \t")):
                closed = True
            else:
                lead = len(line) - len(line.lstrip(" "))
                lines.append(line[min(lead, indent):])
        self._tail = self._tail[pos:]
        self._code.add_lines(lines)
        done = closed or (self._final and not self._tail)
        if done:
            self._color_queue.append(self._code)
            self._fence = self._code = None
        self._live_dirty = True
        return pos > 0 or done

    # widgets
    def _add_block(self, widget):
        self.blocks.append(widget)
        self._box.insertWidget(self._box.count() - 1, widget)
        widget.show()

    def _add_text(self, lines):
        text = "\n".join(lines) + "\n"
        if not text.strip():
            return
        probe: list = []
        _MD.block.parse(text, _MD, self.env, probe)  # this also saves the references
        if not probe:
            return
        segment = self.blocks[-1] if self.blocks else None
        if not isinstance(segment, _TextSegment) or segment.size_chars() + len(text) > SEGMENT:
            segment = _TextSegment(self.env, self)
            self._add_block(segment)
        segment.parts.append(text)
        if not segment.dirty:
            segment.dirty = True
            self._dirty.append(segment)

    def _render_dirty(self):
        for segment in self._dirty:
            segment.render_parts()
        self._dirty.clear()

    def _render_live(self):
        self._live_dirty = False
        text = "" if self._fence else self._tail
        head, _, end = text.rpartition("\n")
        if end.lstrip()[:2] in ("``", "~~"):
            text = head  # do not flash a fence that is not complete
        if len(text) > LIVE_MAX:
            self.live.setPlainText(text[-LIVE_MAX:].translate(_DISPLAY))
            self.live.fit()
        elif text.strip():
            self.live.parts = [text]
            self.live.render_parts()
        self.live.setVisible(bool(text.strip()))


class MessageCard(QFrame):
    """One user or assistant message. All methods run on the UI thread."""

    rendered = Signal()  # the message ended and its render is complete

    STATES = {  # label, icon, level
        "waiting": ("Waiting for reply", "○", "info"),
        "streaming": ("Streaming", "●", "info"),
        "complete": ("", "", "info"),
        "partial": ("Partial reply: stopped before the end", "■", "warning"),
        "max_tokens": ("Cut off: max_tokens limit reached", "✂", "warning"),
        "refusal": ("The model refused this request", "◆", "warning"),
        "error": ("Error", "✖", "error"),
    }

    def __init__(self, role="assistant", text=None, parent=None, files=()):
        """Make a card. If `text` is given, the message is complete. `files` are names."""
        super().__init__(parent)
        if role not in ("user", "assistant"):
            raise ValueError(role)
        self.role = role
        self.state = ""
        self._text: list[str] = []
        self._thinking: list[str] = []
        self.setObjectName("messageCard")
        self.setProperty("role", role)
        self.setStyleSheet(theme.card_qss())
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)

        self.copy_button = _CopyButton(self.source_text, "Copy message", self)
        head = QHBoxLayout()
        head.addWidget(self._label("role", "You" if role == "user" else "Assistant"))
        head.addStretch()
        head.addWidget(self.copy_button)

        self.drawer_button = QToolButton(self)
        self.drawer_button.setCheckable(True)
        self.drawer_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.drawer_button.toggled.connect(self._show_drawer)
        self.drawer_button.hide()
        self.drawer = QFrame(self)
        self.drawer.setObjectName("thinkingBody")
        self.thinking_view = MarkdownView(parent=self.drawer)
        inner = QVBoxLayout(self.drawer)
        inner.setContentsMargins(theme.PAD, 0, 0, 0)
        inner.addWidget(self.thinking_view)
        self._show_drawer(False)

        self.view = MarkdownView(breaks=role == "user", parent=self)
        names = "  ·  ".join(breakable(name) for name in files)
        self.files_label = self._label("files", f"Attached:  {names}" if files else "", wrap=True)
        self.detail = self._label("detail", "", wrap=True)
        self.state_label = self._label("state", "", wrap=True)
        self.usage_label = self._label("muted", "", wrap=True)

        box = QVBoxLayout(self)
        box.setContentsMargins(theme.PAD, theme.SPACE, theme.PAD, theme.SPACE)
        box.setSpacing(theme.SPACE // 2)
        box.addLayout(head)
        box.addWidget(self.drawer_button, 0, Qt.AlignmentFlag.AlignLeft)
        for widget in (self.drawer, self.view, self.files_label, self.state_label, self.detail,
                       self.usage_label):
            box.addWidget(widget)
        self.view.settled.connect(self._check_rendered)
        self.thinking_view.settled.connect(self._check_rendered)
        self.font_pt = 0  # the font size that the card shows
        self.apply_font()
        self._set_state("waiting")
        if text is not None:
            self.append_text(text)
            self.finish()

    # public API
    def append_text(self, text: str):
        if self._live() and text:
            self._text.append(text)
            self.view.append(text)
            self._set_state("streaming")

    def append_thinking(self, text: str):
        if self._live() and text:
            if not self._thinking:
                self.drawer_button.show()
                self.drawer_button.setChecked(True)
            self._thinking.append(text)
            self.thinking_view.append(text)
            self._set_state("streaming")

    def finish(self, state="complete", *, model="", tokens_in=None, tokens_out=None,
               cost=None, detail="", cache_read=None, cache_write=None):
        """End the message. `cost` is in US dollars. `detail` is plain text.

        `tokens_in` contains the cache counts.
        """
        if state not in ("complete", "partial", "refusal", "max_tokens", "error"):
            raise ValueError(state)
        if not self._live():
            return
        self._set_state(state)
        if not detail and not self._text and state == "complete" and self.role != "user":
            detail = "The reply has no text."
        self.detail.setProperty("level", self.STATES[state][2])
        self.detail.style().polish(self.detail)
        self.detail.setText(detail)
        self.detail.setVisible(bool(detail))
        usage = [model] if model else []
        if tokens_in is not None:
            usage.append(f"{tokens_in:,} in")
        if tokens_out is not None:
            usage.append(f"{tokens_out:,} out")
        if cache_read:
            usage.append(f"{cache_read:,} cache read")
        if cache_write:
            usage.append(f"{cache_write:,} cache write")
        if cost is not None:
            usage.append(f"${cost:.4f}")
        elif tokens_in is not None or tokens_out is not None:
            usage.append("cost unknown")
        self.usage_label.setText("  ·  ".join(usage))
        self.usage_label.setVisible(bool(usage))
        self.drawer_button.setChecked(False)
        self.thinking_view.finish()
        self.view.finish()

    def apply_font(self):
        """Show the present font size. The text, the colors and the drawer stay."""
        if self.font_pt != theme.font_pt():
            self.font_pt = theme.font_pt()
            _set_fonts(self)

    def source_text(self) -> str:
        return "".join(self._text)

    def thinking_text(self) -> str:
        return "".join(self._thinking)

    def flush(self):
        """Render all text now. For tests and screenshots."""
        self.thinking_view.flush()
        self.view.flush()

    def is_rendered(self) -> bool:
        return self.view.is_settled and self.thinking_view.is_settled

    def hold(self):
        """The caller renders an ended message with ``work``, until ``release``."""
        self.thinking_view.hold()
        self.view.hold()

    def work(self, seconds) -> bool:
        """Render for a short time. Return True while work remains."""
        return self.thinking_view.work(seconds) or self.view.work(seconds)

    def release(self):
        self.thinking_view.release()
        self.view.release()

    def freeze(self):
        """Keep the present size, so a new width of the feed gives no layout inside."""
        self.setFixedSize(self.size())

    def thaw(self):
        self.setMinimumSize(0, 0)
        self.setMaximumSize(MAX_SIZE, MAX_SIZE)

    @property
    def longest_block_ms(self) -> float:
        return max(self.view.longest_ms, self.thinking_view.longest_ms)

    # internal
    def _live(self):
        return self.state in ("waiting", "streaming")

    def _label(self, name, text, wrap=False):
        label = QLabel(text, self)
        label.setObjectName(name)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(wrap)
        label.setVisible(bool(text))
        if wrap:
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return label

    def _set_state(self, state):
        if state == self.state:
            return
        self.state = state
        text, icon, level = self.STATES[state]
        self.state_label.setText(f"{icon}  {text}" if text else "")
        self.state_label.setVisible(bool(text))
        self.state_label.setProperty("level", level)
        self.state_label.style().polish(self.state_label)

    def _show_drawer(self, on):
        self.drawer.setVisible(on)
        self.drawer_button.setText(("▾" if on else "▸") + "  Thinking")
        self.drawer_button.setAccessibleName("Hide thinking" if on else "Show thinking")

    def _check_rendered(self):
        if self.is_rendered():
            self.rendered.emit()
