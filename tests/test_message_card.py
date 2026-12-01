import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import random
import time

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication, QTextDocument, QWheelEvent
from PySide6.QtWidgets import QApplication, QScrollArea, QVBoxLayout, QWidget

from app.ui import message_card as mc
from app.ui.message_card import CodeBlock, MessageCard

SAMPLE = """# Title

Intro with **bold**, `code`, [late][ref] and <b>html</b>.

| a | b |
|---|--:|
| 1 | 2 |

1. one
2. two

   ```python
   x = "nested"
   ```

3. three

~~~text
```
not a close
~~~

```python
def f(a):
    return "\U0001f600" + a  # comment
```
Setext
======

> quote
lazy

    indented  code

para
# not yet
- a

  b

[ref]: https://example.com/x
"""


@pytest.fixture(scope="module", autouse=True)
def app():
    yield QApplication.instance() or QApplication([])


def snapshot(view):
    out = []
    for block in view.blocks:
        if isinstance(block, CodeBlock):
            colors, b = [], block.view.document().begin()
            while b.isValid():
                colors.append([(f.start, f.length, f.format.foreground().color().name())
                               for f in b.layout().formats()])
                b = b.next()
            out.append((block.language, block.code(), block.view.toPlainText(), colors))
        else:
            out.append((block.toHtml().replace(block.nonce, "N"), block.codes))
    return out


def make(text, **kw):
    card = MessageCard("assistant")
    card.append_text(text)
    card.finish(**kw)
    card.flush()
    return card


def shown(card):
    return "\n".join(b.view.toPlainText() if isinstance(b, CodeBlock) else b.toPlainText()
                     for b in card.view.blocks)


def codes(card):
    return [b for b in card.view.blocks if isinstance(b, CodeBlock)]


def big_markdown(size):
    parts, n = [], 0
    while sum(map(len, parts)) < size:
        n += 1
        parts.append(f"## Part {n}\n\n" + "Some **bold** text with `code`. " * 12 + "\n\n")
        parts.append("| a | b |\n|---|---|\n" + "| one | two |\n" * 6 + "\n")
        lines = 1500 if n == 2 else 60
        parts.append("```python\n"
                     + "def f(x):  # note\n    return 'a' + str(x)\n" * lines + "```\n\n")
        parts.append("- item one\n- item two\n\n")
    return "".join(parts)[:size]


@pytest.mark.parametrize("text", [
    "  lead\r\n\ttab  \n<script>x</script>\n\n", "\U0001f600 a\n```py\nx\n```\n", "\r\rx\r"])
def test_copy_exact_source(text):
    card = MessageCard("assistant")
    for ch in text:
        card.append_text(ch)
    card.finish()
    card.copy_button.click()
    assert card.source_text() == text
    assert QGuiApplication.clipboard().text() == text
    assert card.copy_button.text() == "Copied"


def test_copy_code_exact():
    code = "\tdef f():  \n\n  <script>&amp;\u2028\n\n" + "x" * 5000
    block, = codes(make(f"```html\n{code}\n```\n"))
    block.copy_button.click()
    assert QGuiApplication.clipboard().text() == code
    assert codes(make("   ```\n   a\n     b\n  c\n   ```\n"))[0].code() == "a\n  b\nc"
    assert codes(make("a\n\n    one\n\n      two\n\nb"))[0].code() == "one\n\n  two"


def test_nested_code_has_copy():
    card = make("- item\n\n  ```py\n  a = '<b>'\n    b\n  ```\n")
    segment, = card.view.blocks
    assert segment.nonce + ":0" in segment.toHtml()
    segment.anchorClicked.emit(QUrl(segment.nonce + ":0"))
    assert QGuiApplication.clipboard().text() == "a = '<b>'\n  b"


@pytest.mark.parametrize("raw", [
    "<script>alert(1)</script>", "a <b>x</b> <img src='http://e.com/a.png'>",
    "<div>\n<h1>big</h1>\n</div>", "- <i>x</i>"])
def test_html_is_text(raw):
    card = MessageCard()
    card.append_text(raw)
    card.append_thinking(raw)
    card.finish()
    card.flush()
    for view in (card.view, card.thinking_view):
        text = "\n".join(b.toPlainText() for b in view.blocks)
        for tag in ("<script>", "<b>", "<img", "<div>", "<i>"):
            assert (tag in raw) == (tag in text)


def test_no_resource_load(monkeypatch):
    calls = []
    monkeypatch.setattr(mc._Browser, "loadResource",
                        lambda self, kind, url: calls.append(url))
    card = make("![alt *x*](http://e.com/a.png) ![f](file:///c:/a.png) <img src='x.png'>\n\n"
                "![r][r]\n\n[r]: http://e.com/r.png\n\n- ![n](https://e.com/n.png)")
    card.resize(600, 400)
    card.grab()
    assert calls == []
    assert "http://e.com/a.png" in shown(card)
    for block in card.view.blocks:
        assert "<img" not in block.toHtml()


def test_load_resource_override_blocks(tmp_path):
    target = tmp_path / "a.txt"
    target.write_text("secret")
    browser = mc._Browser()
    kind = QTextDocument.ResourceType.HtmlResource.value
    assert not browser.loadResource(kind, QUrl.fromLocalFile(str(target)))


@pytest.mark.parametrize("url,ok", [
    ("https://e.com/a", True), ("http://e.com", True), ("mailto:a@example.com", True),
    ("HTTPS://e.com", True), ("file:///c:/a.txt", False), ("javascript:alert(1)", False),
    ("ms-settings:x", False), ("data:text/html,x", False), ("//e.com/a", False),
    ("#a", False), ("c:/windows", False), ("http:", False), ("http://[", False)])
def test_links(monkeypatch, url, ok):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda u: opened.append(u.toString()))
    segment = make(f"[text]({url})").view.blocks[0]
    assert ('href="' in segment.toHtml()) == ok
    assert opened == []
    before = segment.toPlainText()
    segment.anchorClicked.emit(QUrl(url))
    assert bool(opened) == ok
    assert segment.toPlainText() == before


def test_drawer():
    card = MessageCard()
    assert card.drawer_button.isHidden()
    card.append_thinking("step **one**")
    assert not card.drawer_button.isHidden() and not card.drawer.isHidden()
    card.append_text("reply")
    assert not card.drawer.isHidden()
    card.finish()
    assert card.drawer.isHidden() and not card.drawer_button.isHidden()
    card.drawer_button.click()
    assert not card.drawer.isHidden()
    assert card.thinking_text() == "step **one**"


@pytest.mark.parametrize("state", ["partial", "refusal", "max_tokens", "error"])
def test_states(state):
    card = make("half", state=state, model="m-1", tokens_in=1234, tokens_out=5, cost=0.0123,
                detail="<b>why</b>")
    label, icon, _ = MessageCard.STATES[state]
    assert label in card.state_label.text() and icon in card.state_label.text()
    assert card.detail.text() == "<b>why</b>"
    assert card.detail.textFormat() == Qt.TextFormat.PlainText
    assert card.usage_label.text() == "m-1  \u00b7  1,234 in  \u00b7  5 out  \u00b7  $0.0123"
    card.append_text("late")
    card.append_thinking("late")
    card.finish("complete")
    assert card.source_text() == "half" and card.state == state


def test_state_sequence_and_bad_state():
    card = MessageCard()
    assert card.state == "waiting" and card.state_label.text()
    card.append_text("x")
    assert card.state == "streaming"
    with pytest.raises(ValueError):
        card.finish("streaming")
    card.finish()
    assert card.state_label.isHidden()
    assert MessageCard("user", text="a\nb").state == "complete"
    assert not make("").detail.isHidden()


@pytest.mark.parametrize("seed", range(8))
def test_stream_equals_one_time(seed):
    rng = random.Random(seed)
    source = SAMPLE if seed < 4 else SAMPLE.replace("\n", "\r\n")
    card = MessageCard()
    pos = 0
    while pos < len(source):
        size = 1 if seed % 4 == 0 else rng.randint(1, 40)
        card.append_text(source[pos:pos + size])
        pos += size
        card.flush()
    card.finish()
    card.flush()
    once = make(source)
    assert snapshot(card.view) == snapshot(once.view)
    assert "https://example.com/x" in once.view.blocks[0].toHtml()
    assert [b.code() for b in codes(once)] == [
        "```\nnot a close", 'def f(a):\n    return "\U0001f600" + a  # comment', "indented  code"]


@pytest.mark.parametrize("source", [
    "word " * 8000, "- item text here\n" * 2500, "x" * 30000, "a\nb\n" * 6000 + "\n\nend",
    "- big\n\n  ```py\n" + "  x = 1\n" * 4000 + "  ```\n\nend", "```\n" + "y" * 30000,
    "|a|b|\n|-|-|\n" + "|1|2|\n" * 3000], ids="para list word lines nested fence table".split())
def test_large_blocks_equal_and_complete(source):
    card = MessageCard()
    for i in range(0, len(source), 3777):
        card.append_text(source[i:i + 3777])
        card.flush()
    card.finish()
    card.flush()
    once = make(source)
    assert snapshot(card.view) == snapshot(once.view)
    text = shown(card)
    if source.startswith("```"):
        assert codes(card)[0].code() == "y" * 30000
    if "x = 1" in source:
        assert card.view.blocks[0].codes == ["\n".join(["x = 1"] * 4000)]
    if source.startswith("word"):
        assert text.count("word") == 8000
    if source.startswith("x"):
        assert text.count("x") == 30000
    if source.startswith("- item"):
        assert text.count("item text") == 2500


def feed():
    area = QScrollArea()
    area.setWidgetResizable(True)
    body = QWidget()
    box = QVBoxLayout(body)
    card = MessageCard()
    box.addWidget(card)
    box.addStretch()
    area.setWidget(body)
    area.resize(800, 600)
    area.show()
    return area, card


def test_height_and_wheel_scroll_feed():
    area, card = feed()
    card.append_text("para\n\n" * 80 + "```\n" + "x\n" * 100 + "```")
    card.finish()
    card.flush()
    for _ in range(5):
        QApplication.processEvents()
    for view in (card.view.blocks[0], card.view.blocks[-1].view):
        assert view.verticalScrollBar().maximum() == 0
        before = area.verticalScrollBar().value()
        event = QWheelEvent(QPointF(5, 5), QPointF(view.viewport().mapToGlobal(QPoint(5, 5))),
                            QPoint(), QPoint(0, -120), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        # Qt does not propagate a synthetic wheel event, so walk up as Qt does.
        target = view.viewport()
        while target is not None:
            event.setAccepted(True)
            handled = QApplication.sendEvent(target, event)
            if handled and event.isAccepted():
                break
            target = target.parentWidget()
        assert target is area.viewport()
        assert area.verticalScrollBar().value() > before


def run_stream(source, chunk=400):
    """Return (largest event loop gap in ms, card)."""
    area, card = feed()
    gaps, last, pos, done = [], [time.perf_counter()], [0], []

    def beat():
        now = time.perf_counter()
        gaps.append(now - last[0])
        last[0] = now

    def send():
        card.append_text(source[pos[0]:pos[0] + chunk])
        pos[0] += chunk
        if pos[0] >= len(source):
            sender.stop()
            card.finish()

    heart, sender = QTimer(), QTimer()
    heart.timeout.connect(beat)
    sender.timeout.connect(send)
    card.rendered.connect(lambda: done.append(1))
    heart.start(5)
    sender.start(5)
    end = time.perf_counter() + 60
    while not done and time.perf_counter() < end:
        QApplication.processEvents()
        time.sleep(0.001)
    heart.stop()
    sender.stop()
    assert done
    area.close()
    return max(gaps) * 1000, card


def test_responsive_200kb():
    source = big_markdown(200_000)
    gap, card = run_stream(source)
    print(f"largest gap {gap:.0f} ms, longest pump {card.longest_block_ms:.0f} ms")
    assert card.source_text() == source
    assert gap < 500


def test_footer_shows_unknown_cost_only_with_tokens():
    card = MessageCard()
    card.finish(tokens_in=5, tokens_out=2)
    assert "cost unknown" in card.usage_label.text()
    free = MessageCard()
    free.finish(tokens_in=5, tokens_out=2, cost=0)
    assert "$0.0000" in free.usage_label.text()
    assert "cost unknown" not in MessageCard("user", "hi").usage_label.text()
