from app.core.providers.anthropic_adapter import _replayable

SIGNED = {"type": "thinking", "thinking": "a", "signature": "s"}
TEXT = {"type": "text", "text": "hi"}


def test_complete_blocks_stay_unchanged():
    redacted = {"type": "redacted_thinking", "data": "d"}
    assert _replayable([SIGNED, redacted, TEXT]) == [SIGNED, redacted, TEXT]


def test_unsigned_thinking_is_dropped():
    unsigned = {"type": "thinking", "thinking": "cut", "signature": ""}
    assert _replayable([unsigned, TEXT]) == [TEXT]
    assert _replayable([unsigned]) is None


def test_signed_thinking_with_empty_text_stays():
    hidden = {"type": "thinking", "thinking": "", "signature": "s"}
    assert _replayable([hidden, TEXT]) == [hidden, TEXT]


def test_empty_text_is_dropped():
    assert _replayable([TEXT, {"type": "text", "text": " "}]) == [TEXT]
    assert _replayable([SIGNED, {"type": "text", "text": ""}]) is None
