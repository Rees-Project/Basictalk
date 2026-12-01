"""Tests for file parts in the four provider adapters, and for the Anthropic Files API flow.

Offline. The Anthropic flow runs twice: with a fake client, and with the real SDK
over httpx2.MockTransport, which checks the request headers and bodies. The key
is a fake value.
"""
from __future__ import annotations

import base64
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from app.core import files
from app.core.files import AttachmentError, FileCache, key_scope
from app.core.providers import anthropic_adapter, gemini_adapter, local_adapter, openai_adapter
from app.core.providers import stream_chat as dispatch_stream_chat
from app.core.providers.base import ERROR_BAD_KEY, ERROR_BAD_REQUEST, ProviderError, StreamCancel
from app.core.registry import ModelSpec, load_registry, parse_registry
from app.core.storage import ReplayTurn

FAKE_KEY = "sk-test-FAKE-KEY-0123456789abcdef"
OTHER_KEY = "sk-test-OTHER-KEY-9876543210fedcba"
PDF_BYTES = b"%PDF-1.4\n% fake pdf for tests\n%%EOF\n"
PAST = datetime(2000, 1, 1, tzinfo=timezone.utc)


def image_bytes(width: int = 40, height: int = 30) -> bytes:
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QColor, QImage

    img = QImage(width, height, QImage.Format.Format_RGB32)
    img.fill(QColor("seagreen"))
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG", -1)
    data = bytes(buf.data().data())
    buf.close()
    return data


def make_spec(provider: str, model_id: str, *, vision: bool = True, pdf: bool = True) -> ModelSpec:
    doc: dict[str, Any] = {
        "provider": provider, "id": model_id, "label": f"Test {model_id}",
        "input_per_mtok": 1.0, "output_per_mtok": 2.0, "cache_read_per_mtok": 0.1,
        "cache_write_per_mtok": {}, "price_tiers": [],
        "efforts": ["low", "medium", "high"], "default_effort": "medium",
        "thinking_always_on": True, "vision": vision, "pdf": pdf,
    }
    if provider == "local":
        doc.update({"efforts": ["off"], "default_effort": "off", "off": {},
                    "thinking_always_on": False, "base_url": "http://127.0.0.1:9/v1"})
    return parse_registry(json.dumps({"models": [doc]}), "test-models.json").models[0]


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    return tmp_path


def _write(folder: Path, name: str, data: bytes) -> Path:
    path = folder / name
    path.write_bytes(data)
    return path


# Anthropic: request shapes, no network

ANTHROPIC = make_spec("anthropic", "claude-haiku-5-5")


def test_text_file_becomes_one_fenced_block_before_the_prompt(folder):
    note = _write(folder, "notes.md", b"## Title\nbody\n")
    turns = [ReplayTurn("user", "question", None, files=(note,))]
    params = anthropic_adapter.build_params(turns, ANTHROPIC, system_prompt="", prompt_caching=False,
                                            effort="medium")
    content = params["messages"][0]["content"]
    assert len(content) == 1
    assert content[0]["text"].startswith("File: `notes.md`\n```md\n## Title\nbody\n```\n\n")
    assert content[0]["text"].endswith("question")


def test_pdf_is_an_inline_base64_document_block(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    turns = [ReplayTurn("user", "summarise", None, files=(doc,))]
    content = anthropic_adapter.build_params(turns, ANTHROPIC, system_prompt="", prompt_caching=False,
                                             effort="medium")["messages"][0]["content"]
    assert content[0]["type"] == "document"
    assert content[0]["title"] == "report.pdf"
    assert content[0]["source"]["type"] == "base64"
    assert content[0]["source"]["media_type"] == "application/pdf"
    assert base64.standard_b64decode(content[0]["source"]["data"]) == PDF_BYTES


def test_image_is_an_inline_base64_image_block(folder):
    png = _write(folder, "shot.png", image_bytes())
    turns = [ReplayTurn("user", "what is this", None, files=(png,))]
    content = anthropic_adapter.build_params(turns, ANTHROPIC, system_prompt="", prompt_caching=False,
                                             effort="medium")["messages"][0]["content"]
    assert content[0]["type"] == "image"
    assert content[0]["source"]["media_type"] == "image/png"


def test_a_file_id_replaces_the_inline_data(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    sha = files.prepare(doc).sha256
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    content = anthropic_adapter.build_params(turns, ANTHROPIC, system_prompt="", prompt_caching=False,
                                             effort="medium", file_ids={sha: "file_abc"})["messages"][0]["content"]
    assert content[0]["source"] == {"type": "file", "file_id": "file_abc"}


def test_earlier_image_without_vision_becomes_a_placeholder(folder):
    png = _write(folder, "old.png", image_bytes())
    text_only = make_spec("anthropic", "claude-haiku-5-5", vision=False)
    turns = [
        ReplayTurn("user", "first", None, files=(png,)),
        ReplayTurn("assistant", "ok", None),
        ReplayTurn("user", "second", None),
    ]
    messages = anthropic_adapter.build_params(turns, text_only, system_prompt="", prompt_caching=False,
                                              effort="medium")["messages"]
    first = messages[0]["content"]
    assert all(block["type"] == "text" for block in first)
    assert "[Attached image: old.png" in first[0]["text"]


def test_final_image_without_vision_is_refused_before_any_call(folder):
    png = _write(folder, "new.png", image_bytes())
    text_only = make_spec("anthropic", "claude-haiku-5-5", vision=False)
    client = FakeClient()
    turns = [ReplayTurn("user", "look", None, files=(png,))]
    with pytest.raises(ProviderError) as info:
        anthropic_adapter.stream_chat(turns, spec=text_only, api_key=FAKE_KEY, effort="medium", client=client)
    assert info.value.kind == ERROR_BAD_REQUEST
    assert "cannot read images" in info.value.message
    assert client.messages.calls == [] and client.files.uploads == []


def test_inline_budget_refuses_a_request_that_is_too_large(folder, monkeypatch):
    monkeypatch.setitem(files.INLINE_BUDGET_BYTES, "anthropic", 10)
    doc = _write(folder, "report.pdf", PDF_BYTES)
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    with pytest.raises(ProviderError) as info:
        anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                      client=FakeClient())
    assert info.value.kind == ERROR_BAD_REQUEST
    assert "too large" in info.value.message


def test_a_bad_effort_is_a_value_error_and_reads_no_file(folder):
    turns = [ReplayTurn("user", "q", None, files=(folder / "missing.pdf",))]
    with pytest.raises(ValueError, match="effort"):
        anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="nope",
                                      client=FakeClient())


def test_raw_blocks_of_an_assistant_turn_are_unchanged_next_to_files(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    raw = [{"type": "text", "text": "old answer"}]
    turns = [
        ReplayTurn("user", "first", None, files=(doc,)),
        ReplayTurn("assistant", "old answer", raw),
        ReplayTurn("user", "next", None),
    ]
    messages = anthropic_adapter.build_params(turns, ANTHROPIC, system_prompt="", prompt_caching=False,
                                              effort="medium")["messages"]
    assert messages[1]["content"] == raw


# Anthropic: the upload flow with a fake client

class FakeFiles:
    def __init__(self) -> None:
        self.uploads: list[tuple[str, str, bytes]] = []
        self.list_calls: list[list[str]] = []
        self.live: set[str] = set()
        self.expired: set[str] = set()
        self.before_upload = None  # callable run before each upload
        self.expiries: list[int | None] = []  # expires_in_seconds of each upload
        self.expires_at_by_id: dict = {}  # file ID to a datetime, for the list call
        self.count = 0

    def upload(self, *, file, expires_in_seconds=None):
        if self.before_upload is not None:
            self.before_upload()
        name, data, mime = file
        self.expiries.append(expires_in_seconds)
        self.count += 1
        file_id = f"file_{self.count:03d}"
        self.uploads.append((name, mime, bytes(data)))
        self.live.add(file_id)
        return SimpleNamespace(id=file_id)

    def list(self, *, ids):
        self.list_calls.append(list(ids))
        return [SimpleNamespace(id=i, expires_at=self.expires_at_by_id.get(i, PAST if i in self.expired else None))
                for i in ids if i in self.live]


class FakeStream:
    def __init__(self, events) -> None:
        self._events = events

    def __iter__(self):
        return iter(self._events)

    def close(self) -> None:
        pass


def reply_events() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(type="message_start", message=SimpleNamespace(
            model="claude-haiku-5-5",
            usage=SimpleNamespace(input_tokens=12, cache_read_input_tokens=0,
                                  cache_creation_input_tokens=0, output_tokens=1, cache_creation=None))),
        SimpleNamespace(type="content_block_start", index=0, content_block=SimpleNamespace(type="text", text="")),
        SimpleNamespace(type="content_block_delta", index=0, delta=SimpleNamespace(type="text_delta", text="Hi")),
        SimpleNamespace(type="message_delta", delta=SimpleNamespace(stop_reason="end_turn"),
                        usage=SimpleNamespace(input_tokens=None, cache_read_input_tokens=None,
                                              cache_creation_input_tokens=None, output_tokens=2)),
        SimpleNamespace(type="message_stop"),
    ]


class FakeMessages:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def create(self, **params):
        self.calls.append(params)
        return FakeStream(reply_events())


class FakeClient:
    def __init__(self) -> None:
        self.files = FakeFiles()
        self.messages = FakeMessages()

    def close(self) -> None:
        pass


def _doc_source(client: FakeClient) -> dict[str, Any]:
    return client.messages.calls[-1]["messages"][0]["content"][0]["source"]


def test_first_request_uploads_once_and_caches_the_id(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    cache = FileCache(folder / "files_cache.csv")
    client = FakeClient()
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    result = anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                           client=client, file_cache=cache)
    assert len(client.files.uploads) == 1
    assert client.files.uploads[0][:2] == ("report.pdf", "application/pdf")
    assert _doc_source(client) == {"type": "file", "file_id": "file_001"}
    assert cache.get(files.sha256_hex(PDF_BYTES), "anthropic", key_scope(FAKE_KEY)) == "file_001"
    assert result.text == "Hi" and not result.partial


def test_second_request_reuses_the_listed_id(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    cache = FileCache(folder / "files_cache.csv")
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                  client=FakeClient(), file_cache=cache)
    client = FakeClient()
    client.files.live.add("file_001")  # the server still has the file
    client.files.count = 1
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                  client=client, file_cache=cache)
    assert client.files.uploads == []
    assert client.files.list_calls == [["file_001"]]
    assert _doc_source(client) == {"type": "file", "file_id": "file_001"}


def test_a_changed_key_uploads_once_more(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    cache = FileCache(folder / "files_cache.csv")
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                  client=FakeClient(), file_cache=cache)
    client = FakeClient()
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=OTHER_KEY, effort="medium",
                                  client=client, file_cache=cache)
    assert len(client.files.uploads) == 1
    assert client.files.list_calls == []  # no cached ID for this key, so nothing to list


def test_a_missing_remote_file_causes_one_new_upload(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    cache = FileCache(folder / "files_cache.csv")
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                  client=FakeClient(), file_cache=cache)
    client = FakeClient()  # the server has no file_001
    result = anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                           client=client, file_cache=cache)
    assert len(client.files.uploads) == 1
    assert _doc_source(client) == {"type": "file", "file_id": "file_001"}
    assert cache.get(files.sha256_hex(PDF_BYTES), "anthropic", key_scope(FAKE_KEY)) == "file_001"
    assert not result.partial


def test_an_expired_remote_file_is_treated_as_missing(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    cache = FileCache(folder / "files_cache.csv")
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                  client=FakeClient(), file_cache=cache)
    client = FakeClient()
    client.files.live.add("file_001")
    client.files.expired.add("file_001")
    client.files.count = 1
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                  client=client, file_cache=cache)
    assert len(client.files.uploads) == 1


def test_a_repeated_file_is_uploaded_once(folder):
    first = _write(folder, "a.pdf", PDF_BYTES)
    second = _write(folder, "b.pdf", PDF_BYTES)
    client = FakeClient()
    turns = [ReplayTurn("user", "q", None, files=(first, second))]
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                  client=client, file_cache=FileCache(folder / "c.csv"))
    assert len(client.files.uploads) == 1
    ids = [block["source"]["file_id"] for block in client.messages.calls[-1]["messages"][0]["content"][:2]]
    assert ids == ["file_001", "file_001"]


def test_cancel_during_an_upload_sends_no_message(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    cache = FileCache(folder / "files_cache.csv")
    client = FakeClient()
    cancel = StreamCancel()

    def closed_by_cancel() -> None:
        cancel.cancel()
        raise RuntimeError("connection closed")

    client.files.before_upload = closed_by_cancel
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    result = anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                           cancel=cancel, client=client, file_cache=cache)
    assert result.partial and result.error_kind == "cancelled"
    assert client.messages.calls == []
    assert cache.get(files.sha256_hex(PDF_BYTES), "anthropic", key_scope(FAKE_KEY)) is None


def test_ids_of_finished_uploads_are_kept_when_a_later_upload_fails(folder):
    first = _write(folder, "a.pdf", PDF_BYTES)
    second = _write(folder, "b.pdf", PDF_BYTES + b"second")
    cache = FileCache(folder / "files_cache.csv")
    client = FakeClient()
    calls = {"n": 0}

    def fail_second() -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("upload broke")

    client.files.before_upload = fail_second
    turns = [ReplayTurn("user", "q", None, files=(first, second))]
    with pytest.raises(ProviderError) as info:
        anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                      client=client, file_cache=cache)
    assert info.value.kind == "api_error"
    assert "upload broke" not in info.value.message
    assert cache.get(files.sha256_hex(PDF_BYTES), "anthropic", key_scope(FAKE_KEY)) == "file_001"
    assert client.messages.calls == []


def test_without_a_cache_files_go_inline_and_nothing_is_uploaded(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    client = FakeClient()
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium", client=client)
    assert client.files.uploads == []
    assert _doc_source(client)["type"] == "base64"


def test_usage_and_cost_are_unchanged_by_a_file(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    result = anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                           client=FakeClient(), file_cache=FileCache(folder / "c.csv"))
    assert result.usage.uncached_input == 12
    assert result.usage.output == 2
    assert result.cost_usd == Decimal("0.000016")  # 12 * 1.0 + 2 * 2.0, per million tokens
    assert not result.estimated


# Anthropic: the real SDK over a mock transport

def _file_meta(file_id: str) -> dict[str, Any]:
    return {"id": file_id, "type": "file", "filename": "x", "mime_type": "application/pdf",
            "size_bytes": len(PDF_BYTES), "created_at": "2026-01-01T00:00:00Z",
            "downloadable": False, "expires_at": None}


SSE_REPLY = "".join([
    'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message",'
    '"role":"assistant","model":"claude-haiku-5-5","content":[],"stop_reason":null,"stop_sequence":null,'
    '"usage":{"input_tokens":12,"output_tokens":1,"cache_creation_input_tokens":0,'
    '"cache_read_input_tokens":0}}}\n\n',
    'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
    '"content_block":{"type":"text","text":""}}\n\n',
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    '"delta":{"type":"text_delta","text":"Hi"}}\n\n',
    'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn",'
    '"stop_sequence":null},"usage":{"output_tokens":2}}\n\n',
    'event: message_stop\ndata: {"type":"message_stop"}\n\n',
])


class MockApi:
    """A fake Anthropic server for the real SDK. It records each request."""

    def __init__(self) -> None:
        self.requests: list[httpx2.Request] = []
        self.bodies: list[dict[str, Any]] = []
        self.live: set[str] = set()
        self.count = 0
        self.upload_error: tuple[int, dict[str, Any]] | None = None

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        path = request.url.path
        if request.method == "POST" and path == "/v1/files":
            if self.upload_error is not None:
                status, body = self.upload_error
                return httpx2.Response(status, json=body)
            self.count += 1
            file_id = f"file_{self.count:03d}"
            self.live.add(file_id)
            return httpx2.Response(200, json=_file_meta(file_id))
        if request.method == "GET" and path == "/v1/files":
            ids = request.url.params.get_list("ids[]")
            data = [_file_meta(i) for i in ids if i in self.live]
            return httpx2.Response(200, json={"data": data, "has_more": False, "next_page": None})
        if request.method == "POST" and path == "/v1/messages":
            self.bodies.append(json.loads(request.content))
            return httpx2.Response(200, content=SSE_REPLY.encode("utf-8"),
                                   headers={"content-type": "text/event-stream"})
        return httpx2.Response(404, json={"type": "error", "error": {"type": "not_found_error",
                                                                      "message": "no route"}})


def _real_client(api: MockApi, key: str = FAKE_KEY) -> anthropic.Anthropic:
    return anthropic.Anthropic(
        api_key=key, base_url="https://api.anthropic.com", max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(api)),
    )


def test_real_sdk_upload_sends_no_beta_header_and_the_file(folder):
    doc = _write(folder, "doc.pdf", PDF_BYTES)
    api = MockApi()
    cache = FileCache(folder / "files_cache.csv")
    turns = [ReplayTurn("user", "question", None, files=(doc,))]
    result = anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                           client=_real_client(api), file_cache=cache)
    upload = next(r for r in api.requests if r.method == "POST" and r.url.path == "/v1/files")
    assert "anthropic-beta" not in upload.headers
    assert b'filename="doc.pdf"' in upload.content
    assert b"application/pdf" in upload.content
    message = api.bodies[0]["messages"][0]["content"]
    assert message[0] == {"type": "document", "source": {"type": "file", "file_id": "file_001"},
                          "title": "doc.pdf"}
    assert result.text == "Hi"


def test_real_sdk_second_request_lists_the_id_and_uploads_nothing(folder):
    doc = _write(folder, "doc.pdf", PDF_BYTES)
    api = MockApi()
    cache = FileCache(folder / "files_cache.csv")
    turns = [ReplayTurn("user", "question", None, files=(doc,))]
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                  client=_real_client(api), file_cache=cache)
    api.requests.clear()
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                  client=_real_client(api), file_cache=cache)
    methods = [(r.method, r.url.path) for r in api.requests]
    assert ("POST", "/v1/files") not in methods
    assert ("GET", "/v1/files") in methods
    assert api.bodies[-1]["messages"][0]["content"][0]["source"] == {"type": "file", "file_id": "file_001"}


def test_real_sdk_refused_upload_gives_a_key_free_error(folder):
    doc = _write(folder, "doc.pdf", PDF_BYTES)
    api = MockApi()
    api.upload_error = (401, {"type": "error", "error": {"type": "authentication_error",
                                                         "message": f"invalid key {FAKE_KEY}"}})
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    with pytest.raises(ProviderError) as info:
        anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                      client=_real_client(api), file_cache=FileCache(folder / "c.csv"))
    assert info.value.kind == ERROR_BAD_KEY
    assert FAKE_KEY not in info.value.message


def test_real_sdk_bad_request_detail_has_the_key_removed(folder):
    doc = _write(folder, "doc.pdf", PDF_BYTES)
    api = MockApi()
    api.upload_error = (400, {"type": "error", "error": {"type": "invalid_request_error",
                                                         "message": f"bad file, key {FAKE_KEY}"}})
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    with pytest.raises(ProviderError) as info:
        anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                      client=_real_client(api), file_cache=FileCache(folder / "c.csv"))
    assert info.value.kind == ERROR_BAD_REQUEST
    assert "[key removed]" in info.value.message
    assert FAKE_KEY not in info.value.message


# OpenAI

OPENAI = make_spec("openai", "gpt-test")


def test_openai_image_and_pdf_are_input_parts_after_the_text(folder):
    png = _write(folder, "shot.png", image_bytes())
    doc = _write(folder, "report.pdf", PDF_BYTES)
    turns = [ReplayTurn("user", "compare", None, files=(png, doc))]
    items = openai_adapter.build_params(turns, OPENAI, system_prompt="", prompt_caching=False,
                                        effort="medium")["input"]
    content = items[0]["content"]
    assert content[0] == {"type": "input_text", "text": "compare"}
    assert content[1]["type"] == "input_image"
    assert content[1]["image_url"].startswith("data:image/png;base64,")
    assert content[1]["detail"] == "auto"
    assert content[2] == {"type": "input_file", "filename": "report.pdf",
                          "file_data": "data:application/pdf;base64," + base64.b64encode(PDF_BYTES).decode()}


def test_openai_text_file_is_fenced_text(folder):
    code = _write(folder, "tool.py", b"print(1)\n")
    turns = [ReplayTurn("user", "why", None, files=(code,))]
    items = openai_adapter.build_params(turns, OPENAI, system_prompt="", prompt_caching=False,
                                        effort="medium")["input"]
    assert items[0]["content"][0]["text"].startswith("File: `tool.py`\n```py\nprint(1)\n")


def test_openai_earlier_pdf_without_support_becomes_a_placeholder(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    no_pdf = make_spec("openai", "gpt-test", pdf=False)
    turns = [ReplayTurn("user", "first", None, files=(doc,)), ReplayTurn("assistant", "ok", None),
             ReplayTurn("user", "second", None)]
    items = openai_adapter.build_params(turns, no_pdf, system_prompt="", prompt_caching=False,
                                        effort="medium")["input"]
    assert "[Attached PDF: report.pdf" in items[0]["content"][0]["text"]
    assert all(part["type"] != "input_file" for part in items[0]["content"])


def test_openai_final_image_without_vision_is_refused(folder):
    png = _write(folder, "shot.png", image_bytes())
    turns = [ReplayTurn("user", "look", None, files=(png,))]
    no_vision = make_spec("openai", "gpt-test", vision=False)
    with pytest.raises(ProviderError) as info:
        openai_adapter.stream_chat(turns, spec=no_vision, api_key=FAKE_KEY, effort="medium")
    assert info.value.kind == ERROR_BAD_REQUEST
    assert "cannot read images" in info.value.message


def test_openai_inline_budget_is_enforced(folder, monkeypatch):
    monkeypatch.setitem(files.INLINE_BUDGET_BYTES, "openai", 10)
    doc = _write(folder, "report.pdf", PDF_BYTES)
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    with pytest.raises(ProviderError) as info:
        openai_adapter.stream_chat(turns, spec=OPENAI, api_key=FAKE_KEY, effort="medium")
    assert "OpenAI" in info.value.message


# Gemini

GEMINI = make_spec("google", "gemini-test")


def test_gemini_image_and_pdf_are_inline_parts_then_text(folder):
    png = _write(folder, "shot.png", image_bytes())
    doc = _write(folder, "report.pdf", PDF_BYTES)
    turns = [ReplayTurn("user", "compare", None, files=(png, doc))]
    parts = gemini_adapter.build_params(turns, GEMINI, system_prompt="", prompt_caching=False,
                                        effort="medium")["contents"][0].parts
    assert parts[0].inline_data.mime_type == "image/png"
    assert parts[1].inline_data.mime_type == "application/pdf"
    assert parts[1].inline_data.data == PDF_BYTES
    assert parts[2].text == "compare"


def test_gemini_text_file_is_fenced_text_part(folder):
    code = _write(folder, "tool.ts", b"let x = 1;\n")
    turns = [ReplayTurn("user", "why", None, files=(code,))]
    parts = gemini_adapter.build_params(turns, GEMINI, system_prompt="", prompt_caching=False,
                                        effort="medium")["contents"][0].parts
    assert parts[0].text.startswith("File: `tool.ts`\n```ts\n")


def test_gemini_budget_names_gemini(folder, monkeypatch):
    monkeypatch.setitem(files.INLINE_BUDGET_BYTES, "google", 10)
    doc = _write(folder, "report.pdf", PDF_BYTES)
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    with pytest.raises(ProviderError) as info:
        gemini_adapter.stream_chat(turns, spec=GEMINI, api_key=FAKE_KEY, effort="medium")
    assert "Gemini" in info.value.message


# Local servers

LOCAL = make_spec("local", "local-test")


def test_local_image_is_an_image_url_part_after_the_text(folder):
    png = _write(folder, "shot.png", image_bytes())
    turns = [ReplayTurn("user", "what", None, files=(png,))]
    messages = local_adapter.build_params(turns, LOCAL, system_prompt="", effort="off")["messages"]
    content = messages[0]["content"]
    assert content[0] == {"type": "text", "text": "what"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_local_pdf_is_refused_for_the_final_message(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    turns = [ReplayTurn("user", "read", None, files=(doc,))]
    with pytest.raises(ProviderError) as info:
        local_adapter.stream_chat(turns, spec=make_spec("local", "local-test", pdf=True),
                                  api_key="", effort="off")
    assert info.value.kind == ERROR_BAD_REQUEST
    assert "cannot read PDF" in info.value.message


def test_local_earlier_pdf_becomes_a_placeholder(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    turns = [ReplayTurn("user", "first", None, files=(doc,)), ReplayTurn("assistant", "ok", None),
             ReplayTurn("user", "second", None)]
    messages = local_adapter.build_params(turns, LOCAL, system_prompt="", effort="off")["messages"]
    assert "[Attached PDF: report.pdf" in messages[0]["content"][0]["text"]


def test_local_text_only_stays_a_plain_string(folder):
    turns = [ReplayTurn("user", "hi", None)]
    messages = local_adapter.build_params(turns, LOCAL, system_prompt="", effort="off")["messages"]
    assert messages == [{"role": "user", "content": "hi"}]


# Dispatch

def test_dispatch_accepts_the_file_cache_keyword():
    import inspect

    assert "file_cache" in inspect.signature(dispatch_stream_chat).parameters


def test_missing_attachment_is_a_clear_error_for_the_user(folder):
    turns = [ReplayTurn("user", "q", None, files=(folder / "gone.pdf",))]
    with pytest.raises(ProviderError) as info:
        openai_adapter.stream_chat(turns, spec=OPENAI, api_key=FAKE_KEY, effort="medium")
    assert info.value.kind == ERROR_BAD_REQUEST
    assert "missing" in info.value.message


def test_attachment_error_is_a_value_error_for_callers_that_expect_one(folder):
    assert issubclass(AttachmentError, ValueError)


# Vendor flags of the real models.json (item 1)

MODELS_JSON = Path(__file__).resolve().parents[1] / "app" / "models.json"
# (vision, pdf) per model ID, from the vendor model and feature pages named in the report.
# OpenAI PDF input is False: the vendor pages do not state it for these models.
PINNED_FLAGS = {
    "claude-sonnet-5-5": (True, True),
    "claude-opus-5-5": (True, True),
    "claude-haiku-5-5": (True, True),
    "claude-fable-5-2": (True, True),
    "gpt-6.2-sol": (True, False),
    "gpt-6.2-astra": (True, False),
    "gpt-6-luna": (True, False),
    "gemini-4-neon": (True, True),
    "gemini-4-hydrogen": (True, True),
    "gemma4": (False, False),
}
CLOUD_SPECS = [spec for spec in load_registry(MODELS_JSON).models if spec.provider != "local"]
EXPECTED_IMAGE = {"anthropic": "image", "openai": "input_image", "google": "image/png"}
EXPECTED_PDF = {"anthropic": "document", "openai": "input_file", "google": "application/pdf"}


def test_real_models_json_flags_match_the_pinned_vendor_facts():
    registry = load_registry(MODELS_JSON)
    assert {spec.id for spec in registry.models} == set(PINNED_FLAGS)
    for spec in registry.models:
        assert (spec.vision, spec.pdf) == PINNED_FLAGS[spec.id], spec.id


def _cloud_request(spec: ModelSpec, turns: list[ReplayTurn]) -> Any:
    options = dict(system_prompt="", prompt_caching=False, effort=spec.default_effort)
    if spec.provider == anthropic_adapter.PROVIDER:
        return anthropic_adapter.build_params(turns, spec, **options)
    if spec.provider == openai_adapter.PROVIDER:
        return openai_adapter.build_params(turns, spec, **options)
    return gemini_adapter.build_params(turns, spec, **options)


def _sent_types(spec: ModelSpec, request: Any) -> set[str]:
    if spec.provider == anthropic_adapter.PROVIDER:
        return {block["type"] for block in request["messages"][0]["content"]}
    if spec.provider == openai_adapter.PROVIDER:
        return {part["type"] for part in request["input"][0]["content"]}
    return {part.inline_data.mime_type for part in request["contents"][0].parts if part.inline_data}


@pytest.mark.parametrize("spec", [s for s in CLOUD_SPECS if s.vision], ids=lambda s: s.id)
def test_cloud_model_with_vision_builds_an_image_request(folder, spec):
    png = _write(folder, "shot.png", image_bytes())
    request = _cloud_request(spec, [ReplayTurn("user", "what is this", None, files=(png,))])
    assert EXPECTED_IMAGE[spec.provider] in _sent_types(spec, request)


@pytest.mark.parametrize("spec", [s for s in CLOUD_SPECS if s.pdf], ids=lambda s: s.id)
def test_cloud_model_with_pdf_builds_a_pdf_request(folder, spec):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    request = _cloud_request(spec, [ReplayTurn("user", "summarise", None, files=(doc,))])
    assert EXPECTED_PDF[spec.provider] in _sent_types(spec, request)


# Cache problems never stop a send (item 4)

def test_a_cache_failure_does_not_stop_the_send(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    broken_cache = folder / "files_cache.csv"
    broken_cache.mkdir()  # every cache read and write fails
    client = FakeClient()
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    result = anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                           client=client, file_cache=FileCache(broken_cache))
    assert result.text == "Hi" and not result.partial
    assert len(client.files.uploads) == 1
    assert client.messages.calls


# One upload per (SHA-256, scope) at a time (item 5)

def _hold_first_upload(client: FakeClient, *, fail: bool = False):
    """Hold the first upload until the test releases it. Return the event, the release and the call list."""
    entered, release, calls = threading.Event(), threading.Event(), []

    def hook() -> None:
        calls.append(1)
        if len(calls) == 1:
            entered.set()
            release.wait(5)
            if fail:
                raise RuntimeError("upload broke")

    client.files.before_upload = hook
    return entered, release, calls


def _run_in_thread(results: dict, name: str, turns, cache, client, cancel=None) -> threading.Thread:
    def run() -> None:
        try:
            results[name] = anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY,
                                                          effort="medium", cancel=cancel, client=client,
                                                          file_cache=cache)
        except Exception as exc:  # the test checks the error type
            results[name] = exc

    thread = threading.Thread(target=run)
    thread.start()
    return thread


def test_two_chats_upload_a_shared_file_once(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    cache = FileCache(folder / "files_cache.csv")
    client = FakeClient()
    entered, release, calls = _hold_first_upload(client)
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    results: dict = {}
    first = _run_in_thread(results, "first", turns, cache, client)
    assert entered.wait(5)
    second = _run_in_thread(results, "second", turns, cache, client)
    time.sleep(0.3)  # give the second chat time to reach the lock
    release.set()
    first.join(10)
    second.join(10)
    assert len(calls) == 1
    assert len(client.files.uploads) == 1
    assert results["first"].text == "Hi" and results["second"].text == "Hi"


def test_a_cancelled_waiter_stops_without_waiting_for_the_upload(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    cache = FileCache(folder / "files_cache.csv")
    client = FakeClient()
    entered, release, calls = _hold_first_upload(client)
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    results: dict = {}
    first = _run_in_thread(results, "first", turns, cache, client)
    assert entered.wait(5)
    cancel = StreamCancel()
    second = _run_in_thread(results, "second", turns, cache, client, cancel=cancel)
    time.sleep(0.3)
    cancel.cancel()
    second.join(2)  # the waiter must stop well before the held upload ends
    assert not second.is_alive()
    release.set()
    first.join(10)
    assert len(calls) == 1
    assert results["second"].partial and results["second"].error_kind == "cancelled"


def test_a_failed_upload_lets_a_waiting_chat_try(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    cache = FileCache(folder / "files_cache.csv")
    client = FakeClient()
    entered, release, calls = _hold_first_upload(client, fail=True)
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    results: dict = {}
    first = _run_in_thread(results, "first", turns, cache, client)
    assert entered.wait(5)
    second = _run_in_thread(results, "second", turns, cache, client)
    time.sleep(0.3)
    release.set()
    first.join(10)
    second.join(10)
    assert isinstance(results["first"], ProviderError)
    assert results["second"].text == "Hi"
    assert len(client.files.uploads) == 1


# Upload expiry (item 3)

THIRTY_DAYS = 30 * 24 * 60 * 60


def test_each_upload_sets_a_30_day_expiry(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    client = FakeClient()
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                  client=client, file_cache=FileCache(folder / "c.csv"))
    assert client.files.expiries == [THIRTY_DAYS] == [2592000]
    assert 3600 <= THIRTY_DAYS <= 7776000  # the range of the Files API


def test_real_sdk_upload_sends_the_expiry_field(folder):
    doc = _write(folder, "doc.pdf", PDF_BYTES)
    api = MockApi()
    turns = [ReplayTurn("user", "question", None, files=(doc,))]
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                  client=_real_client(api), file_cache=FileCache(folder / "c.csv"))
    upload = next(r for r in api.requests if r.method == "POST" and r.url.path == "/v1/files")
    assert b'name="expires_in_seconds"' in upload.content
    assert b"2592000" in upload.content


def _cache_with(folder, doc):
    cache = FileCache(folder / "files_cache.csv")
    anthropic_adapter.stream_chat([ReplayTurn("user", "q", None, files=(doc,))], spec=ANTHROPIC,
                                  api_key=FAKE_KEY, effort="medium", client=FakeClient(), file_cache=cache)
    return cache


def test_a_file_that_expires_within_the_margin_is_uploaded_again(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    cache = _cache_with(folder, doc)
    client = FakeClient()
    client.files.live.add("file_001")
    client.files.count = 1
    client.files.expires_at_by_id["file_001"] = datetime.now(timezone.utc) + timedelta(hours=1)
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                  client=client, file_cache=cache)
    assert len(client.files.uploads) == 1
    assert _doc_source(client) == {"type": "file", "file_id": "file_002"}


def test_a_file_that_expires_after_the_margin_is_reused(folder):
    doc = _write(folder, "report.pdf", PDF_BYTES)
    cache = _cache_with(folder, doc)
    client = FakeClient()
    client.files.live.add("file_001")
    client.files.count = 1
    client.files.expires_at_by_id["file_001"] = datetime.now(timezone.utc) + timedelta(days=10)
    turns = [ReplayTurn("user", "q", None, files=(doc,))]
    anthropic_adapter.stream_chat(turns, spec=ANTHROPIC, api_key=FAKE_KEY, effort="medium",
                                  client=client, file_cache=cache)
    assert client.files.uploads == []
    assert _doc_source(client) == {"type": "file", "file_id": "file_001"}
