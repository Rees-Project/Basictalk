"""Tests for app/core/files.py: content checks, fences, safe copies, images and the file cache.

Offline. Images are made with QtGui. The data folder is a temporary folder.
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import pytest

from app.core import files
from app.core.files import (
    BAD_ENCODING,
    MISSING,
    NO_PDF,
    NO_VISION,
    TOO_LARGE,
    UNSAFE,
    UNSUPPORTED,
    AttachmentError,
    AttachmentStore,
    FileCache,
    classify_bytes,
    fenced_text,
    key_scope,
    prepare,
    safe_name,
)
from app.core.storage import InvalidConversationIdError, check_file_name

FAKE_KEY = "sk-test-FAKE-KEY-0123456789abcdef"
CONV = "2026-01-02_0304_abcd"
PDF_BYTES = b"%PDF-1.4\n% fake pdf for tests\n%%EOF\n"


def image_bytes(width: int, height: int, fmt: str = "PNG") -> bytes:
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QColor, QImage

    img = QImage(width, height, QImage.Format.Format_RGB32)
    img.fill(QColor("steelblue"))
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    assert img.save(buf, fmt, 90 if fmt == "JPEG" else -1)
    data = bytes(buf.data().data())
    buf.close()
    return data


def decoded_size(data: bytes) -> tuple[int, int]:
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QImageReader

    buf = QBuffer()
    buf.setData(QByteArray(data))
    buf.open(QIODevice.OpenModeFlag.ReadOnly)
    size = QImageReader(buf).size()
    return size.width(), size.height()


@pytest.fixture
def store(tmp_path: Path) -> AttachmentStore:
    return AttachmentStore(tmp_path / "data")


# Classification by content

@pytest.mark.parametrize("data, kind, mime", [
    (image_bytes(8, 8, "PNG"), "image", "image/png"),
    (image_bytes(8, 8, "JPEG"), "image", "image/jpeg"),
    (image_bytes(8, 8, "WEBP"), "image", "image/webp"),
    (PDF_BYTES, "pdf", "application/pdf"),
])
def test_binary_types_are_found_by_content(data, kind, mime):
    assert classify_bytes(data, "file.bin") == (kind, mime)


def test_extension_does_not_decide_the_type():
    assert classify_bytes(image_bytes(8, 8, "PNG"), "photo.jpg") == ("image", "image/png")


def test_code_and_plain_text_are_text():
    assert classify_bytes(b"print('hi')\n", "tool.py")[0] == "text"
    assert classify_bytes(b"plain words", "notes.xyz")[0] == "text"


def test_png_extension_with_text_content_is_refused():
    with pytest.raises(AttachmentError) as info:
        classify_bytes(b"not a picture", "fake.png")
    assert info.value.kind == UNSUPPORTED


def test_gif_is_refused_with_a_clear_message():
    with pytest.raises(AttachmentError, match="GIF is not supported") as info:
        classify_bytes(b"GIF89a" + b"\x01\x00" * 4, "anim.gif")
    assert info.value.kind == UNSUPPORTED


def test_binary_without_known_type_is_refused():
    with pytest.raises(AttachmentError) as info:
        classify_bytes(b"\x00\x01\x02\x03", "blob.bin")
    assert info.value.kind == UNSUPPORTED


def test_utf16_text_is_refused_with_utf8_hint():
    with pytest.raises(AttachmentError, match="UTF-8") as info:
        classify_bytes("hello".encode("utf-16"), "a.txt")
    assert info.value.kind == BAD_ENCODING


def test_invalid_utf8_is_refused():
    with pytest.raises(AttachmentError) as info:
        classify_bytes(b"abc\x80def", "a.txt")
    assert info.value.kind == BAD_ENCODING


def test_multibyte_character_across_4096_bytes_is_valid_text():
    body = ("a" * 4095 + "\u20ac" + "b" * 100).encode("utf-8")
    assert classify_bytes(body, "big.xyz") == ("text", "text/plain")


# Fences

def test_fence_is_longer_than_any_backtick_run_in_the_body():
    body = "before\n```\ninside\n`````\nafter\n"
    text = fenced_text("readme.md", "md", body)
    fence = text.split("\n")[1].removesuffix("md")
    assert fence == "``````"  # 5 backticks in the body, so 6 here
    assert text.split("\n")[-1] == fence
    assert not any(line.startswith(fence) for line in body.split("\n"))


def test_fence_cannot_be_closed_by_a_line_inside_the_body():
    body = "```\n````\n"
    text = fenced_text("x.md", "md", body)
    lines = text.split("\n")
    assert lines[-1] == "`````"
    assert lines.count("`````") == 1  # only the closing fence is a bare 5-backtick line
    assert lines[1] == "`````md"


def test_label_keeps_backticks_out_of_the_inline_code():
    text = fenced_text("a`b.md", "md", "x")
    assert text.startswith("File: `a_b.md`\n")


def test_text_is_never_cut(store, tmp_path):
    body = "line of text\n" * 3000  # 39 KB, below the cap
    src = tmp_path / "long.txt"
    src.write_bytes(body.encode("utf-8"))  # bytes: no newline translation on Windows
    item = prepare(store.stage(src, CONV).path)
    assert item.text == body
    assert body.rstrip("\n") in fenced_text(item.name, item.lang, item.text)


def test_fence_language_comes_from_the_extension(store, tmp_path):
    src = tmp_path / "tool.PY"
    src.write_text("x = 1\n", encoding="utf-8")
    stored = store.stage(src, CONV)
    assert prepare(stored.path).lang == "py"


# Safe names

@pytest.mark.parametrize("original, expected", [
    ("..\\..\\keys.dat", "keys.dat"),
    ("C:/work/y.png", "y.png"),
    ("CON.txt", "_CON.txt"),
    ("a:b?.txt", "a_b_.txt"),
    ("...", "file"),
])
def test_safe_name_removes_paths_and_bad_parts(original, expected):
    assert safe_name(original) == expected


def test_safe_name_is_cut_and_keeps_the_extension():
    name = safe_name("x" * 300 + ".png")
    assert len(name) <= 200
    assert name.endswith(".png")
    check_file_name(name)


@pytest.mark.parametrize("bad", ["..", ".", "a/b", "a\\b", "x:y", "CON", "x.", "a\x01b", "", "y "])
def test_storage_refuses_unsafe_file_names(bad):
    with pytest.raises(ValueError):
        check_file_name(bad)


# Store: copy, links, errors

def test_stage_copies_the_file_with_a_unique_name(store, tmp_path):
    src = tmp_path / "photo.png"
    src.write_bytes(image_bytes(40, 30))
    first = store.stage(src, CONV)
    second = store.stage(src, CONV)
    assert first.name == "photo.png"
    assert second.name == "photo-2.png"
    assert first.path == store.attach_root / CONV / "photo.png"
    assert first.path.read_bytes() == src.read_bytes()
    assert first.sha256 == files.sha256_hex(first.path.read_bytes())


def test_stage_refuses_a_bad_conversation_id(store, tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("x", encoding="utf-8")
    with pytest.raises(InvalidConversationIdError):
        store.stage(src, "../escape")


def test_stage_refuses_a_symbolic_link(store, tmp_path):
    target = tmp_path / "real.txt"
    target.write_text("secret", encoding="utf-8")
    link = tmp_path / "link.txt"
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("creating a symbolic link needs a privilege on this PC")
    with pytest.raises(AttachmentError) as info:
        store.stage(link, CONV)
    assert info.value.kind == UNSAFE


@pytest.mark.skipif(sys.platform != "win32", reason="junctions are a Windows feature")
def test_stage_refuses_a_junction_as_the_conversation_folder(store, tmp_path):
    import _winapi

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    store.attach_root.mkdir(parents=True)
    _winapi.CreateJunction(str(elsewhere), str(store.attach_root / CONV))
    src = tmp_path / "a.txt"
    src.write_text("x", encoding="utf-8")
    with pytest.raises(AttachmentError) as info:
        store.stage(src, CONV)
    assert info.value.kind == UNSAFE
    assert list(elsewhere.iterdir()) == []


def test_stage_reports_a_missing_file(store, tmp_path):
    with pytest.raises(AttachmentError) as info:
        store.stage(tmp_path / "none.png", CONV)
    assert info.value.kind == MISSING


def test_stage_refuses_text_over_the_cap(store, tmp_path):
    src = tmp_path / "big.txt"
    src.write_text("x" * (files.MAX_TEXT_BYTES + 1), encoding="utf-8")
    with pytest.raises(AttachmentError) as info:
        store.stage(src, CONV)
    assert info.value.kind == TOO_LARGE
    assert "500 KB" in str(info.value)


def test_stage_refuses_a_pdf_over_the_cap(store, tmp_path, monkeypatch):
    monkeypatch.setattr(files, "MAX_PDF_BYTES", 10)
    src = tmp_path / "doc.pdf"
    src.write_bytes(PDF_BYTES)
    with pytest.raises(AttachmentError) as info:
        store.stage(src, CONV)
    assert info.value.kind == TOO_LARGE


def test_stage_refuses_a_file_that_is_not_its_extension(store, tmp_path):
    src = tmp_path / "doc.pdf"
    src.write_bytes(b"plain text, not a PDF")
    with pytest.raises(AttachmentError) as info:
        store.stage(src, CONV)
    assert info.value.kind == UNSUPPORTED


# Images

def test_large_image_is_resized_on_store(store, tmp_path):
    src = tmp_path / "screen.png"
    src.write_bytes(image_bytes(3000, 1000))
    stored = store.stage(src, CONV)
    width, height = decoded_size(stored.path.read_bytes())
    assert width == files.MAX_IMAGE_EDGE_PX
    assert height in (522, 523)  # 1000 * 1568 / 3000, with rounding
    assert stored.mime_type == "image/png"


def test_small_image_is_stored_unchanged(store, tmp_path):
    original = image_bytes(200, 100)
    src = tmp_path / "small.png"
    src.write_bytes(original)
    assert store.stage(src, CONV).path.read_bytes() == original


def test_large_jpeg_stays_jpeg(store, tmp_path):
    src = tmp_path / "photo.jpg"
    src.write_bytes(image_bytes(3000, 1000, "JPEG"))
    stored = store.stage(src, CONV)
    assert stored.mime_type == "image/jpeg"
    assert stored.path.read_bytes()[:3] == b"\xff\xd8\xff"


def test_large_webp_is_stored_as_png(store, tmp_path):
    src = tmp_path / "shot.webp"
    src.write_bytes(image_bytes(3000, 1000, "WEBP"))
    stored = store.stage(src, CONV)
    assert stored.mime_type == "image/png"
    assert max(decoded_size(stored.path.read_bytes())) == files.MAX_IMAGE_EDGE_PX


def test_unreadable_image_is_refused(store, tmp_path):
    src = tmp_path / "broken.png"
    src.write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage" * 20)
    with pytest.raises(AttachmentError) as info:
        store.stage(src, CONV)
    assert info.value.kind == UNSUPPORTED


def test_too_many_pixels_is_refused(store, tmp_path, monkeypatch):
    monkeypatch.setattr(files, "MAX_IMAGE_PIXELS", 100)
    src = tmp_path / "small.png"
    src.write_bytes(image_bytes(20, 20))
    with pytest.raises(AttachmentError) as info:
        store.stage(src, CONV)
    assert info.value.kind == TOO_LARGE


def test_image_still_too_large_after_resize_is_refused(store, tmp_path, monkeypatch):
    monkeypatch.setattr(files, "MAX_IMAGE_BYTES", 1000)
    src = tmp_path / "noise.png"
    src.write_bytes(image_bytes(1200, 1200))
    with pytest.raises(AttachmentError) as info:
        store.stage(src, CONV)
    assert info.value.kind == TOO_LARGE
    assert "too large after" in str(info.value)


def test_clipboard_image_is_saved_as_png(store):
    from PySide6.QtGui import QColor, QImage

    img = QImage(2000, 500, QImage.Format.Format_RGB32)
    img.fill(QColor("white"))
    stored = store.save_clipboard_image(img, CONV)
    assert stored.name == "snip.png"
    assert stored.mime_type == "image/png"
    assert max(decoded_size(stored.path.read_bytes())) == files.MAX_IMAGE_EDGE_PX


def test_empty_clipboard_image_is_refused(store):
    from PySide6.QtGui import QImage

    with pytest.raises(AttachmentError) as info:
        store.save_clipboard_image(QImage(), CONV)
    assert info.value.kind == UNSUPPORTED


def test_model_capability_errors_name_the_model():
    from app.core.registry import ModelSpec, Prices

    spec = ModelSpec(provider="openai", id="m", label="Test Model", prices=Prices(0, 0, 0, {}),
                     price_tiers=(), efforts=("off",), default_effort="off", off_request={},
                     thinking_always_on=False, base_url=None)
    assert files._model_problem(spec, "image", True)[0] == NO_VISION
    assert files._model_problem(spec, "pdf", True)[0] == NO_PDF
    assert "Test Model" in files._model_problem(spec, "image", True)[1]


# Cache

ABC = "ab" * 32  # a SHA-256 shaped value: 64 hex characters
SCOPE_S = "cd" * 16  # a key scope shaped value: 32 hex characters


def test_cache_put_get_invalidate(tmp_path):
    cache = FileCache(tmp_path / "files_cache.csv")
    scope = key_scope(FAKE_KEY)
    assert cache.get(ABC, "anthropic", scope) is None
    cache.put(ABC, "f.pdf", "anthropic", scope, "file_1")
    assert cache.get(ABC, "anthropic", scope) == "file_1"
    cache.put(ABC, "f.pdf", "anthropic", scope, "file_2")
    assert cache.get(ABC, "anthropic", scope) == "file_2"
    cache.invalidate(ABC, "anthropic", scope)
    assert cache.get(ABC, "anthropic", scope) is None


def test_cache_rows_are_scoped_by_key_and_provider(tmp_path):
    cache = FileCache(tmp_path / "files_cache.csv")
    cache.put(ABC, "f.pdf", "anthropic", key_scope(FAKE_KEY), "file_1")
    assert cache.get(ABC, "anthropic", key_scope(FAKE_KEY + "x")) is None
    assert cache.get(ABC, "openai", key_scope(FAKE_KEY)) is None


def test_cache_file_is_created_on_first_write_only(tmp_path):
    path = tmp_path / "sub" / "files_cache.csv"
    cache = FileCache(path)
    assert not path.exists()
    assert cache.get(ABC, "anthropic", SCOPE_S) is None
    assert not path.exists()
    cache.put(ABC, "f", "anthropic", SCOPE_S, "file_1")
    assert path.exists()


def test_cache_never_stores_the_key(tmp_path):
    path = tmp_path / "files_cache.csv"
    FileCache(path).put(ABC, "f.pdf", "anthropic", key_scope(FAKE_KEY), "file_1")
    text = path.read_text(encoding="utf-8")
    assert FAKE_KEY not in text
    assert key_scope(FAKE_KEY) in text


def test_two_cache_objects_share_one_lock_and_keep_all_rows(tmp_path):
    path = tmp_path / "files_cache.csv"
    first, second = FileCache(path), FileCache(path)
    scope = key_scope(FAKE_KEY)
    threads = [
        threading.Thread(target=(first if i % 2 else second).put,
                         args=(f"{i:064x}", "f", "anthropic", scope, f"file_{i}"))
        for i in range(30)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for i in range(30):
        assert first.get(f"{i:064x}", "anthropic", scope) == f"file_{i}"


def test_damaged_cache_file_reads_as_empty(tmp_path):
    path = tmp_path / "files_cache.csv"
    path.write_bytes(b"\xff\xfe\x00bad")
    cache = FileCache(path)
    assert cache.get(ABC, "anthropic", SCOPE_S) is None
    cache.put(ABC, "f", "anthropic", SCOPE_S, "file_1")
    assert cache.get(ABC, "anthropic", SCOPE_S) == "file_1"


def test_key_scope_is_stable_short_and_needs_a_key():
    assert key_scope(FAKE_KEY) == key_scope(FAKE_KEY)
    assert key_scope(FAKE_KEY) != key_scope(FAKE_KEY + "2")
    assert len(key_scope(FAKE_KEY)) == 32
    with pytest.raises(ValueError):
        key_scope("")


# Earlier messages keep the chat going (item 3)

def _model(vision: bool = True, pdf: bool = True):
    from app.core.registry import ModelSpec, Prices

    return ModelSpec(provider="openai", id="m", label="Test Model", prices=Prices(0, 0, 0, {}),
                     price_tiers=(), efforts=("off",), default_effort="off", off_request={},
                     thinking_always_on=False, base_url=None, vision=vision, pdf=pdf)


EARLIER_PROBLEMS = [
    ("x.pdf", b"GIF89a" + b"\x00" * 20, UNSUPPORTED, "The file type is not supported"),
    ("big.txt", b"a" * (files.MAX_TEXT_BYTES + 1), TOO_LARGE, "The file is too large"),
    ("utf16.txt", b"\xff\xfe" + "hi".encode("utf-16-le"), BAD_ENCODING, "The text is not UTF-8"),
]


@pytest.mark.parametrize("name, data, kind, reason", EARLIER_PROBLEMS)
def test_earlier_bad_file_becomes_a_placeholder_that_names_it(tmp_path, name, data, kind, reason):
    doc = tmp_path / name
    doc.write_bytes(data)
    parts = files.message_parts([doc], _model(), final=False)
    assert parts[0].text == f"[Attached file: {name}. {reason}, so it was not sent.]"


@pytest.mark.parametrize("name, data, kind, reason", EARLIER_PROBLEMS)
def test_final_bad_file_still_raises(tmp_path, name, data, kind, reason):
    doc = tmp_path / name
    doc.write_bytes(data)
    with pytest.raises(AttachmentError) as info:
        files.message_parts([doc], _model(), final=True)
    assert info.value.kind == kind


def test_earlier_missing_file_becomes_a_placeholder(tmp_path):
    parts = files.message_parts([tmp_path / "gone.md"], _model(), final=False)
    assert parts[0].text == "[Attached file: gone.md. The file is missing, so it was not sent.]"


def test_final_missing_file_still_raises(tmp_path):
    with pytest.raises(AttachmentError) as info:
        files.message_parts([tmp_path / "gone.md"], _model(), final=True)
    assert info.value.kind == MISSING


def test_earlier_unreadable_file_becomes_a_placeholder(tmp_path, monkeypatch):
    doc = tmp_path / "locked.md"
    doc.write_text("hello", encoding="utf-8")
    original = Path.read_bytes

    def refuse(self):
        if self.name == "locked.md":
            raise PermissionError("locked by another program")
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", refuse)
    parts = files.message_parts([doc], _model(), final=False)
    assert parts[0].text == "[Attached file: locked.md. The file cannot be read, so it was not sent.]"


def test_final_unreadable_file_raises(tmp_path, monkeypatch):
    doc = tmp_path / "locked.md"
    doc.write_text("hello", encoding="utf-8")

    def refuse(self):
        raise PermissionError("locked by another program")

    monkeypatch.setattr(Path, "read_bytes", refuse)
    with pytest.raises(AttachmentError) as info:
        files.message_parts([doc], _model(), final=True)
    assert info.value.kind == files.UNREADABLE


def test_earlier_link_still_raises(tmp_path, monkeypatch):
    from app.core.storage import UnsafePathError

    doc = tmp_path / "a.md"
    doc.write_text("x", encoding="utf-8")

    def refuse(path):
        raise UnsafePathError("a link")

    monkeypatch.setattr(files, "check_not_link", refuse)
    with pytest.raises(AttachmentError) as info:
        files.message_parts([doc], _model(), final=False)
    assert info.value.kind == UNSAFE


def test_request_files_skips_an_earlier_missing_file(tmp_path):
    from types import SimpleNamespace

    earlier = SimpleNamespace(files=(tmp_path / "gone.pdf",))
    final = SimpleNamespace(files=())
    assert files.request_files([earlier, final], _model()) == {}


# Decode limit (item 6)

def test_decode_limit_covers_the_pixel_cap_at_eight_bytes_a_pixel():
    needed_mb = -(-files.MAX_IMAGE_PIXELS * 8 // files.MB)  # 16-bit RGBA, rounded up
    assert files.DECODE_LIMIT_MB >= needed_mb


def test_image_near_the_pixel_cap_with_16_bit_pixels_is_resized(tmp_path):
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QColor, QImage

    img = QImage(7000, 9000, QImage.Format.Format_RGBA64)  # 63 megapixels, 8 bytes each
    img.fill(QColor("steelblue"))
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    assert img.save(buf, "PNG", -1)
    data = bytes(buf.data().data())
    buf.close()
    del img
    out, mime = files.encode_image(data, "image/png", "near-limit.png")
    assert mime == "image/png"
    assert max(decoded_size(out)) == files.MAX_IMAGE_EDGE_PX


def test_a_failed_decode_gives_a_clear_too_large_error(monkeypatch):
    monkeypatch.setattr(files, "DECODE_LIMIT_MB", 1)  # a 16 MB image cannot fit
    with pytest.raises(AttachmentError) as info:
        files.encode_image(image_bytes(2000, 2000), "image/png", "wide.png")
    assert info.value.kind == TOO_LARGE
    assert "wide.png" in str(info.value)
    assert "smaller size" in str(info.value)


# Cache problems never stop a send (item 4)

def _cache_header() -> str:
    return ",".join(FileCache.HEADER) + "\n"


def test_damaged_row_with_extra_columns_is_dropped_and_good_rows_are_kept(tmp_path):
    path = tmp_path / "files_cache.csv"
    good = f"{ABC},anthropic,{SCOPE_S},f.pdf,file_1,2026-01-01T00:00:00\n"
    extra = f"{'cd' * 32},anthropic,{SCOPE_S},g.pdf,file_9,2026-01-01T00:00:00,extra,more\n"
    path.write_text(_cache_header() + good + extra, encoding="utf-8")
    cache = FileCache(path)
    assert cache.get(ABC, "anthropic", SCOPE_S) == "file_1"
    cache.put("ef" * 32, "h.pdf", "anthropic", SCOPE_S, "file_2")  # must not raise
    assert cache.get(ABC, "anthropic", SCOPE_S) == "file_1"
    assert cache.get("ef" * 32, "anthropic", SCOPE_S) == "file_2"
    assert "extra" not in path.read_text(encoding="utf-8")


def test_row_with_a_bad_value_is_dropped(tmp_path):
    path = tmp_path / "files_cache.csv"
    bad = f"not-a-hash,anthropic,{SCOPE_S},f.pdf,file_1,2026-01-01T00:00:00\n"
    path.write_text(_cache_header() + bad, encoding="utf-8")
    assert FileCache(path).get("not-a-hash", "anthropic", SCOPE_S) is None


def test_unreadable_cache_file_gives_no_entry_and_does_not_stop_a_write(tmp_path):
    path = tmp_path / "files_cache.csv"
    path.mkdir()  # a folder where the file should be: every read and write fails
    cache = FileCache(path)
    assert cache.get(ABC, "anthropic", SCOPE_S) is None
    cache.put(ABC, "f.pdf", "anthropic", SCOPE_S, "file_1")  # must not raise
    cache.invalidate(ABC, "anthropic", SCOPE_S)  # must not raise
    assert path.is_dir()


def test_failed_write_keeps_the_good_rows(tmp_path):
    path = tmp_path / "files_cache.csv"
    cache = FileCache(path)
    cache.put(ABC, "f.pdf", "anthropic", SCOPE_S, "file_1")
    path.with_name(path.name + ".tmp").mkdir()  # the temporary file cannot be created
    cache.put("ef" * 32, "g.pdf", "anthropic", SCOPE_S, "file_2")  # must not raise
    assert cache.get(ABC, "anthropic", SCOPE_S) == "file_1"
    assert cache.get("ef" * 32, "anthropic", SCOPE_S) is None


def test_upload_lock_is_one_lock_for_one_hash_and_scope():
    assert files.upload_lock(ABC, SCOPE_S) is files.upload_lock(ABC, SCOPE_S)
    assert files.upload_lock(ABC, SCOPE_S) is not files.upload_lock("ef" * 32, SCOPE_S)
