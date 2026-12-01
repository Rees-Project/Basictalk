"""Attached files for chat messages. No Qt widgets.

The module checks each file by its content, stores a copy under
``<data>/attachments/<conv_id>/`` and builds the file parts for a request.
QtGui and QtCore decode and encode images. They load inside the image
functions only, so the other core modules import without Qt.

Rules:
- Only a stored copy is sent. Images are resized once, when they are stored.
  The SHA-256 of a stored copy is the cache key for the provider file IDs.
- Text goes inside a fence that the content cannot close. Text is never cut.
- A file problem raises AttachmentError with a kind and a text for the user.
  No text holds an API key.
- Anthropic file IDs are cached in ``files_cache.csv``. The cache key is the
  SHA-256 of the stored bytes and a scope made from the API key. The key is not stored.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import mimetypes
import os
import re
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from app.core.registry import ModelSpec
from app.core.storage import (
    UnsafePathError,
    _replace,
    check_conversation_id,
    check_file_name,
    check_not_link,
)

PROVIDER_ANTHROPIC = "anthropic"
CACHE_FILE_NAME = "files_cache.csv"
MB = 1024 * 1024

# App caps. They are below the vendor limits listed in the design notes.
MAX_TEXT_BYTES = 512_000             # "500 KB" inline text cap
MAX_IMAGE_SOURCE_BYTES = 50 * MB     # largest image read from disk; resized below the cap
MAX_IMAGE_BYTES = 5 * MB             # stored image cap; Anthropic allows 10 MB base64 per image
MAX_IMAGE_EDGE_PX = 1568             # Anthropic standard-tier long edge
MAX_IMAGE_PIXELS = 8000 * 8000       # Anthropic side limit 8000 px, and a pixel cap
# Qt refuses one decode above this many MB (its default is 256). A 16-bit RGBA
# pixel takes 8 bytes, so 64 MP needs about 489 MB: the limit is 512 MB.
DECODE_LIMIT_MB = 512
MAX_PDF_BYTES = 32 * MB              # below the 50 MB of OpenAI and Gemini, and the 128 MB request of Anthropic
MAX_STORE_BYTES = MAX_IMAGE_SOURCE_BYTES  # the largest file the store reads at all
JPEG_QUALITY = 90
MAX_NAME_TRIES = 1000
MAX_STEM_CHARS = 180
# Inline (base64) bytes that one request may carry. The Gemini total is not on the vendor page: 19 MB is a local choice.
INLINE_BUDGET_BYTES = {"anthropic": 128 * MB, "openai": 50 * MB, "google": 19 * MB}
PROVIDER_NAMES = {"anthropic": "Claude", "openai": "OpenAI", "google": "Gemini"}
_SCOPE_TAG = b"basictalk-files-api-scope-v1"

# Error kinds of AttachmentError.
UNSUPPORTED = "unsupported"
TOO_LARGE = "too_large"
BAD_ENCODING = "bad_encoding"
UNSAFE = "unsafe"
MISSING = "missing"
NO_VISION = "no_vision"
NO_PDF = "no_pdf"
UNREADABLE = "unreadable"  # the stored file exists but the OS refuses to read it

_PNG = b"\x89PNG\r\n\x1a\n"
_JPEG = b"\xff\xd8\xff"
_PDF = b"%PDF-"
_GIF = (b"GIF87a", b"GIF89a")
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
_PDF_EXTS = {".pdf"}
_UNSAFE_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_LABEL_CHARS = re.compile(r"[`\x00-\x1f]")
_LANG_CHARS = re.compile(r"[^a-z0-9_+-]")


class AttachmentError(ValueError):
    """A file cannot be attached or sent. ``kind`` names the cause. ``str()`` is the text for the user."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class StoredFile:
    """A file that the store copied. ``name`` is the stored file name in the conversation folder."""

    name: str
    path: Path
    kind: str  # "image" | "pdf" | "text"
    mime_type: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class PreparedFile:
    """A stored file read for one request. ``data`` holds the bytes to send."""

    name: str
    kind: str
    mime_type: str
    sha256: str
    data: bytes
    lang: str = ""  # fence language of a text file

    @property
    def text(self) -> str:
        return self.data.decode("utf-8")


@dataclass(frozen=True)
class Part:
    """One piece of a user message for an adapter: text, or a file that the adapter sends."""

    text: str | None = None
    file: PreparedFile | None = None


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _mb(size: int) -> str:
    return f"{size / MB:g} MB"


def _kb(size: int) -> str:
    return f"{size // 1024} KB"


def _sniff(data: bytes) -> tuple[str, str] | None:
    """Return (kind, mime type) for the magic bytes of a supported binary type, or None."""
    if data.startswith(_PNG):
        return "image", "image/png"
    if data.startswith(_JPEG):
        return "image", "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image", "image/webp"
    if data.startswith(_PDF):
        return "pdf", "application/pdf"
    return None


def classify_bytes(data: bytes, name: str) -> tuple[str, str]:
    """Return (kind, mime type) for the content of one file. The extension is a hint only.

    Raise AttachmentError for an unsupported type or for text that is not UTF-8.
    """
    found = _sniff(data)
    if found is not None:
        return found
    ext = Path(name).suffix.lower()
    if data.startswith(_GIF):
        raise AttachmentError(UNSUPPORTED, f"{name}: GIF is not supported. Use PNG, JPEG, WebP or PDF.")
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        raise AttachmentError(BAD_ENCODING, f"{name}: UTF-16 text is not supported. Save the file as UTF-8.")
    if ext in _IMAGE_EXTS or ext in _PDF_EXTS:
        raise AttachmentError(UNSUPPORTED, f"{name}: the content is not a {ext[1:].upper()} file.")
    if b"\x00" in data[:4096]:
        raise AttachmentError(UNSUPPORTED, f"{name}: binary files are not supported.")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        raise AttachmentError(BAD_ENCODING, f"{name}: the text is not UTF-8. Save the file as UTF-8.") from None
    return "text", mimetypes.guess_type(name)[0] or "text/plain"


def _check_size(kind: str, name: str, size: int) -> None:
    if kind == "text" and size > MAX_TEXT_BYTES:
        raise AttachmentError(TOO_LARGE, f"{name} is too large. The limit for text is {_kb(MAX_TEXT_BYTES)}.")
    if kind == "pdf" and size > MAX_PDF_BYTES:
        raise AttachmentError(TOO_LARGE, f"{name} is too large. The limit for a PDF is {_mb(MAX_PDF_BYTES)}.")
    if kind == "image" and size > MAX_IMAGE_SOURCE_BYTES:
        raise AttachmentError(TOO_LARGE, f"{name} is too large. The limit for an image is {_mb(MAX_IMAGE_SOURCE_BYTES)}.")


def _refuse_link(path: Path) -> None:
    try:
        check_not_link(path)
    except UnsafePathError as exc:
        raise AttachmentError(UNSAFE, str(exc)) from None


def _qt_reader(data: bytes) -> Any:
    """Return a QImageReader for the bytes. The buffer is kept by the caller."""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice
    from PySide6.QtGui import QImageReader

    buf = QBuffer()
    buf.setData(QByteArray(data))
    buf.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(buf)
    reader.setAllocationLimit(DECODE_LIMIT_MB)  # the pixel cap needs more than Qt's 256 MB default
    reader.setAutoTransform(True)  # apply the EXIF rotation before the size check
    return reader, buf


def _qt_save(image: Any, fmt: str, quality: int, name: str) -> bytes:
    from PySide6.QtCore import QBuffer, QIODevice

    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    try:
        if not image.save(buf, fmt, quality):
            raise AttachmentError(UNSUPPORTED, f"{name}: the image cannot be saved.")
        return bytes(buf.data().data())
    finally:
        buf.close()


def encode_image(data: bytes, mime: str, name: str) -> tuple[bytes, str]:
    """Return a clean copy of the image to store.

    The image is decoded with its EXIF rotation applied. It is resized when it
    is too big. Every copy is encoded again, so no metadata and no data after
    the image end is kept. Transparency is kept. A color profile is converted to sRGB.

    Raise AttachmentError when the image cannot be read, has too many pixels,
    or is still too large after the copy is made.
    """
    reader, _buf = _qt_reader(data)
    size = reader.size()
    if not size.isValid():
        raise AttachmentError(UNSUPPORTED, f"{name}: the image cannot be read. Save it again as PNG, JPEG or WebP.")
    if size.width() * size.height() > MAX_IMAGE_PIXELS:
        raise AttachmentError(TOO_LARGE, f"{name}: the image has too many pixels. The limit is 64 megapixels.")
    reader, _buf = _qt_reader(data)
    image = reader.read()
    if image.isNull():
        # The size was read, so a failed decode means memory or damage. Say so clearly.
        raise AttachmentError(TOO_LARGE, f"{name}: the image cannot be decoded. Large images need more memory. Save it at a smaller size.")
    return _clean_copy(image, mime, name)


def _srgb() -> Any:
    from PySide6.QtGui import QColorSpace

    return QColorSpace(QColorSpace.NamedColorSpace.SRgb)


def _fit(image: Any) -> Any:
    from PySide6.QtCore import Qt

    if max(image.width(), image.height()) <= MAX_IMAGE_EDGE_PX:
        return image
    return image.scaled(
        MAX_IMAGE_EDGE_PX,
        MAX_IMAGE_EDGE_PX,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


def _canvas(image: Any, alpha: bool) -> Any:
    """Draw the image on a new canvas. A new canvas has no text keys and no color profile."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage, QPainter

    fmt = QImage.Format.Format_ARGB32_Premultiplied if alpha else QImage.Format.Format_RGB32
    canvas = QImage(image.size(), fmt)
    canvas.fill(Qt.GlobalColor.transparent if alpha else Qt.GlobalColor.white)
    painter = QPainter(canvas)
    painter.drawImage(0, 0, image)
    painter.end()
    return canvas


def _clean_copy(image: Any, mime: str, name: str) -> tuple[bytes, str]:
    """Return the bytes of a clean copy of a decoded QImage. The image is changed in place: pass a copy."""
    if image.colorSpace().isValid():
        image.convertToColorSpace(_srgb())  # the colors become sRGB; the profile is dropped by _canvas
    image = _fit(image)
    alpha = image.hasAlphaChannel()
    if mime == "image/jpeg" and not alpha:
        out = _qt_save(_canvas(image, False), "JPEG", JPEG_QUALITY, name)
        out_mime = "image/jpeg"
    else:
        out = _qt_save(_canvas(image, alpha), "PNG", -1, name)  # PNG for PNG and WebP: no loss
        out_mime = "image/png"
    if len(out) > MAX_IMAGE_BYTES:
        raise AttachmentError(TOO_LARGE, f"{name} is too large after the copy is made. The limit for an image is {_mb(MAX_IMAGE_BYTES)}.")
    return out, out_mime


def _prepare_for_store(data: bytes, original: str) -> tuple[str, str, bytes]:
    kind, mime = classify_bytes(data, original)
    _check_size(kind, original, len(data))
    if kind == "image":
        data, mime = encode_image(data, mime, original)
    return kind, mime, data


def safe_name(original: str) -> str:
    """Return a safe stored file name made from the original name.

    The path part is removed. Unsafe characters become ``_``. A reserved Windows
    name gets a ``_`` in front. The result passes check_file_name.
    """
    base = re.split(r"[\\/]", original)[-1]
    base = _UNSAFE_NAME_CHARS.sub("_", base).strip(" .")
    stem, dot, ext = base.rpartition(".")
    if not dot:
        stem, ext = base, ""
    stem = (stem.strip(" .") or "file")[:MAX_STEM_CHARS]
    ext = ext[:16]
    name = f"{stem}.{ext}" if ext else stem
    try:
        return check_file_name(name)
    except ValueError:
        return check_file_name("_" + name)


def _write_new(folder: Path, name: str, data: bytes) -> tuple[str, Path]:
    """Write data under a free name in the folder. Return (name, path).

    The name is reserved with O_EXCL. The bytes go to a ``.tmp`` file that
    replaces the reserved name, so a crash never leaves a half-written file.
    """
    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    suffix = f".{ext}" if ext else ""
    for number in range(1, MAX_NAME_TRIES + 1):
        candidate = name if number == 1 else f"{stem}-{number}{suffix}"
        target = folder / candidate
        try:
            fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o644)
        except FileExistsError:
            continue
        os.close(fd)
        tmp = target.with_name(target.name + ".tmp")
        try:
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            _replace(tmp, target)
        except BaseException:
            tmp.unlink(missing_ok=True)
            target.unlink(missing_ok=True)
            raise
        return candidate, target
    raise AttachmentError(UNSAFE, "Too many files have this name.")


def fenced_text(name: str, lang: str, body: str) -> str:
    """Return the text of a file in a labeled fence that the body cannot close.

    The fence is one backtick longer than the longest backtick run in the body.
    No line of the body can then close it. The body is never cut.
    """
    label = _LABEL_CHARS.sub("_", name)
    fence = "`" * max(3, _longest_backtick_run(body) + 1)
    text = body if body.endswith("\n") else body + "\n"
    return f"File: `{label}`\n{fence}{lang}\n{text}{fence}"


def _longest_backtick_run(text: str) -> int:
    longest = run = 0
    for ch in text:
        run = run + 1 if ch == "`" else 0
        longest = max(longest, run)
    return longest


def _fence_lang(name: str) -> str:
    return _LANG_CHARS.sub("", Path(name).suffix.lower().lstrip("."))[:20]


def prepare(path: str | os.PathLike[str]) -> PreparedFile:
    """Read one stored copy for a request. Raise AttachmentError when it is missing, a link, or unsupported."""
    file_path = Path(path)
    _refuse_link(file_path)
    if not file_path.is_file():
        raise AttachmentError(MISSING, f"The attached file is missing: {file_path.name}. Remove it from the chat.")
    try:
        data = file_path.read_bytes()
    except OSError:
        raise AttachmentError(UNREADABLE, f"The attached file cannot be read: {file_path.name}. Remove it from the chat.") from None
    kind, mime = classify_bytes(data, file_path.name)
    _check_size(kind, file_path.name, len(data))
    lang = _fence_lang(file_path.name) if kind == "text" else ""
    return PreparedFile(file_path.name, kind, mime, sha256_hex(data), data, lang)


def _model_problem(spec: ModelSpec, kind: str, pdf_allowed: bool) -> tuple[str, str] | None:
    if kind == "image" and not spec.vision:
        return NO_VISION, f"{spec.label} cannot read images. Remove the image or choose a model with vision."
    if kind == "pdf" and (not spec.pdf or not pdf_allowed):
        return NO_PDF, f"{spec.label} cannot read PDF files. Remove the file or choose a model with PDF support."
    return None


# Problems that an earlier message may keep as a placeholder. A link is never one of them.
_SKIPPABLE = frozenset({MISSING, UNREADABLE, UNSUPPORTED, BAD_ENCODING, TOO_LARGE})
_SKIP_REASONS = {
    MISSING: "The file is missing",
    UNREADABLE: "The file cannot be read",
    UNSUPPORTED: "The file type is not supported",
    BAD_ENCODING: "The text is not UTF-8",
    TOO_LARGE: "The file is too large",
}


def _placeholder(name: str, noun: str, reason: str) -> str:
    return f"[Attached {noun}: {name}. {reason}, so it was not sent.]"


def message_parts(paths: Sequence[Path], spec: ModelSpec, *, final: bool,
                  pdf_allowed: bool = True) -> list[Part]:
    """Return the parts of one user message, in file order.

    A text file becomes a fence. An image or a PDF becomes a file part when the
    model can read it. The final message raises AttachmentError for any problem.
    An earlier message turns a missing, unreadable, unsupported or too large file,
    or a missing capability, into a text placeholder that names the file. So one
    deleted file does not block the chat. A link always raises.
    """
    parts: list[Part] = []
    for path in paths:
        try:
            item = prepare(path)
        except AttachmentError as exc:
            if final or exc.kind not in _SKIPPABLE:
                raise
            parts.append(Part(text=_placeholder(Path(path).name, "file", _SKIP_REASONS[exc.kind])))
            continue
        if item.kind == "text":
            parts.append(Part(text=fenced_text(item.name, item.lang, item.text)))
            continue
        problem = _model_problem(spec, item.kind, pdf_allowed)
        if problem is None:
            parts.append(Part(file=item))
        elif final:
            raise AttachmentError(*problem)
        else:
            noun = "image" if item.kind == "image" else "PDF"
            parts.append(Part(text=_placeholder(item.name, noun, "The current model cannot read it")))
    return parts


def request_files(messages: Sequence[Any], spec: ModelSpec, *,
                  pdf_allowed: bool = True) -> dict[str, PreparedFile]:
    """Return the unique binary files (images and PDFs) of a request, keyed by SHA-256.

    ``messages`` is the list from providers.base.build_messages. It is typed as
    Any here, so this module does not import the providers package.
    """
    found: dict[str, PreparedFile] = {}
    for index, message in enumerate(messages):
        for part in message_parts(message.files, spec, final=index == len(messages) - 1,
                                  pdf_allowed=pdf_allowed):
            if part.file is not None:
                found.setdefault(part.file.sha256, part.file)
    return found


def b64_size(raw_size: int) -> int:
    """Return the base64 size of raw_size bytes."""
    return 4 * ((raw_size + 2) // 3)


def check_inline_budget(provider: str, files: Iterable[PreparedFile]) -> None:
    """Raise AttachmentError when the inline files of one request are too large for the provider."""
    check_budget_sizes(provider, [len(item.data) for item in files])


def check_budget_sizes(provider: str, raw_sizes: Iterable[int]) -> None:
    """Raise AttachmentError when the inline bytes of one request are too large. A provider without a budget is not checked."""
    if provider not in INLINE_BUDGET_BYTES:
        return
    total = sum(b64_size(size) for size in raw_sizes)
    if total > INLINE_BUDGET_BYTES[provider]:
        raise AttachmentError(
            TOO_LARGE,
            f"The attached files are too large for one {PROVIDER_NAMES[provider]} request. "
            "Attach fewer or smaller files.",
        )


_SEND_HEAD_BYTES = 16


def check_send_files(paths: Sequence[Path], spec: ModelSpec) -> None:
    """Check the stored files of a new message before anything is written.

    Reads the first bytes of each file. A text file is read whole, up to
    MAX_TEXT_BYTES. Raise AttachmentError for a link, a missing file, an
    unsupported or too large file, a model without the capability, or a message
    over the inline budget of the provider.
    """
    pdf_allowed = spec.provider != "local"
    inline_sizes: list[int] = []
    for path in paths:
        _refuse_link(path)
        if not path.is_file():
            raise AttachmentError(MISSING, f"The attached file is missing: {path.name}. Remove it from the chat.")
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(_SEND_HEAD_BYTES)
        found = _sniff(head)
        if found is None:
            if size > MAX_TEXT_BYTES:
                raise AttachmentError(TOO_LARGE, f"{path.name} is too large. The limit for text is {_kb(MAX_TEXT_BYTES)}.")
            kind, _mime = classify_bytes(path.read_bytes(), path.name)
        else:
            kind = found[0]
        if kind == "image" and size > MAX_IMAGE_BYTES:
            raise AttachmentError(TOO_LARGE, f"{path.name} is too large. The limit for an image is {_mb(MAX_IMAGE_BYTES)}.")
        if kind == "pdf" and size > MAX_PDF_BYTES:
            raise AttachmentError(TOO_LARGE, f"{path.name} is too large. The limit for a PDF is {_mb(MAX_PDF_BYTES)}.")
        problem = _model_problem(spec, kind, pdf_allowed)
        if problem is not None:
            raise AttachmentError(*problem)
        if kind in ("image", "pdf"):
            inline_sizes.append(size)
    check_budget_sizes(spec.provider, inline_sizes)


def base64_text(data: bytes) -> str:
    return base64.standard_b64encode(data).decode("ascii")


def key_scope(api_key: str) -> str:
    """Return the scope of an API key. It is an HMAC of the key, so the key is not stored."""
    if not api_key:
        raise ValueError("An API key is needed to make a scope.")
    return hmac.new(api_key.encode("utf-8"), _SCOPE_TAG, hashlib.sha256).hexdigest()[:32]


_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def _lock_for(path: Path) -> threading.Lock:
    """Return the one lock of a CSV file. Two FileCache objects of one file share it."""
    key = os.path.normcase(os.path.abspath(path))
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


_UPLOAD_LOCKS: dict[tuple[str, str], threading.Lock] = {}


def upload_lock(sha256: str, scope: str) -> threading.Lock:
    """Return the one lock of a (SHA-256, key scope) pair. Only one upload of that pair runs at a time."""
    with _LOCKS_GUARD:
        return _UPLOAD_LOCKS.setdefault((sha256, scope), threading.Lock())


_SHA_RE = re.compile(r"[0-9a-f]{64}")
_SCOPE_RE = re.compile(r"[0-9a-f]{32}")
_FILE_ID_RE = re.compile(r"[A-Za-z0-9_.-]{1,200}")


def _valid_row(row: dict[str, str]) -> bool:
    return bool(
        _SHA_RE.fullmatch(row["sha256"])
        and row["provider"]
        and _SCOPE_RE.fullmatch(row["key_scope"])
        and _FILE_ID_RE.fullmatch(row["remote_file_id"])
    )


class FileCache:
    """Thread-safe map of (SHA-256, provider, key scope) to a provider file ID, in a CSV file.

    The file is created on the first write. A cache problem never stops a send:
    a read gives no entry, and a failed write is ignored. A damaged row is
    dropped, and the good rows are kept.
    """

    HEADER = ["sha256", "provider", "key_scope", "filename", "remote_file_id", "uploaded_at"]

    def __init__(self, csv_path: Path | str) -> None:
        self.csv_path = Path(csv_path)
        self._lock = _lock_for(self.csv_path)

    def get(self, sha256: str, provider: str, key_scope: str) -> str | None:
        """Return the cached file ID, or None. A cache problem gives None, so the send goes on."""
        with self._lock:
            rows = self._rows()
        for row in rows or []:
            if _same(row, sha256, provider, key_scope):
                return row["remote_file_id"]
        return None

    def put(self, sha256: str, filename: str, provider: str, key_scope: str, remote_file_id: str) -> None:
        """Store one file ID. A cache problem is ignored: the next request uploads again."""
        with self._lock:
            rows = self._rows()
            if rows is None:
                return  # the file cannot be read now: do not overwrite its good rows
            rows = [row for row in rows if not _same(row, sha256, provider, key_scope)]
            rows.append({
                "sha256": sha256,
                "provider": provider,
                "key_scope": key_scope,
                "filename": filename,
                "remote_file_id": remote_file_id,
                "uploaded_at": datetime.now().isoformat(timespec="seconds"),
            })
            self._safe_write(rows)

    def invalidate(self, sha256: str, provider: str, key_scope: str) -> None:
        with self._lock:
            rows = self._rows()
            if rows is None:
                return
            kept = [row for row in rows if not _same(row, sha256, provider, key_scope)]
            if len(kept) != len(rows):
                self._safe_write(kept)

    def _rows(self) -> list[dict[str, str]] | None:
        """Return the valid rows, or None when the file cannot be read. Call with the lock held.

        Each line is parsed alone. A line with the wrong number of columns or a
        bad value is dropped, and the other lines are kept.
        """
        try:
            if not self.csv_path.exists():
                return []
            with open(self.csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
                lines = f.read().splitlines()
        except OSError:
            return None
        rows: list[dict[str, str]] = []
        for line in lines[1:]:  # the first line is the header
            try:
                fields = next(csv.reader([line]))
            except (csv.Error, StopIteration):
                continue
            if len(fields) != len(self.HEADER):
                continue
            row = dict(zip(self.HEADER, fields))
            if _valid_row(row):
                rows.append(row)
        return rows

    def _safe_write(self, rows: list[dict[str, str]]) -> None:
        """Write the rows. An OS error is ignored, and the file keeps its last good state."""
        try:
            self._write(rows)
        except OSError:
            pass

    def _write(self, rows: list[dict[str, str]]) -> None:
        """Write the rows to a temporary file, then replace the CSV file. Call with the lock held."""
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.csv_path.with_name(self.csv_path.name + ".tmp")
        try:
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.HEADER)
                writer.writeheader()
                writer.writerows(rows)
                f.flush()
                os.fsync(f.fileno())
            _replace(tmp, self.csv_path)
        except BaseException:
            if tmp.is_file():
                tmp.unlink(missing_ok=True)
            raise


def _same(row: dict[str, str], sha256: str, provider: str, scope: str) -> bool:
    return row.get("sha256") == sha256 and row.get("provider") == provider and row.get("key_scope") == scope


class AttachmentStore:
    """Copy and read the attached files of one data folder. ``data_root`` is required.

    Stored copies live in ``<data_root>/attachments/<conv_id>/``. The cache is
    ``<data_root>/files_cache.csv``. The cache file is created on first use.
    """

    def __init__(self, data_root: str | os.PathLike[str]) -> None:
        self.root = Path(data_root)
        self.attach_root = self.root / "attachments"
        self.cache = FileCache(self.root / CACHE_FILE_NAME)

    def folder(self, conv_id: str) -> Path:
        """Return the attachment folder of a conversation. Raise InvalidConversationIdError for a bad ID."""
        check_conversation_id(conv_id)
        return self.attach_root / conv_id

    def stage(self, src: str | os.PathLike[str], conv_id: str) -> StoredFile:
        """Check a file and copy it into the conversation folder. Raise AttachmentError when it is refused."""
        folder = self.folder(conv_id)
        source = Path(src)
        _refuse_link(source)
        if not source.is_file():
            raise AttachmentError(MISSING, f"The file was not found: {source.name}")
        if source.stat().st_size > MAX_STORE_BYTES:
            raise AttachmentError(TOO_LARGE, f"{source.name} is too large.")
        kind, mime, data = _prepare_for_store(source.read_bytes(), source.name)
        return self._write(folder, source.name, kind, mime, data)

    def save_clipboard_image(self, image: Any, conv_id: str) -> StoredFile:
        """Save a clipboard image as a clean PNG copy. ``image`` is a QImage and is not changed."""
        folder = self.folder(conv_id)
        if image.isNull():
            raise AttachmentError(UNSUPPORTED, "The clipboard image is empty.")
        if image.width() * image.height() > MAX_IMAGE_PIXELS:
            raise AttachmentError(TOO_LARGE, "The clipboard image has too many pixels. The limit is 64 megapixels.")
        data, mime = _clean_copy(image.copy(), "image/png", "snip.png")
        return self._write(folder, "snip.png", "image", mime, data)

    def _write(self, folder: Path, original: str, kind: str, mime: str, data: bytes) -> StoredFile:
        _refuse_link(self.attach_root)
        _refuse_link(folder)
        folder.mkdir(parents=True, exist_ok=True)
        name, path = _write_new(folder, safe_name(original), data)
        return StoredFile(name, path, kind, mime, len(data), sha256_hex(data))


def copy_checked(src: str | os.PathLike[str], folder: str | os.PathLike[str]) -> StoredFile:
    """Check one file and copy it into an existing folder. Raise AttachmentError when it is refused.

    The checks are the same as ``AttachmentStore.stage``: no link, a size cap, a
    supported type and a clean copy. The folder is not created here, and a link
    in the folder is refused. The stored name is free in the folder.
    """
    folder_path = Path(folder)
    source = Path(src)
    _refuse_link(source)
    if not source.is_file():
        raise AttachmentError(MISSING, f"The file was not found: {source.name}")
    if source.stat().st_size > MAX_STORE_BYTES:
        raise AttachmentError(TOO_LARGE, f"{source.name} is too large.")
    kind, mime, data = _prepare_for_store(source.read_bytes(), source.name)
    _refuse_link(folder_path)
    name, path = _write_new(folder_path, safe_name(source.name), data)
    return StoredFile(name, path, kind, mime, len(data), sha256_hex(data))
