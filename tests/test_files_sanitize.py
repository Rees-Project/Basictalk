"""Tests for the hidden-data removal of stored images (item 4).

Each fixture carries real metadata bytes: EXIF with a GPS block, XMP, IPTC,
a JPEG comment, PNG text chunks, an ICC profile and data after the image end.
Each test first checks that the fixture holds the marker. Then it checks that
the stored bytes do not hold it. Offline. Temporary folders only.
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import pytest
from PySide6.QtCore import QBuffer, QByteArray, QIODevice
from PySide6.QtGui import QColor, QColorSpace, QImage, QImageReader

from app.core import files
from app.core.files import AttachmentStore

CONV = "2026-01-02_0304_abcd"
SECRET = b"SECRET"


def _qt_bytes(img: QImage, fmt: str, quality: int = -1) -> bytes:
    buf = QBuffer()
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    assert img.save(buf, fmt, quality)
    data = bytes(buf.data().data())
    buf.close()
    return data


def _qt_image(width: int, height: int, color=(70, 120, 200)) -> QImage:
    img = QImage(width, height, QImage.Format.Format_RGB32)
    img.fill(QColor(*color))
    return img


def _decode(data: bytes) -> QImage:
    buf = QBuffer()
    buf.setData(QByteArray(data))
    buf.open(QIODevice.OpenModeFlag.ReadOnly)
    image = QImageReader(buf).read()
    assert not image.isNull()
    return image


def _tiff(orientation: int | None) -> bytes:
    """Return a big-endian TIFF block: an orientation tag, and a GPS block with a marker."""
    marker = b"SECRET-GPS-DATE\x00"
    entries0 = []
    if orientation is not None:
        entries0.append((0x0112, 3, 1, struct.pack(">HH", orientation, 0)))  # SHORT
    gps_offset_slot = len(entries0)
    entries0.append((0x8825, 4, 1, b"\x00\x00\x00\x00"))  # LONG: offset of the GPS block
    ifd0_size = 2 + 12 * len(entries0) + 4
    gps_at = 8 + ifd0_size
    gps_entries_count = 3
    gps_size = 2 + 12 * gps_entries_count + 4
    data_at = gps_at + gps_size
    latitude = struct.pack(">6I", 37, 1, 46, 1, 30, 1)  # three RATIONAL values
    date_at = data_at + len(latitude)
    gps = [
        (0x0001, 2, 2, b"N\x00\x00\x00"),
        (0x0002, 5, 3, struct.pack(">I", data_at)),
        (0x001D, 2, len(marker), struct.pack(">I", date_at)),
    ]
    entries0[gps_offset_slot] = (0x8825, 4, 1, struct.pack(">I", gps_at))
    out = b"MM\x00\x2a" + struct.pack(">I", 8)
    out += struct.pack(">H", len(entries0))
    for tag, kind, count, value in entries0:
        out += struct.pack(">HHI", tag, kind, count) + value
    out += struct.pack(">I", 0)
    out += struct.pack(">H", len(gps))
    for tag, kind, count, value in gps:
        out += struct.pack(">HHI", tag, kind, count) + value
    out += struct.pack(">I", 0)
    out += latitude + marker
    return out


def _app(marker: bytes, payload: bytes) -> bytes:
    return marker + struct.pack(">H", len(payload) + 2) + payload


def _jpeg_with_hidden_data(width: int, height: int, orientation: int | None = None,
                           color=(70, 120, 200)) -> bytes:
    base = _qt_bytes(_qt_image(width, height, color), "JPEG", 90)
    assert base[:2] == b"\xff\xd8"
    segments = b"".join([
        _app(b"\xff\xe1", b"Exif\x00\x00" + _tiff(orientation)),  # EXIF with GPS
        _app(b"\xff\xe1", b"http://ns.adobe.com/xap/1.0/\x00<x:xmpmeta>SECRET-XMP</x:xmpmeta>"),
        _app(b"\xff\xed", b"Photoshop 3.0\x00SECRET-IPTC"),
        _app(b"\xff\xfe", b"SECRET-COMMENT"),
    ])
    return base[:2] + segments + base[2:] + b"SECRET-TRAILER"


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def _png_with_hidden_data(width: int, height: int, orientation: int | None = None) -> bytes:
    base = _qt_bytes(_qt_image(width, height), "PNG")
    ihdr_length = struct.unpack(">I", base[8:12])[0]
    cut = 8 + 12 + ihdr_length  # the end of the IHDR chunk
    chunks = b"".join([
        _png_chunk(b"tEXt", b"Comment\x00SECRET-TEXT"),
        _png_chunk(b"iTXt", b"XML:com.adobe.xmp\x00\x00\x00\x00\x00<x:xmpmeta>SECRET-XMP</x:xmpmeta>"),
        _png_chunk(b"eXIf", _tiff(orientation)),
    ])
    return base[:cut] + chunks + base[cut:] + b"SECRET-TRAILER"


def _riff_chunk(kind: bytes, data: bytes) -> bytes:
    pad = b"\x00" if len(data) % 2 else b""
    return kind + struct.pack("<I", len(data)) + data + pad


def _webp_with_hidden_data(width: int, height: int) -> bytes:
    base = _qt_bytes(_qt_image(width, height), "WEBP", 90)
    assert base[:4] == b"RIFF" and base[8:12] == b"WEBP"
    image_chunk = base[12:]
    canvas = (width - 1).to_bytes(3, "little") + (height - 1).to_bytes(3, "little")
    vp8x = _riff_chunk(b"VP8X", bytes([0x0C, 0, 0, 0]) + canvas)  # EXIF and XMP flags
    body = b"WEBP" + vp8x + image_chunk
    body += _riff_chunk(b"EXIF", _tiff(None))
    body += _riff_chunk(b"XMP ", b"<x:xmpmeta>SECRET-XMP</x:xmpmeta>")
    return b"RIFF" + struct.pack("<I", len(body)) + body + b"SECRET-TRAILER"


@pytest.fixture
def store(tmp_path: Path) -> AttachmentStore:
    return AttachmentStore(tmp_path / "data")


# Fixtures hold the markers (guards the tests)

def test_fixtures_really_hold_the_metadata():
    jpeg = _jpeg_with_hidden_data(16, 16)
    png = _png_with_hidden_data(16, 16)
    webp = _webp_with_hidden_data(16, 16)
    for data in (jpeg, png, webp):
        assert SECRET in data
    assert b"Exif" in jpeg and b"iTXt" in png and b"EXIF" in webp


# JPEG, PNG and WebP (item 4)

def test_jpeg_gps_xmp_iptc_comment_and_trailer_are_removed():
    source = _jpeg_with_hidden_data(64, 48)
    out, mime = files.encode_image(source, "image/jpeg", "trip.jpg")
    assert mime == "image/jpeg"
    assert SECRET not in out
    assert b"Exif" not in out and b"Photoshop" not in out and b"xmpmeta" not in out
    assert _decode(out).size().width() == 64


def test_png_text_chunks_exif_and_trailer_are_removed():
    source = _png_with_hidden_data(64, 48)
    out, mime = files.encode_image(source, "image/png", "shot.png")
    assert mime == "image/png"
    assert SECRET not in out
    assert b"tEXt" not in out and b"iTXt" not in out and b"eXIf" not in out


def test_webp_exif_xmp_and_trailer_are_removed_and_stored_as_png():
    source = _webp_with_hidden_data(64, 48)
    out, mime = files.encode_image(source, "image/webp", "photo.webp")
    assert mime == "image/png"
    assert SECRET not in out
    assert b"EXIF" not in out and b"XMP " not in out


def test_small_image_is_encoded_again_and_not_kept_as_it_was():
    source = _png_with_hidden_data(8, 8)  # small: the old code kept the bytes as they were
    out, _ = files.encode_image(source, "image/png", "tiny.png")
    assert out != source
    assert SECRET not in out


# EXIF rotation and transparency (item 4)

def test_exif_rotation_is_applied_before_the_copy_is_made():
    source = _jpeg_with_hidden_data(40, 20, orientation=6)  # 90 degrees: the picture is portrait
    out, _ = files.encode_image(source, "image/jpeg", "rotated.jpg")
    size = _decode(out).size()
    assert (size.width(), size.height()) == (20, 40)


def test_transparency_is_kept():
    img = QImage(2, 1, QImage.Format.Format_ARGB32)
    img.setPixelColor(0, 0, QColor(200, 10, 10, 128))
    img.setPixelColor(1, 0, QColor(200, 10, 10, 0))
    out, mime = files.encode_image(_qt_bytes(img, "PNG"), "image/png", "alpha.png")
    assert mime == "image/png"
    decoded = _decode(out)
    assert abs(decoded.pixelColor(0, 0).alpha() - 128) <= 3
    assert decoded.pixelColor(1, 0).alpha() == 0


# Color profile (item 4)

def _p3_image(fmt: str, quality: int = -1) -> bytes:
    img = QImage(4, 4, QImage.Format.Format_RGB32)
    img.fill(QColor(100, 200, 50))  # in Display P3 this is (45, 203, 0) in sRGB
    img.setColorSpace(QColorSpace(QColorSpace.NamedColorSpace.DisplayP3))
    return _qt_bytes(img, fmt, quality)


def test_png_color_profile_is_converted_to_srgb_and_dropped():
    source = _p3_image("PNG")
    assert b"iCCP" in source  # the fixture has a profile
    out, _ = files.encode_image(source, "image/png", "p3.png")
    assert b"iCCP" not in out
    red, green, blue, _ = QColor(_decode(out).pixel(0, 0)).getRgb()
    assert max(abs(red - 45), abs(green - 203), abs(blue - 0)) <= 3


def test_jpeg_color_profile_is_converted_to_srgb_and_dropped():
    source = _p3_image("JPEG", 95)
    assert b"ICC_PROFILE" in source
    out, _ = files.encode_image(source, "image/jpeg", "p3.jpg")
    assert b"ICC_PROFILE" not in out
    red, green, blue, _ = QColor(_decode(out).pixel(0, 0)).getRgb()
    assert max(abs(red - 45), abs(green - 203), abs(blue - 0)) <= 6


# Clipboard and staging (item 4)

def test_clipboard_image_text_keys_are_removed_and_the_source_is_not_changed(store):
    img = _qt_image(16, 16)
    img.setText("Comment", "SECRET-CLIP")
    assert "Comment" in img.textKeys()
    stored = store.save_clipboard_image(img, CONV)
    assert SECRET not in stored.path.read_bytes()
    assert "Comment" in img.textKeys()  # the caller's image is not changed


def test_stored_copy_of_a_file_is_clean_and_its_hash_matches(store, tmp_path):
    src = tmp_path / "trip.png"
    src.write_bytes(_png_with_hidden_data(64, 48))
    stored = store.stage(src, CONV)
    data = stored.path.read_bytes()
    assert SECRET not in data
    assert stored.sha256 == files.sha256_hex(data)
    assert stored.size_bytes == len(data)
