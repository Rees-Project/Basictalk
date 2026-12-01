import base64
import json
import logging
import sys
import threading
from pathlib import Path

import pytest

from app.core import secrets_store, storage
from app.core.secrets_store import KEY_PROVIDERS, DpapiCipher, SecretsError, SecretsStore

KEY = "sk-fake-0123456789-not-real"


class FakeCipher:
    """Binds data to the entropy. `fail` names methods that raise an error with the key."""

    def __init__(self):
        self.fail = {}

    def _check(self, method):
        if method in self.fail:
            raise self.fail[method](f"cipher text {KEY}")

    def encrypt(self, data, entropy):
        self._check("encrypt")
        body = bytes(b ^ 0x5A for b in data)
        return bytes([sum(data + entropy) % 256]) + body

    def decrypt(self, data, entropy):
        self._check("decrypt")
        plain = bytes(b ^ 0x5A for b in data[1:])
        if data[0] != sum(plain + entropy) % 256:
            raise OSError(f"wrong entropy or data {KEY}")
        return plain


@pytest.fixture
def cipher():
    return FakeCipher()


@pytest.fixture
def store(tmp_path, cipher):
    return SecretsStore(tmp_path, cipher)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "keys.dat"


def assert_clean(exc):
    assert exc.__cause__ is None and exc.__context__ is None
    assert KEY not in str(exc) + repr(exc)
    tb = exc.__traceback__
    while tb:  # no key in the local variables of our frames
        if tb.tb_frame.f_code.co_filename == secrets_store.__file__:
            assert KEY not in repr(dict(tb.tb_frame.f_locals))
        tb = tb.tb_next


def assert_no_key_in_files(folder):
    forms = []
    for encoded in (KEY.encode(), KEY.encode("utf-16-le"), KEY.encode("utf-16-be")):
        forms.append(encoded)
        for shift in range(3):  # base64 at each byte alignment, without the edge characters
            forms.append(base64.b64encode(b"x" * shift + encoded)[4:-4])
    for file in Path(folder).rglob("*"):
        if file.is_file():
            raw = file.read_bytes()
            assert not any(form in raw for form in forms), file.name


def blobs(path):
    return json.loads(path.read_text(encoding="utf-8"))["keys"]


def put(path, keys, version=1):
    path.write_text(json.dumps({"version": version, "keys": keys}), encoding="utf-8")


def failing(call, match):
    with pytest.raises(SecretsError, match=match) as info:
        call()
    assert_clean(info.value)


@pytest.mark.parametrize("provider", KEY_PROVIDERS)
def test_save_read_replace_remove(store, tmp_path, provider):
    assert store.get_key(provider) is None and not store.has_key(provider)
    store.save_key(provider, f"  {KEY}\n")
    assert store.get_key(provider) == KEY
    assert_no_key_in_files(tmp_path)
    store.save_key(provider, "sk-second")
    assert store.get_key(provider) == "sk-second"
    store.remove_key(provider)
    assert not store.has_key(provider)
    store.remove_key(provider)  # nothing saved: no error
    assert [f.name for f in tmp_path.iterdir()] == ["keys.dat"]


def test_missing_file_and_folder(tmp_path, cipher):
    store = SecretsStore(tmp_path / "new", cipher)
    assert not any(store.has_key(p) for p in KEY_PROVIDERS)
    store.remove_key("openai")
    assert not (tmp_path / "new").exists()
    store.save_key("openai", KEY)
    assert store.get_key("openai") == KEY


def test_file_format(store, path):
    store.save_key("openai", KEY)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) == {"version", "keys"} and data["version"] == 1
    assert list(data["keys"]) == ["openai"] and base64.b64decode(data["keys"]["openai"], validate=True)


def test_providers_are_separate(store, path):
    store.save_key("openai", "a")
    old = blobs(path)["openai"]
    store.save_key("google", "b")
    assert blobs(path)["openai"] == old
    store.remove_key("openai")
    assert store.get_key("google") == "b" and store.get_key("openai") is None


def test_restart(store, tmp_path):
    store.save_key("openai", KEY)
    assert SecretsStore(tmp_path, FakeCipher()).get_key("openai") == KEY


def test_plain_text_never_reaches_the_writer(store, monkeypatch, tmp_path):
    texts = []

    def spy(src, dst):
        texts.append(Path(src).read_text(encoding="utf-8"))
        assert_no_key_in_files(tmp_path)  # the tmp file exists now
        src.replace(dst)
    monkeypatch.setattr(storage, "_replace", spy)
    store.save_key("openai", KEY)
    assert len(texts) == 1


@pytest.mark.parametrize("error", [OSError, RuntimeError, ValueError])
def test_cipher_error_is_clear_and_has_no_key(store, cipher, path, error, caplog):
    caplog.set_level(logging.DEBUG)
    store.save_key("openai", KEY)
    before = path.read_bytes()
    cipher.fail = {"encrypt": error, "decrypt": error}
    failing(lambda: store.save_key("openai", KEY), "could not encrypt")
    failing(lambda: store.get_key("openai"), "could not decrypt.*Enter the key again")
    failing(lambda: store.has_key("openai"), "could not decrypt")
    assert path.read_bytes() == before and KEY not in caplog.text


def test_cannot_decrypt_can_be_replaced_or_removed(store, cipher, path):
    store.save_key("openai", KEY)
    store.save_key("google", KEY)
    old = blobs(path)["google"]
    cipher.fail = {"decrypt": OSError}  # a different PC or account
    store.save_key("openai", "sk-new")
    store.remove_key("openai")
    assert blobs(path) == {"google": old}
    assert not path.with_name("keys.dat.bad").exists()


def test_wrong_provider_blob(store, path):
    store.save_key("openai", KEY)
    put(path, {"google": blobs(path)["openai"]})
    failing(lambda: store.get_key("google"), "could not decrypt")


def test_changed_byte(store, path):
    store.save_key("openai", KEY)
    raw = bytearray(base64.b64decode(blobs(path)["openai"]))
    raw[5] ^= 1
    put(path, {"openai": base64.b64encode(raw).decode()})
    failing(lambda: store.get_key("openai"), "could not decrypt")


@pytest.mark.parametrize("raw", [b"", b"{", b"[]", b"\xff\xfe", b"null", b'{"version": 1}',
                                 b'{"version": 2, "keys": {}}', b'{"version": true, "keys": {}}',
                                 b'{"version": 1, "keys": []}', b"[" * 200_000])
def test_damaged_file(store, path, raw):
    path.write_bytes(raw)
    failing(lambda: store.get_key("openai"), "damaged.*Enter the key again")
    assert path.read_bytes() == raw
    store.save_key("openai", KEY)
    assert path.with_name("keys.dat.bad").read_bytes() == raw
    assert store.get_key("openai") == KEY and not store.has_key("google")


def test_damaged_copies_are_numbered(store, path):
    for raw in (b"first", b"second"):
        path.write_bytes(raw)
        store.save_key("openai", KEY)
    assert path.with_name("keys.dat.bad").read_bytes() == b"first"
    assert path.with_name("keys.dat.bad.2").read_bytes() == b"second"


@pytest.mark.parametrize("bad", [5, None, "", "***", "YQ", ["YQ=="]])
def test_one_damaged_entry_keeps_the_others(store, path, bad):
    store.save_key("openai", KEY)
    good = blobs(path)["openai"]
    put(path, {"openai": good, "google": bad})
    assert store.get_key("openai") == KEY
    failing(lambda: store.get_key("google"), "damaged")
    store.save_key("anthropic", KEY)
    assert blobs(path)["openai"] == good
    assert path.with_name("keys.dat.bad").exists()


def test_failed_copy_of_a_damaged_file_stops_the_save(store, path, monkeypatch):
    def fail(_):
        raise OSError(KEY)
    path.write_bytes(b"damaged")
    monkeypatch.setattr(SecretsStore, "_keep_damaged_copy", fail)
    failing(lambda: store.save_key("openai", KEY), "could not write")
    assert path.read_bytes() == b"damaged"


@pytest.mark.parametrize("method", ["get_key", "save_key", "remove_key"])
def test_temporary_read_error_keeps_the_file(store, path, tmp_path, monkeypatch, method):
    def fail(_):
        raise PermissionError(KEY)
    store.save_key("openai", KEY)
    before = path.read_bytes()
    args = ("openai", KEY) if method == "save_key" else ("openai",)
    with monkeypatch.context() as m:
        m.setattr(Path, "read_bytes", fail)
        failing(lambda: getattr(store, method)(*args), "could not read")
    assert path.read_bytes() == before
    assert [f.name for f in tmp_path.iterdir()] == ["keys.dat"]


@pytest.mark.parametrize("method", ["save_key", "remove_key"])
def test_failed_write_keeps_the_file(store, path, tmp_path, monkeypatch, method):
    def fail(*_):
        raise PermissionError(KEY)
    store.save_key("openai", KEY)
    before = path.read_bytes()
    monkeypatch.setattr(storage, "_replace", fail)
    args = ("openai", "sk-new") if method == "save_key" else ("openai",)
    failing(lambda: getattr(store, method)(*args), "could not write")
    assert path.read_bytes() == before
    assert [f.name for f in tmp_path.iterdir()] == ["keys.dat"]


def test_one_lock_for_each_path(tmp_path):
    stores = [SecretsStore(tmp_path, FakeCipher()) for _ in KEY_PROVIDERS]
    assert len({id(s._lock) for s in stores}) == 1
    assert SecretsStore(tmp_path / "other", FakeCipher())._lock is not stores[0]._lock
    threads = [threading.Thread(target=lambda s=s, p=p: [s.save_key(p, f"k{i}") for i in range(10)])
               for s, p in zip(stores, KEY_PROVIDERS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [stores[0].get_key(p) for p in KEY_PROVIDERS] == ["k9"] * 3


@pytest.mark.parametrize("bad", ["", "  \n", f"{KEY} x", f"{KEY}\r\nX: y", KEY + chr(0xE9), KEY * 60])
def test_bad_key_is_rejected_without_the_value(store, path, bad):
    with pytest.raises(SecretsError) as info:
        store.save_key("openai", bad)
    assert_clean(info.value)
    assert not path.exists()


def test_unknown_provider_does_not_show_the_value(store):
    for call in (store.get_key, store.remove_key, lambda p: store.save_key(p, "x")):
        with pytest.raises(SecretsError) as info:
            call(KEY)
        assert KEY not in str(info.value)
    with pytest.raises(SecretsError) as info:
        store.save_key("other", KEY)
    assert_clean(info.value)


def test_repr_has_no_key(store):
    store.save_key("openai", KEY)
    assert KEY not in repr(store) + str(store) + repr(vars(store))


# --- real DPAPI: local, no network, no Credential Manager

windows = pytest.mark.skipif(sys.platform != "win32", reason="DPAPI is a Windows function")


@windows
def test_dpapi_round_trip_and_restart(tmp_path, path):
    SecretsStore(tmp_path).save_key("openai", KEY)
    assert SecretsStore(tmp_path).get_key("openai") == KEY
    assert_no_key_in_files(tmp_path)


@windows
def test_dpapi_wrong_provider_and_changed_byte(tmp_path, path):
    store = SecretsStore(tmp_path)
    store.save_key("openai", KEY)
    blob = blobs(path)["openai"]
    put(path, {"google": blob})
    failing(lambda: store.get_key("google"), "could not decrypt")
    raw = bytearray(base64.b64decode(blob))
    raw[-1] ^= 1
    put(path, {"openai": base64.b64encode(raw).decode()})
    failing(lambda: store.get_key("openai"), "could not decrypt")
    store.remove_key("openai")
    assert not store.has_key("openai")


@windows
def test_dpapi_bytes():
    cipher = DpapiCipher()
    data = b"a\x00b" * 400
    assert cipher.decrypt(cipher.encrypt(data, b"e"), b"e") == data
    with pytest.raises(OSError):
        cipher.decrypt(cipher.encrypt(data, b"e"), b"f")


def test_remove_deletes_damaged_copies(tmp_path):
    class Plain:
        def encrypt(self, data, entropy):
            return bytes(b ^ 0x5A for b in data)

        def decrypt(self, data, entropy):
            return bytes(b ^ 0x5A for b in data)

    from app.core.secrets_store import SecretsStore as Store

    store = Store(tmp_path, Plain())
    (tmp_path / "keys.dat").write_text("damaged", encoding="utf-8")
    store.save_key("openai", "fake-key-1")
    assert (tmp_path / "keys.dat.bad").exists()
    store.remove_key("anthropic")  # no such key: the copies still go away
    assert [p.name for p in tmp_path.iterdir()] == ["keys.dat"]
    assert store.get_key("openai") == "fake-key-1"
    (tmp_path / "keys.dat").write_text("damaged", encoding="utf-8")
    store.remove_key("openai")
    assert [p.name for p in tmp_path.iterdir()] == ["keys.dat"]
    assert store.get_key("openai") is None
