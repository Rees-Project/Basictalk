"""Offline tests for build_app.py. No PyInstaller run, no vendor call, no real data."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

import build_app
from build_app import InstallError, check_target, install


class SimulatedKill(BaseException):
    """Stands in for a process kill. Code under test must not catch it as an error."""


def _make_source(root: Path) -> Path:
    """Return a fake onedir build with a new exe, _internal and models.json."""
    src = root / "dist" / "Basictalk"
    (src / "_internal" / "PySide6").mkdir(parents=True)
    (src / "Basictalk.exe").write_bytes(b"NEW-EXE")
    (src / "_internal" / "lib_new.dll").write_bytes(b"NEW-DLL")
    (src / "_internal" / "PySide6" / "qwindows.dll").write_bytes(b"NEW-PLUGIN")
    (src / "models.json").write_bytes(b'{"models": ["new"]}\n')
    return src


def _make_old_app(target: Path) -> None:
    """Write an old exe, an old _internal, a user data folder and a key file."""
    (target / "_internal").mkdir(parents=True, exist_ok=True)
    (target / "Basictalk.exe").write_bytes(b"OLD-EXE")
    (target / "_internal" / "lib_old.dll").write_bytes(b"OLD-DLL")
    (target / "data").mkdir(exist_ok=True)
    (target / "data" / "keys.dat").write_bytes(b"\x01\x02DPAPI-BLOB")
    (target / "data" / "chat.jsonl").write_bytes(b'{"role": "user"}\n')


def _snapshot(folder: Path) -> dict[str, bytes]:
    """Return a map of relative path to bytes for every file under folder."""
    result: dict[str, bytes] = {}
    if not folder.exists():
        return result
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            result[path.relative_to(folder).as_posix()] = path.read_bytes()
    return result


def _app_files(folder: Path) -> dict[str, bytes]:
    """Return the bytes of the exe and _internal only."""
    result = {}
    for key, value in _snapshot(folder).items():
        if key == "Basictalk.exe" or key.startswith("_internal/"):
            result[key] = value
    return result


def _stop_at(k: int, exc: BaseException, monkeypatch, always_after: bool = False) -> dict:
    """Make the k-th rename raise exc. With always_after, every later rename raises too."""
    real = build_app._move
    calls = {"n": 0}

    def fake(src_path, dst_path):
        calls["n"] += 1
        if calls["n"] == k or (always_after and calls["n"] > k):
            raise exc
        real(src_path, dst_path)

    monkeypatch.setattr(build_app, "_move", fake)
    return calls


@pytest.fixture
def layout(tmp_path: Path):
    repo = tmp_path / "repo"
    (repo / "app").mkdir(parents=True)
    (repo / "data").mkdir()
    (repo / "data" / "keys.dat").write_bytes(b"repo key blob")
    src = _make_source(tmp_path)
    target = tmp_path / "install"
    return repo, src, target


@pytest.fixture
def upgrade(layout):
    """An old app with data and an edited models.json, ready for an upgrade."""
    repo, src, target = layout
    _make_old_app(target)
    (target / "models.json").write_bytes(b'{"models": ["old edit"]}\n')
    return repo, src, target


# ---------------------------------------------------------------- basic install

def test_install_into_new_folder_copies_app_and_models(layout):
    repo, src, target = layout
    report = install(src, target, repo)
    assert (target / "Basictalk.exe").read_bytes() == b"NEW-EXE"
    assert (target / "_internal" / "lib_new.dll").read_bytes() == b"NEW-DLL"
    assert (target / "_internal" / "PySide6" / "qwindows.dll").read_bytes() == b"NEW-PLUGIN"
    assert (target / "models.json").read_bytes() == b'{"models": ["new"]}\n'
    assert not (target / "data").exists()
    assert "installed" in report


def test_install_into_empty_folder_is_allowed(layout):
    repo, src, target = layout
    target.mkdir()
    install(src, target, repo)
    assert (target / "Basictalk.exe").read_bytes() == b"NEW-EXE"


def test_upgrade_keeps_data_and_edited_models_by_byte(upgrade):
    repo, src, target = upgrade
    data_before = _snapshot(target / "data")
    edited = (target / "models.json").read_bytes()

    report = install(src, target, repo)

    assert _snapshot(target / "data") == data_before
    assert (target / "models.json").read_bytes() == edited
    assert (target / "models.new.json").read_bytes() == b'{"models": ["new"]}\n'
    assert (target / "Basictalk.exe").read_bytes() == b"NEW-EXE"
    assert not (target / "_internal" / "lib_old.dll").exists()
    assert (target / "_internal" / "lib_new.dll").read_bytes() == b"NEW-DLL"
    assert "models.new.json" in report


def test_identical_models_writes_no_new_file(layout):
    repo, src, target = layout
    _make_old_app(target)
    (target / "models.json").write_bytes((src / "models.json").read_bytes())
    install(src, target, repo)
    assert not (target / "models.new.json").exists()
    assert (target / "models.json").read_bytes() == b'{"models": ["new"]}\n'


def test_leftover_staging_is_removed(layout):
    repo, src, target = layout
    _make_old_app(target)
    (target / build_app.STAGING_NAME).mkdir()
    install(src, target, repo)
    assert not (target / build_app.STAGING_NAME).exists()
    assert not (target / build_app.BACKUP_NAME).exists()


# ---------------------------------------------------------------- refusals

def test_refuses_drive_root_before_any_write(tmp_path: Path):
    anchor = Path(tmp_path.anchor)
    src = _make_source(tmp_path)
    with pytest.raises(InstallError, match="drive root"):
        check_target(anchor, src, tmp_path / "repo")


def test_refuses_repo_folder(layout):
    repo, src, _ = layout
    _make_old_app(repo)
    before = _snapshot(repo)
    with pytest.raises(InstallError, match="repo"):
        install(src, repo, repo)
    assert _snapshot(repo) == before


def test_refuses_parent_of_repo(layout):
    repo, src, _ = layout
    with pytest.raises(InstallError, match="repo"):
        install(src, repo.parent, repo)
    assert not (repo.parent / "Basictalk.exe").exists()


def test_refuses_folder_inside_repo(layout):
    repo, src, _ = layout
    with pytest.raises(InstallError, match="inside the repo"):
        install(src, repo / "sub", repo)
    assert not (repo / "sub").exists()


def test_refuses_non_empty_folder_without_exe(layout):
    repo, src, target = layout
    (target / "data").mkdir(parents=True)
    (target / "data" / "keys.dat").write_bytes(b"user data")
    before = _snapshot(target)
    with pytest.raises(InstallError, match="not empty"):
        install(src, target, repo)
    assert _snapshot(target) == before


def test_refuses_folder_where_exe_runs(upgrade, monkeypatch):
    repo, src, target = upgrade
    before = _snapshot(target)
    monkeypatch.setattr(build_app, "_exe_in_use", lambda exe: True)
    with pytest.raises(InstallError, match="running"):
        install(src, target, repo)
    assert _snapshot(target) == before


def test_refuses_when_source_has_no_build(layout):
    repo, _, target = layout
    empty_src = repo.parent / "empty"
    empty_src.mkdir()
    with pytest.raises(InstallError, match="no build"):
        install(empty_src, target, repo)
    assert not target.exists()


def test_refuses_target_equal_to_build_folder(layout):
    repo, src, _ = layout
    _make_old_app(src)
    before = _snapshot(src)
    with pytest.raises(InstallError, match="overlaps"):
        install(src, src, repo)
    assert _snapshot(src) == before


def test_refuses_target_inside_build_folder(layout):
    repo, src, _ = layout
    with pytest.raises(InstallError, match="overlaps"):
        install(src, src / "_internal" / "x", repo)
    assert not (src / "_internal" / "x").exists()


def test_refuses_target_equal_to_dist_folder(layout):
    repo, src, _ = layout
    with pytest.raises(InstallError, match="overlaps"):
        install(src, src.parent, repo)
    assert not (src.parent / "Basictalk.exe").exists()


def test_refuses_target_that_contains_dist_folder(tmp_path: Path):
    repo = tmp_path / "elsewhere"
    repo.mkdir()
    outer = tmp_path / "outer"
    src = _make_source(outer)
    with pytest.raises(InstallError, match="overlaps"):
        install(src, outer, repo)
    assert not (outer / "Basictalk.exe").exists()


def _junction(link: Path, target: Path) -> bool:
    """Create a directory junction. Return False when the system cannot make one."""
    result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                            capture_output=True, text=True)
    return result.returncode == 0


def test_refuses_junction_that_points_into_repo(layout):
    repo, src, _ = layout
    link = repo.parent / "link_to_repo"
    if not _junction(link, repo):
        pytest.skip("cannot create a directory junction here")
    try:
        with pytest.raises(InstallError, match="inside the repo"):
            install(src, link, repo)
        assert not (repo / "Basictalk.exe").exists()
    finally:
        os.rmdir(link)


def test_refuses_junction_that_points_into_build_folder(layout):
    repo, src, _ = layout
    link = repo.parent / "link_to_build"
    if not _junction(link, src):
        pytest.skip("cannot create a directory junction here")
    try:
        with pytest.raises(InstallError, match="overlaps"):
            install(src, link, repo)
        assert _snapshot(src) == _snapshot(src)
        assert (src / "Basictalk.exe").read_bytes() == b"NEW-EXE"
    finally:
        os.rmdir(link)


# ---------------------------------------------------------------- failures and recovery

def test_failed_copy_leaves_old_app_usable(upgrade, monkeypatch):
    repo, src, target = upgrade
    before = _snapshot(target)

    def broken_copytree(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(build_app.shutil, "copytree", broken_copytree)
    with pytest.raises(InstallError, match="copy failed"):
        install(src, target, repo)
    assert _snapshot(target) == before
    assert not (target / build_app.STAGING_NAME).exists()


def test_failed_swap_rolls_back_exe_and_internal(upgrade, monkeypatch):
    repo, src, target = upgrade
    before = _snapshot(target)
    real_move = build_app._move
    calls = {"n": 0}

    def fail_on_fourth(src_path, dst_path):
        calls["n"] += 1
        if calls["n"] == 4:  # new _internal placed after old exe was swapped
            raise OSError("access denied")
        real_move(src_path, dst_path)

    monkeypatch.setattr(build_app, "_move", fail_on_fourth)
    with pytest.raises(InstallError, match="restored"):
        install(src, target, repo)
    assert _snapshot(target) == before
    assert not (target / build_app.BACKUP_NAME).exists()
    assert not (target / build_app.STAGING_NAME).exists()


def test_install_never_touches_data_when_swap_fails(upgrade, monkeypatch):
    repo, src, target = upgrade
    data_before = _snapshot(target / "data")

    def always_fail(src_path, dst_path):
        raise OSError("locked")

    monkeypatch.setattr(build_app, "_move", always_fail)
    with pytest.raises(InstallError):
        install(src, target, repo)
    assert _snapshot(target / "data") == data_before


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_keyboard_interrupt_after_each_rename_rolls_back(upgrade, monkeypatch, k):
    repo, src, target = upgrade
    before = _snapshot(target)
    _stop_at(k, KeyboardInterrupt(), monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        install(src, target, repo)
    assert _snapshot(target) == before
    assert not (target / build_app.BACKUP_NAME).exists()


@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_kill_after_each_rename_then_rerun_installs_new_app(upgrade, monkeypatch, k):
    """A kill skips the rollback. The next run must finish or undo the stop by itself."""
    repo, src, target = upgrade
    data_before = _snapshot(target / "data")
    _stop_at(k, SimulatedKill(), monkeypatch)

    def no_rollback(target_dir):
        raise SimulatedKill()

    monkeypatch.setattr(build_app, "_rollback_swap", no_rollback)
    with pytest.raises(InstallError):
        install(src, target, repo)
    assert (target / build_app.BACKUP_NAME).exists()  # the stop left the backup in place

    monkeypatch.undo()
    install(src, target, repo)

    assert _app_files(target) == _app_files(src)
    assert _snapshot(target / "data") == data_before
    assert not (target / build_app.BACKUP_NAME).exists()
    assert not (target / build_app.STAGING_NAME).exists()


@pytest.mark.parametrize("k", [1, 2])
def test_kill_during_first_install_leaves_no_partial_app(layout, monkeypatch, k):
    repo, src, target = layout
    target.mkdir()
    _stop_at(k, SimulatedKill(), monkeypatch)

    def no_rollback(target_dir):
        raise SimulatedKill()

    monkeypatch.setattr(build_app, "_rollback_swap", no_rollback)
    with pytest.raises(InstallError):
        install(src, target, repo)

    monkeypatch.undo()
    install(src, target, repo)
    assert _app_files(target) == _app_files(src)
    assert (target / "models.json").read_bytes() == (src / "models.json").read_bytes()


def test_rollback_failure_keeps_backup_and_gives_its_path(upgrade, monkeypatch):
    repo, src, target = upgrade
    target_real = Path(os.path.realpath(target))
    _stop_at(3, OSError("access denied"), monkeypatch, always_after=True)
    with pytest.raises(InstallError) as info:
        install(src, target, repo)
    backup = target_real / build_app.BACKUP_NAME
    assert str(backup) in str(info.value)
    assert (backup / "Basictalk.exe").read_bytes() == b"OLD-EXE"

    monkeypatch.undo()
    install(src, target, repo)
    assert _app_files(target) == _app_files(src)
    assert not backup.exists()


def test_leftover_backup_with_complete_new_app_gives_new_app(upgrade):
    """A stop after the swap, before the backup was removed, must not mix versions."""
    repo, src, target = upgrade
    data_before = _snapshot(target / "data")
    backup = target / build_app.BACKUP_NAME
    backup.mkdir()
    shutil.move(str(target / "Basictalk.exe"), str(backup / "Basictalk.exe"))
    shutil.move(str(target / "_internal"), str(backup / "_internal"))
    (backup / build_app.MANIFEST_NAME).write_text('["Basictalk.exe", "_internal"]', encoding="utf-8")
    shutil.copy2(src / "Basictalk.exe", target / "Basictalk.exe")
    shutil.copytree(src / "_internal", target / "_internal")

    install(src, target, repo)

    assert _app_files(target) == _app_files(src)
    assert _snapshot(target / "data") == data_before
    assert not backup.exists()


def test_recovery_refuses_unknown_backup_and_keeps_it(layout):
    repo, src, target = layout
    backup = target / build_app.BACKUP_NAME
    backup.mkdir(parents=True)
    (backup / "unknown.bin").write_bytes(b"keep me")
    with pytest.raises(InstallError, match="unknown state"):
        install(src, target, repo)
    assert (backup / "unknown.bin").read_bytes() == b"keep me"


def test_backup_state_with_data_is_allowed_to_recover(upgrade):
    """The non-empty check must accept an interrupted install that has no exe."""
    repo, src, target = upgrade
    data_before = _snapshot(target / "data")
    backup = target / build_app.BACKUP_NAME
    backup.mkdir()
    shutil.move(str(target / "Basictalk.exe"), str(backup / "Basictalk.exe"))
    (backup / build_app.MANIFEST_NAME).write_text('["Basictalk.exe"]', encoding="utf-8")
    install(src, target, repo)
    assert _app_files(target) == _app_files(src)
    assert _snapshot(target / "data") == data_before


# ---------------------------------------------------------------- models.json

def test_models_write_error_on_first_install_leaves_no_app(layout, monkeypatch):
    repo, src, target = layout

    def broken_write(path, data):
        raise OSError("disk full")

    monkeypatch.setattr(build_app, "_write_bytes_atomic", broken_write)
    with pytest.raises(InstallError, match="models.json"):
        install(src, target, repo)
    assert not (target / "Basictalk.exe").exists()
    assert not (target / "_internal").exists()


def test_models_write_error_on_upgrade_keeps_old_app(upgrade, monkeypatch):
    repo, src, target = upgrade
    before = _snapshot(target)

    def broken_write(path, data):
        raise OSError("disk full")

    monkeypatch.setattr(build_app, "_write_bytes_atomic", broken_write)
    with pytest.raises(InstallError, match="models.json"):
        install(src, target, repo)
    assert _snapshot(target) == before


def test_failed_first_swap_removes_the_models_it_created(layout, monkeypatch):
    repo, src, target = layout
    _stop_at(1, KeyboardInterrupt(), monkeypatch)
    with pytest.raises(KeyboardInterrupt):
        install(src, target, repo)
    assert not (target / "models.json").exists()
    assert not (target / "Basictalk.exe").exists()


# ---------------------------------------------------------------- build guard

def test_build_refuses_existing_data_folder(layout, monkeypatch):
    repo, _, _ = layout
    dist = repo.parent / "dist_build"
    out = dist / "Basictalk"
    (out / "data").mkdir(parents=True)
    (out / "data" / "keys.dat").write_bytes(b"user data")
    monkeypatch.setattr(build_app, "REPO_ROOT", repo)
    monkeypatch.setattr(build_app.subprocess, "run", _fail_run)
    with pytest.raises(RuntimeError, match="data"):
        build_app.build(dist, repo.parent / "work")
    assert (out / "data" / "keys.dat").read_bytes() == b"user data"


def test_build_refuses_changed_models_json(layout, monkeypatch):
    repo, _, _ = layout
    (repo / "app").mkdir(exist_ok=True)
    (repo / "app" / "models.json").write_bytes(b'{"models": ["repo"]}\n')
    dist = repo.parent / "dist_build"
    out = dist / "Basictalk"
    out.mkdir(parents=True)
    (out / "models.json").write_bytes(b'{"models": ["user edit"]}\n')
    monkeypatch.setattr(build_app, "REPO_ROOT", repo)
    monkeypatch.setattr(build_app.subprocess, "run", _fail_run)
    with pytest.raises(RuntimeError, match="differs"):
        build_app.build(dist, repo.parent / "work")
    assert (out / "models.json").read_bytes() == b'{"models": ["user edit"]}\n'


def _fail_run(*args, **kwargs):
    raise AssertionError("PyInstaller must not run after a refused check")


# ---------------------------------------------------------------- helpers

def test_exe_probe_reports_free_file_as_not_running(tmp_path: Path):
    exe = tmp_path / "Basictalk.exe"
    exe.write_bytes(b"x")
    assert build_app._exe_in_use(exe) is False
    assert build_app._exe_in_use(tmp_path / "missing.exe") is False


def test_path_check_ignores_case(tmp_path: Path):
    repo = tmp_path / "Repo"
    repo.mkdir()
    upper = Path(str(repo).upper())
    assert build_app._inside(repo, upper)
    assert build_app._inside(upper, repo)


# --- the end of a complete install

@pytest.mark.parametrize("old", [True, False])
def test_a_partly_deleted_backup_never_mixes_versions(tmp_path, monkeypatch, old):
    src, target = _make_source(tmp_path / "src"), tmp_path / "app"
    if old:
        _make_old_app(target)
    real = shutil.rmtree

    def part(path, *args, **kwargs):  # delete only the old exe, then fail
        if Path(path).name.startswith((".install-backup", ".install-done")):
            (Path(path) / "Basictalk.exe").unlink(missing_ok=True)
            raise PermissionError("locked")
        real(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(build_app.shutil, "rmtree", part)
        install(src, target, tmp_path / "repo")
    assert _app_files(target) == _app_files(src)
    assert (target / "models.json").read_bytes() == (src / "models.json").read_bytes()

    def no_copy(*_args, **_kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(build_app.shutil, "copy2", no_copy)
        with pytest.raises(InstallError):
            install(src, target, tmp_path / "repo")
    assert _app_files(target) == _app_files(src)
    install(src, target, tmp_path / "repo")
    assert not (target / ".install-done").exists()


def test_a_first_install_that_stopped_before_the_swap_can_run_again(tmp_path):
    src, target = _make_source(tmp_path / "src"), tmp_path / "app"
    (target / ".install-staging").mkdir(parents=True)
    (target / "models.json").write_bytes(b"{}")
    install(src, target, tmp_path / "repo")
    assert _app_files(target) == _app_files(src)
    assert (target / "models.json").read_bytes() == b"{}"
