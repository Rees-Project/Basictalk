"""Build Basictalk.exe with PyInstaller, or install a build into a folder.

Build (default):
    .venv\\Scripts\\python build_app.py [--dist DIR] [--work DIR]

Install (uses the build in --dist, does not rebuild):
    .venv\\Scripts\\python build_app.py --install FOLDER [--dist DIR]

The install step replaces Basictalk.exe and _internal only. It never
changes data\\ or an existing models.json. A new models.json that differs
is written as models.new.json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
APP_NAME = "Basictalk"
EXE_NAME = f"{APP_NAME}.exe"
INTERNAL_NAME = "_internal"
ICON_FILE = REPO_ROOT / "app" / "assets" / "basictalk.ico"
MODELS_NAME = "models.json"
MODELS_NEW_NAME = "models.new.json"
STAGING_NAME = ".install-staging"
BACKUP_NAME = ".install-backup"
DONE_NAME = ".install-done"  # the backup after a complete swap, safe to delete
MANIFEST_NAME = "manifest.json"
SWAP_NAMES = (EXE_NAME, INTERNAL_NAME)


class InstallError(Exception):
    """Raised when an install is refused or fails. The old app stays usable."""


# ---------------------------------------------------------------- paths

def _real(path: Path | str) -> str:
    """Return the real absolute path. Junctions are resolved. Case is kept for messages."""
    return os.path.realpath(os.path.abspath(str(path)))


def _key(path: Path | str) -> str:
    """Return the real path folded for comparison. Windows paths ignore case."""
    return os.path.normcase(_real(path))


def _inside(child: Path | str, parent: Path | str) -> bool:
    """Return True when child is parent or lies under parent (real paths)."""
    c = _key(child)
    p = _key(parent)
    try:
        return os.path.commonpath([c, p]) == p
    except ValueError:  # different drives
        return False


def _remove(path: Path) -> None:
    """Delete a file or folder. Errors are raised, never ignored."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def _discard(path: Path) -> None:
    """Delete what the app no longer needs. A leftover is deleted by the next install."""
    try:
        _remove(path)
    except OSError:
        pass


def _exe_in_use(exe: Path) -> bool:
    """Return True when Windows refuses write access to an existing exe (it runs)."""
    if not exe.exists():
        return False
    try:
        with open(exe, "r+b"):
            pass
    except OSError:
        return True
    return False


# ---------------------------------------------------------------- build

def _check_build_folder(out: Path) -> None:
    """Refuse a build folder that PyInstaller would delete with user data or a changed models.json."""
    if (out / "data").exists():
        raise RuntimeError(f"refused: {out / 'data'} exists. PyInstaller would delete it. "
                           "Move it away first. No file was deleted.")
    models = out / MODELS_NAME
    if models.exists():
        src = REPO_ROOT / "app" / MODELS_NAME
        if models.read_bytes() != src.read_bytes():
            raise RuntimeError(f"refused: {models} differs from {src}. "
                               "Move it away first. No file was deleted.")


def build(dist: Path, work: Path) -> Path:
    """Run PyInstaller and return the onedir folder. Adds models.json beside the exe."""
    dist = dist.resolve()
    work = work.resolve()
    out = dist / APP_NAME
    _check_build_folder(out)  # before PyInstaller, which deletes dist/Basictalk
    spec_dir = work / "spec"
    for folder in (dist, work, spec_dir):
        folder.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconsole", "--onedir", "--noconfirm",
        "--name", APP_NAME,
        "--icon", str(ICON_FILE),
        "--add-data", f"{ICON_FILE}{os.pathsep}assets",
        "--distpath", str(dist),
        "--workpath", str(work / "pyinstaller"),
        "--specpath", str(spec_dir),
        "--paths", str(REPO_ROOT),
        str(REPO_ROOT / "app" / "main.py"),
    ]
    # Keep the PyInstaller cache inside the work folder, not in %LOCALAPPDATA%.
    env = dict(os.environ, PYINSTALLER_CONFIG_DIR=str(work / "pyi-config"))
    subprocess.run(cmd, check=True, env=env, cwd=str(REPO_ROOT))
    if not (out / EXE_NAME).is_file():
        raise RuntimeError(f"build did not create {out / EXE_NAME}")
    if (out / "data").exists():
        raise RuntimeError(f"build must not contain data: {out / 'data'}")
    shutil.copyfile(REPO_ROOT / "app" / MODELS_NAME, out / MODELS_NAME)
    return out


# ---------------------------------------------------------------- install

def _check_source(source: Path) -> None:
    if not (source / EXE_NAME).is_file() or not (source / INTERNAL_NAME).is_dir():
        raise InstallError(f"no build found in {source}. Run build_app.py first.")
    if not (source / MODELS_NAME).is_file():
        raise InstallError(f"no {MODELS_NAME} in {source}. Run build_app.py first.")


def check_target(target: Path, source: Path, repo_root: Path = REPO_ROOT) -> None:
    """Refuse a target folder that must not receive an install. Writes nothing."""
    target_real = _real(target)
    if os.path.dirname(target_real) == target_real:
        raise InstallError(f"refused: {target_real} is a drive root")
    if _inside(target_real, repo_root) or _inside(repo_root, target_real):
        raise InstallError(f"refused: {target_real} is inside the repo, or is a parent of the repo")
    source_real = _real(source)
    for other in (source_real, os.path.dirname(source_real)):  # build folder and dist folder
        if _inside(target_real, other) or _inside(other, target_real):
            raise InstallError(f"refused: {target_real} overlaps the build folder {other}")
    if os.path.exists(target_real):
        if not os.path.isdir(target_real):
            raise InstallError(f"refused: {target_real} is not a folder")
        entries = list(Path(target_real).iterdir())
        interrupted = (Path(target_real) / BACKUP_NAME).exists()
        # A first install that stopped leaves only these names.
        own = {MODELS_NAME, MODELS_NAME + ".tmp", STAGING_NAME, DONE_NAME}
        interrupted = interrupted or {e.name for e in entries} <= own
        if entries and not (Path(target_real) / EXE_NAME).is_file() and not interrupted:
            raise InstallError(f"refused: {target_real} is not empty and has no {EXE_NAME}")
    if _exe_in_use(Path(target_real) / EXE_NAME):
        raise InstallError(f"refused: {EXE_NAME} in {target_real} is running. Close it first.")
    if _exe_in_use(Path(target_real) / BACKUP_NAME / EXE_NAME):
        raise InstallError(f"refused: old {EXE_NAME} in the backup folder is running. Close it first.")


def _move(src: Path, dst: Path) -> None:
    """Rename one item. Kept as a function so tests can stop a step."""
    os.rename(src, dst)


def _restore_old_app(target: Path) -> None:
    """Put the old exe and _internal back from an interrupted swap. Remove partial new items.

    Only the backup folder named in its manifest is removed, and only after the restore ends.
    """
    _remove(target / STAGING_NAME)  # copies of the new build only
    _remove(target / DONE_NAME)  # the old app of a complete install
    backup = target / BACKUP_NAME
    if not backup.exists():
        return
    manifest = backup / MANIFEST_NAME
    if not manifest.is_file():
        if any(backup.iterdir()):
            raise InstallError(f"unknown state. Backup kept at {backup}. Check it by hand.")
        _remove(backup)  # an empty backup from a stop before the manifest
        return
    old_names = set(json.loads(manifest.read_text(encoding="utf-8")))
    for name in SWAP_NAMES:
        dst = target / name
        src = backup / name
        if name in old_names:
            if src.exists():  # the old item was moved out; put it back
                _remove(dst)  # a partial new item, if any
                _move(src, dst)
            # else the old item never moved; dst is still the old item
        else:
            _remove(dst)  # no old item existed; the new item is partial or complete
    _remove(backup)


def _rollback_swap(target: Path) -> None:
    """Undo a failed swap. Kept as a function so tests can stop the rollback."""
    _restore_old_app(target)


def _swap_app_files(source: Path, target: Path) -> None:
    """Replace exe and _internal. Roll back to the old files if a step fails or Ctrl+C runs."""
    staging = target / STAGING_NAME
    backup = target / BACKUP_NAME
    try:
        _remove(staging)
        staging.mkdir()
        shutil.copy2(source / EXE_NAME, staging / EXE_NAME)
        shutil.copytree(source / INTERNAL_NAME, staging / INTERNAL_NAME)
    except OSError as exc:
        _remove(staging)
        raise InstallError(f"copy failed, the old app is unchanged: {exc}") from exc

    old_names = [name for name in SWAP_NAMES if (target / name).exists()]
    backup.mkdir()
    _write_bytes_atomic(backup / MANIFEST_NAME, json.dumps(old_names).encode("utf-8"))
    try:
        for name in SWAP_NAMES:
            if name in old_names:
                _move(target / name, backup / name)
            _move(staging / name, target / name)
        # This rename ends the swap. A partly deleted backup must never be restored.
        _move(backup, target / DONE_NAME)
    except BaseException as exc:
        try:
            _rollback_swap(target)
        except BaseException as rollback_exc:
            raise InstallError(
                f"install stopped and the rollback failed. The old files are in {backup}: "
                f"{rollback_exc}") from exc
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise InstallError(f"swap failed, the old app is restored: {exc}") from exc
    _discard(staging)
    _discard(target / DONE_NAME)


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _sync_models(source: Path, target: Path) -> tuple[str, bool, bool]:
    """Install models.json, or write models.new.json when the file differs.

    Return the report, True when this call created models.json, and True when it wrote
    models.new.json. The caller removes what this call wrote when the swap fails.
    """
    new_data = (source / MODELS_NAME).read_bytes()
    current = target / MODELS_NAME
    try:
        if not current.exists():
            _write_bytes_atomic(current, new_data)
            return "installed models.json", True, False
        if current.read_bytes() == new_data:
            return "models.json unchanged", False, False
        _write_bytes_atomic(target / MODELS_NEW_NAME, new_data)
    except OSError as exc:
        raise InstallError(f"cannot write {MODELS_NAME}. The old app is unchanged: {exc}") from exc
    return "models.json kept, wrote models.new.json", False, True


def install(source: Path, target: Path, repo_root: Path = REPO_ROOT) -> str:
    """Install the build in source into target. Return a one-line report."""
    _check_source(source)
    check_target(target, source, repo_root)  # all refusals run before the first write
    target_real = Path(_real(target))
    try:
        target_real.mkdir(parents=True, exist_ok=True)
        _restore_old_app(target_real)  # finish or undo an earlier interrupted install
        models_note, created_models, wrote_new = _sync_models(source, target_real)
        try:
            _swap_app_files(source, target_real)
        except BaseException:
            for flag, name in ((created_models, MODELS_NAME), (wrote_new, MODELS_NEW_NAME)):
                if flag:
                    try:
                        _remove(target_real / name)
                    except OSError:
                        pass
            raise
    except OSError as exc:
        raise InstallError(f"install stopped: {exc}") from exc
    return f"installed {EXE_NAME} and {INTERNAL_NAME} into {target_real}; {models_note}"


# ---------------------------------------------------------------- shortcut

def make_desktop_shortcut(target: Path) -> Path:
    """Create or replace Basictalk.lnk on the desktop. It starts the exe in target."""
    exe = Path(_real(target)) / EXE_NAME
    script = (
        "$d=[Environment]::GetFolderPath('Desktop');"
        "$s=(New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d 'Basictalk.lnk'));"
        f"$s.TargetPath='{exe}';$s.WorkingDirectory='{exe.parent}';"
        f"$s.IconLocation='{exe},0';$s.Description='Basictalk';$s.Save();"
        "Join-Path $d 'Basictalk.lnk'"
    )
    done = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                          capture_output=True, text=True)
    if done.returncode != 0:
        raise InstallError(f"desktop shortcut failed: {done.stderr.strip()}")
    return Path(done.stdout.strip())


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or install Basictalk.")
    parser.add_argument("--dist", default=str(REPO_ROOT / "dist"),
                        help="PyInstaller dist folder (default: dist)")
    parser.add_argument("--work", default=str(REPO_ROOT / "build"),
                        help="PyInstaller work folder (default: build)")
    parser.add_argument("--install", metavar="FOLDER",
                        help="install the build in --dist into FOLDER; no build runs")
    parser.add_argument("--desktop-shortcut", action="store_true",
                        help="with --install: create a desktop shortcut with the app icon")
    args = parser.parse_args(argv)
    if args.install is not None:
        try:
            print(install(Path(args.dist).resolve() / APP_NAME, Path(args.install)))
            if args.desktop_shortcut:
                print(f"desktop shortcut: {make_desktop_shortcut(Path(args.install))}")
        except InstallError as exc:
            print(f"install stopped: {exc}", file=sys.stderr)
            return 1
        return 0
    out = build(Path(args.dist), Path(args.work))
    print(f"built {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
