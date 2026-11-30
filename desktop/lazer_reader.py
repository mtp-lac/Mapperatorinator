"""PyQt-free adapter for the compiled offline osu!lazer Realm reader helper.

Safety contract:
- Never opens the user's live ``client.realm`` with Realm directly.
- Acquires an OS-level exclusive-read handle (Windows ``CreateFileW`` with
  ``GENERIC_READ`` and ``FILE_SHARE_READ`` — denying write sharing — on both
  ``client.realm`` and ``client.realm.lock`` when present; POSIX
  ``fcntl.flock(LOCK_SH | LOCK_NB)``), proving osu!lazer is closed before
  streaming ``client.realm`` into a private temporary snapshot.
- Closes the source handles immediately after copying, then invokes the
  compiled ``LazerReader`` helper strictly against the private snapshot with
  ``IsReadOnly = true``, leaving zero bytes mutated and zero sidecars created
  in the user's osu!lazer storage directory.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

__all__ = [
    "LAZER_MARKER",
    "PROTOCOL_VERSION",
    "LazerDatabaseLockedError",
    "LazerReaderCancelled",
    "LazerReaderError",
    "LazerReaderMissingError",
    "lazer_database_fingerprint",
    "lazer_reader_argv",
    "read_lazer_catalog",
    "read_lazer_manifest",
    "resolve_lazer_reader_exe",
    "run_lazer_helper_cli",
    "snapshot_lazer_realm",
]

PROTOCOL_VERSION = 1
LAZER_MARKER = "client.realm"
_IO_CHUNK = 1024 * 1024
_REPO_ROOT = Path(__file__).resolve().parent.parent
_FORCE_DOTNET_HOST_FOR: set[Path] = set()
_WINDOWS_DLL_INIT_FAILED = (3221225794, -1073741502)

CancelCallback = Callable[[], bool]


class LazerReaderError(RuntimeError):
    """Actionable failure reading an offline osu!lazer Realm snapshot."""


class LazerDatabaseLockedError(LazerReaderError):
    """osu!lazer (or another writer) is currently holding client.realm open."""


class LazerReaderCancelled(LazerReaderError):
    """Raised when the optional cancellation callback fired."""


class LazerReaderMissingError(LazerReaderError):
    """The compiled LazerReader helper executable could not be found."""


def _check_cancel(cancel: Optional[CancelCallback]) -> None:
    if cancel is not None and cancel():
        raise LazerReaderCancelled("osu!lazer database read cancelled.")


def resolve_lazer_reader_exe() -> Path:
    """Locate the trusted compiled LazerReader executable (never inside source data)."""
    configured = os.environ.get("MAPPERATORINATOR_LAZER_READER_EXE")
    if configured:
        candidate = Path(configured).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        raise LazerReaderMissingError(
            f"MAPPERATORINATOR_LAZER_READER_EXE does not point to an existing file: {candidate}"
        )

    exe_name = "LazerReader.exe" if os.name == "nt" else "LazerReader"
    default_path = _REPO_ROOT / "tools" / "lazer_reader" / "dist" / "win-x64" / exe_name
    if default_path.is_file():
        return default_path.resolve()

    raise LazerReaderMissingError(
        f"Compiled osu!lazer reader helper not found at {default_path}. "
        "Build it with tools/lazer_reader/publish.ps1 or set MAPPERATORINATOR_LAZER_READER_EXE."
    )


def lazer_database_fingerprint(root: Path) -> Optional[tuple]:
    """Best-effort file identity + size + nanosecond mtime for client.realm."""
    db_path = Path(root) / LAZER_MARKER
    try:
        st = db_path.stat()
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _snapshot_windows(db_path: Path, lock_path: Path, dest_snapshot: Path,
                      cancel: Optional[CancelCallback]) -> tuple[tuple, tuple]:
    import ctypes
    from ctypes import wintypes

    GENERIC_READ = 0x80000000
    FILE_SHARE_READ = 0x00000001
    OPEN_EXISTING = 3
    FILE_ATTRIBUTE_NORMAL = 0x80
    ERROR_SHARING_VIOLATION = 32
    ERROR_LOCK_VIOLATION = 33
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.ReadFile.argtypes = [
        wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID,
    ]
    kernel32.ReadFile.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    def open_exclusive_read(path: Path):
        handle = kernel32.CreateFileW(
            str(path), GENERIC_READ, FILE_SHARE_READ, None,
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None,
        )
        if handle == INVALID_HANDLE_VALUE or handle is None:
            err = ctypes.get_last_error()
            if err in (ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION):
                raise LazerDatabaseLockedError(
                    f"osu!lazer is currently open and using {path.name}; close osu!lazer "
                    "before scanning or importing, or export beatmaps using File > Export as .osz."
                )
            raise OSError(None, f"WinError {err} opening {path}", str(path), err)
        return handle

    db_handle = None
    lock_handle = None
    try:
        db_handle = open_exclusive_read(db_path)
        if lock_path.is_file():
            lock_handle = open_exclusive_read(lock_path)

        before_fp = lazer_database_fingerprint(db_path.parent)
        buf = ctypes.create_string_buffer(_IO_CHUNK)
        bytes_read = wintypes.DWORD(0)

        dest_snapshot.parent.mkdir(parents=True, exist_ok=True)
        with dest_snapshot.open("wb") as writer:
            while True:
                _check_cancel(cancel)
                ok = kernel32.ReadFile(db_handle, buf, _IO_CHUNK, ctypes.byref(bytes_read), None)
                if not ok:
                    err = ctypes.get_last_error()
                    raise OSError(None, f"WinError {err} reading {db_path}", str(db_path), err)
                count = bytes_read.value
                if count == 0:
                    break
                writer.write(buf.raw[:count])

        after_fp = lazer_database_fingerprint(db_path.parent)
        return before_fp or (), after_fp or ()
    except BaseException:
        dest_snapshot.unlink(missing_ok=True)
        raise
    finally:
        if lock_handle is not None:
            kernel32.CloseHandle(lock_handle)
        if db_handle is not None:
            kernel32.CloseHandle(db_handle)


def _snapshot_posix(db_path: Path, lock_path: Path, dest_snapshot: Path,
                    cancel: Optional[CancelCallback]) -> tuple[tuple, tuple]:
    import errno
    import fcntl

    db_fd = None
    lock_fd = None
    try:
        db_fd = os.open(db_path, os.O_RDONLY)
        try:
            fcntl.flock(db_fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                raise LazerDatabaseLockedError(
                    "osu!lazer is currently open and using client.realm; close osu!lazer "
                    "before scanning or importing, or export beatmaps using File > Export as .osz."
                ) from exc
            raise
        if lock_path.is_file():
            lock_fd = os.open(lock_path, os.O_RDONLY)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                    raise LazerDatabaseLockedError(
                        "osu!lazer is currently open and using client.realm.lock; close osu!lazer "
                        "before scanning or importing, or export beatmaps using File > Export as .osz."
                    ) from exc
                raise

        before_fp = lazer_database_fingerprint(db_path.parent)
        dest_snapshot.parent.mkdir(parents=True, exist_ok=True)
        with dest_snapshot.open("wb") as writer:
            while True:
                _check_cancel(cancel)
                chunk = os.read(db_fd, _IO_CHUNK)
                if not chunk:
                    break
                writer.write(chunk)
        after_fp = lazer_database_fingerprint(db_path.parent)
        return before_fp or (), after_fp or ()
    except BaseException:
        dest_snapshot.unlink(missing_ok=True)
        raise
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(lock_fd)
        if db_fd is not None:
            try:
                fcntl.flock(db_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(db_fd)


def snapshot_lazer_realm(root: Path, dest_snapshot: Path, *,
                         cancel: Optional[CancelCallback] = None) -> tuple[tuple, tuple]:
    """Copy client.realm into ``dest_snapshot`` only while OS read-locking proves no writer is active."""
    root = Path(root).expanduser().resolve()
    db_path = root / LAZER_MARKER
    if db_path.is_symlink() or not db_path.is_file():
        raise LazerReaderError(f"osu!lazer database not found at {db_path}")
    lock_path = root / f"{LAZER_MARKER}.lock"
    _check_cancel(cancel)
    try:
        if os.name == "nt":
            return _snapshot_windows(db_path, lock_path, dest_snapshot, cancel)
        return _snapshot_posix(db_path, lock_path, dest_snapshot, cancel)
    except (LazerReaderError, LazerReaderCancelled):
        raise
    except OSError as exc:
        raise LazerReaderError(f"could not snapshot {db_path}: {exc}") from exc


def lazer_reader_argv(*subcommand_args: str) -> list[str]:
    """Build argv for invoking LazerReader, falling back to dotnet <dll> when cached."""
    exe = resolve_lazer_reader_exe()
    if exe in _FORCE_DOTNET_HOST_FOR:
        dll = exe.with_suffix(".dll")
        dotnet = shutil.which("dotnet")
        if dll.is_file() and dotnet:
            return [dotnet, str(dll), *subcommand_args]
    return [str(exe), *subcommand_args]


def _maybe_enable_dotnet_fallback(exe: Path, returncode: int) -> bool:
    """When Windows rejects a Low-Integrity apphost with 0xC0000142, switch to dotnet <dll>."""
    if os.name == "nt" and returncode in _WINDOWS_DLL_INIT_FAILED and exe not in _FORCE_DOTNET_HOST_FOR:
        dll = exe.with_suffix(".dll")
        dotnet = shutil.which("dotnet")
        if dll.is_file() and dotnet:
            _FORCE_DOTNET_HOST_FOR.add(exe)
            return True
    return False


def run_lazer_helper_cli(*subcommand_args: str, timeout: float = 60.0) -> subprocess.CompletedProcess:
    """Run a LazerReader CLI command directly (used by test fixture builders), with dotnet fallback."""
    exe = resolve_lazer_reader_exe()
    command = lazer_reader_argv(*subcommand_args)
    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0 and _maybe_enable_dotnet_fallback(exe, result.returncode):
        command = lazer_reader_argv(*subcommand_args)
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    return result


def _run_helper(subcommand_args: list[str], output_path: Path, *,
                cancel: Optional[CancelCallback] = None,
                timeout: float = 120.0) -> dict:
    exe = resolve_lazer_reader_exe()
    for _attempt in range(2):
        command = lazer_reader_argv(*subcommand_args)
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise LazerReaderError(f"could not start LazerReader helper: {exc}") from exc

        deadline = time.monotonic() + timeout
        try:
            while True:
                _check_cancel(cancel)
                if time.monotonic() > deadline:
                    raise LazerReaderError("the osu!lazer Realm reader timed out")
                try:
                    _, stderr_bytes = process.communicate(timeout=0.05)
                    break
                except subprocess.TimeoutExpired:
                    continue

            if process.returncode != 0:
                if _maybe_enable_dotnet_fallback(exe, process.returncode):
                    continue
                detail = (stderr_bytes or b"").decode("utf-8", errors="replace").strip()
                if "UNSUPPORTED_SCHEMA:" in detail or "Unsupported lazer" in detail:
                    raise LazerReaderError(f"unsupported Realm schema ({detail})")
                if "FILE_NOT_FOUND:" in detail:
                    raise LazerReaderError(f"Realm database missing ({detail})")
                raise LazerReaderError(
                    f"the osu!lazer Realm reader could not open the database snapshot ({detail or f'exit {process.returncode}'})"
                )

            try:
                payload = json.loads(output_path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as exc:
                raise LazerReaderError(f"invalid Realm reader response ({exc})") from exc

            if not isinstance(payload, dict) or payload.get("protocol_version") != PROTOCOL_VERSION:
                raise LazerReaderError("invalid Realm reader response (missing or unsupported protocol_version)")
            return payload
        finally:
            if process.poll() is None:
                process.kill()
                try:
                    process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
    raise LazerReaderError("the osu!lazer Realm reader failed to start")


def read_lazer_catalog(root: Path, *, cancel: Optional[CancelCallback] = None,
                       timeout: float = 120.0) -> dict:
    """Snapshot client.realm while lazer is closed and project stored catalog metadata."""
    resolve_lazer_reader_exe()
    with tempfile.TemporaryDirectory(prefix="lazer-catalog-") as temp_dir:
        temp_root = Path(temp_dir)
        snapshot = temp_root / "snapshot.realm"
        response = temp_root / "catalog.json"
        before_fp, after_fp = snapshot_lazer_realm(Path(root), snapshot, cancel=cancel)
        payload = _run_helper(
            ["catalog", "--database", str(snapshot), "--output", str(response)],
            response, cancel=cancel, timeout=timeout,
        )
        payload["fingerprint_before"] = before_fp
        payload["fingerprint_after"] = after_fp
        payload["fingerprint_stable"] = bool(before_fp and before_fp == after_fp)
        return payload


def read_lazer_manifest(root: Path, *, include_collections: bool = False,
                        cancel: Optional[CancelCallback] = None,
                        timeout: float = 120.0) -> dict:
    """Snapshot client.realm while lazer is closed and read the mapset/file manifest."""
    resolve_lazer_reader_exe()
    with tempfile.TemporaryDirectory(prefix="lazer-manifest-") as temp_dir:
        temp_root = Path(temp_dir)
        snapshot = temp_root / "snapshot.realm"
        response = temp_root / "manifest.json"
        snapshot_lazer_realm(Path(root), snapshot, cancel=cancel)
        subcommand = ["manifest", "--database", str(snapshot), "--output", str(response)]
        if include_collections:
            subcommand.append("--include-collections")
        return _run_helper(subcommand, response, cancel=cancel, timeout=timeout)
