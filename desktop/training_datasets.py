"""Offline MMRS dataset import for training data preparation.

Ingests local sources into the flat MMRS layout consumed by
``osuT5.osuT5.dataset.mmrs_dataset`` (``metadata.parquet`` plus
``data/<mapset folder>/`` holding the audio and ``.osu`` files):

- osu!Stable-style ``Songs`` folders (scanned recursively for mapset folders),
- prepared map folders (any folder tree containing mapset folders),
- ``.osz`` archives, extracted into a private staging directory,
- native osu!lazer Realm storage and its content-addressed file store.

``.osz`` files found inside folder sources (Stable keeps some in ``Songs``;
lazer's ``exports`` folder contains them) are imported as well.

Conversion reuses the parsing and ID allocation helpers from
``make_mmrs_dataset.py`` (``parse_osu``, ``find_audio``, ``IdAllocator``,
``safe_name``, ...) so imported datasets keep the exact MMRS schema, status
codes, and preserve-or-synthesize ID semantics of the offline converter.
Real ``BeatmapSetID``/``BeatmapID`` values are kept where valid; collisions
and missing ids fall back to synthetic ids from ``id_start``.

Archive hardening
-----------------
Every ``.osz`` is treated as untrusted input:

- entry names are validated against zip-slip, absolute paths, drive letters,
  UNC shares, ``..`` traversal, and Windows reserved device names;
- entries whose mode marks them as symlinks or special files are rejected;
  only regular files are extracted and symlinks are never created;
- declared uncompressed sizes are checked against :class:`ArchiveLimits`
  before extraction, and the bytes actually written are bounded while
  streaming, so headers that lie cannot exhaust the disk;
- archives are extracted into a temporary staging directory; a rejected or
  cancelled archive leaves no partial files, and source files are never
  modified.

osu!lazer
---------
The native reader copies ``client.realm`` to a private temporary directory,
opens that snapshot read-only using the installed lazer Realm SDK, validates
its persisted BeatmapSet/RealmNamedFileUsage/File mapping, and reconstructs
beatmaps plus their referenced audio from the SHA-256 file store. The game
installation and original database/store are never written to. Close lazer
before importing so the snapshot is consistent.

This optional path requires PowerShell 7 (``pwsh``) and lazer's installed
``Realm.dll`` and matching native dependencies, discovered in the installed
``LOCALAPPDATA/osulazer/current`` application or through osu!'s executable on PATH. ``MAPPERATORINATOR_LAZER_REALM_DIR`` can point
to another application directory. Missing runtimes, incompatible schemas, and
unreadable databases raise :class:`LazerInstallError` with a supported fallback:
export mapsets from lazer using ``File > Export as .osz`` and import those files.
Deleted mapsets are excluded; incomplete or corrupt mapsets are reported in
``skipped`` rather than paired with guessed audio.

This module is deliberately free of PyQt and model imports so it can run in
the desktop UI process, CLI tools, and tests alike. Progress and cancellation
are optional callbacks; cancellation raises :class:`ImportCancelled` at safe
boundaries and never leaves a partially written dataset behind.

Typical use::

    preview = preview_import(["D:/osu!/Songs", "D:/downloads/mapset.osz"])
    if preview.beatmaps:
        summary = import_dataset(["D:/osu!/Songs", "D:/downloads/mapset.osz"],
                                 "datasets/custom", status="ranked", user_id=-1)
"""

from __future__ import annotations

import calendar
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Callable, Optional, Sequence

import pandas as pd

from make_mmrs_dataset import (
    AUDIO_EXTS,
    MODE_NAMES,
    SR_RATES,
    STATUS_CODES,
    IdAllocator,
    audio_length,
    find_audio,
    first_bpm,
    fnum,
    has_storyboard,
    has_video,
    object_stats,
    parse_osu,
    rosu_stats,
    safe_name,
)

__all__ = [
    "ArchiveLimits",
    "DatasetImportError",
    "DEFAULT_ID_START",
    "ImportCancelled",
    "ImportPreview",
    "ImportProgress",
    "ImportSkipped",
    "ImportSummary",
    "LazerInstallError",
    "VALID_STATUSES",
    "import_dataset",
    "preview_import",
]

DEFAULT_ID_START = 90_000_000
VALID_STATUSES = tuple(sorted(STATUS_CODES))
LAZER_MARKER = "client.realm"
_IO_CHUNK = 1024 * 1024
# Entry names that would resolve to Windows devices instead of regular files.
_WINDOWS_RESERVED = {
    "con", "prn", "aux", "nul",
    *(f"com{index}" for index in range(1, 10)),
    *(f"lpt{index}" for index in range(1, 10)),
}
# Characters Windows cannot use in file names; archives must stay portable.
_WINDOWS_INVALID = '<>:"|?*'


class DatasetImportError(RuntimeError):
    """User-facing import failure."""


class LazerInstallError(DatasetImportError):
    """Native lazer storage is unavailable or incompatible; includes fallback guidance."""


class ImportCancelled(DatasetImportError):
    """Raised when the optional cancellation predicate fired."""


class _UnsafeArchiveError(Exception):
    """Internal: an archive failed safety validation and is rejected whole."""


@dataclass(frozen=True)
class ArchiveLimits:
    """Guardrails applied to each ``.osz`` archive before and during extraction."""

    max_uncompressed_bytes: int = 2 * 1024**3
    max_entries: int = 20_000

    def __post_init__(self):
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
               for value in (self.max_uncompressed_bytes, self.max_entries)):
            raise ValueError("ArchiveLimits must be non-negative integers")


@dataclass(frozen=True)
class ImportProgress:
    """One progress tick: ``stage`` up to ``current`` of ``total`` units."""

    stage: str
    current: int
    total: int


@dataclass(frozen=True)
class ImportSkipped:
    """A file that was not imported, with a human-readable reason."""

    path: str
    reason: str


@dataclass(frozen=True)
class ImportPreview:
    """Counts from :func:`preview_import`; nothing is written to disk."""

    mapsets: int
    beatmaps: int
    archives: int
    skipped: tuple[ImportSkipped, ...]


@dataclass(frozen=True)
class ImportSummary:
    """Result of :func:`import_dataset`."""

    output: Path
    metadata_path: Path
    maps_added: int
    mapsets_added: int
    total_maps: int
    total_mapsets: int
    skipped: tuple[ImportSkipped, ...]


ProgressCallback = Callable[[ImportProgress], None]
CancelCallback = Callable[[], bool]


# --------------------------------------------------------------------- validation
def _validate_status(status) -> str:
    if status not in STATUS_CODES:
        raise ValueError(f"status must be one of: {', '.join(VALID_STATUSES)}")
    return status


def _validate_user_id(user_id) -> int:
    if isinstance(user_id, bool) or not isinstance(user_id, int):
        raise ValueError("user_id must be an integer")
    return user_id


def _validate_year(year) -> Optional[int]:
    if year is None:
        return None
    if isinstance(year, bool) or not isinstance(year, int) or not 1 <= year <= 9999:
        raise ValueError("year must be an integer between 1 and 9999, or None")
    return year


def _validate_id_start(id_start) -> int:
    if isinstance(id_start, bool) or not isinstance(id_start, int) or id_start <= 0:
        raise ValueError("id_start must be a positive integer")
    return id_start


def _check_cancel(cancel: Optional[CancelCallback]) -> None:
    if cancel is not None and cancel():
        raise ImportCancelled("Dataset import cancelled.")


def _emit(progress: Optional[ProgressCallback], stage: str, current: int, total: int) -> None:
    if progress is not None:
        progress(ImportProgress(stage=stage, current=current, total=total))


# ------------------------------------------------------------------- safe helpers
def _safe_id(value) -> int:
    """Parse a BeatmapID/BeatmapSetID field, returning -1 when absent or invalid."""
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return -1


def _safe_mode(value) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return 0


def _audio_wanted(wanted: str) -> str:
    """Keep relative subdirectories in quoted or Windows-style audio references."""
    return wanted.strip().strip('"').replace("\\", "/")


def _resolve_audio(folder: Path, wanted: str) -> Optional[Path]:
    wanted = _audio_wanted(wanted)
    if wanted:
        try:
            parts = _safe_entry_parts(wanted)
        except _UnsafeArchiveError:
            return None
        target = folder
        for part in parts:
            matches = sorted(child for child in target.iterdir()
                             if child.name.casefold() == part.casefold()) if target.is_dir() else []
            if len(matches) != 1:
                target = None
                break
            target = matches[0]
            if target.is_symlink() or not target.resolve().is_relative_to(folder.resolve()):
                return None
        if target is not None and target.is_file() and target.suffix.lower() in AUDIO_EXTS:
            return target
        if len(parts) > 1:
            return None
    # Preserve the offline converter's single-audio fallback for loose mapsets.
    audio = find_audio(folder, wanted)
    if audio is not None and not audio.is_symlink() and audio.resolve().is_relative_to(folder.resolve()):
        return audio
    return None


def _portable_name(name: str) -> str:
    name = safe_name(re.sub(r"[\x00-\x1f]", "_", name))
    if name.split(".", 1)[0].lower() in _WINDOWS_RESERVED:
        name = "_" + name
    return name


def _resolve_sources(sources) -> list[Path]:
    if isinstance(sources, (str, os.PathLike)):
        sources = [sources]
    paths = []
    for source in sources:
        path = Path(source).expanduser()
        if not path.exists():
            raise DatasetImportError(f"Source does not exist: {path}")
        paths.append(path.resolve())
    if not paths:
        raise DatasetImportError("At least one import source is required")
    return list(dict.fromkeys(paths))


# The bridge uses the installed SDK's dynamic API, not a reimplementation of the
# Realm file format. These are the persisted names in osu!'s Realm mapping:
# BeatmapSet.Files -> RealmNamedFileUsage.(Filename, File) -> File.Hash.
_LAZER_READER = r'''
param([string]$RealmAssembly, [string]$Database, [string]$Output)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Reflection.Assembly]::LoadFrom($RealmAssembly) > $null
$config = [Realms.RealmConfiguration]::new($Database)
$config.IsReadOnly = $true
$config.IsDynamic = $true
$realm = [Realms.Realm]::GetInstance($config)
try {
    $schema = @{}
    foreach ($table in $realm.Schema) { $schema[$table.Name] = $table }
    foreach ($requirement in @(
        @('BeatmapSet', 'ID', 'OnlineID', 'Files'),
        @('RealmNamedFileUsage', 'Filename', 'File'),
        @('File', 'Hash')
    )) {
        $table = $schema[$requirement[0]]
        if ($null -eq $table) { throw ('Unsupported lazer schema: missing ' + $requirement[0]) }
        $names = @($table | ForEach-Object { $_.Name })
        foreach ($name in $requirement[1..($requirement.Length - 1)]) {
            if ($name -notin $names) { throw ('Unsupported lazer schema property: ' + $name) }
        }
    }
    $setProperties = @($schema['BeatmapSet'] | ForEach-Object { $_.Name })
    $sets = [System.Collections.Generic.List[object]]::new()
    foreach ($set in $realm.DynamicApi.All('BeatmapSet')) {
        if ('DeletePending' -in $setProperties -and $set.DynamicApi.Get[bool]('DeletePending')) { continue }
        $files = [System.Collections.Generic.List[object]]::new()
        foreach ($usage in $set.DynamicApi.GetList[Realms.IRealmObjectBase]('Files')) {
            $file = $usage.DynamicApi.Get[Realms.IRealmObjectBase]('File')
            if ($null -eq $file) { throw 'Unsupported lazer mapping: null File link' }
            $files.Add(@{
                name = $usage.DynamicApi.Get[string]('Filename')
                hash = $file.DynamicApi.Get[string]('Hash')
            })
        }
        $online_value = $set.DynamicApi.Get[Realms.RealmValue]('OnlineID')
        $online_id = if ($online_value.Type -eq [Realms.RealmValueType]::Null) {
            -1
        } else {
            $online_value.AsInt64()
        }
        $sets.Add(@{
            id = $set.DynamicApi.Get[Guid]('ID').ToString('N')
            online_id = $online_id
            files = @($files.ToArray())
        })
    }
    $json = ConvertTo-Json -InputObject @{ sets = @($sets.ToArray()) } -Depth 6 -Compress
    [IO.File]::WriteAllText($Output, $json, [Text.UTF8Encoding]::new($false))
} finally { $realm.Dispose() }
'''


def _lazer_error(path: Path, reason: str) -> LazerInstallError:
    hint = (f" Exported mapsets may already be in {path / 'exports'}."
            if (path / "exports").is_dir() else "")
    return LazerInstallError(
        f"Cannot read osu!lazer storage at {path}: {reason}. "
        "Close osu!lazer before importing. Native import needs PowerShell 7 (pwsh) "
        "and the matching installed lazer Realm.dll/native libraries; "
        "MAPPERATORINATOR_LAZER_REALM_DIR may point to that application directory. "
        "Export mapsets from lazer using File > Export as .osz, then import the "
        "exported .osz files or their folder if this storage version is unsupported." + hint)


def _lazer_runtime(root: Path) -> tuple[Path, str]:
    candidates = []
    configured = os.environ.get("MAPPERATORINATOR_LAZER_REALM_DIR")
    if configured:
        candidates.append(Path(configured).expanduser())
    else:
        # Source files are data, so only use an installed or explicitly selected
        # runtime. A Realm.dll placed in a beatmap folder must never be executed.
        if os.environ.get("LOCALAPPDATA"):
            candidates.append(Path(os.environ["LOCALAPPDATA"]) / "osulazer" / "current")
        executable = shutil.which("osu!") or shutil.which("osu")
        if executable:
            candidates.append(Path(executable).resolve().parent)
    assembly = next((p / "Realm.dll" for p in candidates if (p / "Realm.dll").is_file()), None)
    host = shutil.which("pwsh")
    if assembly is None or host is None:
        raise _lazer_error(root, "the installed Realm reader or PowerShell 7 is unavailable")
    return assembly.resolve(), host


def _read_lazer_manifest(root: Path, staging: Path, cancel: Optional[CancelCallback]) -> list:
    assembly, host = _lazer_runtime(root)
    staging.mkdir(parents=True, exist_ok=True)
    snapshot = staging / "snapshot.realm"
    source = root / LAZER_MARKER
    _check_cancel(cancel)
    try:
        before = source.stat()
        _copy_file(source, snapshot, cancel)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise _lazer_error(root, "the database changed while taking its snapshot")
    except OSError as exc:
        raise _lazer_error(root, f"could not snapshot the database ({exc})") from exc
    reader = staging / "read-realm.ps1"
    manifest = staging / "manifest.json"
    reader.write_text(_LAZER_READER, encoding="utf-8")
    command = [host, "-NoLogo", "-NoProfile", "-NonInteractive", "-File", str(reader),
               "-RealmAssembly", str(assembly), "-Database", str(snapshot), "-Output", str(manifest)]
    try:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError as exc:
        raise _lazer_error(root, f"could not start the Realm reader ({exc})") from exc
    deadline = time.monotonic() + 120
    try:
        while True:
            _check_cancel(cancel)
            if time.monotonic() > deadline:
                raise _lazer_error(root, "the Realm reader timed out")
            try:
                _, errors = process.communicate(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                continue
        if process.returncode:
            # Realm native failures can contain terminal formatting and a long
            # stack trace. Keep the actionable fallback independent of that text.
            detail = errors.decode("utf-8", errors="replace")
            reason = "unsupported Realm schema" if "Unsupported lazer" in detail else "the installed Realm runtime could not open the database snapshot"
            raise _lazer_error(root, reason)
        payload = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict) or not isinstance(payload.get("sets"), list):
            raise ValueError("invalid Realm reader response")
        return payload["sets"]
    except (OSError, ValueError, TypeError) as exc:
        raise _lazer_error(root, f"invalid Realm reader response ({exc})") from exc
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()


def _stage_lazer(root: Path, staging: Path, limits: ArchiveLimits, skipped: list,
                 cancel: Optional[CancelCallback], progress: Optional[ProgressCallback]) -> Path:
    """Reconstruct only beatmaps and referenced audio from verified native mappings."""
    if not (root / "files").is_dir():
        raise _lazer_error(root, "the hash store (files directory) is missing")
    records = _read_lazer_manifest(root, staging / "reader", cancel)
    destination = staging / "mapsets"
    destination.mkdir(parents=True)
    seen_ids = set()
    _emit(progress, "reading_lazer", 0, len(records))
    for index, record in enumerate(records, 1):
        _check_cancel(cancel)
        dest = None
        try:
            identifier = record["id"]
            if not isinstance(identifier, str) or not re.fullmatch(r"[0-9a-fA-F]{32}", identifier):
                raise ValueError("invalid BeatmapSet ID")
            if identifier in seen_ids:
                raise ValueError("duplicate BeatmapSet ID")
            seen_ids.add(identifier)
            online_id = _safe_id(record.get("online_id"))
            folder_name = f"{online_id} lazer {identifier}" if online_id > 0 else f"lazer {identifier}"
            dest = destination / folder_name
            files = record["files"]
            if not isinstance(files, list) or len(files) > limits.max_entries:
                raise ValueError("mapset file mapping exceeds the entry limit")
            mapping = {}
            for entry in files:
                name = "/".join(_safe_entry_parts(entry["name"]))
                content_hash = entry["hash"]
                if not isinstance(content_hash, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", content_hash):
                    raise ValueError(f"invalid file hash for {name}")
                key = name.casefold()
                value = (name, content_hash.lower())
                if key in mapping and mapping[key] != value:
                    raise ValueError(f"conflicting file mapping for {name}")
                mapping[key] = value
            written = 0

            def materialize(entry):
                nonlocal written
                name, content_hash = entry
                target = dest.joinpath(*name.split("/"))
                if target.exists():
                    return target
                blob = root / "files" / content_hash[0] / content_hash[:2] / content_hash
                if not blob.is_file() or not blob.resolve().is_relative_to((root / "files").resolve()):
                    raise ValueError(f"missing hash-store file for {name}")
                written += blob.stat().st_size
                if written > limits.max_uncompressed_bytes:
                    raise ValueError("mapset content exceeds the byte limit")
                _copy_file(blob, target, cancel)
                if _content_hash(target, cancel) != content_hash:
                    raise ValueError(f"hash-store checksum mismatch for {name}")
                return target

            for name, content_hash in sorted(mapping.values()):
                _check_cancel(cancel)
                if Path(name).suffix.lower() != ".osu":
                    continue
                osu = materialize((name, content_hash))
                parsed = parse_osu(osu)
                wanted = _audio_wanted(parsed["general"].get("AudioFilename", ""))
                if not wanted:
                    raise ValueError(f"missing AudioFilename in {name}")
                parts = _safe_entry_parts(wanted)
                key = (Path(name).parent / Path(*parts)).as_posix().casefold()
                if key not in mapping:
                    raise ValueError(f"audio mapping not found for {name}: {wanted}")
                materialize(mapping[key])
        except (OSError, ValueError, KeyError, TypeError, _UnsafeArchiveError) as exc:
            if dest is not None:
                shutil.rmtree(dest, ignore_errors=True)
            skipped.append(ImportSkipped(str(root / LAZER_MARKER), f"lazer mapset rejected: {exc}"))
        _emit(progress, "reading_lazer", index, len(records))
    return destination


def _scan_source_tree(root: Path, cancel: Optional[CancelCallback] = None,
                      skipped: Optional[list] = None) -> tuple[list[Path], list[Path]]:
    """Walk ordinary directories only, checking cancellation during discovery."""
    archives, osu_files = [], []

    def scan_error(exc):
        if skipped is not None:
            skipped.append(ImportSkipped(str(exc.filename or root), f"cannot scan folder: {exc}"))

    for directory, dirs, files in os.walk(root, followlinks=False, onerror=scan_error):
        _check_cancel(cancel)
        parent = Path(directory)
        dirs[:] = sorted(name for name in dirs
                         if not (parent / name).is_symlink()
                         and not getattr(parent / name, "is_junction", lambda: False)())
        for index, name in enumerate(sorted(files)):
            if index % 100 == 0:
                _check_cancel(cancel)
            path = parent / name
            if path.is_symlink() or not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix == ".osz":
                archives.append(path)
            elif suffix == ".osu":
                osu_files.append(path)
    return sorted(archives), sorted(osu_files)


# ------------------------------------------------------------------ archive safety
def _safe_entry_parts(raw_name: str) -> list[str]:
    """Validate a zip entry name and return its safe relative path parts."""
    if not isinstance(raw_name, str) or not raw_name or any(ord(c) < 32 for c in raw_name):
        raise _UnsafeArchiveError(f"invalid entry name {raw_name!r}")
    name = raw_name.replace("\\", "/")
    if name.startswith("/"):
        raise _UnsafeArchiveError(f"absolute path entry {raw_name!r}")
    if PureWindowsPath(name).drive:
        raise _UnsafeArchiveError(f"drive or UNC path entry {raw_name!r}")
    parts = [part for part in name.split("/") if part and part != "."]
    if not parts:
        raise _UnsafeArchiveError(f"empty entry name {raw_name!r}")
    for part in parts:
        if part == "..":
            raise _UnsafeArchiveError(f"parent traversal entry {raw_name!r}")
        if part != part.rstrip(" ."):
            raise _UnsafeArchiveError(f"entry {raw_name!r} has a trailing dot or space")
        if part.split(".", 1)[0].strip().lower() in _WINDOWS_RESERVED:
            raise _UnsafeArchiveError(f"reserved device name entry {raw_name!r}")
        if any(character in _WINDOWS_INVALID for character in part):
            raise _UnsafeArchiveError(f"entry {raw_name!r} contains Windows-invalid characters")
    return parts


def _validate_entry(info: zipfile.ZipInfo) -> list[str]:
    parts = _safe_entry_parts(info.orig_filename)
    # Some writers store permission bits without file-type bits; only reject
    # entries whose type bits are present and say symlink/special/device.
    file_type = stat.S_IFMT(info.external_attr >> 16)
    if file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
        raise _UnsafeArchiveError(
            f"entry {info.filename!r} is a symlink or special file, not a regular file")
    return parts


def _copy_bounded(source, output, budget: int, cancel: Optional[CancelCallback] = None) -> int:
    """Stream source to output, aborting on cancellation or more than budget bytes."""
    copied = 0
    while True:
        _check_cancel(cancel)
        chunk = source.read(_IO_CHUNK)
        if not chunk:
            return copied
        copied += len(chunk)
        if copied > budget:
            raise _UnsafeArchiveError(
                f"entry decompressed past its {budget} byte budget; declared sizes lied")
        output.write(chunk)


def _stamp_entry_time(target: Path, date_time) -> None:
    """Preserve archive timestamps so default year handling stays meaningful."""
    try:
        stamp = calendar.timegm(tuple(date_time))
        if stamp >= 0:
            os.utime(target, (stamp, stamp))
    except (OverflowError, OSError, ValueError):
        pass


def _extract_archive(zip_path: Path, dest: Path, limits: ArchiveLimits,
                     cancel: Optional[CancelCallback]) -> None:
    """Extract a fully validated archive into dest (regular files only)."""
    with zipfile.ZipFile(zip_path) as archive:
        infos = archive.infolist()
        if len(infos) > limits.max_entries:
            raise _UnsafeArchiveError(
                f"archive holds {len(infos)} entries, above the limit of {limits.max_entries}")
        plan = []
        declared_total = 0
        entry_names = set()
        file_names = set()
        directory_names = set()
        for info in infos:
            _check_cancel(cancel)
            parts = _validate_entry(info)
            key = tuple(part.casefold() for part in parts)
            if key in entry_names or any(key[:depth] in file_names for depth in range(1, len(key))):
                raise _UnsafeArchiveError(f"duplicate or conflicting entry {info.filename!r}")
            if not info.is_dir() and key in directory_names:
                raise _UnsafeArchiveError(f"file/directory conflict for {info.filename!r}")
            entry_names.add(key)
            directory_names.update(key[:depth] for depth in range(1, len(key)))
            if info.is_dir():
                directory_names.add(key)
                continue
            file_names.add(key)
            declared_total += max(int(info.file_size), 0)
            if declared_total > limits.max_uncompressed_bytes:
                raise _UnsafeArchiveError(
                    f"uncompressed content ({declared_total} bytes) exceeds the limit of "
                    f"{limits.max_uncompressed_bytes} bytes")
            plan.append((info, parts))
        written = 0
        root = dest.resolve()
        for info, parts in plan:
            _check_cancel(cancel)
            target = dest.joinpath(*parts)
            resolved = target.resolve()
            if resolved != root and root not in resolved.parents:
                raise _UnsafeArchiveError(f"entry {info.filename!r} escapes the extraction folder")
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, open(target, "wb") as output:
                    budget = min(info.file_size, limits.max_uncompressed_bytes - written)
                    written += _copy_bounded(source, output, budget, cancel)
            except (OSError, RuntimeError, NotImplementedError, ValueError, zipfile.BadZipFile) as exc:
                raise _UnsafeArchiveError(f"could not extract {info.filename!r}: {exc}") from exc
            _stamp_entry_time(target, info.date_time)


def _stage_archive(zip_path: Path, staging: Path, used_names: set, limits: ArchiveLimits,
                   skipped: list, cancel: Optional[CancelCallback]) -> Optional[Path]:
    """Extract one archive into its own staging folder; reject it wholesale on failure."""
    base = _portable_name(zip_path.stem)
    taken = {name.casefold() for name in used_names}
    name, index = base, 1
    while name.casefold() in taken:
        name = f"{base} [{index}]"
        index += 1
    used_names.add(name)
    dest = staging / name
    dest.mkdir(parents=True)
    try:
        _extract_archive(zip_path, dest, limits, cancel)
    except ImportCancelled:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    except (zipfile.BadZipFile, _UnsafeArchiveError, NotImplementedError, OSError,
            RuntimeError, ValueError) as exc:
        shutil.rmtree(dest, ignore_errors=True)
        skipped.append(ImportSkipped(str(zip_path), f"archive rejected: {exc}"))
        return None
    return dest


# --------------------------------------------------------------------- discovery
def _collect_mapsets(sources: list[Path], staging: Path, limits: ArchiveLimits,
                     skipped: list, cancel: Optional[CancelCallback],
                     progress: Optional[ProgressCallback]):
    """Stage archive sources and group every discovered .osu file by mapset folder.

    Returns ([(folder, osu_files)] sorted by folder, number of archives seen).
    """
    folder_roots, pending_archives = [], []
    # Staging folder names are shared by lazer roots and archives, and Windows
    # treats them case-insensitively: reserve the lazer-{index} names up front
    # and let every archive take a casefold-unique directory.
    used_names: set[str] = set()
    for source_index, source in enumerate(sources):
        _check_cancel(cancel)
        if source.is_dir():
            if (source / LAZER_MARKER).is_file():
                reserved = f"lazer-{source_index}"
                used_names.add(reserved)
                staged = _stage_lazer(source, staging / reserved, limits,
                                      skipped, cancel, progress)
                folder_roots.append(staged)
            elif source.name.lower() == "files" and (source.parent / LAZER_MARKER).is_file():
                raise _lazer_error(source.parent, "select the storage root, rather than its files subdirectory")
            else:
                folder_roots.append(source)
        elif source.suffix.lower() == ".osz":
            pending_archives.append(source)
        else:
            skipped.append(ImportSkipped(
                str(source), "unsupported source: expected a folder or .osz archive"))

    mapsets: dict[Path, list[Path]] = {}
    archives = list(pending_archives)
    for root in folder_roots:
        found_archives, osu_files = _scan_source_tree(root, cancel, skipped)
        archives.extend(found_archives)
        for osu_path in osu_files:
            mapsets.setdefault(osu_path.parent, []).append(osu_path)
    archives = list(dict.fromkeys(archives))

    archive_count = len(archives)
    if archive_count:
        _emit(progress, "extracting", 0, archive_count)
    staged_roots = []
    for index, archive in enumerate(archives, 1):
        _check_cancel(cancel)
        staged = _stage_archive(archive, staging, used_names, limits, skipped, cancel)
        if staged is not None:
            staged_roots.append(staged)
        _emit(progress, "extracting", index, archive_count)
    for staged_root in staged_roots:
        _, osu_files = _scan_source_tree(staged_root, cancel)
        for osu_path in osu_files:
            mapsets.setdefault(osu_path.parent, []).append(osu_path)
    return [(folder, sorted(set(files))) for folder, files in sorted(mapsets.items())], archive_count


def _evaluate_mapset(folder: Path, osu_files: Sequence[Path],
                     cancel: Optional[CancelCallback] = None):
    """Parse each .osu; a bad map must not discard the rest of a library."""
    usable, skipped = [], []
    for osu_path in sorted(set(osu_files)):
        _check_cancel(cancel)
        try:
            parsed = parse_osu(osu_path)
            mode = _safe_mode(parsed["general"].get("Mode", "0"))
            if mode not in MODE_NAMES:
                skipped.append(ImportSkipped(str(osu_path), f"unsupported game mode: {mode}"))
                continue
            audio = _resolve_audio(folder, parsed["general"].get("AudioFilename", ""))
            if audio is None:
                skipped.append(ImportSkipped(str(osu_path), "audio file not found in the mapset folder"))
                continue
            stats = object_stats(parsed["objects"])
            if stats[0] + stats[1] + stats[2] == 0:
                skipped.append(ImportSkipped(str(osu_path), "no hit objects"))
                continue
        except (OSError, ValueError, OverflowError) as exc:
            skipped.append(ImportSkipped(str(osu_path), f"could not read beatmap: {exc}"))
            continue
        usable.append((osu_path, parsed, audio, stats))
    return usable, skipped


# --------------------------------------------------------------------- conversion
def _read_metadata(path: Path):
    try:
        metadata = pd.read_parquet(path)
        if not {"BeatmapSetId", "Id"} <= set(metadata.columns):
            if metadata.index.nlevels == 2:
                metadata = metadata.reset_index()
                metadata = metadata.rename(columns={"BeatmapId": "Id"})
        required = {"BeatmapSetId", "Id", "BeatmapSetFolder", "BeatmapFile", "AudioFile"}
        missing = required - set(metadata.columns)
        if missing:
            raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
        for column in ("BeatmapSetId", "Id"):
            values = pd.to_numeric(metadata[column], errors="raise")
            if values.isna().any() or (values <= 0).any() or (values % 1 != 0).any():
                raise ValueError(f"{column} must contain positive integer IDs")
            metadata[column] = values.astype("int64")
        if metadata["Id"].duplicated().any():
            raise ValueError("duplicate beatmap IDs")
        for column in ("BeatmapSetFolder", "BeatmapFile", "AudioFile"):
            for value in metadata[column]:
                if not isinstance(value, str):
                    raise ValueError(f"{column} must contain relative file names")
                parts = _safe_entry_parts(value)
                if column == "BeatmapSetFolder" and len(parts) != 1:
                    raise ValueError("BeatmapSetFolder must be one directory name")
        if metadata.groupby("BeatmapSetFolder")["BeatmapSetId"].nunique().gt(1).any():
            raise ValueError("one mapset folder has multiple set IDs")
        return metadata.reset_index(drop=True)
    except (OSError, ValueError, TypeError, OverflowError, _UnsafeArchiveError) as exc:
        raise DatasetImportError(f"Invalid prepared metadata at {path}: {exc}") from exc


def _seed_existing(existing):
    """Read id usage and dedupe keys from an existing metadata parquet."""
    if existing is None:
        return set(), {}, set(), set()
    if {"BeatmapSetId", "Id"} <= set(existing.columns):
        set_values = existing["BeatmapSetId"]
        map_values = existing["Id"]
    elif len(getattr(existing.index, "names", None) or []) >= 2:
        # Legacy Mapperator parquets carry the ids as a (BeatmapSetId, Id) index.
        set_values = existing.index.get_level_values(0)
        map_values = existing.index.get_level_values(1)
    else:
        raise DatasetImportError(
            "Existing metadata.parquet lacks BeatmapSetId/Id columns; cannot append")
    done = set(zip(existing["BeatmapSetFolder"], existing["BeatmapFile"]))
    folder_to_set = dict(zip(existing["BeatmapSetFolder"], set_values))
    used_set_ids = {int(value) for value in set_values if pd.notna(value)}
    used_map_ids = {int(value) for value in map_values if pd.notna(value)}
    return done, folder_to_set, used_set_ids, used_map_ids


def _preferred_set(folder: Path, usable: list):
    real_set = [_safe_id(parsed["metadata"].get("BeatmapSetID")) for _, parsed, _, _ in usable]
    real_set = [value for value in real_set if value > 0]
    if real_set:
        return Counter(real_set).most_common(1)[0][0]
    match = re.match(r"(\d+)\s", folder.name)
    return int(match.group(1)) if match else None


def _content_hash(path: Path, cancel: Optional[CancelCallback] = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            _check_cancel(cancel)
            chunk = source.read(_IO_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _set_identity(folder: Path, usable: list):
    preferred = _preferred_set(folder, usable)
    audio_hash = _content_hash(usable[0][2])
    return ("set", preferred, audio_hash) if preferred else ("audio", audio_hash)


def _prepare_units(units, skipped: list, cancel: Optional[CancelCallback]):
    """MMRS loads one audio track per set; split mixed-audio source folders."""
    prepared = []
    for folder, osu_files in units:
        usable, skips = _evaluate_mapset(folder, osu_files, cancel)
        skipped.extend(skips)
        groups = {}
        hashes = {}
        for item in usable:
            audio = item[2]
            if audio not in hashes:
                hashes[audio] = _content_hash(audio, cancel)
            groups.setdefault(hashes[audio], []).append(item)
        for digest, group in sorted(groups.items()):
            name = folder if len(groups) == 1 else folder.with_name(f"{folder.name} [audio-{digest[:12]}]")
            prepared.append((name, group))
    return prepared


def _existing_identities(existing, out_data: Path) -> dict:
    identities = {}
    if existing is not None:
        for name, group in existing.groupby("BeatmapSetFolder", sort=False):
            row = group.iloc[0]
            folder = out_data / name
            try:
                parsed = parse_osu(folder / row["BeatmapFile"])
                audio = folder / row["AudioFile"]
                identities[name] = _set_identity(folder, [(None, parsed, audio, None)])
            except (OSError, ValueError):
                identities[name] = ("set", int(row["BeatmapSetId"]))
    return identities


def _allocate_set(folder: Path, usable: list, set_ids: IdAllocator, folder_to_set: dict,
                  identities: dict):
    """Merge matching sets, but disambiguate unrelated same-named folders."""
    base = _portable_name(folder.name)
    identity = _set_identity(folder, usable)
    names = {name.casefold(): name for name in folder_to_set}
    out_name = names.get(base.casefold(), base)
    if out_name in folder_to_set and identities[out_name] != identity:
        suffix = (f"{identity[1]}-{identity[2][:12]}" if identity[0] == "set"
                  else identity[1][:12])
        out_name = f"{base} [{suffix}]"
        out_name = names.get(out_name.casefold(), out_name)
    if out_name in folder_to_set:
        return out_name, folder_to_set[out_name]
    set_id = set_ids.take(_preferred_set(folder, usable))
    folder_to_set[out_name] = set_id
    identities[out_name] = identity
    return out_name, set_id


def _map_timestamp(osu_path: Path, year: Optional[int]) -> Optional[str]:
    """Metadata stamp for one map, or None when its file timestamp is unusable."""
    try:
        mtime = dt.datetime.fromtimestamp(osu_path.stat().st_mtime)
        if year:
            try:
                mtime = mtime.replace(year=year)
            except ValueError:  # Feb-29 mtime mapped onto a non-leap target year.
                mtime = mtime.replace(year=year, day=28)
    except (OSError, OverflowError, ValueError):
        return None
    return mtime.strftime("%Y-%m-%d %H:%M:%S")


def _beatmap_row(osu_path: Path, parsed: dict, audio: Path, stats: tuple, *,
                 set_id: int, beatmap_id: int, status: str, status_code: int,
                 user_id: int, stamp: str) -> dict:
    """Build one metadata row; mirrors the make_mmrs_dataset schema exactly."""
    general, metadata, difficulty = parsed["general"], parsed["metadata"], parsed["difficulty"]
    circles, sliders, spinners, first_t, last_t = stats
    mode = _safe_mode(general.get("Mode", 0) or 0)
    od = fnum(difficulty, "OverallDifficulty", 5.0)
    stars, max_combo = rosu_stats(osu_path)
    sr1 = stars[SR_RATES.index(1.0)] if stars else 0.0
    length = audio_length(audio) or int(round(last_t / 1000))
    bpm = first_bpm(parsed["timing"])
    title = metadata.get("Title", "")
    artist = metadata.get("Artist", "")
    return {
        "BeatmapSetId": set_id, "Id": beatmap_id,
        "Artist": artist, "ArtistUnicode": metadata.get("ArtistUnicode", artist),
        "Creator": metadata.get("Creator", ""), "FavouriteCount": 0, "Nsfw": False,
        "Offset": 0, "BeatmapSetPlayCount": 0, "Source": metadata.get("Source", ""),
        "BeatmapSetStatus": status, "Spotlight": False,
        "Title": title, "TitleUnicode": metadata.get("TitleUnicode", title),
        "BeatmapSetUserId": user_id, "Video": has_video(parsed["events"]),
        "Description": "", "GenreId": 1, "GenreName": "Unspecified",
        "LanguageId": 1, "LanguageName": "Unspecified", "PackTags": [],
        "Ratings": [0] * 11, "DownloadDisabled": False,
        "BeatmapSetBpm": bpm, "CanBeHyped": False, "DiscussionLocked": False,
        "BeatmapSetIsScoreable": True, "BeatmapSetLastUpdated": stamp,
        "BeatmapSetRanked": status_code, "RankedDate": stamp,
        "Storyboard": has_storyboard(parsed["events"]), "SubmittedDate": stamp,
        "Tags": metadata.get("Tags", ""),
        "DifficultyRating": sr1, "Mode": MODE_NAMES.get(mode, "osu"),
        "Status": status, "TotalLength": length, "UserId": user_id,
        "Version": metadata.get("Version", ""),
        "Checksum": hashlib.md5(osu_path.read_bytes()).hexdigest(),
        "MaxCombo": max_combo if max_combo else circles + sliders + spinners,
        "Accuracy": od, "Ar": fnum(difficulty, "ApproachRate", od), "Bpm": bpm,
        "CountCircles": circles, "CountSliders": sliders, "CountSpinners": spinners,
        "Cs": fnum(difficulty, "CircleSize", 5.0), "Drain": fnum(difficulty, "HPDrainRate", 5.0),
        "HitLength": int(round((last_t - first_t) / 1000)), "IsScoreable": True,
        "LastUpdated": stamp, "ModeInt": mode, "PassCount": 0, "PlayCount": 0,
        "Ranked": status_code,
        "StarRating": stars if stars else [0.0] * len(SR_RATES),
        "OmdbTags": [],
        "AudioFile": audio.relative_to(osu_path.parent).as_posix(),
        "BeatmapSetFolder": None,  # filled by caller
        "BeatmapFile": osu_path.name,
    }


def _write_metadata(meta_path: Path, existing, rows: list[dict]) -> None:
    """Append rows to metadata.parquet atomically (write temp, then replace)."""
    new_df = pd.DataFrame(rows)
    full = pd.concat([existing, new_df], ignore_index=True) if existing is not None else new_df
    for column in ("BeatmapSetLastUpdated", "RankedDate", "SubmittedDate", "LastUpdated"):
        if column in full.columns:
            full[column] = pd.to_datetime(full[column])
    with tempfile.NamedTemporaryFile(prefix=".metadata-", suffix=".parquet",
                                     dir=meta_path.parent, delete=False) as temporary:
        temp_path = Path(temporary.name)
    try:
        full.to_parquet(temp_path, index=False)
        os.replace(temp_path, meta_path)
    finally:
        temp_path.unlink(missing_ok=True)


def _validate_output(output: Path, sources: list[Path]) -> None:
    for source in sources:
        if source.is_dir() and (output.is_relative_to(source) or source.is_relative_to(output)):
            raise DatasetImportError(f"Output and source directories must not overlap: {output}, {source}")
    if output.is_symlink() or (output / "data").is_symlink():
        raise DatasetImportError("Output data must use ordinary directories, not symlinks")


def _copy_file(source: Path, target: Path, cancel: Optional[CancelCallback],
               on_create: Optional[Callable[[Path], None]] = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, target.open("xb") as writer:
        if on_create is not None:
            on_create(target)
        while True:
            _check_cancel(cancel)
            chunk = reader.read(_IO_CHUNK)
            if not chunk:
                break
            writer.write(chunk)
    # Preserve timestamps but not mode bits: a read-only source must never
    # produce a read-only dataset copy that Windows cannot unlink during
    # rollback, and later imports must stay able to manage these files.
    stamp = source.stat()
    os.utime(target, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))


def _commit_dataset(output: Path, staged: Path, existing, rows: list[dict],
                    cancel: Optional[CancelCallback]) -> None:
    """Publish new files with rollback; metadata replacement is the commit point."""
    created_files, created_dirs = [], []

    def ensure_directory(path):
        missing = []
        while not path.exists():
            missing.append(path)
            path = path.parent
        for directory in reversed(missing):
            directory.mkdir()
            created_dirs.append(directory)

    try:
        ensure_directory(output / "data")
        for source in sorted(staged.rglob("*")):
            _check_cancel(cancel)
            if not source.is_file():
                continue
            target = output / "data" / source.relative_to(staged)
            if not target.resolve().is_relative_to((output / "data").resolve()):
                raise DatasetImportError(f"Output path escapes the dataset: {target}")
            if target.exists():
                if not target.is_file() or _content_hash(source, cancel) != _content_hash(target, cancel):
                    raise DatasetImportError(f"Refusing to overwrite different dataset content: {target}")
                continue
            ensure_directory(target.parent)
            # Exclusive creation also protects against a concurrent writer.
            _copy_file(source, target, cancel, on_create=created_files.append)
        _check_cancel(cancel)
        _write_metadata(output / "metadata.parquet", existing, rows)
    except BaseException:
        # Best-effort rollback: no cleanup failure may replace the original
        # error or stop the remaining run-created files from being removed.
        for target in reversed(created_files):
            try:
                target.unlink(missing_ok=True)
            except OSError:
                try:  # Windows refuses to unlink read-only files.
                    target.chmod(stat.S_IWRITE)
                    target.unlink(missing_ok=True)
                except OSError:
                    pass
        for directory in reversed(created_dirs):
            try:
                directory.rmdir()
            except OSError:
                pass
        raise


# ----------------------------------------------------------------------- public API
# Single-writer guard, using the same portable lock idiom as
# osuT5/osuT5/inference/server.py: an OS-level lock the kernel releases even
# when a process dies. Lock files are therefore never deleted; removing a
# "stale" one could race another process that is opening the same file.
if os.name == "nt":
    import msvcrt

    def _portable_lock(fd):
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _portable_unlock(fd):
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _portable_lock(fd):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _portable_unlock(fd):
        fcntl.flock(fd, fcntl.LOCK_UN)


class _OutputLock:
    """Fail-early cross-process lock so one dataset output has a single writer.

    Held from before the metadata snapshot is read until after the commit, so
    concurrent ``import_dataset`` calls get a useful error instead of racing.
    The context manager releases the lock on every exception and cancellation
    path; the kernel releases it if the process dies.
    """

    def __init__(self, output: Path):
        self.output = output
        # A sibling lock file keeps the output directory itself clean enough to
        # be fully removed again when a first import fails.
        self.path = output.parent / f".{output.name}.import.lock"

    def __enter__(self) -> "_OutputLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            _portable_lock(fd)
        except OSError as exc:
            os.close(fd)
            raise DatasetImportError(
                f"Another import is already writing to {self.output}; wait for "
                "it to finish before importing into the same dataset.") from exc
        self._fd = fd
        return self

    def __exit__(self, *_exception) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            _portable_unlock(fd)
        except OSError:
            pass
        finally:
            os.close(fd)


def preview_import(sources, *, archive_limits: Optional[ArchiveLimits] = None,
                   cancel: Optional[CancelCallback] = None,
                   progress: Optional[ProgressCallback] = None) -> ImportPreview:
    """Count mapsets, beatmaps, and skips for the given sources without writing.

    Archives are staged into a temporary directory for inspection only; source
    files are never modified and no dataset output is produced.
    """
    limits = archive_limits or ArchiveLimits()
    paths = _resolve_sources(sources)
    skipped: list[ImportSkipped] = []
    beatmaps = archive_count = 0
    seen: set[tuple[str, str]] = set()
    names, identities = {}, {}
    set_ids = IdAllocator(DEFAULT_ID_START, set())
    with tempfile.TemporaryDirectory(prefix="mmrs-import-preview-") as staging_name:
        units, archive_count = _collect_mapsets(
            paths, Path(staging_name), limits, skipped, cancel, progress)
        units = _prepare_units(units, skipped, cancel)
        total = len(units)
        for index, (folder, usable) in enumerate(units, 1):
            _check_cancel(cancel)
            if usable:
                out_name, _ = _allocate_set(folder, usable, set_ids, names, identities)
                for path, _, _, _ in usable:
                    key = (out_name.casefold(), path.name.casefold())
                    if key not in seen:
                        seen.add(key)
                        beatmaps += 1
                    else:
                        skipped.append(ImportSkipped(str(path), "already present in dataset"))
            _emit(progress, "inspecting", index, total)
    return ImportPreview(mapsets=len(names), beatmaps=beatmaps, archives=archive_count,
                         skipped=tuple(skipped))


def import_dataset(sources, output, *, status: str = "ranked", user_id: int = -1,
                   year: Optional[int] = None, id_start: int = DEFAULT_ID_START,
                   archive_limits: Optional[ArchiveLimits] = None,
                   cancel: Optional[CancelCallback] = None,
                   progress: Optional[ProgressCallback] = None) -> ImportSummary:
    """Import sources into (or append them to) the MMRS dataset at ``output``.

    Sources are Stable-style ``Songs`` folders, prepared map folders, native
    lazer storage roots, and/or ``.osz`` archives. Existing prepared MMRS datasets
    can be appended to, including legacy indexed metadata. Existing rows are
    preserved and duplicate map filenames within matching sets are skipped.
    Cancellation or publication failure rolls back new files and leaves the
    existing metadata untouched. Metadata replacement is the commit point.
    A single-writer lock rejects a second concurrent import into the same
    output with a useful error. Use a separate output directory outside all
    source directory trees.
    """
    status = _validate_status(status)
    status_code = STATUS_CODES[status]
    user_id = _validate_user_id(user_id)
    year = _validate_year(year)
    id_start = _validate_id_start(id_start)
    limits = archive_limits or ArchiveLimits()
    output = Path(output).expanduser()
    if output.is_symlink():
        raise DatasetImportError(f"output must not be a symlink: {output}")
    if output.exists() and not output.is_dir():
        raise DatasetImportError(f"output must be a directory: {output}")
    output = output.resolve()

    paths = _resolve_sources(sources)
    _validate_output(output, paths)
    _check_cancel(cancel)
    skipped: list[ImportSkipped] = []
    with _OutputLock(output), \
            tempfile.TemporaryDirectory(prefix="mmrs-import-") as staging_name:
        staging = Path(staging_name)
        units, _ = _collect_mapsets(paths, staging / "sources", limits, skipped, cancel, progress)
        out_data = output / "data"
        staged_data = staging / "data"
        meta_path = output / "metadata.parquet"
        existing = _read_metadata(meta_path) if meta_path.exists() else None
        done, folder_to_set, used_set_ids, used_map_ids = _seed_existing(existing)
        done = {(folder.casefold(), name.casefold()) for folder, name in done}
        identities = _existing_identities(existing, out_data)
        set_ids = IdAllocator(id_start, used_set_ids)
        map_ids = IdAllocator(id_start, used_map_ids)

        rows: list[dict] = []
        added_sets = set()
        # Newly created sets only: ids of sets appended to are already in the
        # existing metadata (new ids never collide with allocated ones).
        existing_sets = set() if existing is None else set(existing["BeatmapSetId"])
        units = _prepare_units(units, skipped, cancel)
        total_units = len(units)
        for index, (folder, usable) in enumerate(units, 1):
            _check_cancel(cancel)
            _emit(progress, "importing", index, total_units)
            out_name, set_id = _allocate_set(folder, usable, set_ids, folder_to_set, identities)
            for osu_path, parsed, audio, stats in usable:
                _check_cancel(cancel)
                key = (out_name.casefold(), osu_path.name.casefold())
                if key in done:
                    skipped.append(ImportSkipped(str(osu_path), "already present in dataset"))
                    continue
                stamp = _map_timestamp(osu_path, year)
                if stamp is None:
                    skipped.append(ImportSkipped(str(osu_path), "invalid file timestamp"))
                    continue
                real_map = _safe_id(parsed["metadata"].get("BeatmapID"))
                beatmap_id = map_ids.take(real_map)
                row = _beatmap_row(osu_path, parsed, audio, stats, set_id=set_id,
                                   beatmap_id=beatmap_id, status=status,
                                   status_code=status_code, user_id=user_id, stamp=stamp)
                _check_cancel(cancel)
                row["BeatmapSetFolder"] = out_name
                dest = staged_data / out_name
                _copy_file(osu_path, dest / osu_path.name, cancel)
                audio_target = dest / row["AudioFile"]
                if not audio_target.exists():
                    _copy_file(audio, audio_target, cancel)
                elif _content_hash(audio_target, cancel) != _content_hash(audio, cancel):
                    raise DatasetImportError(f"Conflicting audio files in mapset {out_name}: {audio.name}")
                rows.append(row)
                done.add(key)
                if set_id not in existing_sets:  # appended difficulties don't count
                    added_sets.add(set_id)
        _check_cancel(cancel)
        if rows:
            _commit_dataset(output, staged_data, existing, rows, cancel)

    total_maps = (0 if existing is None else len(existing)) + len(rows)
    total_mapsets = len(existing_sets | added_sets)
    return ImportSummary(output=output, metadata_path=meta_path, maps_added=len(rows),
                         mapsets_added=len(added_sets), total_maps=total_maps,
                         total_mapsets=total_mapsets, skipped=tuple(skipped))
