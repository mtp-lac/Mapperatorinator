"""Offline MMRS dataset import for training data preparation.

Ingests local sources into the flat MMRS layout consumed by
``osuT5.osuT5.dataset.mmrs_dataset`` (``metadata.parquet`` plus
``data/<mapset folder>/`` holding the audio and ``.osu`` files):

- osu!Stable-style ``Songs`` folders (scanned recursively for mapset folders),
- prepared map folders (any folder tree containing mapset folders),
- ``.osz`` archives, extracted into a private staging directory,
- native osu!lazer database roots, which are currently refused until a safe
  concurrent Realm reader passes the no-mutation safety proof.

``.osz`` archives are imported when passed directly or found under a selected
folder source. To import lazer exports, select the ``exports`` folder itself;
selecting the lazer storage root does not include its ``exports`` directory.

Conversion reuses the parsing and ID allocation helpers from
``make_mmrs_dataset.py`` (``parse_osu``, ``find_audio``, ``IdAllocator``,
``safe_name``, ...) so imported datasets keep the exact MMRS schema, status
codes, and preserve-or-synthesize ID semantics of the offline converter.
Real ``BeatmapSetID``/``BeatmapID`` values are kept where valid; collisions
and missing ids fall back to synthetic ids from ``id_start``.

Archive hardening
-----------------
Every ``.osz`` is treated as untrusted input:

- entry paths are validated against zip-slip, absolute paths, drive letters,
  UNC shares, and ``..`` traversal; maps/audio also require portable names,
  including Windows reserved device-name checks;
- entries whose mode marks them as symlinks or special files are rejected;
  only maps and their resolved audio are extracted, never symlinks;
- declared uncompressed sizes of staged content are checked against
  :class:`ArchiveLimits`, and the bytes actually written are bounded while
  streaming, so headers that lie cannot exhaust the disk;
- imports stage on the destination volume; a rejected or cancelled archive
  leaves no partial files, and source files are never modified.

osu!lazer
---------
Direct native database access is disabled until a supported concurrent Realm
reader passes the no-mutation safety proof. Do not copy ``client.realm`` while
lazer may be writing. Export mapsets from lazer using ``File > Export as .osz``
and import those archives or their folder instead.

Native database imports are currently unavailable. The legacy PowerShell reader
is not used until a supported concurrent Realm reader passes the no-mutation
safety proof. Export mapsets from lazer using ``File > Export as .osz`` and
import those archives or their folder instead.

Selection and metadata enrichment
---------------------------------
``import_dataset`` supports curated imports:

- ``selected_checksums`` (iterable of beatmap MD5 hex strings) imports only the
  staged difficulties whose ``.osu`` bytes hash to a selected checksum; other
  difficulties of the same mapsets are excluded from the dataset. Selection is
  explicit: an empty selection is rejected instead of silently importing every
  difficulty, and a checksum that matches no scanned difficulty is reported in
  ``skipped``. ``None`` keeps the import-everything default. The desktop UI
  implements stable-library selection by passing the chosen ``.osu`` files as
  explicit sources.
- ``metadata_overrides`` maps a beatmap MD5 checksum to a column patch for that
  difficulty; only ``TopTagIds``, ``TopTagCounts``, and ``UserTagOverrides``
  (the per-difficulty raw tag votes and the nullable local override) may be
  patched — the mapper-supplied ``Tags`` string is intentionally not local
  data. Overrides apply to new and already-present rows and win over API
  enrichment, which also covers unsubmitted maps that have no online id.
- ``api_metadata`` (keyed by online beatmap id) refreshes metadata on new and
  existing rows but never replaces the local ``Checksum``: the API may describe
  a newer version than the ``.osu`` file on disk.
- ``tags_metadata`` (the ``{"tag_types": [...], "tags": [{"id", "name", ...}]}``
  payload from ``GET /api/v2/tags``) is published verbatim as
  ``dataset/tags.json`` inside the same rollback-protected commit as
  ``metadata.parquet``; the training tokenizer reads ``data.tags_metadata_path``
  from that file (``{"tags": [{"id", "name"}]}``).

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
import math
import numbers
import os
import re
import shutil
import stat
import tempfile
import zipfile
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Callable, Optional, Sequence

import numpy as np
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
    validate_osu_measurements,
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
    """Guardrails on archive entry counts and bytes of staged maps/audio."""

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


_MD5_PATTERN = re.compile(r"[0-9a-fA-F]{32}")
_OVERRIDE_COLUMNS = ("TopTagIds", "TopTagCounts", "UserTagOverrides")
_STATUS_METADATA_COLUMNS = frozenset({
    "status", "ranked", "beatmapset_status", "beatmapset_ranked",
})


def _validate_checksum(value, label: str) -> str:
    """Accept a beatmap MD5 in any case/whitespace; return the lowercase form."""
    if not isinstance(value, str) or not _MD5_PATTERN.fullmatch(value.strip()):
        raise ValueError(f"{label} must be a 32-character hexadecimal MD5 checksum, got {value!r}")
    return value.strip().lower()


def _validate_status_metadata(status_metadata) -> Optional[dict]:
    """Validate checksum-keyed, status-only fetch results.

    Status values intentionally remain permissive enough to represent an API
    response whose status is missing or not yet understood.  Resolution to a
    canonical status happens later, after saved metadata has been considered.
    Numeric fields must still be numeric and may not be booleans; ``0`` is a
    meaningful Pending code.
    """
    if status_metadata is None:
        return None
    if not isinstance(status_metadata, dict):
        raise ValueError("status_metadata must map beatmap MD5 checksums to status records")
    validated = {}
    for raw_checksum, record in status_metadata.items():
        checksum = _validate_checksum(raw_checksum, "status_metadata key")
        if checksum in validated:
            raise ValueError(f"status_metadata contains duplicate checksum {checksum}")
        if not isinstance(record, dict):
            raise ValueError(f"status_metadata[{checksum}] must be an object")
        unknown = [str(key) for key in record if key not in _STATUS_METADATA_COLUMNS]
        if unknown:
            raise ValueError(
                f"status_metadata[{checksum}] supports only status, ranked, "
                f"beatmapset_status, and beatmapset_ranked (found: {', '.join(sorted(unknown))})")
        entry = {}
        for key in ("status", "beatmapset_status"):
            if key in record:
                value = record[key]
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"status_metadata[{checksum}].{key} must be a string or None")
                entry[key] = value
        for key in ("ranked", "beatmapset_ranked"):
            if key not in record:
                continue
            value = record[key]
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, numbers.Real):
                    raise ValueError(
                        f"status_metadata[{checksum}].{key} must be a numeric code or None")
                if not math.isfinite(float(value)) or int(value) != value:
                    raise ValueError(
                        f"status_metadata[{checksum}].{key} must be an integer code or None")
                value = int(value)
            entry[key] = value
        validated[checksum] = entry
    return validated


def _validate_bool(value, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a Boolean")
    return value


def _validate_selected_checksums(selected) -> Optional[frozenset]:
    """Selection is explicit: None imports everything, empty is rejected."""
    if selected is None:
        return None
    if isinstance(selected, (str, bytes)) or not isinstance(selected, Iterable):
        raise ValueError("selected_checksums must be an iterable of beatmap MD5 "
                         "checksum strings, or None to import every difficulty")
    digests = {_validate_checksum(value, "selected_checksums entry") for value in selected}
    if not digests:
        raise ValueError("selected_checksums is empty; an explicit selection must "
                         "name at least one difficulty (pass None to import every difficulty)")
    return frozenset(digests)


def _validate_vote_ids(value, label: str) -> list:
    if isinstance(value, bool) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a list of integers")
    ids = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError(f"{label} must contain positive integers")
        ids.append(int(item))
    return ids


def _validate_vote_counts(value, label: str) -> list:
    if isinstance(value, bool) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a list of integers")
    counts = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{label} must contain non-negative integers")
        counts.append(int(item))
    return counts


def _validate_metadata_overrides(overrides) -> Optional[dict]:
    """Only per-difficulty vote columns may be patched, keyed by local MD5."""
    if overrides is None:
        return None
    if not isinstance(overrides, dict):
        raise ValueError("metadata_overrides must map beatmap MD5 checksums to column patches")
    validated = {}
    for raw_checksum, patch in overrides.items():
        checksum = _validate_checksum(raw_checksum, "metadata_overrides key")
        if not isinstance(patch, dict):
            raise ValueError(f"metadata_overrides[{checksum}] must be an object of column patches")
        unknown = [str(column) for column in patch if column not in _OVERRIDE_COLUMNS]
        if unknown:
            raise ValueError(
                f"metadata_overrides[{checksum}] supports only {', '.join(_OVERRIDE_COLUMNS)} "
                f"columns (found: {', '.join(sorted(unknown))})")
        entry = {}
        for column, validate in (("TopTagIds", _validate_vote_ids),
                                 ("TopTagCounts", _validate_vote_counts)):
            if column in patch:
                entry[column] = validate(patch[column], f"metadata_overrides[{checksum}].{column}")
        if {"TopTagIds", "TopTagCounts"} <= entry.keys() \
                and len(entry["TopTagIds"]) != len(entry["TopTagCounts"]):
            raise ValueError(f"metadata_overrides[{checksum}] TopTagIds and TopTagCounts "
                             "must have equal lengths")
        if "UserTagOverrides" in patch:
            value = patch["UserTagOverrides"]
            entry["UserTagOverrides"] = None if value is None else _validate_vote_ids(
                value, f"metadata_overrides[{checksum}].UserTagOverrides")
        validated[checksum] = entry
    return validated


def _validate_tags_metadata(tags_metadata) -> Optional[dict]:
    """tags.json keeps the normalized GET /api/v2/tags payload for training."""
    if tags_metadata is None:
        return None
    tags = tags_metadata.get("tags") if isinstance(tags_metadata, dict) else None
    if not isinstance(tags, list) or any(not isinstance(tag, dict) for tag in tags):
        raise ValueError("tags_metadata must be an object like the osu! API /tags "
                         "payload: {'tag_types': [...], 'tags': [{'id': int, 'name': str}, ...]}")
    try:
        json.dumps(tags_metadata)
    except (TypeError, ValueError) as exc:
        # Fail before staging: a payload that cannot serialize (e.g. numpy
        # scalars from upstream data frames) must not abort the import after
        # files have been copied to the output.
        raise ValueError(f"tags_metadata must be JSON-serializable for tags.json: {exc}") from exc
    return tags_metadata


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
        if path.is_symlink():
            raise DatasetImportError(f"Source must not be a symlink: {path}")
        # Unsupported file types are not fatal here: _collect_mapsets reports
        # them as skips so one stray file cannot abort a library import.
        paths.append(path.resolve())
    if not paths:
        raise DatasetImportError("At least one import source is required")
    return list(dict.fromkeys(paths))


def _lazer_error(path: Path, reason: str) -> LazerInstallError:
    return LazerInstallError(
        f"Cannot read osu!lazer storage at {path}: {reason}. "
        "Close osu!lazer before importing so client.realm can be snapshotted safely "
        "without modifying it. Export mapsets from lazer using File > Export as .osz "
        "and import those files or their folder.")


def _read_lazer_manifest(root: Path, staging: Path, cancel: Optional[CancelCallback],
                         collections: Optional[list] = None) -> list:
    """Read mapset file mappings (and optional collections) from an offline Realm snapshot."""
    from desktop import lazer_reader

    include_collections = collections is not None
    try:
        payload = lazer_reader.read_lazer_manifest(
            root, include_collections=include_collections, cancel=cancel,
        )
    except lazer_reader.LazerReaderCancelled as exc:
        raise ImportCancelled(str(exc)) from exc
    except lazer_reader.LazerReaderError as exc:
        raise _lazer_error(root, str(exc)) from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("sets"), list):
        raise _lazer_error(root, "invalid Realm reader response (missing sets list)")

    if include_collections:
        raw_collections = payload.get("collections")
        if not isinstance(raw_collections, list):
            raise _lazer_error(root, "invalid Realm reader response (collections must be a list)")
        parsed_collections = []
        for entry in raw_collections:
            if not isinstance(entry, dict):
                raise _lazer_error(root, "invalid Realm reader response (collection entry must be an object)")
            name = entry.get("name")
            hashes = entry.get("hashes")
            if not isinstance(name, str) or not isinstance(hashes, list) or any(not isinstance(h, str) for h in hashes):
                raise _lazer_error(root, "invalid Realm reader response (invalid collection entry)")
            parsed_collections.append({"name": name, "hashes": list(hashes)})
        collections.extend(parsed_collections)

    return payload["sets"]




def _stage_lazer(root: Path, staging: Path, limits: ArchiveLimits, skipped: list,
                 cancel: Optional[CancelCallback], progress: Optional[ProgressCallback],
                 selected_checksums: Optional[frozenset] = None) -> Path:
    """Reconstruct only beatmaps and referenced audio from verified native mappings.

    Without a selection, one broken entry rejects the whole mapset record.
    With ``selected_checksums``, a difficulty whose own data is broken is
    reported as a per-map skip and never blocks the selected difficulties of
    the same mapset; broken entries nothing selected references are dropped.
    """
    if not (root / "files").is_dir():
        raise _lazer_error(root, "the hash store (files directory) is missing")
    records = _read_lazer_manifest(root, staging / "reader", cancel)
    destination = staging / "mapsets"
    destination.mkdir(parents=True)
    seen_ids = set()
    staged_checksums: set[str] = set()
    _emit(progress, "reading_lazer", 0, len(records))

    # Indexed selected import: when records provide Realm Beatmap MD5 indexes,
    # resolve requested checksums directly without opening unselected .osu blobs,
    # and try deterministic alternate candidates if the primary blob is broken.
    if selected_checksums is not None and any(
            isinstance(rec, dict) and isinstance(rec.get("beatmaps"), list) for rec in records):
        set_contexts: dict[str, dict] = {}
        candidates_by_md5: dict[str, list[tuple[str, str, str, str, str]]] = {}
        for index, record in enumerate(records, 1):
            _check_cancel(cancel)
            try:
                identifier = record["id"]
                if not isinstance(identifier, str) or not re.fullmatch(r"[0-9a-fA-F]{32}", identifier):
                    raise ValueError("invalid BeatmapSet ID")
                set_key = identifier.lower()
                if set_key in seen_ids:
                    raise ValueError("duplicate BeatmapSet ID")
                seen_ids.add(set_key)
                online_id = _safe_id(record.get("online_id"))
                folder_name = f"{online_id} lazer {identifier}" if online_id > 0 else f"lazer {identifier}"
                files = record["files"]
                if not isinstance(files, list) or len(files) > limits.max_entries:
                    raise ValueError("mapset file mapping exceeds the entry limit")
                mapping = {}
                entry_errors: dict[str, tuple[str, Exception]] = {}
                for entry in files:
                    name = None
                    try:
                        name = "/".join(_safe_entry_parts(entry["name"]))
                        content_hash = entry["hash"]
                        if not isinstance(content_hash, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", content_hash):
                            raise ValueError(f"invalid file hash for {name}")
                        key = name.casefold()
                        value = (name, content_hash.lower())
                        if key in mapping and mapping[key] != value:
                            raise ValueError(f"conflicting file mapping for {name}")
                        mapping[key] = value
                    except (OSError, ValueError, KeyError, TypeError, _UnsafeArchiveError) as exc:
                        if name is not None:
                            entry_errors.setdefault(name.casefold(), (name, exc))
                set_contexts[set_key] = {
                    "dest": destination / folder_name,
                    "mapping": mapping,
                    "entry_errors": entry_errors,
                    "written": 0,
                }
                for bm in record.get("beatmaps") or ():
                    if not isinstance(bm, dict):
                        continue
                    bm_md5 = str(bm.get("md5") or "").strip().lower()
                    if bm_md5 not in selected_checksums:
                        continue
                    bm_sha = str(bm.get("sha256") or "").strip().lower()
                    bm_file = str(bm.get("file") or "").strip()
                    bm_guid = str(bm.get("id") or "").strip().lower()
                    candidates_by_md5.setdefault(bm_md5, []).append(
                        (set_key, bm_guid, bm_file.casefold(), bm_file, bm_sha)
                    )
            except (OSError, ValueError, KeyError, TypeError, _UnsafeArchiveError) as exc:
                skipped.append(ImportSkipped(str(root / LAZER_MARKER), f"lazer mapset rejected: {exc}"))
            _emit(progress, "reading_lazer", index, len(records))

        def materialize_in(ctx, entry):
            name, content_hash = entry
            target = ctx["dest"].joinpath(*name.split("/"))
            if target.exists():
                return target, False
            blob = root / "files" / content_hash[0] / content_hash[:2] / content_hash
            if not blob.is_file() or not blob.resolve().is_relative_to((root / "files").resolve()):
                raise ValueError(f"missing hash-store file for {name}")
            size = blob.stat().st_size
            ctx["written"] += size
            if ctx["written"] > limits.max_uncompressed_bytes:
                ctx["written"] -= size
                raise ValueError("mapset content exceeds the byte limit")
            try:
                _copy_file(blob, target, cancel)
                if _content_hash(target, cancel) != content_hash:
                    raise ValueError(f"hash-store checksum mismatch for {name}")
            except BaseException:
                ctx["written"] -= size
                target.unlink(missing_ok=True)
                raise
            return target, True

        for md5 in sorted(candidates_by_md5):
            _check_cancel(cancel)
            candidates = sorted(candidates_by_md5[md5], key=lambda item: (item[0], item[1], item[2]))
            failures = []
            succeeded = False
            for set_key, _bm_guid, _file_key, raw_file, bm_sha in candidates:
                ctx = set_contexts[set_key]
                osu_target = None
                osu_created = False
                try:
                    name = "/".join(_safe_entry_parts(raw_file))
                    if not re.fullmatch(r"[0-9a-f]{64}", bm_sha):
                        raise ValueError(f"invalid file hash for {name}")
                    deferred = ctx["entry_errors"].get(name.casefold())
                    if deferred is not None:
                        raise deferred[1]
                    osu_target, osu_created = materialize_in(ctx, (name, bm_sha))
                    actual_md5 = hashlib.md5(osu_target.read_bytes()).hexdigest()
                    if actual_md5 != md5:
                        raise ValueError(f"beatmap MD5 mismatch for {name}")
                    parsed = parse_osu(osu_target)
                    validate_osu_measurements(parsed)
                    wanted = _audio_wanted(parsed["general"].get("AudioFilename", ""))
                    if not wanted:
                        raise ValueError(f"missing AudioFilename in {name}")
                    parts = _safe_entry_parts(wanted)
                    audio_key = (Path(name).parent / Path(*parts)).as_posix().casefold()
                    audio_deferred = ctx["entry_errors"].get(audio_key)
                    if audio_deferred is not None:
                        raise audio_deferred[1]
                    if audio_key not in ctx["mapping"]:
                        raise ValueError(f"audio mapping not found for {name}: {wanted}")
                    materialize_in(ctx, ctx["mapping"][audio_key])
                    succeeded = True
                    staged_checksums.add(md5)
                    break
                except (OSError, ValueError, KeyError, TypeError, _UnsafeArchiveError) as exc:
                    if osu_target is not None and osu_created:
                        osu_target.unlink(missing_ok=True)
                    failures.append((raw_file or md5, exc))
            if not succeeded:
                for failed_name, exc in failures:
                    skipped.append(ImportSkipped(str(root / LAZER_MARKER),
                                                 f"lazer map skipped: {failed_name}: {exc}"))
        return destination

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
            selecting = selected_checksums is not None
            mapping = {}
            # With a selection, one broken entry (a missing hash-store blob or
            # an invalid/conflicting mapping on an unselected map's audio) must
            # not veto the whole mapset and lose the selected good maps. Such
            # errors are deferred until something materializes needs the entry;
            # leftovers belong to unselected content and are dropped (or, for
            # .osu entries, reported as per-map skips).
            entry_errors: dict[str, tuple[str, Exception]] = {}
            for entry in files:
                name = None
                try:
                    name = "/".join(_safe_entry_parts(entry["name"]))
                    content_hash = entry["hash"]
                    if not isinstance(content_hash, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", content_hash):
                        raise ValueError(f"invalid file hash for {name}")
                    key = name.casefold()
                    value = (name, content_hash.lower())
                    if key in mapping and mapping[key] != value:
                        raise ValueError(f"conflicting file mapping for {name}")
                    mapping[key] = value
                except (OSError, ValueError, KeyError, TypeError, _UnsafeArchiveError) as exc:
                    if not selecting:
                        raise
                    if name is not None:
                        entry_errors.setdefault(name.casefold(), (name, exc))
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
                size = blob.stat().st_size
                written += size
                if written > limits.max_uncompressed_bytes:
                    raise ValueError("mapset content exceeds the byte limit")
                try:
                    _copy_file(blob, target, cancel)
                    if _content_hash(target, cancel) != content_hash:
                        raise ValueError(f"hash-store checksum mismatch for {name}")
                except BaseException:
                    written -= size
                    # Leave no partial blob behind: the next lookup must not
                    # mistake a truncated file for staged content.
                    target.unlink(missing_ok=True)
                    raise
                return target

            def skip_map(map_name, exc):
                skipped.append(ImportSkipped(str(root / LAZER_MARKER),
                                             f"lazer map skipped: {map_name}: {exc}"))

            for name, content_hash in sorted(mapping.values()):
                _check_cancel(cancel)
                if Path(name).suffix.lower() != ".osu":
                    continue
                deferred = entry_errors.pop(name.casefold(), None)
                if deferred is not None:
                    if not selecting:
                        raise deferred[1]
                    # Its bytes cannot be verified, so its checksum is unknown:
                    # the difficulty can be neither selected nor imported.
                    skip_map(*deferred)
                    continue
                try:
                    osu = materialize((name, content_hash))
                except (OSError, ValueError, KeyError, TypeError, _UnsafeArchiveError) as exc:
                    if not selecting:
                        raise
                    skip_map(name, exc)  # checksum unknowable: cannot be selected
                    continue
                if selecting:
                    checksum = hashlib.md5(osu.read_bytes()).hexdigest()
                    if checksum not in selected_checksums or checksum in staged_checksums:
                        osu.unlink()
                        continue
                try:
                    parsed = parse_osu(osu)
                    validate_osu_measurements(parsed)
                    wanted = _audio_wanted(parsed["general"].get("AudioFilename", ""))
                    if not wanted:
                        raise ValueError(f"missing AudioFilename in {name}")
                    parts = _safe_entry_parts(wanted)
                    key = (Path(name).parent / Path(*parts)).as_posix().casefold()
                    audio_deferred = entry_errors.get(key)
                    if audio_deferred is not None:
                        # Looked up, not consumed: several selected
                        # difficulties may share one audio entry, and each of
                        # them must see its bad or conflicting mapping rather
                        # than importing from whichever duplicate won.
                        raise audio_deferred[1]
                    if key not in mapping:
                        raise ValueError(f"audio mapping not found for {name}: {wanted}")
                    materialize(mapping[key])
                    if selecting:
                        staged_checksums.add(checksum)
                except (OSError, ValueError, KeyError, TypeError, _UnsafeArchiveError) as exc:
                    if not selecting:
                        raise
                    osu.unlink()
                    skip_map(name, exc)
            for deferred in entry_errors.values():
                if Path(deferred[0]).suffix.lower() == ".osu":
                    skip_map(*deferred)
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
def _safe_entry_parts(raw_name: str, *, portable: bool = True) -> list[str]:
    """Validate a relative path; require portable names for materialized content."""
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
        if not portable:
            continue
        if part != part.rstrip(" ."):
            raise _UnsafeArchiveError(f"entry {raw_name!r} has a trailing dot or space")
        if part.split(".", 1)[0].strip().lower() in _WINDOWS_RESERVED:
            raise _UnsafeArchiveError(f"reserved device name entry {raw_name!r}")
        if any(character in _WINDOWS_INVALID for character in part):
            raise _UnsafeArchiveError(f"entry {raw_name!r} contains Windows-invalid characters")
    return parts


def _validate_entry(info: zipfile.ZipInfo, *, portable: bool = True) -> list[str]:
    parts = _safe_entry_parts(info.orig_filename, portable=portable)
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
                     cancel: Optional[CancelCallback], skipped: list) -> None:
    """Stage maps and their audio, retaining path/type/collision checks for the ZIP."""
    with zipfile.ZipFile(zip_path) as archive:
        infos = archive.infolist()
        if len(infos) > limits.max_entries:
            raise _UnsafeArchiveError(
                f"archive holds {len(infos)} entries, above the limit of {limits.max_entries}")
        maps, audio_files = [], {}
        entry_names = set()
        file_names = set()
        directory_names = set()
        for info in infos:
            _check_cancel(cancel)
            suffix = Path(info.orig_filename.replace("\\", "/").rstrip(" .")).suffix.lower()
            useful = not info.is_dir() and (suffix == ".osu" or suffix in AUDIO_EXTS)
            # Unused storyboard/video names need not be Windows-portable: they
            # are never written. Traversal, special files and collisions still fail.
            parts = _validate_entry(info, portable=useful)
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
            if suffix == ".osu":
                maps.append((info, parts))
            elif suffix in AUDIO_EXTS:
                audio_files[key] = (info, parts)

        declared_total = written = 0
        root = dest.resolve()

        def extract(info, parts):
            nonlocal declared_total, written
            _check_cancel(cancel)
            declared_total += max(int(info.file_size), 0)
            if declared_total > limits.max_uncompressed_bytes:
                raise _UnsafeArchiveError(
                    f"uncompressed content ({declared_total} bytes) exceeds the limit of "
                    f"{limits.max_uncompressed_bytes} bytes")
            target = dest.joinpath(*parts)
            if not target.resolve().is_relative_to(root):
                raise _UnsafeArchiveError(f"entry {info.filename!r} escapes the extraction folder")
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, open(target, "xb") as output:
                    budget = min(info.file_size, limits.max_uncompressed_bytes - written)
                    written += _copy_bounded(source, output, budget, cancel)
            except ImportCancelled:
                raise
            except (OSError, RuntimeError, NotImplementedError, ValueError, zipfile.BadZipFile) as exc:
                raise _UnsafeArchiveError(f"could not extract {info.filename!r}: {exc}") from exc
            _stamp_entry_time(target, info.date_time)
            return target

        # Index audio by map folder as well as full name to preserve the loose
        # converter's single-audio fallback without extracting unrelated tracks.
        audio_by_folder = {}
        for key in audio_files:
            audio_by_folder.setdefault(key[:-1], []).append(key)
        selected_audio = set()
        for info, parts in maps:
            target = extract(info, parts)
            key = reason = None
            try:
                parsed = parse_osu(target)
                validate_osu_measurements(parsed)
                parent_key = tuple(part.casefold() for part in parts[:-1])
                wanted = _audio_wanted(parsed["general"].get("AudioFilename", ""))
                try:
                    wanted_parts = _safe_entry_parts(wanted) if wanted else []
                    requested = parent_key + tuple(part.casefold() for part in wanted_parts)
                    if requested in audio_files:
                        key = requested
                    elif len(wanted_parts) <= 1:
                        candidates = audio_by_folder.get(parent_key, [])
                        if len(candidates) == 1:
                            key = candidates[0]
                except _UnsafeArchiveError:
                    pass
                mode = _safe_mode(parsed["general"].get("Mode", "0"))
                if mode not in MODE_NAMES:
                    reason = f"unsupported game mode: {mode}"
                elif key is None:
                    reason = "audio file not found in the mapset folder"
                elif sum(object_stats(parsed["objects"])[:3]) == 0:
                    reason = "no hit objects"
            except (OSError, ValueError, OverflowError) as exc:
                reason = f"could not read beatmap: {exc}"
            if reason:
                # Do not let omitting unused tracks turn an ambiguous/missing
                # reference into a single-audio fallback on the later scan.
                target.unlink()
                skipped.append(ImportSkipped(str(zip_path / info.filename), reason))
            else:
                selected_audio.add(key)
        for key in sorted(selected_audio):
            extract(*audio_files[key])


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
    archive_skips = []
    try:
        _extract_archive(zip_path, dest, limits, cancel, archive_skips)
    except ImportCancelled:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    except (zipfile.BadZipFile, _UnsafeArchiveError, NotImplementedError, OSError,
            RuntimeError, ValueError) as exc:
        shutil.rmtree(dest, ignore_errors=True)
        skipped.append(ImportSkipped(str(zip_path), f"archive rejected: {exc}"))
        return None
    skipped.extend(archive_skips)
    return dest


# --------------------------------------------------------------------- discovery
def _collect_mapsets(sources: list[Path], staging: Path, limits: ArchiveLimits,
                     skipped: list, cancel: Optional[CancelCallback],
                     progress: Optional[ProgressCallback],
                     selected_checksums: Optional[frozenset] = None):
    """Stage archive sources and group every discovered .osu file by mapset folder.

    Returns ([(folder, osu_files)] sorted by folder, number of archives seen).
    """
    folder_roots, pending_archives = [], []
    mapsets: dict[Path, list[Path]] = {}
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
                                      skipped, cancel, progress, selected_checksums)
                folder_roots.append(staged)
            elif source.name.lower() == "files" and (source.parent / LAZER_MARKER).is_file():
                raise _lazer_error(source.parent, "select the storage root, rather than its files subdirectory")
            else:
                folder_roots.append(source)
        elif source.suffix.lower() == ".osz":
            pending_archives.append(source)
        elif source.suffix.lower() == ".osu":
            if not source.is_file() or source.is_symlink():
                skipped.append(ImportSkipped(str(source), "selected beatmap is not an ordinary file"))
            else:
                mapsets.setdefault(source.parent, []).append(source)
        else:
            skipped.append(ImportSkipped(
                str(source), "unsupported source: expected a folder, .osu file, or .osz archive"))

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
            validate_osu_measurements(parsed)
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


def _set_identity(folder: Path, usable: list, cancel: Optional[CancelCallback] = None):
    preferred = _preferred_set(folder, usable)
    audio_hash = _content_hash(usable[0][2], cancel)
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


def _filter_selected(units, selected: Optional[frozenset], skipped: list,
                     cancel: Optional[CancelCallback]):
    """Restrict staged difficulties to the selected .osu MD5 checksums.

    Runs before ``_prepare_units`` so unselected difficulties (and audio only
    they reference) never enter the dataset. Selection is explicit: a checksum
    that matches no scanned difficulty is reported as a skip, never silently
    widened into a whole-library import.
    """
    if selected is None:
        return units
    matched = set()
    filtered = []
    for folder, osu_files in units:
        kept = []
        for osu_path in osu_files:
            _check_cancel(cancel)
            digest = hashlib.md5(osu_path.read_bytes()).hexdigest()
            if digest in selected:
                matched.add(digest)
                kept.append(osu_path)
        if kept:
            filtered.append((folder, kept))
    for digest in sorted(selected - matched):
        skipped.append(ImportSkipped(digest, "selected difficulty not found in the imported sources"))
    return filtered


def _existing_identities(existing, out_data: Path,
                         cancel: Optional[CancelCallback] = None) -> dict:
    identities = {}
    if existing is not None:
        for name, group in existing.groupby("BeatmapSetFolder", sort=False):
            _check_cancel(cancel)
            row = group.iloc[0]
            folder = out_data / name
            try:
                parsed = parse_osu(folder / row["BeatmapFile"])
                audio = folder / row["AudioFile"]
                identities[name] = _set_identity(folder, [(None, parsed, audio, None)], cancel)
            except (OSError, ValueError):
                identities[name] = ("set", int(row["BeatmapSetId"]))
    return identities


def _allocate_set(folder: Path, usable: list, set_ids: IdAllocator, folder_to_set: dict,
                  identities: dict, cancel: Optional[CancelCallback] = None):
    """Merge matching sets, but disambiguate unrelated same-named folders."""
    base = _portable_name(folder.name)
    identity = _set_identity(folder, usable, cancel)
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


_API_NUMERIC_TARGETS = frozenset({
    "DifficultyRating", "Accuracy", "Ar", "Bpm", "Cs", "Drain", "BeatmapSetBpm",
    "TotalLength", "HitLength", "MaxCombo", "CountCircles", "CountSliders",
    "CountSpinners", "PassCount", "PlayCount", "FavouriteCount", "UserId",
    "BeatmapSetUserId", "GenreId", "LanguageId", "ModeInt",
})


def _is_valid_api_patch_value(target: str, value) -> bool:
    if isinstance(value, float) and not math.isfinite(value):
        return False
    if target in _API_NUMERIC_TARGETS:
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, float)):
            return math.isfinite(value)
        try:
            return math.isfinite(float(str(value).strip()))
        except (TypeError, ValueError):
            return False
    return True


def _known_status(value) -> Optional[str]:
    """Resolve a canonical status string or numeric status code."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        value = value.strip().lower()
        return value if value in STATUS_CODES else None
    if isinstance(value, numbers.Real):
        try:
            if not math.isfinite(float(value)) or int(value) != value:
                return None
        except (OverflowError, ValueError):
            return None
        for name, code in STATUS_CODES.items():
            if code == int(value):
                return name
    return None


def _status_from_fields(record: Optional[dict], status_key: str = "status",
                        code_key: str = "ranked") -> Optional[str]:
    """Prefer a recognized status string, then its numeric code."""
    if not isinstance(record, dict):
        return None
    status = _known_status(record.get(status_key))
    return status if status is not None else _known_status(record.get(code_key))


def _api_status_sources(api_data: Optional[dict]):
    """Return difficulty and parent statuses from a legacy API payload."""
    if not isinstance(api_data, dict):
        return None, None
    beatmap = api_data.get("beatmap", api_data)
    if not isinstance(beatmap, dict):
        return None, None
    beatmapset = api_data.get("beatmapset", beatmap.get("beatmapset", {}))
    if not isinstance(beatmapset, dict):
        beatmapset = {}
    return (_status_from_fields(beatmap), _status_from_fields(beatmapset))


def _saved_status_sources(row) -> tuple[Optional[str], Optional[str]]:
    """Read the independent difficulty and parent status pairs from a row."""
    if row is None:
        return None, None
    return (_status_from_fields(dict(row), "Status", "Ranked"),
            _status_from_fields(dict(row), "BeatmapSetStatus", "BeatmapSetRanked"))


def _resolve_statuses(fetched_difficulty: Optional[str], fetched_set: Optional[str],
                      saved_difficulty: Optional[str], saved_set: Optional[str]):
    """Resolve effective, difficulty, and parent statuses.

    Eligibility uses the first known status in the approved order.  The two
    stored pairs retain independent known difficulty/parent values, filling a
    missing pair from the effective status so every status has a matching code.
    """
    effective = next((value for value in (
        fetched_difficulty, fetched_set, saved_difficulty, saved_set,
    ) if value is not None), "graveyard")
    difficulty = fetched_difficulty or saved_difficulty or effective
    parent = fetched_set or saved_set or effective
    return effective, difficulty, parent


def _status_pair_patch(difficulty: str, parent: str) -> dict:
    return {
        "Status": difficulty,
        "Ranked": STATUS_CODES[difficulty],
        "BeatmapSetStatus": parent,
        "BeatmapSetRanked": STATUS_CODES[parent],
    }


def _api_metadata_patch(api_data: Optional[dict]) -> dict:
    """Translate one API difficulty plus its parent set into MMRS columns."""
    if not isinstance(api_data, dict):
        return {}
    beatmap = api_data.get("beatmap", api_data)
    if not isinstance(beatmap, dict):
        return {}
    beatmapset = api_data.get("beatmapset", beatmap.get("beatmapset", {}))
    if not isinstance(beatmapset, dict):
        beatmapset = {}
    patch = {}
    fields = {
        "artist": "Artist", "artist_unicode": "ArtistUnicode", "creator": "Creator",
        "favourite_count": "FavouriteCount", "nsfw": "Nsfw", "source": "Source",
        "title": "Title", "title_unicode": "TitleUnicode", "user_id": "BeatmapSetUserId",
        "video": "Video", "description": "Description", "genre_id": "GenreId",
        "genre": "GenreName", "genre_name": "GenreName", "language_id": "LanguageId",
        "language": "LanguageName", "language_name": "LanguageName",
        "bpm": "BeatmapSetBpm", "last_updated": "BeatmapSetLastUpdated",
        "ranked_date": "RankedDate", "submitted_date": "SubmittedDate",
        "tags": "Tags", "spotlight": "Spotlight", "discussion_locked": "DiscussionLocked",
    }
    for source, target in fields.items():
        if source in beatmapset and beatmapset[source] is not None:
            if _is_valid_api_patch_value(target, beatmapset[source]):
                patch[target] = beatmapset[source]
    # "checksum" is deliberately not mapped: rows must keep the MD5 of the local
    # .osu file, because the API may describe a newer version of the beatmap
    # than the file on disk and checksum-keyed lookups would silently break.
    beatmap_fields = {
        "difficulty_rating": "DifficultyRating", "mode": "Mode", "total_length": "TotalLength",
        "version": "Version", "max_combo": "MaxCombo", "user_id": "UserId",
        "accuracy": "Accuracy", "ar": "Ar", "bpm": "Bpm", "count_circles": "CountCircles",
        "count_sliders": "CountSliders", "count_spinners": "CountSpinners", "cs": "Cs",
        "drain": "Drain", "hit_length": "HitLength", "mode_int": "ModeInt",
        "passcount": "PassCount", "playcount": "PlayCount", "last_updated": "LastUpdated",
    }
    for source, target in beatmap_fields.items():
        if source in beatmap and beatmap[source] is not None:
            if _is_valid_api_patch_value(target, beatmap[source]):
                patch[target] = beatmap[source]
    if "UserId" not in patch and "BeatmapSetUserId" in patch:
        patch["UserId"] = patch["BeatmapSetUserId"]
    difficulty_status, parent_status = _api_status_sources(api_data)
    if difficulty_status is not None or parent_status is not None:
        # Preserve independently known difficulty and parent values while
        # filling whichever side is missing from the effective fallback.
        _, difficulty_status, parent_status = _resolve_statuses(
            difficulty_status, parent_status, None, None)
        patch.update(_status_pair_patch(difficulty_status, parent_status))
    top_tags = beatmap.get("top_tag_ids")
    if isinstance(top_tags, list):
        ids, counts = [], []
        for tag in top_tags:
            if not isinstance(tag, dict):
                continue
            try:
                tag_id, count = int(tag["tag_id"]), int(tag["count"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if tag_id > 0 and count >= 0:
                ids.append(tag_id)
                counts.append(count)
        patch["TopTagIds"] = ids
        patch["TopTagCounts"] = counts
    if "user_tag_overrides" in api_data:
        values = api_data["user_tag_overrides"]
        if values is None:
            patch["UserTagOverrides"] = None
        elif isinstance(values, (list, tuple, set)):
            patch["UserTagOverrides"] = sorted({int(value) for value in values if int(value) > 0})
    return patch


def _beatmap_row(osu_path: Path, parsed: dict, audio: Path, stats: tuple, *,
                 set_id: int, beatmap_id: int, status: str, status_code: int,
                 user_id: int, stamp: str, api_metadata: Optional[dict] = None) -> dict:
    """Build one metadata row; mirrors the make_mmrs_dataset schema exactly."""
    general, metadata, difficulty = parsed["general"], parsed["metadata"], parsed["difficulty"]
    circles, sliders, spinners, first_t, last_t = stats
    mode = _safe_mode(general.get("Mode", 0) or 0)
    od = fnum(difficulty, "OverallDifficulty", 5.0)
    stars, max_combo = rosu_stats(osu_path)
    if stars and not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in stars):
        stars = None
    sr1 = stars[SR_RATES.index(1.0)] if stars else 0.0
    length = audio_length(audio) or int(round(last_t / 1000))
    bpm = first_bpm(parsed["timing"])
    title = metadata.get("Title", "")
    artist = metadata.get("Artist", "")
    # The row checksum is the MD5 of the local .osu bytes: local overrides and
    # external lookups key on it, so an API patch must never replace it.
    checksum = hashlib.md5(osu_path.read_bytes()).hexdigest()
    row = {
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
        "Checksum": checksum,
        "MaxCombo": max_combo if max_combo else circles + sliders + spinners,
        "Accuracy": od, "Ar": fnum(difficulty, "ApproachRate", od), "Bpm": bpm,
        "CountCircles": circles, "CountSliders": sliders, "CountSpinners": spinners,
        "Cs": fnum(difficulty, "CircleSize", 5.0), "Drain": fnum(difficulty, "HPDrainRate", 5.0),
        "HitLength": int(round((last_t - first_t) / 1000)), "IsScoreable": True,
        "LastUpdated": stamp, "ModeInt": mode, "PassCount": 0, "PlayCount": 0,
        "Ranked": status_code,
        "StarRating": stars if stars else [0.0] * len(SR_RATES),
        "OmdbTags": [], "TopTagIds": [], "TopTagCounts": [], "UserTagOverrides": None,
        "AudioFile": audio.relative_to(osu_path.parent).as_posix(),
        "BeatmapSetFolder": None,  # filled by caller
        "BeatmapFile": osu_path.name,
    }
    row.update(_api_metadata_patch(api_metadata))
    row["Checksum"] = checksum
    if row.get("BeatmapSetUserId") is None:
        row["BeatmapSetUserId"] = user_id
    if row.get("UserId") is None:
        row["UserId"] = user_id
    return row


def _vote_list_cell(value) -> list:
    """Normalize one votes cell; parquet round-trips list columns as ndarrays."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    return []  # None, NaN, or any other scalar: the votes are absent


def _override_cell(value):
    """Nullable local overrides keep list data; anything else means "unset"."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return list(value)
    return None


def _wipes_local_value(column: str, value, current) -> bool:
    """Keep a local UserTagOverrides edit when the API omits that field.

    Community votes are API-owned raw metadata, so even a successful empty
    response must replace stale ``TopTagIds`` and ``TopTagCounts`` values.
    Explicit ``metadata_overrides`` patches bypass this guard on purpose.
    """
    if column == "UserTagOverrides":
        return value is None and isinstance(current, (list, tuple, np.ndarray))
    return False


def _lowercase_checksum(value):
    return value.strip().lower() if isinstance(value, str) else None


def _values_equal(left, right) -> bool:
    """Compare parquet scalar/list cells without ambiguous numpy truth values."""
    if left is right:
        return True
    if left is None or right is None:
        return False
    try:
        if pd.isna(left) and pd.isna(right):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(left, (list, tuple, np.ndarray)) or isinstance(right, (list, tuple, np.ndarray)):
        try:
            return list(left) == list(right)
        except TypeError:
            return False
    try:
        result = left == right
        return bool(result) if not isinstance(result, (list, tuple, np.ndarray)) else False
    except (TypeError, ValueError):
        return False


def _changed_patch(row, patch: dict) -> dict:
    """Keep only fields whose value differs from an existing row."""
    return {column: value for column, value in patch.items()
            if column not in row or not _values_equal(row[column], value)}


_DATE_COLUMNS = frozenset({
    "BeatmapSetLastUpdated", "RankedDate", "SubmittedDate", "LastUpdated",
})


def _metadata_timestamp(value):
    """Normalize API/local timestamps before assigning into datetime columns."""
    if value is None or value is pd.NaT:
        return value
    try:
        parsed = pd.to_datetime(value, errors="raise", utc=True)
    except (TypeError, ValueError, OverflowError):
        return value
    if pd.isna(parsed):
        return pd.NaT
    return parsed.tz_localize(None)


def _manual_metadata_patch(status: str, status_code: int, user_id: int,
                           stamp: Optional[str] = None) -> dict:
    patch = _status_pair_patch(status, status)
    patch.update(UserId=user_id, BeatmapSetUserId=user_id)
    if stamp is not None:
        patch.update(BeatmapSetLastUpdated=stamp, RankedDate=stamp,
                     SubmittedDate=stamp, LastUpdated=stamp)
    return patch


def _write_metadata(meta_path: Path, existing, rows: list[dict], updates: Optional[dict] = None,
                    overrides: Optional[dict] = None,
                    status_updates: Optional[dict] = None) -> None:
    """Append rows and apply API refreshes and local overrides atomically.

    ``updates`` holds API metadata keyed by online beatmap id and refreshes both
    new and existing rows, minus the local checksum and without wiping curated
    vote/override values with empty responses. ``overrides`` holds explicit
    local patches keyed by the row's own Checksum MD5 and always win.
    """
    if existing is not None:
        existing = existing.copy()
        # Migrate legacy vote columns before any patching. Earlier writers left
        # all-null vote columns whose float64 dtype silently corrupts list
        # assignment through ``.at`` (pandas coerces the list to a scalar, so
        # an override of [4] would read back as [] after the final cell
        # normalization), and parquet round-trips list cells as ndarrays.
        for column, default, normalize in (("TopTagIds", [], _vote_list_cell),
                                           ("TopTagCounts", [], _vote_list_cell),
                                           ("UserTagOverrides", None, _override_cell)):
            if column not in existing.columns:
                existing[column] = [default for _ in range(len(existing))]
            else:
                existing[column] = existing[column].map(normalize)
    if existing is not None and not rows:
        # Refresh-only commit (API patches, local overrides, or a tags.json
        # republish with nothing new to append). Concatenating an empty frame
        # here would promote every integer column (Id, BeatmapSetId, ...) to
        # float64 through pandas' NaN dtype alignment, so operate on a copy of
        # the existing rows instead. The copy also keeps the caller's frame
        # unchanged when the patch loops below edit ``full`` in place.
        full = existing.copy()
    else:
        new_df = pd.DataFrame(rows)
        if existing is not None:
            for column in ("TopTagIds", "TopTagCounts", "UserTagOverrides"):
                if column in existing.columns and column not in new_df.columns:
                    new_df[column] = [[] for _ in rows] if column != "UserTagOverrides" else [None for _ in rows]
        full = pd.concat([existing, new_df], ignore_index=True) if existing is not None else new_df
    if updates:
        for patch in updates.values():
            for column in patch:
                if column not in full.columns:
                    full[column] = [None] * len(full)
        map_ids = pd.to_numeric(full["Id"], errors="coerce")
        for beatmap_id, patch in updates.items():
                for index in full.index[map_ids == int(beatmap_id)]:
                    for column, value in patch.items():
                        if _wipes_local_value(column, value, full.at[index, column]):
                            continue
                        if column in _DATE_COLUMNS:
                            value = _metadata_timestamp(value)
                        full.at[index, column] = value

    if status_updates:
        if "Checksum" not in full.columns:
            raise ValueError("status_updates needs a Checksum column; "
                             "this dataset metadata predates checksums")
        checksums = full["Checksum"].map(_lowercase_checksum)
        for checksum, patch in status_updates.items():
            for index in full.index[checksums == checksum]:
                for column, value in patch.items():
                    if column in _DATE_COLUMNS:
                        value = _metadata_timestamp(value)
                    full.at[index, column] = value
    if overrides:
        if "Checksum" not in full.columns:
            raise ValueError("metadata_overrides needs a Checksum column; "
                             "this dataset metadata predates checksums")
        if "UserTagOverrides" not in full.columns:
            full["UserTagOverrides"] = [None] * len(full)
        checksums = full["Checksum"].map(_lowercase_checksum)
        for checksum, patch in overrides.items():
            for index in full.index[checksums == checksum]:
                for column, value in patch.items():
                    full.at[index, column] = value
    for column in ("TopTagIds", "TopTagCounts"):
        if column in full.columns:
            full[column] = full[column].map(_vote_list_cell)
    if "UserTagOverrides" in full.columns:
        full["UserTagOverrides"] = full["UserTagOverrides"].map(_override_cell)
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


def _write_tags_metadata(path: Path, tags_metadata: dict) -> None:
    """Publish dataset/tags.json atomically for the training tokenizer."""
    handle, temp_name = tempfile.mkstemp(prefix=".tags-", suffix=".json", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as temporary:
            json.dump(tags_metadata, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
        os.replace(temp_path, path)
    finally:
        # Reached on every failure path (including a non-serializable payload
        # raising inside json.dump), so no .tags-* partial is ever left behind
        # to block the rollback of a fresh output directory.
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
                    cancel: Optional[CancelCallback], updates: Optional[dict] = None,
                    overrides: Optional[dict] = None,
                    tags_metadata: Optional[dict] = None,
                    status_updates: Optional[dict] = None) -> None:
    """Publish new files with rollback; metadata replacement is the commit point.

    ``tags.json`` is staged before the commit point and removed/restored when
    any later step fails, so tags and metadata never disagree.
    """
    created_files, created_dirs = [], []
    tags_path = output / "tags.json"
    saved_tags = tags_path.read_bytes() if tags_path.is_file() else None
    published_tags = False

    def ensure_directory(path):
        missing = []
        while not path.exists():
            missing.append(path)
            path = path.parent
        for directory in reversed(missing):
            directory.mkdir()
            created_dirs.append(directory)

    def restore_tags():
        if not published_tags:
            return
        try:
            if saved_tags is None:
                tags_path.unlink(missing_ok=True)
                return
            handle, restore_name = tempfile.mkstemp(prefix=".tags-", suffix=".json", dir=output)
            os.close(handle)
            restore_path = Path(restore_name)
            try:
                restore_path.write_bytes(saved_tags)
                os.replace(restore_path, tags_path)
            finally:
                restore_path.unlink(missing_ok=True)
        except OSError:
            pass  # best-effort, like the file rollback below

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
        if tags_metadata is not None:
            _write_tags_metadata(tags_path, tags_metadata)
            published_tags = True
        if existing is not None or rows:
            _write_metadata(output / "metadata.parquet", existing, rows, updates, overrides,
                           status_updates)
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
        restore_tags()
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


def preview_import(sources, *, selected_checksums: Optional[Iterable[str]] = None,
                   archive_limits: Optional[ArchiveLimits] = None,
                   cancel: Optional[CancelCallback] = None,
                   progress: Optional[ProgressCallback] = None) -> ImportPreview:
    """Count mapsets, beatmaps, and skips for the given sources without writing.

    Archives are staged into a temporary directory for inspection only; source
    files are never modified and no dataset output is produced. Accepts the same
    ``selected_checksums`` selection as :func:`import_dataset` so counts match.
    """
    selected = _validate_selected_checksums(selected_checksums)
    limits = archive_limits or ArchiveLimits()
    paths = _resolve_sources(sources)
    skipped: list[ImportSkipped] = []
    beatmaps = archive_count = 0
    seen: set[tuple[str, str]] = set()
    seen_checksums: set[str] = set()
    imported_sets: set[str] = set()
    names, identities = {}, {}
    set_ids = IdAllocator(DEFAULT_ID_START, set())
    with tempfile.TemporaryDirectory(prefix="mmrs-import-preview-") as staging_name:
        units, archive_count = _collect_mapsets(
            paths, Path(staging_name), limits, skipped, cancel, progress, selected)
        units = _filter_selected(units, selected, skipped, cancel)
        units = _prepare_units(units, skipped, cancel)
        total = len(units)
        for index, (folder, usable) in enumerate(units, 1):
            _check_cancel(cancel)
            if usable:
                allocated = None
                for path, _, _, _ in usable:
                    _check_cancel(cancel)
                    checksum = hashlib.md5(path.read_bytes()).hexdigest()
                    if selected is not None and checksum in seen_checksums:
                        skipped.append(ImportSkipped(str(path), "already present in dataset"))
                        continue
                    if _map_timestamp(path, None) is None:
                        skipped.append(ImportSkipped(str(path), "invalid file timestamp"))
                        continue
                    if allocated is None:
                        allocated = _allocate_set(folder, usable, set_ids, names, identities, cancel)
                    out_name, _ = allocated
                    key = (out_name.casefold(), path.name.casefold())
                    if key not in seen:
                        seen.add(key)
                        if selected is not None:
                            seen_checksums.add(checksum)
                        imported_sets.add(out_name)
                        beatmaps += 1
                    else:
                        skipped.append(ImportSkipped(str(path), "already present in dataset"))
            _emit(progress, "inspecting", index, total)
    return ImportPreview(mapsets=len(imported_sets), beatmaps=beatmaps, archives=archive_count,
                         skipped=tuple(skipped))


def import_dataset(sources, output, *, status: str = "ranked", user_id: int = -1,
                   year: Optional[int] = None, id_start: int = DEFAULT_ID_START,
                   api_metadata: Optional[dict] = None,
                   status_metadata: Optional[dict] = None,
                   apply_metadata_to_all_statuses: bool = False,
                   selected_checksums: Optional[Iterable[str]] = None,
                   metadata_overrides: Optional[dict] = None,
                   tags_metadata: Optional[dict] = None,
                   archive_limits: Optional[ArchiveLimits] = None,
                   cancel: Optional[CancelCallback] = None,
                   progress: Optional[ProgressCallback] = None) -> ImportSummary:
    """Import sources into (or append them to) the MMRS dataset at ``output``.

    Sources are Stable-style ``Songs`` folders, prepared map folders, and/or
    ``.osz`` archives. Native lazer database roots fail closed until a safe
    concurrent Realm reader passes the no-mutation safety proof. Existing
    prepared MMRS datasets
    can be appended to, including legacy indexed metadata. Existing rows are
    preserved and duplicate map filenames within matching sets are skipped.
    Cancellation or publication failure rolls back new files and leaves the
    existing metadata untouched. Metadata replacement is the commit point.
    A single-writer lock rejects a second concurrent import into the same
    output with a useful error. Use a separate output directory outside all
    source directory trees.

    Selection and enrichment:

    - ``selected_checksums``: iterable of beatmap MD5 hex strings naming the
      only difficulties to import (other difficulties of the same mapsets are
      excluded). Selection is explicit: empty is rejected, unmatched checksums
      are reported in ``skipped``, and ``None`` imports every difficulty.
    - ``metadata_overrides``: ``{md5: {"TopTagIds": [...], "TopTagCounts": [...],
      "UserTagOverrides": [...] | None}}`` local per-difficulty patches applied
      to new and existing rows; they win over ``api_metadata`` enrichment.
    - ``tags_metadata``: the ``{"tag_types": [...], "tags": [...]}`` payload of
      ``GET /api/v2/tags``, published verbatim as ``output/tags.json`` in the
      same rollback-protected commit as ``metadata.parquet``.
    - ``api_metadata``: online beatmap id keyed payloads refreshing metadata on
      new and existing rows, never replacing the local file ``Checksum``.
    - ``status_metadata``: local MD5 keyed fetched difficulty/parent status
      fields. Status, mapper, and Year overrides target Pending, Graveyard,
      and WIP by default; ``apply_metadata_to_all_statuses=True`` lifts that
      restriction without changing selection. Numeric status code ``0`` is
      valid Pending, and unknown fetched values fall through to saved metadata
      before the final Graveyard fallback.
    """
    status = _validate_status(status)
    status_code = STATUS_CODES[status]
    user_id = _validate_user_id(user_id)
    year = _validate_year(year)
    id_start = _validate_id_start(id_start)
    selected = _validate_selected_checksums(selected_checksums)
    overrides = _validate_metadata_overrides(metadata_overrides)
    status_records = _validate_status_metadata(status_metadata)
    apply_metadata_to_all_statuses = _validate_bool(
        apply_metadata_to_all_statuses, "apply_metadata_to_all_statuses")
    tags = _validate_tags_metadata(tags_metadata)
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
            tempfile.TemporaryDirectory(prefix=".mmrs-import-",
                                        dir=output if output.exists() else output.parent) as staging_name:
        staging = Path(staging_name)
        units, _ = _collect_mapsets(
            paths, staging / "sources", limits, skipped, cancel, progress, selected)
        out_data = output / "data"
        staged_data = staging / "data"
        staged_data.mkdir(parents=True, exist_ok=True)
        meta_path = output / "metadata.parquet"
        existing = _read_metadata(meta_path) if meta_path.exists() else None
        done, folder_to_set, used_set_ids, used_map_ids = _seed_existing(existing)
        done = {(folder.casefold(), name.casefold()) for folder, name in done}
        # Row checksums already persisted by earlier imports. A re-selected
        # subset of a mixed-audio mapset can rename the audio-split output
        # folder, so the (folder, filename) key alone would re-import the same
        # difficulty as a duplicate row under a new set id; the exact .osu
        # bytes identify a difficulty across runs.
        existing_checksums = set()
        existing_by_checksum = {}
        if existing is not None and "Checksum" in existing.columns:
            for index, value in existing["Checksum"].items():
                digest = _lowercase_checksum(value)
                if digest:
                    existing_checksums.add(digest)
                    existing_by_checksum.setdefault(digest, existing.loc[index])
        identities = _existing_identities(existing, out_data, cancel)
        set_ids = IdAllocator(id_start, used_set_ids)
        map_ids = IdAllocator(id_start, used_map_ids)

        rows: list[dict] = []
        api_updates = {}
        status_updates = {}
        added_sets = set()
        # Newly created sets only: ids of sets appended to are already in the
        # existing metadata (new ids never collide with allocated ones).
        existing_sets = set() if existing is None else set(existing["BeatmapSetId"])
        units = _filter_selected(units, selected, skipped, cancel)
        units = _prepare_units(units, skipped, cancel)
        seen_checksums = set(existing_checksums)
        total_units = len(units)
        eligible_statuses = {"pending", "graveyard", "wip"}
        for index, (folder, usable) in enumerate(units, 1):
            _check_cancel(cancel)
            _emit(progress, "importing", index, total_units)
            allocated = None
            for osu_path, parsed, audio, stats in usable:
                _check_cancel(cancel)
                real_map = _safe_id(parsed["metadata"].get("BeatmapID"))
                remote = (api_metadata or {}).get(real_map, (api_metadata or {}).get(str(real_map)))
                if remote is not None and real_map > 0:
                    api_updates[real_map] = _api_metadata_patch(remote)
                checksum = hashlib.md5(osu_path.read_bytes()).hexdigest()
                saved_row = existing_by_checksum.get(checksum)
                if saved_row is None and checksum in seen_checksums:
                    skipped.append(ImportSkipped(str(osu_path), "already present in dataset"))
                    continue
                status_record = None if status_records is None else status_records.get(checksum)
                fetched_difficulty = fetched_set = None
                if status_record is not None:
                    fetched_difficulty = _status_from_fields(status_record)
                    fetched_set = _status_from_fields(
                        status_record, "beatmapset_status", "beatmapset_ranked")
                elif remote is not None:
                    fetched_difficulty, fetched_set = _api_status_sources(remote)
                saved_difficulty, saved_set = _saved_status_sources(saved_row)
                effective, resolved_difficulty, resolved_set = _resolve_statuses(
                    fetched_difficulty, fetched_set, saved_difficulty, saved_set)
                manual_allowed = apply_metadata_to_all_statuses or effective in eligible_statuses

                if saved_row is not None:
                    # Duplicate source maps are still eligible for a selected,
                    # checksum-scoped refresh. No source row outside this loop
                    # can be touched, even if it shares an online BeatmapID.
                    refresh = _status_pair_patch(resolved_difficulty, resolved_set)
                    if manual_allowed:
                        refresh.update(_manual_metadata_patch(
                            status, status_code, user_id,
                            _map_timestamp(osu_path, year) if year is not None else None))
                    # Reapply checksum-scoped values after broad online-ID
                    # updates when they changed or would otherwise be replaced.
                    # This keeps unchanged offline refreshes from republishing
                    # metadata while preserving precedence over legacy API data.
                    changed = _changed_patch(saved_row, refresh)
                    api_patch = api_updates.get(real_map) if _safe_id(saved_row.get("Id")) == real_map else None
                    if api_patch:
                        protected = {"Status", "Ranked", "BeatmapSetStatus", "BeatmapSetRanked"}
                        if manual_allowed:
                            protected.update(("UserId", "BeatmapSetUserId"))
                            if year is not None:
                                protected.update(_DATE_COLUMNS)
                        for column in protected.intersection(api_patch).intersection(refresh):
                            changed[column] = refresh[column]
                    if changed:
                        status_updates[checksum] = changed

                    skipped.append(ImportSkipped(str(osu_path), "already present in dataset"))
                    continue

                # Protected new rows are built from offline defaults first;
                # manual mapper/year values are applied only after eligibility
                # has been determined from fetched status (never requested
                # status). A blank year deliberately preserves local mtime.
                local_stamp = _map_timestamp(osu_path, None)
                if local_stamp is None:
                    skipped.append(ImportSkipped(str(osu_path), "invalid file timestamp"))
                    continue
                final_difficulty = status if manual_allowed else resolved_difficulty
                final_set = status if manual_allowed else resolved_set
                final_user_id = user_id if manual_allowed else -1
                final_stamp = (_map_timestamp(osu_path, year)
                               if manual_allowed and year is not None else local_stamp)
                if final_stamp is None:
                    final_stamp = local_stamp
                if allocated is None:
                    allocated = _allocate_set(folder, usable, set_ids, folder_to_set, identities, cancel)
                out_name, set_id = allocated
                key = (out_name.casefold(), osu_path.name.casefold())
                if key in done:
                    skipped.append(ImportSkipped(str(osu_path), "already present in dataset"))
                    continue
                beatmap_id = map_ids.take(real_map)
                row = _beatmap_row(
                    osu_path, parsed, audio, stats, set_id=set_id,
                    beatmap_id=beatmap_id, status=final_difficulty,
                    status_code=STATUS_CODES[final_difficulty], user_id=final_user_id,
                    stamp=final_stamp, api_metadata=remote)
                # API enrichment may carry a status of its own. The dedicated
                # status transport and manual gate are authoritative here.
                row.update(_status_pair_patch(final_difficulty, final_set))
                if manual_allowed:
                    row.update(_manual_metadata_patch(
                        status, status_code, user_id,
                        final_stamp if year is not None else None))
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
                if selected is not None:
                    seen_checksums.add(checksum)
                if set_id not in existing_sets:  # appended difficulties don't count
                    added_sets.add(set_id)
        _check_cancel(cancel)
        # A tags.json publication is only meaningful inside a dataset that has
        # (or just received) metadata.parquet: with nothing imported and no
        # existing metadata (e.g. every selected checksum unmatched), committing
        # would publish a tags-only dataset the trainer cannot load.
        if rows or (existing is not None and
                    (api_updates or overrides or status_updates or tags is not None)):
            _commit_dataset(output, staged_data, existing, rows, cancel,
                            updates=api_updates, overrides=overrides,
                            status_updates=status_updates, tags_metadata=tags)

    total_maps = (0 if existing is None else len(existing)) + len(rows)
    total_mapsets = len(existing_sets | added_sets)
    return ImportSummary(output=output, metadata_path=meta_path, maps_added=len(rows),
                         mapsets_added=len(added_sets), total_maps=total_maps,
                         total_mapsets=total_mapsets, skipped=tuple(skipped))
