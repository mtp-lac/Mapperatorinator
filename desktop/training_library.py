"""Read-only catalog search and collection resolution for the local osu!Stable library.

Scans a Stable ``Songs`` folder (or any folder tree of mapsets) into
:class:`LocalBeatmap` records (one per difficulty), parses each ``.osu`` with
``make_mmrs_dataset.parse_osu`` so the catalog agrees with the MMRS importer,
and resolves Stable ``collection.db`` files against the scanned catalog using
the installed `slider <https://pypi.org/project/slider/>`_ ``CollectionDB``
(imported lazily; the database is opened read-only).

Client files are never modified. Stable scanning and collection reading only
open files. Native lazer catalog browsing is disabled until a safe concurrent
Realm reader passes the no-mutation safety proof. MD5s hash raw ``.osu`` bytes
for Stable collection membership and ``Checksum`` compatibility.

The module is deliberately free of PyQt and model imports so it can run in the
desktop UI process, CLI tools, and tests alike. All public APIs accept either
:class:`LocalBeatmap` instances or plain dicts with the same field names
(``LocalBeatmap.to_dict`` / ``LocalBeatmap.from_dict`` round-trip), and they
never mutate the maps they are given.

osu!lazer
---------
Native lazer catalog scans fail closed until a safe concurrent Realm reader
passes the no-mutation safety proof. Use an exported ``.osz`` archive or a
Stable/prepared map folder in the meantime.

Typical use::

    maps = scan_stable_library("D:/osu!/Songs")
    hits = search_maps(maps, "artist", filters={"mode": 3, "min_bpm": 180})
    collections = load_stable_collections("D:/osu!/Songs", maps)
    favourite = select_collection(collections, "Favourites")
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable, Optional
from uuid import UUID

from make_mmrs_dataset import MODE_NAMES, first_bpm, fnum, object_stats, parse_osu, validate_osu_measurements

__all__ = [
    "BeatmapProvenance",
    "CatalogCache",
    "CollectionReadError",
    "LazerMapsetFile",
    "LazerMapsetManifest",
    "LazerMapsetMatch",
    "LibraryError",
    "LocalBeatmap",
    "LocalCollection",
    "ScanCancelled",
    "ScanSkipped",
    "beatmap_md5",
    "beatmap_bpm",
    "beatmap_object_count",
    "load_stable_collections",
    "match_lazer_manifest",
    "mapset_identity",
    "parse_lazer_manifest",
    "LibraryCatalog",
    "scan_library",
    "scan_lazer_library",
    "scan_stable_library",
    "search_maps",
    "select_collection",
]

COLLECTION_DB_NAME = "collection.db"
_UNSET_TOTAL_OBJECTS = object()


class LibraryError(RuntimeError):
    """User-facing library failure (missing root, unreadable collection.db, ...)."""


class ScanCancelled(LibraryError):
    """Raised when the optional cancellation predicate fired during a scan."""


class CollectionReadError(LibraryError):
    """collection.db could not be read (missing slider, missing or corrupt file)."""


@dataclass(frozen=True)
class ScanSkipped:
    """A ``.osu`` file that was not cataloged, with a human-readable reason."""

    path: str
    reason: str


@dataclass(frozen=True)
class BeatmapProvenance:
    """One source location for identical beatmap bytes, separate from online IDs."""

    source_type: str = ""
    source_root: str = ""
    set_guid: str = ""
    beatmap_guid: str = ""
    sha256: str = ""
    path: str = ""
    folder: str = ""
    file: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "BeatmapProvenance":
        if not isinstance(data, dict):
            raise ValueError("BeatmapProvenance.from_dict expects a dict")
        values = {name: str(data.get(name) or "") for name in cls.__dataclass_fields__}
        values["set_guid"] = _canonical_guid(values["set_guid"])
        values["beatmap_guid"] = _canonical_guid(values["beatmap_guid"])
        values["sha256"] = values["sha256"].strip().lower()
        return cls(**values)


@dataclass(frozen=True)
class LocalBeatmap:
    """One local difficulty; unavailable stored measurements remain None.

    ``source`` is the song's descriptive source, not the client kind. The
    defaulted provenance fields preserve legacy file-based constructors.
    An omitted total is derived from a complete breakdown; explicit None
    remains unknown.
    """

    path: str                     # absolute path of the .osu file
    folder: str                   # absolute path of the mapset folder
    file: str                     # file name of the .osu file
    md5: str                      # MD5 of the raw .osu bytes (osu! beatmap checksum)
    set_id: int                   # BeatmapSetID from metadata, -1 when absent/invalid
    map_id: int                   # BeatmapID from metadata, -1 when absent/invalid
    title: str
    title_unicode: str
    artist: str
    artist_unicode: str
    creator: str
    version: str                  # difficulty name
    source: str
    tags: tuple[str, ...]         # mapper tags split on whitespace
    mode: Optional[int]           # built-in ruleset ID; eligibility checked by scanner
    mode_name: str
    audio: str                    # AudioFilename as referenced by the beatmap
    bpm: Optional[float]          # first BPM for files; stored most-common BPM for Realm
    hp: Optional[float]
    cs: Optional[float]
    od: Optional[float]
    ar: Optional[float]
    circles: Optional[int]
    sliders: Optional[int]        # sliders plus mania hold notes, as in object_stats
    spinners: Optional[int]
    first_object_ms: Optional[int]
    last_object_ms: Optional[int]
    hit_length: Optional[float]   # seconds; stored playable length for Realm
    preview_time: Optional[int]   # -1 when not set in Stable
    total_objects: Optional[int] = field(default=_UNSET_TOTAL_OBJECTS)
    source_type: str = ""
    source_root: str = ""         # canonical client root, not a physical blob folder
    set_guid: str = ""
    beatmap_guid: str = ""
    sha256: str = ""              # Realm blob hash, distinct from the selection MD5
    alternate_provenance: tuple[BeatmapProvenance, ...] = ()

    def __post_init__(self):
        for name in ("bpm", "hp", "cs", "od", "ar", "hit_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or (isinstance(value, (int, float)) and not math.isfinite(value)):
                object.__setattr__(self, name, None)
        for name in ("circles", "sliders", "spinners", "first_object_ms", "last_object_ms", "preview_time"):
            value = getattr(self, name)
            if isinstance(value, bool):
                object.__setattr__(self, name, None)
            elif isinstance(value, float):
                object.__setattr__(self, name, int(value) if math.isfinite(value) and value.is_integer() else None)
        if self.total_objects is _UNSET_TOTAL_OBJECTS:
            total = beatmap_object_count({
                "circles": self.circles, "sliders": self.sliders, "spinners": self.spinners,
            })
            object.__setattr__(self, "total_objects", total)
        elif isinstance(self.total_objects, bool):
            object.__setattr__(self, "total_objects", None)
        elif isinstance(self.total_objects, float):
            object.__setattr__(
                self, "total_objects",
                int(self.total_objects) if math.isfinite(self.total_objects) and self.total_objects.is_integer() else None,
            )

    @property
    def objects(self) -> Optional[int]:
        return beatmap_object_count(self)

    def to_dict(self) -> dict:
        """Return a plain JSON-friendly dict (tags become a list)."""
        result = asdict(self)
        result["tags"] = list(self.tags)
        result["alternate_provenance"] = [asdict(entry) for entry in self.alternate_provenance]
        return result

    @classmethod
    def from_dict(cls, data: dict) -> "LocalBeatmap":
        """Build a record from a dict produced by :meth:`to_dict` (lenient)."""
        if not isinstance(data, dict):
            raise ValueError("LocalBeatmap.from_dict expects a dict")
        tags = data.get("tags") or ()
        if isinstance(tags, str):
            tags = tags.split()
        provenance = BeatmapProvenance.from_dict(data)
        stored = provenance.source_type == "lazer"
        mode = _safe_int(data.get("mode", None if stored else 0), None)
        od = _safe_float(data.get("od", None if stored else 5.0), None)
        alternates = tuple(entry if isinstance(entry, BeatmapProvenance)
                           else BeatmapProvenance.from_dict(entry)
                           for entry in (data.get("alternate_provenance") or ()))
        return cls(
            path=str(data.get("path") or ""),
            folder=str(data.get("folder") or ""),
            file=str(data.get("file") or ""),
            md5=str(data.get("md5") or "").strip().lower(),
            set_id=_safe_int(data.get("set_id"), -1),
            map_id=_safe_int(data.get("map_id"), -1),
            title=str(data.get("title") or ""),
            title_unicode=str(data.get("title_unicode") or ""),
            artist=str(data.get("artist") or ""),
            artist_unicode=str(data.get("artist_unicode") or ""),
            creator=str(data.get("creator") or ""),
            version=str(data.get("version") or ""),
            source=str(data.get("source") or ""),
            tags=tuple(str(tag) for tag in tags),
            mode=mode,
            mode_name=str(data.get("mode_name") or MODE_NAMES.get(mode, "unknown")),
            audio=str(data.get("audio") or ""),
            bpm=_safe_float(data.get("bpm", None if stored else 0.0), None),
            hp=_safe_float(data.get("hp", None if stored else 5.0), None),
            cs=_safe_float(data.get("cs", None if stored else 5.0), None),
            od=od,
            ar=_safe_float(data.get("ar", None if stored else od), None),
            circles=_object_count(data.get("circles")),
            sliders=_object_count(data.get("sliders")),
            spinners=_object_count(data.get("spinners")),
            first_object_ms=_safe_int(data.get("first_object_ms", None if stored else 0), None),
            last_object_ms=_safe_int(data.get("last_object_ms", None if stored else 0), None),
            hit_length=_safe_float(data.get("hit_length", None if stored else 0), None),
            preview_time=_safe_int(data.get("preview_time", None if stored else -1), None),
            total_objects=beatmap_object_count(data),
            source_type=provenance.source_type,
            source_root=provenance.source_root,
            set_guid=provenance.set_guid,
            beatmap_guid=provenance.beatmap_guid,
            sha256=provenance.sha256,
            alternate_provenance=alternates,
        )


@dataclass(frozen=True)
class LocalCollection:
    """A Stable collection with its hashes resolved against a scanned catalog.

    ``maps`` holds the catalog entries (``LocalBeatmap`` or dicts, as passed in)
    whose MD5 matched one of the collection's hashes; ``missing_hashes`` are
    hashes with no entry in the catalog (unimported or deleted maps).
    """

    name: str
    hashes: tuple[str, ...]
    maps: tuple
    missing_hashes: tuple[str, ...]

    def to_dict(self) -> dict:
        """Return a plain dict, converting catalog entries to dicts as well."""
        return {
            "name": self.name,
            "hashes": list(self.hashes),
            "maps": [_item_to_dict(map_) for map_ in self.maps],
            "missing_hashes": list(self.missing_hashes),
        }


@dataclass(frozen=True)
class LazerMapsetFile:
    """One file of a lazer mapset manifest (SHA-256 content-addressed store)."""

    name: str
    sha256: str


@dataclass(frozen=True)
class LazerMapsetManifest:
    """One BeatmapSet from the existing lazer Realm reader bridge.

    Mirrors the JSON the bridge in :mod:`desktop.training_datasets` emits:
    ``{"id": <Realm GUID>, "online_id": <BeatmapSetID or -1>, "files": [{"name", "hash"}]}``.
    """

    identifier: str
    online_id: int
    files: tuple[LazerMapsetFile, ...]


@dataclass(frozen=True)
class LazerMapsetMatch:
    """Result of resolving one lazer manifest against a scanned catalog."""

    manifest: LazerMapsetManifest
    maps: tuple                   # matched LocalBeatmap/dict entries
    missing_files: tuple[str, ...]  # manifest .osu names with no matched map


# --------------------------------------------------------------------- helpers
def _canonical_guid(value) -> str:
    text = str(value or "").strip()
    try:
        return str(UUID(text))
    except ValueError:
        return text.casefold()


def _valid_guid(value) -> str:
    """Return a canonical UUID only; malformed identifiers cannot group maps."""
    text = str(value or "").strip()
    try:
        return str(UUID(text))
    except ValueError:
        return ""


def _safe_int(value, default) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _safe_float(value, default) -> float:
    try:
        result = float(str(value).strip())
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _safe_id(value) -> int:
    """Parse a BeatmapID/BeatmapSetID field, returning -1 when absent or invalid."""
    return _safe_int(value, -1)


def _safe_mode(value) -> int:
    return _safe_int(value, 0)


def _field(item, name):
    """Read ``name`` from a LocalBeatmap or a plain dict; None when absent."""
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def _has_field(item, name) -> bool:
    """True when ``name`` is present, even with a None value."""
    if isinstance(item, dict):
        return name in item
    return hasattr(item, name)


def mapset_identity(item) -> tuple[str, ...]:
    """One grouping/counting identity, without touching client or blob files.

    Scanners supply canonical source roots. Realm GUIDs distinguish local sets
    sharing unknown online IDs; file sources group by their physical folder.
    Records without a usable set identity fall back to a per-map locator.
    """
    source_type = str(_field(item, "source_type") or "").casefold()
    folder = str(_field(item, "folder") or "")
    root = str(_field(item, "source_root") or folder)
    guid = _valid_guid(_field(item, "set_guid"))
    if source_type == "lazer":
        if guid:
            return ("lazer", root, guid)
        locator = (_field(item, "beatmap_guid") or _field(item, "path")
                   or _field(item, "md5") or _field(item, "file") or folder)
        return ("map", "lazer", root, str(locator or ""))
    if folder:
        return ("folder", folder)
    locator = (_field(item, "beatmap_guid") or _field(item, "path")
               or _field(item, "md5") or _field(item, "file") or _field(item, "set_id"))
    return ("map", source_type, root, str(locator or ""))


def beatmap_bpm(item) -> Optional[float]:
    """Finite nonnegative BPM, preserving an unavailable value as None."""
    bpm = _safe_float(_field(item, "bpm"), None)
    return bpm if bpm is not None and bpm >= 0 else None


def _object_count(value) -> Optional[int]:
    count = _safe_int(value, None)
    return count if count is not None and count >= 0 else None


def beatmap_object_count(item) -> Optional[int]:
    """Stored total, or a genuine complete legacy breakdown; otherwise unknown."""
    if _has_field(item, "total_objects"):
        # A stored total (including an explicit unknown) is authoritative.
        return _object_count(_field(item, "total_objects"))
    counts = [_object_count(_field(item, name)) for name in ("circles", "sliders", "spinners")]
    return sum(counts) if all(count is not None for count in counts) else None


def _item_to_dict(item):
    if isinstance(item, LocalBeatmap):
        return item.to_dict()
    if isinstance(item, dict):
        return dict(item)
    if hasattr(item, "to_dict"):
        return item.to_dict()
    return asdict(item)


def beatmap_md5(path) -> str:
    """MD5 of the raw ``.osu`` bytes — the osu! beatmap checksum used by collections."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _build_beatmap(path: Path, raw: bytes, parsed: dict, stats: tuple) -> LocalBeatmap:
    general, metadata, difficulty = parsed["general"], parsed["metadata"], parsed["difficulty"]
    mode = _safe_mode(general.get("Mode", "0"))
    circles, sliders, spinners, first_ms, last_ms = stats
    od = fnum(difficulty, "OverallDifficulty", 5.0)
    audio = str(general.get("AudioFilename", "")).strip().strip('"')
    return LocalBeatmap(
        path=str(path),
        folder=str(path.parent),
        file=path.name,
        md5=hashlib.md5(raw).hexdigest(),
        set_id=_safe_id(metadata.get("BeatmapSetID")),
        map_id=_safe_id(metadata.get("BeatmapID")),
        title=metadata.get("Title", ""),
        title_unicode=metadata.get("TitleUnicode", ""),
        artist=metadata.get("Artist", ""),
        artist_unicode=metadata.get("ArtistUnicode", ""),
        creator=metadata.get("Creator", ""),
        version=metadata.get("Version", ""),
        source=metadata.get("Source", ""),
        tags=tuple(metadata.get("Tags", "").split()),
        mode=mode,
        mode_name=MODE_NAMES.get(mode, "unknown"),
        audio=audio,
        bpm=first_bpm(parsed["timing"]),
        hp=fnum(difficulty, "HPDrainRate", 5.0),
        cs=fnum(difficulty, "CircleSize", 5.0),
        od=od,
        ar=fnum(difficulty, "ApproachRate", od),
        circles=circles,
        sliders=sliders,
        spinners=spinners,
        first_object_ms=first_ms,
        last_object_ms=last_ms,
        hit_length=int(round((last_ms - first_ms) / 1000)),
        preview_time=_safe_int(general.get("PreviewTime"), -1),
        total_objects=circles + sliders + spinners,
    )


# ------------------------------------------------------------------------ scan
def scan_stable_library(root, *, skipped: Optional[list] = None, cancel=None) -> list:
    """Scan ``root`` recursively into one :class:`LocalBeatmap` per difficulty.

    ``root`` is the Stable ``Songs`` folder (or any folder tree of mapsets, or
    a single mapset folder). Only files ending in ``.osu`` are read; audio,
    skins, and everything else are left untouched, and nothing is written.

    ``skipped``, when given a list, receives a :class:`ScanSkipped` entry for
    every unreadable or object-less ``.osu`` instead of aborting the scan —
    one bad map must not discard the rest of a library. ``cancel`` is an
    optional callable returning True to abort; it raises :class:`ScanCancelled`.
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        raise LibraryError(f"Stable library root is not a directory: {root}")
    maps = []
    source_root = str(root.resolve())
    for osu_path in sorted(root.rglob("*.osu")):
        if cancel is not None and cancel():
            raise ScanCancelled("Stable library scan cancelled.")
        try:
            raw = osu_path.read_bytes()
            parsed = parse_osu(osu_path)
            validate_osu_measurements(parsed)
            stats = object_stats(parsed["objects"])
        except (OSError, ValueError, OverflowError) as exc:
            if skipped is not None:
                skipped.append(ScanSkipped(str(osu_path), f"could not read beatmap: {exc}"))
            continue
        if stats[0] + stats[1] + stats[2] == 0:
            if skipped is not None:
                skipped.append(ScanSkipped(str(osu_path), "no hit objects"))
            continue
        maps.append(replace(_build_beatmap(osu_path, raw, parsed, stats),
                            source_type="stable", source_root=source_root))
    return maps


@dataclass(frozen=True)
class LibraryCatalog:
    maps: tuple[LocalBeatmap, ...]
    collections: tuple[LocalCollection, ...]
    skipped: tuple[ScanSkipped, ...]
    source_type: str = ""
    source_root: str = ""


def _resolve_collections(records, maps):
    by_md5 = {item.md5.casefold(): item for item in maps}
    collections = []
    for record in records:
        hashes = tuple(dict.fromkeys(str(value).lower() for value in record.get("hashes", [])))
        collections.append(LocalCollection(
            name=str(record.get("name", "")), hashes=hashes,
            maps=tuple(by_md5[value] for value in hashes if value in by_md5),
            missing_hashes=tuple(value for value in hashes if value not in by_md5),
        ))
    return collections


class CatalogCache:
    """Bounded application-lifetime in-memory cache of immutable scanned catalogs.

    Keyed by ``(source_type, canonical_root, protocol_version)`` and validated
    against a best-effort source fingerprint (for lazer: ``client.realm``
    device/inode, size, and nanosecond mtime). Explicit refreshes bypass ``get``
    and replace the entry only after full extraction succeeds.
    """

    def __init__(self, max_entries: int = 4):
        self._max_entries = max(1, int(max_entries))
        self._entries: dict[tuple[str, str, int], tuple[tuple, object]] = {}

    @staticmethod
    def _key(source_type: str, source_root: str, protocol_version: int = 1) -> tuple[str, str, int]:
        try:
            canonical = str(Path(source_root).expanduser().resolve())
        except (OSError, RuntimeError, ValueError):
            canonical = str(source_root).strip()
        return (str(source_type).casefold(), canonical.casefold(), int(protocol_version))

    def get(self, source_type: str, source_root: str, fingerprint: Optional[tuple], *,
            protocol_version: int = 1):
        if not fingerprint:
            return None
        key = self._key(source_type, source_root, protocol_version)
        entry = self._entries.get(key)
        if entry is None:
            return None
        stored_fp, value = entry
        if stored_fp != fingerprint:
            return None
        # Refresh LRU recency.
        self._entries.pop(key, None)
        self._entries[key] = (stored_fp, value)
        return value

    def put(self, source_type: str, source_root: str, fingerprint: Optional[tuple], value, *,
            protocol_version: int = 1) -> None:
        if not fingerprint:
            return
        key = self._key(source_type, source_root, protocol_version)
        self._entries.pop(key, None)
        self._entries[key] = (fingerprint, value)
        while len(self._entries) > self._max_entries:
            oldest = next(iter(self._entries))
            self._entries.pop(oldest, None)

    def clear(self) -> None:
        self._entries.clear()


def scan_lazer_library(root, *, cancel=None) -> LibraryCatalog:
    """Scan an offline osu!lazer client.realm snapshot without opening beatmap/audio blobs."""
    from desktop import lazer_reader

    root_path = Path(root).expanduser()
    if not root_path.is_dir():
        raise LibraryError(f"osu!lazer storage root is not a directory: {root_path}")
    resolved_root = root_path.resolve()
    if not (resolved_root / lazer_reader.LAZER_MARKER).is_file():
        raise LibraryError(f"No {lazer_reader.LAZER_MARKER} found at {resolved_root}")

    try:
        payload = lazer_reader.read_lazer_catalog(resolved_root, cancel=cancel)
    except lazer_reader.LazerReaderCancelled as exc:
        raise ScanCancelled(str(exc)) from exc
    except lazer_reader.LazerReaderError as exc:
        raise LibraryError(str(exc)) from exc

    raw_maps = payload.get("maps")
    if not isinstance(raw_maps, list):
        raise LibraryError("osu!lazer reader returned an invalid catalog payload (missing 'maps')")

    skipped = []
    for entry in payload.get("skipped") or ():
        if isinstance(entry, dict):
            skipped.append(ScanSkipped(str(entry.get("path") or ""), str(entry.get("reason") or "")))

    candidates = []
    for entry in raw_maps:
        if cancel is not None and cancel():
            raise ScanCancelled("osu!lazer catalog scan cancelled.")
        if not isinstance(entry, dict):
            continue
        md5 = str(entry.get("md5") or "").strip().lower()
        sha256 = str(entry.get("sha256") or "").strip().lower()
        logical_file = str(entry.get("file") or "").strip()
        mode = _safe_int(entry.get("mode"), None)
        if (
            not re.fullmatch(r"[0-9a-f]{32}", md5)
            or not re.fullmatch(r"[0-9a-f]{64}", sha256)
            or not logical_file
            or mode not in MODE_NAMES
        ):
            skipped.append(ScanSkipped(logical_file or md5 or "Beatmap", "malformed Realm beatmap record"))
            continue
        set_guid = _valid_guid(entry.get("set_guid"))
        beatmap_guid = _valid_guid(entry.get("beatmap_guid"))
        blob_path = str(resolved_root / "files" / sha256[0] / sha256[:2] / sha256)
        raw_tags = entry.get("tags") or ""
        tags = tuple(raw_tags.split()) if isinstance(raw_tags, str) else tuple(str(t) for t in raw_tags)
        raw_total = entry.get("total_objects")
        total_objects = _object_count(raw_total) if raw_total is not None else None
        if total_objects == 0:
            skipped.append(ScanSkipped(logical_file, "no hit objects"))
            continue
        record = LocalBeatmap(
            path=blob_path,
            folder=str(resolved_root),
            file=logical_file,
            md5=md5,
            set_id=_safe_id(entry.get("set_id")),
            map_id=_safe_id(entry.get("map_id")),
            title=str(entry.get("title") or ""),
            title_unicode=str(entry.get("title_unicode") or ""),
            artist=str(entry.get("artist") or ""),
            artist_unicode=str(entry.get("artist_unicode") or ""),
            creator=str(entry.get("creator") or ""),
            version=str(entry.get("version") or ""),
            source=str(entry.get("source") or ""),
            tags=tags,
            mode=mode,
            mode_name=MODE_NAMES[mode],
            audio=str(entry.get("audio") or ""),
            bpm=_safe_float(entry.get("bpm"), None),
            hp=_safe_float(entry.get("hp"), None),
            cs=_safe_float(entry.get("cs"), None),
            od=_safe_float(entry.get("od"), None),
            ar=_safe_float(entry.get("ar"), None),
            circles=None,
            sliders=None,
            spinners=None,
            first_object_ms=None,
            last_object_ms=None,
            hit_length=_safe_float(entry.get("hit_length"), None),
            preview_time=_safe_int(entry.get("preview_time"), None),
            total_objects=total_objects,
            source_type="lazer",
            source_root=str(resolved_root),
            set_guid=set_guid,
            beatmap_guid=beatmap_guid,
            sha256=sha256,
        )
        candidates.append(record)

    candidates.sort(key=lambda item: (item.set_guid, item.beatmap_guid, item.file.casefold()))
    deduped: list[LocalBeatmap] = []
    by_md5: dict[str, int] = {}
    alternates: dict[str, list[BeatmapProvenance]] = {}
    for record in candidates:
        if record.md5 not in by_md5:
            by_md5[record.md5] = len(deduped)
            deduped.append(record)
        else:
            alternates.setdefault(record.md5, []).append(BeatmapProvenance(
                source_type="lazer",
                source_root=record.source_root,
                set_guid=record.set_guid,
                beatmap_guid=record.beatmap_guid,
                sha256=record.sha256,
                path=record.path,
                folder=record.folder,
                file=record.file,
            ))
    for md5, prov_list in alternates.items():
        idx = by_md5[md5]
        deduped[idx] = replace(deduped[idx], alternate_provenance=tuple(prov_list))

    collections = _resolve_collections(payload.get("collections") or (), deduped)
    return LibraryCatalog(
        tuple(deduped),
        tuple(collections),
        tuple(skipped),
        source_type="lazer",
        source_root=str(resolved_root),
    )


def scan_library(root, source_type="stable", *, cancel=None) -> LibraryCatalog:
    """Scan one local client library; API enrichment is an explicit later action."""
    if source_type == "lazer":
        return scan_lazer_library(root, cancel=cancel)
    if source_type not in {"stable", "map_folder"}:
        raise LibraryError("Choose a Stable, lazer, or prepared map folder to select difficulties")
    root = Path(root).expanduser().resolve()
    songs = root / "Songs" if source_type == "stable" and (root / "Songs").is_dir() else root
    skipped = []
    maps = [replace(item, source_type=source_type, source_root=str(root))
            for item in scan_stable_library(songs, skipped=skipped, cancel=cancel)]
    collections = []
    if source_type == "stable":
        database = next((path for path in (root / COLLECTION_DB_NAME, songs.parent / COLLECTION_DB_NAME)
                         if path.is_file()), None)
        if database is not None:
            try:
                collections = load_stable_collections(database, maps)
            except CollectionReadError as exc:
                skipped.append(ScanSkipped(str(database), str(exc)))
    return LibraryCatalog(tuple(maps), tuple(collections), tuple(skipped),
                          source_type=source_type, source_root=str(root))


# ---------------------------------------------------------------------- search
# Fields a bare query token may match. Numeric identity fields (set_id, map_id,
# mode) require the token to equal their string form; everything else matches
# by case-insensitive substring.
SEARCH_FIELDS = (
    "title", "title_unicode", "artist", "artist_unicode", "creator", "version",
    "source", "tags", "mode_name", "mode", "set_id", "map_id", "md5", "file", "folder",
)
_EXACT_FIELDS = frozenset({"mode", "set_id", "map_id"})

_FILTER_KEYS = frozenset({
    "mode", "creator", "artist", "set_id", "map_id", "md5",
    "min_bpm", "max_bpm", "min_objects", "max_objects", "limit",
})
_TOKEN_RE = re.compile(r'"([^"]*)"|(\S+)')


def _query_tokens(query) -> tuple[str, ...]:
    if query is None:
        return ()
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    tokens = [quoted if quoted else bare for quoted, bare in _TOKEN_RE.findall(query)]
    return tuple(token for token in (t.strip() for t in tokens) if token)


def _token_matches(item, token: str) -> bool:
    needle = token.casefold()
    for name in SEARCH_FIELDS:
        value = _field(item, name)
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            values = [str(part) for part in value]
        else:
            values = [str(value)]
        for text in values:
            if name in _EXACT_FIELDS:
                if text.strip() == token:
                    return True
            elif needle in text.casefold():
                return True
    return False


def _as_list(value) -> list:
    if isinstance(value, (list, tuple, set, frozenset)):
        return list(value)
    return [value]


def _mode_filter(value) -> frozenset:
    modes = set()
    for entry in _as_list(value):
        if isinstance(entry, bool):
            raise ValueError("mode filter must be a ruleset int or name")
        if isinstance(entry, int):
            number = entry
        elif isinstance(entry, str):
            name = entry.strip().casefold()
            number = next((m for m, n in MODE_NAMES.items() if n == name), None)
            if number is None:
                number = _safe_int(name, -1)
        else:
            raise ValueError("mode filter must be a ruleset int or name")
        if number not in MODE_NAMES:
            raise ValueError(f"mode filter must be one of: 0-3 or {', '.join(sorted(MODE_NAMES.values()))}")
        modes.add(number)
    if not modes:
        raise ValueError("mode filter must name at least one ruleset")
    return frozenset(modes)


def _id_filter(value, key) -> frozenset:
    ids = set()
    for entry in _as_list(value):
        if isinstance(entry, bool) or not isinstance(entry, (int, str)):
            raise ValueError(f"{key} filter must be an integer id or a list of them")
        number = _safe_int(entry.strip() if isinstance(entry, str) else entry, None)
        if number is None or number < 0:
            raise ValueError(f"{key} filter contains an invalid id: {entry!r}")
        ids.add(number)
    if not ids:
        raise ValueError(f"{key} filter must name at least one id")
    return frozenset(ids)


def _md5_filter(value) -> frozenset:
    hashes = set()
    for entry in _as_list(value):
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("md5 filter must be a hash string or a list of them")
        hashes.add(entry.strip().casefold())
    if not hashes:
        raise ValueError("md5 filter must name at least one hash")
    return frozenset(hashes)


def _text_filter(value, key) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} filter must be a nonempty string")
    return value.strip().casefold()


def _number_filter(value, key) -> float:
    number = _safe_float(value, None)
    if number is None:
        raise ValueError(f"{key} filter must be a number")
    return number


def _limit_filter(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("limit filter must be a positive integer")
    return value


def _build_filter(key, value):
    if key == "mode":
        modes = _mode_filter(value)
        return lambda item: _safe_int(_field(item, "mode"), -1) in modes
    if key == "creator":
        needle = _text_filter(value, key)
        return lambda item: needle in str(_field(item, "creator") or "").casefold()
    if key == "artist":
        needle = _text_filter(value, key)
        return lambda item: (needle in str(_field(item, "artist") or "").casefold()
                             or needle in str(_field(item, "artist_unicode") or "").casefold())
    if key == "set_id":
        ids = _id_filter(value, key)
        return lambda item: _safe_int(_field(item, "set_id"), -1) in ids
    if key == "map_id":
        ids = _id_filter(value, key)
        return lambda item: _safe_int(_field(item, "map_id"), -1) in ids
    if key == "md5":
        hashes = _md5_filter(value)
        return lambda item: str(_field(item, "md5") or "").casefold() in hashes
    if key in {"min_bpm", "max_bpm", "min_objects", "max_objects"}:
        bound = _number_filter(value, key)
        measurement = beatmap_bpm if key.endswith("bpm") else beatmap_object_count

        def matches(item):
            number = measurement(item)
            if number is None:
                return False
            return number >= bound if key.startswith("min_") else number <= bound

        return matches
    raise ValueError(f"Unknown search filter: {key!r}")


def search_maps(maps: Iterable, query: str = "", filters: Optional[dict] = None) -> list:
    """Filter a catalog of :class:`LocalBeatmap` or plain dicts.

    ``query`` is free text; whitespace-separated tokens must all match (AND).
    Quoted phrases like ``"Song A"`` are kept whole. Tokens match title,
    title_unicode, artist, artist_unicode, creator, version, source, tags,
    mode name, online IDs, md5, and the mapset/file names, case-insensitively;
    tokens that are exactly a mode/online-id value match those fields exactly.

    ``filters`` accepts: ``mode`` (int, ruleset name, or a list of them),
    ``creator``, ``artist`` (case-insensitive substrings), ``set_id``,
    ``map_id`` (int or list), ``md5`` (str or list), ``min_bpm``/``max_bpm``,
    ``min_objects``/``max_objects``, and ``limit`` (applied last). Unknown
    filters raise ``ValueError``. Returns a new list; inputs are not mutated.
    """
    maps = list(maps)
    filters = dict(filters or {})
    unknown = set(filters) - _FILTER_KEYS
    if unknown:
        raise ValueError(f"Unknown search filter(s): {', '.join(sorted(str(key) for key in unknown))}")
    limit = filters.pop("limit", None)
    if limit is not None:
        limit = _limit_filter(limit)
    predicates = [_build_filter(key, value) for key, value in filters.items()]
    tokens = _query_tokens(query)
    result = []
    for item in maps:
        if all(predicate(item) for predicate in predicates) \
                and all(_token_matches(item, token) for token in tokens):
            result.append(item)
            if limit is not None and len(result) >= limit:
                break
    return result


# ------------------------------------------------------------------ collections
def _load_collection_db():
    """Import slider's CollectionDB lazily; slider is an optional dependency."""
    try:
        from slider.collection import CollectionDB
    except ImportError as exc:
        raise CollectionReadError(
            "The 'slider' package is required to read collection.db but is not "
            "installed; install it with: pip install slider"
        ) from exc
    return CollectionDB


def _collection_db_path(root) -> Path:
    path = Path(root).expanduser()
    if path.is_file():
        return path
    return path / COLLECTION_DB_NAME


def load_stable_collections(root, maps: Iterable) -> list:
    """Read Stable ``collection.db`` under ``root`` and resolve it against ``maps``.

    ``root`` may be the Stable root (containing ``collection.db``) or the
    ``collection.db`` file itself. The database is opened read-only through the
    installed slider ``CollectionDB`` (imported lazily); a missing slider, a
    missing database, or a corrupt database raises :class:`CollectionReadError`
    with guidance rather than a traceback from deep inside the parser.

    ``maps`` is a catalog from :func:`scan_stable_library` (LocalBeatmap or
    dict entries with an ``md5`` field). Returns a list of
    :class:`LocalCollection` in database order; hashes with no matching map
    are listed in ``missing_hashes``. Inputs are not mutated.
    """
    db_path = _collection_db_path(root)
    if not db_path.is_file():
        raise CollectionReadError(
            f"No collection.db found at {db_path}; point at the Stable root "
            "folder (or pass the collection.db file directly)")
    CollectionDB = _load_collection_db()
    try:
        database = CollectionDB.from_path(str(db_path))
    except CollectionReadError:
        raise
    except Exception as exc:
        raise CollectionReadError(f"Could not parse collection.db at {db_path}: {exc}") from exc
    by_md5: dict[str, list] = {}
    for item in maps:
        md5 = str(_field(item, "md5") or "").strip().casefold()
        if md5:
            by_md5.setdefault(md5, []).append(item)
    collections = []
    for collection in database.collections:
        hashes = tuple(str(hash_) for hash_ in collection.md5_hashes)
        resolved, missing = [], []
        for hash_ in hashes:
            found = by_md5.get(hash_.casefold())
            if found:
                resolved.extend(found)
            else:
                missing.append(hash_)
        collections.append(LocalCollection(
            name=str(collection.name),
            hashes=hashes,
            maps=tuple(resolved),
            missing_hashes=tuple(missing),
        ))
    return collections


def select_collection(collections: Iterable, name=None, *, index=None):
    """Pick one collection from :func:`load_stable_collections` output.

    Select by ``name`` (case-insensitive, first match wins) or by ``index``
    (negative indexes follow list semantics). Exactly one selector must be
    given; unknown names and out-of-range indexes raise ``ValueError`` with
    the available names.
    """
    collections = list(collections)
    if (name is None) == (index is None):
        raise ValueError("select_collection requires exactly one of name or index")
    if index is not None:
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError("index must be an integer")
        if not -len(collections) <= index < len(collections):
            raise ValueError(f"collection index {index} out of range ({len(collections)} collections)")
        return collections[index]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a nonempty string")
    wanted = name.strip().casefold()
    for collection in collections:
        if str(_field(collection, "name") or "").strip().casefold() == wanted:
            return collection
    available = ", ".join(repr(str(_field(collection, "name") or "")) for collection in collections)
    raise ValueError(f"No collection named {name!r}; available collections: {available or 'none'}")


# ---------------------------------------------------------------- lazer adapter
def _manifest_file_from_dict(data) -> LazerMapsetFile:
    if not isinstance(data, dict):
        raise LibraryError("lazer manifest file entries must be objects with name/hash")
    name = data.get("name")
    hash_ = data.get("hash")
    if not isinstance(name, str) or not isinstance(hash_, str) or not hash_:
        raise LibraryError("lazer manifest file entries must contain name and hash strings")
    return LazerMapsetFile(name=name, sha256=hash_)


def _manifest_from_dict(data) -> LazerMapsetManifest:
    if not isinstance(data, dict):
        raise LibraryError("lazer manifest set entries must be objects")
    identifier = data.get("id")
    if not isinstance(identifier, str) or not identifier:
        raise LibraryError("lazer manifest set entries must contain an id string")
    online_id = _safe_int(data.get("online_id"), -1)
    files = data.get("files")
    if not isinstance(files, list):
        raise LibraryError("lazer manifest set entries must contain a files list")
    return LazerMapsetManifest(
        identifier=identifier,
        online_id=online_id,
        files=tuple(_manifest_file_from_dict(entry) for entry in files),
    )


def parse_lazer_manifest(data) -> list:
    """Parse a mapset/file manifest as emitted by the existing lazer reader.

    Accepts the bridge JSON ``{"sets": [{"id", "online_id", "files":
    [{"name", "hash"}]}]}`` as a dict, a JSON string, or bytes; returns a list
    of :class:`LazerMapsetManifest`. Malformed shapes raise
    :class:`LibraryError` with the offending requirement named.
    """
    if isinstance(data, (str, bytes, bytearray)):
        try:
            data = json.loads(data)
        except ValueError as exc:
            raise LibraryError(f"lazer manifest is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("sets"), list):
        raise LibraryError("lazer manifest must be an object with a 'sets' list")
    return [_manifest_from_dict(entry) for entry in data["sets"]]


def _coerce_manifest(manifest) -> LazerMapsetManifest:
    if isinstance(manifest, LazerMapsetManifest):
        return manifest
    return _manifest_from_dict(manifest)


def match_lazer_manifest(manifests: Iterable, maps: Iterable) -> list:
    """Resolve lazer manifests against a scanned catalog.

    Each manifest matches maps whose ``set_id`` equals its ``online_id``
    (when positive); when that yields nothing, it falls back to matching maps
    by ``.osu`` file name so manifests with unknown online ids still resolve.
    ``missing_files`` lists manifest ``.osu`` names that no matched map
    provides. Returns :class:`LazerMapsetMatch` entries; nothing is mutated.
    """
    maps = list(maps)
    by_set: dict[int, list] = {}
    by_file: dict[str, list] = {}
    for item in maps:
        set_id = _safe_int(_field(item, "set_id"), -1)
        if set_id > 0:
            by_set.setdefault(set_id, []).append(item)
        file_name = str(_field(item, "file") or "").casefold()
        if file_name:
            by_file.setdefault(file_name, []).append(item)
    matches = []
    for raw_manifest in manifests:
        manifest = _coerce_manifest(raw_manifest)
        matched = list(by_set.get(manifest.online_id, [])) if manifest.online_id > 0 else []
        osu_names = {file_.name.casefold() for file_ in manifest.files
                     if file_.name.casefold().endswith(".osu")}
        if not matched:
            matched = [item for name in sorted(osu_names) for item in by_file.get(name, [])]
        matched_names = {str(_field(item, "file") or "").casefold() for item in matched}
        missing = tuple(name for name in sorted(osu_names) if name not in matched_names)
        matches.append(LazerMapsetMatch(
            manifest=manifest,
            maps=tuple(matched),
            missing_files=missing,
        ))
    return matches
