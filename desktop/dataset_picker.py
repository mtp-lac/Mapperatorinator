"""Dialog for picking difficulties, collections, tags, and fetched status metadata.

Opened from the Training page's Dataset tab via "Choose maps / collections…".
The dialog scans a local osu! library asynchronously through the unified
:func:`desktop.training_library.scan_library` catalog (Stable Songs folders,
osu!lazer storage, or prepared map folders), lets the user search and check
individual difficulties, filter by a collection, and add a whole collection to
the selection (deduplicated, with the number of collection hashes missing from
the scan reported). "Fetch community tags / status" is an explicit
action that queries the osu! API v2 off the UI thread and retrieves difficulty
and mapset status alongside community votes. Votes appear in their own column
next to — never merged with — the mapper tags from the ``.osu`` metadata.

Result contract (``DatasetPickerDialog.picker_result``)
------------------------------------------------------
``source_type`` / ``source_path``
    The scanned library kind (``stable`` / ``lazer`` / ``map_folder``) and path.
``selected_paths``
    Absolute ``.osu`` paths of the checked difficulties for stable and
    map_folder sources; ``None`` for lazer — its blob paths are hash-store
    internals the importer cannot consume, and the import controller reads a
    present-but-empty selection as an explicit empty pick instead of
    "not specified".
``selected_checksums``
    osu! MD5 checksums of the checked difficulties for every source kind
    (``None`` when the selection has no known checksums).
``metadata_overrides``
    ``{md5: patch}`` keyed by the local MD5 checksum. Each patch is row
    metadata for the MMRS importer with ``TopTagIds`` / ``TopTagCounts``
    (the raw, API-owned community votes as fetched — an empty successful
    refresh pins empty lists to clear stale values — published independently
    of overrides, mirroring how the importer's API patch treats the columns)
    and ``UserTagOverrides`` (the curated column: a possibly empty list of
    numeric tag ids, or ``None`` for the explicit "fall back to the API
    votes" reset). Only difficulties the user edited get a
    ``UserTagOverrides`` patch, so key presence distinguishes "no edit" from
    an explicit null; the null reset publishes for offline difficulties too,
    because persisted metadata can carry a manual override for their checksum
    that only an explicit null patch clears.
``status_metadata``
    ``{md5: status_record}``, where each record contains ``status``, ``ranked``,
    ``beatmapset_status``, and ``beatmapset_ranked``. Only selected local checksums
    with a successful fetch contribute a record. Difficulty and parent
    statuses remain separate, including unknown/absent values (``None``); the
    importer resolves canonical strings/numeric codes and saved-status fallbacks.
    Failed requests preserve prior successful records. No Graveyard fallback is
    fabricated here, and status never enters the tag-only patches above.
``tags_metadata``
    ``None`` until community tags were fetched, then a payload shaped like the
    normalized ``GET /api/v2/tags`` dictionary the importer requires —
    ``{"tags": [{"id": int, "name": str}, ...]}`` — plus informational extras:
    ``version``, ``tag_names`` ({str(id): name}) and a ``beatmaps`` map keyed
    by MD5 with per-difficulty ``top_tag_ids`` (``tag_id``/``count``/
    ``tag_name``), the separate ``mapper_tags`` list, and
    ``user_tag_overrides``. ``beatmaps`` holds exactly the selected
    difficulties with fetched votes or a non-null explicit override. The
    importer validates the ``tags`` dictionary,
    publishes the payload verbatim as the dataset ``tags.json`` for the
    training tokenizer, and applies the ``metadata_overrides`` patches; the
    Training page also switches Hydra to ``data.descriptor_source: user_tags``.
``map_count`` / ``mapset_count``
    Informational totals for the status line.

View model
----------
The tree is a ``QTreeView`` over a
:class:`desktop.dataset_picker_model.DatasetPickerModel` with a
:class:`desktop.dataset_picker_model.MembershipFilterProxy`. Catalog rows are
normalized and prepared once off the GUI thread
(:func:`desktop.dataset_picker_model.prepare_picker_data`, grouped by
:func:`desktop.training_library.mapset_identity`) and installed with a single
model reset. Checked keys, fetched votes/statuses, and tag overrides live in the
model state instead of per-row widgets, so filtering can never detach a
selection and a large catalog allocates no widget per row. Searches run
:func:`desktop.dataset_picker_model.match_picker_data` on a worker after a
150 ms debounce and publish membership masks through the proxy, which rejects
stale query/catalog generations and refuses visible-only bulk actions while a
query is pending; the dialog flushes that pending query synchronously before
any visible-only bulk action. Mapsets start collapsed, with Expand all /
Collapse all controls, and matching difficulties are exposed automatically
while a filter is active.

Credentials
-----------
App-only OAuth credentials are entered in the dialog, persisted through
:func:`desktop.osu_api.store_credentials` (OS keyring) and tested with an
asynchronous ``fetch_tags`` call. ``Forget credentials`` clears the keyring
entries. Client secrets never appear in settings, labels, or log text, and
both the API client and the credential store are injectable for tests.

Threading
---------
Blocking work (library scans plus their catalog preparation, searches, API
calls) runs on unparented :class:`_WorkerThread` instances that are kept
alive in a module-level set and reaped via ``deleteLater`` after finishing,
so closing the dialog can never destroy a running QThread. ``shutdown()``
sets the cooperative cancel events, stops the debounce timer, and cancels
any pending search; scans, searches, and tag fetches stop at their next
boundary.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import threading

from PyQt6.QtCore import QObject, QSettings, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QStyledItemDelegate,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from desktop import lazer_reader, osu_api, training_library
from desktop.core import ROOT
from desktop.dataset_picker_model import (
    DatasetPickerModel,
    MembershipFilterProxy,
    match_picker_data,
    picker_map_key,
    prepare_picker_data,
)
from desktop.training_library import LibraryError, ScanCancelled, mapset_identity

__all__ = [
    "DatasetPickerDialog",
    "OperationCancelled",
    "WorkerThread",
    "run_off_thread",
    "scan_catalog",
]

_KNOWN_KINDS = ("stable", "lazer", "map_folder")
_SOURCE_KIND_LABELS = {
    "stable": "osu!Stable Songs folder",
    "lazer": "osu!lazer installation",
    "map_folder": "Prepared map folder",
}

# Worker threads are deliberately unparented and kept module-referenced so a
# dialog (or its owner) can be destroyed without ever deleting a running
# QThread. The reaper discards and deleteLater()s them from the GUI loop.
_THREADS = set()
_REAPER = None


class OperationCancelled(RuntimeError):
    """Raised inside a worker operation when its cancel predicate fired."""


class _WorkerThread(QThread):
    """Runs one blocking operation off the UI thread with cooperative cancel."""

    def __init__(self, operation):
        super().__init__(parent=None)
        self._operation = operation
        self.cancel_event = threading.Event()
        self.result = None
        self.error = None
        self.error_is_auth = False
        self.was_cancelled = False

    def run(self):
        try:
            self.result = self._operation(self.cancel_event.is_set)
        except (OperationCancelled, ScanCancelled):
            self.was_cancelled = True
        except Exception as exc:  # surfaced verbatim on the GUI thread; osu_api
            self.error = str(exc) or type(exc).__name__  # never embeds secrets
            self.error_is_auth = isinstance(exc, osu_api.OsuAuthError)


WorkerThread = _WorkerThread


class _ThreadReaper(QObject):
    """Drops finished worker threads from the module set and deletes them."""

    def reap(self):
        thread = self.sender()
        if isinstance(thread, QThread):
            _THREADS.discard(thread)
            thread.deleteLater()


class _OverrideColumnDelegate(QStyledItemDelegate):
    """Restricts row editing to the per-difficulty tag override column.

    The model already withholds ``ItemIsEditable`` from every other column and
    from group rows; this delegate is the view-level backstop, so a stray
    edit trigger can never rename a difficulty or a tag display, which would
    corrupt only what the user sees.
    """

    OVERRIDE_COLUMN = 3

    def createEditor(self, parent, option, index):
        if index.column() != self.OVERRIDE_COLUMN:
            return None
        return super().createEditor(parent, option, index)


def _run_off_thread(thread, finished_handler):
    """Start a worker whose lifetime outlives the dialog that requested it."""
    global _REAPER
    thread.finished.connect(finished_handler)
    if _REAPER is None:
        _REAPER = _ThreadReaper()
    thread.finished.connect(_REAPER.reap)
    _THREADS.add(thread)
    thread.start()


run_off_thread = _run_off_thread


def _set_single_line_status(label: QLabel, text: str) -> None:
    """Update a single-line status label and mirror full text in its tooltip."""
    label.setText(text)
    label.setToolTip(text)


def _plain_vote_payload(payload) -> dict:
    return {
        "beatmap_id": payload.get("beatmap_id"),
        "beatmapset_id": payload.get("beatmapset_id"),
        "top_tag_ids": [dict(item) for item in (payload.get("top_tag_ids") or ())],
    }


def _safe_id(value) -> int:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return -1


def _map_key(map_dict) -> str:
    """Stable identity of a catalog map: MD5 when known, otherwise its path."""
    md5 = str((map_dict or {}).get("md5") or "").strip().casefold()
    if md5:
        return f"md5:{md5}"
    return f"path:{(map_dict or {}).get('path') or (map_dict or {}).get('file') or ''}"


def _map_to_dict(entry) -> dict:
    if isinstance(entry, dict):
        item = dict(entry)
    else:
        to_dict = getattr(entry, "to_dict", None)
        item = to_dict() if callable(to_dict) else asdict(entry)
    tags = item.get("tags")
    if not isinstance(tags, list):
        item["tags"] = [str(tag) for tag in tags] if tags else []
    return item


def _option(catalog, name):
    if isinstance(catalog, dict):
        return catalog.get(name)
    return getattr(catalog, name, None)


def _normalize_catalog(catalog):
    """Return ``(maps, collections, skipped)`` as plain dicts from any catalog shape."""
    maps = _option(catalog, "maps")
    if maps is None and isinstance(catalog, (list, tuple)):
        maps = catalog
    normalized = [_map_to_dict(entry) for entry in (maps or [])]
    key_by_md5 = {}
    for item in normalized:
        md5 = str(item.get("md5") or "").strip().casefold()
        if md5:
            key_by_md5.setdefault(md5, _map_key(item))
    collections = [_normalize_collection(entry, key_by_md5) for entry in (_option(catalog, "collections") or [])]
    skipped = []
    for entry in (_option(catalog, "skipped") or []):
        if isinstance(entry, dict):
            skipped.append({"path": str(entry.get("path") or ""), "reason": str(entry.get("reason") or "")})
        else:
            skipped.append({
                "path": str(getattr(entry, "path", entry) or ""),
                "reason": str(getattr(entry, "reason", "") or ""),
            })
    return normalized, collections, skipped


def _normalize_collection(entry, key_by_md5) -> dict:
    if isinstance(entry, dict):
        name = str(entry.get("name") or "")
        hashes = [str(value) for value in (entry.get("hashes") or [])]
        entries = entry.get("maps") or []
        reported_missing = [str(value) for value in (entry.get("missing_hashes") or [])]
    else:
        name = str(getattr(entry, "name", "") or "")
        hashes = [str(value) for value in (getattr(entry, "hashes", None) or [])]
        entries = getattr(entry, "maps", None) or []
        reported_missing = [str(value) for value in (getattr(entry, "missing_hashes", None) or [])]
    keys, seen = [], set()
    for value in hashes:
        key = key_by_md5.get(value.strip().casefold())
        if key is not None and key not in seen:
            seen.add(key)
            keys.append(key)
    for map_entry in entries:
        key = _map_key(_map_to_dict(map_entry))
        if key not in seen:
            seen.add(key)
            keys.append(key)
    missing = [value for value in hashes if value.strip().casefold() not in key_by_md5]
    if not hashes and reported_missing:
        missing = reported_missing
    return {"name": name, "hashes": hashes, "map_keys": keys, "missing_hashes": missing}


def scan_catalog(source_type, source_path, cancel):
    """Scan one local library into a maps/collections/skipped catalog.

    Uses the unified :func:`desktop.training_library.scan_library` when the
    build provides it (Stable, lazer, and map folders) and falls back to the
    Stable-only scanner otherwise; collections are optional in the fallback.
    """
    unified = getattr(training_library, "scan_library", None)
    if unified is not None:
        return unified(source_path, source_type, cancel=cancel)
    if source_type == "lazer":
        raise LibraryError(
            "This build cannot scan osu!lazer libraries yet; export the beatmaps "
            "to a map folder or .osz archive and scan that instead.")
    maps = training_library.scan_stable_library(source_path, cancel=cancel)
    collections = []
    if source_type == "stable":
        try:
            collections = training_library.load_stable_collections(source_path, maps)
        except training_library.CollectionReadError:
            pass  # collection.db is optional; the difficulties stay selectable
    return {"maps": maps, "collections": collections, "skipped": []}


def _raise_if_cancelled(cancel):
    if cancel is not None and cancel():
        raise OperationCancelled("Community tag/status fetch cancelled.")


def _status_payload(beatmap, beatmapset):
    """Keep difficulty and parent status separate; resolve fallbacks on import."""
    return {
        "status": beatmap.get("status"),
        "ranked": beatmap.get("ranked"),
        "beatmapset_status": beatmapset.get("status"),
        "beatmapset_ranked": beatmapset.get("ranked"),
    }


def _absorb_beatmapset(payload, set_id, by_map_id, by_checksum):
    raw = payload.get("raw") if isinstance(payload, dict) else None
    checksums = {}
    for entry in ((raw or {}).get("beatmaps") or []):
        if isinstance(entry, dict) and isinstance(entry.get("checksum"), str) and entry["checksum"]:
            checksums[entry.get("id")] = entry["checksum"]
    for entry in (payload.get("beatmaps") or []):
        if not isinstance(entry, dict):
            continue
        beatmapset_id = entry.get("beatmapset_id")
        record = {
            "beatmap_id": entry.get("id") if isinstance(entry.get("id"), int) else None,
            "beatmapset_id": beatmapset_id if isinstance(beatmapset_id, int) else set_id,
            "top_tag_ids": [item for item in (entry.get("top_tag_ids") or []) if isinstance(item, dict)],
            "checksum": checksums.get(entry.get("id")),
            **_status_payload(entry, payload),
        }
        if record["beatmap_id"] is not None:
            by_map_id[record["beatmap_id"]] = record
        if isinstance(record["checksum"], str) and record["checksum"]:
            by_checksum[record["checksum"].casefold()] = record


def _fetch_votes(client_factory, targets, cancel) -> dict:
    """Fetch the tag dictionary, votes, and map/set statuses for the given maps."""
    client = client_factory()
    tag_names = osu_api.tag_dictionary_from_tags(client.fetch_tags())
    set_ids, lookup_ids = [], []
    for target in targets:
        set_id = _safe_id(target.get("set_id"))
        map_id = _safe_id(target.get("map_id"))
        if set_id > 0:
            if set_id not in set_ids:
                set_ids.append(set_id)
        elif map_id > 0 and map_id not in lookup_ids:
            lookup_ids.append(map_id)
    by_map_id, by_checksum, errors = {}, {}, []
    for set_id in set_ids:
        _raise_if_cancelled(cancel)
        try:
            payload = client.fetch_beatmapset(set_id, tag_dictionary=tag_names, include_raw=True)
            _absorb_beatmapset(payload, set_id, by_map_id, by_checksum)
        except osu_api.OsuApiError as exc:
            errors.append(f"beatmapset {set_id}: {exc}")
    for map_id in lookup_ids:
        _raise_if_cancelled(cancel)
        try:
            payload = client.fetch_beatmap(map_id, tag_dictionary=tag_names, include_raw=True)
            checksum = (payload.get("raw") or {}).get("checksum") if isinstance(payload, dict) else None
            record = {
                "beatmap_id": payload.get("id") if isinstance(payload.get("id"), int) else None,
                "beatmapset_id": payload.get("beatmapset_id") if isinstance(payload.get("beatmapset_id"), int) else None,
                "top_tag_ids": [item for item in (payload.get("top_tag_ids") or []) if isinstance(item, dict)],
                "checksum": checksum if isinstance(checksum, str) else None,
                **_status_payload(payload, payload.get("beatmapset") or {}),
            }
            if record["beatmap_id"] is not None:
                by_map_id[record["beatmap_id"]] = record
            if record["checksum"]:
                by_checksum[record["checksum"].casefold()] = record
        except osu_api.OsuApiError as exc:
            errors.append(f"beatmap {map_id}: {exc}")
    return {"tag_names": tag_names, "by_map_id": by_map_id, "by_checksum": by_checksum, "errors": errors}


class DatasetPickerDialog(QDialog):
    """Dedicated Song & Collection Browser for a local osu! library."""

    scan_started = pyqtSignal()
    scan_finished = pyqtSignal()
    tags_fetched = pyqtSignal()

    _SEARCH_DEBOUNCE_MS = 150
    _GEOMETRY_SETTINGS_KEY = "datasetPickerGeometry"

    def __init__(
        self,
        parent=None,
        *,
        source_type=None,
        source_path=None,
        initial_source_type="stable",
        initial_source_path="",
        dataset_output="",
        initial_selection=None,
        initial_tag_names=None,
        auto_scan=True,
        persist_geometry=False,
        scan_function=None,
        client_factory=None,
        credential_store=None,
        catalog_cache=None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Choose maps / collections")
        self.setModal(True)
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint)
        self.setSizeGripEnabled(True)
        icon_path = ROOT / "static" / "icon.png"
        if self.windowIcon().isNull() and icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.setMinimumSize(820, 560)
        self._apply_default_size(parent)

        resolved_kind = source_type if source_type is not None else initial_source_type
        self._source_type = resolved_kind if resolved_kind in _KNOWN_KINDS else "stable"
        resolved_path = source_path if source_path is not None else initial_source_path
        self._source_path = str(resolved_path or "").strip()
        self._persist_geometry = bool(persist_geometry)
        self._scan_function = scan_function or scan_catalog
        self._client_factory = client_factory
        self._credential_store = credential_store
        self._catalog_cache = catalog_cache
        self._dataset_output = str(dataset_output or "").strip()
        self._scan_thread = None
        self._search_thread = None
        self._api_thread = None
        self._votes_context = None
        self._catalog_generation = 0
        self._shutting_down = False
        self._scanned_source = None
        self._scan_source = None
        self._collections = []
        self._skipped = []
        self._collection_filter_keys = None
        self._tag_names = dict(initial_tag_names or {})  # numeric tag id -> community tag name
        self._pending_initial_selection = self._capture_initial_selection(initial_selection)
        if self._pending_initial_selection:
            self._tag_names.update(self._pending_initial_selection["tag_names"])
        self._model = DatasetPickerModel(prepare_picker_data([]))
        if self._tag_names:
            self._model.set_tag_dictionary(self._tag_names)
        self._proxy = MembershipFilterProxy()
        self._proxy.setSourceModel(self._model)
        self._build_ui()
        self._model.selectionChanged.connect(self._update_summary)
        self._model.overrideChanged.connect(lambda _key: self._update_summary())
        self._model.editRejected.connect(lambda text: _set_single_line_status(self.message_label, text))
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(self._SEARCH_DEBOUNCE_MS)
        self._search_timer.timeout.connect(self._run_search)
        self._update_collection_combo()
        self._update_summary()
        if self._persist_geometry:
            self._restore_geometry()
        if auto_scan and self._source_path:
            QTimer.singleShot(0, self._start_initial_scan)

    def _apply_default_size(self, parent):
        width, height = 1180, 860
        screen = (parent.screen() if parent is not None else None) or QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            if avail.width() > 0 and avail.height() > 0:
                width = min(width, max(820, int(avail.width() * 0.92)))
                height = min(height, max(560, int(avail.height() * 0.90)))
        self.resize(width, height)

    def _restore_geometry(self):
        geometry = QSettings().value(self._GEOMETRY_SETTINGS_KEY)
        if geometry:
            self.restoreGeometry(geometry)

    def _save_geometry(self):
        if self._persist_geometry:
            settings = QSettings()
            settings.setValue(self._GEOMETRY_SETTINGS_KEY, self.saveGeometry())
            settings.sync()

    def _capture_initial_selection(self, initial_selection):
        if not isinstance(initial_selection, dict):
            return None
        if initial_selection.get("source_type") != self._source_type:
            return None
        if str(initial_selection.get("source_path") or "").strip() != self._source_path:
            return None
        votes = {
            str(key): _plain_vote_payload(payload)
            for key, payload in (initial_selection.get("votes") or {}).items()
            if isinstance(payload, dict) or hasattr(payload, "get")
        }
        overrides = {
            str(key): (None if value is None else tuple(value))
            for key, value in (initial_selection.get("overrides") or {}).items()
        }
        tag_names = {
            int(tag_id): str(name)
            for tag_id, name in (initial_selection.get("tag_names") or {}).items()
        }
        return {
            "checked_keys": {str(key) for key in (initial_selection.get("checked_keys") or ())},
            "votes": votes,
            "statuses": {str(key): dict(payload)
                         for key, payload in (initial_selection.get("statuses") or {}).items()
                         if isinstance(payload, dict) or hasattr(payload, "get")},
            "overrides": overrides,
            "tag_names": tag_names,
        }

    def selection_state(self) -> dict:
        """Return detached selection, votes, statuses, and overrides for reopen."""
        source_type, source_path = self._scanned_source or self._current_source()
        return {
            "source_type": source_type,
            "source_path": source_path,
            "checked_keys": set(self._model.state.checked_keys),
            "votes": {key: _plain_vote_payload(payload) for key, payload in self._model.state.votes.items()},
            "statuses": {key: dict(payload) for key, payload in self._model.state.statuses.items()},
            "overrides": {
                key: (None if value is None else tuple(value))
                for key, value in self._model.state.overrides.items()
            },
            "tag_names": dict(self._tag_names),
        }

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        header = QFrame()
        header.setObjectName("pickerHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(20, 14, 20, 14)
        header_layout.setSpacing(16)

        header_info = QVBoxLayout()
        header_info.setSpacing(3)
        title = QLabel("Choose maps / collections")
        title.setObjectName("sectionTitle")
        title.setStyleSheet("padding-top: 0;")
        header_info.addWidget(title)

        kind_label = _SOURCE_KIND_LABELS.get(self._source_type, self._source_type)
        source_text = f"{kind_label}  ·  {self._source_path or 'No source path configured'}"
        self.source_label = QLabel(source_text)
        self.source_label.setObjectName("subtitle")
        self.source_label.setToolTip(source_text)
        self.source_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        header_info.addWidget(self.source_label)

        self.scan_status = QLabel("Preparing library scan…" if self._source_path else "Choose a source path on the Dataset tab first.")
        self.scan_status.setObjectName("hint")
        self.scan_status.setWordWrap(False)
        self.scan_status.setToolTip(self.scan_status.text())
        header_info.addWidget(self.scan_status)
        header_layout.addLayout(header_info, 1)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setToolTip("Re-scan the library from disk, bypassing any cached catalog.")
        self.refresh_button.clicked.connect(lambda: self.rescan(force_refresh=True))
        header_layout.addWidget(self.refresh_button, 0, Qt.AlignmentFlag.AlignVCenter)
        outer.addWidget(header)

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(20, 14, 20, 12)
        body_layout.setSpacing(10)

        # The tree exists before the search row so the expand/collapse buttons
        # can bind to it; addLayout/addWidget calls below fix the visual order.
        self.results_tree = QTreeView()
        self.results_tree.setModel(self._proxy)
        self.results_tree.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed)
        self.results_tree.setAlternatingRowColors(True)
        self.results_tree.setUniformRowHeights(True)
        self.results_tree.setMinimumHeight(300)
        self.results_tree.header().setStretchLastSection(True)
        self.results_tree.setColumnWidth(0, 380)
        self.results_tree.setColumnWidth(1, 230)
        self.results_tree.setColumnWidth(2, 270)
        self.results_tree.setColumnWidth(3, 160)
        self.results_tree.setItemDelegate(_OverrideColumnDelegate(self.results_tree))

        search_row = QHBoxLayout()
        search_row.setSpacing(8)
        self.search_edit = QLineEdit()
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setPlaceholderText("Search title, artist, creator, difficulty, tags, ids…")
        self.search_edit.setAccessibleName("Search difficulties")
        self.search_edit.textChanged.connect(self._on_search_text_changed)
        search_row.addWidget(self.search_edit, 1)
        self.select_visible_button = QPushButton("Select visible")
        self.select_visible_button.clicked.connect(self._select_visible_clicked)
        search_row.addWidget(self.select_visible_button)
        self.clear_button = QPushButton("Clear selection")
        self.clear_button.clicked.connect(self._clear_selection_clicked)
        search_row.addWidget(self.clear_button)
        self.expand_button = QPushButton("Expand all")
        self.expand_button.clicked.connect(self.results_tree.expandAll)
        search_row.addWidget(self.expand_button)
        self.collapse_button = QPushButton("Collapse all")
        self.collapse_button.clicked.connect(self.results_tree.collapseAll)
        search_row.addWidget(self.collapse_button)
        body_layout.addLayout(search_row)

        collection_row = QHBoxLayout()
        collection_row.setSpacing(8)
        collection_label = QLabel("Collection")
        collection_label.setObjectName("hint")
        collection_row.addWidget(collection_label)
        self.collection_combo = QComboBox()
        self.collection_combo.setAccessibleName("Collections")
        self.collection_combo.setMinimumWidth(260)
        self.collection_combo.currentIndexChanged.connect(self._on_collection_selected)
        collection_row.addWidget(self.collection_combo)
        self.add_collection_button = QPushButton("Add collection to selection")
        self.add_collection_button.clicked.connect(self._add_collection_clicked)
        collection_row.addWidget(self.add_collection_button)
        self.collection_status = QLabel()
        self.collection_status.setObjectName("hint")
        self.collection_status.setWordWrap(False)
        collection_row.addWidget(self.collection_status, 1)
        body_layout.addLayout(collection_row)

        body_layout.addWidget(self.results_tree, 1)
        outer.addWidget(body, 1)

        footer = QFrame()
        footer.setObjectName("pickerFooter")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(20, 12, 20, 14)
        footer_layout.setSpacing(12)

        status_col = QVBoxLayout()
        status_col.setSpacing(2)
        self.summary_label = QLabel("No difficulties selected.")
        self.summary_label.setWordWrap(False)
        status_col.addWidget(self.summary_label)
        self.message_label = QLabel()
        self.message_label.setObjectName("hint")
        self.message_label.setWordWrap(False)
        status_col.addWidget(self.message_label)
        self.api_status = self.message_label
        footer_layout.addLayout(status_col, 1)

        self.fetch_tags_button = QPushButton("Fetch community tags / status")
        self.fetch_tags_button.setToolTip(
            "Fetch community votes and difficulty/mapset status for the selected maps, "
            "regardless of status. Build / append saves fetched status for selected maps.")
        self.fetch_tags_button.setEnabled(False)
        self.fetch_tags_button.clicked.connect(self._fetch_votes_clicked)
        footer_layout.addWidget(self.fetch_tags_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.reject)
        footer_layout.addWidget(self.cancel_button)
        self.import_button = QPushButton("Use selected maps")
        self.import_button.setObjectName("primary")
        self.import_button.setDefault(True)
        self.import_button.setEnabled(False)
        self.import_button.clicked.connect(self._import_clicked)
        footer_layout.addWidget(self.import_button)
        outer.addWidget(footer)

    def _current_source(self):
        return (self._source_type, self._source_path)

    def _source_matches_catalog(self):
        return self._scanned_source is not None and self._current_source() == self._scanned_source

    # -------------------------------------------------------------- threading
    def shutdown(self):
        """Cancel outstanding work; worker threads exit at their next boundary."""
        self._shutting_down = True
        self._search_timer.stop()
        self._cancel_search()
        for thread in (self._scan_thread, self._api_thread):
            if thread is not None:
                thread.cancel_event.set()
        self._scan_thread = None
        self._api_thread = None
        self._scan_source = None
        self._refresh_buttons()

    def closeEvent(self, event):
        self._save_geometry()
        self.shutdown()
        super().closeEvent(event)

    def accept(self):
        self._save_geometry()
        super().accept()

    def reject(self):
        self._save_geometry()
        self.shutdown()
        super().reject()

    # ------------------------------------------------------------------ scan
    def _start_initial_scan(self):
        if not self._shutting_down and self._scanned_source is None and self._scan_thread is None:
            self.rescan(force_refresh=False)

    def _source_fingerprint(self, source_type, source_path):
        if source_type == "lazer":
            return lazer_reader.lazer_database_fingerprint(Path(source_path))
        return None

    def _install_catalog(self, scan_source, prepared, collections, skipped, *, from_cache=False):
        preserve_state = scan_source is not None and scan_source == self._scanned_source
        self._catalog_generation += 1
        self._model.install(prepared, preserve_state=preserve_state)
        self._scanned_source = scan_source
        if self._tag_names:
            self._model.set_tag_dictionary(self._tag_names)
        if self._pending_initial_selection is not None:
            pending = self._pending_initial_selection
            self._pending_initial_selection = None
            if pending["tag_names"]:
                self._tag_names.update(pending["tag_names"])
                self._model.set_tag_dictionary(self._tag_names)
            if pending["votes"]:
                self._model.set_votes(pending["votes"])
            if pending["statuses"]:
                self._model.set_statuses(pending["statuses"])
            if pending["overrides"]:
                self._model.state.overrides = {
                    key: value for key, value in pending["overrides"].items()
                    if key in prepared.locations
                }
            if pending["checked_keys"]:
                self._model.set_checked_keys(pending["checked_keys"], True)
        self._collections, self._skipped = collections, skipped
        self._collection_filter_keys = None
        self._update_collection_combo()
        prefix = "Loaded cached catalog:" if from_cache else "Scanned"
        message = f"{prefix} {len(prepared.records)} difficulties in {len(prepared.groups)} mapsets."
        if skipped:
            message += f" {len(skipped)} files skipped."
        _set_single_line_status(self.scan_status, message)
        self._restart_filters()

    def rescan(self, *, force_refresh=False):
        """Scan the bound library source (using cache unless force_refresh=True)."""
        if self._scan_thread is not None or self._shutting_down:
            return
        source_type = self._source_type
        source_path = self._source_path
        if not source_path:
            _set_single_line_status(self.scan_status, "Choose a source path on the Dataset tab first.")
            return
        scan_source = (source_type, source_path)
        cache = self._catalog_cache
        if cache is not None and not force_refresh:
            fingerprint = self._source_fingerprint(source_type, source_path)
            cached = cache.get(source_type, source_path, fingerprint,
                               protocol_version=lazer_reader.PROTOCOL_VERSION)
            if cached is not None:
                prepared, collections, skipped = cached
                self._install_catalog(scan_source, prepared, collections, skipped, from_cache=True)
                self._update_summary()
                self._refresh_buttons()
                self.scan_finished.emit()
                return

        scan = self._scan_function
        before_fp = self._source_fingerprint(source_type, source_path) if cache is not None else None

        def operation(cancel):
            catalog = scan(source_type, source_path, cancel)
            maps, collections, skipped = _normalize_catalog(catalog)
            prepared = prepare_picker_data(maps, cancel=cancel)
            after_fp = self._source_fingerprint(source_type, source_path) if cache is not None else None
            stable_fp = before_fp if before_fp and before_fp == after_fp else None
            return prepared, collections, skipped, stable_fp

        thread = _WorkerThread(operation)
        self._scan_thread = thread
        self._scan_source = scan_source
        _set_single_line_status(self.scan_status, f"Scanning {source_type} library…")
        self._refresh_buttons()
        self.scan_started.emit()
        _run_off_thread(thread, self._on_scan_finished)

    def _on_scan_finished(self):
        thread = self._scan_thread
        if thread is None:
            return
        self._scan_thread = None
        scan_source = self._scan_source
        self._scan_source = None
        stale_note = (
            " (retaining previously loaded catalog; it may be stale)"
            if scan_source is not None and scan_source == self._scanned_source
            else ""
        )
        if thread.was_cancelled:
            _set_single_line_status(self.scan_status, "Library scan cancelled." + stale_note)
        elif thread.error is not None:
            _set_single_line_status(self.scan_status, f"Library scan failed: {thread.error}" + stale_note)
        else:
            prepared, collections, skipped, stable_fp = thread.result
            if self._catalog_cache is not None and scan_source is not None and stable_fp is not None:
                self._catalog_cache.put(
                    scan_source[0], scan_source[1], stable_fp,
                    (prepared, collections, skipped),
                    protocol_version=lazer_reader.PROTOCOL_VERSION,
                )
            self._install_catalog(scan_source, prepared, collections, skipped, from_cache=False)
        self._update_summary()
        self._refresh_buttons()
        self.scan_finished.emit()

    # ---------------------------------------------------- filtering / search
    def _has_active_filter(self):
        return bool(self.search_edit.text().strip()) or self._collection_filter_keys is not None

    def _on_search_text_changed(self, _text):
        if not self._shutting_down:
            self._restart_filters()

    def _restart_filters(self):
        """Invalidate the previous query immediately, then debounce the worker."""
        self._cancel_search()
        self._search_timer.stop()
        if self._has_active_filter():
            self._proxy.begin_query()
            self._search_timer.start()
        else:
            self._proxy.reset_filter()
            self._update_expansion()

    def _cancel_search(self):
        thread = self._search_thread
        if thread is not None:
            thread.cancel_event.set()
            self._search_thread = None

    def _run_search(self):
        if self._shutting_down:
            return
        query = self.search_edit.text()
        collection_keys = self._collection_filter_keys
        generation = self._proxy.begin_query()
        prepared = self._model.prepared

        def operation(cancel):
            return match_picker_data(prepared, query=query,
                                     collection_keys=collection_keys,
                                     generation=generation, cancel=cancel)

        thread = _WorkerThread(operation)
        self._search_thread = thread
        _run_off_thread(thread, lambda worker=thread: self._on_search_finished(worker))
        self._refresh_buttons()

    def _on_search_finished(self, thread):
        if thread is not self._search_thread:
            return  # a newer query superseded this worker; its result is stale
        self._search_thread = None
        if self._shutting_down:
            return
        if thread.was_cancelled:
            self._refresh_buttons()
        elif thread.error is not None:
            _set_single_line_status(self.message_label, f"Search failed: {thread.error}")
            self._refresh_buttons()
        else:
            self._proxy.apply_matches(thread.result)
            self._update_expansion()
            self._refresh_buttons()

    def _filters_settled(self):
        if self._search_timer.isActive() or self._search_thread is not None:
            return False
        try:
            self._proxy.visible_keys
        except RuntimeError:
            return False
        return True

    def _flush_pending_query(self):
        """Finish the current filter synchronously so visible-only actions see it."""
        if self._shutting_down:
            return False
        if self._filters_settled():
            return True
        self._cancel_search()
        self._search_timer.stop()
        query = self.search_edit.text()
        collection_keys = self._collection_filter_keys
        generation = self._proxy.begin_query()
        self._proxy.apply_matches(match_picker_data(
            self._model.prepared, query=query, collection_keys=collection_keys,
            generation=generation))
        self._update_expansion()
        return True

    def _update_expansion(self):
        # Auto-expand mapsets only when a text search query is active so
        # matched difficulties are visible immediately; filtering by collection
        # alone keeps mapsets collapsed so large collections stay scannable.
        if bool(self.search_edit.text().strip()):
            self.results_tree.expandAll()
        else:
            self.results_tree.collapseAll()

    # ------------------------------------------------------------- bulk edits
    def _select_visible_clicked(self):
        if self._flush_pending_query():
            self._proxy.select_visible(True)

    def _clear_selection_clicked(self):
        self._model.set_checked_keys(self._model.selected_keys, False)

    # ------------------------------------------------------------ collections
    def _update_collection_combo(self):
        blocked = self.collection_combo.blockSignals(True)
        try:
            self.collection_combo.clear()
            self.collection_combo.addItem("All scanned maps", None)
            for index, collection in enumerate(self._collections):
                label = (f"{collection['name']} ({len(collection['map_keys'])} maps, "
                         f"{len(collection['missing_hashes'])} missing)")
                self.collection_combo.addItem(label, index)
        finally:
            self.collection_combo.blockSignals(blocked)
        self._collection_filter_keys = None
        _set_single_line_status(self.collection_status, "")
        self.add_collection_button.setEnabled(bool(self._collections))

    def _on_collection_selected(self, index):
        if self._shutting_down:
            return
        data = self.collection_combo.itemData(index)
        if data is None:
            self._collection_filter_keys = None
            _set_single_line_status(self.collection_status, "")
        else:
            collection = self._collections[data]
            self._collection_filter_keys = set(collection["map_keys"])
            _set_single_line_status(
                self.collection_status,
                f"Collection “{collection['name']}”: {len(collection['map_keys'])} of "
                f"{len(collection['hashes'])} hashes resolved in this scan, "
                f"{len(collection['missing_hashes'])} missing.",
            )
        self._restart_filters()
        self._update_summary()

    def _add_collection_clicked(self):
        if self._shutting_down:
            return
        index = self.collection_combo.currentIndex()
        data = self.collection_combo.itemData(index)
        if data is None:
            _set_single_line_status(self.collection_status, "Choose a collection to add first.")
            return
        collection = self._collections[data]
        newly = self._model.set_checked_keys(collection["map_keys"], True)
        _set_single_line_status(
            self.collection_status,
            f"Added collection “{collection['name']}”: {len(collection['map_keys'])} maps available "
            f"in this scan ({newly} newly selected), {len(collection['missing_hashes'])} collection "
            "hashes missing from the scan.",
        )
        self._update_summary()

    # --------------------------------------------------------------- summary
    def _update_summary(self):
        selected = list(self._model.selected_records)
        if not selected:
            _set_single_line_status(self.summary_label, "No difficulties selected.")
        else:
            votes = overrides = 0
            mapsets = set()
            for record in selected:
                key = picker_map_key(record)
                if key in self._model.state.votes:
                    votes += 1
                if self._model.state.overrides.get(key) is not None:
                    overrides += 1
                mapsets.add(mapset_identity(record))
            text = f"Selected {len(selected)} difficulties in {len(mapsets)} mapsets"
            if votes:
                text += f" · community votes fetched for {votes}"
            if overrides:
                text += f" · {overrides} tag overrides"
            _set_single_line_status(self.summary_label, text + ".")
        self._refresh_buttons()

    def _refresh_buttons(self):
        scanning = self._scan_thread is not None
        api_busy = self._api_thread is not None
        idle = not self._shutting_down
        selected = len(self._model.selected_keys)
        self.refresh_button.setEnabled(idle and not scanning and bool(self._source_path))
        self.refresh_button.setText("Scanning…" if scanning else "Refresh")
        self.add_collection_button.setEnabled(idle and not scanning and bool(self._collections))
        self.import_button.setEnabled(
            idle and selected > 0 and not scanning and not api_busy and self._source_matches_catalog())
        self.fetch_tags_button.setEnabled(idle and selected > 0 and not api_busy and not scanning)
        self.fetch_tags_button.setText(
            "Fetching…" if api_busy else "Fetch community tags / status")

    # -------------------------------------------------------------- osu! API
    def _default_client_factory(self):
        """API client bound to this dialog's credential store (OS keyring default)."""
        return osu_api.OsuApiClient(credential_store=self._credential_store)

    def _fetch_votes_clicked(self):
        if self._api_thread is not None or self._shutting_down:
            return
        selected = list(self._model.selected_records)
        if not selected:
            _set_single_line_status(self.message_label, "Select at least one difficulty before fetching community tags/status.")
            return
        targets = [record for record in selected
                   if _safe_id(record.get("set_id")) > 0 or _safe_id(record.get("map_id")) > 0]
        if not targets:
            _set_single_line_status(
                self.message_label,
                "The selected difficulties have no online beatmap IDs, so community tags/status cannot be "
                "fetched for them; add tag overrides manually instead.",
            )
            return
        factory = self._client_factory or self._default_client_factory

        def operation(cancel):
            return _fetch_votes(factory, targets, cancel)

        self._api_thread = _WorkerThread(operation)
        self._votes_context = (self._scanned_source, self._catalog_generation)
        _set_single_line_status(
            self.message_label,
            f"Fetching community tags and status for {len(targets)} selected difficulties…",
        )
        self._refresh_buttons()
        _run_off_thread(self._api_thread, self._on_votes_finished)

    def _on_votes_finished(self):
        thread = self._api_thread
        if thread is None:
            return
        self._api_thread = None
        votes_context = self._votes_context
        self._votes_context = None
        if not self._shutting_down:
            if votes_context != (self._scanned_source, self._catalog_generation):
                _set_single_line_status(
                    self.message_label,
                    "Ignored stale community tag/status response after library rescan.",
                )
            elif thread.was_cancelled:
                _set_single_line_status(self.message_label, "Community tag/status fetch cancelled.")
            elif thread.error is not None:
                if thread.error_is_auth:
                    _set_single_line_status(
                        self.message_label,
                        "Sign in with osu! or configure osu! API OAuth credentials on the "
                        f"Training → Dataset tab ({thread.error})",
                    )
                else:
                    _set_single_line_status(self.message_label, f"Community tag/status fetch failed: {thread.error}")
            else:
                self._merge_votes(thread.result or {})
                self.tags_fetched.emit()
        self._refresh_buttons()

    def _merge_votes(self, result):
        self._tag_names.update(result.get("tag_names") or {})
        self._model.set_tag_dictionary(self._tag_names)
        by_map_id = result.get("by_map_id") or {}
        by_checksum = result.get("by_checksum") or {}
        votes_by_key, statuses_by_key = {}, {}
        for key, record in zip(self._model.prepared.keys, self._model.prepared.records):
            fetched = by_map_id.get(_safe_id(record.get("map_id")))
            if fetched is None:
                checksum = str(record.get("md5") or "").strip().casefold()
                fetched = by_checksum.get(checksum) if checksum else None
            if fetched is None:
                continue
            votes = [dict(entry) for entry in (fetched.get("top_tag_ids") or [])
                     if isinstance(entry, dict)]
            for entry in votes:
                if not entry.get("tag_name"):
                    name = self._tag_names.get(entry.get("tag_id"))
                    if name:
                        entry["tag_name"] = name
            votes_by_key[key] = {
                "beatmap_id": fetched.get("beatmap_id"),
                "beatmapset_id": fetched.get("beatmapset_id"),
                "top_tag_ids": votes,
            }
            statuses_by_key[key] = fetched
        self._model.set_votes(votes_by_key)
        self._model.set_statuses(statuses_by_key)
        errors = result.get("errors") or []
        status = (f"Fetched community tags and status: {len(votes_by_key)} of "
                  f"{len(self._model.prepared.records)} scanned difficulties "
                  f"matched ({len(errors)} request errors).")
        if errors:
            status += " " + str(errors[0])
        _set_single_line_status(self.message_label, status)
        self._update_summary()

    # ---------------------------------------------------------------- result
    def picker_result(self) -> dict:
        """Return the request fields the Training page stores for the import."""
        selected = list(self._model.selected_records)
        source_type, source_path = self._scanned_source or self._current_source()
        lazer = source_type == "lazer"
        mapsets = {mapset_identity(record) for record in selected}
        # Lazer blob paths are hash-store internals: report them as "not
        # specified" (None) instead of an explicit empty selection, and name
        # the difficulties by their osu! MD5 checksums on every source kind.
        checksums = [str(record.get("md5")) for record in selected if record.get("md5")]
        return {
            "source_type": source_type,
            "source_path": source_path,
            "selected_paths": (None if lazer
                               else [str(record.get("path")) for record in selected
                                     if record.get("path")]),
            "selected_checksums": checksums or None,
            "metadata_overrides": self._model.metadata_overrides(),
            "status_metadata": self._model.status_metadata(),
            "tags_metadata": self._build_tags_metadata(selected),
            "map_count": len(selected),
            "mapset_count": len(mapsets),
        }

    def _build_tags_metadata(self, selected):
        """Importer tags payload for dataset tags.json; None until tags were fetched.

        The importer requires the normalized ``GET /api/v2/tags`` dictionary
        shape (a non-empty "tags" list of ``{"id", "name"}`` objects) and
        publishes the payload verbatim; the per-difficulty extras below ride
        along for the Training page and the tokenizer's id -> name joins.
        """
        state = self._model.state
        if not self._tag_names or not any(
                picker_map_key(record) in state.votes
                or picker_map_key(record) in state.overrides
                for record in selected):
            return None
        beatmaps = {}
        for record in selected:
            md5 = str(record.get("md5") or "").strip().casefold()
            if not md5:
                continue
            key = picker_map_key(record)
            votes = state.votes.get(key)
            override = state.overrides.get(key)
            # Only difficulties with fetched votes or an explicit (non-null)
            # override carry per-difficulty facts; a null "api" reset with no
            # fetched votes would have to claim top_tag_ids: [], which would
            # misreport "the API has no votes" for a map never queried, so it
            # contributes no beatmap entry (its reset lives solely in
            # metadata_overrides).
            if votes is None and override is None:
                continue
            beatmaps[md5] = {
                "beatmap_id": (votes or {}).get("beatmap_id") or _safe_id(record.get("map_id")) or None,
                "beatmapset_id": (votes or {}).get("beatmapset_id") or _safe_id(record.get("set_id")) or None,
                "top_tag_ids": [dict(entry) for entry in (votes or {}).get("top_tag_ids", [])],
                "user_tag_overrides": None if override is None else list(override),
                "mapper_tags": [str(tag) for tag in (record.get("tags") or ())],
            }
        if not beatmaps:
            return None
        return {
            "version": 1,
            "tags": [{"id": int(tag_id), "name": str(name)}
                     for tag_id, name in sorted(self._tag_names.items())],
            "tag_names": {str(tag_id): name for tag_id, name in self._tag_names.items()},
            "beatmaps": beatmaps,
        }

    # ---------------------------------------------------------------- import
    def _import_clicked(self):
        if not self._model.selected_keys:
            _set_single_line_status(self.message_label, "Select at least one difficulty to import.")
            return
        if not self._source_matches_catalog():
            _set_single_line_status(self.message_label, "The library source changed; scan it again before importing.")
            self._refresh_buttons()
            return
        self.accept()
