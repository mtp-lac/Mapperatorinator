"""Standalone model/view contracts for the dataset picker.

Prepare immutable catalog data in a worker, then pass it to DatasetPickerModel
on the GUI thread. Dialog workers, debounce timers, and source lifetimes remain
owned by the dialog; this module does not start threads or perform I/O.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
import re
from types import MappingProxyType

from PyQt6.QtCore import QAbstractItemModel, QModelIndex, QSortFilterProxyModel, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont

from desktop import training_library

__all__ = ["DatasetPickerModel", "MembershipFilterProxy", "PickerState", "PickerMatches",
           "PreparedPickerData", "prepare_picker_data", "match_picker_data",
           "picker_map_key", "ROLE_MAP", "ROLE_GROUP"]

ROLE_MAP = Qt.ItemDataRole.UserRole
ROLE_GROUP = Qt.ItemDataRole.UserRole + 1
_HEADERS = ("Difficulty", "Mapper tags", "Community votes", "Tag overrides")


@dataclass(frozen=True)
class _Record(Mapping):
    """Immutable snapshot accepting both mapping and catalog attribute reads."""

    _values: Mapping

    def __init__(self, values):
        object.__setattr__(self, "_values", MappingProxyType(
            {key: _freeze(value) for key, value in values.items()}))

    def __getitem__(self, key):
        return self._values[key]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __getattr__(self, name):
        try:
            return self._values[name]
        except KeyError:
            raise AttributeError(name) from None


def _freeze(value):
    if isinstance(value, Mapping):
        return _Record(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def picker_map_key(item) -> str:
    """Use the dialog's checksum/path identity without importing its widgets."""
    get = item.get if isinstance(item, Mapping) else lambda name: getattr(item, name, None)
    md5 = str(get("md5") or "").strip().casefold()
    if md5:
        return f"md5:{md5}"
    path = get("path") or get("file")
    if path:
        return f"path:{path}"
    guid = get("beatmap_guid")
    if guid:
        return f"guid:{get('source_root') or ''}:{guid}"
    raise ValueError("A picker difficulty needs a checksum, path, or beatmap GUID.")


@dataclass(frozen=True)
class _Group:
    identity: tuple[str, ...]
    rows: tuple[int, ...]


@dataclass(frozen=True)
class PreparedPickerData:
    """One immutable worker result, shared by search and the installed model."""

    records: tuple[_Record, ...]
    keys: tuple[str, ...]
    groups: tuple[_Group, ...]
    locations: Mapping


def _raise_if_cancelled(cancel):
    if cancel is not None and cancel():
        raise training_library.ScanCancelled("Picker operation cancelled.")


def prepare_picker_data(maps, *, cancel=None) -> PreparedPickerData:
    """Snapshot and group rows once, retaining the first row for duplicate keys."""
    _raise_if_cancelled(cancel)
    records, keys, groups, locations = [], [], {}, {}
    for item in maps:
        _raise_if_cancelled(cancel)
        values = dict(item) if isinstance(item, Mapping) else item.to_dict()
        record = _Record(values)
        key = picker_map_key(record)
        if key in locations:
            continue
        identity = training_library.mapset_identity(record)
        if identity not in groups:
            groups[identity] = []
        locations[key] = (identity, len(groups[identity]))
        groups[identity].append(len(records))
        records.append(record)
        keys.append(key)
    _raise_if_cancelled(cancel)
    identities = {identity: index for index, identity in enumerate(groups)}
    return PreparedPickerData(
        tuple(records), tuple(keys),
        tuple(_Group(identity, tuple(rows)) for identity, rows in groups.items()),
        MappingProxyType({key: (identities[identity], row)
                          for key, (identity, row) in locations.items()}),
    )


@dataclass
class PickerState:
    """Dialog-owned selection/metadata state, independent of view indexes."""

    checked_keys: set[str] = field(default_factory=set)
    overrides: dict = field(default_factory=dict)
    votes: dict = field(default_factory=dict)
    tag_names: dict[int, str] = field(default_factory=dict)
    statuses: dict = field(default_factory=dict)


class DatasetPickerModel(QAbstractItemModel):
    """Two-level tree using integer indexes; no per-row Qt item allocation."""

    selectionChanged = pyqtSignal()
    overrideChanged = pyqtSignal(str)
    editRejected = pyqtSignal(str)

    def __init__(self, prepared: PreparedPickerData, parent=None, *, state=None):
        super().__init__(parent)
        self._prepared = prepared
        self.state = state if state is not None else PickerState()
        self._prune_state()

    def _prune_state(self):
        self.state.checked_keys.intersection_update(self._prepared.locations)
        self.state.overrides = {key: value for key, value in self.state.overrides.items()
                                if key in self._prepared.locations}
        self.state.votes = {key: value for key, value in self.state.votes.items()
                            if key in self._prepared.locations}
        self.state.statuses = {key: value for key, value in self.state.statuses.items()
                               if key in self._prepared.locations}
        self._checked_counts = [0] * len(self._prepared.groups)
        for key in self.state.checked_keys:
            self._checked_counts[self._prepared.locations[key][0]] += 1

    def install(self, prepared: PreparedPickerData, *, preserve_state=True):
        """Install one completed worker result; source changes must clear state.

        The owner must establish matching source identity before requesting
        preservation. A catalog object alone does not prove same-root freshness.
        """
        previous = self.selected_keys
        self.beginResetModel()
        self._prepared = prepared
        if not preserve_state:
            self.state = PickerState()
        self._prune_state()
        self.endResetModel()
        removed = previous - self.selected_keys
        if removed:
            self.selectionChanged.emit()
        return removed

    @property
    def selected_records(self):
        return tuple(record for key, record in zip(self._prepared.keys, self._prepared.records)
                     if key in self.state.checked_keys)

    @property
    def selected_mapset_count(self):
        return sum(count > 0 for count in self._checked_counts)

    @property
    def selected_keys(self):
        return frozenset(self.state.checked_keys)

    def index_for_key(self, key, column=0):
        location = self._prepared.locations.get(key)
        if location is None:
            return QModelIndex()
        group, row = location
        return self.index(row, column, self.index(group, 0))

    def set_checked_keys(self, keys, checked=True):
        """Apply one bulk selection and emit bounded per-group notifications."""
        changed = {}
        for key in set(keys).intersection(self._prepared.locations):
            if (key in self.state.checked_keys) == bool(checked):
                continue
            group, row = self._prepared.locations[key]
            if checked:
                self.state.checked_keys.add(key)
            else:
                self.state.checked_keys.discard(key)
            self._checked_counts[group] += 1 if checked else -1
            changed.setdefault(group, []).append(row)
        for group, rows in changed.items():
            parent = self.index(group, 0)
            self.dataChanged.emit(self.index(min(rows), 0, parent),
                                  self.index(max(rows), 0, parent),
                                  [Qt.ItemDataRole.CheckStateRole])
            self.dataChanged.emit(parent, parent, [Qt.ItemDataRole.CheckStateRole])
        if changed:
            self.selectionChanged.emit()
        return sum(len(rows) for rows in changed.values())

    def set_tag_dictionary(self, tag_names):
        self.state.tag_names = dict(tag_names)

    def set_votes(self, votes_by_key):
        """Install explicit successful API responses, including empty votes."""
        for key, payload in votes_by_key.items():
            if key not in self._prepared.locations:
                continue
            self.state.votes[key] = _Record(payload)
            index = self.index_for_key(key, 2)
            self.dataChanged.emit(index, index, [Qt.ItemDataRole.DisplayRole])

    def set_statuses(self, statuses_by_key):
        """Install successful status records; omitted keys keep prior results.

        Unknown fields remain unknown for the importer's saved-status fallback.
        Even an all-unknown record distinguishes a success from a failed fetch.
        """
        for key, payload in statuses_by_key.items():
            if key in self._prepared.locations:
                self.state.statuses[key] = _Record({
                    name: payload.get(name) for name in
                    ("status", "ranked", "beatmapset_status", "beatmapset_ranked")
                })

    def status_metadata(self):
        """Detached, selected-only fetched status records keyed by local MD5."""
        return {key[4:]: dict(self.state.statuses[key]) for key in self._prepared.keys
                if key in self.state.checked_keys and key.startswith("md5:")
                and key in self.state.statuses}

    def metadata_overrides(self):
        """Selected-only importer patches; key presence preserves null resets."""
        result = {}
        for key in self._prepared.keys:
            if key not in self.state.checked_keys or not key.startswith("md5:"):
                continue
            patch = {}
            if key in self.state.votes:
                votes = self.state.votes[key].get("top_tag_ids") or ()
                pairs = [(vote.get("tag_id"), vote.get("count")) for vote in votes
                         if isinstance(vote.get("tag_id"), int)
                         and isinstance(vote.get("count"), int)]
                patch["TopTagIds"] = [tag_id for tag_id, count in pairs]
                patch["TopTagCounts"] = [count for tag_id, count in pairs]
            if key in self.state.overrides:
                override = self.state.overrides[key]
                patch["UserTagOverrides"] = None if override is None else list(override)
            if patch:
                result[key[4:]] = patch
        return result

    def _edit_override(self, key, value):
        text = str(value).strip()
        if text.casefold() in ("", "api"):
            override = None
        elif text.casefold() in ("-", "none"):
            override = ()
        else:
            ids = []
            for token in filter(None, re.split(r"[,\s]+", text)):
                if not re.fullmatch(r"[0-9]+", token) or int(token) <= 0:
                    self.editRejected.emit(f"'{token}' is not a positive numeric tag ID.")
                    return False
                number = int(token)
                if self.state.tag_names and number not in self.state.tag_names:
                    self.editRejected.emit(f"Tag ID {number} is not in the tag dictionary.")
                    return False
                ids.append(number)
            override = tuple(ids)
        self.state.overrides[key] = override
        index = self.index_for_key(key, 3)
        self.dataChanged.emit(index, index, [Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole])
        self.overrideChanged.emit(key)
        return True

    def flags(self, index):
        location = self._location(index)
        if location is None:
            return Qt.ItemFlag.NoItemFlags
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if index.column() == 0:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        if location[1] is not None and index.column() == 3:
            flags |= Qt.ItemFlag.ItemIsEditable
        return flags

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        location = self._location(index)
        if location is None:
            return False
        if role == Qt.ItemDataRole.EditRole and index.column() == 3 and location[1] is not None:
            return self._edit_override(self._prepared.keys[location[1]], value)
        if index.column() != 0 or role != Qt.ItemDataRole.CheckStateRole:
            return False
        try:
            target = Qt.CheckState(value) == Qt.CheckState.Checked
        except (ValueError, TypeError):
            return False
        group, row = location
        keys = (self._prepared.keys[item] for item in self._prepared.groups[group].rows) \
            if row is None else (self._prepared.keys[row],)
        self.set_checked_keys(keys, target)
        return True

    @property
    def prepared(self):
        return self._prepared

    def columnCount(self, parent=QModelIndex()):
        return len(_HEADERS)

    def rowCount(self, parent=QModelIndex()):
        if not parent.isValid():
            return len(self._prepared.groups)
        if parent.model() is not self or parent.column() != 0 or parent.internalId() != 0:
            return 0
        if not 0 <= parent.row() < len(self._prepared.groups):
            return 0
        return len(self._prepared.groups[parent.row()].rows)

    def index(self, row, column, parent=QModelIndex()):
        if not 0 <= column < len(_HEADERS) or not 0 <= row < self.rowCount(parent):
            return QModelIndex()
        return self.createIndex(row, column, parent.row() + 1 if parent.isValid() else 0)

    def parent(self, index):
        if not index.isValid() or index.model() is not self or index.internalId() == 0:
            return QModelIndex()
        group = index.internalId() - 1
        if not 0 <= group < len(self._prepared.groups):
            return QModelIndex()
        return self.createIndex(group, 0, 0)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            if 0 <= section < len(_HEADERS):
                return _HEADERS[section]
        return None

    def _location(self, index):
        if not index.isValid() or index.model() is not self:
            return None
        group = index.row() if index.internalId() == 0 else index.internalId() - 1
        if not 0 <= group < len(self._prepared.groups):
            return None
        if index.internalId() == 0:
            return group, None
        rows = self._prepared.groups[group].rows
        if not 0 <= index.row() < len(rows):
            return None
        return group, rows[index.row()]

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        location = self._location(index)
        if location is None:
            return None
        group, row = location
        if role == ROLE_GROUP:
            return row is None
        if role == ROLE_MAP:
            return self._prepared.keys[row] if row is not None else None
        if role == Qt.ItemDataRole.CheckStateRole and index.column() == 0:
            count = self._checked_counts[group]
            if row is not None:
                return (Qt.CheckState.Checked if self._prepared.keys[row] in self.state.checked_keys
                        else Qt.CheckState.Unchecked)
            if count == 0:
                return Qt.CheckState.Unchecked
            return (Qt.CheckState.Checked if count == len(self._prepared.groups[group].rows)
                    else Qt.CheckState.PartiallyChecked)
        if role == Qt.ItemDataRole.ToolTipRole and row is not None and index.column() == 0:
            record = self._prepared.records[row]
            objects = training_library.beatmap_object_count(record)
            bpm = training_library.beatmap_bpm(record)
            return "\n".join((
                " – ".join(str(record.get(name) or "") for name in ("artist", "title")),
                f"{record.get('mode_name') or '?'} · "
                f"{'unknown' if objects is None else objects} objects · "
                f"BPM {'unknown' if bpm is None else format(bpm, 'g')}",
                f"MD5 {record.get('md5') or 'unknown'}",
                str(record.get("path") or ""),
            ))
        if role == Qt.ItemDataRole.FontRole and row is None:
            font = QFont()
            font.setBold(True)
            return font
        if role == Qt.ItemDataRole.ForegroundRole:
            if row is None and index.column() == 1:
                return QColor("#9ba3b6")
            if row is not None and index.column() in (1, 2):
                return QColor("#b8c0d4")
            return None
        if role not in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return None
        if role == Qt.ItemDataRole.EditRole and (row is None or index.column() != 3):
            return None
        if row is None:
            record = self._prepared.records[self._prepared.groups[group].rows[0]]
            if index.column() == 0:
                heading = " – ".join(str(record.get(name)) for name in ("artist", "title")
                                     if record.get(name))
                heading = heading or Path(str(record.get("folder") or "Mapset")).name
                creator = record.get("creator")
                return f"{heading} ({creator})" if creator else heading
            if index.column() == 1:
                set_id = record.get("set_id")
                return f"set {set_id}" if isinstance(set_id, int) and set_id > 0 else ""
            return ""
        record = self._prepared.records[row]
        if index.column() == 0:
            return str(record.get("version") or record.get("file") or "")
        if index.column() == 1:
            return " ".join(str(tag) for tag in (record.get("tags") or ()))
        key = self._prepared.keys[row]
        if index.column() == 2:
            fetched = self.state.votes.get(key)
            if fetched is None:
                return ""
            votes = fetched.get("top_tag_ids") or ()
            if not votes:
                return "no votes"
            parts = [f"{vote.get('tag_name') or 'tag ' + str(vote.get('tag_id'))} "
                     f"×{vote.get('count', 0)}" for vote in votes[:5]]
            extra = len(votes) - 5
            return ", ".join(parts) + (f" (+{extra} more)" if extra > 0 else "")
        override = self.state.overrides.get(key)
        if override is None:
            return ""
        return ", ".join(str(tag_id) for tag_id in override) if override else "-"


@dataclass(frozen=True)
class PickerMatches:
    """Worker result tied to both its exact catalog and query generation."""

    prepared: PreparedPickerData
    generation: int
    keys: frozenset[str]
    groups: frozenset[int]


def match_picker_data(prepared, query="", filters=None, *, collection_keys=None,
                      generation=0, cancel=None) -> PickerMatches:
    """Run existing search semantics off-thread; the proxy only checks membership."""
    options = dict(filters or {})
    training_library.search_maps([], query, options)
    limit = options.pop("limit", None)
    collection = None if collection_keys is None else frozenset(collection_keys)

    def candidates():
        for index, (key, record) in enumerate(zip(prepared.keys, prepared.records)):
            if index % 256 == 0:
                _raise_if_cancelled(cancel)
            if collection is None or key in collection:
                yield record

    pending = candidates()
    keys = set()
    while True:
        _raise_if_cancelled(cancel)
        batch = tuple(islice(pending, 256))
        if not batch:
            break
        for record in training_library.search_maps(batch, query, options):
            keys.add(picker_map_key(record))
            if limit is not None and len(keys) >= limit:
                break
        if limit is not None and len(keys) >= limit:
            break
    _raise_if_cancelled(cancel)
    return PickerMatches(prepared, generation, frozenset(keys),
                         frozenset(prepared.locations[key][0] for key in keys))


class MembershipFilterProxy(QSortFilterProxyModel):
    """Accept precomputed matches, never rerun search predicates during painting.

    Begin a query as soon as its input changes, before the debounce timer starts.
    The owner must finish/flush that request before a visible-only bulk action.
    Old query results and results prepared for a replaced catalog are rejected.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._matches = None
        self._generation = 0
        self._pending = False
        self.setDynamicSortFilter(False)

    def setSourceModel(self, model):
        if model is not None and not isinstance(model, DatasetPickerModel):
            raise TypeError("The picker proxy requires a DatasetPickerModel.")
        previous = self.sourceModel()
        if previous is not None:
            previous.modelReset.disconnect(self._source_reset)
        self._matches = None
        self._pending = False
        self._generation += 1
        super().setSourceModel(model)
        if model is not None:
            model.modelReset.connect(self._source_reset)

    def _source_reset(self):
        self.reset_filter()

    def reset_filter(self):
        """Drop all filtering immediately: no pending query, every row visible.

        Bumping the generation also invalidates any in-flight query result,
        which can no longer be accepted.
        """
        self._generation += 1
        self._matches = None
        self._pending = False
        self.invalidateFilter()

    def begin_query(self):
        """Invalidate older results immediately, including during debounce."""
        self._generation += 1
        self._pending = True
        return self._generation

    def apply_matches(self, matches: PickerMatches):
        model = self.sourceModel()
        if model is None or matches.prepared is not model.prepared \
                or matches.generation != self._generation:
            return False
        self._matches = matches
        self._pending = False
        self.invalidateFilter()
        return True

    @property
    def visible_keys(self):
        if self._pending:
            raise RuntimeError("Finish the current picker query before selecting visible maps.")
        model = self.sourceModel()
        if model is None:
            return frozenset()
        return self._matches.keys if self._matches is not None else frozenset(model.prepared.keys)

    def select_visible(self, checked=True):
        keys = self.visible_keys
        model = self.sourceModel()
        return model.set_checked_keys(keys, checked) if model is not None else 0

    def filterAcceptsRow(self, source_row, source_parent):
        if self._matches is None:
            return True
        if not source_parent.isValid():
            return source_row in self._matches.groups
        model = self.sourceModel()
        key = model.data(model.index(source_row, 0, source_parent), ROLE_MAP)
        return key in self._matches.keys
