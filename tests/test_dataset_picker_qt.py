"""Dataset picker Qt tests: mocked scans and API client, no network, no keyring.

Dialog assertions target the installed DatasetPickerModel/MembershipFilterProxy
contracts (roles, indexes, state, visible keys) rather than tree widgets; the
model/view contracts themselves are covered in test_dataset_picker_model_qt.py.
"""

import os
import time
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import yaml
from PyQt6.QtCore import QEventLoop, Qt, QTimer
from PyQt6.QtGui import QPalette
from PyQt6.QtWidgets import QApplication, QDialog, QStyleOptionViewItem

from desktop import dataset_picker
from desktop.app import STYLE, MainWindow, apply_desktop_theme, dark_palette
from desktop.dataset_picker import DatasetPickerDialog
from desktop.dataset_picker_model import ROLE_MAP
from desktop.osu_api import CLIENT_ID_KEY, CLIENT_SECRET_KEY, InMemoryCredentialStore, OsuApiError, OsuAuthError
from desktop.training_library import LibraryCatalog, LocalBeatmap, LocalCollection, ScanSkipped
from desktop.training_page import TrainingPage

APP = QApplication.instance() or QApplication([])
APP.setApplicationName("Mapperatorinator Dataset Picker Tests")

MD5_A = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
MD5_B = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
MD5_C = "cccccccccccccccccccccccccccccccc"
MD5_D = "dddddddddddddddddddddddddddddddd"
MISSING_HASH = "0123456789abcdef0123456789abcdef"


def _map(path, md5, *, version="Insane", title="Song", artist="Artist", creator="Mapper",
         set_id=100, map_id=1000, tags=("mapper", "unrelated"), mode_name="osu"):
    folder = f"C:/lib/{set_id} {artist} - {title}"
    return {
        "path": path, "folder": folder, "file": os.path.basename(path), "md5": md5,
        "set_id": set_id, "map_id": map_id, "title": title, "title_unicode": "",
        "artist": artist, "artist_unicode": "", "creator": creator, "version": version,
        "source": "", "tags": list(tags), "mode": 0, "mode_name": mode_name,
        "audio": "audio.mp3", "bpm": 180.0, "hp": 5.0, "cs": 4.0, "od": 8.0, "ar": 9.0,
        "circles": 500, "sliders": 100, "spinners": 2, "first_object_ms": 0,
        "last_object_ms": 60000, "hit_length": 60, "preview_time": -1,
    }


MAP_A = _map("C:/lib/100/insane.osu", MD5_A, version="Insane", set_id=100, map_id=1000)
MAP_B = _map("C:/lib/100/easy.osu", MD5_B, version="Easy", set_id=100, map_id=1001)
MAP_C = _map("C:/lib/200/other.osu", MD5_C, version="Extra", title="Other Song",
             artist="Other Artist", set_id=200, map_id=2000)
MAP_NO_ID = _map("C:/lib/300/local.osu", MD5_D, version="Local", title="Local Song",
                 artist="Local Artist", set_id=-1, map_id=-1)

CATALOG = {
    "maps": [MAP_A, MAP_B, MAP_C, MAP_NO_ID],
    "collections": [{
        "name": "Favourites", "hashes": [MD5_A, MD5_C, MISSING_HASH],
        "maps": [MAP_A, MAP_C], "missing_hashes": [MISSING_HASH],
    }],
    "skipped": [{"path": "C:/lib/broken.osu", "reason": "could not read beatmap: bad"}],
}


class FakeClient:
    """Offline osu! API double with normalized-shaped payloads."""

    def fetch_tags(self):
        return {"tag_types": [], "tags": [
            {"id": 12, "name": "aim", "description": "aim tags", "tag_type_id": 1},
            {"id": 34, "name": "speed", "description": "speed tags", "tag_type_id": 1},
        ]}

    def fetch_beatmapset(self, set_id, tag_dictionary=None, include_raw=False):
        names = tag_dictionary or {}
        payload = {
            "id": set_id, "title": "Song", "artist": "Artist", "creator": "Mapper",
            "tags": "mapper unrelated", "status": "ranked", "ranked": 1,
            "beatmaps": [
                {"id": 1000, "beatmapset_id": set_id, "mode": "osu", "version": "Insane",
                 "difficulty_rating": 4.2, "status": "pending", "ranked": 0,
                 "top_tag_ids": [{"tag_id": 12, "count": 7, "tag_name": names.get(12)},
                                 {"tag_id": 34, "count": 2, "tag_name": names.get(34)}]},
                {"id": 1001, "beatmapset_id": set_id, "mode": "osu", "version": "Easy",
                 "difficulty_rating": 2.1, "status": "loved", "ranked": 4,
                 "top_tag_ids": []},
            ],
        }
        if include_raw:
            payload["raw"] = {"beatmaps": [{"id": 1000, "checksum": MD5_A},
                                           {"id": 1001, "checksum": MD5_B}]}
        return payload


def _wait(signal, timeout=5000):
    """Run the event loop until ``signal`` fires or the watchdog elapses."""
    loop = QEventLoop()
    signal.connect(loop.quit)
    QTimer.singleShot(timeout, loop.quit)
    loop.exec()


def _spin_until(condition, timeout=5000):
    deadline = time.monotonic() + timeout / 1000
    while time.monotonic() < deadline:
        if condition():
            return True
        APP.processEvents()
        time.sleep(0.01)
    return False


def _visible_difficulties(dialog):
    """Difficulty keys the membership proxy currently lets through."""
    proxy = dialog._proxy
    keys = set()
    for group in range(proxy.rowCount()):
        parent = proxy.index(group, 0)
        for row in range(proxy.rowCount(parent)):
            keys.add(proxy.data(proxy.index(row, 0, parent), ROLE_MAP))
    return keys


def _check_state(dialog, map_dict):
    return dialog._model.data(dialog._model.index_for_key(dataset_picker._map_key(map_dict)),
                              Qt.ItemDataRole.CheckStateRole)


class PickerDialogTests(unittest.TestCase):
    def setUp(self):
        self.store = InMemoryCredentialStore()
        self._dialogs = []
        self.dialog = self._make(scan_function=lambda source_type, path, cancel: CATALOG)

    def tearDown(self):
        for dialog in self._dialogs:
            dialog.shutdown()
            dialog.deleteLater()
        APP.processEvents()

    def _make(self, **kwargs):
        kwargs.setdefault("credential_store", self.store)
        kwargs.setdefault("initial_source_path", "C:/lib")
        kwargs.setdefault("auto_scan", False)
        dialog = DatasetPickerDialog(**kwargs)
        self._dialogs.append(dialog)
        return dialog

    def _scan(self, dialog=None):
        dialog = dialog or self.dialog
        dialog.rescan(force_refresh=False)
        if dialog._scan_thread is not None:
            _wait(dialog.scan_finished)
        self.assertIsNone(dialog._scan_thread)

    def _item_for(self, map_dict, dialog=None):
        dialog = dialog or self.dialog
        return dialog._model.index_for_key(dataset_picker._map_key(map_dict))

    def _check(self, map_dict, dialog=None):
        dialog = dialog or self.dialog
        dialog._model.setData(self._item_for(map_dict, dialog),
                              Qt.CheckState.Checked, Qt.ItemDataRole.CheckStateRole)

    def _edit_override(self, map_dict, text, dialog=None):
        dialog = dialog or self.dialog
        dialog._model.setData(self._item_for(map_dict, dialog).siblingAtColumn(3),
                              text, Qt.ItemDataRole.EditRole)

    def _display(self, map_dict, column, dialog=None):
        dialog = dialog or self.dialog
        return dialog._model.data(self._item_for(map_dict, dialog).siblingAtColumn(column),
                                  Qt.ItemDataRole.DisplayRole)

    def test_scan_populates_tree_with_mapsets_difficulties_and_skipped_count(self):
        self._scan()
        model = self.dialog._model
        self.assertEqual(model.rowCount(), 3)
        self.assertEqual(model.rowCount(model.index(0, 0)), 2)
        self.assertIn("4 difficulties", self.dialog.scan_status.text())
        self.assertIn("1 files skipped", self.dialog.scan_status.text())
        self.assertFalse(self.dialog.import_button.isEnabled())
        self.assertIn("No difficulties selected", self.dialog.summary_label.text())
        # The community votes column stays empty until an explicit fetch.
        self.assertEqual(self._display(MAP_A, 2), "")
        self.assertEqual(self._display(MAP_A, 1), "mapper unrelated")

    def test_realm_guid_groups_checks_and_counts_ignore_per_difficulty_metadata(self):
        first = {**MAP_A, "source_type": "lazer", "source_root": "D:/osu", "folder": "D:/osu",
                 "set_guid": "a" * 32, "set_id": -1}
        second = {**MAP_B, "source_type": "lazer", "source_root": "D:/osu", "folder": "D:/osu",
                  "set_guid": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", "set_id": -1,
                  "title": "Guest title", "artist": "Guest artist", "creator": "Guest mapper"}
        third = {**MAP_C, "source_type": "lazer", "source_root": "D:/osu", "folder": "D:/osu",
                 "set_guid": "b" * 32, "set_id": -1}
        dialog = self._make(initial_source_type="lazer", initial_source_path="D:/osu",
                            scan_function=lambda kind, path, cancel: {"maps": [first, second, third]})
        self._scan(dialog)
        model = dialog._model
        self.assertEqual(model.rowCount(), 2)
        self.assertEqual(model.rowCount(model.index(0, 0)), 2)
        model.setData(model.index(0, 0), Qt.CheckState.Checked, Qt.ItemDataRole.CheckStateRole)
        self.assertEqual(dialog.picker_result()["selected_checksums"], [MD5_A, MD5_B])
        self.assertEqual(dialog.picker_result()["mapset_count"], 1)
        self.assertIn("Selected 2 difficulties in 1 mapsets", dialog.summary_label.text())
        dialog.select_visible_button.click()
        self.assertEqual(dialog.picker_result()["mapset_count"], 2)
        self.assertIn("Selected 3 difficulties in 2 mapsets", dialog.summary_label.text())

    def test_realm_records_without_valid_guid_do_not_group_by_online_id(self):
        first = {**MAP_A, "source_type": "lazer", "source_root": "D:/osu", "folder": "D:/osu",
                 "set_guid": "", "set_id": 777}
        second = {**MAP_B, "source_type": "lazer", "source_root": "D:/osu", "folder": "D:/osu",
                  "set_guid": "", "set_id": 777}
        dialog = self._make(initial_source_type="lazer", initial_source_path="D:/osu",
                            scan_function=lambda kind, path, cancel: {"maps": [first, second]})
        self._scan(dialog)
        model = dialog._model
        self.assertEqual(model.rowCount(), 2)
        model.setData(model.index(0, 0), Qt.CheckState.Checked, Qt.ItemDataRole.CheckStateRole)
        self.assertEqual(dialog.picker_result()["selected_checksums"], [MD5_A])
        self.assertEqual(dialog.picker_result()["mapset_count"], 1)

    def test_realm_records_with_malformed_guid_do_not_group(self):
        first = {**MAP_A, "source_type": "lazer", "source_root": "D:/osu", "folder": "D:/osu",
                 "set_guid": "not-a-valid-realm-guid", "set_id": 777}
        second = {**MAP_B, "source_type": "lazer", "source_root": "D:/osu", "folder": "D:/osu",
                  "set_guid": "not-a-valid-realm-guid", "set_id": 777}
        dialog = self._make(initial_source_type="lazer", initial_source_path="D:/osu",
                            scan_function=lambda kind, path, cancel: {"maps": [first, second]})
        self._scan(dialog)
        self.assertEqual(dialog._model.rowCount(), 2)
        dialog.select_visible_button.click()
        self.assertEqual(dialog.picker_result()["mapset_count"], 2)

    def test_stored_total_and_unknown_numbers_are_visible_in_tooltips(self):
        known = {**MAP_A, "total_objects": 417, "bpm": None,
                 "circles": None, "sliders": None, "spinners": None}
        unknown = {**MAP_B, "total_objects": -1, "bpm": float("inf"),
                   "circles": None, "sliders": None, "spinners": None}
        dialog = self._make(scan_function=lambda kind, path, cancel: {"maps": [known, unknown]})
        self._scan(dialog)
        model = dialog._model
        tooltip = model.data(self._item_for(known, dialog), Qt.ItemDataRole.ToolTipRole)
        self.assertIn("417 objects", tooltip)
        self.assertIn("BPM unknown", tooltip)
        tooltip = model.data(self._item_for(unknown, dialog), Qt.ItemDataRole.ToolTipRole)
        self.assertIn("unknown objects", tooltip)
        self.assertIn("BPM unknown", tooltip)
        self.assertNotIn("0 objects", tooltip)
        self.assertNotIn("inf", tooltip)

    def test_mapsets_start_collapsed_and_expansion_controls_work(self):
        self._scan()
        tree = self.dialog.results_tree
        parent = self.dialog._proxy.index(0, 0)
        self.assertFalse(tree.isExpanded(parent), "mapsets start collapsed after a scan")
        self.dialog.expand_button.click()
        self.assertTrue(tree.isExpanded(parent))
        self.dialog.collapse_button.click()
        self.assertFalse(tree.isExpanded(parent))

    def test_search_filters_rows_and_select_visible_respects_visibility(self):
        self._scan()
        self.dialog.search_edit.setText("Insane")
        self.assertTrue(self.dialog._flush_pending_query())
        self.assertEqual(_visible_difficulties(self.dialog), {dataset_picker._map_key(MAP_A)})
        self.dialog.select_visible_button.click()
        self.assertIn("Selected 1 difficulties in 1 mapsets", self.dialog.summary_label.text())
        self.assertTrue(self.dialog.import_button.isEnabled())
        self.dialog.search_edit.setText("")
        self.assertTrue(self.dialog._flush_pending_query())
        self.assertIn(dataset_picker._map_key(MAP_B), _visible_difficulties(self.dialog))
        # Filtering retained the hidden selection; MAP_B itself stays unchecked.
        self.assertEqual(_check_state(self.dialog, MAP_B), Qt.CheckState.Unchecked)
        self.assertEqual(_check_state(self.dialog, MAP_A), Qt.CheckState.Checked)
        self.dialog.clear_button.click()
        self.assertIn("No difficulties selected", self.dialog.summary_label.text())
        self.assertFalse(self.dialog.import_button.isEnabled())

    def test_mapset_checkbox_checks_all_difficulties(self):
        self._scan()
        model = self.dialog._model
        parent = model.index(0, 0)
        model.setData(parent, Qt.CheckState.Checked, Qt.ItemDataRole.CheckStateRole)
        self.assertIn("Selected 2 difficulties in 1 mapsets", self.dialog.summary_label.text())
        model.setData(parent, Qt.CheckState.Unchecked, Qt.ItemDataRole.CheckStateRole)
        self.assertIn("No difficulties selected", self.dialog.summary_label.text())

    def test_collection_filter_add_deduplicates_and_reports_missing(self):
        self._scan()
        index = next(i for i in range(self.dialog.collection_combo.count())
                     if "Favourites" in self.dialog.collection_combo.itemText(i))
        self.dialog.collection_combo.setCurrentIndex(index)
        self.assertTrue(self.dialog._flush_pending_query())
        visible = _visible_difficulties(self.dialog)
        self.assertIn(dataset_picker._map_key(MAP_A), visible)
        self.assertIn(dataset_picker._map_key(MAP_C), visible)
        self.assertNotIn(dataset_picker._map_key(MAP_B), visible)
        self.assertNotIn(dataset_picker._map_key(MAP_NO_ID), visible)
        self.assertIn("1 missing", self.dialog.collection_status.text())
        self.dialog.add_collection_button.click()
        self.assertIn("(2 newly selected)", self.dialog.collection_status.text())
        self.assertIn("1 collection hashes missing", self.dialog.collection_status.text())
        self.assertIn("Selected 2 difficulties in 2 mapsets", self.dialog.summary_label.text())
        self.dialog.add_collection_button.click()
        self.assertIn("(0 newly selected)", self.dialog.collection_status.text())
        self.assertIn("Selected 2 difficulties", self.dialog.summary_label.text())
        self.dialog.collection_combo.setCurrentIndex(0)
        self.assertTrue(self.dialog._flush_pending_query())
        self.assertIn(dataset_picker._map_key(MAP_B), _visible_difficulties(self.dialog))

    def test_result_distinguishes_stable_paths_from_lazer_checksums(self):
        self._scan()
        self.dialog.select_visible_button.click()
        clicked = []
        self.dialog.accepted.connect(lambda: clicked.append(True))
        self.assertEqual(self.dialog._source_type, "stable")
        self.dialog.import_button.click()
        self.assertEqual(clicked, [True])
        self.assertEqual(self.dialog.result(), QDialog.DialogCode.Accepted)
        result = self.dialog.picker_result()
        self.assertEqual(result["source_type"], "stable")
        self.assertEqual(result["selected_paths"],
                         [MAP_A["path"], MAP_B["path"], MAP_C["path"], MAP_NO_ID["path"]])
        self.assertEqual(result["selected_checksums"], [MD5_A, MD5_B, MD5_C, MD5_D])
        self.assertEqual(result["metadata_overrides"], {})
        self.assertEqual(result["status_metadata"], {})
        self.assertIsNone(result["tags_metadata"])
        self.assertEqual(result["map_count"], 4)
        self.assertEqual(result["mapset_count"], 3)
        lazer_dialog = self._make(
            initial_source_type="lazer", initial_source_path="D:/osu",
            scan_function=lambda source_type, path, cancel: CATALOG)
        self._scan(lazer_dialog)
        lazer_dialog.select_visible_button.click()
        lazer = lazer_dialog.picker_result()
        # Lazer blob paths are hash-store internals: reported as not-specified
        # (the import controller reads the lazer storage root directly) with
        # the selection named by checksums instead.
        self.assertEqual(lazer["source_type"], "lazer")
        self.assertEqual(lazer["source_path"], "D:/osu")
        self.assertIsNone(lazer["selected_paths"])
        self.assertEqual(lazer["selected_checksums"], [MD5_A, MD5_B, MD5_C, MD5_D])

    def test_dialog_has_no_duplicate_source_or_oauth_inputs_and_is_maximizable(self):
        self.assertFalse(hasattr(self.dialog, "kind_combo"))
        self.assertFalse(hasattr(self.dialog, "path_edit"))
        self.assertFalse(hasattr(self.dialog, "client_id_edit"))
        self.assertFalse(hasattr(self.dialog, "client_secret_edit"))
        self.assertIn("C:/lib", self.dialog.source_label.text())
        self.assertTrue(bool(self.dialog.windowFlags() & Qt.WindowType.WindowMaximizeButtonHint))
        self.assertGreaterEqual(self.dialog.minimumHeight(), 560)
        self.assertEqual(self.dialog.import_button.text(), "Use selected maps")

    def test_auto_scan_on_open_populates_catalog_without_manual_click(self):
        dialog = self._make(
            initial_source_type="lazer",
            initial_source_path="D:/osu",
            auto_scan=True,
            scan_function=lambda source_type, path, cancel: CATALOG,
        )
        _wait(dialog.scan_finished)
        self.assertEqual(dialog._model.rowCount(), 3)
        self.assertIn("4 difficulties", dialog.scan_status.text())

    def test_collection_filter_keeps_mapsets_collapsed_while_text_search_expands(self):
        self._scan()
        tree = self.dialog.results_tree
        index = next(i for i in range(self.dialog.collection_combo.count())
                     if "Favourites" in self.dialog.collection_combo.itemText(i))
        self.dialog.collection_combo.setCurrentIndex(index)
        self.assertTrue(self.dialog._flush_pending_query())
        self.assertFalse(tree.isExpanded(self.dialog._proxy.index(0, 0)),
                         "collection filter alone should keep mapsets collapsed")
        self.dialog.search_edit.setText("Insane")
        self.assertTrue(self.dialog._flush_pending_query())
        self.assertTrue(tree.isExpanded(self.dialog._proxy.index(0, 0)),
                        "text search should auto-expand matching mapsets")
        self.dialog.search_edit.setText("")
        self.assertTrue(self.dialog._flush_pending_query())
        self.assertFalse(tree.isExpanded(self.dialog._proxy.index(0, 0)))

    def test_status_updates_do_not_change_results_tree_height(self):
        self._scan()
        self.dialog.show()
        APP.processEvents()
        before_height = self.dialog.results_tree.height()
        self.dialog.collection_status.setText("A very long collection status message " * 8)
        self.dialog.message_label.setText("A very long community tag fetch message " * 8)
        APP.processEvents()
        self.assertEqual(self.dialog.results_tree.height(), before_height)

    def test_initial_selection_restores_checked_maps_votes_and_overrides_on_same_source(self):
        first = self._make(
            initial_source_type="lazer",
            initial_source_path="D:/osu",
            initial_tag_names={12: "aim", 34: "speed"},
            scan_function=lambda source_type, path, cancel: CATALOG,
            client_factory=FakeClient,
        )
        self._scan(first)
        self._check(MAP_A, first)
        self._edit_override(MAP_A, "12, 34", first)
        first.fetch_tags_button.click()
        _wait(first.tags_fetched)
        snapshot = first.selection_state()

        reopened = self._make(
            initial_source_type="lazer",
            initial_source_path="D:/osu",
            initial_selection=snapshot,
            scan_function=lambda source_type, path, cancel: CATALOG,
        )
        self._scan(reopened)
        self.assertEqual(reopened.picker_result()["selected_checksums"], [MD5_A])
        self.assertEqual(self._display(MAP_A, 3, reopened), "12, 34")
        self.assertIn("aim ×7", self._display(MAP_A, 2, reopened))
        expected = {"status": "pending", "ranked": 0,
                    "beatmapset_status": "ranked", "beatmapset_ranked": 1}
        self.assertEqual(reopened.picker_result()["status_metadata"], {MD5_A: expected})
        self.assertIn(dataset_picker._map_key(MAP_B), reopened._model.state.statuses)
        snapshot["statuses"][dataset_picker._map_key(MAP_A)]["status"] = "loved"
        self.assertEqual(first.picker_result()["status_metadata"], {MD5_A: expected})
        self.assertEqual(reopened.picker_result()["status_metadata"], {MD5_A: expected})

        different_source = self._make(
            initial_source_type="lazer",
            initial_source_path="D:/other-osu",
            initial_selection=snapshot,
            scan_function=lambda source_type, path, cancel: CATALOG,
        )
        self._scan(different_source)
        self.assertIsNone(different_source.picker_result()["selected_checksums"])
        self.assertEqual(different_source.picker_result()["metadata_overrides"], {})
        self.assertEqual(different_source._model.state.statuses, {})
        self.assertEqual(different_source.picker_result()["status_metadata"], {})

    def test_fetch_community_tags_updates_votes_and_metadata_overrides(self):
        dialog = self._make(
            scan_function=lambda source_type, path, cancel: CATALOG,
            client_factory=FakeClient,
            initial_tag_names={12: "aim", 34: "speed"},
        )
        self._scan(dialog)
        self._check(MAP_A, dialog)
        dialog.fetch_tags_button.click()
        _wait(dialog.tags_fetched)
        votes_text = self._display(MAP_A, 2, dialog)
        self.assertIn("aim ×7", votes_text)
        self.assertIn("speed ×2", votes_text)
        # Votes for both difficulties of the fetched set are displayed, but only
        # the selected difficulty contributes patches to the result.
        self.assertIn("2 of 4 scanned difficulties matched", dialog.message_label.text())
        result = dialog.picker_result()
        self.assertEqual(result["metadata_overrides"][MD5_A],
                         {"TopTagIds": [12, 34], "TopTagCounts": [7, 2]})
        tags_metadata = result["tags_metadata"]
        self.assertIsNotNone(tags_metadata)
        self.assertEqual(tags_metadata["tag_names"], {"12": "aim", "34": "speed"})
        beatmap = tags_metadata["beatmaps"][MD5_A]
        self.assertEqual(beatmap["top_tag_ids"][0], {"tag_id": 12, "count": 7, "tag_name": "aim"})
        self.assertEqual(beatmap["mapper_tags"], ["mapper", "unrelated"])
        self.assertIsNone(beatmap["user_tag_overrides"])
        self.assertEqual(tags_metadata["beatmaps"][MD5_A]["beatmap_id"], 1000)
        self.assertEqual(result["status_metadata"], {MD5_A: {
            "status": "pending", "ranked": 0,
            "beatmapset_status": "ranked", "beatmapset_ranked": 1}})
        self.assertEqual(set(dialog._model.state.statuses),
                         {dataset_picker._map_key(MAP_A), dataset_picker._map_key(MAP_B)})
        self.assertIn("status", dialog.fetch_tags_button.text())
        self.assertIn("selected maps", dialog.fetch_tags_button.toolTip())
        dialog.clear_button.click()
        self.assertEqual(dialog.picker_result()["status_metadata"], {})
        self._check(MAP_B, dialog)
        self.assertEqual(dialog.picker_result()["status_metadata"], {MD5_B: {
            "status": "loved", "ranked": 4,
            "beatmapset_status": "ranked", "beatmapset_ranked": 1}})

    def test_lookup_status_fetch_keeps_parent_numeric_zero_and_successful_unknowns(self):
        cases = [
            ({"status": "pending", "ranked": 0}, {"status": "loved", "ranked": 4}),
            ({"status": "unrecognized", "ranked": 0}, {"status": None, "ranked": 2}),
            ({}, None),
        ]
        for difficulty, parent in cases:
            with self.subTest(difficulty=difficulty, parent=parent):
                calls = []

                class LookupClient(FakeClient):
                    def fetch_tags(self):
                        return {"tags": []}

                    def fetch_beatmapset(self, *args, **kwargs):
                        raise AssertionError("A map without a set ID must use lookup")

                    def fetch_beatmap(self, map_id, tag_dictionary=None, include_raw=False):
                        calls.append((map_id, tag_dictionary, include_raw))
                        return {"id": map_id, "beatmapset_id": 100, "top_tag_ids": [],
                                "beatmapset": parent, "raw": {"checksum": MD5_A.upper()},
                                **difficulty}

                local = dict(MAP_A, set_id=-1, md5=MD5_A.upper())
                dialog = self._make(scan_function=lambda kind, path, cancel: {"maps": [local]})
                self._scan(dialog)
                self._check(local, dialog)
                fetched = dataset_picker._fetch_votes(LookupClient, [local], lambda: False)
                self.assertEqual(calls, [(1000, {}, True)])
                self.assertEqual(fetched["errors"], [])
                self.assertIs(fetched["by_map_id"][1000], fetched["by_checksum"][MD5_A])
                dialog._merge_votes(fetched)
                expected = {"status": difficulty.get("status"), "ranked": difficulty.get("ranked"),
                            "beatmapset_status": (parent or {}).get("status"),
                            "beatmapset_ranked": (parent or {}).get("ranked")}
                self.assertEqual(dialog.picker_result()["status_metadata"], {MD5_A: expected})
                self.assertEqual(dialog.picker_result()["metadata_overrides"], {
                    MD5_A: {"TopTagIds": [], "TopTagCounts": []}})
                self.assertIsNone(dialog.picker_result()["tags_metadata"])

    def test_set_status_matching_uses_local_md5_and_excludes_unselected_and_checksumless(self):
        local = dict(MAP_A, md5=MD5_A.upper(), map_id=9999)
        sibling = dict(MAP_B, map_id=-1)
        checksumless = dict(MAP_C, md5="", map_id=1001, set_id=100)
        dialog = self._make(
            scan_function=lambda kind, path, cancel: {"maps": [local, sibling, checksumless]},
            client_factory=FakeClient)
        self._scan(dialog)
        self._check(local, dialog)
        self._check(checksumless, dialog)
        dialog.fetch_tags_button.click()
        _wait(dialog.tags_fetched)
        self.assertEqual(set(dialog._model.state.statuses), {
            dataset_picker._map_key(local), dataset_picker._map_key(sibling),
            dataset_picker._map_key(checksumless)})
        self.assertEqual(dialog.picker_result()["status_metadata"], {MD5_A: {
            "status": "pending", "ranked": 0,
            "beatmapset_status": "ranked", "beatmapset_ranked": 1}})
        self._check(sibling, dialog)
        self.assertEqual(set(dialog.picker_result()["status_metadata"]), {MD5_A, MD5_B})

    def test_partial_fetch_failure_preserves_previous_status_and_votes(self):
        class PartialClient(FakeClient):
            fail_first_set = False
            other_status = "qualified"

            def fetch_beatmapset(self, set_id, tag_dictionary=None, include_raw=False):
                if set_id == 100:
                    if self.fail_first_set:
                        raise OsuApiError("temporary local-fixture failure")
                    return super().fetch_beatmapset(
                        set_id, tag_dictionary=tag_dictionary, include_raw=include_raw)
                return {"id": set_id, "status": "approved", "ranked": 2, "beatmaps": [{
                    "id": 2000, "beatmapset_id": set_id, "status": self.other_status,
                    "ranked": 3 if self.other_status == "qualified" else 4,
                    "top_tag_ids": []}], "raw": {"beatmaps": [{"id": 2000, "checksum": MD5_C}]}}

        client = PartialClient()
        dialog = self._make(scan_function=lambda kind, path, cancel: CATALOG,
                            client_factory=lambda: client)
        self._scan(dialog)
        self._check(MAP_A, dialog)
        self._check(MAP_C, dialog)
        dialog.fetch_tags_button.click()
        _wait(dialog.tags_fetched)
        previous_status = dialog.picker_result()["status_metadata"][MD5_A]
        previous_votes = dialog.picker_result()["metadata_overrides"][MD5_A]
        client.fail_first_set = True
        client.other_status = "loved"
        dialog.fetch_tags_button.click()
        _wait(dialog.tags_fetched)
        result = dialog.picker_result()
        self.assertEqual(result["status_metadata"][MD5_A], previous_status)
        self.assertEqual(result["metadata_overrides"][MD5_A], previous_votes)
        self.assertEqual(result["status_metadata"][MD5_C], {
            "status": "loved", "ranked": 4,
            "beatmapset_status": "approved", "beatmapset_ranked": 2})
        self.assertEqual(result["metadata_overrides"][MD5_C], {"TopTagIds": [], "TopTagCounts": []})
        self.assertIn("1 request errors", dialog.message_label.text())
        self.assertIn("beatmapset 100", dialog.message_label.text())

    def test_lookup_failure_leaves_prior_status_and_votes_and_never_fabricates_success(self):
        class LookupClient(FakeClient):
            fail = False

            def fetch_beatmap(self, map_id, tag_dictionary=None, include_raw=False):
                if self.fail or map_id == 1001:
                    raise OsuApiError("lookup unavailable in fixture")
                return {"id": map_id, "beatmapset_id": 100, "status": "ranked", "ranked": 1,
                        "beatmapset": {"status": "loved", "ranked": 4},
                        "top_tag_ids": [{"tag_id": 12, "count": 7}]}

        client = LookupClient()
        maps = [dict(MAP_A, set_id=-1), dict(MAP_B, set_id=-1)]
        dialog = self._make(scan_function=lambda kind, path, cancel: {"maps": maps},
                            client_factory=lambda: client)
        self._scan(dialog)
        dialog.select_visible_button.click()
        dialog.fetch_tags_button.click()
        _wait(dialog.tags_fetched)
        previous = dialog.picker_result()
        self.assertEqual(set(previous["status_metadata"]), {MD5_A})
        self.assertEqual(set(previous["metadata_overrides"]), {MD5_A})
        self.assertNotIn(dataset_picker._map_key(MAP_B), dialog._model.state.votes)
        client.fail = True
        dialog.fetch_tags_button.click()
        _wait(dialog.tags_fetched)
        self.assertEqual(dialog.picker_result()["status_metadata"], previous["status_metadata"])
        self.assertEqual(dialog.picker_result()["metadata_overrides"], previous["metadata_overrides"])
        self.assertIn("2 request errors", dialog.message_label.text())

    def test_fetch_community_tags_surfaces_dataset_tab_guidance_on_auth_error(self):
        class MissingAuthClient:
            def fetch_tags(self):
                raise OsuAuthError("osu! API credentials are not configured")

        dialog = self._make(
            scan_function=lambda source_type, path, cancel: CATALOG,
            client_factory=MissingAuthClient,
        )
        self._scan(dialog)
        self._check(MAP_A, dialog)
        dialog.fetch_tags_button.click()
        self.assertTrue(_spin_until(lambda: dialog._api_thread is None))
        self.assertIn("Training → Dataset", dialog.message_label.text())

    def test_fetch_skips_selected_maps_without_online_ids(self):
        self._scan()
        self._check(MAP_NO_ID)
        self.dialog.fetch_tags_button.click()  # synchronous early return, no signal
        self.assertIn("no online beatmap IDs", self.dialog.message_label.text())
        self.assertIsNone(self.dialog.picker_result()["tags_metadata"])

    def test_manual_override_publishes_dictionary_without_fetching_votes(self):
        dialog = self._make(
            scan_function=lambda source_type, path, cancel: CATALOG,
            initial_tag_names={12: "aim", 34: "speed"},
        )
        self._scan(dialog)
        self._check(MAP_NO_ID, dialog)
        self._edit_override(MAP_NO_ID, "12", dialog)

        result = dialog.picker_result()

        self.assertEqual(result["metadata_overrides"][MD5_D], {"UserTagOverrides": [12]})
        self.assertEqual(result["tags_metadata"]["tags"], [
            {"id": 12, "name": "aim"}, {"id": 34, "name": "speed"},
        ])
        self.assertEqual(result["tags_metadata"]["beatmaps"][MD5_D]["user_tag_overrides"], [12])

    def test_successful_empty_vote_refresh_clears_vote_columns(self):
        class EmptyVotesClient(FakeClient):
            def fetch_beatmapset(self, set_id, tag_dictionary=None, include_raw=False):
                payload = super().fetch_beatmapset(
                    set_id, tag_dictionary=tag_dictionary, include_raw=include_raw)
                for beatmap in payload["beatmaps"]:
                    beatmap["top_tag_ids"] = []
                return payload

        dialog = self._make(
            scan_function=lambda source_type, path, cancel: CATALOG,
            client_factory=FakeClient,
            initial_tag_names={12: "aim", 34: "speed"},
        )
        self._scan(dialog)
        self._check(MAP_A, dialog)
        dialog.fetch_tags_button.click()
        _wait(dialog.tags_fetched)
        self.assertEqual(dialog.picker_result()["metadata_overrides"][MD5_A]["TopTagIds"], [12, 34])
        dialog._client_factory = EmptyVotesClient
        dialog.fetch_tags_button.click()
        _wait(dialog.tags_fetched)

        self.assertEqual(dialog.picker_result()["metadata_overrides"][MD5_A], {
            "TopTagIds": [], "TopTagCounts": [],
        })
        self.assertEqual(dialog.picker_result()["status_metadata"], {MD5_A: {
            "status": "pending", "ranked": 0,
            "beatmapset_status": "ranked", "beatmapset_ranked": 1}})
        self.assertEqual(self._display(MAP_A, 2, dialog), "no votes")

    def test_override_edits_validate_against_the_tag_dictionary(self):
        dialog = self._make(
            scan_function=lambda source_type, path, cancel: CATALOG,
            initial_tag_names={12: "aim", 34: "speed"},
        )
        self._scan(dialog)
        key = dataset_picker._map_key(MAP_A)
        overrides = dialog._model.state.overrides
        self._check(MAP_A, dialog)

        self._edit_override(MAP_A, "12, 34", dialog)
        self.assertEqual(overrides[key], (12, 34))
        self.assertEqual(self._display(MAP_A, 3, dialog), "12, 34")

        self._edit_override(MAP_A, "abc", dialog)
        self.assertEqual(self._display(MAP_A, 3, dialog), "12, 34")
        self.assertIn("numeric", dialog.message_label.text())
        self._edit_override(MAP_A, "12, x", dialog)
        self.assertIn("numeric", dialog.message_label.text())
        self._edit_override(MAP_A, "999", dialog)
        self.assertEqual(self._display(MAP_A, 3, dialog), "12, 34")
        self.assertIn("not in the tag dictionary", dialog.message_label.text())
        self._edit_override(MAP_A, "0", dialog)
        self.assertIn("positive", dialog.message_label.text())

        self._edit_override(MAP_A, "-", dialog)
        self.assertEqual(overrides[key], ())
        self.assertEqual(self._display(MAP_A, 3, dialog), "-")
        result = dialog.picker_result()
        self.assertEqual(result["metadata_overrides"][MD5_A], {"UserTagOverrides": []})
        self.assertEqual(result["tags_metadata"]["tags"][0]["name"], "aim")
        self.assertEqual(result["tags_metadata"]["beatmaps"][MD5_A]["user_tag_overrides"], [])

        self._edit_override(MAP_A, "", dialog)
        self.assertIsNone(overrides[key])
        self.assertEqual(dialog.picker_result()["metadata_overrides"][MD5_A],
                         {"UserTagOverrides": None})

        self._edit_override(MAP_A, "api", dialog)
        self.assertIsNone(overrides[key])
        self.assertEqual(dialog.picker_result()["metadata_overrides"][MD5_A],
                         {"UserTagOverrides": None})

    def test_shutdown_during_scan_cancels_and_reaps_the_worker_thread(self):
        started = []

        def slow_scan(source_type, path, cancel):
            started.append(True)
            for _ in range(400):
                if cancel():
                    return {"maps": [], "collections": [], "skipped": []}
                time.sleep(0.01)
            return CATALOG

        dialog = self._make(scan_function=slow_scan)
        dialog.rescan(force_refresh=False)
        thread = dialog._scan_thread
        self.assertIsNotNone(thread)
        self.assertTrue(_spin_until(lambda: started))
        dialog.shutdown()
        self.assertTrue(thread.cancel_event.is_set())
        self.assertIsNone(dialog._scan_thread)
        self.assertTrue(_spin_until(
            lambda: thread.isFinished() and len(dataset_picker._THREADS) == 0))

    def test_shutdown_cancels_a_pending_search_and_its_worker(self):
        started = []

        def slow_search(_prepared, **kwargs):
            started.append(True)
            while not kwargs["cancel"]():
                time.sleep(0.01)
            return None

        dialog = self._make(scan_function=lambda source_type, path, cancel: CATALOG)
        self._scan(dialog)
        with patch.object(dataset_picker, "match_picker_data", side_effect=slow_search):
            dialog.search_edit.setText("Insane")
            dialog._run_search()  # skip the debounce window
            thread = dialog._search_thread
            self.assertIsNotNone(thread)
            self.assertTrue(_spin_until(lambda: started))
            dialog.shutdown()
        self.assertTrue(thread.cancel_event.is_set())
        self.assertIsNone(dialog._search_thread)
        self.assertTrue(_spin_until(lambda: thread.isFinished()))

    def test_page_shutdown_cancels_a_live_picker_scan(self):
        started = []

        def slow_scan(source_type, path, cancel):
            started.append(True)
            while not cancel():
                time.sleep(0.01)
            return {"maps": [], "collections": [], "skipped": []}

        page = TrainingPage()
        try:
            dialog = self._make(scan_function=slow_scan)
            page._picker_dialog = dialog
            dialog.rescan(force_refresh=False)
            self.assertIsNotNone(dialog._scan_thread)
            self.assertTrue(_spin_until(lambda: started))
            page.shutdown()
            self.assertTrue(dialog._shutting_down)
            self.assertTrue(_spin_until(lambda: len(dataset_picker._THREADS) == 0))
        finally:
            page.shutdown()
            page.deleteLater()
            APP.processEvents()

    def test_scan_function_failure_is_reported_without_aborting_the_dialog(self):
        def broken_scan(source_type, path, cancel):
            raise dataset_picker.LibraryError("Stable library root is not a directory: C:/missing")

        dialog = self._make(initial_source_path="C:/missing", scan_function=broken_scan)
        dialog.rescan(force_refresh=False)
        _wait(dialog.scan_finished)
        self.assertIn("Library scan failed", dialog.scan_status.text())
        self.assertIn("not a directory", dialog.scan_status.text())
        self.assertTrue(dialog.refresh_button.isEnabled())

    def test_catalog_cache_reuses_lazer_catalog_and_refresh_bypasses_cache(self):
        from desktop.training_library import CatalogCache

        cache = CatalogCache()
        calls = []

        def fake_scan(source_type, path, cancel):
            calls.append((source_type, path))
            return {"maps": [MAP_A], "collections": [], "skipped": []}

        with patch.object(dataset_picker.lazer_reader, "lazer_database_fingerprint", return_value=(1, 2, 100, 999)):
            first = self._make(initial_source_type="lazer", initial_source_path="D:/lazer",
                               scan_function=fake_scan, catalog_cache=cache)
            self._scan(first)
            self.assertEqual(len(calls), 1)

            second = self._make(initial_source_type="lazer", initial_source_path="D:/lazer",
                                scan_function=fake_scan, catalog_cache=cache)
            second.rescan(force_refresh=False)
            self.assertEqual(len(calls), 1)
            self.assertIn("cached catalog", second.scan_status.text().lower())
            self.assertEqual(second._model.rowCount(), 1)

            second.refresh_button.click()
            _wait(second.scan_finished)
            self.assertEqual(len(calls), 2)

    def test_status_state_survives_same_source_refresh_prunes_removed_maps_and_resets_on_source_change(self):
        catalog = {"maps": [MAP_A, MAP_B, MAP_C]}
        dialog = self._make(scan_function=lambda kind, path, cancel: catalog,
                            client_factory=FakeClient)
        self._scan(dialog)
        self._check(MAP_A, dialog)
        dialog.fetch_tags_button.click()
        _wait(dialog.tags_fetched)
        known = dialog.picker_result()["status_metadata"]
        self.assertEqual(set(dialog._model.state.statuses),
                         {dataset_picker._map_key(MAP_A), dataset_picker._map_key(MAP_B)})
        catalog["maps"] = [MAP_A, MAP_C]
        self._scan(dialog)
        self.assertEqual(dialog.picker_result()["status_metadata"], known)
        self.assertEqual(set(dialog._model.state.statuses), {dataset_picker._map_key(MAP_A)})
        dialog._source_path = "C:/other-library"
        self._scan(dialog)
        self.assertEqual(dialog._model.state.statuses, {})
        self.assertEqual(dialog.picker_result()["status_metadata"], {})
        self.assertIsNone(dialog.picker_result()["selected_checksums"])

    def test_stale_api_vote_response_is_discarded_after_catalog_replacement(self):
        gate = []

        class SlowClient(FakeClient):
            def fetch_beatmapset(self, set_id, tag_dictionary=None, include_raw=False):
                while not gate:
                    time.sleep(0.01)
                return super().fetch_beatmapset(set_id, tag_dictionary=tag_dictionary, include_raw=include_raw)

        dialog = self._make(
            scan_function=lambda source_type, path, cancel: CATALOG,
            client_factory=SlowClient,
        )
        self._scan(dialog)
        self._check(MAP_A, dialog)
        dialog.fetch_tags_button.click()
        # Replace catalog while vote request is still in flight.
        dialog.refresh_button.click()
        _wait(dialog.scan_finished)
        gate.append(True)
        self.assertTrue(_spin_until(lambda: dialog._api_thread is None))
        self.assertEqual(dialog._model.state.votes, {})
        self.assertEqual(dialog._model.state.statuses, {})
        self.assertEqual(dialog.picker_result()["status_metadata"], {})
        self.assertIn("stale", dialog.message_label.text().lower())


class PickerContractTests(unittest.TestCase):
    """Result-payload, editing-restriction, and factory contracts of the dialog."""

    def setUp(self):
        self.store = InMemoryCredentialStore()
        self._dialogs = []
        self.dialog = self._make(scan_function=lambda source_type, path, cancel: CATALOG,
                                 client_factory=FakeClient)

    def tearDown(self):
        for dialog in self._dialogs:
            dialog.shutdown()
            dialog.deleteLater()
        APP.processEvents()

    def _make(self, **kwargs):
        kwargs.setdefault("credential_store", self.store)
        kwargs.setdefault("initial_source_path", "C:/lib")
        kwargs.setdefault("auto_scan", False)
        dialog = DatasetPickerDialog(**kwargs)
        self._dialogs.append(dialog)
        return dialog

    def _item_for(self, map_dict, dialog=None):
        dialog = dialog or self.dialog
        return dialog._model.index_for_key(dataset_picker._map_key(map_dict))

    def _check(self, map_dict, dialog=None):
        dialog = dialog or self.dialog
        dialog._model.setData(self._item_for(map_dict, dialog),
                              Qt.CheckState.Checked, Qt.ItemDataRole.CheckStateRole)

    def _edit_override(self, map_dict, text, dialog=None):
        dialog = dialog or self.dialog
        dialog._model.setData(self._item_for(map_dict, dialog).siblingAtColumn(3),
                              text, Qt.ItemDataRole.EditRole)

    def _display(self, map_dict, column, dialog=None):
        dialog = dialog or self.dialog
        return dialog._model.data(self._item_for(map_dict, dialog).siblingAtColumn(column),
                                  Qt.ItemDataRole.DisplayRole)

    def test_votes_and_overrides_match_the_importer_validators(self):
        from desktop.training_datasets import _validate_metadata_overrides, _validate_tags_metadata

        dialog = self.dialog
        dialog.rescan(force_refresh=False)
        _wait(dialog.scan_finished)
        for map_dict in (MAP_A, MAP_B, MAP_C, MAP_NO_ID):
            self._check(map_dict)
        dialog.fetch_tags_button.click()
        _wait(dialog.tags_fetched)

        # B: explicit empty override. C: numeric override list. D (no online
        # ids, no fetched votes): reset text to "api" — an explicit null reset.
        self._edit_override(MAP_B, "-")
        self._edit_override(MAP_C, "34, 12")
        self._edit_override(MAP_NO_ID, "api")
        result = dialog.picker_result()

        overrides = result["metadata_overrides"]
        self.assertEqual(overrides[MD5_A], {"TopTagIds": [12, 34], "TopTagCounts": [7, 2]})
        # B's API response carried no votes: the raw vote columns are pinned
        # empty (a successful empty refresh must clear stale values) while the
        # explicit empty override rides alongside. Raw votes and the curated
        # override are independent metadata columns; the tokenizer applies
        # UserTagOverrides precedence over the pinned votes.
        self.assertEqual(overrides[MD5_B],
                         {"TopTagIds": [], "TopTagCounts": [], "UserTagOverrides": []})
        self.assertEqual(overrides[MD5_C], {"UserTagOverrides": [34, 12]})
        # D was explicitly reset with "api": the null override publishes even
        # without online ids, because persisted metadata.parquet rows can hold
        # a manual UserTagOverrides for this checksum from an earlier import,
        # and only an explicit null patch (override patches always win) clears
        # it back to API fallback. A never-edited difficulty (no override key,
        # no votes) publishes nothing at all.
        self.assertEqual(overrides[MD5_D], {"UserTagOverrides": None})
        self.assertEqual(_validate_metadata_overrides(overrides), overrides)

        tags_metadata = result["tags_metadata"]
        self.assertIsNotNone(tags_metadata)
        self.assertEqual(_validate_tags_metadata(tags_metadata), tags_metadata,
                         "payload must match the importer's /api/v2/tags shape")
        self.assertEqual([tag["name"] for tag in tags_metadata["tags"]], ["aim", "speed"])
        self.assertEqual(tags_metadata["tag_names"], {"12": "aim", "34": "speed"})
        beatmaps = tags_metadata["beatmaps"]
        self.assertEqual(set(beatmaps), {MD5_A, MD5_B, MD5_C})
        self.assertNotIn(MD5_D, beatmaps,
                         "a null reset with no fetched votes claims no vote "
                         "state, so tags.json gets no beatmap entry for it")
        self.assertEqual(beatmaps[MD5_A]["top_tag_ids"][0],
                         {"tag_id": 12, "count": 7, "tag_name": "aim"})
        self.assertIsNone(beatmaps[MD5_A]["user_tag_overrides"])
        self.assertEqual(beatmaps[MD5_B]["user_tag_overrides"], [])
        self.assertEqual(beatmaps[MD5_C]["user_tag_overrides"], [34, 12])
        self.assertEqual(beatmaps[MD5_A]["mapper_tags"], ["mapper", "unrelated"],
                         "mapper tags stay separate from community votes")
        self.assertNotIn("s3cret-value", str(result))

        # An "api" reset on a voted difficulty keeps the pinned raw votes and
        # publishes the explicit null override: raw vote columns and the
        # curated override column stay independent, and the null clears any
        # persisted local override from an earlier import.
        self._edit_override(MAP_A, "api")
        reset = dialog.picker_result()
        self.assertEqual(reset["metadata_overrides"][MD5_A],
                         {"TopTagIds": [12, 34], "TopTagCounts": [7, 2],
                          "UserTagOverrides": None})
        self.assertIsNone(reset["tags_metadata"]["beatmaps"][MD5_A]["user_tag_overrides"])

    def test_manual_overrides_without_votes_still_publish_no_tags_metadata(self):
        dialog = self.dialog
        dialog.rescan(force_refresh=False)
        _wait(dialog.scan_finished)
        self._check(MAP_NO_ID)
        self._edit_override(MAP_NO_ID, "7")  # no dictionary fetched yet: any positive id is accepted
        result = dialog.picker_result()
        self.assertEqual(result["metadata_overrides"][MD5_D], {"UserTagOverrides": [7]})
        self.assertIsNone(result["tags_metadata"])

    def test_default_client_factory_binds_the_dialog_credential_store(self):
        dialog = self._make(scan_function=lambda source_type, path, cancel: CATALOG)
        dialog.rescan(force_refresh=False)
        _wait(dialog.scan_finished)
        self._check(MAP_A, dialog)
        with patch.object(dataset_picker.osu_api, "OsuApiClient") as client_type:
            client_type.return_value.fetch_tags.return_value = {"tags": [{"id": 12, "name": "aim"}]}
            client_type.return_value.fetch_beatmapset.return_value = FakeClient().fetch_beatmapset(
                100, tag_dictionary={12: "aim"}, include_raw=True
            )
            dialog.fetch_tags_button.click()
            _wait(dialog.tags_fetched)
            client_type.assert_called_once_with(credential_store=self.store)

    def test_row_editing_is_restricted_to_the_override_column(self):
        dialog = self.dialog
        dialog.rescan(force_refresh=False)
        _wait(dialog.scan_finished)
        tree = dialog.results_tree
        delegate = tree.itemDelegate()
        self.assertIsInstance(delegate, dataset_picker._OverrideColumnDelegate)
        source = self._item_for(MAP_A)
        index = dialog._proxy.mapFromSource(source)
        self.assertTrue(index.isValid())
        option = QStyleOptionViewItem()
        for column in (0, 1, 2):
            self.assertIsNone(delegate.createEditor(tree, option, index.siblingAtColumn(column)),
                              f"column {column} must not be editable")
        editor = delegate.createEditor(tree, option, index.siblingAtColumn(3))
        self.assertIsNotNone(editor)
        editor.deleteLater()

        model = dialog._model
        group = model.index(0, 0)
        self.assertFalse(bool(model.flags(group) & Qt.ItemFlag.ItemIsEditable))
        self.assertTrue(bool(model.flags(group) & Qt.ItemFlag.ItemIsUserCheckable))

        self.assertFalse(model.setData(source.siblingAtColumn(1), "HACKED MAPPER TAGS"),
                         "display columns reject edits")
        self.assertEqual(model.data(source.siblingAtColumn(1)), "mapper unrelated")
        self.assertFalse(model.setData(source.siblingAtColumn(2), "HACKED VOTES"))
        self.assertEqual(model.data(source.siblingAtColumn(2)), "", "votes stay empty until fetched")

    def test_real_training_library_catalog_shapes_normalize(self):
        maps = (
            LocalBeatmap.from_dict(MAP_A),
            LocalBeatmap.from_dict(MAP_B),
        )
        catalog = LibraryCatalog(
            maps=maps,
            collections=(LocalCollection(name="Fav", hashes=(MD5_A.upper(), MISSING_HASH),
                                         maps=(maps[0],), missing_hashes=(MISSING_HASH,)),),
            skipped=(ScanSkipped("broken.osu", "no hit objects"),),
        )
        dialog = self._make(scan_function=lambda source_type, path, cancel: catalog)
        dialog.rescan(force_refresh=False)
        _wait(dialog.scan_finished)
        self.assertEqual(len(dialog._model.prepared.records), 2)
        self.assertEqual(dialog._collections[0]["map_keys"], [dataset_picker._map_key(MAP_A)])
        self.assertEqual(dialog._collections[0]["missing_hashes"], [MISSING_HASH])
        self.assertEqual(dialog._skipped[0]["reason"], "no hit objects")
        self.assertEqual(self._display(MAP_A, 1, dialog), "mapper unrelated")

    def test_secrets_never_reach_any_label_across_oauth_and_picker_flows(self):
        page = TrainingPage(credential_store=self.store, client_factory=FakeClient)
        try:
            page.client_id_edit.setText("12345")
            page.client_secret_edit.setText("s3cret-value")
            page.connect_button.click()
            _wait(page.connection_tested)
            dialog = self._make(
                scan_function=lambda source_type, path, cancel: CATALOG,
                client_factory=FakeClient,
                initial_tag_names=dict(page._tag_names),
            )
            dialog.rescan(force_refresh=False)
            _wait(dialog.scan_finished)
            self._check(MAP_A, dialog)
            dialog.fetch_tags_button.click()
            _wait(dialog.tags_fetched)
            dialog.import_button.click()
            page_texts = " | ".join(label.text() for label in page.findChildren(type(page.api_status)))
            dialog_texts = " | ".join(label.text() for label in dialog.findChildren(type(dialog.message_label)))
            self.assertNotIn("s3cret-value", page_texts)
            self.assertNotIn("s3cret-value", dialog_texts)
            self.assertNotIn("s3cret-value", str(page.settings()))
        finally:
            page.shutdown()
            page.deleteLater()
            APP.processEvents()


class TrainingPageOAuthTests(unittest.TestCase):
    """osu! API OAuth credentials live on the Training → Dataset tab."""

    def setUp(self):
        self.store = InMemoryCredentialStore()
        self.page = TrainingPage(credential_store=self.store, client_factory=FakeClient)

    def tearDown(self):
        self.page.shutdown()
        self.page.deleteLater()
        APP.processEvents()

    def test_connect_button_escapes_ampersand_for_qt_mnemonic(self):
        self.assertEqual(self.page.connect_button.text(), "Save && test connection")

    def test_connect_stores_keyring_credentials_and_fetches_tag_dictionary(self):
        results = []
        self.page.connection_tested.connect(results.append)
        self.page.client_id_edit.setText("12345")
        self.page.client_secret_edit.setText("s3cret-value")
        self.page.connect_button.click()
        _wait(self.page.connection_tested)
        self.assertEqual(results, [True])
        self.assertEqual(self.store.get(CLIENT_ID_KEY), "12345")
        self.assertEqual(self.store.get(CLIENT_SECRET_KEY), "s3cret-value")
        self.assertIn("Connected", self.page.api_status.text())
        self.assertIn("2 community tags", self.page.api_status.text())
        self.assertEqual(self.page.client_secret_edit.text(), "")
        self.assertEqual(self.page._tag_names, {12: "aim", 34: "speed"})

    def test_connection_failure_surfaces_error_without_leaking_secret(self):
        class BrokenClient:
            def fetch_tags(self):
                raise OsuApiError("osu! API request to /oauth/token failed with HTTP 401", status=401)

        page = TrainingPage(credential_store=self.store, client_factory=BrokenClient)
        try:
            results = []
            page.connection_tested.connect(results.append)
            page.client_id_edit.setText("12345")
            page.client_secret_edit.setText("s3cret-value")
            page.connect_button.click()
            _wait(page.connection_tested)
            self.assertEqual(results, [False])
            self.assertIn("HTTP 401", page.api_status.text())
            self.assertNotIn("s3cret-value", page.api_status.text())
            self.assertTrue(page.connect_button.isEnabled())
        finally:
            page.shutdown()
            page.deleteLater()
            APP.processEvents()

    def test_client_id_and_secret_are_validated_before_any_store_access(self):
        self.page.client_id_edit.setText("not-a-number")
        self.page.client_secret_edit.setText("s3cret-value")
        self.page.connect_button.click()
        self.assertIn("numeric", self.page.api_status.text())
        self.assertIsNone(self.store.get(CLIENT_ID_KEY))
        self.page.client_id_edit.setText("12345")
        self.page.client_secret_edit.setText("")
        self.page.connect_button.click()
        self.assertIn("client secret", self.page.api_status.text())
        self.assertIsNone(self.store.get(CLIENT_ID_KEY))

    def test_forget_credentials_clears_the_keyring_entries(self):
        self.store.set(CLIENT_ID_KEY, "999")
        self.store.set(CLIENT_SECRET_KEY, "s3cret-value")
        self.page.client_id_edit.setText("999")
        self.page.client_secret_edit.setText("s3cret-value")
        self.page.forget_button.click()
        self.assertIsNone(self.store.get(CLIENT_ID_KEY))
        self.assertIsNone(self.store.get(CLIENT_SECRET_KEY))
        self.assertEqual(self.page.client_id_edit.text(), "")
        self.assertIn("removed from the OS keyring", self.page.api_status.text())


class DesktopThemeTests(unittest.TestCase):
    """Verify dark palette, tree stylesheet coverage, and mnemonic fixes."""

    def test_apply_desktop_theme_installs_dark_palette_and_dark_tree_rendering(self):
        palette = dark_palette()
        self.assertEqual(palette.color(QPalette.ColorRole.Base).name(), "#1b1e26")
        self.assertEqual(palette.color(QPalette.ColorRole.Text).name(), "#e7e9ef")
        self.assertIn("QTreeView", STYLE)
        self.assertIn("QHeaderView::section", STYLE)
        self.assertIn("QScrollBar:vertical", STYLE)

        apply_desktop_theme(APP)
        dialog = DatasetPickerDialog(
            initial_source_path="C:/lib",
            auto_scan=False,
            scan_function=lambda source_type, path, cancel: CATALOG,
        )
        try:
            dialog.rescan(force_refresh=False)
            _wait(dialog.scan_finished)
            dialog.show()
            APP.processEvents()
            vp_img = dialog.results_tree.viewport().grab().toImage()
            hdr_img = dialog.results_tree.header().grab().toImage()
            bg = vp_img.pixelColor(vp_img.width() - 20, vp_img.height() - 20)
            hdr = hdr_img.pixelColor(hdr_img.width() - 20, 4)
            self.assertLess(bg.red(), 60, f"expected dark tree background, got {bg.name()}")
            self.assertLess(hdr.red(), 70, f"expected dark header background, got {hdr.name()}")
        finally:
            dialog.shutdown()
            dialog.deleteLater()
            APP.processEvents()

    def test_main_window_compute_button_escapes_ampersand(self):
        window = MainWindow(restore=False)
        try:
            self.assertEqual(window.detect_compute_button.text(), "Detect optimal device && BF16")
        finally:
            window.shutdown()
            window.deleteLater()
            APP.processEvents()


class TrainingPickerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.page = TrainingPage()

    def tearDown(self):
        self.page.shutdown()
        self.page.deleteLater()
        APP.processEvents()

    @staticmethod
    def _result(**overrides):
        result = {
            "source_type": "map_folder",
            "source_path": "C:/prepared",
            "selected_paths": ["C:/prepared/set/insane.osu", "C:/prepared/set/easy.osu"],
            "selected_checksums": [],
            "metadata_overrides": {},
            "status_metadata": {},
            "tags_metadata": None,
            "map_count": 2,
            "mapset_count": 1,
        }
        result.update(overrides)
        return result

    def test_picker_result_feeds_the_import_request_without_forcing_the_yaml(self):
        self.page._apply_picker_result(self._result())
        self.assertEqual(self.page.source_type.currentData(), "map_folder")
        self.assertEqual(self.page.source_path.text(), "C:/prepared")
        self.assertIn("Picker: 2 maps in 1 mapsets", self.page.picker_status.text())
        data = yaml.safe_load(self.page.settings()["config_yaml"]).get("data") or {}
        self.assertNotIn("descriptor_source", data)
        self.page.dataset_path.setText("D:/datasets/out")
        with patch.object(self.page, "import_requested") as signal:
            self.page._request_import()
        signal.emit.assert_called_once()
        request = signal.emit.call_args[0][0]
        self.assertEqual(request["selected_paths"],
                         ["C:/prepared/set/insane.osu", "C:/prepared/set/easy.osu"])
        self.assertEqual(request["selected_checksums"], [])
        self.assertEqual(request["metadata_overrides"], {})
        self.assertEqual(request["status_metadata"], {})
        self.assertIs(request["apply_metadata_to_all_statuses"], False)
        self.assertNotIn("tags_metadata", request)
        self.assertEqual(request["source_type"], "map_folder")

    def test_metadata_overrides_and_tags_metadata_round_trip_into_the_request(self):
        tags_metadata = {
            "version": 1,
            "tag_names": {"12": "aim"},
            "beatmaps": {MD5_A: {
                "beatmap_id": 1000, "beatmapset_id": 100,
                "top_tag_ids": [{"tag_id": 12, "count": 7, "tag_name": "aim"}],
                "user_tag_overrides": [34], "mapper_tags": ["mapper"],
            }},
        }
        overrides = {MD5_A: {"TopTagIds": [12], "TopTagCounts": [7], "UserTagOverrides": [34]}}
        statuses = {MD5_A: {"status": "pending", "ranked": 0,
                            "beatmapset_status": "ranked", "beatmapset_ranked": 1}}
        self.page._apply_picker_result(self._result(
            source_type="lazer", source_path="C:/osu-lazer", selected_paths=[],
            selected_checksums=[MD5_A], metadata_overrides=overrides, tags_metadata=tags_metadata,
            status_metadata=statuses,
        ))
        self.assertEqual(self.page.source_type.currentData(), "lazer")
        config = yaml.safe_load(self.page.settings()["config_yaml"])
        self.assertEqual(config["data"]["descriptor_source"], "user_tags")
        self.assertEqual(config["data"]["tags_metadata_path"], "${data.train_dataset_path}/tags.json")
        self.assertIs(config["data"]["add_descriptors"], True)
        with patch.object(self.page, "import_requested") as signal:
            self.page._request_import()
        request = signal.emit.call_args[0][0]
        self.assertEqual(request["selected_checksums"], [MD5_A])
        self.assertEqual(request["selected_paths"], [])
        self.assertEqual(request["metadata_overrides"], overrides)
        self.assertEqual(request["tags_metadata"], tags_metadata)
        self.assertEqual(request["status_metadata"], statuses)
        self.assertNotIn("api_metadata", request)

    def test_status_only_picker_result_round_trips_without_forcing_tag_yaml(self):
        statuses = {MD5_A: {"status": "ranked", "ranked": 1,
                            "beatmapset_status": None, "beatmapset_ranked": None}}
        self.page._apply_picker_result(self._result(
            selected_checksums=[MD5_A], status_metadata=statuses))
        self.page.apply_metadata_to_all_statuses.setChecked(True)
        with patch.object(self.page, "import_requested") as signal:
            self.page._request_import()
        signal.emit.assert_called_once()
        request = signal.emit.call_args[0][0]
        self.assertEqual(request["status_metadata"], statuses)
        self.assertIs(request["apply_metadata_to_all_statuses"], True)
        self.assertNotIn("tags_metadata", request)
        self.assertNotIn("api_metadata", request)
        data = yaml.safe_load(self.page.settings()["config_yaml"]).get("data") or {}
        self.assertNotIn("descriptor_source", data)
        statuses[MD5_A]["status"] = "pending"
        self.assertEqual(request["status_metadata"][MD5_A]["status"], "ranked")

    def test_yaml_patch_keeps_existing_comments_and_other_overrides(self):
        original = "# my notes\nenable_lora: true\noptim: {batch_size: 4}  # batch\n"
        self.page.config_editor.setPlainText(original)
        self.page._apply_picker_result(
            self._result(tags_metadata={"version": 1, "tag_names": {}, "beatmaps": {}}))
        text = self.page.settings()["config_yaml"]
        self.assertIn("# my notes", text)
        self.assertIn("# batch", text)
        config = yaml.safe_load(text)
        self.assertEqual(config["optim"]["batch_size"], 4)
        self.assertEqual(config["data"]["descriptor_source"], "user_tags")
        self.assertIs(config["data"]["add_descriptors"], True)
        self.assertEqual(config["data"]["tags_metadata_path"], "${data.train_dataset_path}/tags.json")

    def test_use_whole_source_button_clears_picker_fields(self):
        self.page._apply_picker_result(self._result())
        self.page.clear_picker_button.click()
        self.assertIn("Whole-source import", self.page.picker_status.text())
        with patch.object(self.page, "import_requested") as signal:
            self.page._request_import()
        request = signal.emit.call_args[0][0]
        self.assertNotIn("selected_paths", request)
        self.assertNotIn("selected_checksums", request)
        self.assertNotIn("metadata_overrides", request)
        self.assertIsNone(request["status_metadata"])

    def test_non_dict_tags_metadata_does_not_patch_the_yaml(self):
        with patch("desktop.training_page._edit_yaml_field") as edit:
            self.page._apply_picker_result(self._result(tags_metadata="not a dict"))
        edit.assert_not_called()
        data = yaml.safe_load(self.page.settings()["config_yaml"]).get("data") or {}
        self.assertNotIn("descriptor_source", data)

    def test_choose_maps_dialog_defaults_from_the_page_source_and_restores_selection(self):
        self.page.source_type.setCurrentIndex(self.page.source_type.findData("osz"))
        self.assertFalse(self.page.choose_maps_button.isEnabled())
        with patch("desktop.dataset_picker.DatasetPickerDialog") as dialog_class:
            self.page._open_dataset_picker()
        dialog_class.assert_not_called()

        self.page.source_type.setCurrentIndex(self.page.source_type.findData("map_folder"))
        self.page.source_path.setText("C:/prepared")
        accepted = MagicMock()
        accepted.exec.return_value = QDialog.DialogCode.Accepted
        accepted.picker_result.return_value = self._result()
        accepted.selection_state.return_value = {
            "source_type": "map_folder",
            "source_path": "C:/prepared",
            "checked_keys": {f"md5:{MD5_A}"},
            "votes": {},
            "overrides": {},
            "tag_names": {},
        }
        accepted._tag_names = {12: "aim"}
        with patch("desktop.dataset_picker.DatasetPickerDialog", return_value=accepted) as dialog_class2:
            self.page._open_dataset_picker()
        self.assertEqual(dialog_class2.call_args.kwargs["initial_source_type"], "map_folder")
        self.assertEqual(dialog_class2.call_args.kwargs["initial_source_path"], "C:/prepared")
        self.assertIsNone(dialog_class2.call_args.kwargs["initial_selection"])
        self.assertTrue(dialog_class2.call_args.kwargs["persist_geometry"])
        self.assertIn("Picker: 2 maps", self.page.picker_status.text())

        reopened = MagicMock()
        reopened.exec.return_value = QDialog.DialogCode.Rejected
        with patch("desktop.dataset_picker.DatasetPickerDialog", return_value=reopened) as dialog_class3:
            self.page._open_dataset_picker()
        self.assertEqual(dialog_class3.call_args.kwargs["initial_selection"]["checked_keys"], {f"md5:{MD5_A}"})
        self.assertEqual(dialog_class3.call_args.kwargs["initial_tag_names"], {12: "aim"})

        self.page.clear_picker_button.click()
        with patch("desktop.dataset_picker.DatasetPickerDialog", return_value=reopened) as dialog_class4:
            self.page._open_dataset_picker()
        self.assertIsNone(dialog_class4.call_args.kwargs["initial_selection"])

    def test_open_picker_is_blocked_while_a_job_is_running(self):
        self.page.import_job._thread = object()
        try:
            with patch("desktop.dataset_picker.DatasetPickerDialog") as dialog_class:
                self.page._open_dataset_picker()
            dialog_class.assert_not_called()
            self.assertIn("Wait for the active job", self.page.validation_label.text())
        finally:
            self.page.import_job._thread = None


if __name__ == "__main__":
    unittest.main()
