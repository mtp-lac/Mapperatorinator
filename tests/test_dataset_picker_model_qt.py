"""Public Qt model contracts for the dataset picker's model/view migration."""

from concurrent.futures import ThreadPoolExecutor
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPersistentModelIndex, Qt, qInstallMessageHandler
from PyQt6.QtTest import QAbstractItemModelTester
from PyQt6.QtWidgets import QApplication

from desktop.training_library import LocalBeatmap, ScanCancelled
from desktop.dataset_picker_model import (
    DatasetPickerModel,
    MembershipFilterProxy,
    match_picker_data,
    ROLE_MAP,
    ROLE_GROUP,
    prepare_picker_data,
)


MAP_A = {
    "path": "C:/library/one/easy.osu", "folder": "C:/library/one",
    "file": "easy.osu", "md5": "a" * 32, "title": "First Song",
    "artist": "Artist", "creator": "Mapper", "version": "Easy",
    "tags": ["mapper-tag"], "mode": 0, "mode_name": "osu",
    "map_id": 10, "set_id": 1, "bpm": 180, "circles": 20,
    "sliders": 10, "spinners": 0,
}
MAP_B = dict(MAP_A, path="C:/library/one/hard.osu", file="hard.osu",
             md5="b" * 32, version="Hard", map_id=11)
MAP_C = dict(MAP_A, path="C:/library/two/extra.osu", folder="C:/library/two",
             file="extra.osu", md5="c" * 32, title="Second Song", map_id=20,
             set_id=2, mode=3, mode_name="mania")


class DatasetPickerModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.model_failures = []
        self.previous_handler = qInstallMessageHandler(self._qt_message)

    def _qt_message(self, kind, context, message):
        if "FAIL!" in message:
            self.model_failures.append(message)
        if self.previous_handler is not None:
            self.previous_handler(kind, context, message)

    def tearDown(self):
        qInstallMessageHandler(self.previous_handler)
        self.assertEqual(self.model_failures, [], "Qt model tester reported a contract violation")

    def test_model_exposes_groups_and_difficulties_through_valid_qt_indexes(self):
        prepared = prepare_picker_data([MAP_A, MAP_B, MAP_C])
        model = DatasetPickerModel(prepared)
        tester = QAbstractItemModelTester(
            model, QAbstractItemModelTester.FailureReportingMode.Warning)
        self.assertEqual(model.rowCount(), 2)
        self.assertEqual(model.columnCount(), 4)
        group = model.index(0, 0)
        child = model.index(1, 0, group)
        self.assertEqual(model.rowCount(group), 2)
        self.assertEqual(model.parent(child), group)
        self.assertEqual(model.data(child), "Hard")
        self.assertEqual(model.data(child, ROLE_MAP), "md5:" + "b" * 32)
        self.assertTrue(model.data(group, ROLE_GROUP))
        self.assertEqual(model.rowCount(model.index(0, 1)), 0)
        self.assertFalse(model.index(3, 0).isValid())
        self.assertFalse(model.parent(group).isValid())
        self.assertEqual(model.headerData(3, Qt.Orientation.Horizontal), "Tag overrides")
        self.assertIsNotNone(tester)

    def test_group_checks_and_bulk_updates_keep_all_children_in_the_state(self):
        model = DatasetPickerModel(prepare_picker_data([MAP_A, MAP_B, MAP_C]))
        group = model.index(0, 0)
        easy = model.index(0, 0, group)
        hard = model.index(1, 0, group)
        self.assertTrue(model.setData(easy, Qt.CheckState.Checked, Qt.ItemDataRole.CheckStateRole))
        self.assertEqual(model.data(group, Qt.ItemDataRole.CheckStateRole), Qt.CheckState.PartiallyChecked)
        self.assertTrue(model.setData(group, Qt.CheckState.Checked.value, Qt.ItemDataRole.CheckStateRole))
        self.assertEqual(model.selected_keys, frozenset({"md5:" + "a" * 32, "md5:" + "b" * 32}))
        self.assertEqual(model.data(hard, Qt.ItemDataRole.CheckStateRole), Qt.CheckState.Checked)
        model.set_checked_keys({"md5:" + "b" * 32}, False)
        self.assertEqual(model.data(group, Qt.ItemDataRole.CheckStateRole), Qt.CheckState.PartiallyChecked)
        self.assertTrue(model.setData(group, Qt.CheckState.PartiallyChecked, Qt.ItemDataRole.CheckStateRole))
        self.assertFalse(model.selected_keys)
        self.assertFalse(model.flags(model.index(0, 1, group)) & Qt.ItemFlag.ItemIsEditable)
        self.assertTrue(model.flags(model.index(0, 3, group)) & Qt.ItemFlag.ItemIsEditable)
        self.assertFalse(model.flags(model.index(0, 1, group)) & Qt.ItemFlag.ItemIsUserCheckable)

    def test_override_edits_keep_missing_empty_and_null_separate_from_votes(self):
        model = DatasetPickerModel(prepare_picker_data([MAP_A, MAP_B, MAP_C]))
        keys = {"md5:" + letter * 32 for letter in "abc"}
        model.set_checked_keys(keys)
        easy = model.index_for_key("md5:" + "a" * 32, 3)
        hard = model.index_for_key("md5:" + "b" * 32, 3)
        extra = model.index_for_key("md5:" + "c" * 32, 3)
        self.assertEqual(model.metadata_overrides(), {})
        model.set_tag_dictionary({1: "technical", 2: "stream"})
        self.assertTrue(model.setData(easy, "2, 1"))
        self.assertTrue(model.setData(hard, "none"))
        self.assertTrue(model.setData(extra, "api"))
        self.assertEqual(model.metadata_overrides(), {
            "a" * 32: {"UserTagOverrides": [2, 1]},
            "b" * 32: {"UserTagOverrides": []},
            "c" * 32: {"UserTagOverrides": None},
        })
        self.assertFalse(model.setData(easy, "99"))
        self.assertFalse(model.setData(easy, "invalid"))
        self.assertEqual(model.data(easy), "2, 1")
        self.assertEqual(model.data(hard), "-")
        self.assertFalse(model.setData(model.index_for_key("md5:" + "a" * 32, 1), "edited"))
        model.set_votes({"md5:" + "a" * 32: {"top_tag_ids": [
            {"tag_id": 1, "count": 7, "tag_name": "technical"}]},
            "md5:" + "b" * 32: {"top_tag_ids": []}})
        self.assertEqual(model.data(model.index_for_key("md5:" + "a" * 32, 1)), "mapper-tag")
        self.assertEqual(model.data(model.index_for_key("md5:" + "a" * 32, 2)), "technical ×7")
        self.assertEqual(model.data(model.index_for_key("md5:" + "b" * 32, 2)), "no votes")
        model.set_votes({"md5:" + "a" * 32: {"top_tag_ids": []}})
        self.assertEqual(model.metadata_overrides()["a" * 32], {
            "TopTagIds": [], "TopTagCounts": [], "UserTagOverrides": [2, 1]})
        model.set_checked_keys({"md5:" + "b" * 32}, False)
        self.assertNotIn("b" * 32, model.metadata_overrides())

    def test_status_metadata_uses_selected_local_md5s_and_detached_status_only_records(self):
        checksumless = dict(MAP_C, md5="")
        model = DatasetPickerModel(prepare_picker_data([
            dict(MAP_A, md5="A" * 32), MAP_B, MAP_C, checksumless]))
        a, b = "md5:" + "a" * 32, "md5:" + "b" * 32
        path = "path:" + checksumless["path"]
        pending = {"status": "pending", "ranked": 0,
                   "beatmapset_status": "ranked", "beatmapset_ranked": 1}
        loved = {"status": "loved", "ranked": 4,
                 "beatmapset_status": "loved", "beatmapset_ranked": 4}
        model.set_statuses({a: dict(pending, top_tag_ids=[], checksum="server checksum"),
                            b: loved, path: pending,
                            "md5:" + "f" * 32: pending})
        loved["status"] = "changed after installation"
        model.set_checked_keys(model.prepared.keys)
        self.assertEqual(model.status_metadata(), {"a" * 32: pending, "b" * 32: {
            "status": "loved", "ranked": 4,
            "beatmapset_status": "loved", "beatmapset_ranked": 4}})
        self.assertNotIn("md5:" + "f" * 32, model.state.statuses)
        self.assertEqual(model.metadata_overrides(), {})
        model.set_votes({a: {"top_tag_ids": []}})
        self.assertEqual(model.metadata_overrides(), {
            "a" * 32: {"TopTagIds": [], "TopTagCounts": []}})
        result = model.status_metadata()
        result["a" * 32]["ranked"] = 4
        self.assertEqual(model.status_metadata()["a" * 32], pending)
        model.set_checked_keys({a}, False)
        self.assertEqual(set(model.status_metadata()), {"b" * 32})
        model.set_checked_keys({a})
        self.assertEqual(model.status_metadata()["a" * 32], pending)

    def test_status_updates_distinguish_omitted_failed_keys_from_successful_unknowns(self):
        model = DatasetPickerModel(prepare_picker_data([MAP_A, MAP_B]))
        a, b = "md5:" + "a" * 32, "md5:" + "b" * 32
        known = {"status": "ranked", "ranked": 1,
                 "beatmapset_status": "loved", "beatmapset_ranked": 4}
        unknown = {"status": None, "ranked": None,
                   "beatmapset_status": None, "beatmapset_ranked": None}
        model.set_checked_keys({a, b})
        model.set_statuses({a: known})
        model.set_statuses({})
        self.assertEqual(model.status_metadata(), {"a" * 32: known})
        model.set_statuses({b: {}})
        self.assertEqual(model.status_metadata(), {"a" * 32: known, "b" * 32: unknown})
        model.set_statuses({a: {"status": "unrecognized", "ranked": 0}})
        self.assertEqual(model.status_metadata()["a" * 32], {
            **unknown, "status": "unrecognized", "ranked": 0})

    def test_membership_filter_preserves_hidden_checks_and_parent_affects_hidden_children(self):
        prepared = prepare_picker_data([MAP_A, MAP_B, MAP_C])
        model = DatasetPickerModel(prepared)
        proxy = MembershipFilterProxy()
        proxy.setSourceModel(model)
        generation = proxy.begin_query()
        matches = match_picker_data(prepared, '"First Song" Easy', generation=generation)
        self.assertTrue(proxy.apply_matches(matches))
        self.assertEqual(proxy.rowCount(), 1)
        parent = proxy.index(0, 0)
        self.assertEqual(proxy.rowCount(parent), 1)
        proxy.select_visible()
        self.assertEqual(model.selected_keys, frozenset({"md5:" + "a" * 32}))
        proxy.setData(parent, Qt.CheckState.Checked, Qt.ItemDataRole.CheckStateRole)
        self.assertEqual(model.selected_keys, frozenset({"md5:" + "a" * 32, "md5:" + "b" * 32}))
        generation = proxy.begin_query()
        self.assertTrue(proxy.apply_matches(match_picker_data(
            prepared, "Second", generation=generation)))
        proxy.select_visible()
        self.assertEqual(len(model.selected_keys), 3)
        generation = proxy.begin_query()
        self.assertTrue(proxy.apply_matches(match_picker_data(
            prepared, "First", collection_keys={"md5:" + "c" * 32}, generation=generation)))
        self.assertEqual(proxy.rowCount(), 0)
        self.assertEqual(len(model.selected_keys), 3)

    def test_pending_queries_prevent_visible_selection_and_reject_old_completions(self):
        prepared = prepare_picker_data([MAP_A, MAP_B, MAP_C])
        model = DatasetPickerModel(prepared)
        proxy = MembershipFilterProxy()
        proxy.setSourceModel(model)
        old = proxy.begin_query()
        current = proxy.begin_query()
        with self.assertRaises(RuntimeError):
            proxy.select_visible()
        self.assertFalse(proxy.apply_matches(match_picker_data(prepared, "Easy", generation=old)))
        self.assertTrue(proxy.apply_matches(match_picker_data(prepared, "Second", generation=current)))
        proxy.select_visible()
        self.assertEqual(model.selected_keys, frozenset({"md5:" + "c" * 32}))
        other = prepare_picker_data([MAP_A])
        self.assertFalse(proxy.apply_matches(match_picker_data(other, generation=current)))

    def test_reset_filter_clears_pending_state_and_invalidates_in_flight_results(self):
        prepared = prepare_picker_data([MAP_A, MAP_B, MAP_C])
        model = DatasetPickerModel(prepared)
        proxy = MembershipFilterProxy()
        proxy.setSourceModel(model)
        generation = proxy.begin_query()
        self.assertTrue(proxy.apply_matches(
            match_picker_data(prepared, "Second", generation=generation)))
        self.assertEqual(proxy.rowCount(), 1)
        stale = proxy.begin_query()
        proxy.reset_filter()
        self.assertEqual(proxy.rowCount(), 2)
        self.assertFalse(proxy.apply_matches(
            match_picker_data(prepared, "Second", generation=stale)))
        proxy.select_visible()
        self.assertEqual(len(model.selected_keys), 3)

    def test_catalog_reset_preserves_only_surviving_keys_and_invalidates_search_results(self):
        prepared = prepare_picker_data([MAP_A, MAP_B, MAP_C])
        model = DatasetPickerModel(prepared)
        proxy = MembershipFilterProxy()
        proxy.setSourceModel(model)
        old_generation = proxy.begin_query()
        model.set_checked_keys({"md5:" + "a" * 32, "md5:" + "b" * 32})
        model.setData(model.index_for_key("md5:" + "a" * 32, 3), "1")
        model.setData(model.index_for_key("md5:" + "b" * 32, 3), "none")
        model.set_votes({"md5:" + "b" * 32: {"top_tag_ids": []}})
        model.set_statuses({"md5:" + letter * 32: {"status": "ranked", "ranked": 1}
                            for letter in "abc"})
        previous = QPersistentModelIndex(model.index_for_key("md5:" + "a" * 32))
        replacement = prepare_picker_data([MAP_A, MAP_C])
        removed = model.install(replacement)
        self.assertEqual(removed, frozenset({"md5:" + "b" * 32}))
        self.assertFalse(previous.isValid())
        self.assertEqual(model.selected_keys, frozenset({"md5:" + "a" * 32}))
        self.assertEqual(model.metadata_overrides(), {"a" * 32: {"UserTagOverrides": [1]}})
        self.assertNotIn("md5:" + "b" * 32, model.state.overrides)
        self.assertNotIn("md5:" + "b" * 32, model.state.votes)
        self.assertEqual(set(model.state.statuses), {"md5:" + letter * 32 for letter in "ac"})
        self.assertEqual(model.status_metadata(), {"a" * 32: {
            "status": "ranked", "ranked": 1,
            "beatmapset_status": None, "beatmapset_ranked": None}})
        self.assertFalse(proxy.apply_matches(match_picker_data(
            prepared, "Hard", generation=old_generation)))
        model.install(prepare_picker_data([MAP_A]), preserve_state=False)
        self.assertFalse(model.selected_keys)
        self.assertEqual(model.state.overrides, {})
        self.assertEqual(model.state.votes, {})
        self.assertEqual(model.state.statuses, {})
        self.assertEqual(model.status_metadata(), {})

    def test_proxy_edit_updates_the_correct_source_difficulty(self):
        model = DatasetPickerModel(prepare_picker_data([MAP_A, MAP_B, MAP_C]))
        proxy = MembershipFilterProxy()
        proxy.setSourceModel(model)
        tester = QAbstractItemModelTester(
            proxy, QAbstractItemModelTester.FailureReportingMode.Warning)
        generation = proxy.begin_query()
        proxy.apply_matches(match_picker_data(model.prepared, "Hard", generation=generation))
        proxy.sort(0, Qt.SortOrder.DescendingOrder)
        index = proxy.index(0, 3, proxy.index(0, 0))
        self.assertTrue(proxy.setData(index, "2"))
        model.set_checked_keys({"md5:" + "a" * 32, "md5:" + "b" * 32})
        self.assertEqual(model.metadata_overrides(), {"b" * 32: {"UserTagOverrides": [2]}})
        self.assertEqual(proxy.data(index, Qt.ItemDataRole.EditRole), "2")
        self.assertIsNotNone(tester)

    def test_worker_preparation_groups_realm_guids_and_snapshots_mutable_inputs(self):
        first = dict(MAP_A, source_type="lazer", source_root="C:/lazer",
                     set_guid="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", beatmap_guid="map-a",
                     tags=["original"])
        same_set = dict(MAP_B, source_type="lazer", source_root="C:/lazer",
                        set_guid="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", beatmap_guid="map-b",
                        title="Per-difficulty title")
        another_set = dict(MAP_C, source_type="lazer", source_root="C:/lazer",
                           set_guid="bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", beatmap_guid="map-c",
                           set_id=-1)
        other_root = dict(MAP_A, source_type="lazer", source_root="D:/lazer",
                          set_guid="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", beatmap_guid="map-d",
                          md5="d" * 32)
        duplicate = dict(first, md5="A" * 32, version="duplicate")
        with ThreadPoolExecutor(max_workers=1) as pool:
            prepared = pool.submit(prepare_picker_data,
                                   [first, same_set, another_set, other_root, duplicate]).result()
        first["tags"].append("later change")
        model = DatasetPickerModel(prepared)
        self.assertIs(model.prepared, prepared)
        self.assertEqual(model.rowCount(), 3)
        self.assertEqual(model.rowCount(model.index(0, 0)), 2)
        self.assertEqual(len(prepared.records), 4)
        self.assertEqual(model.data(model.index_for_key("md5:" + "a" * 32, 1)), "original")
        with self.assertRaises(TypeError):
            prepared.records[0]["title"] = "edited"
        with self.assertRaises(AttributeError):
            prepared.records[0].title = "edited"
        self.assertEqual(match_picker_data(prepared, '"First Song"').keys,
                         frozenset({"md5:" + "a" * 32, "md5:" + "d" * 32}))
        model.set_checked_keys(set(prepared.keys))
        self.assertEqual(model.selected_mapset_count, 3)
        self.assertEqual(len(model.selected_records), 4)

    def test_unknown_measurements_stay_unknown_and_search_matches_public_semantics(self):
        unknown = dict(MAP_C, bpm=None, total_objects=None,
                       circles=None, sliders=None, spinners=None)
        prepared = prepare_picker_data([MAP_A, MAP_B, unknown])
        model = DatasetPickerModel(prepared)
        tooltip = model.data(model.index_for_key("md5:" + "c" * 32), Qt.ItemDataRole.ToolTipRole)
        self.assertIn("unknown objects", tooltip)
        self.assertIn("BPM unknown", tooltip)
        self.assertEqual(match_picker_data(prepared, "10").keys, frozenset({"md5:" + "a" * 32}))
        self.assertEqual(match_picker_data(prepared, "mania").keys, frozenset({"md5:" + "c" * 32}))
        self.assertEqual(match_picker_data(prepared, filters={"max_objects": 30}).keys,
                         frozenset({"md5:" + "a" * 32, "md5:" + "b" * 32}))
        self.assertEqual(match_picker_data(prepared, filters={"max_bpm": 180}).keys,
                         frozenset({"md5:" + "a" * 32, "md5:" + "b" * 32}))
        self.assertFalse(match_picker_data(prepared, collection_keys=set()).keys)
        with self.assertRaises(ValueError):
            match_picker_data(prepared, filters={"unknown_filter": 1})

    def test_preparation_accepts_local_beatmaps_and_cancels_without_partial_publication(self):
        prepared = prepare_picker_data([LocalBeatmap.from_dict(MAP_A)])
        self.assertEqual(prepared.keys, ("md5:" + "a" * 32,))
        with self.assertRaises(ScanCancelled):
            prepare_picker_data([MAP_A], cancel=lambda: True)
        with self.assertRaises(ScanCancelled):
            prepare_picker_data([], cancel=lambda: True)
        with self.assertRaises(ScanCancelled):
            match_picker_data(prepared, cancel=lambda: True)
        large = prepare_picker_data(dict(MAP_A, md5=f"{index:032x}", map_id=index)
                                    for index in range(600))
        self.assertEqual(len(match_picker_data(large, filters={"limit": 257}).keys), 257)
        model = DatasetPickerModel(large)
        self.assertEqual(model.rowCount(), 1)
        self.assertEqual(model.rowCount(model.index(0, 0)), 600)


if __name__ == "__main__":
    unittest.main()
