"""Offline picker -> Training page -> real import job -> parquet regressions."""

import copy
import datetime as dt
import json
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
from PyQt6.QtCore import QEventLoop, Qt, QTimer
from PyQt6.QtWidgets import QApplication

from desktop import dataset_picker
from desktop.osu_api import InMemoryCredentialStore, OsuApiError
from desktop.training_jobs import DatasetImportJob
from desktop.training_page import TrainingPage
from make_mmrs_dataset import STATUS_CODES
from test_dataset_selection import SelectionFixtureCase


SOURCE_STAMP = dt.datetime(2016, 5, 14, 12, 34, 56)
DATE_COLUMNS = ("BeatmapSetLastUpdated", "RankedDate", "SubmittedDate", "LastUpdated")
IDENTITY_COLUMNS = ("Id", "BeatmapSetId", "BeatmapSetFolder", "BeatmapFile", "AudioFile")


class FakeClient:
    """Normalized API payloads, following test_dataset_picker_qt's client pattern."""

    def __init__(self):
        self.sets = {}
        self.failed_sets = set()
        self.empty_votes = False
        self.calls = []

    def fetch_tags(self):
        return {"tag_types": [], "tags": [
            {"id": 12, "name": "aim", "description": "", "tag_type_id": 1},
            {"id": 34, "name": "speed", "description": "", "tag_type_id": 1},
        ]}

    def fetch_beatmapset(self, set_id, tag_dictionary=None, include_raw=False):
        self.calls.append(set_id)
        if set_id in self.failed_sets:
            raise OsuApiError("offline fixture fetch failure")
        payload = copy.deepcopy(self.sets[set_id])
        for beatmap in payload["beatmaps"]:
            beatmap["top_tag_ids"] = ([] if self.empty_votes else [
                {"tag_id": 12, "count": 7, "tag_name": (tag_dictionary or {}).get(12)},
            ])
        if not include_raw:
            payload.pop("raw", None)
        return payload


def wait_until(predicate, timeout=15000):
    """Wait on a condition with owned, stopped timers rather than a late callback."""
    if predicate():
        return True
    loop = QEventLoop()
    poll = QTimer()
    poll.setInterval(5)
    poll.timeout.connect(lambda: loop.quit() if predicate() else None)
    deadline = QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    poll.start()
    deadline.start(timeout)
    try:
        loop.exec()
    finally:
        poll.stop()
        deadline.stop()
    return bool(predicate())


class MetadataStatusIntegrationTests(SelectionFixtureCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        super().setUp()
        self.client = FakeClient()
        self.widgets = []
        self.addCleanup(self._shutdown_widgets)
        self.page = self._new_page()
        self.requests, self.results, self.failures, self.cancellations = [], [], [], []
        self.assertIsInstance(self.page.import_job, DatasetImportJob)
        self.assertFalse(self.page.apply_metadata_to_all_statuses.isChecked())
        self.page.import_requested.connect(self.requests.append)
        self.page.import_requested.connect(self.page.start_import)
        self.page.import_job.completed.connect(self.results.append)
        self.page.import_job.failed.connect(self.failures.append)
        self.page.import_job.cancelled.connect(lambda: self.cancellations.append(True))

    def _new_page(self):
        page = TrainingPage(credential_store=InMemoryCredentialStore(),
                            client_factory=lambda: self.client)
        self.widgets.append(page)
        return page

    def _shutdown_widgets(self):
        for widget in reversed(self.widgets):
            widget.shutdown()
        self.app.processEvents()
        for widget in reversed(self.widgets):
            widget.deleteLater()
        self.app.processEvents()

    def _add_map(self, version, map_id, *, set_id=100, status="ranked",
                 ranked=None, parent_status="ranked"):
        path = self.write_diff(self.sources / f"{set_id} Artist - Song", version=version,
                               map_id=map_id, set_id=set_id)
        payload = self.client.sets.setdefault(set_id, {
            "id": set_id, "title": "Remote title must not replace local metadata",
            "artist": "Remote artist", "user_id": 999999,
            "status": parent_status, "ranked": STATUS_CODES.get(parent_status),
            "beatmaps": [], "raw": {"beatmaps": []},
        })
        # Different local checksums may deliberately share one online beatmap ID.
        if not any(beatmap["id"] == map_id for beatmap in payload["beatmaps"]):
            payload["beatmaps"].append({
                "id": map_id, "beatmapset_id": set_id, "version": "Remote version",
                "status": status, "ranked": STATUS_CODES.get(status) if ranked is None else ranked,
                "user_id": 999999, "top_tag_ids": [],
            })
            payload["raw"]["beatmaps"].append({"id": map_id, "checksum": self.md5(path)})
        return path

    def _new_picker(self):
        stamp = SOURCE_STAMP.timestamp()
        for path in self.sources.rglob("*"):
            if path.is_file():
                os.utime(path, (stamp, stamp))
        dialog = dataset_picker.DatasetPickerDialog(
            initial_source_type="map_folder", initial_source_path=str(self.sources),
            auto_scan=False, credential_store=InMemoryCredentialStore(),
            client_factory=lambda: self.client,
        )
        self.widgets.append(dialog)
        finished = []
        slot = lambda: finished.append(True)
        dialog.scan_finished.connect(slot)
        try:
            dialog.rescan(force_refresh=False)
            self.assertTrue(wait_until(lambda: bool(finished)), "Local fixture scan timed out")
        finally:
            dialog.scan_finished.disconnect(slot)
        self.assertIsNone(dialog._scan_thread)
        self.assertEqual(len(dialog._model.prepared.records), len(list(self.sources.rglob("*.osu"))))
        return dialog

    def _select(self, dialog, paths):
        selected = {f"md5:{self.md5(path)}" for path in paths}
        self.assertTrue(selected <= set(dialog._model.prepared.keys))
        for key in dialog._model.prepared.keys:
            index = dialog._model.index_for_key(key)
            desired = Qt.CheckState.Checked if key in selected else Qt.CheckState.Unchecked
            if dialog._model.data(index, Qt.ItemDataRole.CheckStateRole) != desired:
                self.assertTrue(dialog._model.setData(index, desired, Qt.ItemDataRole.CheckStateRole))
        self.assertEqual(set(dialog.picker_result()["selected_checksums"]),
                         {self.md5(path) for path in paths})

    def _fetch(self, dialog):
        finished = []
        slot = lambda: finished.append(True)
        dialog.tags_fetched.connect(slot)
        try:
            self.assertTrue(dialog.fetch_tags_button.isEnabled())
            dialog.fetch_tags_button.click()
            self.assertTrue(wait_until(lambda: bool(finished)),
                            f"Fixture fetch timed out: {dialog.message_label.text()}")
        finally:
            dialog.tags_fetched.disconnect(slot)
        self.assertIsNone(dialog._api_thread)
        return dialog.picker_result()

    def _build(self, dialog, *, status, mapper_id, year, apply_all=False):
        result = dialog.picker_result()
        self.page._apply_picker_result(result)
        self.page.dataset_path.setText(str(self.output))
        index = self.page.dataset_status.findData(status)
        self.assertGreaterEqual(index, 0)
        self.page.dataset_status.setCurrentIndex(index)
        self.page.mapper_id.setText(str(mapper_id))
        self.page.dataset_year.setText("" if year is None else str(year))
        self.page.apply_metadata_to_all_statuses.setChecked(apply_all)
        previous_results = len(self.results)
        previous_requests = len(self.requests)
        self.page._request_import()
        self.assertEqual(len(self.requests), previous_requests + 1,
                         self.page.validation_label.text())
        request = self.requests[-1]
        self.assertEqual(request["status_metadata"], result["status_metadata"])
        self.assertIs(request["apply_metadata_to_all_statuses"], apply_all)
        self.assertEqual(set(request["selected_checksums"]), set(result["selected_checksums"]))
        self.assertEqual(set(request["selected_paths"]), set(result["selected_paths"]))
        self.assertEqual(request["metadata_overrides"], result["metadata_overrides"])
        self.assertEqual(request.get("tags_metadata"), result["tags_metadata"])
        self.assertIsNone(request.get("api_metadata"))
        self.assertTrue(wait_until(lambda: len(self.results) > previous_results
                                   or bool(self.failures) or bool(self.cancellations)
                                   or not self.page.import_job.running),
                        "Real dataset import job timed out")
        self.assertFalse(self.page.import_job.running)
        self.assertEqual(self.failures, [], self.page.import_status.text())
        self.assertEqual(self.cancellations, [])
        self.assertEqual(len(self.results), previous_results + 1,
                         self.page.import_status.text())
        self.assertEqual(json.loads((self.output / "tags.json").read_text(encoding="utf-8")),
                         result["tags_metadata"])
        return self.results[-1]

    def _metadata(self):
        frame = self.read_metadata().set_index("Checksum").sort_index()
        self.assertTrue(frame.index.is_unique)
        for column in ("Id", "BeatmapSetId", "Ranked", "BeatmapSetRanked", "UserId", "BeatmapSetUserId"):
            self.assertTrue(pd.api.types.is_integer_dtype(frame[column]), column)
        self.assertEqual(set(frame["Title"]), {"Song"})
        self.assertEqual(set(frame["Artist"]), {"Artist"})
        return frame

    def _assert_status(self, row, status, parent_status=None):
        parent_status = status if parent_status is None else parent_status
        self.assertEqual((row["Status"], row["Ranked"]), (status, STATUS_CODES[status]))
        self.assertEqual((row["BeatmapSetStatus"], row["BeatmapSetRanked"]),
                         (parent_status, STATUS_CODES[parent_status]))

    def _assert_manual(self, row, status, mapper_id, year):
        self._assert_status(row, status)
        self.assertEqual((row["UserId"], row["BeatmapSetUserId"]), (mapper_id, mapper_id))
        for column in DATE_COLUMNS:
            self.assertEqual(row[column], pd.Timestamp(SOURCE_STAMP.replace(year=year)), column)

    def _pin_copied_files(self):
        # Different from source mtimes: a copy2 of unchanged bytes is observable.
        stamp = int(dt.datetime(2001, 1, 2, 3, 4, 5).timestamp() * 1_000_000_000)
        for path in (self.output / "data").rglob("*"):
            if path.is_file():
                os.utime(path, ns=(stamp, stamp))
        snapshot = self._copied_files()
        self.assertTrue(snapshot)
        return snapshot

    def _copied_files(self):
        return {path.relative_to(self.output / "data").as_posix():
                (path.read_bytes(), path.stat().st_mtime_ns)
                for path in (self.output / "data").rglob("*") if path.is_file()}

    def _assert_refresh(self, summary, total):
        self.assertEqual((summary.maps_added, summary.mapsets_added, summary.total_maps),
                         (0, 0, total))
        self.assertTrue(summary.skipped)
        self.assertTrue(all(skip.reason == "already present in dataset" for skip in summary.skipped))

    def test_default_and_checked_refreshes_keep_selection_tags_and_copied_files(self):
        statuses = ("graveyard", "wip", "pending", "ranked", "approved", "qualified", "loved")
        maps = {status: self._add_map(status, 1000 + index, status=status)
                for index, status in enumerate(statuses)}
        sibling = self._add_map("Unselected sibling", 1099, status="loved")
        same_id = self._add_map("Different checksum same online ID", 1003, status="ranked")
        self.assertNotEqual(self.md5(maps["ranked"]), self.md5(same_id))
        all_paths = [*maps.values(), sibling, same_id]
        dialog = self._new_picker()
        self._select(dialog, all_paths)
        self._fetch(dialog)
        first = self._build(dialog, status="pending", mapper_id=111, year=2030)
        self.assertEqual(first.maps_added, len(all_paths))
        initial = self._metadata()
        for status, path in maps.items():
            with self.subTest(stage="new rows", status=status):
                row = initial.loc[self.md5(path)]
                if status in ("graveyard", "wip", "pending"):
                    self._assert_manual(row, "pending", 111, 2030)
                else:
                    self._assert_status(row, status, "ranked")
                    self.assertEqual((row["UserId"], row["BeatmapSetUserId"]), (-1, -1))
                    for column in DATE_COLUMNS:
                        self.assertEqual(row[column], pd.Timestamp(SOURCE_STAMP))

        # The MMRS schema requires unique stored IDs, so one local variant is
        # allocated a new ID. Select that variant and leave the online-ID owner
        # unselected: a mistaken online-ID refresh would modify the wrong row.
        if initial.loc[self.md5(maps["ranked"]), "Id"] == 1003:
            maps["ranked"], same_id = same_id, maps["ranked"]
        self.assertEqual(initial.loc[self.md5(same_id), "Id"], 1003)
        self.assertNotEqual(initial.loc[self.md5(maps["ranked"]), "Id"], 1003)
        untouched = [self.md5(sibling), self.md5(same_id)]
        files = self._pin_copied_files()
        self._select(dialog, list(maps.values()))
        self.client.empty_votes = True
        fetched = self._fetch(dialog)
        targeted = {self.md5(path) for path in maps.values()}
        self.assertEqual(set(fetched["status_metadata"]), targeted)
        self.assertEqual(set(fetched["metadata_overrides"]), targeted)
        self.assertEqual(set(fetched["tags_metadata"]["beatmaps"]), targeted)
        # The fetch matched siblings in memory; only selected checksums may persist.
        self.assertIn(f"md5:{self.md5(sibling)}", dialog._model.state.statuses)
        index = dialog._model.index_for_key(f"md5:{self.md5(maps['ranked'])}")
        self.assertTrue(dialog._model.setData(index.siblingAtColumn(3), "34", Qt.ItemDataRole.EditRole))
        second = self._build(dialog, status="ranked", mapper_id=777, year=2031)
        self._assert_refresh(second, len(all_paths))
        refreshed = self._metadata()
        pd.testing.assert_frame_equal(initial.loc[untouched], refreshed.loc[untouched])
        pd.testing.assert_frame_equal(initial[list(IDENTITY_COLUMNS)], refreshed[list(IDENTITY_COLUMNS)])
        self.assertEqual(self._copied_files(), files)
        for status, path in maps.items():
            with self.subTest(stage="default refresh", status=status):
                row = refreshed.loc[self.md5(path)]
                if status in ("graveyard", "wip", "pending"):
                    self._assert_manual(row, "ranked", 777, 2031)
                else:
                    self._assert_status(row, status, "ranked")
                    pd.testing.assert_series_equal(row[["UserId", "BeatmapSetUserId", *DATE_COLUMNS]],
                                                   initial.loc[self.md5(path),
                                                               ["UserId", "BeatmapSetUserId", *DATE_COLUMNS]])
                self.assertEqual(list(row["TopTagIds"]), [])
                self.assertEqual(list(row["TopTagCounts"]), [])
        self.assertEqual(list(refreshed.loc[self.md5(maps["ranked"]), "UserTagOverrides"]), [34])

        third = self._build(dialog, status="pending", mapper_id=888, year=2032, apply_all=True)
        self._assert_refresh(third, len(all_paths))
        forced = self._metadata()
        for path in maps.values():
            self._assert_manual(forced.loc[self.md5(path)], "pending", 888, 2032)
        pd.testing.assert_frame_equal(initial.loc[untouched], forced.loc[untouched])
        pd.testing.assert_frame_equal(initial[list(IDENTITY_COLUMNS)], forced[list(IDENTITY_COLUMNS)])
        self.assertEqual(self._copied_files(), files)
        self.assertEqual(list(forced.loc[self.md5(maps["ranked"]), "UserTagOverrides"]), [34])
        self.assertTrue(self.page.apply_metadata_to_all_statuses.isChecked())
        self.assertFalse(self._new_page().apply_metadata_to_all_statuses.isChecked())

    def test_failed_fetches_saved_parent_numeric_pending_and_blank_year_round_trip(self):
        known = self._add_map("Saved ranked", 2010, set_id=201, status="ranked",
                              parent_status="approved")
        saved_parent = self._add_map("Saved parent", 2020, set_id=202, status=None,
                                     parent_status="loved")
        numeric = self._add_map("Numeric pending", 2030, set_id=203, status="unknown",
                                ranked=0, parent_status="loved")
        parent_only = self._add_map("Fetched parent", 2040, set_id=204, status=None,
                                    parent_status="loved")
        unknown = self._add_map("Unknown", 2050, set_id=205, status="unknown",
                                ranked=999, parent_status=None)
        paths = [known, saved_parent, numeric, parent_only, unknown]
        dialog = self._new_picker()
        self._select(dialog, paths)
        fetched = self._fetch(dialog)
        self.assertEqual(fetched["status_metadata"][self.md5(numeric)]["ranked"], 0)
        first = self._build(dialog, status="ranked", mapper_id=111, year=2030)
        self.assertEqual(first.maps_added, len(paths))
        seeded = self._metadata()
        self._assert_status(seeded.loc[self.md5(known)], "ranked", "approved")
        self._assert_status(seeded.loc[self.md5(parent_only)], "loved")
        self._assert_manual(seeded.loc[self.md5(numeric)], "ranked", 111, 2030)
        # With no known fetched or saved status, Graveyard permits the overrides.
        self._assert_manual(seeded.loc[self.md5(unknown)], "ranked", 111, 2030)
        # A legacy row can have a known saved parent and no usable difficulty pair.
        seeded.at[self.md5(saved_parent), "Status"] = "unknown"
        seeded.at[self.md5(saved_parent), "Ranked"] = 999
        seeded.reset_index().to_parquet(self.output / "metadata.parquet", index=False)
        before = self._metadata()
        files = self._pin_copied_files()

        self.client.failed_sets = {201, 202}
        self.client.empty_votes = True
        retained = self._fetch(dialog)
        for path in (known, saved_parent):
            checksum = self.md5(path)
            self.assertEqual(retained["status_metadata"][checksum], fetched["status_metadata"][checksum])
            self.assertEqual(retained["metadata_overrides"][checksum], fetched["metadata_overrides"][checksum])
        self.assertIn("2 request errors", dialog.message_label.text())

        # A fresh picker has no successful status record for the failed requests;
        # the importer must obtain protection from the existing parquet instead.
        fresh = self._new_picker()
        self._select(fresh, paths)
        result = self._fetch(fresh)
        self.assertEqual(set(result["status_metadata"]),
                         {self.md5(path) for path in (numeric, parent_only, unknown)})
        summary = self._build(fresh, status="pending", mapper_id=777, year=None)
        self._assert_refresh(summary, len(paths))
        after = self._metadata()
        self._assert_status(after.loc[self.md5(known)], "ranked", "approved")
        self._assert_status(after.loc[self.md5(saved_parent)], "loved")
        self._assert_status(after.loc[self.md5(parent_only)], "loved")
        self._assert_status(after.loc[self.md5(unknown)], "ranked")
        self._assert_manual(after.loc[self.md5(numeric)], "pending", 777, 2030)
        protected = [self.md5(path) for path in (known, saved_parent, parent_only, unknown)]
        pd.testing.assert_frame_equal(before.loc[protected, ["UserId", "BeatmapSetUserId", *DATE_COLUMNS]],
                                      after.loc[protected, ["UserId", "BeatmapSetUserId", *DATE_COLUMNS]])
        pd.testing.assert_frame_equal(before[list(DATE_COLUMNS)], after[list(DATE_COLUMNS)])
        pd.testing.assert_frame_equal(before[list(IDENTITY_COLUMNS)], after[list(IDENTITY_COLUMNS)])
        for path in (known, saved_parent):
            row = after.loc[self.md5(path)]
            self.assertEqual(list(row["TopTagIds"]), [12])
            self.assertEqual(list(row["TopTagCounts"]), [7])
        for path in (numeric, parent_only, unknown):
            self.assertEqual(list(after.loc[self.md5(path), "TopTagIds"]), [])
            self.assertEqual(list(after.loc[self.md5(path), "TopTagCounts"]), [])
        self.assertEqual(self._copied_files(), files)


if __name__ == "__main__":
    unittest.main()
