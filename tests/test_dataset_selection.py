"""Importer selection/enrichment tests: selected checksums, metadata overrides,
tags.json publication, and the optional lazer collection manifest output."""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from desktop import training_datasets as td


THREE_CIRCLES = "256,192,1000,1,0\n256,192,1400,1,0\n256,192,1800,1,0"

OSU_TEMPLATE = """osu file format v14

[General]
AudioFilename: {audio}
Mode: {mode}

[Metadata]
Title: Song
TitleUnicode: 楽曲
Artist: Artist
ArtistUnicode: アーティスト
Creator: Mapper
Version: {version}
Tags: tag1 tag2
BeatmapID: {map_id}
BeatmapSetID: {set_id}

[Difficulty]
HPDrainRate: 5
CircleSize: 4
OverallDifficulty: 8
ApproachRate: 9
SliderMultiplier: 1.4
SliderTickRate: 1

[Events]
//Background and Video events

[TimingPoints]
500,400,4,2,0,60,1,0,4

[HitObjects]
{objects}
"""

TAGS_PAYLOAD = {
    "tag_types": [{"id": 1, "name": "Style", "description": "how it looks"}],
    "tags": [
        {"id": 1, "name": "style/messy", "description": "chaotic", "tag_type_id": 1},
        {"id": 2, "name": "rhythm/simple", "description": "simple", "tag_type_id": 1},
    ],
}


class SelectionFixtureCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mmrs-selection 日本語 '")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.sources = self.root / "sources"
        self.output = self.root / "dataset"
        self.sources.mkdir(parents=True)

    def write_diff(self, folder: Path, *, version, map_id, set_id,
                   audio_name="audio.mp3", audio_bytes=b"audio placeholder") -> Path:
        """Write one difficulty with its own audio so selection is observable."""
        folder.mkdir(parents=True, exist_ok=True)
        (folder / audio_name).write_bytes(audio_bytes)
        text = OSU_TEMPLATE.format(audio=audio_name, mode=0, version=version,
                                   map_id=map_id, set_id=set_id, objects=THREE_CIRCLES)
        path = folder / f"Song - {version}.osu"
        path.write_text(text, encoding="utf-8")
        return path

    def md5(self, path: Path) -> str:
        return hashlib.md5(path.read_bytes()).hexdigest()

    def read_metadata(self) -> pd.DataFrame:
        return pd.read_parquet(self.output / "metadata.parquet")


class ChecksumSelectionTests(SelectionFixtureCase):
    """selected_checksums imports only the named difficulties of a mapset."""

    def setUp(self):
        super().setUp()
        self.folder = self.sources / "111 Artist - Song A"
        self.insane = self.write_diff(self.folder, version="Insane", map_id=1111, set_id=111,
                                      audio_name="insane.mp3", audio_bytes=b"insane track")
        self.hard = self.write_diff(self.folder, version="Hard", map_id=1112, set_id=111,
                                    audio_name="hard.mp3", audio_bytes=b"hard track")
        self.extreme = self.write_diff(self.folder, version="Extreme", map_id=1113, set_id=111,
                                       audio_name="extreme.mp3", audio_bytes=b"extreme track")

    def test_selected_checksums_exclude_other_difficulties(self):
        summary = td.import_dataset(self.sources, self.output,
                                    selected_checksums=[self.md5(self.hard)])
        self.assertEqual(summary.maps_added, 1)
        self.assertEqual(summary.skipped, ())  # unselected diffs are intent, not skips
        metadata = self.read_metadata()
        self.assertEqual(list(metadata["Version"]), ["Hard"])
        self.assertEqual(list(metadata["Id"]), [1112])
        data_folder = self.output / "data" / "111 Artist - Song A"
        self.assertEqual({path.name for path in data_folder.iterdir()},
                         {"Song - Hard.osu", "hard.mp3"})

    def test_none_selection_still_imports_every_difficulty(self):
        summary = td.import_dataset(self.sources, self.output)
        self.assertEqual(summary.maps_added, 3)

    def test_empty_selection_is_rejected_and_imports_nothing(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            td.import_dataset(self.sources, self.output, selected_checksums=[])
        self.assertFalse((self.output / "metadata.parquet").exists())
        self.assertFalse((self.output / "data").exists())

    def test_unmatched_checksums_are_reported_and_never_import_everything(self):
        unknown = "0" * 32
        summary = td.import_dataset(self.sources, self.output,
                                    selected_checksums=[self.md5(self.hard), unknown])
        self.assertEqual(summary.maps_added, 1)  # the one real selection, not the library
        self.assertEqual(list(self.read_metadata()["Version"]), ["Hard"])
        self.assertEqual([skip.path for skip in summary.skipped], [unknown])
        self.assertIn("not found", summary.skipped[0].reason)
        only_unknown = td.import_dataset(
            self.sources, self.root / "dataset-2", selected_checksums={"f" * 32})
        self.assertEqual(only_unknown.maps_added, 0)
        self.assertFalse((self.root / "dataset-2" / "metadata.parquet").exists())

    def test_selection_accepts_uppercase_and_whitespace(self):
        noisy = f"  {self.md5(self.insane).upper()}  "
        summary = td.import_dataset(self.sources, self.output, selected_checksums=[noisy])
        self.assertEqual(summary.maps_added, 1)
        self.assertEqual(list(self.read_metadata()["Version"]), ["Insane"])

    def test_reselecting_a_subset_does_not_duplicate_difficulties(self):
        # Each fixture difficulty references its own audio, so a narrower
        # selection renames the audio-split output folders on re-import; the
        # already-imported difficulty must still not appear twice.
        first = td.import_dataset(self.sources, self.output,
                                  selected_checksums=[self.md5(self.extreme)])
        self.assertEqual(first.maps_added, 1)
        second = td.import_dataset(self.sources, self.output,
                                   selected_checksums=[self.md5(self.extreme),
                                                       self.md5(self.hard)])
        self.assertEqual(second.maps_added, 1)  # only Hard, never the library
        metadata = self.read_metadata()
        self.assertEqual(sorted(metadata["Id"]), [1112, 1113])
        checksums = metadata["Checksum"].tolist()
        self.assertEqual(checksums.count(self.md5(self.extreme)), 1)
        self.assertEqual([skip.reason for skip in second.skipped],
                         ["already present in dataset"])

    def test_invalid_selection_values_are_rejected(self):
        cases = (
            ["nothex"],
            [123],
            [self.md5(self.hard), None],
            "not-a-list",
            [self.md5(self.hard) + "extra"],
        )
        for selected in cases:
            with self.subTest(selected=selected), self.assertRaises(ValueError):
                td.import_dataset(self.sources, self.output, selected_checksums=selected)
        self.assertFalse((self.output / "metadata.parquet").exists())

    def test_explicit_osu_sources_import_only_the_selected_files(self):
        # The desktop UI implements stable selection by passing explicit .osu
        # sources; other difficulties of the same on-disk mapset stay excluded.
        # Each fixture difficulty references its own audio, so the mixed-audio
        # splitter publishes one folder per difficulty under data/.
        summary = td.import_dataset([self.insane, self.extreme], self.output)
        self.assertEqual(summary.maps_added, 2)
        metadata = self.read_metadata()
        self.assertEqual(set(metadata["Version"]), {"Insane", "Extreme"})
        self.assertNotIn(1112, set(metadata["Id"]))
        data_files = {path.name for path in (self.output / "data").rglob("*") if path.is_file()}
        self.assertEqual(data_files,
                         {"Song - Insane.osu", "insane.mp3", "Song - Extreme.osu", "extreme.mp3"})
        self.assertTrue(all(str(folder).startswith("111 Artist - Song A")
                            for folder in metadata["BeatmapSetFolder"]))

    def test_preview_counts_match_a_selected_import(self):
        preview = td.preview_import(self.sources, selected_checksums=[self.md5(self.extreme)])
        self.assertEqual((preview.mapsets, preview.beatmaps), (1, 1))
        with self.assertRaisesRegex(ValueError, "empty"):
            td.preview_import(self.sources, selected_checksums=[])
        unmatched = td.preview_import(self.sources, selected_checksums={"a" * 32})
        self.assertEqual(unmatched.beatmaps, 0)
        self.assertIn("not found", unmatched.skipped[0].reason)

    def test_duplicate_checksums_in_one_import_and_preview_are_deduplicated(self):
        # Two separate folders holding identical .osu bytes (same MD5): both
        # preview_import and import_dataset must count/stage it once and never
        # allocate an empty second mapset.
        dup_folder = self.sources / "999 Duplicate - Song A"
        dup_hard = self.write_diff(dup_folder, version="Hard", map_id=1112, set_id=111,
                                   audio_name="hard.mp3", audio_bytes=b"hard track")
        self.assertEqual(self.md5(dup_hard), self.md5(self.hard))
        preview = td.preview_import(self.sources, selected_checksums=[self.md5(self.hard)])
        self.assertEqual((preview.mapsets, preview.beatmaps), (1, 1))
        self.assertEqual([skip.reason for skip in preview.skipped], ["already present in dataset"])

        summary = td.import_dataset(self.sources, self.output, selected_checksums=[self.md5(self.hard)])
        self.assertEqual((summary.mapsets_added, summary.maps_added), (1, 1))
        self.assertEqual([skip.reason for skip in summary.skipped], ["already present in dataset"])
        metadata = self.read_metadata()
        self.assertEqual(len(metadata), 1)
        self.assertEqual(list(metadata["Checksum"]), [self.md5(self.hard)])

    def test_broken_first_duplicate_does_not_shadow_valid_second_copy(self):
        broken_folder = self.sources / "000 Broken Copy"
        broken_folder.mkdir(parents=True)
        # Same .osu bytes as self.hard, but without hard.mp3 in its folder.
        (broken_folder / "Song - Hard.osu").write_bytes(self.hard.read_bytes())
        summary = td.import_dataset(self.sources, self.output, selected_checksums=[self.md5(self.hard)])
        self.assertEqual(summary.maps_added, 1)
        self.assertEqual(list(self.read_metadata()["Checksum"]), [self.md5(self.hard)])


class LazerSelectionTests(SelectionFixtureCase):
    """selected_checksums filters lazer-staged difficulties before import."""

    def setUp(self):
        super().setUp()
        self.lazer = self.sources / "lazer"
        (self.lazer / "files").mkdir(parents=True)
        (self.lazer / "client.realm").write_bytes(b"realm database placeholder")
        self.stored: dict[str, str] = {}
        self.hard = self.write_diff(self.root / "scratch", version="Hard", map_id=9931,
                                    set_id=993, audio_name="hard.mp3", audio_bytes=b"hard track")
        self.extreme = self.write_diff(self.root / "scratch", version="Extreme", map_id=9932,
                                       set_id=993, audio_name="extreme.mp3",
                                       audio_bytes=b"extreme track")
        self.records = [{"id": "a" * 32, "online_id": 993,
                         "files": [self.blob(self.hard), self.blob(self.hard.with_name("hard.mp3")),
                                   self.blob(self.extreme),
                                   self.blob(self.extreme.with_name("extreme.mp3"))]}]

    def blob(self, path: Path) -> dict:
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        self.stored[path.name] = digest
        store = self.lazer / "files" / digest[0] / digest[:2] / digest
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_bytes(content)
        return {"name": path.name, "hash": digest}

    def drop_stored_blob(self, name: str) -> None:
        digest = self.stored[name]
        (self.lazer / "files" / digest[0] / digest[:2] / digest).unlink()

    def records_with_hash(self, name: str, digest: str) -> list:
        records = copy.deepcopy(self.records)
        for record in records:
            for entry in record["files"]:
                if entry["name"] == name:
                    entry["hash"] = digest
        return records

    def test_lazer_selection_imports_only_the_selected_difficulty(self):
        with patch.object(td, "_read_lazer_manifest", return_value=self.records):
            summary = td.import_dataset(self.lazer, self.output,
                                        selected_checksums=[self.md5(self.hard)])
        self.assertEqual(summary.maps_added, 1)
        metadata = self.read_metadata()
        self.assertEqual(list(metadata["Version"]), ["Hard"])
        self.assertEqual(list(metadata["BeatmapSetId"]), [993])
        data_files = {path.name for path in (self.output / "data").rglob("*") if path.is_file()}
        self.assertEqual(data_files, {"Song - Hard.osu", "hard.mp3"})

    def test_unselected_lazer_difficulty_with_missing_audio_does_not_block_import(self):
        records = [{"id": "a" * 32, "online_id": 993,
                    "files": [self.blob(self.hard), self.blob(self.hard.with_name("hard.mp3")),
                              self.blob(self.extreme)]}]
        with patch.object(td, "_read_lazer_manifest", return_value=records):
            summary = td.import_dataset(self.lazer, self.output,
                                        selected_checksums=[self.md5(self.hard)])

        self.assertEqual(summary.maps_added, 1)
        self.assertEqual(list(self.read_metadata()["Version"]), ["Hard"])
        data_files = {path.name for path in (self.output / "data").rglob("*") if path.is_file()}
        self.assertEqual(data_files, {"Song - Hard.osu", "hard.mp3"})

    def test_unselected_lazer_difficulty_with_missing_store_files_does_not_block_import(self):
        # A partially downloaded mapset: the unselected difficulty's .osu blob
        # is absent from the hash store, so its checksum is unknowable. The
        # selected difficulty must still import, with the broken map reported.
        self.drop_stored_blob("Song - Extreme.osu")
        with patch.object(td, "_read_lazer_manifest", return_value=self.records):
            summary = td.import_dataset(self.lazer, self.output,
                                        selected_checksums=[self.md5(self.hard)])

        self.assertEqual(summary.maps_added, 1)
        self.assertEqual(list(self.read_metadata()["Version"]), ["Hard"])
        data_files = {path.name for path in (self.output / "data").rglob("*") if path.is_file()}
        self.assertEqual(data_files, {"Song - Hard.osu", "hard.mp3"})
        self.assertEqual(len(summary.skipped), 1)
        self.assertIn("lazer map skipped: Song - Extreme.osu", summary.skipped[0].reason)

    def test_broken_unselected_lazer_audio_does_not_reject_the_mapset(self):
        # The unselected difficulty's audio entry carries an invalid hash; with
        # a selection nothing needs that entry, so it is dropped instead of
        # vetoing the whole mapset record and losing the selected difficulty.
        records = self.records_with_hash("extreme.mp3", "zz")
        with patch.object(td, "_read_lazer_manifest", return_value=records):
            summary = td.import_dataset(self.lazer, self.output,
                                        selected_checksums=[self.md5(self.hard)])

        self.assertEqual(summary.maps_added, 1)
        self.assertEqual(list(self.read_metadata()["Version"]), ["Hard"])
        self.assertEqual([skip.reason for skip in summary.skipped], [])

    def test_selected_lazer_difficulty_with_broken_audio_skips_only_that_map(self):
        # The selected Hard difficulty's audio entry is broken; its sibling
        # Extreme is selected too and must still import.
        records = self.records_with_hash("hard.mp3", "zz")
        with patch.object(td, "_read_lazer_manifest", return_value=records):
            summary = td.import_dataset(self.lazer, self.output,
                                        selected_checksums=[self.md5(self.hard),
                                                            self.md5(self.extreme)])

        self.assertEqual(summary.maps_added, 1)
        self.assertEqual(list(self.read_metadata()["Version"]), ["Extreme"])
        data_files = {path.name for path in (self.output / "data").rglob("*") if path.is_file()}
        self.assertEqual(data_files, {"Song - Extreme.osu", "extreme.mp3"})
        reasons = [skip.reason for skip in summary.skipped]
        self.assertTrue(any("lazer map skipped: Song - Hard.osu" in reason for reason in reasons))
        # The user's unsatisfiable selection is still reported.
        self.assertTrue(any("not found" in reason for reason in reasons))

    def test_conflicting_shared_audio_mapping_fails_every_selected_dependent(self):
        # Two selected difficulties share one audio entry whose mapping also
        # carries a conflicting duplicate. The deferred conflict must fail
        # every selected dependent of that entry regardless of processing
        # order, not let later difficulties import from the surviving mapping.
        shared = self.root / "scratch-shared"
        hard_shared = self.write_diff(shared, version="Hard", map_id=9941, set_id=994,
                                      audio_name="audio.mp3", audio_bytes=b"shared audio track")
        extreme_shared = self.write_diff(shared, version="Extreme", map_id=9942, set_id=994,
                                         audio_name="audio.mp3", audio_bytes=b"shared audio track")
        conflicting = hashlib.sha256(b"other audio").hexdigest()
        records = [{"id": "b" * 32, "online_id": 994,
                    "files": [self.blob(hard_shared), self.blob(extreme_shared),
                              self.blob(shared / "audio.mp3"),
                              {"name": "audio.mp3", "hash": conflicting}]}]
        with patch.object(td, "_read_lazer_manifest", return_value=records):
            summary = td.import_dataset(self.lazer, self.output,
                                        selected_checksums=[self.md5(hard_shared),
                                                            self.md5(extreme_shared)])

        self.assertEqual(summary.maps_added, 0)
        self.assertFalse((self.output / "metadata.parquet").exists())
        map_skips = sorted(skip.reason for skip in summary.skipped
                           if "lazer map skipped" in skip.reason)
        self.assertEqual(map_skips, sorted([
            "lazer map skipped: Song - Extreme.osu: conflicting file mapping for audio.mp3",
            "lazer map skipped: Song - Hard.osu: conflicting file mapping for audio.mp3",
        ]))

    def test_lazer_empty_selection_is_rejected(self):
        with patch.object(td, "_read_lazer_manifest", return_value=self.records):
            with self.assertRaisesRegex(ValueError, "empty"):
                td.import_dataset(self.lazer, self.output, selected_checksums=[])
        self.assertFalse((self.output / "metadata.parquet").exists())
        self.assertFalse((self.output / "data").exists())

    def test_lazer_missing_checksum_is_reported(self):
        with patch.object(td, "_read_lazer_manifest", return_value=self.records):
            summary = td.import_dataset(self.lazer, self.output,
                                        selected_checksums=[self.md5(self.hard), "e" * 32])
        self.assertEqual(summary.maps_added, 1)
        self.assertEqual([skip.path for skip in summary.skipped], ["e" * 32])
        self.assertIn("not found", summary.skipped[0].reason)


class MetadataOverrideTests(SelectionFixtureCase):
    def setUp(self):
        super().setUp()
        self.folder = self.sources / "222 Artist - Song B"
        self.hard = self.write_diff(self.folder, version="Hard", map_id=2221, set_id=222)
        self.extreme = self.write_diff(self.folder, version="Extreme", map_id=2222, set_id=222)
        self.hard_md5 = self.md5(self.hard)
        self.extreme_md5 = self.md5(self.extreme)

    def test_overrides_patch_new_rows_with_votes_and_overrides(self):
        td.import_dataset(self.sources, self.output, metadata_overrides={
            self.hard_md5: {"TopTagIds": [4, 8], "TopTagCounts": [9, 3],
                            "UserTagOverrides": [12]},
        })
        metadata = self.read_metadata()
        hard = metadata.query("Id == 2221").iloc[0]
        extreme = metadata.query("Id == 2222").iloc[0]
        self.assertEqual(list(hard["TopTagIds"]), [4, 8])
        self.assertEqual(list(hard["TopTagCounts"]), [9, 3])
        self.assertEqual(list(hard["UserTagOverrides"]), [12])
        # Untouched difficulties keep the nullable defaults.
        self.assertEqual(list(extreme["TopTagIds"]), [])
        self.assertEqual(list(extreme["TopTagCounts"]), [])
        self.assertIsNone(extreme["UserTagOverrides"])

    def test_override_empty_and_none_are_distinct_persisted_values(self):
        td.import_dataset(self.sources, self.output, metadata_overrides={
            self.hard_md5: {"UserTagOverrides": [], "TopTagIds": [], "TopTagCounts": []},
            self.extreme_md5: {"UserTagOverrides": None},
        })
        metadata = self.read_metadata()
        hard = metadata.query("Id == 2221").iloc[0]
        extreme = metadata.query("Id == 2222").iloc[0]
        self.assertEqual(list(hard["UserTagOverrides"]), [])
        self.assertEqual(list(hard["TopTagIds"]), [])
        self.assertIsNone(extreme["UserTagOverrides"])

    def test_override_wins_over_api_enrichment(self):
        api = {2221: {"beatmap": {"id": 2221, "version": "From API",
                                  "top_tag_ids": [{"tag_id": 1, "count": 5},
                                                 {"tag_id": 2, "count": 6}]},
                      "beatmapset": {"artist": "API Artist"}}}
        td.import_dataset(self.sources, self.output, api_metadata=api, metadata_overrides={
            self.hard_md5: {"TopTagIds": [4, 8], "TopTagCounts": [9, 3]},
        })
        row = self.read_metadata().query("Id == 2221").iloc[0]
        self.assertEqual(list(row["TopTagIds"]), [4, 8])
        self.assertEqual(list(row["TopTagCounts"]), [9, 3])
        self.assertEqual(row["Artist"], "API Artist")  # API still enriches other fields

    def test_api_never_replaces_the_local_checksum(self):
        api = {2221: {"beatmap": {"id": 2221, "checksum": "f" * 32,
                                  "version": "API version"},
                      "beatmapset": {}}}
        td.import_dataset(self.sources, self.output, api_metadata=api)
        row = self.read_metadata().query("Id == 2221").iloc[0]
        self.assertEqual(row["Checksum"], self.hard_md5)
        self.assertEqual(row["Version"], "API version")

    def test_unsubmitted_maps_are_overridden_by_checksum(self):
        local = self.write_diff(self.sources / "444 Local", version="Local",
                                map_id=-1, set_id=-1)
        td.import_dataset([local], self.output, metadata_overrides={
            self.md5(local): {"TopTagIds": [7], "TopTagCounts": [2]},
        })
        row = self.read_metadata().iloc[0]
        self.assertEqual(list(row["TopTagIds"]), [7])
        self.assertEqual(list(row["TopTagCounts"]), [2])

    def test_overrides_apply_to_existing_rows_without_reimporting(self):
        td.import_dataset(self.sources, self.output)
        before = self.read_metadata().query("Id == 2221").iloc[0]
        summary = td.import_dataset(self.sources, self.output, metadata_overrides={
            self.hard_md5: {"TopTagIds": [4], "TopTagCounts": [1], "UserTagOverrides": [9]},
        })
        self.assertEqual(summary.maps_added, 0)
        metadata = self.read_metadata()
        hard = metadata.query("Id == 2221").iloc[0]
        self.assertEqual(list(hard["TopTagIds"]), [4])
        self.assertEqual(list(hard["TopTagCounts"]), [1])
        self.assertEqual(list(hard["UserTagOverrides"]), [9])
        self.assertEqual(hard["FavouriteCount"], before["FavouriteCount"])
        self.assertEqual(hard["Artist"], before["Artist"])
        self.assertEqual(len(metadata), 2)

    def test_refresh_migrates_legacy_vote_columns_before_applying_overrides(self):
        td.import_dataset(self.sources, self.output)
        legacy = self.read_metadata().drop(
            columns=["TopTagIds", "TopTagCounts", "UserTagOverrides"])
        legacy.to_parquet(self.output / "metadata.parquet", index=False)

        td.import_dataset(self.sources, self.output, metadata_overrides={
            self.hard_md5: {"TopTagIds": [4], "TopTagCounts": [1]},
        })

        metadata = self.read_metadata()
        hard = metadata.query("Id == 2221").iloc[0]
        extreme = metadata.query("Id == 2222").iloc[0]
        self.assertEqual(list(hard["TopTagIds"]), [4])
        self.assertEqual(list(hard["TopTagCounts"]), [1])
        self.assertIsNone(hard["UserTagOverrides"])
        self.assertEqual(list(extreme["TopTagIds"]), [])
        self.assertEqual(list(extreme["TopTagCounts"]), [])
        self.assertIsNone(extreme["UserTagOverrides"])

    def test_migrated_null_vote_columns_keep_override_values(self):
        # Legacy writers left all-null vote columns whose float64 dtype made
        # pandas' .at assignment coerce the override list to a scalar, so an
        # override of [4] read back as [] after the final cell normalization.
        # The migration must normalize the columns before overrides are applied.
        td.import_dataset(self.sources, self.output)
        legacy = self.read_metadata().drop(
            columns=["TopTagIds", "TopTagCounts", "UserTagOverrides"])
        legacy["TopTagIds"] = np.nan
        legacy["TopTagCounts"] = np.nan
        legacy.to_parquet(self.output / "metadata.parquet", index=False)

        td.import_dataset(self.sources, self.output, metadata_overrides={
            self.hard_md5: {"TopTagIds": [4], "TopTagCounts": [1], "UserTagOverrides": [9]},
        })

        metadata = self.read_metadata()
        hard = metadata.query("Id == 2221").iloc[0]
        extreme = metadata.query("Id == 2222").iloc[0]
        self.assertEqual(list(hard["TopTagIds"]), [4])
        self.assertEqual(list(hard["TopTagCounts"]), [1])
        self.assertEqual(list(hard["UserTagOverrides"]), [9])
        self.assertEqual(list(extreme["TopTagIds"]), [])
        self.assertEqual(list(extreme["TopTagCounts"]), [])
        self.assertIsNone(extreme["UserTagOverrides"])

    def test_migrated_null_vote_columns_keep_overrides_when_appending(self):
        # The same legacy float64 vote columns, with new difficulties appended
        # in the same commit as the overrides.
        td.import_dataset([self.hard], self.output)
        legacy = self.read_metadata().drop(
            columns=["TopTagIds", "TopTagCounts", "UserTagOverrides"])
        legacy["TopTagIds"] = np.nan
        legacy["TopTagCounts"] = np.nan
        legacy.to_parquet(self.output / "metadata.parquet", index=False)

        td.import_dataset(self.sources, self.output, metadata_overrides={
            self.hard_md5: {"TopTagIds": [4], "TopTagCounts": [1]},
            self.extreme_md5: {"TopTagIds": [5], "TopTagCounts": [2]},
        })

        metadata = self.read_metadata()
        self.assertEqual(list(metadata.query("Id == 2221").iloc[0]["TopTagIds"]), [4])
        self.assertEqual(list(metadata.query("Id == 2221").iloc[0]["TopTagCounts"]), [1])
        self.assertEqual(list(metadata.query("Id == 2222").iloc[0]["TopTagIds"]), [5])
        self.assertEqual(list(metadata.query("Id == 2222").iloc[0]["TopTagCounts"]), [2])

    def test_null_override_reset_clears_saved_override_for_offline_maps(self):
        # Resets are checksum-keyed, so they clear persisted manual overrides
        # for unsubmitted (no online id) maps too.
        local = self.write_diff(self.sources / "444 Local", version="Local",
                                map_id=-1, set_id=-1)
        local_md5 = self.md5(local)
        td.import_dataset([local], self.output, metadata_overrides={
            local_md5: {"TopTagIds": [7], "TopTagCounts": [2], "UserTagOverrides": [5]},
        })
        row = self.read_metadata().iloc[0]
        self.assertEqual(list(row["TopTagIds"]), [7])
        self.assertEqual(list(row["UserTagOverrides"]), [5])

        td.import_dataset([local], self.output, metadata_overrides={
            local_md5: {"TopTagIds": [], "TopTagCounts": [], "UserTagOverrides": None},
        })
        row = self.read_metadata().iloc[0]
        self.assertEqual(list(row["TopTagIds"]), [])
        self.assertEqual(list(row["TopTagCounts"]), [])
        self.assertIsNone(row["UserTagOverrides"])

    def test_tags_metadata_publication_does_not_touch_parquet_votes(self):
        # tags_metadata only publishes tags.json for the tokenizer; raw parquet
        # votes change solely through api_metadata and metadata_overrides. A
        # picker that wants fetched votes in metadata.parquet must keep them in
        # metadata_overrides (they coexist with UserTagOverrides in one patch).
        td.import_dataset(self.sources, self.output, metadata_overrides={
            self.hard_md5: {"TopTagIds": [4], "TopTagCounts": [1]},
        })
        picker_payload = {
            "version": 1,
            "tags": [{"id": 1, "name": "Style"}],
            "tag_names": {"1": "Style"},
            "beatmaps": {self.hard_md5: {"top_tag_ids": [{"tag_id": 9, "count": 3}],
                                         "user_tag_overrides": [12]}},
        }
        summary = td.import_dataset(self.sources, self.output, tags_metadata=picker_payload)
        self.assertEqual(summary.maps_added, 0)
        self.assertEqual(json.loads((self.output / "tags.json").read_text(encoding="utf-8")),
                         picker_payload)
        row = self.read_metadata().query("Id == 2221").iloc[0]
        self.assertEqual(list(row["TopTagIds"]), [4])  # unchanged by tags publication
        self.assertEqual(list(row["TopTagCounts"]), [1])
        self.assertIsNone(row["UserTagOverrides"])
        td.import_dataset(self.sources, self.output, metadata_overrides={
            self.hard_md5: {"TopTagIds": [4, 8], "TopTagCounts": [9, 3],
                            "UserTagOverrides": [12]},
        })
        api = {2221: {"beatmap": {"id": 2221, "version": "Refreshed",
                                  "top_tag_ids": []},
                      "user_tag_overrides": None,
                      "beatmapset": {}}}
        summary = td.import_dataset(self.sources, self.output, api_metadata=api)
        self.assertEqual(summary.maps_added, 0)
        row = self.read_metadata().query("Id == 2221").iloc[0]
        self.assertEqual(row["Version"], "Refreshed")  # refresh happened
        self.assertEqual(list(row["TopTagIds"]), [])
        self.assertEqual(list(row["TopTagCounts"]), [])
        self.assertEqual(list(row["UserTagOverrides"]), [12])

    def test_explicit_reset_and_empty_vote_override_replace_saved_values(self):
        td.import_dataset(self.sources, self.output, metadata_overrides={
            self.hard_md5: {"TopTagIds": [1], "TopTagCounts": [7],
                            "UserTagOverrides": [2]},
        })

        td.import_dataset(self.sources, self.output, metadata_overrides={
            self.hard_md5: {"TopTagIds": [], "TopTagCounts": [],
                            "UserTagOverrides": None},
        })

        row = self.read_metadata().query("Id == 2221").iloc[0]
        self.assertEqual(list(row["TopTagIds"]), [])
        self.assertEqual(list(row["TopTagCounts"]), [])
        self.assertIsNone(row["UserTagOverrides"])

    def test_refresh_only_and_tags_only_writes_preserve_integer_columns(self):
        # A commit with nothing new to append (API refresh or a tags.json
        # republish) rewrites metadata.parquet; pandas' NaN alignment on an
        # empty appended frame used to promote Id/BeatmapSetId to float64.
        td.import_dataset(self.sources, self.output)
        api = {2221: {"beatmap": {"id": 2221, "version": "Refreshed"}, "beatmapset": {}}}
        summary = td.import_dataset(self.sources, self.output, api_metadata=api)
        self.assertEqual(summary.maps_added, 0)
        metadata = self.read_metadata()
        self.assertEqual(str(metadata["Id"].dtype), "int64")
        self.assertEqual(str(metadata["BeatmapSetId"].dtype), "int64")
        self.assertEqual(sorted(metadata["Id"].tolist()), [2221, 2222])
        self.assertEqual(metadata.query("Id == 2221").iloc[0]["Version"], "Refreshed")
        summary = td.import_dataset(self.sources, self.output, tags_metadata=TAGS_PAYLOAD)
        self.assertEqual(summary.maps_added, 0)
        metadata = self.read_metadata()
        self.assertEqual(str(metadata["Id"].dtype), "int64")
        self.assertEqual(sorted(metadata["Id"].tolist()), [2221, 2222])
        self.assertEqual(json.loads((self.output / "tags.json").read_text(encoding="utf-8")),
                         TAGS_PAYLOAD)

    def test_parquet_numpy_vote_cells_survive_append_and_length_changing_refresh(self):
        # Parquet round-trips vote cells as numpy arrays; appending rows and
        # refreshing with votes of a different length must not fail on them.
        td.import_dataset(self.sources, self.output, metadata_overrides={
            self.hard_md5: {"TopTagIds": [4, 8], "TopTagCounts": [9, 3],
                            "UserTagOverrides": [12]},
        })
        api = {2221: {"beatmap": {"id": 2221, "version": "Refreshed",
                                  "top_tag_ids": [{"tag_id": 1, "count": 5},
                                                  {"tag_id": 2, "count": 6},
                                                  {"tag_id": 3, "count": 7}]},
                      "beatmapset": {}}}
        summary = td.import_dataset(self.sources, self.output, api_metadata=api)
        self.assertEqual(summary.maps_added, 0)
        metadata = self.read_metadata()
        hard = metadata.query("Id == 2221").iloc[0]
        extreme = metadata.query("Id == 2222").iloc[0]
        self.assertEqual([int(value) for value in hard["TopTagIds"]], [1, 2, 3])
        self.assertEqual([int(value) for value in hard["TopTagCounts"]], [5, 6, 7])
        self.assertEqual([int(value) for value in hard["UserTagOverrides"]], [12])
        self.assertEqual(list(extreme["TopTagIds"]), [])
        self.assertIsNone(extreme["UserTagOverrides"])

    def test_overrides_need_a_checksum_column_on_legacy_metadata(self):
        td.import_dataset(self.sources, self.output)
        metadata = self.read_metadata().drop(columns=["Checksum"])
        metadata.to_parquet(self.output / "metadata.parquet", index=False)
        before = self.snapshot()
        with self.assertRaisesRegex(ValueError, "Checksum"):
            td.import_dataset(self.sources, self.output, metadata_overrides={
                self.hard_md5: {"TopTagIds": [4]},
            })
        self.assertEqual(self.snapshot(), before)

    def snapshot(self):
        state = {}
        for path in sorted(self.output.rglob("*")):
            if path.is_file():
                state[path] = path.read_bytes()
        return state

    def test_override_validation_rejects_unsupported_shapes(self):
        cases = (
            {"zzz": {}},  # not an md5
            {123: {}},
            {self.hard_md5: None},
            {self.hard_md5: {"Tags": "nope"}},
            {self.hard_md5: {"Version": "not allowed"}},
            {self.hard_md5: {"TopTagIds": "4"}},
            {self.hard_md5: {"TopTagIds": [4, "x"]}},
            {self.hard_md5: {"TopTagIds": [True]}},
            {self.hard_md5: {"TopTagCounts": [-1]}},
            {self.hard_md5: {"UserTagOverrides": [0]}},
            {self.hard_md5: {"TopTagIds": [4, 8], "TopTagCounts": [9]}},
        )
        for overrides in cases:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                td.import_dataset(self.sources, self.output, metadata_overrides=overrides)
        self.assertFalse((self.output / "metadata.parquet").exists())


class TagsMetadataTests(SelectionFixtureCase):
    def setUp(self):
        super().setUp()
        self.folder = self.sources / "333 Artist - Song C"
        self.hard = self.write_diff(self.folder, version="Hard", map_id=3331, set_id=333)
        self.extreme = self.write_diff(self.folder, version="Extreme", map_id=3332, set_id=333)
        self.tags_path = self.output / "tags.json"

    def test_tags_metadata_is_published_for_training(self):
        summary = td.import_dataset(self.sources, self.output, tags_metadata=TAGS_PAYLOAD)
        self.assertEqual(summary.maps_added, 2)
        payload = json.loads(self.tags_path.read_text(encoding="utf-8"))
        self.assertEqual(payload, TAGS_PAYLOAD)
        # The training tokenizer reads {"tags": [{"id", "name"}]} from
        # data.tags_metadata_path; the published file satisfies that join.
        self.assertTrue(all({"id", "name"} <= set(tag) for tag in payload["tags"]))

    def test_tags_metadata_is_published_without_new_rows(self):
        td.import_dataset(self.sources, self.output)
        rows_before = len(self.read_metadata())
        summary = td.import_dataset(self.sources, self.output, tags_metadata=TAGS_PAYLOAD)
        self.assertEqual(summary.maps_added, 0)
        self.assertEqual(len(self.read_metadata()), rows_before)
        self.assertEqual(json.loads(self.tags_path.read_text(encoding="utf-8")), TAGS_PAYLOAD)

    def test_unmatched_selection_with_tags_does_not_create_a_tags_only_dataset(self):
        # Nothing matched (every selected checksum unmatched), so there is no
        # dataset to publish into: committing here would leave a tags.json
        # without metadata.parquet, which the trainer cannot load.
        summary = td.import_dataset(self.sources, self.output, selected_checksums=["f" * 32],
                                    tags_metadata=TAGS_PAYLOAD)
        self.assertEqual(summary.maps_added, 0)
        self.assertFalse(self.output.exists())  # nothing was staged or created
        self.assertTrue(all("not found" in skip.reason for skip in summary.skipped))
        # The same request against an existing dataset is still a republish.
        td.import_dataset(self.sources, self.output)
        summary = td.import_dataset(self.sources, self.output, selected_checksums=["f" * 32],
                                    tags_metadata=TAGS_PAYLOAD)
        self.assertEqual(summary.maps_added, 0)
        self.assertEqual(json.loads(self.tags_path.read_text(encoding="utf-8")), TAGS_PAYLOAD)
        self.assertEqual(len(self.read_metadata()), 2)

    def test_invalid_tags_metadata_is_rejected(self):
        cases = ({}, {"tags": "nope"}, {"tags": [1, 2]}, {"tags": None}, "nope")
        for tags in cases:
            with self.subTest(tags=tags), self.assertRaises(ValueError):
                td.import_dataset(self.sources, self.output, tags_metadata=tags)
        self.assertFalse(self.tags_path.exists())
        self.assertFalse((self.output / "metadata.parquet").exists())

    def test_failed_metadata_commit_rolls_tags_back_to_previous_content(self):
        td.import_dataset(self.sources, self.output, tags_metadata=TAGS_PAYLOAD)
        before = self.snapshot()
        updated = {"tag_types": [], "tags": [{"id": 3, "name": "style/new"}]}
        with patch.object(td, "_write_metadata", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                td.import_dataset(self.sources, self.output, tags_metadata=updated)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(json.loads(self.tags_path.read_text(encoding="utf-8")), TAGS_PAYLOAD)

    def snapshot(self):
        state = {}
        for path in sorted(self.output.rglob("*")):
            if path.is_file():
                state[path] = path.read_bytes()
        return state

    def test_first_import_failure_leaves_no_tags_file(self):
        with patch.object(td, "_write_metadata", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                td.import_dataset(self.sources, self.output, tags_metadata=TAGS_PAYLOAD)
        self.assertFalse(self.tags_path.exists())
        self.assertFalse((self.output / "metadata.parquet").exists())
        self.assertFalse(list(self.output.glob(".tags-*")))

    def test_non_serializable_tags_payload_is_rejected_before_staging(self):
        # numpy scalars from upstream data frames are a realistic payload
        # mistake; they must fail validation instead of aborting mid-commit.
        payload = {"tags": [{"id": np.int64(1), "name": "tech"}]}
        with self.assertRaisesRegex(ValueError, "JSON-serializable"):
            td.import_dataset(self.sources, self.output, tags_metadata=payload)
        self.assertFalse(self.output.exists())  # nothing was staged or created
        self.assertFalse(list(self.root.glob(".tags-*")))

    def test_tag_writer_cleans_up_its_temp_file_on_any_failure(self):
        self.output.mkdir()
        with self.assertRaises(TypeError):
            td._write_tags_metadata(self.tags_path, {"tags": [{"id": np.int64(1)}]})
        self.assertFalse(self.tags_path.exists())
        self.assertEqual(list(self.output.glob(".tags-*")), [])


class ManifestCollectionsTests(unittest.TestCase):
    """The optional collections output of the native Realm manifest reader."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mmrs-manifest 日本語 '")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.lazer = self.root / "lazer"
        self.lazer.mkdir()
        (self.lazer / "client.realm").write_bytes(b"realm database placeholder")
        self.staging = self.root / "staging"

    def read(self, payload, collections=None):
        from desktop import lazer_reader as lr

        def fake_manifest(root, *, include_collections=False, cancel=None, timeout=120.0):
            if include_collections:
                return payload
            return {"protocol_version": 1, "sets": payload["sets"]}

        with patch.object(lr, "read_lazer_manifest", side_effect=fake_manifest):
            return td._read_lazer_manifest(self.lazer, self.staging, None,
                                           collections=collections)

    def test_collections_are_parsed_into_the_out_list(self):
        payload = {"protocol_version": 1,
                   "sets": [{"id": "a" * 32, "online_id": 1, "files": []}],
                   "collections": [{"name": "Favorites", "hashes": ["b" * 32, "c" * 32]}]}
        out = []
        sets = self.read(payload, collections=out)
        self.assertEqual(sets, payload["sets"])
        self.assertEqual(out, [{"name": "Favorites", "hashes": ["b" * 32, "c" * 32]}])

    def test_collections_are_not_requested_by_default(self):
        payload = {"protocol_version": 1,
                   "sets": [{"id": "a" * 32, "online_id": 1, "files": []}],
                   "collections": [{"name": "Ignored", "hashes": []}]}
        sets = self.read(payload)
        self.assertEqual(sets, payload["sets"])

    def test_malformed_collections_payload_raises_a_useful_error(self):
        payloads = (
            {"protocol_version": 1, "sets": [], "collections": None},
            {"protocol_version": 1, "sets": [], "collections": "nope"},
            {"protocol_version": 1, "sets": [], "collections": [{"hashes": ["b" * 32]}]},
            {"protocol_version": 1, "sets": [], "collections": [{"name": "X", "hashes": "nope"}]},
            {"protocol_version": 1, "sets": [], "collections": [{"name": "X", "hashes": [1]}]},
        )
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(td.LazerInstallError, "invalid Realm reader response"):
                    self.read(payload, collections=[])

    def test_empty_collections_payload_yields_no_records(self):
        payload = {"protocol_version": 1, "sets": [], "collections": []}
        out = []
        self.assertEqual(self.read(payload, collections=out), [])
        self.assertEqual(out, [])


class NativeCollectionTests(SelectionFixtureCase):
    """Live Realm integration for the optional collections output via LazerReader."""

    def setUp(self):
        super().setUp()
        from desktop import lazer_reader as lr

        self.lazer = self.sources / "lazer"
        self.lazer.mkdir()
        (self.lazer / "files").mkdir()
        try:
            self.helper = lr.resolve_lazer_reader_exe()
        except lr.LazerReaderMissingError as exc:
            self.skipTest(str(exc))

    def write_database(self, fixture):
        from desktop import lazer_reader as lr

        manifest = self.root / "fixture-input.json"
        manifest.write_text(json.dumps(fixture), encoding="utf-8")
        process = lr.run_lazer_helper_cli(
            "write-fixture", "--database", str(self.lazer / "client.realm"),
            "--input", str(manifest), timeout=60,
        )
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_real_realm_collections_are_read_into_the_out_list(self):
        md5 = "b" * 32
        fixture = {
            "schema": "manifest",
            "include_collections": True,
            "sets": [{"id": "a" * 32, "online_id": 993, "delete_pending": False, "files": []}],
            "collections": [{"id": "c" * 32, "name": "Favorites", "hashes": [md5, "d" * 32]}],
        }
        self.write_database(fixture)
        out = []
        with tempfile.TemporaryDirectory(prefix="mmrs-reader-") as staging:
            sets = td._read_lazer_manifest(self.lazer, Path(staging), None, collections=out)
        self.assertEqual(len(sets), 1)
        self.assertEqual(sets[0]["online_id"], 993)
        self.assertEqual(out, [{"name": "Favorites", "hashes": [md5, "d" * 32]}])

    def test_real_realm_without_collection_table_reads_empty(self):
        fixture = {
            "schema": "manifest",
            "include_collections": False,
            "sets": [{"id": "e" * 32, "online_id": 994, "delete_pending": False, "files": []}],
        }
        self.write_database(fixture)
        out = []
        with tempfile.TemporaryDirectory(prefix="mmrs-reader-") as staging:
            sets = td._read_lazer_manifest(self.lazer, Path(staging), None, collections=out)
        self.assertEqual(len(sets), 1)
        self.assertEqual(out, [])


if __name__ == "__main__":
    unittest.main()
