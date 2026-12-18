"""Focused tests for the offline MMRS dataset import module."""

import datetime as dt
import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
import warnings
import zipfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from desktop import training_datasets as td


# The exact MMRS metadata schema produced by make_mmrs_dataset.py; the importer
# must reproduce it (legacy parquets may carry extra columns like Owners).
EXPECTED_COLUMNS = {
    "BeatmapSetId", "Id", "Artist", "ArtistUnicode", "Creator", "FavouriteCount",
    "Nsfw", "Offset", "BeatmapSetPlayCount", "Source", "BeatmapSetStatus",
    "Spotlight", "Title", "TitleUnicode", "BeatmapSetUserId", "Video",
    "Description", "GenreId", "GenreName", "LanguageId", "LanguageName",
    "PackTags", "Ratings", "DownloadDisabled", "BeatmapSetBpm", "CanBeHyped",
    "DiscussionLocked", "BeatmapSetIsScoreable", "BeatmapSetLastUpdated",
    "BeatmapSetRanked", "RankedDate", "Storyboard", "SubmittedDate", "Tags",
    "DifficultyRating", "Mode", "Status", "TotalLength", "UserId", "Version",
    "Checksum", "MaxCombo", "Accuracy", "Ar", "Bpm", "CountCircles",
    "CountSliders", "CountSpinners", "Cs", "Drain", "HitLength", "IsScoreable",
    "LastUpdated", "ModeInt", "PassCount", "PlayCount", "Ranked", "StarRating",
    "OmdbTags", "TopTagIds", "TopTagCounts", "UserTagOverrides",
    "AudioFile", "BeatmapSetFolder", "BeatmapFile",
}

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


def build_osz(path: Path, entries: dict, external_attr=None) -> None:
    """Write a zip with explicit ZipInfo entries so modes are controlled."""
    if external_attr is None:
        external_attr = 0o600 << 16
    with zipfile.ZipFile(path, "w") as archive:
        for name, payload in entries.items():
            info = zipfile.ZipInfo(name, date_time=(2023, 5, 1, 12, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = external_attr
            archive.writestr(info, payload)


def zip_folder(source_folder: Path, target: Path) -> None:
    """Pack a mapset folder into a .osz with POSIX entry names."""
    with zipfile.ZipFile(target, "w") as archive:
        for file in sorted(source_folder.rglob("*")):
            if file.is_file():
                info = zipfile.ZipInfo(file.relative_to(source_folder).as_posix(),
                                       date_time=(2023, 5, 1, 12, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o600 << 16
                archive.writestr(info, file.read_bytes())


class ImportFixtureCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mmrs-import 日本語 '")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.sources = self.root / "sources"
        self.output = self.root / "dataset"
        self.sources.mkdir(parents=True)

    def write_mapset(self, folder: Path, *, set_id, first_map_id, diffs=("Insane",),
                     audio_name="audio.mp3", audio_bytes=b"audio placeholder",
                     objects=THREE_CIRCLES, mode=0, quoted_audio=False,
                     create_audio=True) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        if create_audio:
            (folder / audio_name).write_bytes(audio_bytes)
        audio_field = f'"{audio_name}"' if quoted_audio else audio_name
        for index, version in enumerate(diffs):
            text = OSU_TEMPLATE.format(audio=audio_field, mode=mode, version=version,
                                       map_id=first_map_id + index, set_id=set_id,
                                       objects=objects)
            (folder / f"Song - {version}.osu").write_text(text, encoding="utf-8")
        return folder

    def snapshot(self, *paths):
        state = {}
        for path in paths:
            files = sorted(path.rglob("*")) if path.is_dir() else [path]
            for file in files:
                if file.is_file():
                    stat_result = file.stat()
                    state[file] = (file.read_bytes(), stat_result.st_mtime_ns)
        return state

    def read_metadata(self) -> pd.DataFrame:
        return pd.read_parquet(self.output / "metadata.parquet")


class FolderImportTests(ImportFixtureCase):
    def setUp(self):
        super().setUp()
        self.set_a = self.write_mapset(
            self.sources / "111 Artist - Song A", set_id=111, first_map_id=1111,
            diffs=("Insane", "Extreme"))
        self.set_b = self.write_mapset(
            self.sources / "222 Artist - Song B", set_id=222, first_map_id=2222)

    def test_import_layout_schema_and_values(self):
        summary = td.import_dataset([self.sources], self.output)
        self.assertEqual(summary.maps_added, 3)
        self.assertEqual(summary.mapsets_added, 2)
        self.assertEqual(summary.total_maps, 3)
        self.assertEqual(summary.total_mapsets, 2)
        self.assertEqual(summary.skipped, ())
        self.assertEqual(summary.output, self.output)
        df = self.read_metadata()
        self.assertEqual(set(df.columns), EXPECTED_COLUMNS)
        self.assertEqual(len(df), 3)
        row = df[df["BeatmapFile"] == "Song - Insane.osu"].iloc[0]
        self.assertEqual(row["BeatmapSetId"], 111)  # real BeatmapSetID preserved
        self.assertEqual(row["Id"], 1111)  # real BeatmapID preserved
        self.assertEqual(row["Mode"], "osu")
        self.assertEqual(row["ModeInt"], 0)
        self.assertEqual(row["Status"], "ranked")
        self.assertEqual(row["BeatmapSetStatus"], "ranked")
        self.assertEqual(row["Ranked"], 1)
        self.assertEqual(row["BeatmapSetRanked"], 1)
        self.assertEqual(row["UserId"], -1)
        self.assertEqual(row["BeatmapSetUserId"], -1)
        self.assertEqual(row["Bpm"], 150.0)  # 60000 / 400 ms beat length
        self.assertEqual(row["BeatmapSetBpm"], 150.0)
        self.assertEqual(row["TotalLength"], 2)  # mutagen can't read the stub audio
        self.assertEqual(row["HitLength"], 1)
        self.assertEqual(row["Accuracy"], 8.0)
        self.assertEqual(row["Ar"], 9.0)
        self.assertEqual(row["Cs"], 4.0)
        self.assertEqual(row["Drain"], 5.0)
        self.assertEqual(row["MaxCombo"], 3)
        self.assertEqual(row["CountCircles"], 3)
        self.assertEqual(len(row["StarRating"]), 7)
        self.assertEqual(list(row["Ratings"]), [0] * 11)
        self.assertEqual(list(row["PackTags"]), [])
        self.assertEqual(row["AudioFile"], "audio.mp3")
        self.assertEqual(row["BeatmapSetFolder"], "111 Artist - Song A")
        self.assertEqual(row["Version"], "Insane")
        source_bytes = (self.set_a / "Song - Insane.osu").read_bytes()
        self.assertEqual(row["Checksum"], hashlib.md5(source_bytes).hexdigest())
        data_folder = self.output / "data" / "111 Artist - Song A"
        self.assertTrue((data_folder / "audio.mp3").is_file())
        self.assertTrue((data_folder / "Song - Insane.osu").is_file())
        self.assertTrue((data_folder / "Song - Extreme.osu").is_file())
        extreme = df[df["BeatmapFile"] == "Song - Extreme.osu"].iloc[0]
        self.assertEqual(extreme["Id"], 1112)

    def test_preview_counts_without_writing(self):
        before = self.snapshot(self.sources)
        preview = td.preview_import([self.sources])
        self.assertEqual(preview.mapsets, 2)
        self.assertEqual(preview.beatmaps, 3)
        self.assertEqual(preview.archives, 0)
        self.assertEqual(preview.skipped, ())
        self.assertFalse(self.output.exists())
        self.assertEqual(self.snapshot(self.sources), before)  # sources untouched

    def test_nested_songs_style_tree_and_synthetic_ids(self):
        songs = self.sources / "Songs"
        self.write_mapset(songs / "333 Artist - Numbered", set_id=-1, first_map_id=-1)
        self.write_mapset(songs / "Artist - Unnumbered", set_id=-1, first_map_id=-1)
        summary = td.import_dataset([songs], self.output)
        self.assertEqual(summary.maps_added, 2)
        df = self.read_metadata()
        numbered = df[df["BeatmapSetFolder"] == "333 Artist - Numbered"].iloc[0]
        self.assertEqual(numbered["BeatmapSetId"], 333)  # leading folder number
        unnumbered = df[df["BeatmapSetFolder"] == "Artist - Unnumbered"].iloc[0]
        self.assertEqual(unnumbered["BeatmapSetId"], td.DEFAULT_ID_START)  # synthesized
        self.assertGreaterEqual(unnumbered["Id"], td.DEFAULT_ID_START)
        self.assertNotEqual(numbered["Id"], unnumbered["Id"])

    def test_status_user_and_year_options(self):
        for changes in ({"status": "bogus"}, {"year": 0}, {"year": 10000},
                        {"year": "2012"}, {"user_id": "5"}, {"id_start": 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                td.import_dataset([self.sources], self.output, **changes)
        td.import_dataset([self.sources], self.output, status="loved", user_id=77, year=2012)
        df = self.read_metadata()
        row = df.iloc[0]
        self.assertEqual(row["Status"], "loved")
        self.assertEqual(row["BeatmapSetStatus"], "loved")
        self.assertEqual(row["Ranked"], 4)
        self.assertEqual(row["BeatmapSetRanked"], 4)
        self.assertEqual(row["UserId"], 77)
        self.assertEqual(row["BeatmapSetUserId"], 77)
        self.assertEqual(row["LastUpdated"].year, 2012)
        self.assertEqual(row["RankedDate"].year, 2012)
        self.assertEqual(row["SubmittedDate"].year, 2012)

    def test_id_preservation_and_collision_synthesis(self):
        area = self.root / "collision"
        self.write_mapset(area / "AAA First", set_id=500, first_map_id=5000)
        self.write_mapset(area / "BBB Second", set_id=500, first_map_id=5000)
        summary = td.import_dataset([area], self.output)
        self.assertEqual(summary.maps_added, 2)
        df = self.read_metadata()
        first = df[df["BeatmapSetFolder"] == "AAA First"].iloc[0]
        second = df[df["BeatmapSetFolder"] == "BBB Second"].iloc[0]
        self.assertEqual(first["BeatmapSetId"], 500)
        self.assertEqual(first["Id"], 5000)
        self.assertEqual(second["BeatmapSetId"], td.DEFAULT_ID_START)  # collision synthesized
        self.assertEqual(second["Id"], td.DEFAULT_ID_START)

    def test_same_name_mapsets_merge_into_one_set(self):
        self.write_mapset(self.sources / "Same Name", set_id=600, first_map_id=6000,
                          diffs=("Easy",))
        other = self.sources / "nested" / "Same Name"
        self.write_mapset(other, set_id=600, first_map_id=6010, diffs=("Hard",))
        summary = td.import_dataset([self.sources / "Same Name", other], self.output)
        self.assertEqual(summary.maps_added, 2)
        df = self.read_metadata()
        self.assertEqual(df["BeatmapSetId"].nunique(), 1)
        self.assertEqual(set(df["BeatmapSetFolder"]), {"Same Name"})

    def test_missing_audio_and_empty_mapsets_are_skipped(self):
        area = self.root / "broken"
        self.write_mapset(area / "No Audio", set_id=700, first_map_id=7000,
                          audio_name="gone.mp3", create_audio=False)
        self.write_mapset(area / "Empty Map", set_id=701, first_map_id=7010,
                          objects="")
        preview = td.preview_import([area])
        self.assertEqual((preview.mapsets, preview.beatmaps), (0, 0))
        reasons = {(Path(skip.path).parent.name, Path(skip.path).name): skip.reason
                   for skip in preview.skipped}
        self.assertEqual(reasons[("No Audio", "Song - Insane.osu")],
                         "audio file not found in the mapset folder")
        self.assertEqual(reasons[("Empty Map", "Song - Insane.osu")], "no hit objects")
        summary = td.import_dataset([area], self.output)
        self.assertEqual(summary.maps_added, 0)
        self.assertFalse((self.output / "metadata.parquet").exists())

    def test_quoted_audio_filenames_resolve(self):
        area = self.root / "quoted"
        self.write_mapset(area / "Quoted Audio", set_id=800, first_map_id=8000,
                          quoted_audio=True)
        summary = td.import_dataset([area], self.output)
        self.assertEqual(summary.maps_added, 1)
        df = self.read_metadata()
        self.assertEqual(df.iloc[0]["AudioFile"], "audio.mp3")

    def test_append_and_duplicate_detection(self):
        first = td.import_dataset([self.sources], self.output)
        self.assertEqual(first.maps_added, 3)
        again = td.import_dataset([self.sources], self.output)
        self.assertEqual(again.maps_added, 0)
        self.assertEqual(again.total_maps, 3)
        self.assertTrue(all("already present" in skip.reason for skip in again.skipped))
        self.write_mapset(self.sources / "444 Artist - New", set_id=444, first_map_id=4444)
        third = td.import_dataset([self.sources], self.output)
        self.assertEqual(third.maps_added, 1)
        self.assertEqual(third.total_maps, 4)
        self.assertEqual(third.total_mapsets, 3)

    def test_progress_events_report_stages_and_totals(self):
        events = []
        summary = td.import_dataset([self.sources], self.output, progress=events.append)
        self.assertEqual(summary.maps_added, 3)
        self.assertEqual([event.stage for event in events], ["importing", "importing"])
        self.assertEqual([event.current for event in events], [1, 2])
        self.assertTrue(all(event.total == 2 for event in events))

    def test_cancelled_import_writes_nothing(self):
        seen = {"events": 0}

        def cancel():
            return seen["events"] >= 1  # fire once the first mapset was announced

        def progress(event):
            if event.stage == "importing":
                seen["events"] += 1

        with self.assertRaises(td.ImportCancelled):
            td.import_dataset([self.sources], self.output, cancel=cancel, progress=progress)
        self.assertFalse((self.output / "metadata.parquet").exists())

    def test_invalid_and_missing_sources(self):
        with self.assertRaisesRegex(td.DatasetImportError, "does not exist"):
            td.preview_import([self.sources / "missing"])
        with self.assertRaisesRegex(td.DatasetImportError, "At least one"):
            td.preview_import([])
        stray = self.sources / "notes.txt"
        stray.write_text("not a mapset", encoding="utf-8")
        preview = td.preview_import([stray])
        self.assertEqual(preview.mapsets, 0)
        self.assertIn("unsupported source", preview.skipped[0].reason)
        with self.assertRaisesRegex(td.DatasetImportError, "directory"):
            td.import_dataset([self.sources], stray)

    def test_symlinked_output_root_is_rejected(self):
        target = self.root / "elsewhere"
        target.mkdir()
        link = self.root / "linked-output"
        try:
            link.symlink_to(target, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symbolic links are not available on this system")
        with self.assertRaisesRegex(td.DatasetImportError, "symlink"):
            td.import_dataset(self.sources, link)
        self.assertEqual(list(target.iterdir()), [])  # the symlink target stayed empty

    def test_invalid_map_timestamp_skips_map_and_imports_the_rest(self):
        bad = self.write_mapset(self.sources / "Bad", set_id=98, first_map_id=981)
        os.utime(bad / "Song - Insane.osu", (253_402_300_800, 253_402_300_800))  # year 10000
        summary = td.import_dataset(self.sources, self.output)
        self.assertEqual(summary.maps_added, 3)  # the seeded mapsets still import
        self.assertEqual([skip.reason for skip in summary.skipped], ["invalid file timestamp"])
        self.assertEqual(set(self.read_metadata()["BeatmapSetId"]), {111, 222})


class IngestionRegressionTests(ImportFixtureCase):
    def test_nested_audio_reference_preserves_bytes_and_relative_path(self):
        folder = self.write_mapset(self.sources / "Nested", set_id=17, first_map_id=171,
                                   audio_name="wrong.mp3", audio_bytes=b"wrong track")
        nested = folder / "Media"
        nested.mkdir()
        expected = b"the referenced track"
        (nested / "Track.MP3").write_bytes(expected)
        osu = folder / "Song - Insane.osu"
        osu.write_text(osu.read_text(encoding="utf-8").replace(
            "AudioFilename: wrong.mp3", 'AudioFilename: "media\\\\track.mp3"'), encoding="utf-8")
        summary = td.import_dataset(folder, self.output)
        self.assertEqual(summary.maps_added, 1)
        row = self.read_metadata().iloc[0]
        self.assertEqual(row["AudioFile"].replace("\\", "/"), "Media/Track.MP3")
        copied = self.output / "data" / row["BeatmapSetFolder"] / row["AudioFile"]
        self.assertEqual(copied.read_bytes(), expected)

    def test_maps_with_different_audio_are_separate_training_sets(self):
        folder = self.write_mapset(self.sources / "Mixed Audio", set_id=170,
                                   first_map_id=1701, diffs=("First",))
        second_audio = folder / "other.mp3"
        second_audio.write_bytes(b"a different recording")
        text = OSU_TEMPLATE.format(audio="other.mp3", mode=0, version="Second",
                                   map_id=1702, set_id=170, objects=THREE_CIRCLES)
        (folder / "Second.osu").write_text(text, encoding="utf-8")
        preview = td.preview_import(folder)
        summary = td.import_dataset(folder, self.output)
        self.assertEqual((preview.mapsets, preview.beatmaps), (2, 2))
        self.assertEqual((summary.total_mapsets, summary.maps_added), (2, 2))
        metadata = self.read_metadata()
        self.assertTrue(metadata.groupby("BeatmapSetId")["AudioFile"].nunique().eq(1).all())
        self.assertEqual(td.import_dataset(folder, self.output).maps_added, 0)

    def test_overlapping_sources_count_each_map_once(self):
        folder = self.write_mapset(self.sources / "Nested", set_id=18, first_map_id=181)
        preview = td.preview_import([self.sources, folder, folder])
        self.assertEqual((preview.mapsets, preview.beatmaps), (1, 1))
        summary = td.import_dataset([self.sources, folder, folder], self.output)
        self.assertEqual((summary.maps_added, summary.mapsets_added), (1, 1))

    def test_preview_same_name_set_count_matches_import(self):
        first = self.write_mapset(self.sources / "first" / "Same", set_id=19,
                                  first_map_id=191, diffs=("Easy",))
        second = self.write_mapset(self.sources / "second" / "Same", set_id=19,
                                   first_map_id=192, diffs=("Hard",))
        preview = td.preview_import([first, second])
        summary = td.import_dataset([first, second], self.output)
        self.assertEqual(preview.beatmaps, summary.maps_added)
        self.assertEqual(preview.mapsets, summary.total_mapsets)

    def test_same_folder_names_with_different_set_ids_do_not_lose_maps(self):
        first = self.write_mapset(self.sources / "first" / "Same", set_id=20,
                                  first_map_id=201)
        second = self.write_mapset(self.sources / "second" / "Same", set_id=21,
                                   first_map_id=211, audio_bytes=b"another song")
        preview = td.preview_import([first, second])
        summary = td.import_dataset([first, second], self.output)
        self.assertEqual((summary.maps_added, summary.total_mapsets), (2, 2))
        self.assertEqual((preview.beatmaps, preview.mapsets), (2, 2))
        self.assertEqual(set(self.read_metadata()["BeatmapSetId"]), {20, 21})
        again = td.import_dataset([first, second], self.output)
        self.assertEqual(again.maps_added, 0)

    def test_append_legacy_multiindex_keeps_existing_ids(self):
        first = self.write_mapset(self.sources / "First", set_id=22, first_map_id=221)
        second = self.write_mapset(self.sources / "Second", set_id=23, first_map_id=231)
        td.import_dataset(first, self.output)
        metadata = self.read_metadata().set_index(["BeatmapSetId", "Id"])
        metadata.index.names = ["BeatmapSetId", "BeatmapId"]
        metadata.to_parquet(self.output / "metadata.parquet")
        summary = td.import_dataset(second, self.output)
        self.assertEqual((summary.maps_added, summary.total_maps, summary.total_mapsets), (1, 2, 2))
        metadata = self.read_metadata()
        self.assertEqual(set(metadata["Id"]), {221, 231})
        self.assertEqual(set(metadata["BeatmapSetId"]), {22, 23})
        self.assertFalse(metadata[["Id", "BeatmapSetId"]].isna().any().any())

    def test_cancellation_removes_files_added_to_existing_dataset(self):
        first = self.write_mapset(self.sources / "First", set_id=24, first_map_id=241)
        second = self.write_mapset(self.sources / "Second", set_id=25, first_map_id=251,
                                   diffs=("Easy", "Hard"))
        td.import_dataset(first, self.output)
        before = self.snapshot(self.output)
        calls = []
        original = td._beatmap_row

        def build_row(*args, **kwargs):
            calls.append(True)
            return original(*args, **kwargs)

        with patch.object(td, "_beatmap_row", side_effect=build_row):
            with self.assertRaises(td.ImportCancelled):
                td.import_dataset(second, self.output, cancel=lambda: bool(calls))
        self.assertEqual(self.snapshot(self.output), before)
        self.assertEqual({p.name for p in (self.output / "data").iterdir()}, {"First"})

    def test_cancellation_during_publication_rolls_back_initial_import(self):
        folder = self.write_mapset(
            self.sources / "Initial", set_id=50, first_map_id=501,
            audio_bytes=b"x" * (td._IO_CHUNK * 3))
        original = td._copy_file
        partial = []

        def cancel_after_first_destination_chunk():
            partial.append(True)
            return len(partial) > 1

        def cancel_destination_copy(source, target, cancel, on_create=None):
            if target.is_relative_to(self.output / "data"):
                return original(source, target, cancel_after_first_destination_chunk, on_create)
            return original(source, target, cancel, on_create)

        with patch.object(td, "_copy_file", side_effect=cancel_destination_copy):
            with self.assertRaises(td.ImportCancelled):
                td.import_dataset(folder, self.output)

        self.assertGreaterEqual(len(partial), 2)
        self.assertFalse(self.output.exists())
        self.assertFalse((self.output / "metadata.parquet").exists())

    def test_cancellation_during_publication_rolls_back_append(self):
        first = self.write_mapset(self.sources / "First", set_id=51, first_map_id=511)
        second = self.write_mapset(
            self.sources / "Second", set_id=52, first_map_id=521,
            audio_bytes=b"y" * (td._IO_CHUNK * 3))
        td.import_dataset(first, self.output)
        before = self.snapshot(self.output)
        original = td._copy_file
        partial = []

        def cancel_after_first_destination_chunk():
            partial.append(True)
            return len(partial) > 1

        def cancel_destination_copy(source, target, cancel, on_create=None):
            if target.is_relative_to(self.output / "data"):
                return original(source, target, cancel_after_first_destination_chunk, on_create)
            return original(source, target, cancel, on_create)

        with patch.object(td, "_copy_file", side_effect=cancel_destination_copy):
            with self.assertRaises(td.ImportCancelled):
                td.import_dataset(second, self.output)

        self.assertGreaterEqual(len(partial), 2)
        self.assertEqual(self.snapshot(self.output), before)
        self.assertFalse((self.output / "data" / "Second").exists())

    def test_failed_metadata_write_leaves_existing_dataset_unchanged(self):
        first = self.write_mapset(self.sources / "First", set_id=26, first_map_id=261)
        second = self.write_mapset(self.sources / "Second", set_id=27, first_map_id=271)
        td.import_dataset(first, self.output)
        before = self.snapshot(self.output)
        with patch.object(td, "_write_metadata", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                td.import_dataset(second, self.output)
        self.assertEqual(self.snapshot(self.output), before)
        self.assertEqual({p.name for p in (self.output / "data").iterdir()}, {"First"})

    def test_output_inside_source_is_rejected_before_any_write(self):
        folder = self.write_mapset(self.sources / "Map", set_id=28, first_map_id=281)
        before = self.snapshot(folder)
        with self.assertRaisesRegex(td.DatasetImportError, "source|overlap"):
            td.import_dataset(folder, folder / "dataset")
        self.assertEqual(self.snapshot(folder), before)

    def test_appending_a_difficulty_does_not_count_a_new_mapset(self):
        first = self.write_mapset(self.sources / "Grow", set_id=42, first_map_id=421,
                                  diffs=("Easy",))
        second = self.write_mapset(self.root / "more" / "Grow", set_id=42, first_map_id=422,
                                   diffs=("Hard",))
        imported = td.import_dataset(first, self.output)
        self.assertEqual((imported.maps_added, imported.mapsets_added), (1, 1))
        appended = td.import_dataset(second, self.output)
        self.assertEqual((appended.maps_added, appended.mapsets_added), (1, 0))
        self.assertEqual((appended.total_maps, appended.total_mapsets), (2, 1))
        metadata = self.read_metadata()
        self.assertEqual(metadata["BeatmapSetId"].nunique(), 1)
        self.assertEqual(set(metadata["Version"]), {"Easy", "Hard"})

    def test_plain_folder_audiofilename_traversal_is_rejected(self):
        secret = self.sources / "secret.mp3"
        secret.write_bytes(b"outside the mapset")
        folder = self.write_mapset(self.sources / "Traversing", set_id=36, first_map_id=361,
                                   create_audio=False)
        osu = folder / "Song - Insane.osu"
        osu.write_text(osu.read_text(encoding="utf-8").replace(
            "AudioFilename: audio.mp3", "AudioFilename: ..\\secret.mp3"), encoding="utf-8")
        preview = td.preview_import(folder)
        self.assertEqual(preview.beatmaps, 0)
        self.assertEqual(preview.skipped[0].reason, "audio file not found in the mapset folder")
        summary = td.import_dataset(folder, self.output)
        self.assertEqual(summary.maps_added, 0)
        self.assertFalse((self.output / "data").exists())
        self.assertEqual(secret.read_bytes(), b"outside the mapset")  # outside file untouched

    def test_read_only_source_files_copy_writable(self):
        folder = self.write_mapset(self.sources / "Read Only", set_id=37, first_map_id=371)
        os.chmod(folder / "audio.mp3", stat.S_IREAD)
        os.chmod(folder / "Song - Insane.osu", stat.S_IREAD)
        summary = td.import_dataset(folder, self.output)
        self.assertEqual(summary.maps_added, 1)
        data_folder = self.output / "data" / "Read Only"
        for name in ("audio.mp3", "Song - Insane.osu"):
            with self.subTest(name=name):
                # A propagated read-only bit fails this open on Windows and
                # would later break rollback and dataset maintenance.
                with open(data_folder / name, "r+b"):
                    pass

    def test_rollback_removes_read_only_files_and_keeps_original_error(self):
        first = self.write_mapset(self.sources / "First", set_id=38, first_map_id=381)
        second = self.write_mapset(self.sources / "Second", set_id=39, first_map_id=391)
        td.import_dataset(first, self.output)
        before = self.snapshot(self.output)
        original = td._copy_file

        def force_read_only(source, target, cancel, on_create=None):
            original(source, target, cancel, on_create)
            if target.suffix in {".mp3", ".osu"}:
                os.chmod(target, stat.S_IREAD)  # run-created file locked anyway

        with patch.object(td, "_copy_file", side_effect=force_read_only), \
                patch.object(td, "_write_metadata", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                td.import_dataset(second, self.output)
        self.assertEqual(self.snapshot(self.output), before)
        self.assertFalse((self.output / "data" / "Second").exists())

    def test_concurrent_import_fails_early_then_later_import_proceeds(self):
        self.write_mapset(self.sources / "First", set_id=40, first_map_id=401)
        lock = td._OutputLock(self.output)
        fd = os.open(lock.path, os.O_RDWR | os.O_CREAT)
        try:
            td._portable_lock(fd)  # the OS-level lock a concurrent importer holds
            with self.assertRaisesRegex(td.DatasetImportError, "already writing"):
                td.import_dataset(self.sources, self.output)
            self.assertFalse((self.output / "metadata.parquet").exists())
            self.assertFalse(self.output.exists())
        finally:
            td._portable_unlock(fd)
            os.close(fd)
        summary = td.import_dataset(self.sources, self.output)  # released lock is usable again
        self.assertEqual(summary.maps_added, 1)

    def test_competing_import_process_cannot_race_snapshot_and_append(self):
        first = self.write_mapset(self.sources / "First", set_id=60, first_map_id=601)
        second = self.write_mapset(self.sources / "Second", set_id=61, first_map_id=611)
        ready = self.root / "metadata-write-started"
        release = self.root / "release-metadata-write"
        child_script = f"""
import sys
import time
from pathlib import Path
sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r})
from desktop import training_datasets as td
original = td._write_metadata
ready = Path({str(ready)!r})
release = Path({str(release)!r})
def write_metadata(path, existing, rows, *args, **kwargs):
    ready.touch()
    deadline = time.monotonic() + 15
    while not release.exists() and time.monotonic() < deadline:
        time.sleep(.01)
    if not release.exists():
        raise TimeoutError('metadata gate timed out')
    return original(path, existing, rows, *args, **kwargs)
td._write_metadata = write_metadata
summary = td.import_dataset({str(first)!r}, {str(self.output)!r})
print(summary.maps_added, flush=True)
"""
        child = subprocess.Popen(
            [sys.executable, "-c", child_script],
            cwd=Path(__file__).resolve().parents[1],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.monotonic() + 20
            while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(ready.exists(), "First importer did not reach metadata publication")
            with self.assertRaisesRegex(td.DatasetImportError, "already writing"):
                td.import_dataset(second, self.output)
            self.assertFalse((self.output / "metadata.parquet").exists())
        finally:
            release.touch()
        stdout, stderr = child.communicate(timeout=20)
        self.assertEqual(child.returncode, 0, stderr)
        self.assertIn("1", stdout)

        appended = td.import_dataset(second, self.output)
        self.assertEqual((appended.maps_added, appended.total_maps), (1, 2))
        metadata = self.read_metadata()
        self.assertEqual(set(metadata["Id"]), {601, 611})
        self.assertEqual(set(metadata["BeatmapSetId"]), {60, 61})

    def test_existing_audio_hash_scan_can_be_cancelled_between_chunks(self):
        first = self.write_mapset(self.sources / "First", set_id=62, first_map_id=621,
                                  audio_bytes=b"x" * 100)
        second = self.write_mapset(self.sources / "Second", set_id=63, first_map_id=631)
        td.import_dataset(first, self.output)
        before = self.snapshot(self.output)
        hashing_existing = []
        checks = []
        original = td._content_hash

        def hash_audio(path, cancel=None):
            if path.is_relative_to(self.output / "data"):
                hashing_existing.append(path)
                self.assertIs(cancel, should_cancel)
            return original(path, cancel)

        def should_cancel():
            if hashing_existing:
                checks.append(True)
            return len(checks) >= 3

        with patch.object(td, "_content_hash", side_effect=hash_audio), \
                patch.object(td, "_IO_CHUNK", 4), self.assertRaises(td.ImportCancelled):
            td.import_dataset(second, self.output, cancel=should_cancel)
        self.assertEqual(len(checks), 3)
        self.assertEqual(len(hashing_existing), 1)
        self.assertEqual(self.snapshot(self.output), before)

    def test_import_staging_uses_destination_volume_and_is_cleaned_up(self):
        folder = self.write_mapset(self.sources / "Staged", set_id=64, first_map_id=641)
        archive = self.root / "Staged.osz"
        zip_folder(folder, archive)
        original = td._collect_mapsets
        for existing_output in (False, True):
            with self.subTest(existing_output=existing_output):
                output = self.root / f"destination-{existing_output}"
                if existing_output:
                    output.mkdir()
                staging_paths = []

                def collect(paths, staging, *args):
                    staging_paths.append(staging.parent)
                    expected_parent = output if existing_output else output.parent
                    self.assertEqual(staging.parent.parent, expected_parent)
                    self.assertEqual(staging.parent.stat().st_dev, expected_parent.stat().st_dev)
                    return original(paths, staging, *args)

                with patch.object(td, "_collect_mapsets", side_effect=collect):
                    summary = td.import_dataset(archive, output)
                self.assertEqual(summary.maps_added, 1)
                self.assertTrue(staging_paths)
                self.assertTrue(all(not staging.exists() for staging in staging_paths))

    def test_cancelled_import_releases_the_output_lock(self):
        self.write_mapset(self.sources / "First", set_id=41, first_map_id=411)
        events = []

        def cancel():
            return any(event.stage == "importing" for event in events)

        with self.assertRaises(td.ImportCancelled):
            td.import_dataset(self.sources, self.output, cancel=cancel, progress=events.append)
        summary = td.import_dataset(self.sources, self.output)  # lock must not stay held
        self.assertEqual(summary.maps_added, 1)


class OszImportTests(ImportFixtureCase):
    def setUp(self):
        super().setUp()
        self.mapset = self.write_mapset(
            self.sources / "555 Artist - Packed", set_id=555, first_map_id=5555,
            diffs=("Insane", "Extreme"))
        self.osz = self.root / "555 Artist - Packed.osz"
        zip_folder(self.mapset, self.osz)

    def test_osz_import_matches_folder_import_and_preserves_source(self):
        before = self.snapshot(self.root)
        summary = td.import_dataset([self.osz], self.output)
        self.assertEqual(summary.maps_added, 2)
        self.assertEqual(summary.mapsets_added, 1)
        df = self.read_metadata()
        row = df[df["BeatmapFile"] == "Song - Insane.osu"].iloc[0]
        self.assertEqual(row["BeatmapSetId"], 555)
        self.assertEqual(row["Id"], 5555)
        self.assertEqual(row["BeatmapSetFolder"], "555 Artist - Packed")
        data_folder = self.output / "data" / "555 Artist - Packed"
        self.assertTrue((data_folder / "audio.mp3").is_file())
        self.assertTrue((data_folder / "Song - Extreme.osu").is_file())
        after = self.snapshot(self.root)
        self.assertEqual({key: after[key] for key in before}, before)  # sources untouched

    def test_osz_inside_folder_source_is_imported(self):
        exports = self.sources / "exports"
        exports.mkdir()
        zip_folder(self.mapset, exports / "555 Artist - Packed.osz")
        self.write_mapset(self.sources / "666 Artist - Loose", set_id=666, first_map_id=6666)
        preview = td.preview_import([self.sources])
        self.assertEqual((preview.mapsets, preview.beatmaps, preview.archives), (2, 3, 1))
        summary = td.import_dataset([self.sources], self.output)
        self.assertEqual(summary.maps_added, 3)

    def test_duplicate_folder_and_osz_sources_import_once(self):
        summary = td.import_dataset([self.sources, self.osz], self.output)
        self.assertEqual(summary.maps_added, 2)
        self.assertEqual(summary.mapsets_added, 1)
        self.assertTrue(any("already present" in skip.reason for skip in summary.skipped))

    def test_progress_includes_extraction_stage(self):
        events = []
        td.import_dataset([self.osz], self.output, progress=events.append)
        self.assertEqual([event.stage for event in events],
                         ["extracting", "extracting", "importing"])
        self.assertEqual(events[1].current, 1)
        self.assertEqual(events[1].total, 1)

    def test_cancelled_during_extraction_writes_nothing(self):
        with self.assertRaises(td.ImportCancelled):
            td.import_dataset([self.osz], self.output, cancel=lambda: True)
        self.assertFalse((self.output / "metadata.parquet").exists())

    def test_corrupt_and_unsafe_archives_rejected_others_import(self):
        good = self.write_mapset(self.sources / "777 Artist - Good", set_id=777,
                                 first_map_id=7777)
        zip_folder(good, self.sources / "777 Artist - Good.osz")
        cases = {
            "corrupt.osz": None,
            "traversal.osz": {"../evil.osu": b"malicious"},
            "absolute.osz": {"/etc/evil.osu": b"malicious"},
            "drive.osz": {"C:\\evil.osu": b"malicious"},
            "unc.osz": {"\\\\server\\share\\evil.osu": b"malicious"},
            "symlink.osz": {"link.osu": b"malicious"},
        }
        for name, entries in cases.items():
            path = self.sources / name
            if entries is None:
                path.write_bytes(b"this is not a zip file")
            elif name == "symlink.osz":
                build_osz(path, entries, external_attr=(stat.S_IFLNK | 0o777) << 16)
            else:
                build_osz(path, entries)
        preview = td.preview_import([self.sources])
        rejected = {Path(skip.path).name: skip.reason for skip in preview.skipped}
        for name in cases:
            self.assertIn("archive rejected", rejected[name], name)
        self.assertEqual((preview.mapsets, preview.beatmaps), (2, 3))
        summary = td.import_dataset([self.sources], self.output)
        self.assertEqual(summary.maps_added, 3)  # only the two valid mapsets
        self.assertEqual(sorted(os.listdir(self.output / "data")),
                         ["555 Artist - Packed", "777 Artist - Good"])

    def test_archive_size_and_entry_limits(self):
        limits = td.ArchiveLimits(max_uncompressed_bytes=10)
        preview = td.preview_import([self.osz], archive_limits=limits)
        self.assertIn("exceeds the limit", preview.skipped[0].reason)
        self.assertEqual(preview.mapsets, 0)
        summary = td.import_dataset([self.osz], self.output, archive_limits=limits)
        self.assertEqual(summary.maps_added, 0)
        with self.assertRaises(ValueError):
            td.ArchiveLimits(max_uncompressed_bytes=-1)
        preview = td.preview_import([self.osz],
                                    archive_limits=td.ArchiveLimits(max_entries=1))
        self.assertIn("entries", preview.skipped[0].reason)
        self.assertEqual(preview.mapsets, 0)

    def test_copy_bounded_rejects_lying_stream(self):
        output = io.BytesIO()
        with self.assertRaises(td._UnsafeArchiveError):
            td._copy_bounded(io.BytesIO(b"x" * 100), output, budget=50)
        self.assertEqual(output.getvalue(), b"")
        output = io.BytesIO()
        copied = td._copy_bounded(io.BytesIO(b"x" * 10), output, budget=50)
        self.assertEqual(copied, 10)
        self.assertEqual(output.getvalue(), b"x" * 10)

    def test_reserved_and_unwritable_entry_names_rejected(self):
        cases = (
            {"CON.osu": b"x"},
            {"aux.mp3": b"x"},
            {"audio.mp3.  .": b"x"},
            {"dir?name/file.osu": b"x"},
        )
        for entries in cases:
            with self.subTest(entries=list(entries)):
                bad = self.sources / "bad.osz"
                build_osz(bad, entries)
                preview = td.preview_import([bad])
                self.assertEqual(preview.mapsets, 0)
                self.assertIn("archive rejected", preview.skipped[0].reason)


class StagingCollisionTests(ImportFixtureCase):
    """Archive staging folders must be unique per archive and never hit reserved names."""

    def test_casefold_archive_names_get_unique_staging_dirs(self):
        first = self.write_mapset(self.root / "packed" / "a" / "One", set_id=91, first_map_id=911)
        second = self.write_mapset(self.root / "packed" / "b" / "Two", set_id=92, first_map_id=921)
        (self.sources / "a").mkdir(parents=True)
        (self.sources / "b").mkdir(parents=True)
        zip_folder(first, self.sources / "a" / "Same.osz")
        zip_folder(second, self.sources / "b" / "same.osz")
        summary = td.import_dataset(self.sources, self.output)
        self.assertEqual(summary.maps_added, 2)
        self.assertEqual(set(self.read_metadata()["BeatmapSetId"]), {91, 92})

    def test_archive_names_cannot_collide_with_lazer_staging_dirs(self):
        lazer = self.sources / "lazer-storage"
        (lazer / "files").mkdir(parents=True)
        (lazer / "client.realm").write_bytes(b"realm database placeholder")
        osu_bytes = OSU_TEMPLATE.format(audio="audio.mp3", mode=0, version="Insane",
                                        map_id=931, set_id=93,
                                        objects=THREE_CIRCLES).encode("utf-8")
        records = [{"id": "c" * 32, "online_id": 93,
                    "files": [self.blob(lazer, "Map.osu", osu_bytes),
                              self.blob(lazer, "audio.mp3", b"staged lazer audio")]}]
        packed = self.write_mapset(self.sources / "packed", set_id=94, first_map_id=941)
        archive = self.sources / "lazer-0.osz"  # stem matches the reserved lazer-0 folder
        zip_folder(packed, archive)
        with patch.object(td, "_read_lazer_manifest", return_value=records):
            summary = td.import_dataset([lazer, archive], self.output)
        self.assertEqual(summary.maps_added, 2)
        metadata = self.read_metadata()
        self.assertEqual(set(metadata["BeatmapSetId"]), {93, 94})
        self.assertTrue(any(str(folder).startswith("93 lazer")
                            for folder in metadata["BeatmapSetFolder"]))

    def blob(self, lazer_root: Path, name: str, content: bytes) -> dict:
        """Fake the native manifest (blobs + record list) to avoid pwsh/Realm."""
        digest = hashlib.sha256(content).hexdigest()
        path = lazer_root / "files" / digest[0] / digest[:2] / digest
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return {"name": name, "hash": digest}


class ArchiveRegressionTests(ImportFixtureCase):
    def test_case_insensitive_and_normalized_entry_collisions_reject_archive(self):
        cases = [
            {"audio.mp3": b"first", "AUDIO.MP3": b"second"},
            {"folder/file.osu": b"first", "folder\\file.osu": b"second"},
            {"folder": b"file", "folder/map.osu": b"map"},
            {"folder/map.osu": b"map", "folder": b"file"},
            {"bad\nname.osu": b"map"},
        ]
        for index, entries in enumerate(cases):
            with self.subTest(entries=list(entries)):
                archive = self.sources / f"unsafe-{index}.osz"
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)  # deliberately colliding ZIP entries
                    build_osz(archive, entries)
                preview = td.preview_import(archive)
                self.assertEqual(preview.beatmaps, 0)
                self.assertIn("archive rejected", preview.skipped[0].reason)

    def test_archive_stages_only_maps_and_referenced_audio(self):
        text = OSU_TEMPLATE.format(audio='"Media\\\\Track.MP3"', mode=0, version="Insane",
                                   map_id=651, set_id=65, objects=THREE_CIRCLES)
        entries = {
            "Map.osu": text.encode("utf-8"),
            "media/track.mp3": b"referenced recording",
            "unused.mp3": b"x" * 10_000,
            "video.avi": b"x" * 10_000,
            'storyboard/invalid?image.png': b"x" * 10_000,
            'storyboard/aux.png': b"unused image",
        }
        archive = self.root / "Selective.osz"
        build_osz(archive, entries)
        useful = {"Map.osu", "media/track.mp3"}
        budget = sum(len(entries[name]) for name in useful)
        opened = []
        original = zipfile.ZipFile.open

        def open_entry(archive_file, member, *args, **kwargs):
            opened.append(member.filename if isinstance(member, zipfile.ZipInfo) else member)
            return original(archive_file, member, *args, **kwargs)

        with patch.object(zipfile.ZipFile, "open", open_entry):
            summary = td.import_dataset(
                archive, self.output,
                archive_limits=td.ArchiveLimits(max_uncompressed_bytes=budget))
        self.assertEqual(summary.maps_added, 1)
        self.assertEqual(summary.skipped, ())
        self.assertEqual(set(opened), useful)
        files = {p.relative_to(self.output / "data" / "Selective").as_posix()
                 for p in (self.output / "data" / "Selective").rglob("*") if p.is_file()}
        self.assertEqual(files, useful)
        row = self.read_metadata().iloc[0]
        self.assertEqual(row["AudioFile"], "media/track.mp3")

    def test_archive_preserves_single_audio_fallback(self):
        text = OSU_TEMPLATE.format(audio="missing.mp3", mode=0, version="Insane",
                                   map_id=661, set_id=66, objects=THREE_CIRCLES)
        archive = self.root / "Fallback.osz"
        build_osz(archive, {"Map.osu": text, "Actual.MP3": b"fallback recording"})
        self.assertEqual(td.import_dataset(archive, self.output).maps_added, 1)
        self.assertEqual(self.read_metadata().iloc[0]["AudioFile"], "Actual.MP3")

    def test_omitting_unused_tracks_does_not_enable_ambiguous_audio_fallback(self):
        valid = OSU_TEMPLATE.format(audio="used.mp3", mode=0, version="Valid",
                                    map_id=681, set_id=68, objects=THREE_CIRCLES)
        missing = OSU_TEMPLATE.format(audio="missing.mp3", mode=0, version="Missing",
                                      map_id=682, set_id=68, objects=THREE_CIRCLES)
        archive = self.root / "Ambiguous.osz"
        build_osz(archive, {"Valid.osu": valid, "Missing.osu": missing,
                            "used.mp3": b"used", "unused.mp3": b"unused"})
        summary = td.import_dataset(archive, self.output)
        self.assertEqual(summary.maps_added, 1)
        self.assertEqual(list(self.read_metadata()["Id"]), [681])
        self.assertEqual(len(summary.skipped), 1)
        self.assertEqual(summary.skipped[0].reason, "audio file not found in the mapset folder")
        self.assertFalse((self.output / "data" / "Ambiguous" / "unused.mp3").exists())
        preview = td.preview_import(archive)
        self.assertEqual((preview.mapsets, preview.beatmaps), (1, 1))

    def test_overflowing_object_timestamps_skip_only_the_malformed_map(self):
        valid = OSU_TEMPLATE.format(audio="valid.mp3", mode=0, version="Valid",
                                    map_id=683, set_id=68, objects=THREE_CIRCLES)
        for index, objects in enumerate(("256,192,1e309,1,0",
                                         "256,192,1000,8,0,1e309",
                                         "256,192,1000,128,0,1e309:0:0:0:0:")):
            with self.subTest(objects=objects):
                malformed = OSU_TEMPLATE.format(
                    audio="invalid.mp3", mode=0, version="Malformed",
                    map_id=684, set_id=68, objects=objects)
                archive = self.root / f"Overflow-{index}.osz"
                output = self.root / f"dataset-{index}"
                build_osz(archive, {"Valid.osu": valid, "Malformed.osu": malformed,
                                    "valid.mp3": b"valid recording",
                                    "invalid.mp3": b"unused recording"})
                preview = td.preview_import(archive)
                self.assertEqual((preview.mapsets, preview.beatmaps), (1, 1))
                summary = td.import_dataset(archive, output)
                self.assertEqual(summary.maps_added, 1)
                self.assertEqual(list(pd.read_parquet(output / "metadata.parquet")["Id"]), [683])
                for skipped in (preview.skipped, summary.skipped):
                    self.assertEqual(len(skipped), 1)
                    self.assertTrue(skipped[0].path.endswith("Malformed.osu"))
                    self.assertIn("could not read beatmap", skipped[0].reason)
                files = {path.name for path in (output / "data").rglob("*") if path.is_file()}
                self.assertEqual(files, {"Valid.osu", "valid.mp3"})

    def test_cancellation_during_archive_audio_stream_cleans_destination_staging(self):
        first = self.write_mapset(self.sources / "First", set_id=69, first_map_id=691)
        second = self.write_mapset(self.sources / "Second", set_id=70, first_map_id=701,
                                   audio_bytes=b"y" * (td._IO_CHUNK * 3))
        archive = self.root / "Second.osz"
        zip_folder(second, archive)
        td.import_dataset(first, self.output)
        before = self.snapshot(self.output)
        original = td._copy_bounded
        reading_audio = []

        def copy(source, output, budget, cancel=None):
            if Path(output.name).suffix == ".mp3":
                reading_audio.append(True)
            return original(source, output, budget, cancel)

        checks = []

        def cancel():
            if reading_audio:
                checks.append(True)
            return len(checks) >= 2

        with patch.object(td, "_copy_bounded", side_effect=copy), self.assertRaises(td.ImportCancelled):
            td.import_dataset(archive, self.output, cancel=cancel)
        self.assertEqual(len(checks), 2)
        self.assertEqual(self.snapshot(self.output), before)
        self.assertFalse(list(self.output.glob(".mmrs-import-*")))

    def test_selected_audio_symlinks_traversal_and_collisions_reject_archive(self):
        text = OSU_TEMPLATE.format(audio="media/track.mp3", mode=0, version="Insane",
                                   map_id=671, set_id=67, objects=THREE_CIRCLES)
        cases = (
            ({"Map.osu": text, "media/track.mp3": b"audio", "MEDIA/TRACK.MP3": b"other"}, None),
            ({"Map.osu": text, "media": b"file", "media/track.mp3": b"audio"}, None),
            ({"Map.osu": text, "media/../track.mp3": b"audio"}, None),
            ({"Map.osu": text, "media/track.mp3": b"audio"}, "media/track.mp3"),
        )
        for index, (entries, symlink) in enumerate(cases):
            with self.subTest(index=index):
                archive = self.root / f"Unsafe-{index}.osz"
                build_osz(archive, entries)
                if symlink:
                    with zipfile.ZipFile(archive, "w") as packed:
                        for name, payload in entries.items():
                            info = zipfile.ZipInfo(name)
                            info.external_attr = ((stat.S_IFLNK | 0o777) if name == symlink
                                                  else (stat.S_IFREG | 0o600)) << 16
                            packed.writestr(info, payload)
                summary = td.import_dataset(archive, self.output)
                self.assertEqual(summary.maps_added, 0)
                self.assertIn("archive rejected", summary.skipped[0].reason)
                self.assertFalse(self.output.exists())

    def test_streaming_extraction_checks_cancellation_between_chunks(self):
        calls = []

        def cancel():
            calls.append(True)
            return len(calls) > 1

        with patch.object(td, "_IO_CHUNK", 4), self.assertRaises(td.ImportCancelled):
            td._copy_bounded(io.BytesIO(b"0123456789"), io.BytesIO(), 100, cancel)
        self.assertEqual(len(calls), 2)

    def test_invalid_limit_types_are_rejected(self):
        for options in ({"max_entries": True}, {"max_entries": 1.5},
                        {"max_uncompressed_bytes": "10"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                td.ArchiveLimits(**options)


class StatusMetadataRegressionTests(ImportFixtureCase):
    """Focused round-trip coverage for fetched statuses and protected fields."""

    def setUp(self):
        super().setUp()
        self.folder = self.write_mapset(
            self.sources / "101 Status Song", set_id=101, first_map_id=1001)
        self.osu = self.folder / "Song - Insane.osu"
        self.checksum = hashlib.md5(self.osu.read_bytes()).hexdigest()

    def read_row(self):
        return self.read_metadata().iloc[0]

    def test_status_transport_validation_is_strict_but_pending_zero_is_valid(self):
        invalid = (
            [],
            "status metadata",
            {1: {}},
            {"z" * 32: {}},
            {self.checksum: None},
            {self.checksum: {"status": 1}},
            {self.checksum: {"ranked": True}},
            {self.checksum: {"beatmapset_ranked": False}},
            {self.checksum: {"ranked": 1.5}},
            {self.checksum: {"unsupported": "pending"}},
            {"a" * 32: {}, "A" * 32: {}},
        )
        for payload in invalid:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                td.import_dataset(self.folder, self.output, status_metadata=payload)
            self.assertFalse((self.output / "metadata.parquet").exists())

        summary = td.import_dataset(
            self.folder, self.output, status="pending",
            status_metadata={self.checksum: {
                "status": "pending", "ranked": 0,
                "beatmapset_status": "pending", "beatmapset_ranked": 0,
            }})
        self.assertEqual(summary.maps_added, 1)
        row = self.read_row()
        self.assertEqual((row["Status"], row["Ranked"]), ("pending", 0))
        self.assertEqual((row["BeatmapSetStatus"], row["BeatmapSetRanked"]),
                         ("pending", 0))

    def test_fetched_difficulty_precedes_parent_for_gate_and_pair_sync(self):
        td.import_dataset(
            self.folder, self.output, status="loved", user_id=77, year=2020,
            status_metadata={self.checksum: {
                "status": "ranked", "ranked": 1,
                "beatmapset_status": "pending", "beatmapset_ranked": 0,
            }})
        row = self.read_row()
        # The fetched difficulty is the effective status, so a known Ranked
        # map remains protected even though its parent is Pending. Both pairs
        # retain their independent fetched values.
        self.assertEqual((row["Status"], row["Ranked"]), ("ranked", 1))
        self.assertEqual((row["BeatmapSetStatus"], row["BeatmapSetRanked"]),
                         ("pending", 0))
        self.assertEqual((row["UserId"], row["BeatmapSetUserId"]), (-1, -1))

    def test_saved_and_fetched_status_precedence_preserves_known_string_and_pending_zero(self):
        # Seed a known saved status so an unknown successful fetch has a real
        # fallback to exercise, rather than immediately using Graveyard.
        td.import_dataset(self.folder, self.output, status="loved", user_id=55, year=2012)
        saved = self.read_row()
        saved_dates = {column: saved[column] for column in (
            "BeatmapSetLastUpdated", "RankedDate", "SubmittedDate", "LastUpdated")}

        td.import_dataset(
            self.folder, self.output, status="pending", user_id=77, year=2020,
            status_metadata={self.checksum: {
                "status": "not-a-canonical-status", "ranked": None,
                "beatmapset_status": None, "beatmapset_ranked": None,
            }})
        row = self.read_row()
        # Unknown fetched values fall back to saved difficulty before saved set;
        # the saved Loved status is protected from the requested Pending override.
        self.assertEqual((row["Status"], row["Ranked"]), ("loved", 4))
        self.assertEqual((row["UserId"], row["BeatmapSetUserId"]), (55, 55))
        for column, value in saved_dates.items():
            self.assertEqual(row[column], value)

        td.import_dataset(
            self.folder, self.output, status="pending", user_id=77, year=2020,
            status_metadata={self.checksum: {
                "status": "ranked", "ranked": 0,
            }})
        row = self.read_row()
        # A known string wins over the contradictory numeric code 0.
        self.assertEqual((row["Status"], row["Ranked"]), ("ranked", 1))
        self.assertEqual((row["UserId"], row["BeatmapSetUserId"]), (55, 55))
        for column, value in saved_dates.items():
            self.assertEqual(row[column], value)

        td.import_dataset(
            self.folder, self.output, status="pending", user_id=77, year=2020,
            status_metadata={self.checksum: {
                "status": None, "ranked": 0,
                "beatmapset_status": None, "beatmapset_ranked": 0,
            }})
        row = self.read_row()
        # With no recognized string, numeric Pending 0 is valid and makes the
        # row eligible for the requested manual values.
        self.assertEqual((row["Status"], row["Ranked"]), ("pending", 0))
        self.assertEqual((row["BeatmapSetStatus"], row["BeatmapSetRanked"]),
                         ("pending", 0))
        self.assertEqual((row["UserId"], row["BeatmapSetUserId"]), (77, 77))
        self.assertEqual(row["LastUpdated"].year, 2020)

    def test_status_only_existing_refresh_commits_zero_additions(self):
        td.import_dataset(self.folder, self.output)
        summary = td.import_dataset(
            self.folder, self.output, status="ranked",
            selected_checksums=[self.checksum],
            status_metadata={self.checksum: {
                "status": "loved", "beatmapset_status": "loved",
            }})
        self.assertEqual((summary.maps_added, summary.mapsets_added), (0, 0))
        metadata = self.read_metadata()
        self.assertEqual(len(metadata), 1)
        self.assertEqual(str(metadata["Id"].dtype), "int64")
        row = metadata.iloc[0]
        self.assertEqual((row["Status"], row["Ranked"]), ("loved", 4))
        self.assertEqual((row["BeatmapSetStatus"], row["BeatmapSetRanked"]),
                         ("loved", 4))

    def test_blank_year_preserves_existing_dates_and_leap_day_override_is_safe(self):
        leap_timestamp = dt.datetime(2020, 2, 29, 12, 34, 56).timestamp()
        os.utime(self.osu, (leap_timestamp, leap_timestamp))
        td.import_dataset(self.folder, self.output, status="pending", user_id=12, year=2021)
        before = self.read_row()
        self.assertEqual((before["LastUpdated"].year, before["LastUpdated"].month,
                          before["LastUpdated"].day), (2021, 2, 28))
        dates = {column: before[column] for column in (
            "BeatmapSetLastUpdated", "RankedDate", "SubmittedDate", "LastUpdated")}

        # The fetched Loved status protects the row, so a blank Year must not
        # reset any existing timestamp while the status refresh is persisted.
        td.import_dataset(
            self.folder, self.output, status="ranked", user_id=99, year=None,
            status_metadata={self.checksum: {"status": "loved"}})
        after = self.read_row()
        self.assertEqual(after["Status"], "loved")
        for column, value in dates.items():
            self.assertEqual(after[column], value)

    def test_status_refresh_cancellation_leaves_existing_dataset_unchanged(self):
        td.import_dataset(self.folder, self.output)
        before = self.snapshot(self.output)
        announced = {"value": False}

        def progress(event):
            if event.stage == "importing":
                announced["value"] = True

        with self.assertRaises(td.ImportCancelled):
            td.import_dataset(
                self.folder, self.output,
                status_metadata={self.checksum: {"status": "loved"}},
                cancel=lambda: announced["value"], progress=progress)
        self.assertEqual(self.snapshot(self.output), before)
        self.assertEqual(self.read_row()["Status"], "ranked")

    def test_status_refresh_publication_failure_rolls_back_metadata(self):
        td.import_dataset(self.folder, self.output)
        before = self.snapshot(self.output)
        with patch.object(td, "_write_metadata", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                td.import_dataset(
                    self.folder, self.output,
                    status_metadata={self.checksum: {"status": "loved"}})
        self.assertEqual(self.snapshot(self.output), before)
        self.assertEqual(self.read_row()["Status"], "ranked")

    def test_within_run_duplicate_checksum_adds_only_one_row(self):
        second = self.write_mapset(
            self.sources / "202 Duplicate Song", set_id=202, first_map_id=2020)
        second_osu = second / "Song - Insane.osu"
        second_osu.write_bytes(self.osu.read_bytes())
        summary = td.import_dataset(
            [self.folder, second], self.output,
            selected_checksums=[self.checksum])
        self.assertEqual((summary.maps_added, summary.mapsets_added), (1, 1))
        self.assertEqual(len(self.read_metadata()), 1)
        self.assertTrue(any("already present" in skip.reason for skip in summary.skipped))

    def test_legacy_api_status_protects_new_row_manual_fields(self):
        source_timestamp = dt.datetime(2020, 6, 1, 10, 11, 12).timestamp()
        os.utime(self.osu, (source_timestamp, source_timestamp))
        map_id = 1001
        api = {map_id: {
            "beatmap": {"id": map_id, "status": "ranked"},
            "beatmapset": {"status": "ranked"},
        }}
        td.import_dataset(
            self.folder, self.output, status="pending", user_id=77, year=2012,
            api_metadata=api)
        row = self.read_row()
        self.assertEqual((row["Status"], row["Ranked"]), ("ranked", 1))
        self.assertEqual((row["BeatmapSetStatus"], row["BeatmapSetRanked"]),
                         ("ranked", 1))
        self.assertEqual((row["UserId"], row["BeatmapSetUserId"]), (-1, -1))
        self.assertEqual(row["LastUpdated"].year, 2020)

    def test_legacy_api_pending_allows_manual_precedence_on_existing_row(self):
        td.import_dataset(self.folder, self.output, status="ranked", user_id=77, year=2012)
        saved = self.read_row()
        saved_dates = {column: saved[column] for column in (
            "BeatmapSetLastUpdated", "RankedDate", "SubmittedDate", "LastUpdated")}
        map_id = 1001
        api = {map_id: {
            "beatmap": {
                "id": map_id, "status": "pending", "user_id": 999,
                "last_updated": "2000-01-01T00:00:00Z",
            },
            "beatmapset": {
                "status": "ranked", "user_id": 888,
                "last_updated": "2000-01-01T00:00:00Z",
            },
        }}
        summary = td.import_dataset(
            self.folder, self.output, status="ranked", user_id=77, year=2012,
            api_metadata=api)
        self.assertEqual(summary.maps_added, 0)
        row = self.read_row()
        # Difficulty Pending makes the row eligible; manual values then win
        # over the legacy API payload, even though they match saved values.
        self.assertEqual((row["Status"], row["Ranked"]), ("ranked", 1))
        self.assertEqual((row["BeatmapSetStatus"], row["BeatmapSetRanked"]),
                         ("ranked", 1))
        self.assertEqual((row["UserId"], row["BeatmapSetUserId"]), (77, 77))
        for column, value in saved_dates.items():
            self.assertEqual(row[column], value)


class PreparedMetadataTests(ImportFixtureCase):
    def setUp(self):
        super().setUp()
        self.first = self.write_mapset(self.sources / "First", set_id=31, first_map_id=311)
        self.second = self.write_mapset(self.sources / "Second", set_id=32, first_map_id=321)
        td.import_dataset(self.first, self.output)

    def test_append_preserves_extra_prepared_metadata_columns(self):
        metadata = self.read_metadata()
        metadata["CustomLabel"] = "keep my curated metadata"
        metadata.to_parquet(self.output / "metadata.parquet", index=False)
        td.import_dataset(self.second, self.output)
        first = self.read_metadata().query("Id == 311").iloc[0]
        self.assertEqual(first["CustomLabel"], "keep my curated metadata")

    def test_append_dataset2_defaults_top_tags_without_changing_curated_tags(self):
        metadata = self.read_metadata()
        metadata["TopTagIds"] = [[4, 8]]
        metadata["TopTagCounts"] = [[9, 3]]
        metadata = metadata.set_index(["BeatmapSetId", "Id"])
        metadata.index.names = ["BeatmapSetId", "BeatmapId"]
        metadata.to_parquet(self.output / "metadata.parquet")
        summary = td.import_dataset(self.second, self.output)
        self.assertEqual(summary.maps_added, 1)
        metadata = self.read_metadata()
        first = metadata.query("Id == 311").iloc[0]
        second = metadata.query("Id == 321").iloc[0]
        self.assertEqual(list(first["TopTagIds"]), [4, 8])
        self.assertEqual(list(first["TopTagCounts"]), [9, 3])
        self.assertEqual(list(second["TopTagIds"]), [])
        self.assertEqual(list(second["TopTagCounts"]), [])
        self.assertEqual(list(zip(second["TopTagIds"], second["TopTagCounts"])), [])

    def test_invalid_prepared_metadata_fails_before_copying(self):
        original = self.read_metadata()
        cases = [("BeatmapSetFolder", "../escape"), ("AudioFile", "C:/absolute.mp3"),
                 ("Id", None), ("Id", 1.5)]
        for column, value in cases:
            with self.subTest(column=column, value=value):
                metadata = original.copy()
                metadata[column] = value
                metadata.to_parquet(self.output / "metadata.parquet", index=False)
                before = self.snapshot(self.output)
                with self.assertRaisesRegex(td.DatasetImportError, "Invalid prepared metadata"):
                    td.import_dataset(self.second, self.output)
                self.assertEqual(self.snapshot(self.output), before)
                self.assertFalse((self.output / "data" / "Second").exists())


class LazerFallbackTests(ImportFixtureCase):
    def setUp(self):
        super().setUp()
        self.lazer = self.root / "lazer"
        (self.lazer / "files").mkdir(parents=True)
        (self.lazer / "client.realm").write_bytes(b"realm database placeholder")
        self.exports = self.lazer / "exports"
        self.exports.mkdir()
        scratch = self.root / "scratch"
        mapset = self.write_mapset(scratch / "packed", set_id=888, first_map_id=8888)
        zip_folder(mapset, self.exports / "888 Artist - Exported.osz")

    def test_lazer_folder_is_refused_with_export_fallback(self):
        before = self.snapshot(self.lazer)
        with self.assertRaisesRegex(td.LazerInstallError, "Export mapsets"):
            td.preview_import([self.lazer])
        with self.assertRaises(td.LazerInstallError):
            td.import_dataset([self.lazer], self.output)
        self.assertFalse((self.output / "metadata.parquet").exists())
        self.assertEqual(self.snapshot(self.lazer), before)  # installation untouched

    def test_lazer_database_access_fails_cleanly_on_invalid_database(self):
        from desktop import training_library

        before = self.snapshot(self.lazer)
        operations = (
            (td.LazerInstallError, lambda: td.preview_import([self.lazer])),
            (td.LazerInstallError,
             lambda: td.import_dataset([self.lazer], self.output)),
            (training_library.LibraryError,
             lambda: training_library.scan_library(self.lazer, "lazer")),
        )
        for error_type, operation in operations:
            with self.subTest(error_type=error_type.__name__):
                with self.assertRaises(error_type):
                    operation()
        self.assertFalse((self.output / "metadata.parquet").exists())
        self.assertEqual(self.snapshot(self.lazer), before)

    def test_source_cannot_supply_executable_lazer_helper_implicitly(self):
        from desktop import lazer_reader as lr

        (self.lazer / "LazerReader.exe").write_bytes(b"untrusted source content")
        with patch.dict(os.environ, {"MAPPERATORINATOR_LAZER_READER_EXE": str(self.root / "missing.exe")}, clear=False):
            with self.assertRaises(lr.LazerReaderMissingError):
                lr.resolve_lazer_reader_exe()

    def test_exported_osz_from_lazer_folder_imports(self):
        summary = td.import_dataset([self.exports], self.output)
        self.assertEqual(summary.maps_added, 1)
        df = self.read_metadata()
        self.assertEqual(df.iloc[0]["BeatmapSetId"], 888)
        self.assertEqual(df.iloc[0]["BeatmapSetFolder"], "888 Artist - Exported")

    def test_non_finite_osu_and_api_measurements_are_rejected_or_omitted(self):
        folder = self.sources / "889 NonFinite"
        folder.mkdir(parents=True)
        (folder / "audio.mp3").write_bytes(b"audio")
        good = OSU_TEMPLATE.format(audio="audio.mp3", mode=0, version="Good",
                                   map_id=8891, set_id=889, objects=THREE_CIRCLES)
        bad_nan = good.replace("Version: Good", "Version: BadNaN").replace("CircleSize: 4", "CircleSize: nan")
        bad_bpm = good.replace("Version: Good", "Version: BadBPM").replace("500,400,4,2,0,60,1,0,4", "500,1e-308,4,2,0,60,1,0,4")
        (folder / "Good.osu").write_text(good, encoding="utf-8")
        (folder / "BadNaN.osu").write_text(bad_nan, encoding="utf-8")
        (folder / "BadBPM.osu").write_text(bad_bpm, encoding="utf-8")
        api = {8891: {"beatmap": {"id": 8891, "cs": float("nan"), "difficulty_rating": float("inf"), "version": "GoodAPI"},
                      "beatmapset": {"bpm": float("nan")}}}
        summary = td.import_dataset(folder, self.output, api_metadata=api)
        self.assertEqual(summary.maps_added, 1)
        self.assertEqual(len(summary.skipped), 2)
        df = self.read_metadata()
        row = df.iloc[0]
        self.assertEqual(row["Version"], "GoodAPI")
        self.assertEqual(row["Cs"], 4.0)
        self.assertTrue(pd.notna(row["DifficultyRating"]) and float(row["DifficultyRating"]) < 10.0)

    def test_api_patch_distinguishes_beatmapset_owner_and_guest_difficulty_mapper(self):
        gd_patch = td._api_metadata_patch({
            "beatmap": {"id": 1001, "user_id": 222},
            "beatmapset": {"user_id": 111},
        })
        self.assertEqual(gd_patch["BeatmapSetUserId"], 111)
        self.assertEqual(gd_patch["UserId"], 222)
        owner_only = td._api_metadata_patch({
            "beatmap": {"id": 1002},
            "beatmapset": {"user_id": 111},
        })
        self.assertEqual(owner_only["BeatmapSetUserId"], 111)
        self.assertEqual(owner_only["UserId"], 111)


class NativeLazerTests(ImportFixtureCase):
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
        self.audio_bytes = b"actual hash-store audio bytes"
        self.osu_bytes = OSU_TEMPLATE.format(audio='"Media\\\\song.mp3"', mode=0,
                                             version="Insane", map_id=9931, set_id=993,
                                             objects=THREE_CIRCLES).encode("utf-8")
        self.records = [{"id": "a" * 32, "online_id": 993, "delete_pending": False,
                         "files": [self.blob("Map.osu", self.osu_bytes),
                                   self.blob("media/song.mp3", self.audio_bytes)]}]

    def blob(self, name, content):
        digest = hashlib.sha256(content).hexdigest()
        path = self.lazer / "files" / digest[0] / digest[:2] / digest
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return {"name": name, "hash": digest}

    def write_database(self, *, files_property_name="Files"):
        from desktop import lazer_reader as lr

        manifest = self.root / "fixture-input.json"
        payload = {
            "schema": "manifest",
            "include_collections": False,
            "files_property_name": files_property_name,
            "sets": self.records,
        }
        manifest.write_text(json.dumps(payload), encoding="utf-8")
        db_path = self.lazer / "client.realm"
        db_path.unlink(missing_ok=True)
        process = lr.run_lazer_helper_cli(
            "write-fixture", "--database", str(db_path),
            "--input", str(manifest), timeout=60,
        )
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_real_realm_import_reconstructs_maps_and_nested_audio_read_only(self):
        self.write_database()
        before = self.snapshot(self.lazer)
        preview = td.preview_import(self.lazer)
        self.assertEqual((preview.mapsets, preview.beatmaps, preview.archives), (1, 1, 0))
        self.assertEqual(preview.skipped, ())
        events = []
        summary = td.import_dataset(self.lazer, self.output, progress=events.append)
        self.assertEqual((summary.maps_added, summary.total_mapsets), (1, 1))
        row = self.read_metadata().iloc[0]
        self.assertEqual((row["BeatmapSetId"], row["Id"]), (993, 9931))
        folder = self.output / "data" / row["BeatmapSetFolder"]
        self.assertEqual((folder / row["BeatmapFile"]).read_bytes(), self.osu_bytes)
        self.assertEqual((folder / row["AudioFile"]).read_bytes(), self.audio_bytes)
        self.assertEqual(self.snapshot(self.lazer), before)
        self.assertTrue(any(event.stage == "reading_lazer" for event in events))
        self.assertEqual(td.import_dataset(self.lazer, self.output).maps_added, 0)

    def test_nullable_online_id_imports_local_only_mapsets(self):
        local_audio = b"local-only audio bytes"
        local_osu = OSU_TEMPLATE.format(audio="local.mp3", mode=0,
                                        version="Hard", map_id=-1, set_id=-1,
                                        objects=THREE_CIRCLES).encode("utf-8")
        self.records.append({
            "id": "b" * 32,
            "online_id": None,
            "delete_pending": False,
            "files": [self.blob("Local.osu", local_osu), self.blob("local.mp3", local_audio)],
        })
        self.write_database()

        preview = td.preview_import(self.lazer)
        self.assertEqual((preview.mapsets, preview.beatmaps), (2, 2))
        summary = td.import_dataset(self.lazer, self.output)
        self.assertEqual((summary.maps_added, summary.total_mapsets), (2, 2))
        local = self.read_metadata().query("BeatmapFile == 'Local.osu'").iloc[0]
        self.assertEqual(local["BeatmapSetId"], td.DEFAULT_ID_START)
        self.assertTrue(str(local["BeatmapSetFolder"]).startswith("lazer b"))

    def test_missing_audio_mapping_is_reported_without_guessing(self):
        self.records[0]["files"] = self.records[0]["files"][:1]
        self.write_database()
        preview = td.preview_import(self.lazer)
        self.assertEqual(preview.beatmaps, 0)
        self.assertIn("audio mapping not found", preview.skipped[0].reason)
        self.assertFalse(self.output.exists())

    def test_hash_store_corruption_rejects_mapset(self):
        self.write_database()
        entry = self.records[0]["files"][1]
        digest = entry["hash"]
        (self.lazer / "files" / digest[0] / digest[:2] / digest).write_bytes(b"corrupt")
        summary = td.import_dataset(self.lazer, self.output)
        self.assertEqual(summary.maps_added, 0)
        self.assertIn("checksum mismatch", summary.skipped[0].reason)
        self.assertFalse(self.output.exists())

    def test_pending_deletion_is_not_imported(self):
        self.records[0]["delete_pending"] = True
        self.write_database()
        preview = td.preview_import(self.lazer)
        self.assertEqual((preview.mapsets, preview.beatmaps), (0, 0))

    def test_unknown_realm_schema_provides_export_fallback(self):
        self.write_database(files_property_name="UnsupportedFiles")
        before = self.snapshot(self.lazer)
        with self.assertRaisesRegex(td.LazerInstallError, "unsupported Realm schema"):
            td.import_dataset(self.lazer, self.output)
        self.assertEqual(self.snapshot(self.lazer), before)
        self.assertFalse(self.output.exists())

    def test_cancellation_terminates_native_reader_and_preserves_storage(self):
        from desktop import lazer_reader as lr

        self.write_database()
        before = self.snapshot(self.lazer)
        started = time.monotonic()
        processes = []
        real_popen = subprocess.Popen

        def launch(*_args, **_kwargs):
            process = real_popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            processes.append(process)
            return process

        with patch.object(lr.subprocess, "Popen", side_effect=launch):
            with self.assertRaises(td.ImportCancelled):
                td.import_dataset(self.lazer, self.output,
                                  cancel=lambda: time.monotonic() - started > 0.25)
        self.assertTrue(processes)
        self.assertTrue(all(process.poll() is not None for process in processes))
        self.assertLess(time.monotonic() - started, 10)
        self.assertEqual(self.snapshot(self.lazer), before)
        self.assertFalse(self.output.exists())

    def test_traversal_in_realm_filename_is_rejected(self):
        self.records[0]["files"][1]["name"] = "../escape.mp3"
        self.write_database()
        preview = td.preview_import(self.lazer)
        self.assertEqual(preview.beatmaps, 0)
        self.assertIn("traversal", preview.skipped[0].reason)
        self.assertFalse((self.sources / "escape.mp3").exists())


class ModulePurityTests(unittest.TestCase):
    def test_imports_are_lightweight_in_fresh_interpreter(self):
        root = Path(td.__file__).resolve().parent.parent
        source = ("import sys; import desktop.training_datasets; "
                  "banned = ['torch', 'hydra', 'PyQt6', 'PySide6', 'config', 'inference']; "
                  "loaded = [name for name in banned if name in sys.modules]; "
                  "assert not loaded, loaded")
        process = subprocess.run([sys.executable, "-c", source], cwd=root,
                                 capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)

    def test_reuses_make_mmrs_dataset_helpers(self):
        self.assertIs(td.parse_osu.__module__, "make_mmrs_dataset")
        self.assertIs(td.find_audio.__module__, "make_mmrs_dataset")
        self.assertIs(td.IdAllocator.__module__, "make_mmrs_dataset")
        self.assertEqual(td.VALID_STATUSES,
                         ("approved", "graveyard", "loved", "pending", "qualified",
                          "ranked", "wip"))


if __name__ == "__main__":
    unittest.main()
