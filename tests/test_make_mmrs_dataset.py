"""Regression tests for appending with the offline MMRS converter."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import make_mmrs_dataset as mmrs


class AppendTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.output = self.root / "dataset"
        self.folder = self.source / "Song"
        self.folder.mkdir(parents=True)
        (self.folder / "audio.mp3").write_bytes(b"audio")
        self.write_map(self.folder, "Easy", 123, 456)

    def write_map(self, folder, version, set_id, map_id):
        (folder / f"{version}.osu").write_text(
            "osu file format v14\n[General]\nAudioFilename: audio.mp3\n"
            f"[Metadata]\nVersion: {version}\nBeatmapSetID: {set_id}\nBeatmapID: {map_id}\n"
            "[HitObjects]\n256,192,1000,1,0\n", encoding="utf-8")

    def run_converter(self):
        argv = ["make_mmrs_dataset.py", "-i", str(self.source), "-o", str(self.output)]
        with patch.object(sys, "argv", argv), patch.object(mmrs, "rosu", None), \
                patch.object(mmrs, "mutagen", None), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            mmrs.main()

    def read_metadata(self):
        return pd.read_parquet(self.output / "metadata.parquet")

    def test_append_columns_preserves_set_ids_and_reserves_existing_ids(self):
        self.run_converter()
        # The existing folder owns set 123 even when a new difficulty has another ID.
        self.write_map(self.folder, "Hard", 999, 457)
        other = self.source / "Other"
        other.mkdir()
        (other / "audio.mp3").write_bytes(b"other audio")
        self.write_map(other, "New", 123, 456)
        self.run_converter()
        metadata = self.read_metadata()
        self.assertEqual(len(metadata), 3)
        self.assertEqual(set(metadata.query("BeatmapSetFolder == 'Song'")["BeatmapSetId"]), {123})
        self.assertEqual(set(metadata["Id"]), {456, 457, 90_000_000})
        self.assertEqual(metadata.query("BeatmapSetFolder == 'Other'").iloc[0]["BeatmapSetId"],
                         90_000_000)
        self.run_converter()
        pd.testing.assert_frame_equal(self.read_metadata(), metadata)

    def test_append_dataset2_defaults_top_tags(self):
        self.run_converter()
        metadata = self.read_metadata()
        metadata["TopTagIds"] = [[1, 2]]
        metadata["TopTagCounts"] = [[8, 4]]
        metadata.to_parquet(self.output / "metadata.parquet", index=False)
        self.write_map(self.folder, "Hard", 123, 457)
        self.run_converter()
        metadata = self.read_metadata()
        old, new = metadata.query("Id == 456").iloc[0], metadata.query("Id == 457").iloc[0]
        self.assertEqual(list(old["TopTagIds"]), [1, 2])
        self.assertEqual(list(old["TopTagCounts"]), [8, 4])
        self.assertEqual(list(new["TopTagIds"]), [])
        self.assertEqual(list(new["TopTagCounts"]), [])

    def test_append_legacy_multiindex_preserves_old_and_new_ids_as_columns(self):
        for map_level in ("BeatmapId", "Id"):
            with self.subTest(map_level=map_level):
                self.run_converter()
                metadata = self.read_metadata().set_index(["BeatmapSetId", "Id"])
                metadata.index.names = ["BeatmapSetId", map_level]
                metadata.to_parquet(self.output / "metadata.parquet")
                self.write_map(self.folder, "Hard", 999, 457)
                self.run_converter()
                metadata = self.read_metadata()
                self.assertEqual(set(metadata["BeatmapSetId"]), {123})
                self.assertEqual(set(metadata["Id"]), {456, 457})
                self.assertFalse(metadata[["BeatmapSetId", "Id"]].isna().any().any())
                self.assertEqual(metadata.index.nlevels, 1)
                (self.folder / "Hard.osu").unlink()
                (self.output / "metadata.parquet").unlink()

    def test_unrelated_same_named_folders_are_disambiguated_without_overwriting(self):
        first = self.source / "group_a" / "Duplicate"
        second = self.source / "group_b" / "Duplicate"
        first.mkdir(parents=True)
        second.mkdir(parents=True)
        (first / "audio.mp3").write_bytes(b"track one bytes")
        (second / "audio.mp3").write_bytes(b"track two bytes")
        self.write_map(first, "Diff", 201, 2001)
        self.write_map(second, "Diff", 202, 2002)
        self.run_converter()
        metadata = self.read_metadata()
        row1 = metadata.query("Id == 2001").iloc[0]
        row2 = metadata.query("Id == 2002").iloc[0]
        self.assertNotEqual(row1["BeatmapSetFolder"], row2["BeatmapSetFolder"])
        self.assertEqual((self.output / "data" / row1["BeatmapSetFolder"] / "audio.mp3").read_bytes(), b"track one bytes")
        self.assertEqual((self.output / "data" / row2["BeatmapSetFolder"] / "audio.mp3").read_bytes(), b"track two bytes")


if __name__ == "__main__":
    unittest.main()
