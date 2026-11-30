"""Integration tests for the compiled offline LazerReader helper and snapshot lock."""

import hashlib
import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

import pandas as pd

from desktop import lazer_reader as lr
from desktop import training_datasets as td
from desktop import training_library as tl

THREE_CIRCLES = "256,192,1000,1,0\n256,192,1400,1,0\n256,192,1800,1,0"

OSU_TEMPLATE = """osu file format v14

[General]
AudioFilename: {audio}
Mode: {mode}

[Metadata]
Title: {title}
Artist: {artist}
Creator: {creator}
Version: {version}
BeatmapID: {map_id}
BeatmapSetID: {set_id}

[Difficulty]
HPDrainRate: 5
CircleSize: 4
OverallDifficulty: 8
ApproachRate: 9
SliderMultiplier: 1.4
SliderTickRate: 1

[TimingPoints]
500,400,4,2,0,60,1,0,4

[HitObjects]
{objects}
"""


def write_lazer_fixture(helper: Path, db_path: Path, fixture: dict) -> None:
    input_path = db_path.parent / f".fixture-{db_path.stem}.json"
    input_path.write_text(json.dumps(fixture), encoding="utf-8")
    try:
        proc = lr.run_lazer_helper_cli(
            "write-fixture", "--database", str(db_path), "--input", str(input_path),
            timeout=60,
        )
        if proc.returncode != 0:
            raise AssertionError(f"write-fixture failed ({proc.returncode}): {proc.stderr}")
    finally:
        input_path.unlink(missing_ok=True)


class LazerReaderIntegrationTests(unittest.TestCase):
    def setUp(self):
        try:
            self.helper = lr.resolve_lazer_reader_exe()
        except lr.LazerReaderMissingError as exc:
            self.skipTest(str(exc))
        self.temp = tempfile.TemporaryDirectory(prefix="lazer-reader-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.lazer = self.root / "lazer"
        self.lazer.mkdir()
        (self.lazer / "files").mkdir()
        self.output = self.root / "dataset"

    def snapshot_dir(self, directory: Path) -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in sorted(directory.rglob("*")) if p.is_file()}

    def store_blob(self, content: bytes) -> str:
        sha = hashlib.sha256(content).hexdigest()
        dest = self.lazer / "files" / sha[0] / sha[:2] / sha
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        return sha

    def make_osu(self, *, version="Insane", map_id=101, set_id=10, audio="audio.mp3") -> bytes:
        return OSU_TEMPLATE.format(
            audio=audio, mode=0, title="Song", artist="Artist", creator="Mapper",
            version=version, map_id=map_id, set_id=set_id, objects=THREE_CIRCLES,
        ).encode("utf-8")

    def test_active_writer_is_rejected_with_zero_mutation_and_no_sidecars(self):
        osu_bytes = self.make_osu()
        md5 = hashlib.md5(osu_bytes).hexdigest()
        sha = hashlib.sha256(osu_bytes).hexdigest()
        fixture = {
            "schema": "full",
            "sets": [{
                "id": "1" * 32, "online_id": 10, "delete_pending": False,
                "files": [{"name": "Song - Insane.osu", "hash": sha}],
                "beatmaps": [{
                    "id": "2" * 32, "online_id": 101, "version": "Insane",
                    "md5": md5, "sha256": sha, "mode": 0, "total_objects": 3,
                }],
            }],
        }
        db_path = self.lazer / "client.realm"
        write_lazer_fixture(self.helper, db_path, fixture)

        if os.name != "nt":
            self.skipTest("Windows FILE_SHARE_READ writer lock test requires Windows")

        ready = self.root / "writer.ready"
        release = self.root / "writer.release"
        writer = subprocess.Popen(
            lr.lazer_reader_argv(
                "hold-writer", "--database", str(db_path),
                "--ready", str(ready), "--release", str(release),
            ),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            deadline = time.monotonic() + 15
            while not ready.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(ready.exists(), "hold-writer did not become ready")

            with self.assertRaisesRegex(lr.LazerDatabaseLockedError, "close osu!lazer"):
                lr.read_lazer_catalog(self.lazer)
            with self.assertRaisesRegex(tl.LibraryError, "close osu!lazer"):
                tl.scan_library(self.lazer, "lazer")
            with self.assertRaisesRegex(td.LazerInstallError, "close osu!lazer"):
                td.import_dataset(self.lazer, self.output)
        finally:
            release.write_text("go", encoding="utf-8")
            writer.communicate(timeout=15)

        # Once closed, offline snapshot succeeds with zero bytes mutated and zero new sidecars.
        before = self.snapshot_dir(self.lazer)
        catalog = tl.scan_library(self.lazer, "lazer")
        self.assertEqual(len(catalog.maps), 1)
        self.assertEqual(self.snapshot_dir(self.lazer), before)

    def test_zero_blob_catalog_projects_metadata_exclusions_collections_and_alternates(self):
        # Deliberately leave files/ completely empty to prove browsing opens zero blobs.
        dup_md5 = "a" * 32
        sha1, sha2, sha3 = "1" * 64, "2" * 64, "3" * 64
        sha_hidden, sha_custom, sha_empty, sha_deleted = "4" * 64, "5" * 64, "6" * 64, "7" * 64
        fixture = {
            "schema": "full",
            "sets": [
                {
                    "id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", "online_id": 500, "delete_pending": False,
                    "files": [
                        {"name": "A.osu", "hash": sha1},
                        {"name": "Hidden.osu", "hash": sha_hidden},
                        {"name": "Custom.osu", "hash": sha_custom},
                        {"name": "Empty.osu", "hash": sha_empty},
                    ],
                    "beatmaps": [
                        {
                            "id": "11111111-1111-1111-1111-111111111111", "online_id": 5001,
                            "version": "Insane", "md5": dup_md5, "sha256": sha1,
                            "mode": 0, "bpm": 185.5, "length_ms": 92500.0,
                            "hp": 5.5, "cs": 4.2, "od": 8.0, "ar": 9.3,
                            "title": "Song A", "artist": "Artist A", "creator": "Mapper A",
                            "tags": "tech stream", "total_objects": -1,
                        },
                        {
                            "id": "11111111-1111-1111-1111-111111111112", "online_id": 5002,
                            "version": "Hidden", "md5": "b" * 32, "sha256": sha_hidden,
                            "mode": 0, "hidden": True, "total_objects": 100,
                        },
                        {
                            "id": "11111111-1111-1111-1111-111111111113", "online_id": 5003,
                            "version": "CustomRuleset", "md5": "c" * 32, "sha256": sha_custom,
                            "mode": 9, "total_objects": 100,
                        },
                        {
                            "id": "11111111-1111-1111-1111-111111111114", "online_id": 5004,
                            "version": "Empty", "md5": "d" * 32, "sha256": sha_empty,
                            "mode": 0, "total_objects": 0,
                        },
                    ],
                },
                {
                    "id": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", "online_id": 501, "delete_pending": False,
                    "files": [
                        {"name": "DupCopy.osu", "hash": sha2},
                        {"name": "CatchDiff.osu", "hash": sha3},
                    ],
                    "beatmaps": [
                        {
                            "id": "22222222-2222-2222-2222-222222222221", "online_id": 5001,
                            "version": "Insane Copy", "md5": dup_md5, "sha256": sha2,
                            "mode": 0, "total_objects": 417,
                        },
                        {
                            "id": "22222222-2222-2222-2222-222222222222", "online_id": 5005,
                            "version": "Rain", "md5": "e" * 32, "sha256": sha3,
                            "mode": 2, "ruleset_short_name": "catch", "total_objects": 250,
                        },
                    ],
                },
                {
                    "id": "cccccccc-cccc-cccc-cccc-cccccccccccc", "online_id": 502, "delete_pending": True,
                    "files": [{"name": "Deleted.osu", "hash": sha_deleted}],
                    "beatmaps": [{
                        "id": "33333333-3333-3333-3333-333333333333", "online_id": 5006,
                        "version": "Deleted", "md5": "f" * 32, "sha256": sha_deleted,
                        "mode": 0, "total_objects": 100,
                    }],
                },
            ],
            "collections": [{
                "id": "dddddddd-dddd-dddd-dddd-dddddddddddd",
                "name": "Favs",
                "hashes": [dup_md5, "0" * 32],
            }],
        }
        write_lazer_fixture(self.helper, self.lazer / "client.realm", fixture)
        before = self.snapshot_dir(self.lazer)

        catalog = tl.scan_library(self.lazer, "lazer")
        self.assertEqual(self.snapshot_dir(self.lazer), before)
        self.assertEqual(len(catalog.maps), 2)
        by_md5 = {m.md5: m for m in catalog.maps}
        primary = by_md5[dup_md5]
        self.assertEqual(primary.set_guid, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        self.assertEqual(primary.file, "A.osu")
        self.assertIsNone(primary.total_objects)
        self.assertAlmostEqual(primary.hit_length, 92.5, places=3)
        self.assertEqual(primary.bpm, 185.5)
        self.assertEqual(len(primary.alternate_provenance), 1)
        self.assertEqual(primary.alternate_provenance[0].set_guid, "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
        self.assertEqual(by_md5["e" * 32].mode_name, "fruits")
        self.assertEqual(by_md5["e" * 32].total_objects, 250)
        self.assertEqual(len(catalog.collections), 1)
        self.assertEqual(len(catalog.collections[0].maps), 1)
        self.assertEqual(catalog.collections[0].missing_hashes, ("0" * 32,))
        skip_reasons = [s.reason for s in catalog.skipped]
        self.assertIn("hidden difficulty", skip_reasons)
        self.assertIn("unsupported or custom ruleset", skip_reasons)
        self.assertIn("no hit objects", skip_reasons)

    def test_indexed_selected_import_uses_alternate_provenance_and_ignores_unselected_blobs(self):
        selected_osu = self.make_osu(version="Selected", map_id=701, set_id=70, audio="sel.mp3")
        unselected_osu = self.make_osu(version="Unselected", map_id=702, set_id=70, audio="unsel.mp3")
        sel_md5 = hashlib.md5(selected_osu).hexdigest()
        unsel_md5 = hashlib.md5(unselected_osu).hexdigest()
        # Primary copy's blob is missing from files/; alternate copy has valid .osu + audio.
        missing_sha = "9" * 64
        good_sha = self.store_blob(selected_osu)
        audio_sha = self.store_blob(b"selected audio bytes")
        unsel_sha = hashlib.sha256(unselected_osu).hexdigest()  # intentionally NOT stored in files/

        fixture = {
            "schema": "full",
            "sets": [
                {
                    "id": "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", "online_id": 70, "delete_pending": False,
                    "files": [
                        {"name": "Primary.osu", "hash": missing_sha},
                        {"name": "Unselected.osu", "hash": unsel_sha},
                    ],
                    "beatmaps": [
                        {"id": "11111111-1111-1111-1111-111111111111", "online_id": 701,
                         "version": "Selected", "md5": sel_md5, "sha256": missing_sha, "mode": 0, "total_objects": 3},
                        {"id": "11111111-1111-1111-1111-111111111112", "online_id": 702,
                         "version": "Unselected", "md5": unsel_md5, "sha256": unsel_sha, "mode": 0, "total_objects": 3},
                    ],
                },
                {
                    "id": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", "online_id": 70, "delete_pending": False,
                    "files": [
                        {"name": "Fallback.osu", "hash": good_sha},
                        {"name": "sel.mp3", "hash": audio_sha},
                    ],
                    "beatmaps": [
                        {"id": "22222222-2222-2222-2222-222222222221", "online_id": 701,
                         "version": "Selected", "md5": sel_md5, "sha256": good_sha, "mode": 0, "total_objects": 3},
                    ],
                },
            ],
        }
        write_lazer_fixture(self.helper, self.lazer / "client.realm", fixture)
        before = self.snapshot_dir(self.lazer)

        summary = td.import_dataset(self.lazer, self.output, selected_checksums=[sel_md5])
        self.assertEqual(summary.maps_added, 1)
        self.assertEqual(summary.skipped, ())
        df = pd.read_parquet(self.output / "metadata.parquet")
        self.assertEqual(list(df["Id"]), [701])
        self.assertEqual(list(df["Checksum"]), [sel_md5])
        self.assertEqual(self.snapshot_dir(self.lazer), before)


if __name__ == "__main__":
    unittest.main()
