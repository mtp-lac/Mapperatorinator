"""Focused tests for the read-only Stable library catalog and collections module."""

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from desktop import training_library as tl


THREE_CIRCLES = "256,192,1000,1,0\n256,192,1400,1,0\n256,192,1800,1,0"
HOLD_NOTE = "300,192,1000,128,0,2000:1:0:0:0"

OSU_TEMPLATE = """osu file format v14

[General]
AudioFilename: {audio}
Mode: {mode}
PreviewTime: {preview}

[Metadata]
Title: {title}
TitleUnicode: {title_unicode}
Artist: {artist}
ArtistUnicode: {artist_unicode}
Creator: {creator}
Version: {version}
Source: {source}
Tags: {tags}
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


# --------------------------------------------------------------- collection.db
def _uleb128(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _db_string(text: str) -> bytes:
    data = text.encode("utf-8")
    return b"\x0b" + _uleb128(len(data)) + data  # osu! strings start with the 0x0b marker


def _db_int(value: int) -> bytes:
    return struct.pack("<i", value)


def build_collection_db(collections) -> bytes:
    """Encode collections as an osu! collection.db (the format slider parses)."""
    parts = [_db_int(20150203), _db_int(len(collections))]
    for name, hashes in collections:
        parts.append(_db_string(name))
        parts.append(_db_int(len(hashes)))
        parts.extend(_db_string(hash_) for hash_ in hashes)
    return b"".join(parts)


class LibraryFixtureCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="library-catalog 日本語 '")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.songs = self.root / "Songs"
        self.set_a = self.write_mapset(
            self.songs / "111 Artist - Song A", set_id=111, first_map_id=1111,
            diffs=("Insane", "Extreme"), title="Song A", title_unicode="楽曲A",
            artist="Artist", artist_unicode="アーティスト", creator="Mapper",
            source="Anime", tags="tag1 tag2")
        self.set_b = self.write_mapset(
            self.songs / "222 Other - Song B", set_id=222, first_map_id=2222,
            diffs=("Mania 4K",), mode=3, title="Song B", title_unicode="楽曲B",
            artist="Other", artist_unicode="その他", creator="Another",
            source="Source B", tags="mania keyset", objects=HOLD_NOTE)
        self.broken = self.write_mapset(
            self.songs / "333 Broken - Set", set_id=333, first_map_id=3333,
            diffs=("Empty",), objects="")

    def write_mapset(self, folder: Path, *, set_id, first_map_id, diffs=("Insane",),
                     mode=0, title="Song", title_unicode="楽曲", artist="Artist",
                     artist_unicode="アーティスト", creator="Mapper", source="",
                     tags="", objects=THREE_CIRCLES,
                     audio_name="audio.mp3", audio_bytes=b"audio placeholder") -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / audio_name).write_bytes(audio_bytes)
        for index, version in enumerate(diffs):
            text = OSU_TEMPLATE.format(
                audio=audio_name, mode=mode, preview=500, title=title,
                title_unicode=title_unicode, artist=artist,
                artist_unicode=artist_unicode, creator=creator, version=version,
                source=source, tags=tags, map_id=first_map_id + index,
                set_id=set_id, objects=objects)
            (folder / f"Song - {version}.osu").write_text(text, encoding="utf-8")
        return folder

    def scan(self):
        return tl.scan_stable_library(self.songs)

    def write_collection_db(self, maps) -> Path:
        """Write a collection.db referencing every scanned map plus one bogus hash."""
        bogus = "deadbeef" * 4
        by_version = {m.version: m.md5 for m in maps}
        (self.root / "collection.db").write_bytes(build_collection_db([
            ("Favourites", [by_version["Insane"], by_version["Extreme"], bogus]),
            ("Mania", [by_version["Mania 4K"]]),
            ("Empty", []),
        ]))
        return self.root / "collection.db"

    def snapshot(self):
        state = {}
        for file in sorted(self.root.rglob("*")):
            if file.is_file():
                stat_result = file.stat()
                state[file] = (file.read_bytes(), stat_result.st_mtime_ns)
        return state


class ScanTests(LibraryFixtureCase):
    def test_scan_finds_difficulties_and_fields(self):
        maps = self.scan()
        self.assertEqual(len(maps), 3)
        insane = next(m for m in maps if m.version == "Insane")
        self.assertEqual(insane.set_id, 111)
        self.assertEqual(insane.map_id, 1111)
        self.assertEqual(insane.title, "Song A")
        self.assertEqual(insane.title_unicode, "楽曲A")
        self.assertEqual(insane.artist, "Artist")
        self.assertEqual(insane.artist_unicode, "アーティスト")
        self.assertEqual(insane.creator, "Mapper")
        self.assertEqual(insane.source, "Anime")
        self.assertEqual(insane.tags, ("tag1", "tag2"))
        self.assertEqual(insane.mode, 0)
        self.assertEqual(insane.mode_name, "osu")
        self.assertEqual(insane.audio, "audio.mp3")
        self.assertEqual(insane.bpm, 150.0)
        self.assertEqual((insane.hp, insane.cs, insane.od, insane.ar), (5.0, 4.0, 8.0, 9.0))
        self.assertEqual((insane.circles, insane.sliders, insane.spinners), (3, 0, 0))
        self.assertEqual(insane.objects, 3)
        self.assertEqual(insane.first_object_ms, 1000)
        self.assertEqual(insane.last_object_ms, 1800)
        self.assertEqual(insane.hit_length, 1)
        self.assertEqual(insane.preview_time, 500)
        self.assertEqual(Path(insane.path).name, "Song - Insane.osu")
        self.assertEqual(Path(insane.folder).name, "111 Artist - Song A")
        self.assertEqual(insane.path, str((self.set_a / "Song - Insane.osu").resolve()))

    def test_scan_keeps_source_provenance_separate_from_metadata(self):
        maps = self.scan()
        self.assertTrue(all(item.source_type == "stable" for item in maps))
        self.assertTrue(all(item.source_root == str(self.songs) for item in maps))
        for source_type in ("stable", "map_folder"):
            with self.subTest(source_type=source_type):
                catalog = tl.scan_library(self.songs, source_type)
                self.assertEqual(catalog.source_type, source_type)
                self.assertEqual(catalog.source_root, str(self.songs))
                self.assertTrue(all(item.source_type == source_type for item in catalog.maps))
                self.assertTrue(all(item.source_root == str(self.songs) for item in catalog.maps))
                self.assertEqual(catalog.maps[0].source, "Anime")

    def test_scan_md5_is_md5_of_raw_bytes(self):
        maps = self.scan()
        insane = next(m for m in maps if m.version == "Insane")
        expected = hashlib.md5((self.set_a / "Song - Insane.osu").read_bytes()).hexdigest()
        self.assertEqual(insane.md5, expected)
        self.assertEqual(tl.beatmap_md5(self.set_a / "Song - Insane.osu"), expected)

    def test_scan_covers_mania_hold_notes_and_mode_name(self):
        maps = self.scan()
        mania = next(m for m in maps if m.version == "Mania 4K")
        self.assertEqual(mania.mode, 3)
        self.assertEqual(mania.mode_name, "mania")
        self.assertEqual((mania.circles, mania.sliders, mania.spinners), (0, 1, 0))
        self.assertEqual(mania.last_object_ms, 2000)

    def test_scan_skips_objectless_maps_and_reports_reason(self):
        skipped = []
        maps = tl.scan_stable_library(self.songs, skipped=skipped)
        self.assertEqual(len(maps), 3)
        self.assertEqual(len(skipped), 1)
        self.assertEqual(Path(skipped[0].path).name, "Song - Empty.osu")
        self.assertIn("no hit objects", skipped[0].reason)

    def test_scan_skips_non_finite_difficulty_and_overflowing_bpm(self):
        folder = self.songs / "444 NonFinite - Set"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "audio.mp3").write_bytes(b"audio")
        bad_nan = OSU_TEMPLATE.format(
            audio="audio.mp3", mode=0, preview=500, title="BadNaN", title_unicode="",
            artist="Artist", artist_unicode="", creator="Mapper", version="NaN",
            source="", tags="", map_id=4441, set_id=444, objects=THREE_CIRCLES,
        ).replace("CircleSize: 4", "CircleSize: nan")
        bad_bpm = OSU_TEMPLATE.format(
            audio="audio.mp3", mode=0, preview=500, title="BadBPM", title_unicode="",
            artist="Artist", artist_unicode="", creator="Mapper", version="OverflowBPM",
            source="", tags="", map_id=4442, set_id=444, objects=THREE_CIRCLES,
        ).replace("500,400,4,2,0,60,1,0,4", "500,1e-308,4,2,0,60,1,0,4")
        (folder / "BadNaN.osu").write_text(bad_nan, encoding="utf-8")
        (folder / "BadBPM.osu").write_text(bad_bpm, encoding="utf-8")

        skipped = []
        maps = tl.scan_stable_library(self.songs, skipped=skipped)
        self.assertEqual(len(maps), 3)
        skipped_names = {Path(s.path).name for s in skipped}
        self.assertIn("BadNaN.osu", skipped_names)
        self.assertIn("BadBPM.osu", skipped_names)

    def test_scan_without_skipped_list_still_succeeds(self):
        self.assertEqual(len(tl.scan_stable_library(self.songs)), 3)

    def test_scan_empty_root_returns_empty(self):
        empty = self.root / "nothing"
        empty.mkdir()
        self.assertEqual(tl.scan_stable_library(empty), [])

    def test_scan_missing_root_raises(self):
        with self.assertRaises(tl.LibraryError):
            tl.scan_stable_library(self.root / "missing")

    def test_scan_cancelled(self):
        with self.assertRaises(tl.ScanCancelled):
            tl.scan_stable_library(self.songs, cancel=lambda: True)

    def test_mapset_root_also_scans(self):
        maps = tl.scan_stable_library(self.set_a)
        self.assertEqual({m.version for m in maps}, {"Insane", "Extreme"})

    def test_scan_search_and_collections_are_read_only(self):
        maps = self.scan()
        db_path = self.write_collection_db(maps)
        before = self.snapshot()
        collections = tl.load_stable_collections(db_path, maps)
        tl.select_collection(collections, "Mania")
        tl.search_maps(maps, "Song", filters={"mode": [0, 3], "limit": 2})
        [collection.to_dict() for collection in collections]
        [m.to_dict() for m in maps]
        self.assertEqual(self.snapshot(), before)


class SearchTests(LibraryFixtureCase):
    def setUp(self):
        super().setUp()
        self.maps = self.scan()

    def test_query_tokens_match_metadata_fields(self):
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, "mapper")}, {1111, 1112})
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, "extreme")}, {1112})
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, "keyset")}, {2222})
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, "anime")}, {1111, 1112})
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, "other")}, {2222})

    def test_query_matches_unicode_fields(self):
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, "楽曲")}, {1111, 1112, 2222})
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, "その他")}, {2222})

    def test_query_matches_mode_name_and_md5_prefix(self):
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, "mania")}, {2222})
        insane = next(m for m in self.maps if m.version == "Insane")
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, insane.md5[:8])}, {1111})

    def test_query_online_ids_match_exactly(self):
        # A token that equals an online id matches it exactly; substring-only
        # candidates (folder names containing the digits) must not leak in.
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, "2222")}, {2222})
        self.assertEqual(tl.search_maps(self.maps, "88888"), [])

    def test_quoted_phrase(self):
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, '"Song A"')}, {1111, 1112})
        self.assertEqual(tl.search_maps(self.maps, '"A Song"'), [])

    def test_tokens_are_anded(self):
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, "mapper extreme")}, {1112})
        self.assertEqual(tl.search_maps(self.maps, "mapper keyset"), [])

    def test_filters(self):
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, filters={"mode": 0})},
                         {1111, 1112})
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, filters={"mode": "mania"})},
                         {2222})
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, filters={"mode": ["osu", 3]})},
                         {1111, 1112, 2222})
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, filters={"creator": "mapper"})},
                         {1111, 1112})
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, filters={"artist": "other"})},
                         {2222})
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, filters={"set_id": [111, 999]})},
                         {1111, 1112})
        insane = next(m for m in self.maps if m.version == "Insane")
        self.assertEqual([m.map_id for m in tl.search_maps(self.maps, filters={"md5": insane.md5})],
                         [1111])
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, filters={"min_bpm": 160})}, set())
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, filters={"max_bpm": 150})},
                         {1111, 1112, 2222})
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, filters={"min_objects": 2})},
                         {1111, 1112})
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, filters={"max_objects": 2})},
                         {2222})
        self.assertEqual([m.map_id for m in tl.search_maps(self.maps, filters={"limit": 2})],
                         [1112, 1111])  # scan order: Extreme sorts before Insane

    def test_query_and_filters_combined(self):
        self.assertEqual({m.map_id for m in tl.search_maps(self.maps, "song", filters={"mode": 0})},
                         {1111, 1112})
        self.assertEqual(tl.search_maps(self.maps, "song", filters={"mode": 0, "creator": "another"}),
                         [])

    def test_no_query_and_no_filters_returns_all_in_scan_order(self):
        self.assertEqual([m.map_id for m in tl.search_maps(self.maps)], [1112, 1111, 2222])
        self.assertEqual([m.map_id for m in tl.search_maps(self.maps, "")], [1112, 1111, 2222])

    def test_accepts_plain_dicts(self):
        dicts = [m.to_dict() for m in self.maps]
        self.assertEqual([m["map_id"] for m in tl.search_maps(dicts, "mapper", filters={"mode": 0})],
                         [1112, 1111])
        self.assertEqual(len(tl.search_maps(dicts, filters={"limit": 1})), 1)

    def test_empty_catalog(self):
        self.assertEqual(tl.search_maps([], "anything"), [])

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            tl.search_maps(self.maps, filters={"star": 5})
        with self.assertRaises(ValueError):
            tl.search_maps(self.maps, filters={"mode": 9})
        with self.assertRaises(ValueError):
            tl.search_maps(self.maps, filters={"mode": []})
        with self.assertRaises(ValueError):
            tl.search_maps(self.maps, filters={"set_id": "abc"})
        with self.assertRaises(ValueError):
            tl.search_maps(self.maps, filters={"md5": ""})
        with self.assertRaises(ValueError):
            tl.search_maps(self.maps, filters={"creator": "  "})
        with self.assertRaises(ValueError):
            tl.search_maps(self.maps, filters={"limit": 0})
        with self.assertRaises(ValueError):
            tl.search_maps(self.maps, filters={"limit": True})
        with self.assertRaises(ValueError):
            tl.search_maps(self.maps, query=5)

    def test_local_beatmap_dict_round_trip(self):
        for map_ in self.maps:
            self.assertEqual(tl.LocalBeatmap.from_dict(map_.to_dict()), map_)
        rebuilt = tl.LocalBeatmap.from_dict({"version": "Custom", "tags": ["a", "b"], "mode": 2})
        self.assertEqual(rebuilt.version, "Custom")
        self.assertEqual(rebuilt.tags, ("a", "b"))
        self.assertEqual(rebuilt.mode, 2)
        self.assertEqual(rebuilt.mode_name, "fruits")
        self.assertEqual(rebuilt.ar, rebuilt.od)  # ApproachRate falls back to OD
        with self.assertRaises(ValueError):
            tl.LocalBeatmap.from_dict("not a dict")


class CatalogContractTests(unittest.TestCase):
    def test_nullable_measurements_and_stored_total_survive_dictionary_round_trip(self):
        record = tl.LocalBeatmap.from_dict({
            "bpm": None, "hp": None, "cs": None, "od": None, "ar": None,
            "circles": None, "sliders": None, "spinners": None,
            "first_object_ms": None, "last_object_ms": None,
            "hit_length": 92.375, "preview_time": None, "total_objects": 417,
        })
        for name in ("bpm", "hp", "cs", "od", "ar", "circles", "sliders", "spinners",
                     "first_object_ms", "last_object_ms", "preview_time"):
            with self.subTest(field=name):
                self.assertIsNone(getattr(record, name))
        self.assertEqual(record.hit_length, 92.375)
        self.assertEqual(record.objects, 417)
        self.assertEqual(record.total_objects, 417)
        decoded = json.loads(json.dumps(record.to_dict(), allow_nan=False))
        self.assertEqual(tl.LocalBeatmap.from_dict(decoded), record)

    def test_realm_provenance_round_trips_separately_from_song_source(self):
        data = {
            "source_type": "lazer", "source_root": "D:/osu", "source": "Anime",
            "set_guid": "AAAAAAAA-AAAA-AAAA-AAAA-AAAAAAAAAAAA",
            "beatmap_guid": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
            "sha256": "c" * 64, "md5": " DDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD ",
            "folder": "D:/osu", "path": "D:/osu/files/c/cc/" + "c" * 64,
            "file": "logical [Insane].osu",
            "alternate_provenance": [{
                "source_type": "lazer", "source_root": "D:/osu",
                "set_guid": "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee",
                "beatmap_guid": "ffffffff-ffff-ffff-ffff-ffffffffffff",
                "sha256": "1" * 64, "folder": "D:/osu",
                "path": "D:/osu/files/1/11/" + "1" * 64, "file": "alternate.osu",
            }],
        }
        record = tl.LocalBeatmap.from_dict(data)
        self.assertEqual(record.source_type, "lazer")
        self.assertEqual(record.source_root, "D:/osu")
        self.assertEqual(record.source, "Anime")
        self.assertEqual(record.set_guid, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        self.assertEqual(record.sha256, "c" * 64)
        self.assertEqual(record.md5, "d" * 32)
        self.assertEqual(record.file, "logical [Insane].osu")
        self.assertTrue(record.path.endswith("c" * 64))
        self.assertEqual(record.alternate_provenance[0].file, "alternate.osu")
        self.assertEqual(record.alternate_provenance[0].sha256, "1" * 64)
        decoded = json.loads(json.dumps(record.to_dict(), allow_nan=False))
        self.assertEqual(tl.LocalBeatmap.from_dict(decoded), record)
        catalog = tl.LibraryCatalog((record,), (), (), source_type="lazer", source_root="D:/osu")
        self.assertEqual(catalog.source_root, record.source_root)

    def test_mapset_identity_uses_guid_and_root_instead_of_descriptive_metadata(self):
        base = {"source_type": "lazer", "source_root": "D:/osu", "folder": "D:/osu",
                "set_guid": "AAAAAAAA-AAAA-AAAA-AAAA-AAAAAAAAAAAA", "set_id": -1}
        changed = {**base, "set_guid": "a" * 32, "title": "Other title",
                   "artist": "Other artist", "creator": "Guest mapper", "set_id": 99}
        self.assertEqual(tl.mapset_identity(base), tl.mapset_identity(changed))
        self.assertEqual(tl.mapset_identity(tl.LocalBeatmap.from_dict(base)),
                         tl.mapset_identity(base))
        self.assertNotEqual(tl.mapset_identity(base),
                            tl.mapset_identity({**base, "set_guid": "b" * 32}))
        self.assertNotEqual(tl.mapset_identity(base),
                            tl.mapset_identity({**base, "source_root": "E:/osu"}))
        stable = {"folder": "C:/Songs/Local set", "set_id": -1, "title": "Song"}
        self.assertEqual(tl.mapset_identity(stable),
                         tl.mapset_identity({**stable, "title": "Guest diff", "creator": "Guest"}))
        self.assertNotEqual(tl.mapset_identity(stable),
                            tl.mapset_identity({**stable, "folder": "C:/Songs/Other set"}))
        self.assertNotEqual(tl.mapset_identity({"path": "one.osu"}),
                            tl.mapset_identity({"path": "two.osu"}))

    def test_mapset_identity_falls_back_per_map_without_a_valid_group_identity(self):
        first = {
            "source_type": "lazer", "source_root": "D:/osu", "folder": "D:/osu",
            "set_id": 42, "beatmap_guid": "one.osu-guid",
            "path": "D:/osu/files/aa/aa1",
        }
        second = {
            **first, "beatmap_guid": "two.osu-guid", "path": "D:/osu/files/bb/bb2",
        }
        self.assertNotEqual(tl.mapset_identity(first), tl.mapset_identity(second))

        malformed_first = {**first, "set_guid": "not-a-valid-realm-guid"}
        malformed_second = {**second, "set_guid": "not-a-valid-realm-guid"}
        self.assertNotEqual(tl.mapset_identity(malformed_first),
                            tl.mapset_identity(malformed_second))

        stable_first = {"source_type": "stable", "source_root": "C:/Songs", "set_id": 42,
                        "path": "C:/Songs/a.osu"}
        stable_second = {**stable_first, "path": "C:/Songs/b.osu"}
        self.assertNotEqual(tl.mapset_identity(stable_first),
                            tl.mapset_identity(stable_second))

    def test_missing_realm_measurements_stay_unknown(self):
        record = tl.LocalBeatmap.from_dict({"source_type": "lazer"})
        for name in ("mode", "bpm", "hp", "cs", "od", "ar", "circles", "sliders",
                     "spinners", "first_object_ms", "last_object_ms", "hit_length",
                     "preview_time", "total_objects", "objects"):
            with self.subTest(field=name):
                self.assertIsNone(getattr(record, name))
        self.assertEqual(record.mode_name, "unknown")
        self.assertEqual(tl.search_maps([record], filters={"min_bpm": 0}), [])
        self.assertEqual(tl.search_maps([record], filters={"max_objects": 100}), [])

    def test_numeric_search_uses_stored_totals_without_a_breakdown(self):
        record = {"total_objects": 417, "bpm": 193.5}
        for item in (record, tl.LocalBeatmap.from_dict(record)):
            with self.subTest(item=type(item).__name__):
                self.assertEqual(tl.search_maps([item], filters={"min_objects": 400}), [item])
                self.assertEqual(tl.search_maps([item], filters={"max_objects": 400}), [])
                self.assertEqual(tl.search_maps([item], filters={"min_bpm": 193}), [item])
                self.assertEqual(tl.search_maps([item], filters={"max_bpm": 193}), [])
        self.assertEqual(tl.beatmap_object_count({"circles": 3, "sliders": 2, "spinners": 1}), 6)
        self.assertEqual(tl.beatmap_object_count({**record, "circles": 3, "sliders": 2,
                                                 "spinners": 1}), 417)

    def test_explicit_unknown_total_is_not_replaced_by_a_breakdown(self):
        for total in (None, -1):
            with self.subTest(total=total):
                self.assertIsNone(tl.beatmap_object_count(
                    {"total_objects": total, "circles": 1, "sliders": 2, "spinners": 3}))
        stored = tl.LocalBeatmap.from_dict({"source_type": "lazer", "total_objects": None,
                                            "circles": 1, "sliders": 2, "spinners": 3})
        self.assertIsNone(stored.total_objects)
        self.assertIsNone(stored.objects)
        # A genuinely absent total still falls back to a complete breakdown.
        self.assertEqual(tl.LocalBeatmap.from_dict(
            {"circles": 1, "sliders": 2, "spinners": 3}).total_objects, 6)

    def test_unknown_numeric_values_never_match_comparisons(self):
        unknowns = ({}, {"circles": 2}, {"circles": 1, "sliders": None, "spinners": 0},
                    {"total_objects": None, "circles": 1, "sliders": 2, "spinners": 3},
                    *({"bpm": value, "total_objects": value}
                      for value in (None, -1, "bad", float("nan"), float("inf"),
                                    float("-inf"), True)))
        for record in unknowns:
            for key, bound in (("min_bpm", 0), ("max_bpm", 999),
                               ("min_objects", 0), ("max_objects", 999)):
                with self.subTest(record=record, filter=key):
                    self.assertEqual(tl.search_maps([record], filters={key: bound}), [])
        empty = {"bpm": 0, "total_objects": 0}
        self.assertEqual(tl.search_maps([empty], filters={"max_objects": 0}), [empty])
        self.assertEqual(tl.search_maps([empty], filters={"max_bpm": 0}), [empty])
        for value in (float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                tl.search_maps([], filters={"min_bpm": value})


class LocalBeatmapConstructionTests(unittest.TestCase):
    def setUp(self):
        self.fields = {
            "path": "C:/Songs/Set/map.osu", "folder": "C:/Songs/Set", "file": "map.osu",
            "md5": "a" * 32, "set_id": 42, "map_id": 420,
            "title": "Song", "title_unicode": "", "artist": "Artist", "artist_unicode": "",
            "creator": "Mapper", "version": "Insane", "source": "", "tags": (),
            "mode": 0, "mode_name": "osu", "audio": "audio.mp3", "bpm": 180.0,
            "hp": 5.0, "cs": 4.0, "od": 8.0, "ar": 9.0,
            "circles": 3, "sliders": 2, "spinners": 1,
            "first_object_ms": 1000, "last_object_ms": 6000, "hit_length": 5.0,
            "preview_time": -1,
        }

    def test_omitted_total_is_derived_for_direct_construction(self):
        record = tl.LocalBeatmap(**self.fields)

        self.assertEqual(record.total_objects, 6)
        self.assertEqual(record.objects, 6)
        self.assertEqual(tl.beatmap_object_count(record), 6)
        self.assertEqual(tl.search_maps([record], filters={"min_objects": 6}), [record])
        self.assertEqual(tl.search_maps([record], filters={"max_objects": 5}), [])
        decoded = json.loads(json.dumps(record.to_dict(), allow_nan=False))
        self.assertEqual(decoded["total_objects"], 6)
        self.assertEqual(tl.LocalBeatmap.from_dict(decoded), record)

    def test_explicit_totals_remain_authoritative_for_direct_construction(self):
        for total, expected in ((None, None), (-1, None), (0, 0), (417, 417)):
            with self.subTest(total=total):
                record = tl.LocalBeatmap(**self.fields, total_objects=total)

                self.assertEqual(record.total_objects, total)
                self.assertEqual(record.objects, expected)
                self.assertEqual(tl.beatmap_object_count(record), expected)
                self.assertEqual(record.to_dict()["total_objects"], total)
                self.assertEqual(tl.search_maps([record], filters={"min_objects": 0}),
                                 [] if expected is None else [record])
                restored = tl.LocalBeatmap.from_dict(record.to_dict())
                self.assertEqual(restored.objects, expected)

    def test_omitted_total_requires_complete_valid_breakdown(self):
        cases = [({"circles": 0, "sliders": 0, "spinners": 0}, 0)]
        cases.extend(({name: value}, None)
                     for name in ("circles", "sliders", "spinners")
                     for value in (None, -1, "bad", float("nan"), float("inf"), True))
        for breakdown, expected in cases:
            with self.subTest(breakdown=breakdown):
                record = tl.LocalBeatmap(**{**self.fields, **breakdown})

                self.assertEqual(record.total_objects, expected)
                self.assertEqual(record.objects, expected)
                self.assertEqual(record.to_dict()["total_objects"], expected)
                self.assertEqual(tl.search_maps([record], filters={"max_objects": 0}),
                                 [record] if expected == 0 else [])

    def test_non_finite_direct_constructor_measurements_normalize_to_none(self):
        record = tl.LocalBeatmap(**{
            **self.fields,
            "bpm": float("nan"), "hp": float("inf"), "cs": float("-inf"),
            "od": float("nan"), "ar": float("inf"), "hit_length": float("nan"),
        })
        for name in ("bpm", "hp", "cs", "od", "ar", "hit_length"):
            self.assertIsNone(getattr(record, name))
        decoded = json.loads(json.dumps(record.to_dict(), allow_nan=False))
        self.assertEqual(tl.LocalBeatmap.from_dict(decoded), record)


class CollectionTests(LibraryFixtureCase):
    def setUp(self):
        super().setUp()
        self.maps = self.scan()
        self.md5s = {m.version: m.md5 for m in self.maps}
        self.bogus = "deadbeef" * 4
        self.db_path = self.write_collection_db(self.maps)
        self.collections = tl.load_stable_collections(self.root, self.maps)

    def test_load_resolves_hashes_against_maps(self):
        self.assertEqual([c.name for c in self.collections], ["Favourites", "Mania", "Empty"])
        favourites = self.collections[0]
        self.assertEqual(favourites.hashes,
                         (self.md5s["Insane"], self.md5s["Extreme"], self.bogus))
        self.assertEqual({m.version for m in favourites.maps}, {"Insane", "Extreme"})
        self.assertEqual(favourites.missing_hashes, (self.bogus,))
        self.assertEqual({m.version for m in self.collections[1].maps}, {"Mania 4K"})
        self.assertEqual(self.collections[1].missing_hashes, ())
        self.assertEqual(self.collections[2].hashes, ())
        self.assertEqual(self.collections[2].maps, ())

    def test_load_accepts_plain_dicts(self):
        dicts = [m.to_dict() for m in self.maps]
        collections = tl.load_stable_collections(self.root, dicts)
        self.assertEqual([c.name for c in collections], [c.name for c in self.collections])
        self.assertEqual([c.hashes for c in collections], [c.hashes for c in self.collections])
        self.assertEqual([c.missing_hashes for c in collections],
                         [c.missing_hashes for c in self.collections])
        self.assertEqual([[m["path"] for m in c.maps] for c in collections],
                         [[m.path for m in c.maps] for c in self.collections])

    def test_load_accepts_collection_db_file_path_directly(self):
        collections = tl.load_stable_collections(self.root / "collection.db", self.maps)
        self.assertEqual(collections, self.collections)

    def test_missing_db_raises(self):
        with self.assertRaises(tl.CollectionReadError):
            tl.load_stable_collections(self.root / "elsewhere", self.maps)

    def test_missing_slider_raises_clear_error(self):
        with patch.dict(sys.modules, {"slider": None, "slider.collection": None}):
            with self.assertRaises(tl.CollectionReadError) as caught:
                tl.load_stable_collections(self.root, self.maps)
        self.assertIn("slider", str(caught.exception))
        self.assertIn("pip install slider", str(caught.exception))

    def test_corrupt_db_raises(self):
        (self.root / "broken.db").write_bytes(_db_int(20150203) + _db_int(5))
        with self.assertRaises(tl.CollectionReadError):
            tl.load_stable_collections(self.root / "broken.db", self.maps)

    def test_select_by_name_and_index(self):
        self.assertEqual(tl.select_collection(self.collections, "mania").name, "Mania")
        self.assertEqual(tl.select_collection(self.collections, " FAVOURITES ").name, "Favourites")
        self.assertEqual(tl.select_collection(self.collections, index=0).name, "Favourites")
        self.assertEqual(tl.select_collection(self.collections, index=-1).name, "Empty")

    def test_select_errors(self):
        with self.assertRaises(ValueError):
            tl.select_collection(self.collections)
        with self.assertRaises(ValueError):
            tl.select_collection(self.collections, "Mania", index=1)
        with self.assertRaises(ValueError):
            tl.select_collection(self.collections, "Missing")
        with self.assertRaises(ValueError):
            tl.select_collection(self.collections, "")
        with self.assertRaises(ValueError):
            tl.select_collection(self.collections, index=3)
        with self.assertRaises(ValueError):
            tl.select_collection(self.collections, index=True)
        with self.assertRaises(ValueError):
            tl.select_collection([], index=0)
        message = ""
        try:
            tl.select_collection(self.collections, "Missing")
        except ValueError as exc:
            message = str(exc)
        self.assertIn("Favourites", message)

    def test_collection_to_dict(self):
        data = self.collections[0].to_dict()
        self.assertEqual(data["name"], "Favourites")
        self.assertEqual(data["hashes"], [self.md5s["Insane"], self.md5s["Extreme"], self.bogus])
        self.assertEqual(data["missing_hashes"], [self.bogus])
        self.assertTrue(all(isinstance(m, dict) for m in data["maps"]))
        self.assertEqual({m["version"] for m in data["maps"]}, {"Insane", "Extreme"})


class LazerContractTests(LibraryFixtureCase):
    def setUp(self):
        super().setUp()
        self.maps = self.scan()

    def manifest(self):
        return {
            "sets": [
                {"id": "guid-111", "online_id": 111, "files": [
                    {"name": "Song - Insane.osu", "hash": "f" * 64},
                    {"name": "Song - Extreme.osu", "hash": "e" * 64},
                    {"name": "Song - Missing.osu", "hash": "d" * 64},
                    {"name": "audio.mp3", "hash": "c" * 64},
                ]},
                {"id": "guid-unknown", "online_id": -1, "files": [
                    {"name": "Song - Mania 4K.osu", "hash": "b" * 64},
                ]},
            ],
        }

    def test_parse_from_dict_and_json(self):
        manifests = tl.parse_lazer_manifest(self.manifest())
        self.assertEqual(len(manifests), 2)
        self.assertEqual(manifests[0].identifier, "guid-111")
        self.assertEqual(manifests[0].online_id, 111)
        self.assertEqual(manifests[0].files[0], tl.LazerMapsetFile("Song - Insane.osu", "f" * 64))
        self.assertEqual(tl.parse_lazer_manifest(json.dumps(self.manifest())), manifests)

    def test_parse_rejects_malformed_manifests(self):
        with self.assertRaises(tl.LibraryError):
            tl.parse_lazer_manifest("not json")
        with self.assertRaises(tl.LibraryError):
            tl.parse_lazer_manifest({"nope": []})
        with self.assertRaises(tl.LibraryError):
            tl.parse_lazer_manifest({"sets": [{"id": "x", "online_id": 1}]})
        with self.assertRaises(tl.LibraryError):
            tl.parse_lazer_manifest({"sets": [{"id": "x", "files": [{"name": "a.osu"}]}]})
        with self.assertRaises(tl.LibraryError):
            tl.parse_lazer_manifest({"sets": [42]})

    def test_match_by_online_id_reports_missing_files(self):
        matches = tl.match_lazer_manifest(tl.parse_lazer_manifest(self.manifest()), self.maps)
        first = matches[0]
        self.assertEqual({m.version for m in first.maps}, {"Insane", "Extreme"})
        self.assertEqual(first.missing_files, ("song - missing.osu",))
        # Unknown online id: the set-id pass matches nothing, so the second
        # manifest falls back to .osu file-name matching.
        second = matches[1]
        self.assertEqual([m.version for m in second.maps], ["Mania 4K"])
        self.assertEqual(second.missing_files, ())

    def test_match_filename_fallback_for_unknown_online_id(self):
        manifest = tl.LazerMapsetManifest("guid-unknown", -1,
                                          (tl.LazerMapsetFile("Song - Mania 4K.osu", "b" * 64),))
        match = tl.match_lazer_manifest([manifest], self.maps)[0]
        self.assertEqual([m.version for m in match.maps], ["Mania 4K"])
        self.assertEqual(match.missing_files, ())

    def test_match_accepts_dict_manifests_and_dict_maps(self):
        manifests = tl.parse_lazer_manifest(self.manifest())
        from_dict = tl.match_lazer_manifest(self.manifest()["sets"],
                                            [m.to_dict() for m in self.maps])
        from_dataclasses = tl.match_lazer_manifest(manifests, self.maps)
        self.assertEqual([m.manifest for m in from_dict], [m.manifest for m in from_dataclasses])
        self.assertEqual([m.missing_files for m in from_dict],
                         [m.missing_files for m in from_dataclasses])
        self.assertEqual([[m["path"] for m in match.maps] for match in from_dict],
                         [[m.path for m in match.maps] for match in from_dataclasses])

    def test_match_empty_inputs(self):
        self.assertEqual(tl.match_lazer_manifest([], self.maps), [])
        self.assertEqual(tl.match_lazer_manifest([], []), [])
        match = tl.match_lazer_manifest([tl.LazerMapsetManifest("g", 999, ())], self.maps)[0]
        self.assertEqual(match.maps, ())
        self.assertEqual(match.missing_files, ())


if __name__ == "__main__":
    unittest.main()
