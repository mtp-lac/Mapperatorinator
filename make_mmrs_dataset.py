#!/usr/bin/env python3
"""
Convert local osu! mapsets into an `mmrs` dataset for Mapperatorinator.

Input  : any folder tree where each song folder holds ONE audio file plus one or
         more .osu files (e.g.  Lasse/Nakae Mitsuki - secret deep blue/{audio.mp3, *.osu}).
         Song folders are found recursively, so nesting like  Lasse/<song folders>  is fine.
Output : OUT/
           metadata.parquet                     (index = BeatmapSetId, BeatmapId)
           data/<song folder>/<audio>, <*.osu>

Same layout as Mapperator's `dataset2` output, but built offline from the .osu files
(no osu! API needed).

Requirements:  pip install pandas pyarrow
Recommended :  pip install rosu-pp-py mutagen    (star rating / max combo / audio length)

Usage:
  python make_mmrs_dataset.py -i "D:/my_maps" -o "datasets/my_dataset"
"""
import argparse
import datetime as dt
import hashlib
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

try:
    import rosu_pp_py as rosu
except ImportError:
    rosu = None
try:
    import mutagen
except ImportError:
    mutagen = None

MODE_NAMES = {0: "osu", 1: "taiko", 2: "fruits", 3: "mania"}
STATUS_CODES = {"graveyard": -2, "wip": -1, "pending": 0, "ranked": 1,
                "approved": 2, "qualified": 3, "loved": 4}
# Clock rates for the per-map `StarRating` list (7 entries matching osuT5 mmrs format).
SR_RATES = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]
AUDIO_EXTS = {".mp3", ".ogg", ".wav", ".flac", ".m4a", ".opus"}


# --------------------------------------------------------------------------- parsing
def parse_osu(path: Path) -> dict:
    sections, cur = {}, None
    for raw in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = line[1:-1]
            sections[cur] = []
        elif cur:
            sections[cur].append(line)

    def kv(name):
        out = {}
        for line in sections.get(name, []):
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
        return out

    return {
        "general": kv("General"),
        "metadata": kv("Metadata"),
        "difficulty": kv("Difficulty"),
        "timing": sections.get("TimingPoints", []),
        "objects": sections.get("HitObjects", []),
        "events": sections.get("Events", []),
    }


def fnum(d, key, default):
    try:
        return float(d[key])
    except (KeyError, ValueError):
        return default


def object_stats(objects):
    circles = sliders = spinners = 0
    first = last = None
    for line in objects:
        p = line.split(",")
        try:
            t, typ = int(float(p[2])), int(p[3])
        except (IndexError, ValueError):
            continue
        end = t
        if typ & 1:
            circles += 1
        elif typ & 2:
            sliders += 1
        elif typ & 8:
            spinners += 1
            try:
                end = int(float(p[5]))
            except (IndexError, ValueError):
                pass
        elif typ & 128:  # mania hold note
            sliders += 1
            try:
                end = int(float(p[5].split(":")[0]))
            except (IndexError, ValueError):
                pass
        first = t if first is None else min(first, t)
        last = end if last is None else max(last, end)
    return circles, sliders, spinners, first or 0, last or 0


def first_bpm(timing_lines):
    for line in timing_lines:
        p = line.split(",")
        try:
            beat_len = float(p[1])
            uninherited = (p[6].strip() == "1") if len(p) > 6 else beat_len > 0
        except (IndexError, ValueError):
            continue
        if uninherited and beat_len > 0:
            return round(60000.0 / beat_len, 3)
    return 0.0


def has_video(events):
    return any(e.startswith(("Video", "1,")) for e in events)


def has_storyboard(events):
    return any(e.startswith(("Sprite", "Animation")) for e in events)


def audio_length(path: Path):
    if mutagen is None:
        return None
    try:
        f = mutagen.File(path)
        return int(round(f.info.length)) if f and f.info else None
    except Exception:
        return None


def rosu_stats(path: Path):
    """Return (list of star ratings at SR_RATES, max_combo) or (None, None)."""
    if rosu is None:
        return None, None
    try:
        bm = rosu.Beatmap(path=str(path))
        stars, max_combo = [], None
        for rate in SR_RATES:
            attrs = rosu.Difficulty(clock_rate=rate).calculate(bm)
            stars.append(float(attrs.stars))
            if rate == 1.0:
                max_combo = int(attrs.max_combo)
        return stars, max_combo
    except Exception as e:
        print(f"  ! rosu-pp failed for {path.name}: {e}", file=sys.stderr)
        return None, None


# --------------------------------------------------------------------------- helpers
def safe_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "_", name).strip(" .") or "mapset"


def find_audio(folder: Path, wanted: str):
    files = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTS]
    for f in files:
        if f.name.lower() == wanted.lower():
            return f
    return files[0] if len(files) == 1 else None


class IdAllocator:
    def __init__(self, start, used):
        self.next, self.used = start, set(used)

    def take(self, preferred=None):
        if preferred and preferred > 0 and preferred not in self.used:
            self.used.add(preferred)
            return preferred
        while self.next in self.used:
            self.next += 1
        self.used.add(self.next)
        return self.next


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True, type=Path, help="root folder with song folders")
    ap.add_argument("-o", "--output", required=True, type=Path, help="dataset output folder")
    ap.add_argument("--status", default="ranked", choices=list(STATUS_CODES),
                    help="status written for every map (default 'ranked' so the default "
                         "ranked_statuses=[1,2] training filter keeps them)")
    ap.add_argument("--user-id", type=int, default=-1, help="mapper user id for all maps (-1 = unknown)")
    ap.add_argument("--year", type=int, default=None,
                    help="upload year for all maps (default: .osu file modification year)")
    ap.add_argument("--id-start", type=int, default=90_000_000,
                    help="first synthetic id for maps/sets without a real id")
    ap.add_argument("--no-copy", action="store_true", help="only write metadata, don't copy files")
    args = ap.parse_args()

    out_data = args.output / "data"
    meta_path = args.output / "metadata.parquet"
    out_data.mkdir(parents=True, exist_ok=True)

    existing = pd.read_parquet(meta_path) if meta_path.exists() else None
    done = set()
    folder_to_set = {}
    used_set_ids, used_map_ids = set(), set()
    if existing is not None:
        done = set(zip(existing["BeatmapSetFolder"], existing["BeatmapFile"]))
        folder_to_set = {f: i for i, f in zip(existing.index.get_level_values(0),
                                              existing["BeatmapSetFolder"])}
        used_set_ids = set(existing.index.get_level_values(0))
        used_map_ids = set(existing.index.get_level_values(1))
        print(f"Appending to existing dataset ({len(existing)} maps).")

    set_ids = IdAllocator(args.id_start, used_set_ids)
    map_ids = IdAllocator(args.id_start, used_map_ids)
    status_code = STATUS_CODES[args.status]

    if rosu is None:
        print("NOTE: rosu-pp-py not installed -> DifficultyRating/StarRating will be 0. "
              "Install it: pip install rosu-pp-py", file=sys.stderr)

    # group .osu files by their folder (= one song)
    by_folder = {}
    for osu in sorted(args.input.rglob("*.osu")):
        by_folder.setdefault(osu.parent, []).append(osu)

    rows, used_out_names = [], {}
    for folder, osu_files in by_folder.items():
        parsed = {f: parse_osu(f) for f in osu_files}

        out_name = safe_name(folder.name)
        if out_name in folder_to_set:
            set_id = folder_to_set[out_name]  # already in dataset: keep its id
        else:
            # set id: real BeatmapSetID > leading number of folder name > synthetic
            real_set = [int(p["metadata"].get("BeatmapSetID", -1) or -1) for p in parsed.values()]
            real_set = [x for x in real_set if x > 0]
            m = re.match(r"(\d+)\s", folder.name)
            if real_set:
                preferred = Counter(real_set).most_common(1)[0][0]  # most common BeatmapSetID in folder
            else:
                preferred = int(m.group(1)) if m else None
            set_id = set_ids.take(preferred)
            if preferred and set_id != preferred:
                print(f"  ! BeatmapSetID {preferred} already used, assigned {set_id} to '{folder.name}'",
                      file=sys.stderr)
            if used_out_names.get(out_name, set_id) != set_id:
                out_name = f"{out_name} [{set_id}]"
            folder_to_set[out_name] = set_id
        used_out_names[out_name] = set_id

        audio_cache = {}
        n_added = 0
        for osu_path, p in parsed.items():
            if (out_name, osu_path.name) in done:
                continue
            g, md, df_ = p["general"], p["metadata"], p["difficulty"]

            audio = find_audio(folder, g.get("AudioFilename", ""))
            if audio is None:
                print(f"  ! skipping {osu_path.name}: audio file not found in {folder}", file=sys.stderr)
                continue
            audio_cache[audio] = True

            mode = int(g.get("Mode", 0) or 0)
            circles, sliders, spinners, first_t, last_t = object_stats(p["objects"])
            if circles + sliders + spinners == 0:
                print(f"  ! skipping {osu_path.name}: no hit objects", file=sys.stderr)
                continue

            od = fnum(df_, "OverallDifficulty", 5.0)
            stars, max_combo = rosu_stats(osu_path)
            sr1 = stars[SR_RATES.index(1.0)] if stars else 0.0
            length = audio_length(audio) or int(round(last_t / 1000))
            bpm = first_bpm(p["timing"])
            mtime = dt.datetime.fromtimestamp(osu_path.stat().st_mtime)
            if args.year:
                mtime = mtime.replace(year=args.year)
            stamp = mtime.strftime("%Y-%m-%d %H:%M:%S")
            title = md.get("Title", "")
            artist = md.get("Artist", "")
            real_id = int(md.get("BeatmapID", -1) or -1)
            beatmap_id = map_ids.take(real_id)
            if real_id > 0 and beatmap_id != real_id:
                print(f"  ! BeatmapID {real_id} duplicated, assigned {beatmap_id} to {osu_path.name}",
                      file=sys.stderr)

            rows.append({
                "BeatmapSetId": set_id, "Id": beatmap_id,
                "Artist": artist, "ArtistUnicode": md.get("ArtistUnicode", artist),
                "Creator": md.get("Creator", ""), "FavouriteCount": 0, "Nsfw": False,
                "Offset": 0, "BeatmapSetPlayCount": 0, "Source": md.get("Source", ""),
                "BeatmapSetStatus": args.status, "Spotlight": False,
                "Title": title, "TitleUnicode": md.get("TitleUnicode", title),
                "BeatmapSetUserId": args.user_id, "Video": has_video(p["events"]),
                "Description": "", "GenreId": 1, "GenreName": "Unspecified",
                "LanguageId": 1, "LanguageName": "Unspecified", "PackTags": [],
                "Ratings": [0] * 11, "DownloadDisabled": False,
                "BeatmapSetBpm": bpm, "CanBeHyped": False, "DiscussionLocked": False,
                "BeatmapSetIsScoreable": True, "BeatmapSetLastUpdated": stamp,
                "BeatmapSetRanked": status_code, "RankedDate": stamp,
                "Storyboard": has_storyboard(p["events"]), "SubmittedDate": stamp,
                "Tags": md.get("Tags", ""),
                "DifficultyRating": sr1, "Mode": MODE_NAMES.get(mode, "osu"),
                "Status": args.status, "TotalLength": length, "UserId": args.user_id,
                "Version": md.get("Version", ""),
                "Checksum": hashlib.md5(osu_path.read_bytes()).hexdigest(),
                "MaxCombo": max_combo if max_combo else circles + sliders + spinners,
                "Accuracy": od, "Ar": fnum(df_, "ApproachRate", od), "Bpm": bpm,
                "CountCircles": circles, "CountSliders": sliders, "CountSpinners": spinners,
                "Cs": fnum(df_, "CircleSize", 5.0), "Drain": fnum(df_, "HPDrainRate", 5.0),
                "HitLength": int(round((last_t - first_t) / 1000)), "IsScoreable": True,
                "LastUpdated": stamp, "ModeInt": mode, "PassCount": 0, "PlayCount": 0,
                "Ranked": status_code,
                "StarRating": stars if stars else [0.0] * len(SR_RATES),
                "OmdbTags": [],
                "AudioFile": audio.name, "BeatmapSetFolder": out_name,
                "BeatmapFile": osu_path.name,
            })
            n_added += 1

            if not args.no_copy:
                dest = out_data / out_name
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(osu_path, dest / osu_path.name)
                if not (dest / audio.name).exists():
                    shutil.copy2(audio, dest / audio.name)
        print(f"[{set_id}] {folder.name}: {n_added} map(s)")

    if not rows:
        print("Nothing new to add.")
        return

    new_df = pd.DataFrame(rows)
    full = pd.concat([existing, new_df], ignore_index=True) if existing is not None else new_df
    for c in ["BeatmapSetLastUpdated", "RankedDate", "SubmittedDate", "LastUpdated"]:
        if c in full.columns:
            full[c] = pd.to_datetime(full[c])
    full.to_parquet(meta_path, index=False)
    n_sets = full["BeatmapSetId"].nunique()
    print(f"\nWrote {meta_path}: {len(full)} beatmaps in {n_sets} mapsets.")
    print(f"Training config: dataset_type: mmrs, train_dataset_end/test_dataset_* must fit within {n_sets} mapsets.")


if __name__ == "__main__":
    main()
