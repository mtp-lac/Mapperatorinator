"""Tests for per-difficulty UserTagOverrides consumption in the MMRS tokenizer.

The tokenizer's ``_init_descriptor_idx_mmrs`` builds ``beatmap_descriptors``
from the metadata tag columns:

- a null ``UserTagOverrides`` cell (None, NaN, missing column) falls back to
  the ``TopTagIds`` / ``TopTagCounts`` votes filtered by ``min_top_tag_count``;
- an explicit empty override list means the beatmap has no descriptors;
- valid ids inside an override are used as-is and bypass the vote threshold;
- mapper-supplied tag strings ("Tags"/"OmdbTags" columns) are never consumed
  as descriptors;
- parquet/numpy nulls and malformed cells degrade sensibly instead of raising.

Every test drives the real ``_init_descriptor_idx_mmrs`` method on a minimal
Tokenizer instance with fixture metadata and a local tags JSON file.
"""

from contextlib import ExitStack
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

OSUT5_ROOT = Path(__file__).resolve().parents[1] / "osuT5"
if str(OSUT5_ROOT) not in sys.path:
    sys.path.insert(0, str(OSUT5_ROOT))

try:
    from osuT5.tokenizer import Tokenizer
except ImportError as exc:
    Tokenizer = None
    TOKENIZER_IMPORT_ERROR = str(exc)
else:
    TOKENIZER_IMPORT_ERROR = None

TAGS = {"tags": [
    {"id": 10, "name": "style/messy"},
    {"id": 11, "name": "style/clean"},
    {"id": 12, "name": "expression/simple"},
    {"id": 13, "name": "expression/complex"},
]}
# Non-contiguous ids on purpose: the votes and overrides reference raw tag ids,
# not positional indexes, so num_descriptor_classes must be max(id) + 1.
TAG_IDS_BY_NAME = {"style/messy": 10, "style/clean": 11, "expression/simple": 12, "expression/complex": 13}

FULL_COLUMNS = ["BeatmapSetId", "Id", "UserId", "Tags", "TopTagIds", "TopTagCounts", "UserTagOverrides"]


@unittest.skipIf(Tokenizer is None, f"Training dependencies are unavailable: {TOKENIZER_IMPORT_ERROR or ''}")
class UserTagOverrideTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write_tags(self, payload=None):
        path = self.root / "tags.json"
        path.write_text(json.dumps(TAGS if payload is None else payload), encoding="utf-8")
        return path

    def make_metadata(self, rows, columns=None):
        """Builds metadata indexed like load_mmrs_metadata (BeatmapSetId, Id)."""
        df = pd.DataFrame(rows, columns=columns or FULL_COLUMNS)
        return df.set_index(["BeatmapSetId", "Id"])

    def init_descriptors(self, metadata, *, min_top_tag_count=2, tags_path=None):
        tokenizer = Tokenizer()
        tokenizer.metadata = metadata
        args = SimpleNamespace(data=SimpleNamespace(
            descriptor_source="user_tags",
            min_top_tag_count=min_top_tag_count,
            tags_metadata_path=str(tags_path or self.write_tags()),
        ))
        Tokenizer._init_descriptor_idx_mmrs(tokenizer, args)
        return tokenizer

    def test_pretrained_tokenizer_refreshes_user_tags_within_saved_descriptor_range(self):
        from osuT5.event import EventRange, EventType

        metadata = self.make_metadata([
            {"BeatmapSetId": 1, "Id": 101, "UserId": 7, "Tags": "",
             "TopTagIds": [12, 13], "TopTagCounts": [5, 5], "UserTagOverrides": None},
            {"BeatmapSetId": 1, "Id": 102, "UserId": 7, "Tags": "",
             "TopTagIds": [12], "TopTagCounts": [4], "UserTagOverrides": None},
        ])
        tags_path = self.write_tags({"tags": [
            {"id": 12, "name": "expression/new"},
            {"id": 13, "name": "expression/simple"},
        ]})
        tokenizer = Tokenizer()
        tokenizer.event_range = {EventType.DESCRIPTOR: EventRange(EventType.DESCRIPTOR, 0, 3)}
        tokenizer.descriptor_idx = {"expression/simple": 0}
        tokenizer.num_descriptor_classes = 3
        args = SimpleNamespace(data=SimpleNamespace(
            dataset_type="mmrs", descriptor_source="user_tags", min_top_tag_count=2,
            tags_metadata_path=str(tags_path),
        ))
        with patch.object(Tokenizer, "_get_metadata", return_value=metadata):
            tokenizer.refresh_user_tag_descriptors(args)

        self.assertEqual(tokenizer.tag_id_to_descriptor_idx, {12: 1, 13: 0})
        self.assertEqual(tokenizer.beatmap_descriptors, {101: [1, 0], 102: [1]})
        self.assertEqual(tokenizer.num_descriptor_classes, 3)
        self.assertEqual(tokenizer.event_range[EventType.DESCRIPTOR].max_value, 3)

        tokenizer = self.init_descriptors(self.make_metadata([
            {"BeatmapSetId": 1, "Id": 101, "UserId": 7, "Tags": "neon synthwave",
             "TopTagIds": [10, 11], "TopTagCounts": [2, 3], "UserTagOverrides": None},
        ]))
        self.assertEqual(tokenizer.descriptor_idx, TAG_IDS_BY_NAME)
        self.assertEqual(tokenizer.num_descriptor_classes, 14)
        self.assertEqual(tokenizer.beatmap_descriptors, {101: [10, 11]})

    def checkpoint_tokenizer(self):
        from osuT5.event import EventRange, EventType

        tokenizer = Tokenizer()
        descriptor_range = EventRange(EventType.DESCRIPTOR, 0, 3)
        tokenizer.input_event_ranges.append(descriptor_range)
        tokenizer.event_range[EventType.DESCRIPTOR] = descriptor_range
        tokenizer.event_start[EventType.DESCRIPTOR] = tokenizer.vocab_size_in
        tokenizer.vocab_size_in += 4
        tokenizer.event_end[EventType.DESCRIPTOR] = tokenizer.vocab_size_in
        tokenizer.descriptor_idx = {"style/messy": 0, "style/clean": 1}
        tokenizer.num_descriptor_classes = 3
        tokenizer.beatmap_descriptors = {101: [1], 999: [0]}
        return tokenizer

    def test_training_loader_refreshes_saved_labels_and_preserves_vocabulary(self):
        try:
            from osuT5.utils.model_utils import load_model_loaders
            import torch
        except ImportError as exc:
            self.skipTest(f"Training dependencies are unavailable: {exc}")

        metadata = self.make_metadata([
            {"BeatmapSetId": 1, "Id": 101, "TopTagIds": [10], "TopTagCounts": [5],
             "UserTagOverrides": [12]},
            {"BeatmapSetId": 1, "Id": 102, "TopTagIds": [11], "TopTagCounts": [5],
             "UserTagOverrides": []},
        ])
        args = SimpleNamespace(data=SimpleNamespace(
            dataset_type="mmrs", descriptor_source="user_tags", add_descriptors=True,
            min_top_tag_count=2, tags_metadata_path=str(self.write_tags()),
        ))
        for checkpoint_format in ("pretrained", "custom"):
            with self.subTest(checkpoint_format=checkpoint_format):
                checkpoint = self.root / checkpoint_format
                checkpoint.mkdir()
                saved = self.checkpoint_tokenizer()
                if checkpoint_format == "pretrained":
                    saved.save_pretrained(checkpoint)
                else:
                    torch.save(saved.state_dict(), checkpoint / "custom_checkpoint_0.pkl")
                    (checkpoint / "pytorch_model.bin").touch()
                with patch.object(Tokenizer, "_get_metadata", return_value=metadata):
                    _, tokenizer_loader = load_model_loaders(
                        checkpoint, args, "cpu", eval_mode=False)
                    refreshed = tokenizer_loader()
                self.assertEqual(refreshed.beatmap_descriptors, {101: [2], 102: []})
                self.assertEqual(refreshed.tag_id_to_descriptor_idx[12], 2)
                self.assertEqual(refreshed.vocab_size_in, saved.vocab_size_in)
                self.assertEqual(refreshed.vocab_size_out, saved.vocab_size_out)
                self.assertEqual(refreshed.event_start, saved.event_start)
                self.assertEqual(refreshed.event_end, saved.event_end)
                refreshed.save_pretrained(checkpoint)
                restored = Tokenizer.from_pretrained(checkpoint, local_files_only=True)
                self.assertEqual(restored.beatmap_descriptors, refreshed.beatmap_descriptors)
                self.assertEqual(restored.tag_id_to_descriptor_idx,
                                 refreshed.tag_id_to_descriptor_idx)

    def test_pretrained_refresh_allocates_capacity_only_for_effective_labels(self):
        metadata = self.make_metadata([
            {"BeatmapSetId": 1, "Id": 101, "TopTagIds": [13], "TopTagCounts": [5],
             "UserTagOverrides": [12]},
            {"BeatmapSetId": 1, "Id": 102, "TopTagIds": [13], "TopTagCounts": [1],
             "UserTagOverrides": None},
            {"BeatmapSetId": 1, "Id": 103, "TopTagIds": [13], "TopTagCounts": [5],
             "UserTagOverrides": []},
        ])
        tokenizer = self.checkpoint_tokenizer()
        args = SimpleNamespace(data=SimpleNamespace(
            dataset_type="mmrs", descriptor_source="user_tags", min_top_tag_count=2,
            tags_metadata_path=str(self.write_tags()),
        ))
        with patch.object(Tokenizer, "_get_metadata", return_value=metadata):
            tokenizer.refresh_user_tag_descriptors(args)
        self.assertEqual(tokenizer.beatmap_descriptors, {101: [2], 103: []})
        self.assertEqual(tokenizer.tag_id_to_descriptor_idx, {10: 0, 11: 1, 12: 2})

    def test_inference_and_resume_loaders_do_not_read_training_metadata(self):
        try:
            from osuT5.utils.model_utils import load_model_loaders
        except ImportError as exc:
            self.skipTest(f"Training dependencies are unavailable: {exc}")

        checkpoint = self.root / "pretrained"
        checkpoint.mkdir()
        saved = self.checkpoint_tokenizer()
        saved.save_pretrained(checkpoint)
        args = SimpleNamespace(data=SimpleNamespace(
            dataset_type="mmrs", descriptor_source="user_tags", add_descriptors=True,
        ))
        for eval_mode, checkpoint_path in ((True, ""), (False, "resume")):
            with self.subTest(eval_mode=eval_mode, checkpoint_path=checkpoint_path):
                args.checkpoint_path = checkpoint_path
                with patch.object(Tokenizer, "_get_metadata",
                                  side_effect=FileNotFoundError("Training dataset is unavailable")) as read_metadata:
                    _, tokenizer_loader = load_model_loaders(
                        checkpoint, args, "cpu", eval_mode=eval_mode)
                    restored = tokenizer_loader()
                read_metadata.assert_not_called()
                self.assertEqual(restored.beatmap_descriptors, saved.beatmap_descriptors)

    def test_resume_refreshes_labels_after_accelerate_restores_tokenizer(self):
        try:
            import train as training_entry
            from osuT5.config import TrainConfig
        except ImportError as exc:
            self.skipTest(f"Training dependencies are unavailable: {exc}")

        args = TrainConfig()
        args.device = "cpu"
        args.logging.log_with = None
        args.logging.mode = "disabled"
        args.enable_lora = False
        args.compile = False
        args.checkpoint_path = str(self.root / "checkpoint")
        args.data.dataset_type = "mmrs"
        args.data.descriptor_source = "user_tags"
        args.data.add_descriptors = True
        args.data.min_top_tag_count = 2
        args.data.tags_metadata_path = str(self.write_tags())
        tokenizer = self.checkpoint_tokenizer()
        restored = self.checkpoint_tokenizer()
        restored.descriptor_idx = {"expression/simple": 0, "style/clean": 1, "style/messy": 2}
        metadata = self.make_metadata([
            {"BeatmapSetId": 1, "Id": 101, "TopTagIds": [10], "TopTagCounts": [5],
             "UserTagOverrides": [12]},
        ])
        events = []
        accelerator = Mock(device="cpu", num_processes=1)
        accelerator.prepare.side_effect = lambda *values: values

        def load_state(path):
            self.assertEqual(path, args.checkpoint_path)
            accelerator.register_for_checkpointing.assert_called_once_with(tokenizer)
            tokenizer.load_state_dict(restored.state_dict())
            events.append("restore")

        def get_metadata(config):
            events.append("refresh")
            return metadata

        def train(*values):
            events.append("train")
            self.assertEqual(tokenizer.beatmap_descriptors, {101: [0]})
            self.assertEqual(tokenizer.tag_id_to_descriptor_idx[12], 0)
            return "trained"

        accelerator.load_state.side_effect = load_state
        with ExitStack() as stack:
            replacements = {
                "Accelerator": Mock(return_value=accelerator),
                "get_next_checkpoint_iteration": Mock(return_value=0),
                "setup_args": Mock(),
                "get_shared_training_state": Mock(return_value=SimpleNamespace()),
                "load_model": Mock(return_value=(Mock(), tokenizer)),
                "get_dataloaders": Mock(return_value=(object(), object())),
                "get_optimizer": Mock(),
                "get_scheduler": Mock(return_value=SimpleNamespace(
                    scheduler=SimpleNamespace(last_epoch=3))),
                "print_model_parameters": Mock(),
                "train": train,
            }
            for name, replacement in replacements.items():
                stack.enter_context(patch.object(training_entry, name, replacement))
            stack.enter_context(patch.object(Tokenizer, "_get_metadata", side_effect=get_metadata))
            self.assertEqual(training_entry.run_training(args), "trained")
        self.assertEqual(events, ["restore", "refresh", "train"])

    def test_null_overrides_fall_back_to_vote_threshold(self):
        tokenizer = self.init_descriptors(self.make_metadata([
            # 10 has one vote (below threshold), 11 and 12 pass.
            {"BeatmapSetId": 1, "Id": 101, "UserId": 7, "Tags": "", "TopTagIds": [10, 11, 12],
             "TopTagCounts": [1, 2, 3], "UserTagOverrides": None},
            # Parquet-style null (NaN in an object column) behaves like None.
            {"BeatmapSetId": 1, "Id": 102, "UserId": 7, "Tags": "", "TopTagIds": [13],
             "TopTagCounts": [5], "UserTagOverrides": np.nan},
            # Nothing passes the threshold: the beatmap gets no entry at all.
            {"BeatmapSetId": 1, "Id": 103, "UserId": 7, "Tags": "", "TopTagIds": [10],
             "TopTagCounts": [1], "UserTagOverrides": None},
        ]))
        self.assertEqual(tokenizer.beatmap_descriptors, {101: [11, 12], 102: [13]})
        self.assertNotIn(103, tokenizer.beatmap_descriptors)

    def test_empty_override_means_no_descriptors(self):
        tokenizer = self.init_descriptors(self.make_metadata([
            # Explicit [] suppresses descriptors even when the votes would pass.
            {"BeatmapSetId": 1, "Id": 101, "UserId": 7, "Tags": "", "TopTagIds": [10],
             "TopTagCounts": [5], "UserTagOverrides": []},
            {"BeatmapSetId": 1, "Id": 102, "UserId": 7, "Tags": "", "TopTagIds": [11],
             "TopTagCounts": [5], "UserTagOverrides": None},
        ]))
        self.assertIn(101, tokenizer.beatmap_descriptors)
        self.assertEqual(tokenizer.beatmap_descriptors[101], [])
        self.assertEqual(tokenizer.beatmap_descriptors[102], [11])

    def test_valid_override_ids_bypass_vote_threshold(self):
        tokenizer = self.init_descriptors(self.make_metadata([
            # 13 appears in no vote at all and 10 is below the threshold, yet both
            # are kept; 11 passes the vote threshold but is not overridden.
            {"BeatmapSetId": 1, "Id": 101, "UserId": 7, "Tags": "", "TopTagIds": [11],
             "TopTagCounts": [5], "UserTagOverrides": [13, 10]},
            # An unknown tag id inside an override is dropped.
            {"BeatmapSetId": 1, "Id": 102, "UserId": 7, "Tags": "", "TopTagIds": [11],
             "TopTagCounts": [5], "UserTagOverrides": [999]},
        ]))
        self.assertEqual(tokenizer.beatmap_descriptors[101], [13, 10])
        self.assertEqual(tokenizer.beatmap_descriptors[102], [])

    def test_override_replaces_votes_instead_of_merging(self):
        tokenizer = self.init_descriptors(self.make_metadata([
            {"BeatmapSetId": 1, "Id": 101, "UserId": 7, "Tags": "", "TopTagIds": [10, 12, 13],
             "TopTagCounts": [9, 9, 9], "UserTagOverrides": [11]},
        ]))
        self.assertEqual(tokenizer.beatmap_descriptors, {101: [11]})

    def test_parquet_nulls_and_malformed_values_are_tolerated(self):
        tokenizer = self.init_descriptors(self.make_metadata([
            # Parquet list<int64> with nulls reads back as list<double>: whole
            # floats survive, inner nulls are dropped.
            {"BeatmapSetId": 1, "Id": 101, "UserId": 7, "Tags": "", "TopTagIds": [10],
             "TopTagCounts": [5], "UserTagOverrides": [13.0, None]},
            # Mixed malformed vote cells: null ids, NaN ids, non-numeric ids and
            # string ids are handled without raising.
            {"BeatmapSetId": 1, "Id": 102, "UserId": 7, "Tags": "", "TopTagIds": [10, None, "12", "abc", np.nan, 13.0, 11],
             "TopTagCounts": [5, 5, 1, 2, 2, 2, 2], "UserTagOverrides": None},
            # A malformed scalar override falls back to the vote counts.
            {"BeatmapSetId": 1, "Id": 103, "UserId": 7, "Tags": "", "TopTagIds": [10],
             "TopTagCounts": [5], "UserTagOverrides": "not-a-list"},
            # Fully null vote columns leave no entry.
            {"BeatmapSetId": 1, "Id": 104, "UserId": 7, "Tags": "", "TopTagIds": None,
             "TopTagCounts": None, "UserTagOverrides": None},
            # Vote ids that do not exist in the tags JSON are dropped.
            {"BeatmapSetId": 1, "Id": 105, "UserId": 7, "Tags": "", "TopTagIds": [10, 999],
             "TopTagCounts": [5, 5], "UserTagOverrides": None},
        ]))
        self.assertEqual(tokenizer.beatmap_descriptors, {
            101: [13],
            102: [10, 13, 11],
            103: [10],
            105: [10],
        })

    def test_vote_ids_must_reach_threshold_from_config(self):
        tokenizer = self.init_descriptors(self.make_metadata([
            {"BeatmapSetId": 1, "Id": 101, "UserId": 7, "Tags": "", "TopTagIds": [10, 11],
             "TopTagCounts": [2, 3], "UserTagOverrides": None},
        ]), min_top_tag_count=3)
        self.assertEqual(tokenizer.beatmap_descriptors, {101: [11]})

    def test_missing_user_tag_overrides_column_falls_back_to_votes(self):
        tokenizer = self.init_descriptors(self.make_metadata([
            {"BeatmapSetId": 1, "Id": 101, "UserId": 7, "Tags": "", "TopTagIds": [10, 11],
             "TopTagCounts": [1, 2], "UserTagOverrides": None},
        ], columns=["BeatmapSetId", "Id", "UserId", "Tags", "TopTagIds", "TopTagCounts"]))
        self.assertEqual(tokenizer.beatmap_descriptors, {101: [11]})

    def test_missing_required_vote_columns_raises(self):
        metadata = self.make_metadata([
            {"BeatmapSetId": 1, "Id": 101, "UserId": 7, "Tags": "", "UserTagOverrides": [10]},
        ], columns=["BeatmapSetId", "Id", "UserId", "Tags", "UserTagOverrides"])
        with self.assertRaises(ValueError):
            self.init_descriptors(metadata)

    def test_empty_metadata_yields_no_descriptors(self):
        tokenizer = self.init_descriptors(self.make_metadata([], columns=FULL_COLUMNS))
        self.assertEqual(tokenizer.beatmap_descriptors, {})

    def test_mapper_tags_and_metadata_stay_untouched(self):
        metadata = self.make_metadata([
            {"BeatmapSetId": 1, "Id": 101, "UserId": 42, "Tags": "neon synthwave",
             "TopTagIds": [10], "TopTagCounts": [5], "UserTagOverrides": None},
            {"BeatmapSetId": 1, "Id": 102, "UserId": 43, "Tags": "experimental",
             "TopTagIds": [11], "TopTagCounts": [5], "UserTagOverrides": []},
        ])
        snapshot = metadata.copy()
        tokenizer = self.init_descriptors(metadata)
        # Descriptor ids come only from the tags JSON, never from the mapper's
        # "Tags" strings or the OmdbTags column.
        self.assertEqual(tokenizer.descriptor_idx, TAG_IDS_BY_NAME)
        self.assertEqual(tokenizer.beatmap_descriptors, {101: [10], 102: []})
        for descriptors in tokenizer.beatmap_descriptors.values():
            for tag_id in descriptors:
                self.assertIn(tag_id, set(TAG_IDS_BY_NAME.values()))
        # The metadata frame is read-only for the descriptor init, so later
        # mapper-embedding init still sees the original columns.
        pd.testing.assert_frame_equal(tokenizer.metadata, snapshot)

    def test_malformed_tags_json_entries_are_skipped(self):
        payload = {"tags": [
            {"id": "12", "name": "expression/simple"},  # numeric-string id is coerced
            {"id": 13},  # missing name
            {"name": "orphan"},  # missing id
            "junk",  # not an object
            {"id": 10, "name": "style/messy"},
            {"id": 11, "name": ""},  # blank name
        ]}
        tokenizer = self.init_descriptors(self.make_metadata([
            {"BeatmapSetId": 1, "Id": 101, "UserId": 7, "Tags": "", "TopTagIds": [10, 12],
             "TopTagCounts": [0, 0], "UserTagOverrides": [10, 12]},
        ]), tags_path=self.write_tags(payload))
        self.assertEqual(tokenizer.descriptor_idx, {"expression/simple": 12, "style/messy": 10})
        self.assertEqual(tokenizer.num_descriptor_classes, 13)
        self.assertEqual(tokenizer.beatmap_descriptors, {101: [10, 12]})

    def test_invalid_tags_metadata_raises(self):
        metadata = self.make_metadata([], columns=FULL_COLUMNS)
        with self.assertRaises(ValueError):
            self.init_descriptors(metadata, tags_path=self.root / "missing.json")
        for payload in ({"tags": "nope"}, {"nope": []}, [1, 2, 3]):
            with self.assertRaises(ValueError):
                self.init_descriptors(metadata, tags_path=self.write_tags(payload))

    def test_metadata_parquet_round_trip(self):
        """End-to-end through metadata.parquet, the real storage path.

        Parquet reads list<int64> cells back as numpy arrays and coerces lists
        containing nulls to float arrays ([12, None] -> array([12., nan])), so
        the consumption must survive both representations.
        """
        flat = pd.DataFrame([
            {"BeatmapSetId": 1, "Id": 101, "TopTagIds": [10, 11], "TopTagCounts": [1, 2],
             "UserTagOverrides": None},
            {"BeatmapSetId": 1, "Id": 102, "TopTagIds": [10], "TopTagCounts": [1],
             "UserTagOverrides": [13]},
            {"BeatmapSetId": 1, "Id": 103, "TopTagIds": [10], "TopTagCounts": [1],
             "UserTagOverrides": [12, None]},
            {"BeatmapSetId": 1, "Id": 104, "TopTagIds": [10], "TopTagCounts": [5],
             "UserTagOverrides": []},
            {"BeatmapSetId": 2, "Id": 105, "TopTagIds": [10], "TopTagCounts": [1],
             "UserTagOverrides": None},
        ])
        parquet_path = self.root / "metadata.parquet"
        flat.to_parquet(parquet_path, index=False)
        metadata = pd.read_parquet(parquet_path).set_index(["BeatmapSetId", "Id"])
        tokenizer = self.init_descriptors(metadata)
        self.assertEqual(tokenizer.beatmap_descriptors, {
            101: [11],
            102: [13],
            103: [12],  # parquet null inside the override list is dropped, not fatal
            104: [],  # explicit empty override survives the round trip
        })

    def test_lora_checkpoint_metadata_persists_and_restores_refreshed_user_tags(self):
        try:
            from osuT5.utils.model_utils import load_model_loaders, save_lora_checkpoint_metadata
        except ImportError as exc:
            self.skipTest(f"Training dependencies are unavailable: {exc}")

        checkpoint = self.root / "pretrained"
        checkpoint.mkdir()
        saved = self.checkpoint_tokenizer()
        saved.save_pretrained(checkpoint)

        metadata = self.make_metadata([
            {"BeatmapSetId": 1, "Id": 90_000_000, "UserId": 77, "Tags": "",
             "TopTagIds": [10], "TopTagCounts": [5], "UserTagOverrides": [12]},
        ])
        args = SimpleNamespace(
            lora_metadata=SimpleNamespace(ckpt_subfolders=None),
            data=SimpleNamespace(
                dataset_type="mmrs", descriptor_source="user_tags", add_descriptors=True,
                add_mapper_token=True, min_top_tag_count=2, tags_metadata_path=str(self.write_tags()),
            ),
            model=SimpleNamespace(do_mapper_embed=False),
        )
        with patch.object(Tokenizer, "_get_metadata", return_value=metadata):
            _, train_tok_loader = load_model_loaders(checkpoint, args, "cpu", eval_mode=False)
            refreshed = train_tok_loader()
        self.assertEqual(refreshed.descriptor_idx["expression/simple"], 2)
        self.assertEqual(refreshed.tag_id_to_descriptor_idx[12], 2)
        self.assertEqual(refreshed.beatmap_mapper[90_000_000], 77)

        lora_dir = self.root / "lora"
        save_lora_checkpoint_metadata(lora_dir, args, tokenizer=refreshed)

        # Inference load with lora_path must restore refreshed descriptor_idx without reading dataset metadata.
        with patch.object(Tokenizer, "_get_metadata", side_effect=AssertionError("must not read training metadata")):
            _, eval_tok_loader = load_model_loaders(checkpoint, args, "cpu", eval_mode=True, lora_path=lora_dir)
            restored = eval_tok_loader()
        self.assertEqual(restored.descriptor_idx["expression/simple"], 2)
        self.assertEqual(restored.tag_id_to_descriptor_idx[12], 2)

    def test_effective_row_tag_ids_rejects_booleans_and_non_integral_floats(self):
        row = {"UserTagOverrides": [True, False, 13.5, 12.0, "10"], "TopTagIds": [], "TopTagCounts": []}
        is_override, ids = Tokenizer._effective_row_tag_ids(row, min_count=2)
        self.assertTrue(is_override)
        self.assertEqual(ids, [12, 10])

    def test_mmrs_dataset_keys_conditioning_on_parquet_id_for_unsubmitted_maps(self):
        try:
            from osuT5.dataset.mmrs_dataset import BeatmapDatasetIterable
        except ImportError as exc:
            self.skipTest(f"Training dependencies are unavailable: {exc}")

        set_folder = self.root / "data" / "local-set"
        set_folder.mkdir(parents=True)
        osu_path = set_folder / "local.osu"
        osu_path.write_text(
            "osu file format v14\n[General]\nAudioFilename: audio.mp3\nMode: 0\n"
            "[Metadata]\nTitle: Local\nArtist: Art\nCreator: Map\nVersion: Diff\nBeatmapID: -1\nBeatmapSetID: -1\n"
            "[Difficulty]\nHPDrainRate: 5\nCircleSize: 4\nOverallDifficulty: 8\nApproachRate: 9\n"
            "SliderMultiplier: 1.4\nSliderTickRate: 1\n"
            "[TimingPoints]\n0,500,4,2,0,100,1,0\n[HitObjects]\n256,192,1000,1,0\n",
            encoding="utf-8",
        )
        df = pd.DataFrame([{
            "BeatmapSetId": 90_000_000, "Id": 90_000_000, "ModeInt": 0, "UserId": 77,
            "SubmittedDate": pd.Timestamp("2025-01-01"), "StarRating": [4.0] * 7,
            "BeatmapSetFolder": "local-set", "BeatmapFile": "local.osu", "AudioFile": "audio.mp3",
            "BeatmapIdx": 0,
        }]).set_index(["BeatmapSetId", "Id"])

        tokenizer = self.checkpoint_tokenizer()
        tokenizer.beatmap_descriptors = {90_000_000: [1]}
        tokenizer.beatmap_mapper = {90_000_000: 77}
        tokenizer.mapper_idx = {77: 0}
        tokenizer.num_mapper_classes = 1
        args = SimpleNamespace(
            src_seq_len=16, tgt_seq_len=32, sample_rate=16000, hop_length=128,
            add_pre_tokens=False, add_empty_sequences=True, add_gd_context=False,
            add_out_context_types=False, context_types=[{"in": [], "out": []}], context_weights=[1],
            class_dropout_prob=0.0, mapper_dropout_prob=0.0, mania_bpm_normalized_scroll_speed=True,
        )
        captured = {}
        iterable = BeatmapDatasetIterable(df, args, self.root, parser=Mock(), tokenizer=tokenizer, test=True, shared=None)
        iterable._get_frames = Mock(return_value=(np.zeros((1, 1)), np.zeros(1)))

        def capture_sequences(frames, frame_times, out_ctx, in_ctx, extra_data):
            captured.update(extra_data["special"])
            return []

        iterable._create_sequences = capture_sequences
        iterable.process_sequences = lambda seqs, _path: iter(())
        set_meta = df.loc[90_000_000]
        row_id, row = next(set_meta.iterrows())
        list(iterable._get_next_beatmap(np.zeros(16000, dtype=np.float32), row_id, row, set_meta, 1.0))
        self.assertEqual(captured["beatmap_id"], 90_000_000)

    def test_mmrs_sample_weights_reject_nan_and_handle_empty_file(self):
        try:
            from osuT5.dataset.mmrs_dataset import MmrsDataset
        except ImportError as exc:
            self.skipTest(f"Training dependencies are unavailable: {exc}")

        bad_csv = self.root / "bad_weights.csv"
        bad_csv.write_text("101,nan\n102,1.0\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Non-finite sample weight"):
            MmrsDataset._get_sample_weights(str(bad_csv))

        empty_csv = self.root / "empty_weights.csv"
        empty_csv.write_text("\n", encoding="utf-8")
        self.assertIsNone(MmrsDataset._get_sample_weights(str(empty_csv)))

    def test_worker_init_fn_and_filter_mmrs_metadata_handle_small_and_empty_slices(self):
        try:
            import torch
            from osuT5.dataset.data_utils import filter_mmrs_metadata
            from osuT5.utils.model_utils import worker_init_fn
        except ImportError as exc:
            self.skipTest(f"Training dependencies are unavailable: {exc}")

        slices = []
        for wid in range(4):
            ds = SimpleNamespace(start=0, end=5)
            info = SimpleNamespace(dataset=ds, num_workers=4)
            with patch.object(torch.utils.data, "get_worker_info", return_value=info):
                worker_init_fn(wid)
            slices.append((ds.start, ds.end))
        self.assertEqual(slices, [(0, 1), (1, 2), (2, 3), (3, 5)])

        df = pd.DataFrame([
            {"BeatmapSetId": i + 1, "Id": 100 + i, "ModeInt": 0, "Ranked": 1,
             "RankedDate": pd.Timestamp("2024-01-01"), "DifficultyRating": 5.0}
            for i in range(5)
        ]).set_index(["BeatmapSetId", "Id"])
        empty = filter_mmrs_metadata(df, start=5, end=5)
        self.assertTrue(empty.empty)
        out_of_bounds = filter_mmrs_metadata(df, start=6, end=5)
        self.assertTrue(out_of_bounds.empty)

    def test_mmrs_non_finite_star_rating_rejected_and_singleton_gd_does_not_mutate_config(self):
        try:
            from osuT5.dataset.mmrs_dataset import BeatmapDatasetIterable
            from osuT5.event import ContextType
        except ImportError as exc:
            self.skipTest(f"Training dependencies are unavailable: {exc}")

        iterable = BeatmapDatasetIterable(
            pd.DataFrame(), SimpleNamespace(src_seq_len=16, tgt_seq_len=32, add_pre_tokens=False, add_empty_sequences=True),
            self.root, parser=Mock(), tokenizer=self.checkpoint_tokenizer(), test=True, shared=None,
        )
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            iterable._get_difficulty(pd.Series({"StarRating": [4.0, float("nan"), 5.0]}, name=123), 1.0)
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            iterable._get_difficulty(pd.Series({"StarRating": float("nan")}, name=124), 1.0)

        # Verify singleton GD removal does not mutate args.context_types.
        set_folder = self.root / "data" / "single-set"
        set_folder.mkdir(parents=True)
        (set_folder / "single.osu").write_text(
            "osu file format v14\n[General]\nAudioFilename: audio.mp3\nMode: 0\n"
            "[Metadata]\nTitle: S\nArtist: A\nCreator: M\nVersion: D\nBeatmapID: 1\nBeatmapSetID: 1\n"
            "[Difficulty]\nHPDrainRate: 5\nCircleSize: 4\nOverallDifficulty: 8\nApproachRate: 9\n"
            "SliderMultiplier: 1.4\nSliderTickRate: 1\n[TimingPoints]\n0,500,4,2,0,100,1,0\n[HitObjects]\n256,192,1000,1,0\n",
            encoding="utf-8",
        )
        df = pd.DataFrame([{
            "BeatmapSetId": 1, "Id": 1, "ModeInt": 0, "UserId": 1,
            "SubmittedDate": pd.Timestamp("2025-01-01"), "StarRating": [4.0] * 7,
            "BeatmapSetFolder": "single-set", "BeatmapFile": "single.osu", "AudioFile": "audio.mp3",
            "BeatmapIdx": 0,
        }]).set_index(["BeatmapSetId", "Id"])
        ctx_list = [{"in": [ContextType.GD], "out": []}]
        args = SimpleNamespace(
            src_seq_len=16, tgt_seq_len=32, sample_rate=16000, hop_length=128,
            add_pre_tokens=False, add_empty_sequences=True, add_gd_context=False,
            add_out_context_types=False, context_types=ctx_list, context_weights=[1],
            class_dropout_prob=0.0, mapper_dropout_prob=0.0, mania_bpm_normalized_scroll_speed=True,
        )
        it = BeatmapDatasetIterable(df, args, self.root, parser=Mock(), tokenizer=self.checkpoint_tokenizer(), test=True, shared=None)
        it._get_frames = Mock(return_value=(np.zeros((1, 1)), np.zeros(1)))
        it._create_sequences = Mock(return_value=[])
        it.process_sequences = lambda seqs, _path: iter(())
        set_meta = df.loc[1]
        row_id, row = next(set_meta.iterrows())
        list(it._get_next_beatmap(np.zeros(16000, dtype=np.float32), row_id, row, set_meta, 1.0))
        self.assertEqual(ctx_list[0]["in"], [ContextType.GD])


if __name__ == "__main__":
    unittest.main()
