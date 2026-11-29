"""Focused tests for the trainer's distributed checkpoint coordination."""

from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
OSUT5_ROOT = REPO_ROOT / "osuT5"
if str(OSUT5_ROOT) not in sys.path:
    sys.path.insert(0, str(OSUT5_ROOT))

try:
    from osuT5.utils import train_utils
except ImportError as exc:
    train_utils = None
    TRAINING_IMPORT_ERROR = str(exc)
else:
    TRAINING_IMPORT_ERROR = None


@unittest.skipIf(train_utils is None, f"Training dependencies are unavailable: {TRAINING_IMPORT_ERROR or ''}")
class CheckpointCoordinationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.directory.name) / "checkpoint_0"
        self.calls = []

    def tearDown(self):
        self.directory.cleanup()

    def args(self):
        return SimpleNamespace(
            optim=SimpleNamespace(total_steps=10),
            checkpoint=SimpleNamespace(
                every_steps=1,
                cleanup_wandb_cache_before_save=False,
            ),
            logging=SimpleNamespace(log_with=None),
            enable_lora=False,
        )

    def shared(self):
        return SimpleNamespace(
            current_train_step=1,
            current_loss=0.25,
            best_loss=float("inf"),
        )

    def accelerator(self, is_main_process):
        calls = self.calls
        checkpoint_path = self.output_dir

        class FakeAccelerator:
            def __init__(self):
                self.is_main_process = is_main_process

            def wait_for_everyone(self):
                calls.append("barrier")

            def save_state(self, *, output_dir=None, safe_serialization=True):
                calls.append("save")
                return str(checkpoint_path)

            def unwrap_model(self, model):
                return model

            def get_tracker(self, name):
                return None

        return FakeAccelerator()

    def test_all_ranks_save_state_and_only_main_cleans_wandb_cache(self):
        accelerator = self.accelerator(is_main_process=True)
        with patch.object(
            train_utils,
            "maybe_cleanup_wandb_cache",
            side_effect=lambda _args: self.calls.append("cleanup"),
        ) as cleanup:
            result = train_utils.maybe_save_checkpoint(
                object(), accelerator, self.args(), self.shared())

        cleanup.assert_called_once()
        self.assertEqual(self.calls, ["barrier", "cleanup", "barrier", "save"])
        self.assertEqual(result, self.output_dir)

    def test_non_main_rank_saves_without_running_cache_cleanup(self):
        accelerator = self.accelerator(is_main_process=False)
        with patch.object(
            train_utils,
            "maybe_cleanup_wandb_cache",
            side_effect=lambda _args: self.calls.append("cleanup"),
        ) as cleanup:
            result = train_utils.maybe_save_checkpoint(
                object(), accelerator, self.args(), self.shared())

        cleanup.assert_not_called()
        self.assertEqual(self.calls, ["barrier", "barrier", "save"])
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
