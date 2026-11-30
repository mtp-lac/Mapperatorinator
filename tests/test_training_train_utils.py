"""Regression tests for checkpoint coordination and the real Accelerate loop."""

from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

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
        self.addCleanup(self.directory.cleanup)
        self.output_dir = Path(self.directory.name) / "checkpoint_0"
        self.calls = []

    def args(self, *, log_with=None, mode="online", enable_lora=False):
        return SimpleNamespace(
            optim=SimpleNamespace(total_steps=10),
            checkpoint=SimpleNamespace(
                every_steps=1,
                cleanup_wandb_cache_before_save=True,
                wandb_cache_cleanup_size="10GB",
            ),
            logging=SimpleNamespace(log_with=log_with, mode=mode),
            enable_lora=enable_lora,
            data=SimpleNamespace(src_seq_len=8, tgt_seq_len=8, num_classes=2,
                                 num_diff_classes=2, max_diff=10, class_dropout_prob=0,
                                 diff_dropout_prob=0),
            model=SimpleNamespace(spectrogram={}),
        )

    def shared(self):
        return SimpleNamespace(
            current_train_step=1,
            current_epoch=1,
            current_loss=0.25,
            best_loss=float("inf"),
        )

    def accelerator(self, is_main_process):
        calls = self.calls
        checkpoint_path = self.output_dir

        class FakeAccelerator:
            def __init__(self):
                self.is_main_process = is_main_process
                self.get_tracker = Mock(return_value=None)

            def wait_for_everyone(self):
                calls.append("barrier")

            def save_state(self, *, output_dir=None, safe_serialization=True):
                calls.append("save")
                return str(checkpoint_path)

            def unwrap_model(self, model):
                return model

        return FakeAccelerator()

    def test_all_ranks_save_and_finish_with_matching_barriers(self):
        for is_main in (True, False):
            with self.subTest(is_main=is_main):
                self.calls.clear()
                accelerator = self.accelerator(is_main)
                result = train_utils.maybe_save_checkpoint(
                    object(), accelerator, self.args(), self.shared())
                self.assertEqual(self.calls, ["barrier", "barrier", "save", "barrier"])
                self.assertEqual(result, self.output_dir if is_main else None)
                accelerator.get_tracker.assert_not_called()

    def test_unscheduled_checkpoint_has_no_barriers_or_side_effects(self):
        args = self.args()
        args.checkpoint.every_steps = 2
        accelerator = self.accelerator(True)
        self.assertIsNone(train_utils.maybe_save_checkpoint(
            object(), accelerator, args, self.shared()))
        self.assertEqual(self.calls, [])
        accelerator.get_tracker.assert_not_called()

    def test_disabled_or_unconfigured_wandb_never_stages_or_cleans(self):
        for log_with, mode, run in (
            (None, "online", Mock()),
            ("tensorboard", "online", Mock()),
            ("wandb", "disabled", Mock()),
            ("wandb", "online", None),
            ("wandb", "online", SimpleNamespace(id="run", disabled=True)),
        ):
            with self.subTest(log_with=log_with, mode=mode, run=run):
                args = self.args(log_with=log_with, mode=mode)
                accelerator = self.accelerator(True)
                accelerator.get_tracker.side_effect = AssertionError("must not query tracker")
                with patch.object(train_utils.wandb, "run", run), \
                        patch.object(train_utils.wandb, "Artifact") as artifact, \
                        patch.object(train_utils.wandb, "log_artifact") as log_artifact, \
                        patch.object(train_utils.shutil, "which") as which, \
                        patch.object(train_utils.subprocess, "run") as cleanup:
                    train_utils.maybe_cleanup_wandb_cache(args)
                    train_utils.maybe_save_checkpoint(
                        object(), accelerator, args, self.shared())
                artifact.assert_not_called()
                log_artifact.assert_not_called()
                which.assert_not_called()
                cleanup.assert_not_called()

    def test_missing_or_dummy_wandb_trackers_do_not_log_artifacts(self):
        from accelerate.tracking import GeneralTracker

        for tracker in (None, GeneralTracker(_blank=True), ValueError("missing tracker")):
            with self.subTest(tracker=tracker):
                accelerator = self.accelerator(True)
                if isinstance(tracker, Exception):
                    accelerator.get_tracker.side_effect = tracker
                else:
                    accelerator.get_tracker.return_value = tracker
                args = self.args(log_with="wandb")
                args.checkpoint.cleanup_wandb_cache_before_save = False
                with patch.object(train_utils.wandb, "run", SimpleNamespace(id="run")), \
                        patch.object(train_utils.wandb, "Artifact") as artifact:
                    self.assertEqual(train_utils.maybe_save_checkpoint(
                        object(), accelerator, args, self.shared()), self.output_dir)
                artifact.assert_not_called()
                self.assertEqual(self.calls[-1], "barrier")

    def test_active_online_and_offline_wandb_cleanup_and_artifacts(self):
        self.output_dir.mkdir()
        (self.output_dir / "weights.bin").write_bytes(b"weights")
        for mode in ("online", "offline"):
            with self.subTest(mode=mode):
                accelerator = self.accelerator(True)
                accelerator.get_tracker.return_value = SimpleNamespace(name="wandb")
                args = self.args(log_with="wandb", mode=mode)
                with patch.object(train_utils.wandb, "run", SimpleNamespace(id="run")), \
                        patch.object(train_utils.wandb, "Artifact") as artifact, \
                        patch.object(train_utils.wandb, "log_artifact", side_effect=lambda *a, **k: self.calls.append("artifact")) as log_artifact, \
                        patch.object(train_utils.shutil, "which", return_value="wandb.exe"), \
                        patch.object(train_utils.subprocess, "run", return_value=SimpleNamespace(
                            returncode=0, stdout="", stderr="")) as cleanup, \
                        patch.object(train_utils, "logger"):
                    train_utils.maybe_save_checkpoint(
                        object(), accelerator, args, self.shared())
                cleanup.assert_called_once()
                self.assertEqual(artifact.call_args.args[0], "osuT5-run")
                artifact.return_value.add_file.assert_called_once_with(
                    str(self.output_dir / "weights.bin"), "weights.bin")
                log_artifact.assert_called_once_with(artifact.return_value, aliases=["best"])
                self.assertEqual(self.calls[-3:], ["save", "artifact", "barrier"])

    def test_profiler_callback_obeys_the_same_tracker_gates(self):
        for log_with, mode, tracker in (
            (None, "online", None),
            ("tensorboard", "online", None),
            ("wandb", "disabled", SimpleNamespace(name="wandb")),
            ("wandb", "online", ValueError("missing tracker")),
            ("wandb", "online", SimpleNamespace()),
            ("wandb", "online", SimpleNamespace(name="wandb")),
        ):
            with self.subTest(log_with=log_with, mode=mode, tracker=tracker):
                args = self.args(log_with=log_with, mode=mode)
                args.profile = SimpleNamespace(early_stop=False, wait=1, warmup=1, active=1, repeat=1)
                accelerator = self.accelerator(True)
                accelerator.process_index = 0
                if isinstance(tracker, Exception):
                    accelerator.get_tracker.side_effect = tracker
                else:
                    accelerator.get_tracker.return_value = tracker
                with patch.object(train_utils.torch.profiler, "profile") as profile, \
                        patch.object(train_utils.torch.profiler, "tensorboard_trace_handler") as trace_handler, \
                        patch.object(train_utils, "train", return_value="completed"), \
                        patch.object(train_utils.wandb, "run", SimpleNamespace(id="run")), \
                        patch.object(train_utils.wandb, "save") as save, \
                        patch.object(train_utils.glob, "glob", return_value=["./profiler_logs/trace.json"]) as glob:
                    self.assertEqual(train_utils.train_profiling(
                        None, [], [], accelerator, None, None, None, args, self.shared()), "completed")
                    profile.call_args.kwargs["on_trace_ready"](None)
                trace_handler.return_value.assert_called_once_with(None)
                if log_with == "wandb" and mode != "disabled" and getattr(tracker, "name", None) == "wandb":
                    save.assert_called_once_with("./profiler_logs/trace.json", base_path="profiler_logs")
                else:
                    save.assert_not_called()
                    glob.assert_not_called()

    def test_relative_checkpoint_and_lora_paths_resolve_before_export_and_emit(self):
        accelerator = self.accelerator(True)
        accelerator.save_state = Mock(return_value="checkpoints/../checkpoints/checkpoint_0")
        expected = (Path.cwd() / "checkpoints/checkpoint_0").resolve()
        model = Mock()
        events = Mock()
        with patch.object(train_utils, "save_lora_checkpoint_metadata") as metadata:
            result = train_utils.maybe_save_checkpoint(
                model, accelerator, self.args(enable_lora=True), self.shared(), events=events)
        self.assertEqual(result, expected)
        model.save_pretrained.assert_called_once_with(expected / "lora")
        self.assertEqual(metadata.call_args.args[0], expected / "lora")
        payload = events.emit.call_args.kwargs
        self.assertEqual(payload["checkpoint_path"], expected)
        self.assertEqual(payload["lora_path"], expected / "lora")
        self.assertEqual(payload["metrics"]["loss"], 0.25)
        self.assertTrue(payload["checkpoint_path"].is_absolute())
        self.assertTrue(payload["lora_path"].is_absolute())

    def test_non_main_waits_for_main_lora_export(self):
        barrier = threading.Barrier(2, timeout=3)
        export_started = threading.Event()
        release_export = threading.Event()
        worker_finished = threading.Event()
        errors = []
        args = self.args(enable_lora=True)
        model = Mock()

        def export(_path):
            export_started.set()
            if not release_export.wait(3):
                raise RuntimeError("test did not release export")
        model.save_pretrained.side_effect = export

        def save(is_main):
            try:
                accelerator = self.accelerator(is_main)
                accelerator.wait_for_everyone = barrier.wait
                train_utils.maybe_save_checkpoint(model, accelerator, args, self.shared())
            except BaseException as exc:
                errors.append(exc)
            finally:
                if not is_main:
                    worker_finished.set()

        with patch.object(train_utils, "save_lora_checkpoint_metadata"):
            main = threading.Thread(target=save, args=(True,), daemon=True)
            worker = threading.Thread(target=save, args=(False,), daemon=True)
            main.start()
            worker.start()
            try:
                self.assertTrue(export_started.wait(3))
                self.assertFalse(worker_finished.wait(0.05))
            finally:
                release_export.set()
                main.join(4)
                worker.join(4)
        self.assertFalse(main.is_alive())
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])

    def test_final_barrier_is_reached_even_if_main_export_fails(self):
        accelerator = self.accelerator(True)
        model = Mock()
        model.save_pretrained.side_effect = OSError("disk full")
        with self.assertRaisesRegex(OSError, "disk full"):
            train_utils.maybe_save_checkpoint(
                model, accelerator, self.args(enable_lora=True), self.shared())
        self.assertEqual(self.calls, ["barrier", "barrier", "save", "barrier"])


@unittest.skipIf(train_utils is None, f"Training dependencies are unavailable: {TRAINING_IMPORT_ERROR or ''}")
class TrainingLoopTests(unittest.TestCase):
    def run_training(self, *, sync_with_dataloader=False, stop_after=None,
                     remote_stop=False, empty=False):
        import torch
        from accelerate import Accelerator
        from accelerate.utils import GradientAccumulationPlugin
        from torch.utils.data import DataLoader

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.0))
                self.forward_calls = 0

            def forward(self, target):
                self.forward_calls += 1
                # Every microbatch contributes gradient -2 at the initial weight.
                return SimpleNamespace(loss=(self.weight - target).square().mean())

        accelerator = Accelerator(cpu=True, gradient_accumulation_plugin=GradientAccumulationPlugin(
            num_steps=4, sync_with_dataloader=sync_with_dataloader))
        accelerator.step = 0
        accelerator.gradient_state._set_sync_gradients(True)
        self.addCleanup(accelerator.free_memory)
        model = TinyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        loader = DataLoader([{"target": torch.tensor(1.0)}] if not empty else [], batch_size=1)
        model, optimizer, scheduler, loader = accelerator.prepare(model, optimizer, scheduler, loader)
        shared = SimpleNamespace(current_train_step=1, current_epoch=1,
                                 current_loss=float("inf"), best_loss=float("inf"), last_log=time.time())
        args = SimpleNamespace(
            optim=SimpleNamespace(total_steps=1, grad_acc=4, grad_clip=0),
            logging=SimpleNamespace(grad_l2=False, every_steps=1, weights_l2=False),
            profile=SimpleNamespace(do_profile=False, early_stop=False),
            enable_lora=True,
        )
        events = Mock()
        checkpoint = (REPO_ROOT / "checkpoints/test").resolve()
        sync_states_at_stop_checks = []
        original_reduce = accelerator.reduce

        def stop_request():
            sync_states_at_stop_checks.append(accelerator.sync_gradients)
            return stop_after is not None and model.forward_calls >= stop_after and not remote_stop

        def reduce(tensor, reduction):
            # Simulate a peer observing stop while this rank sees no local stop file.
            if remote_stop and model.forward_calls >= stop_after:
                return torch.ones_like(tensor)
            return original_reduce(tensor, reduction=reduction)

        with ExitStack() as patches:
            patches.enter_context(patch.object(train_utils, "TrainingEventEmitter", return_value=events))
            patches.enter_context(patch.object(train_utils, "is_stop_requested", side_effect=stop_request))
            patches.enter_context(patch.object(train_utils, "maybe_eval"))
            patches.enter_context(patch.object(train_utils, "logger"))
            save = patches.enter_context(patch.object(train_utils, "maybe_save_checkpoint", return_value=checkpoint))
            patches.enter_context(patch.object(accelerator, "print"))
            patches.enter_context(patch.object(accelerator, "reduce", side_effect=reduce))
            status = train_utils.train(model, loader, [], accelerator, scheduler, optimizer,
                                       None, args, shared)
        return SimpleNamespace(model=model, optimizer=optimizer, scheduler=scheduler,
                               shared=shared, events=events, save=save, status=status,
                               sync_states=sync_states_at_stop_checks, checkpoint=checkpoint)

    def test_one_microbatch_epochs_accumulate_into_one_full_gradient_update(self):
        result = self.run_training(sync_with_dataloader=False)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.model.forward_calls, 4)
        self.assertEqual(result.shared.current_train_step, 2)
        self.assertAlmostEqual(result.model.weight.item(), 0.2, places=6)
        self.assertEqual(result.scheduler.scheduler.last_epoch, 1)
        self.assertEqual(result.sync_states, [False, False, False, True])
        self.assertEqual(result.events.emit_terminal.call_args.kwargs["checkpoint_path"], result.checkpoint)
        self.assertEqual(result.events.emit_terminal.call_args.kwargs["lora_path"], result.checkpoint / "lora")

    def test_prepared_loader_can_flush_a_short_epoch(self):
        result = self.run_training(sync_with_dataloader=True)
        self.assertEqual(result.model.forward_calls, 1)
        # Accelerate scales by grad_acc even when the prepared loader flushes early.
        self.assertAlmostEqual(result.model.weight.item(), 0.05, places=6)
        self.assertEqual(result.shared.current_train_step, 2)

    def test_cooperative_stop_is_honored_on_first_nonsync_microbatch(self):
        result = self.run_training(stop_after=1)
        self.assertEqual(result.status, "cancelled")
        self.assertEqual(result.model.forward_calls, 1)
        self.assertEqual(result.shared.current_train_step, 1)
        self.assertEqual(result.model.weight.item(), 0.0)
        self.assertEqual(result.sync_states, [False])
        self.assertTrue(result.save.call_args.kwargs["force"])
        self.assertEqual(result.save.call_args.kwargs["save_reason"], "stop")
        self.assertEqual(result.events.emit_terminal.call_args.args, ("cancelled",))
        self.assertEqual(result.events.emit_terminal.call_args.kwargs["lora_path"], result.checkpoint / "lora")

    def test_remote_rank_stop_is_honored_without_a_local_request(self):
        result = self.run_training(stop_after=1, remote_stop=True)
        self.assertEqual(result.status, "cancelled")
        self.assertEqual(result.model.forward_calls, 1)
        self.assertEqual(result.shared.current_train_step, 1)

    def test_stop_at_last_sync_step_still_reports_completed(self):
        result = self.run_training(stop_after=4)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.model.forward_calls, 4)
        self.assertAlmostEqual(result.model.weight.item(), 0.2, places=6)
        self.assertEqual(result.events.emit_terminal.call_args.args, ("completed",))

    def test_empty_loader_fails_instead_of_spinning(self):
        with self.assertRaisesRegex(RuntimeError, "produced no batches"):
            self.run_training(empty=True)


if __name__ == "__main__":
    unittest.main()
