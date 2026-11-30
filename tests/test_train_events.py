"""Focused tests for the trainer's JSON-line event module.

The module is loaded directly from its file path so the osuT5.utils package
__init__ (which imports torch-heavy training modules) is never executed. The
module under test is standard-library only, which is verified by a subprocess
test that asserts no heavy training dependency gets imported.
"""

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "osuT5" / "osuT5" / "utils" / "train_events.py"


def _load_train_events():
    spec = importlib.util.spec_from_file_location("train_events_under_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train_events = _load_train_events()

FIXED_CLOCK = 1764412345.0


def _expected_timestamp():
    return datetime.fromtimestamp(FIXED_CLOCK, tz=timezone.utc).isoformat().replace("+00:00", "Z")


class IsStopRequestedTests(unittest.TestCase):
    def test_env_var_name(self):
        self.assertEqual(train_events.STOP_REQUEST_ENV_VAR, "TORII_TRAIN_STOP_REQUEST")

    def test_unset_means_not_requested(self):
        self.assertFalse(train_events.is_stop_requested({}))

    def test_truthy_spellings_request_a_stop(self):
        for value in ("1", "true", "TRUE", "True", "yes", "Yes", "on", "ON", " 1 ", "\ttrue\n"):
            with self.subTest(value=value):
                self.assertTrue(train_events.is_stop_requested({train_events.STOP_REQUEST_ENV_VAR: value}))

    def test_falsy_and_unknown_values_do_not_request_a_stop(self):
        for value in ("", "0", "false", "no", "off", "  ", "stop", "enabled", "2"):
            with self.subTest(value=value):
                self.assertFalse(train_events.is_stop_requested({train_events.STOP_REQUEST_ENV_VAR: value}))

    def test_stop_file_requests_a_stop_for_all_processes_sharing_the_path(self):
        with tempfile.TemporaryDirectory() as directory:
            stop_file = Path(directory) / "run.stop"
            env = {train_events.STOP_FILE_ENV_VAR: str(stop_file)}
            self.assertFalse(train_events.is_stop_requested(env))
            stop_file.touch()
            self.assertTrue(train_events.is_stop_requested(env))

    def test_reads_live_os_environ(self):
        with unittest.mock.patch.dict("os.environ", {}, clear=True):
            self.assertFalse(train_events.is_stop_requested())
            os.environ[train_events.STOP_REQUEST_ENV_VAR] = "1"
            self.assertTrue(train_events.is_stop_requested())
            del os.environ[train_events.STOP_REQUEST_ENV_VAR]
            self.assertFalse(train_events.is_stop_requested())


class TrainingEventEmitterTests(unittest.TestCase):
    def make_emitter(self, is_main_process=True):
        stream = io.StringIO()
        emitter = train_events.TrainingEventEmitter(
            is_main_process=is_main_process, stream=stream, clock=lambda: FIXED_CLOCK)
        return emitter, stream

    def test_disabled_emitter_writes_nothing(self):
        emitter, stream = self.make_emitter(is_main_process=False)
        self.assertFalse(emitter.emit("train_start", step=1, total_steps=10))
        self.assertEqual(stream.getvalue(), "")

    def test_enabled_emitter_writes_single_parseable_json_line(self):
        emitter, stream = self.make_emitter()
        self.assertTrue(emitter.emit("train_start", step=1, total_steps=65536, epoch=1))

        output = stream.getvalue()
        self.assertTrue(output.endswith("\n"))
        self.assertEqual(output.count("\n"), 1)

        event = json.loads(output)
        self.assertEqual(next(iter(event)), "stage")
        self.assertEqual(event["stage"], "train_start")
        self.assertEqual(event["step"], 1)
        self.assertEqual(event["total_steps"], 65536)
        self.assertEqual(event["epoch"], 1)
        self.assertEqual(event["timestamp"], _expected_timestamp())
        self.assertTrue(event["timestamp"].endswith("Z"))

    def test_unset_fields_are_omitted(self):
        emitter, stream = self.make_emitter()
        emitter.emit("checkpoint", step=5)

        event = json.loads(stream.getvalue())
        self.assertEqual(set(event), {"stage", "timestamp", "step"})
        self.assertNotIn("metrics", event)
        self.assertNotIn("checkpoint_path", event)
        self.assertNotIn("lora_path", event)
        self.assertNotIn("reason", event)

    def test_metrics_and_paths_are_serialized(self):
        emitter, stream = self.make_emitter()

        class Metric:
            def __init__(self, value):
                self.value = value

            def item(self):
                return self.value

        emitter.emit(
            "checkpoint",
            step=5000,
            total_steps=10000,
            checkpoint_path=Path("checkpoints") / "checkpoint_0",
            lora_path=Path("checkpoints") / "checkpoint_0" / "lora",
            reason="stop",
            metrics={"train/loss": Metric(0.25), "train/steps": Metric(7), "train/tag": "ok", "train/lr": 0.01},
        )

        event = json.loads(stream.getvalue())
        self.assertEqual(event["checkpoint_path"], str(Path("checkpoints") / "checkpoint_0"))
        self.assertEqual(event["lora_path"], str(Path("checkpoints") / "checkpoint_0" / "lora"))
        self.assertEqual(event["reason"], "stop")
        self.assertEqual(event["metrics"], {"train/loss": 0.25, "train/steps": 7, "train/tag": "ok", "train/lr": 0.01})

    def test_multiple_events_parse_in_order(self):
        emitter, stream = self.make_emitter()
        emitter.emit("train_start", step=1, total_steps=100)
        emitter.emit("train_step", step=10, total_steps=100, metrics={"train/loss": 0.5})
        emitter.emit("completed", step=101, total_steps=100)

        lines = stream.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(
            [json.loads(line)["stage"] for line in lines],
            ["train_start", "train_step", "completed"],
        )

    def test_unserializable_metric_falls_back_to_string(self):
        emitter, stream = self.make_emitter()

        class Opaque:
            def __repr__(self):
                return "<opaque>"

        emitter.emit("train_step", step=1, metrics={"weird": Opaque()})
        event = json.loads(stream.getvalue())
        self.assertEqual(event["metrics"]["weird"], "<opaque>")
    def test_final_status_is_atomically_written_for_the_worker_before_events(self):
        with tempfile.TemporaryDirectory() as directory:
            status_path = Path(directory) / ".run1.status.json"
            env = {
                train_events.STATUS_FILE_ENV_VAR: str(status_path),
                "MAPPERATORINATOR_RUN_ID": "run1",
            }
            self.assertTrue(train_events.save_training_status(
                "cancelled", step=12, total_steps=100, epoch=3, env=env))
            self.assertEqual(
                json.loads(status_path.read_text(encoding="utf-8")),
                {"status": "cancelled", "run_id": "run1", "step": 12,
                 "total_steps": 100, "epoch": 3},
            )
            self.assertEqual(list(Path(directory).iterdir()), [status_path])

    def test_terminal_event_persists_status_before_writing_terminal_json(self):
        with tempfile.TemporaryDirectory() as directory:
            status_path = Path(directory) / ".run1.status.json"
            env = {
                train_events.STATUS_FILE_ENV_VAR: str(status_path),
                "MAPPERATORINATOR_RUN_ID": "run1",
            }
            stream = io.StringIO()
            emitter = train_events.TrainingEventEmitter(True, stream=stream, clock=lambda: FIXED_CLOCK)
            with unittest.mock.patch.dict(os.environ, env, clear=True):
                self.assertTrue(emitter.emit_terminal("cancelled", step=12, total_steps=100, epoch=3))
            event = json.loads(stream.getvalue())
            self.assertEqual(event["stage"], "cancelled")
            self.assertEqual(json.loads(status_path.read_text(encoding="utf-8"))["status"], "cancelled")

    def test_terminal_event_rejects_non_terminal_stage(self):
        emitter, _stream = self.make_emitter()
        with self.assertRaisesRegex(ValueError, "Terminal status"):
            emitter.emit_terminal("train_step")

    def test_current_telemetry_survives_disconnect_and_terminal_merge(self):
        with tempfile.TemporaryDirectory() as directory:
            status_path = Path(directory) / ".run1.status.json"
            started_at = "2026-01-01T00:00:00Z"
            status_path.write_text(json.dumps({"status": "running", "run_id": "run1", "started_at": started_at}))
            env = {train_events.STATUS_FILE_ENV_VAR: str(status_path), "MAPPERATORINATOR_RUN_ID": "run1"}

            class BrokenStream:
                def write(stream, text):
                    self.assertTrue(status_path.is_file())
                    raise BrokenPipeError("disconnected")

                def flush(stream):
                    raise AssertionError("write already failed")

            emitter = train_events.TrainingEventEmitter(True, stream=BrokenStream(), clock=lambda: FIXED_CLOCK)
            with unittest.mock.patch.dict(os.environ, env, clear=True):
                self.assertFalse(emitter.emit("train_step", step=12, total_steps=100, metrics={"train/loss": .25}))
                self.assertFalse(emitter.emit("eval", step=12, metrics={"test/loss": .3}))
                self.assertFalse(emitter.emit("checkpoint", step=12,
                                              checkpoint_path="/runs/run1/checkpoint", lora_path="/runs/run1/checkpoint/lora"))
                self.assertFalse(emitter.emit_terminal("cancelled", step=12))
            record = json.loads(status_path.read_text())
            self.assertEqual(record["status"], "cancelled")
            self.assertEqual(record["started_at"], started_at)
            self.assertEqual(record["step"], 12)
            self.assertEqual(record["total_steps"], 100)
            self.assertEqual(record["metrics"], {"train/loss": .25, "test/loss": .3})
            self.assertEqual(record["lora_path"], "/runs/run1/checkpoint/lora")
            self.assertEqual(record["checkpoint_path"], "/runs/run1/checkpoint")
            self.assertEqual(record["updated_at"], _expected_timestamp())

    def test_broken_flush_cannot_abort_training_events(self):
        class BrokenFlush(io.StringIO):
            def flush(self):
                raise OSError("stream unavailable")

        emitter = train_events.TrainingEventEmitter(True, stream=BrokenFlush())
        with unittest.mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(emitter.emit("train_step", step=1))

    def test_status_write_is_noop_for_standalone_runs(self):
        self.assertFalse(train_events.save_training_status("completed", env={}))


class StandaloneImportTests(unittest.TestCase):
    def test_module_imports_without_torch_heavy_dependencies(self):
        code = (
            "import importlib.util, sys\n"
            "spec = importlib.util.spec_from_file_location('train_events_isolated', sys.argv[1])\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "heavy = {'torch', 'accelerate', 'wandb', 'datasets', 'transformers', 'omegaconf'}\n"
            "loaded = heavy & set(sys.modules)\n"
            "assert not loaded, loaded\n"
            "stream = __import__('io').StringIO()\n"
            "emitter = module.TrainingEventEmitter(True, stream=stream, clock=lambda: 0.0)\n"
            "assert emitter.emit('train_start', step=1, total_steps=2)\n"
            "print('OK')\n"
        )
        result = subprocess.run(
            [sys.executable, "-I", "-c", code, str(MODULE_PATH)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
