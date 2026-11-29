"""Local tests for worker startup and run-finalization contracts."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from desktop import training_worker

REPO_ROOT = Path(__file__).resolve().parents[1]


class WorkerStartupTests(unittest.TestCase):
    def test_direct_script_bootstraps_repo_imports_under_isolated_python(self):
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "desktop" / "training_worker.py"), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--request", result.stdout)
        self.assertIn("--run-id", result.stdout)

    def test_target_dataset_path_takes_precedence_over_legacy_field(self):
        self.assertEqual(
            training_worker._request_dataset_path({
                "dataset_path": "/legacy/dataset",
                "target_dataset_path": "/runtime/dataset",
            }),
            "/runtime/dataset",
        )


class WorkerFinalizationTests(unittest.TestCase):
    def test_status_is_saved_before_worker_terminal_event(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            request = {
                "preset": "lora_v32",
                "config": {},
                "dataset_path": "/runtime/dataset",
                "run_dir": str(run_dir),
                "wandb_mode": "offline",
            }
            fake_trainer = type("Trainer", (), {
                "run_training": staticmethod(lambda config: "cancelled"),
            })()

            class FakeOmegaConf:
                @staticmethod
                def save(config, path, resolve=True):
                    Path(path).write_text("resolved", encoding="utf-8")

                @staticmethod
                def to_object(config):
                    return config

            terminal_events = []
            real_emit = training_worker.emit

            def observe_terminal(event, **values):
                if event in {"completed", "cancelled", "failed"}:
                    status = json.loads((run_dir / ".run-1.status.json").read_text(encoding="utf-8"))
                    self.assertEqual(status["status"], event)
                    terminal_events.append(event)
                real_emit(event, **values)

            with patch.object(training_worker, "_load_request", return_value=request), \
                    patch.object(training_worker, "_compose", return_value=(fake_trainer, {}, FakeOmegaConf)), \
                    patch.object(training_worker, "emit", side_effect=observe_terminal), \
                    patch.object(training_worker.os, "chdir"), \
                    patch.object(training_worker.os, "setsid", create=True), \
                    contextlib.redirect_stdout(io.StringIO()):
                result = training_worker.run("-", "run-1")

            self.assertEqual(result, 0)
            self.assertEqual(terminal_events, ["cancelled"])
            self.assertTrue((run_dir / "resolved-config.yaml").is_file())
            self.assertFalse((run_dir / ".run-1.pid").exists())


if __name__ == "__main__":
    unittest.main()
