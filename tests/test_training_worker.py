"""Local tests for worker startup, detached logs, and finalization contracts."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from desktop import training_worker

REPO_ROOT = Path(__file__).resolve().parents[1]


class WorkerStartupTests(unittest.TestCase):
    def test_direct_script_bootstraps_repo_imports_under_isolated_python(self):
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "desktop" / "training_worker.py"), "--help"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--request", result.stdout)
        self.assertIn("--run-id", result.stdout)

    def test_target_dataset_path_takes_precedence_over_legacy_field(self):
        self.assertEqual(training_worker._request_dataset_path({
            "dataset_path": "/legacy/dataset", "target_dataset_path": "/runtime/dataset",
        }), "/runtime/dataset")

    def test_hydra_log_relative_paths_resolve_before_chdir(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(training_worker, "REPOSITORY_ROOT", root):
                self.assertEqual(training_worker._absolute_or_repo_path("../../../datasets/tags.json"),
                                 str(root / "datasets" / "tags.json"))
                (root / "local-model").mkdir()
                self.assertEqual(training_worker._absolute_or_repo_path("local-model"), str(root / "local-model"))
                self.assertEqual(training_worker._absolute_or_repo_path("owner/model"), "owner/model")
                self.assertEqual(training_worker._absolute_or_repo_path(str(root / "absolute")), str(root / "absolute"))
                self.assertIsNone(training_worker._absolute_or_repo_path(None))

    def test_already_detached_worker_does_not_call_setsid(self):
        for leader in (True, False):
            with self.subTest(leader=leader), \
                    patch.object(training_worker.os, "name", "posix"), \
                    patch.object(training_worker.os, "getpid", return_value=123), \
                    patch.object(training_worker.os, "getpgrp", return_value=123 if leader else 122, create=True), \
                    patch.object(training_worker.os, "setsid", create=True) as setsid, \
                    patch.object(training_worker.signal, "SIGHUP", 1, create=True), \
                    patch.object(training_worker.signal, "signal") as signal_handler:
                training_worker._detach_session()
                self.assertEqual(setsid.call_count, 0 if leader else 1)
                signal_handler.assert_called_once()


class FakeOmegaConf:
    @staticmethod
    def save(config, path, resolve=True):
        Path(path).write_text("resolved", encoding="utf-8")

    @staticmethod
    def to_object(config):
        return config


class BrokenStream:
    def write(self, text):
        raise BrokenPipeError("desktop disconnected")

    def flush(self):
        raise BrokenPipeError("desktop disconnected")


class BestEffortTeeTests(unittest.TestCase):
    def test_write_and_flush_hold_stream_reference_when_forwarding_is_detached(self):
        class DetachingTee(training_worker._BestEffortTee):
            def __getattribute__(self, name):
                value = super().__getattribute__(name)
                if name == "stream":
                    object.__setattr__(self, "stream", None)
                return value

        for method in ("write", "flush"):
            for broken in (False, True):
                with self.subTest(method=method, broken=broken):
                    log = io.StringIO()
                    stream = BrokenStream() if broken else io.StringIO()
                    tee = DetachingTee(log, stream)
                    if method == "write":
                        self.assertEqual(tee.write("durable log"), len("durable log"))
                        self.assertEqual(log.getvalue(), "durable log")
                        if not broken:
                            self.assertEqual(stream.getvalue(), "durable log")
                    else:
                        tee.flush()
                    self.assertIsNone(tee.stream)
                    self.assertEqual(tee.write(" after disconnect"), len(" after disconnect"))
                    tee.flush()
                    self.assertTrue(log.getvalue().endswith(" after disconnect"))


class WorkerFinalizationTests(unittest.TestCase):
    def run_fake(self, run_dir, trainer, *, stream=None):
        request = {"preset": "lora_v32", "config": {}, "dataset_path": "/runtime/dataset",
                   "run_dir": str(run_dir), "wandb_mode": "offline"}
        stream = stream if stream is not None else io.StringIO()
        with patch.object(training_worker, "_load_request", return_value=request), \
                patch.object(training_worker, "_compose", return_value=(SimpleNamespace(run_training=trainer), {}, FakeOmegaConf)), \
                patch.object(training_worker.os, "chdir"), \
                patch.object(training_worker, "_detach_session"), \
                patch.dict(os.environ), \
                contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            return training_worker.run("-", "run-1")

    def test_status_is_saved_before_worker_terminal_event(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            terminal_events = []
            real_emit = training_worker.emit

            def observe_terminal(event, **values):
                if event in {"completed", "cancelled", "failed"}:
                    status = json.loads((run_dir / ".run-1.status.json").read_text(encoding="utf-8"))
                    self.assertEqual(status["status"], event)
                    self.assertIn("started_at", status)
                    terminal_events.append(event)
                real_emit(event, **values)

            with patch.object(training_worker, "emit", side_effect=observe_terminal):
                self.assertEqual(self.run_fake(run_dir, lambda config: "cancelled"), 0)
            self.assertEqual(terminal_events, ["cancelled"])
            self.assertTrue((run_dir / "resolved-config.yaml").is_file())
            self.assertFalse((run_dir / ".run-1.pid").exists())

    def test_training_and_target_log_survive_broken_stdout_and_stderr(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"

            def trainer(config):
                print("optimizer step completed", flush=True)
                print("diagnostic", file=sys.stderr, flush=True)
                return "completed"

            self.assertEqual(self.run_fake(run_dir, trainer, stream=BrokenStream()), 0)
            log = (run_dir / "worker.log").read_text(encoding="utf-8")
            self.assertIn("optimizer step completed", log)
            self.assertIn("diagnostic", log)
            self.assertEqual(json.loads((run_dir / ".run-1.status.json").read_text())["status"], "completed")

    def test_real_subprocess_survives_closed_output_pipes_and_logs_native_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"
            code = (
                "import os,sys,time\n"
                "from pathlib import Path\n"
                "from types import SimpleNamespace\n"
                "sys.path.insert(0,sys.argv[1])\n"
                "from desktop import training_worker as worker\n"
                "run_dir=Path(sys.argv[2])\n"
                "worker._load_request=lambda _:dict(preset='lora_v32',dataset_path='/dataset',run_dir=str(run_dir))\n"
                "omega=SimpleNamespace(save=lambda config,path,resolve:Path(path).write_text('resolved'),to_object=lambda config:config)\n"
                "def train(config):\n"
                "    time.sleep(.1)\n"
                "    os.write(1,b'native stdout survives\\n'); os.write(2,b'native stderr survives\\n')\n"
                "    print('python stdout survives',flush=True)\n"
                "    print('python stderr survives',file=sys.stderr,flush=True)\n"
                "    return 'completed'\n"
                "worker._compose=lambda request:(SimpleNamespace(run_training=train),{},omega)\n"
                "raise SystemExit(worker.run('-', 'run-1'))\n"
            )
            process = subprocess.Popen([sys.executable, "-c", code, str(REPO_ROOT), str(run_dir)],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=REPO_ROOT)
            process.stdout.close()
            process.stderr.close()
            try:
                code = process.wait(timeout=30)
                self.assertEqual(code, 0, (run_dir / "worker.log").read_text(encoding="utf-8"))
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)
            status = json.loads((run_dir / ".run-1.status.json").read_text())
            self.assertEqual(status["status"], "completed")
            log = (run_dir / "worker.log").read_text(encoding="utf-8")
            for message in ("native stdout survives", "native stderr survives", "python stdout survives", "python stderr survives"):
                self.assertIn(message, log)

    def test_failed_status_is_written_before_traceback_even_when_traceback_pipe_breaks(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run"

            def trainer(config):
                raise RuntimeError("synthetic training failure")

            def broken_traceback():
                status = json.loads((run_dir / ".run-1.status.json").read_text())
                self.assertEqual(status["status"], "failed")
                self.assertEqual(status["error"], "synthetic training failure")
                raise BrokenPipeError("stderr lost")

            with patch.object(training_worker.traceback, "print_exc", side_effect=broken_traceback):
                self.assertEqual(self.run_fake(run_dir, trainer, stream=BrokenStream()), 1)
            self.assertFalse((run_dir / ".run-1.pid").exists())


if __name__ == "__main__":
    unittest.main()
