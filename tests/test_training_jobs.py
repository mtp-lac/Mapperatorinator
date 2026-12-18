"""Synthetic Qt controller tests: no trainer, network, models, or Docker engine."""

from contextlib import ExitStack
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
import threading
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEventLoop, QObject, QTimer
from PyQt6.QtWidgets import QApplication

from desktop.core import ROOT
from desktop import training_backends as backends
from desktop.training_core import load_training_settings
from desktop.training_jobs import DatasetImportJob, TrainingJob


APP = QApplication.instance() or QApplication([])


def wait_until(predicate, timeout=10000):
    if predicate():
        return True
    loop = QEventLoop()
    poll = QTimer()
    poll.setInterval(5)
    poll.timeout.connect(lambda: loop.quit() if predicate() else None)
    deadline = QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    poll.start()
    deadline.start(timeout)
    loop.exec()
    poll.stop()
    deadline.stop()
    return bool(predicate())


def python_command(script, *, env=None):
    return backends.Command(sys.executable, ("-u", "-c", script), env=env)


class TrainingJobTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="training jobs 音楽 ")
        self.root = Path(self.directory.name)
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        (self.dataset / "metadata.parquet").touch()
        self.job = TrainingJob()
        self.outputs, self.events, self.stages, self.results = [], [], [], []
        self.stop_failures = []
        self.job.output.connect(self.outputs.append)
        self.job.progress.connect(self.events.append)
        self.job.stage.connect(self.stages.append)
        self.job.finished.connect(lambda *result: self.results.append(result))
        self.job.stop_request_failed.connect(self.stop_failures.append)
        self.stack = ExitStack()

    def tearDown(self):
        if self.job.running:
            if isinstance(self.job._target, backends.LocalTarget):
                self.job.cancel(force=True)
            else:
                self.job.shutdown()
            self.assertTrue(wait_until(lambda: not self.job.running))
        self.assertTrue(wait_until(lambda: not self.job._controls))
        self.stack.close()
        self.job.deleteLater()
        APP.processEvents()
        self.directory.cleanup()

    def settings(self, **changes):
        values = load_training_settings({
            "python_path": sys.executable, "dataset_path": str(self.dataset),
            "run_output": str(self.root / "run output"), "run_name": "音楽-test",
            "config_yaml": "enable_lora: true\noptim:\n  total_steps: 3\n",
        })
        values.update(changes)
        return values

    def synthetic_worker(self, script, *, preparation=()):
        self.stack.enter_context(patch.object(self.job, "_preparation_commands", return_value=list(preparation)))
        def build(target, run_id, stop_file):
            # The trailing exec token lets the controller add Docker environment flags
            # as harmless script argv while the actual process is still local Python.
            return backends.Command(sys.executable, ("-u", "-c", script, "exec"), env={
                "TORII_TRAIN_STOP_FILE": str(stop_file), "MAPPERATORINATOR_RUN_ID": run_id,
            })
        return self.stack.enter_context(patch("desktop.training_jobs.backends.worker_launch_command", side_effect=build))

    def finish(self):
        self.assertTrue(wait_until(lambda: bool(self.results)), "Synthetic worker did not finish")
        self.assertFalse(self.job.running)
        self.assertIsNone(self.job.process)
        self.assertEqual(len(self.results), 1)

    def test_async_chain_streams_all_event_formats_unicode_and_request_stdin(self):
        script = (
            "import json,sys,time,os\n"
            "request=json.load(sys.stdin)\n"
            "print('request='+json.dumps(request,ensure_ascii=False),flush=True)\n"
            "print('runtime='+os.environ['PYTHONUTF8']+':'+os.environ['WANDB_MODE'],flush=True)\n"
            "raw='音楽 ready\\r'.encode('utf-8')\n"
            "sys.stdout.buffer.write(raw[:1]); sys.stdout.flush(); time.sleep(.03)\n"
            "sys.stdout.buffer.write(raw[1:]); sys.stdout.flush()\n"
            "print('MAPPERATORINATOR_TRAIN_EVENT '+json.dumps({'event':'started'}),flush=True)\n"
            "print('MAPPERATORINATOR_TRAIN_EVENT '+json.dumps({'event':'preflight_warning','message':'using the fitted dataset range'}),flush=True)\n"
            "print(json.dumps({'stage':'train_step','step':2,'total_steps':3,'metrics':{'train/loss':.2}}),flush=True)\n"
            "print('TORII_TRAIN_EVENT '+json.dumps({'stage':'checkpoint','checkpoint_path':'checkpoint/lora'}),flush=True)\n"
            "print('MAPPERATORINATOR_TRAIN_EVENT {bad-json',flush=True)\n"
            "print('MAPPERATORINATOR_TRAIN_EVENT '+json.dumps({'event':'completed'}),flush=True)\n"
        )
        prep = [("Synthetic preparation", python_command("import time; time.sleep(.1); print('probe ready')"), True)]
        self.synthetic_worker(script, preparation=prep)
        ticks = []
        heartbeat = QTimer()
        heartbeat.setInterval(5)
        heartbeat.timeout.connect(lambda: ticks.append(True))
        heartbeat.start()
        self.job.start(self.settings())
        self.assertTrue(self.job.running)
        self.assertIsNone(self.job.process, "Start must yield to Qt before spawning preparation")
        self.finish()
        heartbeat.stop()
        self.assertGreater(len(ticks), 2)
        self.assertEqual(self.results[0][0], "completed")
        self.assertIn("音楽 ready", self.outputs)
        self.assertIn("probe ready", self.outputs)
        self.assertIn("runtime=1:offline", self.outputs)
        self.assertEqual([e.get("event", e.get("stage")) for e in self.events], ["started", "preflight_warning", "train_step", "checkpoint", "completed"])
        self.assertIn("Warning: using the fitted dataset range", self.outputs)
        self.assertEqual(self.events[2]["metrics"], {"train/loss": .2})
        self.assertIn("MAPPERATORINATOR_TRAIN_EVENT {bad-json", self.outputs)
        self.assertIn("Saving checkpoint", self.stages)
        request = json.loads((self.job.run_dir / "request.json").read_text(encoding="utf-8"))
        streamed = json.loads(next(line[8:] for line in self.outputs if line.startswith("request=")))
        self.assertEqual(streamed, request)
        self.assertEqual(request["run_dir"], str(self.job.run_dir))
        self.assertEqual(request["dataset_path"], str(self.dataset.resolve()))
        self.assertIn("音楽-test-", self.job.run_dir.name)
        log = self.job.log_path.read_text(encoding="utf-8")
        self.assertIn("音楽 ready", log)
        self.assertIn('"train/loss": 0.2', log)
        self.assertEqual(json.loads((self.job.run_dir / "status.json").read_text(encoding="utf-8"))["status"], "completed")

    def test_required_probe_failure_prevents_worker_launch(self):
        worker = self.synthetic_worker("raise AssertionError('must not launch')", preparation=[
            ("Dependencies", python_command("import sys; print('missing dependency'); sys.exit(5)"), True),
        ])
        self.job.start(self.settings())
        self.finish()
        self.assertEqual(self.results[0][0], "failed")
        self.assertIn("5", self.results[0][1])
        self.assertIn("missing dependency", self.outputs)
        worker.assert_not_called()

    def test_accelerator_probe_is_informational(self):
        self.synthetic_worker("import json,sys; json.load(sys.stdin); print('MAPPERATORINATOR_TRAIN_EVENT {\"event\":\"completed\"}')", preparation=[
            ("GPU", python_command("import sys; print('cuda_available=False'); sys.exit(1)"), False),
        ])
        self.job.start(self.settings())
        self.finish()
        self.assertEqual(self.results[0][0], "completed")
        self.assertIn("cuda_available=False", self.outputs)

    def test_failed_to_start_and_partial_stderr_are_reported(self):
        self.synthetic_worker("pass", preparation=[
            ("Interpreter", backends.Command(str(self.root / "missing-python")), True),
        ])
        self.job.start(self.settings())
        self.finish()
        self.assertEqual(self.results[0][0], "failed")
        self.assertIn("Could not start", self.results[0][1])

    def test_worker_nonzero_exit_flushes_stderr_without_newline(self):
        self.synthetic_worker("import sys,json; json.load(sys.stdin); sys.stderr.write('partial diagnostic'); sys.exit(7)")
        self.job.start(self.settings())
        self.finish()
        self.assertEqual(self.results[0][0], "failed")
        self.assertIn("7", self.results[0][1])
        self.assertIn("partial diagnostic", self.outputs)
        self.assertIn("partial diagnostic", self.job.log_path.read_text(encoding="utf-8"))

    def test_local_zero_exit_without_completion_is_failure(self):
        self.synthetic_worker("import json,sys; json.load(sys.stdin); print('finished with no event')")
        self.job.start(self.settings())
        self.finish()
        self.assertEqual(self.results[0][0], "failed")

    def test_worker_failure_payload_is_preserved(self):
        self.synthetic_worker("import json,sys; json.load(sys.stdin); print('MAPPERATORINATOR_TRAIN_EVENT '+json.dumps({'event':'failed','error':'bad checkpoint'})); sys.exit(1)")
        self.job.start(self.settings())
        self.finish()
        self.assertEqual(self.results[0], ("failed", "bad checkpoint"))

    def test_preparation_cancel_terminates_only_preparation(self):
        worker = self.synthetic_worker("pass", preparation=[
            ("Preparing", python_command("import time; print('preparing',flush=True); time.sleep(60)"), True),
        ])
        cancel = self.stack.enter_context(patch("desktop.training_jobs.backends.cancel_command"))
        self.job.start(self.settings())
        self.assertTrue(wait_until(lambda: "preparing" in self.outputs))
        self.job.cancel()
        self.finish()
        self.assertEqual(self.results[0][0], "cancelled")
        worker.assert_not_called()
        cancel.assert_not_called()
        self.assertFalse((self.job.run_dir / f".{self.job.run_id}.stop").exists())

    def test_local_cancel_uses_run_stop_file_and_waits_for_checkpoint(self):
        self.synthetic_worker(
            "import json,sys,time,pathlib,os\n"
            "json.load(sys.stdin)\n"
            "print('ready',flush=True)\n"
            "stop=pathlib.Path(os.environ['TORII_TRAIN_STOP_FILE'])\n"
            "while not stop.exists(): time.sleep(.01)\n"
            "print('MAPPERATORINATOR_TRAIN_EVENT '+json.dumps({'event':'cancelled','checkpoint_path':'safe-checkpoint'}),flush=True)\n"
        )
        self.job.start(self.settings())
        self.assertTrue(wait_until(lambda: "ready" in self.outputs))
        self.job.cancel()
        self.finish()
        self.assertTrue((self.job.run_dir / f".{self.job.run_id}.stop").is_file())
        self.assertEqual(self.results[0][0], "cancelled")
        self.assertEqual(self.events[-1]["checkpoint_path"], str(self.job.run_dir / "safe-checkpoint"))

    def test_stop_does_not_auto_force_and_explicit_force_is_asynchronous(self):
        self.synthetic_worker("import json,sys,time; json.load(sys.stdin); print('ready',flush=True); time.sleep(60)")
        self.job.start(self.settings())
        self.assertTrue(wait_until(lambda: "ready" in self.outputs))
        self.job.cancel()
        loop = QEventLoop()
        QTimer.singleShot(3300, loop.quit)
        loop.exec()
        self.assertTrue(self.job.running)
        self.assertIsNotNone(self.job.process)
        started = time.monotonic()
        self.job.cancel(force=True)
        self.assertLess(time.monotonic() - started, .5)
        self.finish()
        self.assertEqual(self.results[0][0], "cancelled")
        self.assertIn("force-stopped", self.results[0][1])

    def test_failed_cooperative_stop_clears_latch_and_allows_retry_without_duplicates(self):
        self.synthetic_worker("import json,sys,time; json.load(sys.stdin); print('ready',flush=True); time.sleep(60)")
        cancel = self.stack.enter_context(patch("desktop.training_jobs.backends.cancel_command"))
        control_commands = iter([
            python_command("import sys; sys.exit(3)"),
            python_command("print('retry stop')"),
        ])
        def control_command(*args, **kwargs):
            try:
                return next(control_commands)
            except StopIteration:
                return backends.cancel_command(*args, **kwargs)
        cancel.side_effect = control_command
        self.job.start(self.settings(backend="docker_container", container_name="trainer", target_dataset_path="/datasets/ready"))
        self.assertTrue(wait_until(lambda: "ready" in self.outputs))
        self.job.cancel()
        self.job.cancel()
        self.assertTrue(wait_until(lambda: not self.job._controls))
        self.assertTrue(self.job.running)
        self.assertFalse(self.job._cancel_requested)
        self.assertEqual(cancel.call_count, 1)
        self.assertTrue(self.stop_failures)
        self.job.cancel()
        self.assertTrue(wait_until(lambda: not self.job._controls))
        self.assertEqual(cancel.call_count, 2)
        self.assertTrue(self.job.running)
        self.job.shutdown()
        self.finish()
        self.assertEqual(self.results[0][0], "unknown")

    def test_failed_to_start_stop_command_emits_failure_and_can_retry(self):
        self.synthetic_worker("import json,sys,time; json.load(sys.stdin); print('ready',flush=True); time.sleep(60)")
        cancel = self.stack.enter_context(patch("desktop.training_jobs.backends.cancel_command"))
        control_commands = iter([
            backends.Command(str(self.root / "missing-stop-command")),
            python_command("print('retry stop')"),
        ])
        def control_command(*args, **kwargs):
            try:
                return next(control_commands)
            except StopIteration:
                return backends.cancel_command(*args, **kwargs)
        cancel.side_effect = control_command
        self.job.start(self.settings(backend="docker_container", container_name="trainer", target_dataset_path="/datasets/ready"))
        self.assertTrue(wait_until(lambda: "ready" in self.outputs))
        self.job.cancel()
        self.assertTrue(wait_until(lambda: not self.job._controls))
        self.assertTrue(self.stop_failures)
        self.assertIn("Could not start", " ".join(self.outputs))
        self.assertFalse(self.job._cancel_requested)
        self.job.cancel()
        self.assertTrue(wait_until(lambda: not self.job._controls))
        self.assertEqual(cancel.call_count, 2)
        self.job.shutdown()
        self.finish()

    def test_container_disconnect_reconciles_authoritative_completion(self):
        self.synthetic_worker("import json,sys; json.load(sys.stdin); print(json.dumps({'stage':'completed','step':3,'total_steps':3})); sys.exit(0)")
        status = self.stack.enter_context(patch("desktop.training_jobs.backends.status_command"))
        status.return_value = python_command(
            "import json; print(json.dumps({'status':'completed','status_present':True,'status_valid':True,'process_alive':False,'scan_complete':True,'message':'Recovered completion'}))"
        )
        self.job.start(self.settings(backend="docker_remote", docker_context="gpu-lab", container_name="trainer", target_dataset_path="/datasets/ready"))
        self.finish()
        self.assertEqual(self.results[0], ("completed", "Recovered completion"))
        self.assertTrue(any("Target status: completed" in output for output in self.outputs))
        self.assertGreaterEqual(status.call_count, 2)
        self.assertIsNotNone(self.job.target_run_dir)
        record = json.loads((self.job.run_dir / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["target_run_dir"], self.job.target_run_dir)

    def test_terminal_status_recovers_despite_incomplete_process_scan(self):
        self.synthetic_worker(
            "import json,sys; json.load(sys.stdin); print('connection lost'); sys.exit(9)")
        status = self.stack.enter_context(patch("desktop.training_jobs.backends.status_command"))
        status.return_value = python_command(
            "import json; print(json.dumps({'status':'completed','status_present':True,'status_valid':True,'process_alive':False,'scan_complete':False,'scan_errors':1,'message':'Recovered completion'}))"
        )
        self.job.start(self.settings(backend="docker_remote", docker_context="gpu-lab", container_name="trainer", target_dataset_path="/datasets/ready"))
        self.finish()
        self.assertEqual(self.results[0], ("completed", "Recovered completion"))
        self.assertGreaterEqual(status.call_count, 1)

    def test_explicit_remote_paths_and_worker_completion(self):
        self.synthetic_worker("import json,sys; r=json.load(sys.stdin); print('MAPPERATORINATOR_TRAIN_EVENT '+json.dumps({'event':'completed','run_id':r['run_id']}))")
        self.job.start(self.settings(backend="docker_container", container_name="trainer", target_dataset_path="/data/custom dataset", target_run_output="/runs/custom output"))
        self.finish()
        self.assertEqual(self.results[0][0], "completed")
        request = json.loads((self.job.run_dir / "request.json").read_text(encoding="utf-8"))
        self.assertEqual(request["dataset_path"], "/data/custom dataset")
        self.assertEqual(request["run_dir"], str(PurePosixPath("/runs/custom output", self.job.run_dir.name)))
        self.assertNotEqual(request["run_dir"], str(self.job.run_dir))

    def test_existing_container_requires_explicit_dataset_before_creating_run(self):
        with self.assertRaisesRegex(ValueError, "target dataset"):
            self.job.start(self.settings(backend="docker_container", container_name="trainer"))
        self.assertFalse(self.job.running)
        self.assertFalse((self.root / "run output").exists())

    def test_compose_maps_dataset_using_environment_without_staging(self):
        self.stack.enter_context(patch.dict(os.environ, {"DATASETS_DIR": str(self.root)}))
        self.stack.enter_context(patch.object(self.job, "_preparation_commands", return_value=[]))
        self.job.start(self.settings(backend="docker_compose"))
        request = json.loads((self.job.run_dir / "request.json").read_text(encoding="utf-8"))
        self.assertEqual(request["dataset_path"], "/workspace/datasets/dataset")
        self.assertEqual(request["run_dir"], "/workspace/datasets/run output/" + self.job.run_dir.name)
        self.job.cancel()
        self.finish()
        self.assertFalse(self.job._worker_launched)

    def test_shutdown_detaches_container_without_requesting_stop(self):
        self.synthetic_worker("import json,sys,time; json.load(sys.stdin); print('ready',flush=True); time.sleep(60)")
        cancel = self.stack.enter_context(patch("desktop.training_jobs.backends.cancel_command", wraps=backends.cancel_command))
        self.job.start(self.settings(backend="docker_remote", container_name="trainer", target_dataset_path="/datasets/ready"))
        self.assertTrue(wait_until(lambda: "ready" in self.outputs))
        started = time.monotonic()
        self.job.shutdown()
        self.assertLess(time.monotonic() - started, .5)
        self.finish()
        self.assertEqual(self.results[0][0], "unknown")
        # Builders are used only to print recovery guidance, never executed.
        self.assertFalse(self.job._controls)
        self.assertTrue(all(not call.kwargs.get("force") for call in cancel.call_args_list))

    def test_container_cancel_commands_are_run_scoped_and_force_is_explicit(self):
        marker = self.root / "container cancelled"
        self.synthetic_worker(
            "import json,sys,time,pathlib\n"
            "json.load(sys.stdin)\n"
            "print('ready',flush=True)\n"
            f"marker=pathlib.Path({str(marker)!r})\n"
            "while not marker.exists(): time.sleep(.01)\n"
            "print('MAPPERATORINATOR_TRAIN_EVENT {\"event\":\"cancelled\"}',flush=True)\n"
        )
        def command(target, run_id, *, force=False):
            self.assertEqual(target.container, "trainer")
            self.assertEqual(run_id, self.job.run_id)
            script = f"from pathlib import Path; Path({str(marker)!r}).touch()" if force else "print('stop requested')"
            return python_command(script)
        cancel = self.stack.enter_context(patch("desktop.training_jobs.backends.cancel_command", side_effect=command))
        self.stack.enter_context(patch("desktop.training_jobs.backends.status_command", return_value=python_command(
            "import json; print(json.dumps({'status':'cancelled','status_valid':True,'process_alive':False,'scan_complete':True}))")))
        self.job.start(self.settings(backend="docker_container", container_name="trainer", target_dataset_path="/datasets/ready"))
        self.assertTrue(wait_until(lambda: "ready" in self.outputs))
        self.job.cancel()
        self.assertTrue(wait_until(lambda: not self.job._controls))
        self.assertTrue(self.job.running)
        self.assertIsNotNone(self.job.process)
        self.job.cancel(force=True)
        self.finish()
        self.assertEqual(self.results[0][0], "cancelled")
        self.assertEqual([call.kwargs["force"] for call in cancel.call_args_list if "force" in call.kwargs], [False, True])

    def test_container_disconnect_keeps_busy_when_status_contact_is_lost(self):
        self.synthetic_worker("import json,sys; json.load(sys.stdin); print('connection lost'); sys.exit(9)")
        status = self.stack.enter_context(patch("desktop.training_jobs.backends.status_command"))
        status.return_value = python_command("import sys; sys.exit(9)")
        self.job.start(self.settings(backend="docker_container", container_name="trainer", target_dataset_path="/datasets/ready"))
        self.assertTrue(wait_until(lambda: self.job._reconciling))
        self.assertTrue(self.job.running)
        self.assertFalse(self.results)
        self.assertTrue(any("keeping the run busy" in output.lower() for output in self.outputs))
        self.job.shutdown()
        self.finish()
        self.assertEqual(self.results[0][0], "unknown")
        self.assertGreaterEqual(status.call_count, 1)
        self.assertIn("connection lost", self.job.log_path.read_text(encoding="utf-8"))

    def test_preparation_builds_compose_python_dependency_and_dataset_probes(self):
        self.job.start(self.settings(backend="docker_compose", target_dataset_path="/already/there"))
        commands = self.job._queue
        self.assertIn("up", commands[0][1].args)
        self.assertTrue(any("Checking training dependencies" == label for label, _command, _required in commands))
        self.assertTrue(any("/already/there" in command.args for _label, command, _required in commands))
        self.assertEqual(commands[-1][0], "Checking accelerator availability")
        self.assertFalse(commands[-1][2])
        self.assertFalse(any("cp" in command.args for _label, command, _required in commands))
        self.job.cancel()
        self.finish()

    def test_recover_attaches_unresolved_container_record_and_reconciles(self):
        output_root = self.root / "run output"
        run_dir = output_root / "recovered-run"
        run_dir.mkdir(parents=True)
        settings = self.settings(
            backend="docker_remote", docker_context="gpu-lab", container_name="trainer",
            target_dataset_path="/datasets/ready",
        )
        run_id = "run-recovered"
        target_run_dir = "/runs/recovered-run"
        (run_dir / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        (run_dir / "request.json").write_text(json.dumps({
            "run_id": run_id, "preset": settings["preset"], "config": {},
            "dataset_path": "/datasets/ready", "run_dir": target_run_dir,
            "wandb_mode": "offline",
        }), encoding="utf-8")
        (run_dir / "status.json").write_text(json.dumps({
            "status": "unknown", "run_id": run_id, "target_run_dir": target_run_dir,
            "backend": settings["backend"],
        }), encoding="utf-8")
        (run_dir / "stdout.log").write_text("old output\n", encoding="utf-8")
        status = self.stack.enter_context(patch("desktop.training_jobs.backends.status_command"))
        status.return_value = python_command(
            "import json; print(json.dumps({'status':'completed','status_present':True,'status_valid':True,'process_alive':False,'scan_complete':True,'message':'Recovered result'}))"
        )
        self.assertTrue(self.job.recover(output_root))
        self.assertTrue(self.job.running)
        self.assertEqual(self.job.run_id, run_id)
        self.assertEqual(self.job.target_run_dir, target_run_dir)
        self.assertEqual(self.job._target.container, "trainer")
        self.finish()
        self.assertEqual(self.results[0], ("completed", "Recovered result"))
        self.assertTrue(any("Recovered unresolved container run" in output for output in self.outputs))
        self.assertGreaterEqual(status.call_count, 2)

    def test_recover_skips_preparing_and_completed_records(self):
        output_root = self.root / "run output"
        settings = self.settings(backend="docker_container", container_name="trainer", target_dataset_path="/datasets/ready")
        for name, state in (("preparing", "preparing"), ("completed", "completed")):
            run_dir = output_root / name
            run_dir.mkdir(parents=True)
            (run_dir / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
            (run_dir / "request.json").write_text(json.dumps({"run_id": "run-" + name, "run_dir": "/runs/" + name}), encoding="utf-8")
            (run_dir / "status.json").write_text(json.dumps({"status": state, "run_id": "run-" + name}), encoding="utf-8")
        self.assertFalse(self.job.recover(output_root))
        self.assertFalse(self.job.running)
    def test_checkpoint_paths_map_compose_mounts_and_prefer_lora_in_log(self):
        self.stack.enter_context(patch.dict(os.environ, {"DATASETS_DIR": str(self.root)}))
        self.synthetic_worker(
            "import json,sys; r=json.load(sys.stdin); "
            "print(json.dumps({'stage':'checkpoint','checkpoint_path':r['run_dir']+'/checkpoints/checkpoint_0',"
            "'lora_path':'checkpoints/checkpoint_0/lora'}),flush=True); "
            "print('MAPPERATORINATOR_TRAIN_EVENT {\"event\":\"completed\"}',flush=True)"
        )
        self.job.start(self.settings(backend="docker_compose"))
        self.finish()
        checkpoint = next(event for event in self.events if event.get("stage") == "checkpoint")
        expected = self.job.run_dir / "checkpoints" / "checkpoint_0"
        self.assertEqual(checkpoint["checkpoint_path"], str(expected))
        self.assertEqual(checkpoint["lora_path"], str(expected / "lora"))
        self.assertEqual(checkpoint["target_lora_path"], self.job.target_run_dir + "/checkpoints/checkpoint_0/lora")
        self.assertIn("Checkpoint saved: " + str(expected / "lora"), self.outputs)

    def test_remote_checkpoint_relative_paths_stay_target_visible(self):
        self.synthetic_worker(
            "import json,sys; json.load(sys.stdin); "
            "print(json.dumps({'stage':'checkpoint','lora_path':'checkpoints/lora'}),flush=True); "
            "print('MAPPERATORINATOR_TRAIN_EVENT {\"event\":\"completed\"}',flush=True)"
        )
        self.job.start(self.settings(backend="docker_remote", container_name="trainer", target_dataset_path="/datasets/ready"))
        self.finish()
        checkpoint = next(event for event in self.events if event.get("stage") == "checkpoint")
        self.assertEqual(checkpoint["lora_path"], self.job.target_run_dir + "/checkpoints/lora")

    def test_stop_command_timeout_reenables_retry(self):
        self.synthetic_worker("import json,sys,time; json.load(sys.stdin); print('ready',flush=True); time.sleep(60)")
        self.stack.enter_context(patch("desktop.training_jobs._CONTROL_TIMEOUT_MS", 75))
        cancel = self.stack.enter_context(patch("desktop.training_jobs.backends.cancel_command", return_value=python_command("import time; time.sleep(60)")))
        self.job.start(self.settings(backend="docker_container", container_name="trainer", target_dataset_path="/datasets/ready"))
        self.assertTrue(wait_until(lambda: "ready" in self.outputs))
        self.job.cancel()
        self.assertTrue(wait_until(lambda: bool(self.stop_failures)))
        self.assertFalse(self.job._controls)
        self.assertFalse(self.job._cancel_requested)
        self.assertIn("timed out", self.stop_failures[-1])
        self.job.cancel()
        self.assertTrue(wait_until(lambda: len(self.stop_failures) == 2))
        self.assertEqual(cancel.call_count, 2)

    def test_force_supersedes_hung_stop_and_missing_terminal_is_cancelled(self):
        self.synthetic_worker("import json,sys,time; json.load(sys.stdin); print('ready',flush=True); time.sleep(60)")
        controls = []

        def command(target, run_id, *, force=False):
            controls.append(force)
            if force:
                pid = int(self.job.process.processId())
                return python_command(f"import os,signal; os.kill({pid},signal.SIGTERM)")
            return python_command("import time; print('stop-command-ready',flush=True); time.sleep(60)")

        self.stack.enter_context(patch("desktop.training_jobs.backends.cancel_command", side_effect=command))
        self.stack.enter_context(patch("desktop.training_jobs.backends.status_command", return_value=python_command(
            "import json; print(json.dumps({'process_alive':False,'scan_complete':True,'status_present':False}))")))
        self.job.start(self.settings(backend="docker_container", container_name="trainer", target_dataset_path="/datasets/ready"))
        self.assertTrue(wait_until(lambda: "ready" in self.outputs))
        self.job.cancel()
        self.assertTrue(wait_until(lambda: "stop-command-ready" in self.outputs))
        started = time.monotonic()
        self.job.cancel(force=True)
        self.assertLess(time.monotonic() - started, .5)
        self.finish()
        self.assertEqual(self.results[0][0], "cancelled")
        self.assertEqual(controls[:2], [False, True])
        self.assertFalse(self.stop_failures)
        record = json.loads((self.job.run_dir / "status.json").read_text(encoding="utf-8"))
        self.assertTrue(record["force_requested"])

    def test_force_exit_137_is_cancelled_without_waiting_for_a_complete_scan(self):
        marker = self.root / "forced"
        self.synthetic_worker(
            "import json,sys,time,pathlib; json.load(sys.stdin)\n"
            "print('ready',flush=True)\n"
            f"marker=pathlib.Path({str(marker)!r})\n"
            "while not marker.exists(): time.sleep(.01)\n"
            "sys.exit(137)\n"
        )
        self.stack.enter_context(patch("desktop.training_jobs.backends.cancel_command", return_value=python_command(
            f"from pathlib import Path; Path({str(marker)!r}).touch()")))
        self.stack.enter_context(patch("desktop.training_jobs.backends.status_command", return_value=python_command(
            "import json; print(json.dumps({'process_alive':False,'scan_complete':False,'status_present':False}))")))
        self.job.start(self.settings(backend="docker_container", container_name="trainer", target_dataset_path="/datasets/ready"))
        self.assertTrue(wait_until(lambda: "ready" in self.outputs))
        self.job.cancel(force=True)
        self.finish()
        self.assertEqual(self.results[0][0], "cancelled")

    def test_recovery_restores_current_telemetry_paths_start_time_and_force_intent(self):
        self.stack.enter_context(patch.dict(os.environ, {"DATASETS_DIR": str(self.root)}))
        settings = self.settings(backend="docker_compose", target_dataset_path="/datasets/ready")
        run_dir = self.root / "run output" / "recovered-run"
        run_dir.mkdir(parents=True)
        target_dir = "/workspace/datasets/run output/recovered-run"
        (run_dir / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        (run_dir / "request.json").write_text(json.dumps({"run_id": "run-recovered", "run_dir": target_dir}), encoding="utf-8")
        (run_dir / "status.json").write_text(json.dumps({
            "status": "unknown", "run_id": "run-recovered", "target_run_dir": target_dir, "force_requested": True,
        }), encoding="utf-8")
        started_at = "2026-01-01T00:00:00Z"
        payload = {"status": "running", "status_valid": True, "status_present": True,
                   "process_alive": True, "scan_complete": True,
                   "record": {"run_id": "run-recovered", "started_at": started_at, "step": 17,
                              "total_steps": 100, "metrics": {"train/loss": .4},
                              "checkpoint_path": target_dir + "/checkpoint", "lora_path": target_dir + "/checkpoint/lora"}}
        self.stack.enter_context(patch("desktop.training_jobs.backends.status_command", return_value=python_command(
            f"import json; print(json.dumps({payload!r}))")))
        self.assertTrue(self.job.recover(run_dir))
        self.assertTrue(wait_until(lambda: any(event.get("step") == 17 for event in self.events)))
        event = next(event for event in self.events if event.get("step") == 17)
        self.assertEqual(event["started_at"], started_at)
        self.assertEqual(event["lora_path"], str(run_dir / "checkpoint" / "lora"))
        self.assertEqual(event["metrics"], {"train/loss": .4})
        self.assertTrue(self.job._force_requested)
        payload["record"]["step"] = 18
        self.job._handle_status_observation(payload)
        self.assertEqual(self.events[-1]["step"], 18, "Telemetry must update even when process/status are unchanged")
        with patch.object(self.job, "_run_control") as control:
            self.job.cancel(force=True)
            control.assert_called_once_with(
                backends.cancel_command(self.job._target, "run-recovered", force=True), force=True, prior_force=True)
            self.job.cancel(force=True)
            self.assertEqual(control.call_count, 1)
        self.job._handle_status_observation({"process_alive": False, "scan_complete": True, "status_present": False})
        self.assertEqual(self.results[0][0], "cancelled")
        self.assertFalse(self.job.running)

    def test_recovered_force_intent_allows_a_new_cooperative_stop(self):
        run_dir = self.root / "recovered-run"
        run_dir.mkdir()
        settings = self.settings(backend="docker_container", container_name="trainer",
                                 target_dataset_path="/datasets/ready")
        target_dir = "/training-runs/recovered-run"
        (run_dir / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        (run_dir / "request.json").write_text(json.dumps({
            "run_id": "run-recovered", "run_dir": target_dir,
        }), encoding="utf-8")
        (run_dir / "status.json").write_text(json.dumps({
            "status": "unknown", "run_id": "run-recovered",
            "target_run_dir": target_dir, "force_requested": True,
        }), encoding="utf-8")
        with patch.object(self.job, "_poll_status"), patch.object(self.job, "_run_control") as control:
            self.assertTrue(self.job.recover(run_dir))
            self.job._handle_status_observation({"process_alive": True, "scan_complete": True,
                                                 "status_present": False})
            self.job.cancel()
            control.assert_called_once_with(
                backends.cancel_command(self.job._target, "run-recovered"), force=False, prior_force=True)
            self.assertTrue(self.job._force_requested)
            self.job.cancel()
            self.assertEqual(control.call_count, 1)
            self.job._handle_status_observation({"process_alive": False, "scan_complete": True,
                                                 "status_present": False})
        self.assertEqual(self.results[0][0], "cancelled")

    def recover_force_run(self, **settings):
        run_dir = self.root / "recovered-force-run"
        run_dir.mkdir()
        (run_dir / "settings.json").write_text(json.dumps(self.settings(
            backend="docker_container", container_name="trainer", target_dataset_path="/datasets/ready", **settings,
        )), encoding="utf-8")
        (run_dir / "request.json").write_text(json.dumps({
            "run_id": "run-recovered", "run_dir": "/runs/recovered",
        }), encoding="utf-8")
        (run_dir / "status.json").write_text(json.dumps({
            "status": "unknown", "run_id": "run-recovered", "target_run_dir": "/runs/recovered",
            "force_requested": True,
        }), encoding="utf-8")
        self.stack.enter_context(patch.object(self.job, "_poll_status"))
        self.assertTrue(self.job.recover(run_dir))
        return run_dir

    def test_recovered_force_intent_can_escalate_an_inflight_cooperative_stop(self):
        self.recover_force_run()
        controls = []

        def command(_target, _run_id, *, force=False):
            controls.append(force)
            return python_command("import time; print('control ready',flush=True); time.sleep(60)")

        self.stack.enter_context(patch("desktop.training_jobs.backends.cancel_command", side_effect=command))
        self.job.cancel()
        self.assertTrue(wait_until(lambda: "control ready" in self.outputs))
        old = next(iter(self.job._controls))
        self.job.cancel(force=True)
        self.assertEqual(controls, [False, True])
        self.assertNotIn(old, self.job._controls)
        self.assertNotIn(old, self.job._control_kinds)
        self.assertTrue(old.waitForFinished(3000))
        self.assertTrue(self.job._force_dispatched)
        self.job.cancel(force=True)
        self.assertEqual(controls, [False, True])
        self.job._handle_status_observation({"process_alive": False, "scan_complete": True, "status_present": False})
        self.assertEqual(self.results[0][0], "cancelled")
        # Reap the pending synthetic force control without leaving a long-lived child.
        for control in tuple(self.job._controls):
            control.kill()
        self.assertTrue(wait_until(lambda: not self.job._controls))

    def test_recovered_force_exit_three_preserves_intent_for_retry_and_reconciliation(self):
        run_dir = self.recover_force_run()
        cancel = self.stack.enter_context(patch("desktop.training_jobs.backends.cancel_command", return_value=python_command(
            "raise SystemExit(3)")))
        for attempt in (1, 2):
            self.job.cancel(force=True)
            self.assertTrue(wait_until(lambda: len(self.stop_failures) == attempt))
            self.assertFalse(self.job._cancel_requested)
            self.assertFalse(self.job._force_dispatched)
            self.assertTrue(self.job._force_requested)
            self.assertTrue(json.loads((run_dir / "status.json").read_text(encoding="utf-8"))["force_requested"])
        self.assertEqual(cancel.call_count, 2)
        self.job._handle_status_observation({"process_alive": False, "scan_complete": True, "status_present": False})
        self.assertEqual(self.results[0][0], "cancelled")
        self.assertEqual(json.loads((run_dir / "status.json").read_text(encoding="utf-8"))["status"], "cancelled")

    def test_compose_recovery_does_not_require_current_host_dataset_mapping(self):
        run_dir = self.root / "compose-recovered"
        run_dir.mkdir()
        settings = self.settings(backend="docker_compose", target_dataset_path="")
        (run_dir / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        (run_dir / "request.json").write_text(json.dumps({
            "run_id": "run-compose", "run_dir": "/runs/compose", "dataset_path": "/old/dataset",
        }), encoding="utf-8")
        for datasets_dir in (None, str(self.root / "unrelated-datasets")):
            with self.subTest(datasets_dir=datasets_dir), patch.dict(os.environ), patch.object(self.job, "_poll_status"):
                if datasets_dir is None:
                    os.environ.pop("DATASETS_DIR", None)
                else:
                    os.environ["DATASETS_DIR"] = datasets_dir
                (run_dir / "status.json").write_text(json.dumps({
                    "status": "running", "run_id": "run-compose", "target_run_dir": "/runs/compose",
                }), encoding="utf-8")
                self.assertTrue(self.job.recover(run_dir))
                self.assertEqual(self.job._request["dataset_path"], "/old/dataset")
                self.assertTrue(self.job.running)
                self.job.shutdown()

    def test_repeated_runs_keep_distinct_records_and_logs(self):
        self.synthetic_worker("import json,sys; json.load(sys.stdin); print('MAPPERATORINATOR_TRAIN_EVENT {\"event\":\"completed\"}')")
        self.job.start(self.settings())
        self.finish()
        old = self.job.run_dir
        old_id = self.job.run_id
        self.results.clear()
        self.job.start(self.settings())
        self.finish()
        self.assertNotEqual(old, self.job.run_dir)
        self.assertNotEqual(old_id, self.job.run_id)
        self.assertTrue((old / "request.json").is_file())
        self.assertTrue((old / "stdout.log").is_file())


class DatasetImportJobTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.job = DatasetImportJob()
        self.completed, self.failed, self.cancelled, self.progress = [], [], [], []
        self.job.completed.connect(self.completed.append)
        self.job.failed.connect(self.failed.append)
        self.job.cancelled.connect(lambda: self.cancelled.append(True))
        self.job.progress.connect(self.progress.append)
        self.module = ModuleType("desktop.training_datasets")
        self.module.ImportCancelled = type("ImportCancelled", (Exception,), {})
        self.stack = ExitStack()
        self.stack.enter_context(patch.dict(sys.modules, {"desktop.training_datasets": self.module}))

    def tearDown(self):
        self.job.shutdown()
        self.assertTrue(wait_until(lambda: not self.job.running))
        self.stack.close()
        self.job.deleteLater()
        APP.processEvents()
        self.directory.cleanup()

    def request(self, **changes):
        values = {
            "source_type": "stable", "source_path": str(self.root / "osu"),
            "dataset_path": str(self.root / "dataset"), "status": "ranked", "mapper_id": "42", "year": "2020",
        }
        values.update(changes)
        return values

    def test_import_runs_in_thread_and_passes_native_objects_and_metadata(self):
        songs = self.root / "osu" / "Songs"
        songs.mkdir(parents=True)
        observed = {}
        entered = threading.Event()
        release = threading.Event()
        tick = SimpleNamespace(stage="importing", current=1, total=2)
        summary = SimpleNamespace(maps_added=2, output=self.root / "dataset")
        def importer(sources, output, *, status, user_id, year, selected_checksums,
                     metadata_overrides, api_metadata, tags_metadata, status_metadata,
                     apply_metadata_to_all_statuses, progress, cancel):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Test did not release importer")
            observed.update(
                sources=sources, output=output, thread=threading.get_ident(), status=status,
                user_id=user_id, year=year, selected_checksums=selected_checksums,
                metadata_overrides=metadata_overrides, api_metadata=api_metadata,
                tags_metadata=tags_metadata, status_metadata=status_metadata,
                apply_metadata_to_all_statuses=apply_metadata_to_all_statuses,
            )
            progress(tick)
            return summary
        status_metadata = {"a" * 32: {"status": "pending", "ranked": 0}}
        self.module.import_dataset = importer
        request = self.request(
            status_metadata=status_metadata, apply_metadata_to_all_statuses=True,
        )
        self.job.start(request)
        try:
            self.assertTrue(wait_until(entered.is_set))
            status_metadata["a" * 32]["status"] = "loved"
        finally:
            release.set()
        self.assertTrue(self.job.running)
        self.assertTrue(wait_until(lambda: not self.job.running))
        self.assertNotEqual(observed["thread"], threading.get_ident())
        self.assertEqual(observed["sources"], [str(songs)])
        self.assertEqual(observed["status"], "ranked")
        self.assertEqual(observed["user_id"], 42)
        self.assertEqual(observed["year"], 2020)
        self.assertEqual(observed["status_metadata"], {"a" * 32: {"status": "pending", "ranked": 0}})
        self.assertIs(observed["apply_metadata_to_all_statuses"], True)
        self.assertEqual(self.progress, [tick])
        self.assertEqual(self.completed, [summary])
        self.assertFalse(self.failed)

    def test_omitted_import_status_defaults_to_ranked(self):
        observed = {}

        def importer(*_args, **kwargs):
            observed.update(kwargs)
            return SimpleNamespace(maps_added=1)

        self.module.import_dataset = importer
        request = self.request()
        request.pop("status")
        self.job.start(request)
        self.assertTrue(wait_until(lambda: not self.job.running))
        self.assertEqual(observed["status"], "ranked")
        self.assertIsNone(observed["status_metadata"])
        self.assertIs(observed["apply_metadata_to_all_statuses"], False)
        self.assertEqual(len(self.completed), 1)
        self.assertFalse(self.failed)

    def test_lazer_source_is_inspected_by_importer_and_errors_are_signalled(self):
        def importer(*_args, **_kwargs):
            raise RuntimeError("native library could not read installation")
        self.module.import_dataset = importer
        self.job.start(self.request(source_type="lazer", year=""))
        self.assertTrue(wait_until(lambda: not self.job.running))
        self.assertEqual(self.failed, ["native library could not read installation"])
        self.assertFalse(self.completed)

    def test_cancel_and_shutdown_are_cooperative_and_qthread_safe(self):
        entered = threading.Event()
        acknowledged = threading.Event()
        release = threading.Event()
        def importer(*_args, **kwargs):
            entered.set()
            while not kwargs["cancel"]():
                time.sleep(.005)
            acknowledged.set()
            release.wait(3)
            raise self.module.ImportCancelled("cancelled")
        self.module.import_dataset = importer
        parent = QObject()
        self.job.setParent(parent)
        self.job.start(self.request())
        self.assertTrue(wait_until(entered.is_set))
        thread = self.job._thread
        release_timer = threading.Timer(.1, release.set)
        release_timer.start()
        try:
            self.job.shutdown()
            self.assertTrue(acknowledged.is_set())
            self.assertFalse(thread.isRunning(), "Shutdown must join without relying on queued Qt signals")
            self.assertIsNone(self.job.parent())
            parent.deleteLater()
            self.assertTrue(wait_until(lambda: not self.job.running))
        finally:
            release.set()
            release_timer.join()
        self.assertEqual(self.cancelled, [True])
        self.assertFalse(self.completed)
        self.assertFalse(self.failed)

    def test_invalid_source_and_metadata_fail_before_thread_start(self):
        for changes in (
            {"source_type": "unsupported"}, {"mapper_id": "1.5"}, {"year": "10000"},
            {"status": "unsupported"}, {"source_path": ""},
            {"apply_metadata_to_all_statuses": "false"},
            {"apply_metadata_to_all_statuses": 0},
            {"apply_metadata_to_all_statuses": None},
            {"status_metadata": []}, {"status_metadata": "invalid"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.job.start(self.request(**changes))
            self.assertFalse(self.job.running)

    def test_import_cannot_be_restarted_until_finished_signal(self):
        release = threading.Event()
        self.module.import_dataset = lambda *_args, **_kwargs: release.wait(3)
        self.job.start(self.request())
        with self.assertRaises(RuntimeError):
            self.job.start(self.request())
        release.set()
        self.assertTrue(wait_until(lambda: not self.job.running))


if __name__ == "__main__":
    unittest.main()
