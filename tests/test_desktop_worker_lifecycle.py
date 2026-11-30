"""Worker cache and process lifecycle regressions without model weights or CUDA."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, call, patch
import weakref

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEventLoop, QProcess, QTimer
from PyQt6.QtWidgets import QApplication

from desktop import worker
from desktop.jobs import DONE_PREFIX, InferenceJob


APP = QApplication.instance() or QApplication([])


class _Signal:
    def __init__(self):
        self.callbacks = []

    def connect(self, callback):
        self.callbacks.append(callback)

    def emit(self, *args):
        for callback in self.callbacks[:]:
            callback(*args)


class _Process:
    """Deliver old process signals deterministically, including during waitForFinished."""

    ProcessState = QProcess.ProcessState
    ProcessChannelMode = QProcess.ProcessChannelMode
    ProcessError = QProcess.ProcessError
    ExitStatus = QProcess.ExitStatus

    def __init__(self, parent=None):
        self.readyReadStandardOutput = _Signal()
        self.finished = _Signal()
        self.errorOccurred = _Signal()
        self.started = _Signal()
        self._state = self.ProcessState.NotRunning
        self.raw = b""
        self.writes = []
        self.wait_result = True
        self.killed = False
        self.terminated = False
        self.deleted = False
        self.program = None

    def setWorkingDirectory(self, value):
        pass

    def setProcessChannelMode(self, value):
        pass

    def setProcessEnvironment(self, value):
        pass

    def state(self):
        return self._state

    def start(self, program, arguments):
        self.program, self.arguments = program, arguments
        self._state = self.ProcessState.Running
        self.started.emit()

    def write(self, raw):
        self.writes.append(json.loads(bytes(raw)))

    def closeWriteChannel(self):
        pass

    def processId(self):
        return 123456

    def readAllStandardOutput(self):
        raw, self.raw = self.raw, b""
        return raw

    def waitForFinished(self, timeout):
        if self.wait_result:
            self._state = self.ProcessState.NotRunning
            self.finished.emit(0, self.ExitStatus.NormalExit)
        return self.wait_result

    def kill(self):
        self.killed = True

    def terminate(self):
        self.terminated = True

    def deleteLater(self):
        self.deleted = True

    def errorString(self):
        return "fake process error"

    def complete_request(self):
        self.raw = (DONE_PREFIX + json.dumps({"status": "completed"}) + "\n").encode()
        self.readyReadStandardOutput.emit()


class InferenceLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.location = patch("desktop.jobs.QStandardPaths.writableLocation", return_value=self.directory.name)
        self.location.start()
        self.addCleanup(self.location.stop)
        self.processes = patch("desktop.jobs.QProcess", _Process)
        self.processes.start()
        self.addCleanup(self.processes.stop)
        self.killpg = patch("desktop.jobs.os.killpg", create=True)
        self.killpg.start()
        self.addCleanup(self.killpg.stop)
        self.job = InferenceJob(idle_timeout_ms=60000)
        self.command = patch.object(self.job, "_command", return_value=(sys.executable, ["--serve"]))
        self.command.start()
        self.addCleanup(self.command.stop)
        self.addCleanup(self.job.shutdown)

    def start_idle_worker(self):
        self.job.start("v32", {})
        process = self.job.process
        process.complete_request()
        self.assertFalse(self.job.running)
        return process

    def test_old_worker_is_reaped_before_new_log_and_decoder_are_created(self):
        old = self.start_idle_worker()
        old.raw = b"old worker shutdown\n"
        self.job._decoder.decode(b"\xe6")
        self.job.unload_model()
        self.job.start("v32", {})
        self.assertNotIn("old worker shutdown", self.job.log_path.read_text(encoding="utf-8"))
        self.assertEqual(self.job._decoder.decode("日本語".encode()), "日本語")
        self.assertTrue(self.job.running)
        self.assertIsNot(self.job.process, old)
        self.assertTrue(old.deleted)
        self.assertFalse(self.job._kill_timer.isActive())

    def test_start_refuses_to_discard_an_unreaped_worker(self):
        old = self.start_idle_worker()
        self.job.unload_model()
        old.wait_result = False
        decoder, log_path = self.job._decoder, self.job.log_path
        try:
            with self.assertRaisesRegex(RuntimeError, "stop|exit|unload"):
                self.job.start("v32", {})
            self.assertIs(self.job.process, old)
            self.assertFalse(old.deleted)
            self.assertIs(self.job._decoder, decoder)
            self.assertEqual(self.job.log_path, log_path)
            self.assertIsNone(self.job._request)
        finally:
            old.wait_result = True

    def test_start_reaps_previous_worker_with_direct_kill_after_tree_kill_timeout(self):
        old = self.start_idle_worker()
        self.job.unload_model()
        wait = old.waitForFinished
        old.waitForFinished = Mock(side_effect=lambda timeout: wait(timeout) if old.killed else False)
        self.job.start("v32", {})
        self.assertTrue(old.killed)
        self.assertTrue(old.deleted)
        self.assertIsNot(self.job.process, old)
        self.assertTrue(self.job.running)
        self.assertEqual(old.waitForFinished.call_args_list, [call(3000), call(1000)])

    def test_reused_worker_rearms_idle_timer_after_request_setup_failure(self):
        for timeout in (60000, 0):
            with self.subTest(timeout=timeout):
                self.job._idle_timeout_ms = timeout
                process = self.start_idle_worker()
                with patch("desktop.jobs.tempfile.TemporaryDirectory", side_effect=OSError("request setup failed")):
                    with self.assertRaisesRegex(OSError, "request setup failed"):
                        self.job.start("v32", {})
                self.assertFalse(self.job.running)
                self.assertIs(self.job.process, process)
                self.assertTrue(self.job._resident)
                self.assertIsNone(self.job._request)
                self.assertIsNone(self.job._log)
                self.assertEqual(self.job._idle_timer.isActive(), timeout > 0)
                if timeout > 0:
                    self.assertEqual(self.job._idle_timer.interval(), timeout)
                    self.job._idle_timer.timeout.emit()
                    self.assertTrue(self.job.unloading)
                    self.assertEqual(process.writes[-1], {"cmd": "quit"})
                self.job.shutdown()

    def test_retired_process_signals_cannot_read_finish_or_send_new_request(self):
        old = self.start_idle_worker()
        old._state = QProcess.ProcessState.NotRunning
        self.job.start("v32", {})
        current = self.job.process
        current.raw = b"new worker output\n"
        old.raw = b"stale worker output\n"
        pending = {"cmd": "run", "request_path": "new request"}
        self.job._pending_command = pending
        old.started.emit()
        old.readyReadStandardOutput.emit()
        old.errorOccurred.emit(QProcess.ProcessError.FailedToStart)
        old.finished.emit(1, QProcess.ExitStatus.CrashExit)
        self.assertIs(self.job.process, current)
        self.assertTrue(self.job.running)
        self.assertIs(self.job._pending_command, pending)
        self.assertEqual(current.raw, b"new worker output\n")

    def test_finished_subscriber_start_cannot_receive_previous_request_tail(self):
        self.job.start("v32", {})
        process = self.job.process
        self.job.finished.connect(lambda *_: self.job.start("v32", {}))
        self.addCleanup(self.job.finished.disconnect)
        process.raw = (DONE_PREFIX + json.dumps({"status": "completed"}) + "\nold request tail\n").encode()
        process.readyReadStandardOutput.emit()
        self.assertTrue(self.job.running)
        self.assertNotIn("old request tail", self.job.log_path.read_text(encoding="utf-8"))

    def test_cancelled_run_ignores_done_until_process_is_reaped(self):
        self.job.start("v32", {})
        process = self.job.process
        results, events = [], []
        self.job.finished.connect(lambda *result: (results.append(result), events.append("finished")))
        self.job.activity_changed.connect(lambda: events.append(("activity", self.job.running, self.job.process)))
        self.job.cancel()
        process.complete_request()
        self.assertTrue(self.job.running)
        self.assertFalse(results)
        process.waitForFinished(100)
        self.assertEqual(results[0][0], "cancelled")
        self.assertEqual(events[-2:], ["finished", ("activity", False, None)])

    def test_old_escalation_timer_cannot_kill_replacement_worker(self):
        self.start_idle_worker()
        self.job.unload_model()
        old_timer = self.job._kill_timer
        self.job.start("v32", {})
        with patch.object(self.job, "_terminate") as terminate:
            old_timer.timeout.emit()
        terminate.assert_not_called()

    def test_unload_activity_is_busy_until_terminal_signals_have_settled(self):
        process = self.start_idle_worker()
        events = []
        self.job.model_unloaded.connect(lambda: events.append(("unloaded", self.job.process)))
        self.job.activity_changed.connect(lambda: events.append((
            "activity", self.job.unloading, self.job.running, self.job.process, self.job._decoder,
        )))
        self.job.unload_model()
        self.assertEqual(events[0][:4], ("activity", True, False, process))
        process.waitForFinished(100)
        self.assertEqual(events[-2], ("unloaded", None))
        self.assertEqual(events[-1], ("activity", False, False, None, None))
        self.assertFalse(self.job._kill_timer.isActive())
        self.assertFalse(self.job._idle_timer.isActive())

    def test_windows_cancel_starts_tree_kill_immediately_and_failed_tool_falls_back(self):
        self.job.start("v32", {})
        process = self.job.process
        with patch("desktop.jobs.os.name", "nt"):
            self.job.cancel()
            controls = list(self.job._tree_killers.values())
            self.assertEqual(len(controls), 1)
            control = controls[0]
            self.assertEqual(control.program, "taskkill")
            self.assertEqual(control.arguments, ["/PID", "123456", "/T", "/F"])
            self.assertFalse(process.terminated)
            control.errorOccurred.emit(QProcess.ProcessError.FailedToStart)
        self.assertTrue(process.killed)
        self.assertFalse(self.job._tree_killers)

    def test_shutdown_waits_for_inflight_windows_tree_killer_before_escalating(self):
        self.job.start("v32", {})
        process = self.job.process
        with patch("desktop.jobs.os.name", "nt"):
            self.job.cancel()
            control = self.job._tree_killers[process]
            wait = control.waitForFinished
            control.waitForFinished = Mock(side_effect=wait)
            self.job.shutdown()
        self.assertEqual(control.waitForFinished.call_args_list, [call(3000)])
        self.assertFalse(control.killed)
        self.assertFalse(self.job._tree_killers)
        self.assertIsNone(self.job.process)
        self.assertFalse(self.job.running)

    def test_shutdown_reaps_worker_after_nonzero_windows_tree_killer_exit(self):
        self.job.start("v32", {})
        process = self.job.process
        wait = process.waitForFinished
        process.waitForFinished = Mock(side_effect=lambda timeout: wait(timeout) if process.killed else False)
        with patch("desktop.jobs.os.name", "nt"):
            self.job._terminate(force=True)
            control = self.job._tree_killers[process]

            def fail_tree_kill(_timeout):
                control._state = QProcess.ProcessState.NotRunning
                control.finished.emit(3, QProcess.ExitStatus.NormalExit)
                return True

            control.waitForFinished = Mock(side_effect=fail_tree_kill)
            self.job.shutdown()
        self.assertFalse(control.killed)
        self.assertTrue(process.killed)
        self.assertTrue(process.deleted)
        self.assertIsNone(self.job.process)
        self.assertFalse(self.job.running)
        self.assertFalse(self.job._tree_killers)
        self.assertEqual(control.waitForFinished.call_args_list, [call(3000)])

    def test_shutdown_joins_tree_killer_then_directly_reaps_remaining_worker(self):
        self.job.start("v32", {})
        process = self.job.process
        wait = process.waitForFinished
        process.waitForFinished = Mock(side_effect=lambda timeout: wait(timeout) if process.killed else False)
        with patch("desktop.jobs.os.name", "nt"):
            self.job.shutdown()
        self.assertTrue(process.killed)
        self.assertTrue(process.deleted)
        self.assertIsNone(self.job.process)
        self.assertFalse(self.job._tree_killers)
        self.assertEqual(process.waitForFinished.call_args_list, [call(5000), call(2000)])

    def test_failed_old_tree_killer_cannot_kill_a_new_process(self):
        self.job.start("v32", {})
        old = self.job.process
        with patch("desktop.jobs.os.name", "nt"):
            self.job.cancel()
            control = next(iter(self.job._tree_killers.values()))
        old.waitForFinished(100)
        self.job.start("v32", {})
        current = self.job.process
        control.errorOccurred.emit(QProcess.ProcessError.FailedToStart)
        self.assertFalse(current.killed)
        self.assertTrue(self.job.running)


@unittest.skipUnless(os.name == "nt", "Windows process-tree cancellation")
class WindowsTreeCancellationTests(unittest.TestCase):
    def test_cancel_reaps_console_python_and_its_child(self):
        import ctypes
        import subprocess
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel32.WaitForSingleObject.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle.restype = wintypes.BOOL
        job = InferenceJob()
        results, children, handles = [], [], []
        loop = QEventLoop()
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        job.finished.connect(lambda *result: (results.append(result), loop.quit()))

        def read(line):
            if line.startswith("child="):
                pid = int(line.partition("=")[2])
                children.append(pid)
                handles.append(kernel32.OpenProcess(0x00100000, False, pid))
                QTimer.singleShot(0, job.cancel)

        job.output.connect(read)
        script = (
            "import subprocess,sys,time\n"
            "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])\n"
            "print('child='+str(child.pid),flush=True)\n"
            "time.sleep(60)\n"
        )
        with tempfile.TemporaryDirectory() as directory, patch(
            "desktop.jobs.QStandardPaths.writableLocation", return_value=directory,
        ):
            try:
                with patch.object(job, "_command", return_value=(sys.executable, ["-u", "-c", script])):
                    job.start("v32", {})
                timer.start(10000)
                loop.exec()
                timer.stop()
                self.assertTrue(results, "Console worker did not cancel before timeout")
                self.assertEqual(results[0][0], "cancelled")
                self.assertFalse(job.running)
                self.assertIsNone(job.process)
                self.assertTrue(handles and handles[0], "Could not observe the child process")
                self.assertEqual(kernel32.WaitForSingleObject(handles[0], 3000), 0, "Child process survived cancellation")
            finally:
                timer.stop()
                job.shutdown()
                for pid, handle in zip(children, handles):
                    if handle:
                        if kernel32.WaitForSingleObject(handle, 0) != 0:
                            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                                           capture_output=True, timeout=5, check=False)
                        kernel32.CloseHandle(handle)


@contextmanager
def _model_utils():
    modules = {
        "osuT5": types.ModuleType("osuT5"),
        "osuT5.osuT5": types.ModuleType("osuT5.osuT5"),
        "osuT5.osuT5.utils": types.SimpleNamespace(
            resolve_model_checkpoint_path=lambda path, **kwargs: (path, ""),
            get_model_checkpoint_subfolder=lambda path, subfolder: subfolder,
            resolve_compatible_lora_path=lambda path, **kwargs: (path, None),
        ),
    }
    with patch.dict(sys.modules, modules):
        yield


def _config(**overrides):
    values = dict(
        model_path="owner/model", lora_path=None, gamemode=0,
        auto_select_gamemode_model=True, device="cpu", precision="fp32",
        attn_implementation="sdpa", seed=42, max_batch_size=16,
        fast_decoder_loop=False, generate_positions=False, diff_ckpt="",
        diff_refine_ckpt=None, compile=False, train=None, diffusion=None, beatmap_path="",
    )
    values.update(overrides)
    return types.SimpleNamespace(**values)


class WorkerCacheTests(unittest.TestCase):
    def test_same_path_lora_overwrite_reloads_merged_model(self):
        with tempfile.TemporaryDirectory() as directory, _model_utils():
            adapter = Path(directory) / "lora"
            adapter.mkdir()
            weights = adapter / "adapter_model.safetensors"
            weights.write_bytes(b"old")
            cfg = _config(lora_path=str(adapter))
            cache = worker.ModelCache()
            inference = types.SimpleNamespace(
                compile_args=Mock(), setup_inference_environment=Mock(),
                load_model_with_server=Mock(side_effect=[(object(), object()), (object(), object())]),
                should_load_separate_timing_model=Mock(return_value=False),
                get_config=Mock(return_value=(None, None)),
                generate=Mock(return_value=("data", Path("result.osu"))),
            )
            with (
                patch.dict(sys.modules, {"inference": inference}),
                patch.object(worker, "_compose_config", return_value=("v32", cfg)),
                patch.object(cache, "_get_logger"), patch.object(cache, "_clear_compiled_cache"),
                patch.object(cache, "_release_device_memory"), redirect_stdout(io.StringIO()),
            ):
                cache.run_request({})
                cache.run_request({})
                self.assertEqual(inference.load_model_with_server.call_count, 1)
                previous_mtime = weights.stat().st_mtime_ns
                weights.write_bytes(b"new")
                os.utime(weights, ns=(previous_mtime + 10000000, previous_mtime + 10000000))
                cache.run_request({})
                self.assertEqual(inference.load_model_with_server.call_count, 2)

    def test_local_checkpoint_keys_track_nested_file_changes_and_removal(self):
        with tempfile.TemporaryDirectory() as directory, _model_utils():
            checkpoint = Path(directory) / "checkpoint"
            nested = checkpoint / "gamemode=0"
            nested.mkdir(parents=True)
            weights = nested / "model.safetensors"
            weights.write_bytes(b"old")
            cfg = _config(model_path=checkpoint, diff_ckpt=checkpoint, diff_refine_ckpt=checkpoint)
            cache = worker.ModelCache()
            before = (cache._compute_main_key(cfg), cache._compute_timing_key(cfg), cache._compute_diff_key(cfg))
            weights.write_bytes(b"replacement weights")
            changed = (cache._compute_main_key(cfg), cache._compute_timing_key(cfg), cache._compute_diff_key(cfg))
            self.assertTrue(all(a != b for a, b in zip(before, changed)))
            weights.unlink()
            removed = (cache._compute_main_key(cfg), cache._compute_timing_key(cfg), cache._compute_diff_key(cfg))
            self.assertTrue(all(a != b for a, b in zip(changed, removed)))

    def test_refine_checkpoint_fingerprint_changes_without_diff_checkpoint_change(self):
        with tempfile.TemporaryDirectory() as directory:
            refine = Path(directory) / "refine.pt"
            refine.write_bytes(b"old")
            cfg = _config(diff_ckpt="owner/diff-model", diff_refine_ckpt=refine)
            cache = worker.ModelCache()
            before = cache._compute_diff_key(cfg)
            refine.write_bytes(b"new weights")
            self.assertNotEqual(before, cache._compute_diff_key(cfg))

    def test_diffusion_without_refine_checkpoint_does_not_call_exists_with_none(self):
        cfg = _config(generate_positions=True, diff_ckpt="diff.pt", diff_refine_ckpt=None)
        inference = types.SimpleNamespace(
            compile_args=Mock(), setup_inference_environment=Mock(),
            load_model_with_server=Mock(return_value=(object(), object())),
            should_load_separate_timing_model=Mock(return_value=False),
            load_diff_model=Mock(return_value=(object(), object())),
            get_config=Mock(return_value=(None, None)),
            generate=Mock(return_value=("data", Path("result.osu"))),
        )
        with (
            _model_utils(), patch.dict(sys.modules, {"inference": inference}),
            patch.object(worker, "_compose_config", return_value=("v32", cfg)),
            patch.object(worker.ModelCache, "_get_logger"), redirect_stdout(io.StringIO()),
        ):
            cache = worker.ModelCache()
            cache.run_request({})
        inference.load_diff_model.assert_called_once_with("diff.pt", None, "cpu")
        self.assertIsNone(cache.refine_model)

    def test_failed_request_releases_memory_after_traceback_then_accepts_next_request(self):
        events, references = [], []

        class Scratch:
            pass

        class Cache:
            def run_request(self, payload):
                if not events:
                    scratch = Scratch()
                    references.append(weakref.ref(scratch))
                    events.append("failed")
                    raise RuntimeError("GPU allocation failed")
                events.append("next request")
                return "data", Path("result.osu")

            def _release_device_memory(self):
                events.append(("release", references[0]() is None))

            def unload(self):
                events.append("unload")

        command = json.dumps({"cmd": "run", "request_path": "request"}) + "\n"
        commands = io.StringIO(command * 2)
        stdout = io.StringIO()
        with (
            patch.object(worker, "_load_payload", return_value={}),
            patch.object(worker.os, "getsid", return_value=os.getpid(), create=True),
            redirect_stdout(stdout), redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(worker.serve(stdin=commands, cache=Cache()), 0)
        self.assertEqual(events, ["failed", ("release", True), "next request", "unload"])
        statuses = [json.loads(line[len(worker.DONE_PREFIX):])["status"]
                    for line in stdout.getvalue().splitlines() if line.startswith(worker.DONE_PREFIX)]
        self.assertEqual(statuses, ["failed", "completed"])

    def test_auto_precision_uses_existing_inference_device_and_bf16_fallback(self):
        cfg = types.SimpleNamespace(device="auto", precision="fp32", use_server=True)

        @contextmanager
        def initialize(**kwargs):
            yield

        modules = {
            "config": types.ModuleType("config"),
            "hydra": types.SimpleNamespace(compose=lambda **kwargs: cfg, initialize_config_dir=initialize),
            "omegaconf": types.SimpleNamespace(OmegaConf=types.SimpleNamespace(to_object=lambda value: value)),
            "osuT5.osuT5.event": types.SimpleNamespace(ContextType=None),
        }
        with patch.dict(sys.modules, modules):
            _, composed = worker._compose_config({
                "model": "v32", "overrides": {"device": "auto", "precision": "auto"},
            })
        self.assertEqual(composed.device, "auto")
        self.assertEqual(composed.precision, "bf16")
        self.assertFalse(composed.use_server)


if __name__ == "__main__":
    unittest.main()
