"""Run inference outside the UI process and stream its output through Qt."""

import codecs
from datetime import datetime
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile

from PyQt6.QtCore import QObject, QProcess, QProcessEnvironment, QStandardPaths, QTimer, pyqtSignal

from desktop.core import ROOT


MODEL_IDLE_TIMEOUT_MS = 5 * 60 * 1000
READY_PREFIX = "MAPPERATORINATOR_READY"
RESULT_PREFIX = "MAPPERATORINATOR_RESULT "
DONE_PREFIX = "MAPPERATORINATOR_DONE "
UNLOADED_PREFIX = "MAPPERATORINATOR_UNLOADED"
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class InferenceJob(QObject):
    output = pyqtSignal(str)
    progress = pyqtSignal(int)
    stage = pyqtSignal(str)
    finished = pyqtSignal(str, str)
    model_unloaded = pyqtSignal()
    activity_changed = pyqtSignal()

    def __init__(self, parent=None, idle_timeout_ms=MODEL_IDLE_TIMEOUT_MS):
        super().__init__(parent)
        self.process = None
        self.log_path = None
        self.result_path = None
        self._request = None
        self._log = None
        self._buffer = ""
        self._decoder = None
        self._cancelled = False
        self._done = True
        self._resident = False
        self._unloading = False
        self._pending_command = None
        self._tree_killers = {}
        self._idle_timeout_ms = int(idle_timeout_ms)
        self._kill_timer = QTimer(self)
        self._kill_timer.setSingleShot(True)
        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)

    @property
    def running(self):
        return not self._done

    @property
    def unloading(self):
        return self._unloading

    def _arm_timer(self, name, timeout_ms, process, callback):
        previous = getattr(self, name)
        previous.stop()
        previous.deleteLater()
        timer = QTimer(self)
        timer.setSingleShot(True)
        setattr(self, name, timer)
        timer.timeout.connect(
            lambda: callback(process)
            if process is self.process and timer is getattr(self, name)
            else None
        )
        timer.start(timeout_ms)

    def _command(self, request_path):
        # A pythonw launcher still needs a console Python for the worker's streams.
        executable = Path(sys.executable)
        if executable.name.lower() == "pythonw.exe":
            executable = executable.with_name("python.exe")
        return str(executable), ["-u", "-m", "desktop.worker", "--serve"]

    def _send_command(self, payload, process=None):
        process = self.process if process is None else process
        if process is self.process and process is not None and process.state() == QProcess.ProcessState.Running:
            data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            process.write(data)

    def _flush_pending_command(self, process):
        if process is not self.process:
            return
        if self._pending_command is not None:
            command = self._pending_command
            self._pending_command = None
            self._send_command(command, process)

    def start(self, model, overrides):
        if self.running:
            raise RuntimeError("Generation is already running.")
        self._idle_timer.stop()
        self._kill_timer.stop()
        can_reuse = (
            self._resident
            and not self._unloading
            and self.process is not None
            and self.process.state() == QProcess.ProcessState.Running
        )
        if not can_reuse and self.process is not None:
            process = self.process
            if process.state() != QProcess.ProcessState.NotRunning:
                self._terminate(force=True, process=process)
                if not process.waitForFinished(3000) and process is self.process and process.state() != QProcess.ProcessState.NotRunning:
                    process.kill()
                    process.waitForFinished(1000)
                if process is self.process and process.state() != QProcess.ProcessState.NotRunning:
                    self._arm_timer("_kill_timer", 3000, process, self._kill)
                    raise RuntimeError("The previous inference worker did not stop.")
            if process is self.process:
                self._on_finished(0, QProcess.ExitStatus.NormalExit, process)
            # A terminal-signal subscriber may have started another operation.
            if self.process is not None or self.running:
                raise RuntimeError("Another generation started while stopping the previous worker.")
        self.result_path = None
        self._cancelled = False
        self._buffer = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        log_dir = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"generation-{datetime.now():%Y%m%d-%H%M%S-%f}.log"
        try:
            self._log = self.log_path.open("w", encoding="utf-8", buffering=1)
            self._request = tempfile.TemporaryDirectory(prefix="mapperatorinator-")
            request_path = Path(self._request.name) / "request.json"
            request_path.write_text(json.dumps({"model": model, "overrides": overrides}, ensure_ascii=False), encoding="utf-8")

            if can_reuse:
                self._done = False
                self.stage.emit("Starting generation")
                self._send_command({"cmd": "run", "request_path": str(request_path)})
                self.activity_changed.emit()
                return

            self._unloading = False

            process = QProcess(self)
            self.process = process
            process.setWorkingDirectory(str(ROOT))
            process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            environment = QProcessEnvironment.systemEnvironment()
            environment.insert("PYTHONUNBUFFERED", "1")
            environment.insert("PYTHONIOENCODING", "utf-8")
            environment.insert("PYTHONUTF8", "1")
            environment.insert("TOKENIZERS_PARALLELISM", "false")
            # The worker does not create a Qt application or inherit offscreen settings.
            process.setProcessEnvironment(environment)
            process.readyReadStandardOutput.connect(lambda: self._read_output(process))
            process.finished.connect(lambda code, status: self._on_finished(code, status, process))
            process.errorOccurred.connect(lambda error: self._on_error(error, process))
            program, arguments = self._command(request_path)
            self._resident = "--serve" in arguments
            self._done = False
            if self._resident:
                self._pending_command = {"cmd": "run", "request_path": str(request_path)}
                process.started.connect(lambda: self._flush_pending_command(process))
            else:
                self._pending_command = None
            self.stage.emit("Loading model")
            process.start(program, arguments)
            self.activity_changed.emit()
        except Exception:
            self._done = True
            self._cleanup_run()
            if self.process is None or self.process.state() == QProcess.ProcessState.NotRunning:
                self._resident = False
                self._cleanup_process()
            elif self._resident and self.process.state() == QProcess.ProcessState.Running and self._idle_timeout_ms > 0:
                self._arm_timer("_idle_timer", self._idle_timeout_ms, self.process, lambda _: self.unload_model())
            self.activity_changed.emit()
            raise

    def unload_model(self):
        """Ask an idle resident worker to unload its cached model and exit."""
        if self.running or self._unloading:
            return
        self._idle_timer.stop()
        process = self.process
        if process is None:
            return
        if process.state() == QProcess.ProcessState.NotRunning:
            self._on_finished(0, QProcess.ExitStatus.NormalExit, process)
            return
        self._unloading = True
        self._arm_timer("_kill_timer", 3000, process, self._kill)
        self.activity_changed.emit()
        if process is self.process and self._unloading:
            self._send_command({"cmd": "quit"}, process)
            process.closeWriteChannel()

    def _read_output(self, process):
        if process is self.process and self._decoder is not None:
            raw = bytes(process.readAllStandardOutput())
            self._consume(self._decoder.decode(raw))

    def _consume(self, text):
        process, decoder = self.process, self._decoder
        self._buffer += ANSI_ESCAPE.sub("", text)
        lines = re.split(r"[\r\n]", self._buffer)
        self._buffer = lines.pop()
        for line in lines:
            self._line(line)
            # finished/output subscribers can synchronously start another run.
            if process is not self.process or decoder is not self._decoder:
                return
        # Some libraries emit long diagnostic records without a newline.
        if len(self._buffer) > 32768:
            self._line(self._buffer)
            self._buffer = ""

    def _line(self, line):
        line = line.strip()
        if not line:
            return
        if line in {READY_PREFIX, UNLOADED_PREFIX}:
            return
        if self._log:
            self._log.write(line + "\n")
        if line.startswith(RESULT_PREFIX):
            try:
                result = json.loads(line[len(RESULT_PREFIX):])
                self.result_path = str(Path(result["path"]).resolve())
            except (ValueError, KeyError, TypeError):
                self.output.emit(line)
            return
        if line.startswith(DONE_PREFIX):
            if self._cancelled:
                return  # Cancellation remains busy until the worker is reaped.
            try:
                done = json.loads(line[len(DONE_PREFIX):])
                status = done.get("status", "failed")
                default_msg = "Generation complete." if status == "completed" else "Generation failed."
                message = done.get("message", default_msg)
            except (ValueError, TypeError):
                status = "failed"
                message = "Generation failed."
            self._finish(status, message, keep_process=True)
            return
        self.output.emit(line)
        progress = re.search(r"(?:^|\s)(\d{1,3})%\|", line)
        if progress:
            self.progress.emit(min(int(progress.group(1)), 100))
        stages = (
            ("unloading previous model", "Unloading previous model"),
            ("reusing loaded", "Model ready (cached)"),
            ("super timing", "Generating accurate timing"),
            ("generating timing", "Generating timing"),
            ("generating positions", "Generating positions"),
            ("diffusion", "Generating positions"),
            ("generating beatmap", "Generating beatmap"),
            ("generating sequences", "Generating beatmap"),
            ("generated beatmap saved", "Saving beatmap"),
            ("generated .osz saved", "Saving beatmap archive"),
        )
        lowered = line.lower()
        for phrase, label in stages:
            if phrase in lowered:
                self.stage.emit(label)
                break

    def cancel(self):
        if not self.running or self._cancelled:
            return
        self._idle_timer.stop()
        self._cancelled = True
        self.stage.emit("Stopping generation…")
        process = self.process
        if process is not None:
            self._arm_timer("_kill_timer", 3000, process, self._kill)
            self._terminate(force=False, process=process)

    def _terminate(self, force=False, process=None):
        process = self.process if process is None else process
        if process is not self.process or process is None or process.state() == QProcess.ProcessState.NotRunning:
            return
        pid = int(process.processId())
        if os.name == "nt":
            if not pid:
                process.kill()
                return
            existing = self._tree_killers.get(process)
            if existing is not None:
                if force:
                    existing.kill()
                    process.kill()
                return
            # Console Python ignores WM_CLOSE. Kill its whole tree immediately,
            # using a separate QProcess so taskkill never blocks the UI thread.
            control = QProcess(self)
            self._tree_killers[process] = control

            def done(code=1, _status=None):
                if self._tree_killers.get(process) is not control:
                    return
                del self._tree_killers[process]
                control.deleteLater()
                if code != 0 and process is self.process and process.state() != QProcess.ProcessState.NotRunning:
                    process.kill()

            control.finished.connect(done)
            control.errorOccurred.connect(
                lambda error: done() if error == QProcess.ProcessError.FailedToStart else None
            )
            control.start("taskkill", ["/PID", str(pid), "/T", "/F"])
            return
        if pid:
            try:
                # The worker creates its own session before importing the model stack.
                os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)
                return
            except OSError:
                pass
        if force:
            process.kill()
        else:
            process.terminate()

    def _kill(self, process):
        if process is self.process and (self.running or self._unloading):
            self._terminate(force=True, process=process)

    def _on_error(self, error, process):
        if process is not self.process:
            return
        if error == QProcess.ProcessError.FailedToStart and not self._done:
            message = process.errorString()
            self.output.emit(f"Could not start Python: {message}")
            if process is self.process:
                self._finish("failed", message)

    def _on_finished(self, exit_code, exit_status, process):
        if process is not self.process:
            return
        self._read_output(process)
        if process is not self.process:
            return
        if self._decoder is not None:
            self._consume(self._decoder.decode(b"", final=True))
        if self._buffer:
            line, self._buffer = self._buffer, ""
            self._line(line)
        if process is not self.process:
            return
        if not self._done:
            if self._cancelled:
                self._finish("cancelled", "Generation cancelled.")
            elif exit_status == QProcess.ExitStatus.NormalExit and exit_code == 0:
                self._finish("completed", "Generation complete.")
            else:
                self._finish("failed", f"Generation failed (exit code {exit_code}). See the log for details.")
            return
        self._idle_timer.stop()
        self._kill_timer.stop()
        was_resident = self._resident or self._unloading
        self._unloading = False
        self._resident = False
        self._cleanup_process()
        if was_resident:
            self.model_unloaded.emit()
        self.activity_changed.emit()

    def _finish(self, status, message, keep_process=False):
        if self._done:
            return
        self._done = True
        self._kill_timer.stop()
        self._pending_command = None
        self._cleanup_run()
        if (
            keep_process
            and self._resident
            and self.process is not None
            and self.process.state() == QProcess.ProcessState.Running
        ):
            if self._idle_timeout_ms > 0:
                self._arm_timer("_idle_timer", self._idle_timeout_ms, self.process, lambda _: self.unload_model())
        else:
            self._unloading = False
            self._resident = False
            self._cleanup_process()
        self.finished.emit(status, message)
        self.activity_changed.emit()

    def _cleanup_run(self):
        if self._log:
            self._log.close()
            self._log = None
        if self._request:
            self._request.cleanup()
            self._request = None

    def _cleanup_process(self):
        if self.process is not None:
            if self.process.state() != QProcess.ProcessState.NotRunning:
                return
            self.process.deleteLater()
            self.process = None
        self._pending_command = None
        self._decoder = None
        self._buffer = ""

    def shutdown(self):
        """Reap the worker before Qt tears down its process object."""
        self._idle_timer.stop()
        self._kill_timer.stop()
        process = self.process
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            if os.name == "nt":
                control = self._tree_killers.get(process)
                if control is not None:
                    control.waitForFinished(3000)
            if self.running:
                self._cancelled = True
                self._terminate(force=True, process=process)
                process.waitForFinished(5000)
            else:
                self.unload_model()
                if not process.waitForFinished(1500):
                    self._terminate(force=True, process=process)
                    process.waitForFinished(3500)
        # Tree-kill helpers can outlive the root Python process while killing its
        # descendants. Join them too rather than destroying running QProcesses.
        for control in list(self._tree_killers.values()):
            if control.state() != QProcess.ProcessState.NotRunning and not control.waitForFinished(3000):
                control.kill()
                control.waitForFinished(1000)
        if process is not None and process is self.process:
            if process.state() != QProcess.ProcessState.NotRunning:
                process.kill()
                process.waitForFinished(2000)
            if process is self.process and process.state() != QProcess.ProcessState.NotRunning:
                self._arm_timer("_kill_timer", 3000, process, self._kill)
                return
            self._on_finished(0, QProcess.ExitStatus.NormalExit, process)
        elif self.process is None:
            self._done = True
            self._unloading = False
            self._resident = False
            self._cleanup_run()
            self._cleanup_process()
