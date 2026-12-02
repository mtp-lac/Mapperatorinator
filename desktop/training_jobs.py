"""Asynchronous desktop controllers for training and offline dataset imports."""

import codecs
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import signal
import threading
import uuid

from PyQt6.QtCore import QObject, QProcess, QProcessEnvironment, QThread, QTimer, pyqtSignal

from desktop.core import ROOT
from desktop import training_backends as backends
from desktop.training_core import SOURCE_TYPES, STATUSES, validate_run_name, validate_training_settings


_EVENT_PREFIXES = ("MAPPERATORINATOR_TRAIN_EVENT", "TORII_TRAIN_EVENT")
_EVENT_NAMES = {
    "started", "progress", "checkpoint", "preflight", "preflight_warning", "completed", "cancelled", "failed",
    "train_start", "train_step", "eval", "stop_requested", "status_reconcile",
}
_STAGE_LABELS = {
    "started": "Training started", "train_start": "Training started",
    "progress": "Training", "train_step": "Training", "eval": "Evaluating",
    "checkpoint": "Saving checkpoint", "preflight": "Checking training prerequisites",
    "preflight_warning": "Training preflight warning",
    "stop_requested": "Stop requested; waiting for a safe checkpoint",
    "status_reconcile": "Reconciling training status",
    "completed": "Training completed", "cancelled": "Training cancelled", "failed": "Training failed",
}
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_STATUS_INSPECTION_TIMEOUT_MS = 10000
_CONTROL_TIMEOUT_MS = 10000
# Keep asynchronous work alive if its window closes before it reaches a safe boundary.
_ACTIVE_JOBS = set()
_IMPORT_THREADS = set()
_REAPING_PROCESSES = set()


def _dispose_process(process):
    """Reap killed clients asynchronously before destroying their QProcess."""
    if process.state() == QProcess.ProcessState.NotRunning:
        process.deleteLater()
        return
    process.setParent(None)
    _REAPING_PROCESSES.add(process)

    def reaped(*_args):
        _REAPING_PROCESSES.discard(process)
        process.deleteLater()

    process.finished.connect(reaped)
    process.kill()


_DEPENDENCY_PROBE = (
    "import importlib.util,sys; "
    "names=('torch','hydra','omegaconf','accelerate','transformers','peft','wandb'); "
    "missing=[name for name in names if importlib.util.find_spec(name) is None]; "
    "print('Missing training dependencies: '+', '.join(missing) if missing else 'Training dependencies found',flush=True); "
    "sys.exit(1 if missing else 0)"
)


def _json_write(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _target_path(value, label):
    text = str(value).strip()
    path = PurePosixPath(text)
    if not path.is_absolute() or ".." in path.parts or "\x00" in text or "\\" in text:
        raise ValueError(f"{label} must be an absolute POSIX path without '..'")
    return str(path)


def _target_mappings(values):
    if values["backend"] != backends.DOCKER_COMPOSE:
        return ()
    datasets_dir = os.environ.get("DATASETS_DIR")
    if datasets_dir:
        datasets_dir = Path(os.path.expandvars(datasets_dir)).expanduser()
        if not datasets_dir.is_absolute():
            datasets_dir = ROOT / datasets_dir
    return backends.default_mappings(ROOT, datasets_dir=datasets_dir)


def _container_backend(values):
    return str(values.get("backend", "")) in backends.CONTAINER_BACKENDS


class TrainingJob(QObject):
    output = pyqtSignal(str)
    stage = pyqtSignal(str)
    progress = pyqtSignal(dict)
    finished = pyqtSignal(str, str)
    stop_request_failed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process = None
        self.log_path = None
        self.run_dir = None
        self.target_run_dir = None
        self.run_id = None
        self._running = False
        self._target = None
        self._settings = None
        self._request = None
        self._log = None
        self._queue = []
        self._phase = None
        self._required = True
        self._buffer = ""
        self._decoder = None
        self._worker_launched = False
        self._worker_terminal = None
        self._cancel_requested = False
        self._force_requested = False
        self._force_dispatched = False
        self._detaching = False
        self._controls = set()
        self._control_kinds = {}
        self._inspection_process = None
        self._inspection_buffer = ""
        self._reconcile_timer = QTimer(self)
        self._reconcile_timer.setSingleShot(True)
        self._reconcile_timer.timeout.connect(self._poll_status)
        self._reconciling = False
        self._reconcile_reason = ""
        self._last_reconcile_observation = None
        self._last_reconcile_error = None
        self._telemetry = {}

    @property
    def running(self):
        return self._running

    def start(self, settings):
        """Validate and record a run, then prepare its target without blocking Qt."""
        if self.running or self._controls:
            raise RuntimeError("A training run or its cancellation is already running")
        validated = validate_training_settings(settings)
        values = validated["settings"]
        name = validate_run_name(values["run_name"])
        mappings = _target_mappings(values)
        target = backends.target_from_settings(values, mappings=mappings)
        suffix = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:12]}"
        run_dir = Path(values["run_output"]).expanduser().resolve() / f"{name}-{suffix}"
        # Worker IDs are portable ASCII tokens even when the display name is Unicode.
        run_id = f"run-{suffix}"
        if isinstance(target, backends.LocalTarget):
            dataset_path = backends.map_to_target(target, values["dataset_path"])
            target_run_dir = str(run_dir)
        else:
            explicit_dataset = str(values.get("target_dataset_path") or "").strip()
            if explicit_dataset:
                dataset_path = _target_path(explicit_dataset, "Target dataset path")
            elif isinstance(target, backends.ComposeTarget):
                dataset_path = backends.map_to_target(target, Path(os.path.expandvars(values["dataset_path"])).expanduser().resolve())
            else:
                raise ValueError("An explicit target dataset path is required for existing or remote containers; no files are staged automatically")
            # Validation fills the default target output. Preserve whether the
            # user selected it explicitly so Compose can reuse a suitable mount.
            explicit_output = str(settings.get("target_run_output") or "").strip()
            if explicit_output:
                target_run_dir = str(PurePosixPath(_target_path(explicit_output, "Target run output"), run_dir.name))
            elif isinstance(target, backends.ComposeTarget):
                try:
                    target_run_dir = backends.map_to_target(target, run_dir)
                except backends.PathMappingError:
                    target_run_dir = str(PurePosixPath(target.project_root, "training-runs", run_dir.name))
            else:
                target_run_dir = str(PurePosixPath(target.project_root, "training-runs", run_dir.name))
        request = {
            "run_id": run_id, "preset": values["preset"], "config": validated["config"],
            "dataset_path": dataset_path, "run_dir": target_run_dir,
            "wandb_mode": values.get("wandb_mode", "offline"),
        }
        run_dir.mkdir(parents=True, exist_ok=False)
        self.log_path = run_dir / "stdout.log"
        self.run_dir, self.target_run_dir, self.run_id = run_dir, target_run_dir, run_id
        self._settings, self._target, self._request = values, target, request
        self._worker_launched = self._cancel_requested = self._force_requested = self._force_dispatched = self._detaching = False
        self._worker_terminal = None
        self._telemetry = {"started_at": datetime.now(timezone.utc).isoformat()}
        self._phase = None
        self._queue = []
        try:
            self._log = self.log_path.open("w", encoding="utf-8", buffering=1)
            _json_write(run_dir / "request.json", request)
            _json_write(run_dir / "settings.json", values)
            self._queue = self._preparation_commands()
            self._running = True
            _ACTIVE_JOBS.add(self)
            self._record_status("preparing")
        except Exception:
            if self._log:
                self._log.close()
                self._log = None
            self._running = False
            _ACTIVE_JOBS.discard(self)
            raise
        self.stage.emit("Preparing training target")
        self._say(f"Run {run_id}; host records: {run_dir}; target output: {target_run_dir}")
        QTimer.singleShot(0, self._advance)

    def _python_command(self, script, *arguments):
        if isinstance(self._target, backends.LocalTarget):
            return backends.Command(self._target.python_path, ("-c", script, *arguments), cwd=self._target.project_root)
        return backends.exec_command(self._target, ("python", "-c", script, *arguments), workdir=self._target.project_root)

    def _preparation_commands(self):
        target = self._target
        commands = []
        if isinstance(target, backends.ComposeTarget):
            commands.append(("Starting Compose service", backends.compose_up_command(target), True))
        root_probe = backends.project_root_probe(target)
        if root_probe:
            commands.append(("Checking project root", root_probe, True))
        commands.append(("Checking Python interpreter", backends.python_version_probe(target), True))
        commands.append(("Checking training dependencies", self._python_command(_DEPENDENCY_PROBE), True))
        if not isinstance(target, backends.LocalTarget):
            script = (
                "from pathlib import Path; import sys; p=Path(sys.argv[1]); "
                "ok=p.is_dir() and (p/'metadata.parquet').is_file(); "
                "print('Dataset ready: '+str(p) if ok else 'Dataset must contain metadata.parquet: '+str(p),flush=True); "
                "sys.exit(0 if ok else 1)"
            )
            commands.append(("Checking target dataset", self._python_command(script, self._request["dataset_path"]), True))
        # CUDA is informational: a CPU-configured trainer remains a valid choice.
        commands.append(("Checking accelerator availability", backends.gpu_probe(target), False))
        return commands

    def _advance(self):
        if not self.running:
            return
        if self._cancel_requested:
            self._finish("cancelled", "Training cancelled during preparation.")
            return
        try:
            if self._queue:
                label, command, required = self._queue.pop(0)
                self._spawn(command, phase="preparation", label=label, required=required)
                return
            path_type = Path if isinstance(self._target, backends.LocalTarget) else PurePosixPath
            stop_path = str(path_type(self.target_run_dir) / f".{self.run_id}.stop")
            command = backends.worker_launch_command(self._target, self.run_id, stop_path)
            runtime_env = {
                "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
                "WANDB_MODE": self._settings.get("wandb_mode", "offline"),
            }
            if not isinstance(self._target, backends.LocalTarget):
                arguments = list(command.args)
                index = arguments.index("exec") + 1
                arguments[index:index] = [part for pair in runtime_env.items() for part in ("-e", "=".join(pair))]
                command = replace(command, args=tuple(arguments))
            command = replace(command, env={**(command.env or {}), **runtime_env})
            self._spawn(command, phase="worker", label="Launching training worker", stdin=json.dumps(self._request, ensure_ascii=False).encode("utf-8"))
        except Exception as exc:
            self._finish("failed", f"Could not prepare training: {exc}")

    @staticmethod
    def _configure(process, command):
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        if command.cwd:
            process.setWorkingDirectory(command.cwd)
        environment = QProcessEnvironment.systemEnvironment()
        for key, value in {"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", **(command.env or {})}.items():
            environment.insert(key, value)
        process.setProcessEnvironment(environment)

    def _spawn(self, command, *, phase, label, required=True, stdin=None):
        process = QProcess(self)
        self.process = process
        self._phase, self._required = phase, required
        self._buffer = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._configure(process, command)
        process.readyReadStandardOutput.connect(lambda: self._read(process))
        process.finished.connect(lambda code, status: self._process_finished(process, code, status))
        process.errorOccurred.connect(lambda error: self._process_error(process, error))
        if phase == "worker":
            def started():
                if self.process is not process:
                    return
                self._worker_launched = True
                self._record_status("running")
                process.write(stdin)
                process.closeWriteChannel()
            process.started.connect(started)
        self.stage.emit(label)
        process.start(command.program, list(command.args))

    def _read(self, process, *, final=False):
        if process is not self.process:
            return
        self._buffer += self._decoder.decode(bytes(process.readAllStandardOutput()), final=final)
        lines = re.split(r"[\r\n]", self._buffer)
        self._buffer = lines.pop()
        for line in lines:
            self._line(line)
        if final or len(self._buffer) > 262144:
            if self._buffer:
                self._line(self._buffer)
                self._buffer = ""

    def _line(self, line):
        line = _ANSI_ESCAPE.sub("", line).strip()
        if not line:
            return
        if self._log:
            self._log.write(line + "\n")
        payload_text, prefixed = line, False
        for prefix in _EVENT_PREFIXES:
            if line.startswith(prefix + " ") or line.startswith(prefix + ":"):
                payload_text, prefixed = line[len(prefix):].lstrip(" :"), True
                break
        try:
            payload = json.loads(payload_text)
        except (ValueError, TypeError):
            payload = None
        event = payload.get("event", payload.get("stage")) if isinstance(payload, dict) else None
        if self._phase != "worker" or not isinstance(event, str) or (not prefixed and event not in _EVENT_NAMES):
            self.output.emit(line)
            return
        if payload.get("run_id", self.run_id) != self.run_id:
            self.output.emit(line)
            return
        payload = self._normalize_telemetry(payload)
        self.progress.emit(payload)
        self.stage.emit(_STAGE_LABELS.get(event, event))
        warning = payload.get("warning") or payload.get("message") if event in {"preflight", "preflight_warning"} else ""
        if warning:
            self.output.emit("Warning: " + str(warning))
        if event in {"completed", "cancelled", "failed"} and prefixed:
            self._worker_terminal = payload
        if event == "checkpoint":
            self.output.emit("Checkpoint saved: " + str(payload.get("lora_path") or payload.get("checkpoint_path") or "see target output"))

    def _normalize_telemetry(self, payload):
        payload = dict(payload)
        for key in ("checkpoint_path", "lora_path"):
            value = payload.get(key)
            if not value:
                continue
            if isinstance(self._target, backends.LocalTarget):
                path = Path(str(value)).expanduser()
                payload[key] = str((path if path.is_absolute() else self.run_dir / path).resolve())
            else:
                path = str(PurePosixPath(self.target_run_dir) / str(value))
                payload[key] = path
                if isinstance(self._target, backends.ComposeTarget):
                    try:
                        payload[key] = str(backends.map_to_local(self._target, path))
                        payload["target_" + key] = path
                    except backends.PathMappingError:
                        # An explicit target output may be outside every mount.
                        # Preserve that target path for manual artifact retrieval.
                        pass
        for key in ("started_at", "step", "total_steps", "epoch", "metrics", "loss",
                    "checkpoint_path", "lora_path", "target_checkpoint_path", "target_lora_path"):
            if key in payload:
                self._telemetry[key] = payload[key]
        return payload

    def _process_error(self, process, error):
        if process is not self.process or error != QProcess.ProcessError.FailedToStart:
            return
        message = process.errorString()
        self._read(process, final=True)
        self._drop_process(process)
        if self._cancel_requested:
            self._finish("cancelled", "Training cancelled during preparation.")
        elif not self._required and self._phase == "preparation":
            self._say(f"Accelerator probe unavailable: {message}")
            QTimer.singleShot(0, self._advance)
        else:
            self._finish("failed", f"Could not start training command: {message}")

    def _drop_process(self, process):
        if self.process is process:
            self.process = None
        process.deleteLater()

    def _process_finished(self, process, code, exit_status):
        if process is not self.process:
            return
        self._read(process, final=True)
        self._drop_process(process)
        if not self.running:
            return
        if self._phase == "preparation":
            if self._cancel_requested:
                self._finish("cancelled", "Training cancelled during preparation.")
            elif self._required and (code != 0 or exit_status != QProcess.ExitStatus.NormalExit):
                self._finish("failed", f"Training preparation failed (exit code {code}). See {self.log_path}.")
            else:
                if code != 0:
                    self._say(f"Accelerator probe exited with code {code}; continuing with the configured device.")
                QTimer.singleShot(0, self._advance)
            return
        terminal = self._worker_terminal
        if self._force_requested and (terminal or isinstance(self._target, backends.LocalTarget) or code == 137):
            # Docker exec propagates the target's SIGKILL as exit 137. Other
            # client exits may just be transport loss and still need inspection.
            self._finish("cancelled", "Training force-stopped; the latest in-progress checkpoint may not have been saved.")
        elif terminal:
            status = terminal.get("event", terminal.get("stage"))
            message = terminal.get("message") or terminal.get("error") or {
                "completed": "Training completed.", "cancelled": "Training cancelled after saving its checkpoint.",
                "failed": "Training failed. See the run log for details.",
            }[status]
            self._finish(status, str(message))
        elif self._detaching:
            self._finish("unknown", "Detached from container training. " + self._recovery_guidance())
        elif not isinstance(self._target, backends.LocalTarget):
            self._begin_reconcile(
                f"Training connection ended (exit code {code}) without a worker terminal event. "
                "Keeping the run busy while its target status is reconciled."
            )
        else:
            self._finish("failed", f"Training worker exited without a completion event (exit code {code}). See {self.log_path}.")

    def _recovery_guidance(self):
        if self._target is None or isinstance(self._target, backends.LocalTarget):
            return ""
        status_path = str(PurePosixPath(self.target_run_dir) / f".{self.run_id}.status.json")
        inspect = backends.status_command(self._target, self.run_id, status_path)
        stop = None if self._detaching else backends.cancel_command(self._target, self.run_id)
        stop_text = (
            "The desktop is detached; do not send a new stop request until the run is recovered."
            if stop is None else
            f"Request a checkpoint-safe stop with: {shlex.join(stop.argv())}."
        )
        return (
            f"Run ID: {self.run_id}. Target output: {self.target_run_dir}. "
            f"Check recovery status with: {shlex.join(inspect.argv())}. "
            f"{stop_text} "
            "Do not relaunch this run until its target status is known."
        )

    def _begin_reconcile(self, reason):
        if not self.running or isinstance(self._target, backends.LocalTarget):
            return
        if self._reconciling:
            return
        self._reconciling = True
        self._reconcile_reason = str(reason)
        self._last_reconcile_observation = None
        self._last_reconcile_error = None
        self._record_status("unknown", self._reconcile_reason)
        self.stage.emit("Reconciling training status")
        self.progress.emit({
            **self._telemetry,
            "event": "status_reconcile", "run_id": self.run_id,
            "status": "unknown", "process_alive": None,
        })
        self._say(self._reconcile_reason + " " + self._recovery_guidance())
        # The first check is asynchronous; subsequent checks use the bounded
        # interval below so a lost Docker client cannot create a busy loop.
        self._reconcile_timer.start(0)

    def _schedule_status_poll(self):
        if self.running and self._reconciling and not self._detaching and not self._reconcile_timer.isActive():
            self._reconcile_timer.start(1500)

    def _poll_status(self):
        if not self.running or not self._reconciling or self._detaching:
            return
        if self._inspection_process is not None:
            return
        try:
            status_path = str(PurePosixPath(self.target_run_dir) / f".{self.run_id}.status.json")
            command = backends.status_command(self._target, self.run_id, status_path)
            process = QProcess(self)
            self._inspection_process = process
            self._inspection_buffer = ""
            self._inspection_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            self._configure(process, command)
            process.setProperty("training_status_command", True)
            process.readyReadStandardOutput.connect(lambda: self._read_inspection(process))
            process.finished.connect(lambda code, status: self._inspection_finished(process, code, status))
            process.errorOccurred.connect(lambda error: self._inspection_error(process, error))
            self.stage.emit("Checking remote training status")
            process.start(command.program, list(command.args))
            QTimer.singleShot(_STATUS_INSPECTION_TIMEOUT_MS, lambda: self._inspection_timeout(process))
        except Exception as exc:
            self._reconcile_failed("Could not start training status inspection: " + str(exc))

    def _inspection_timeout(self, process):
        if process is not self._inspection_process:
            return
        self._inspection_process = None
        _dispose_process(process)
        self._reconcile_failed("status inspection timed out")

    def _read_inspection(self, process, *, final=False):
        if process is not self._inspection_process:
            return
        self._inspection_buffer += self._inspection_decoder.decode(
            bytes(process.readAllStandardOutput()), final=final
        )

    def _inspection_error(self, process, error):
        if process is not self._inspection_process:
            return
        if error == QProcess.ProcessError.FailedToStart:
            message = process.errorString() or "the status command could not be started"
            self._inspection_finished(process, -1, QProcess.ExitStatus.NormalExit, error_message=message)

    def _inspection_finished(self, process, code, _status, *, error_message=""):
        if process is not self._inspection_process:
            return
        self._read_inspection(process, final=True)
        self._inspection_process = None
        process.deleteLater()
        if code != 0:
            self._reconcile_failed(error_message or f"status inspection exited with code {code}")
            return
        payload = None
        for line in reversed(self._inspection_buffer.splitlines()):
            try:
                candidate = json.loads(line)
            except (TypeError, ValueError):
                continue
            if isinstance(candidate, dict):
                payload = candidate
                break
        if payload is None:
            self._reconcile_failed("status inspection returned no valid result")
            return
        self._handle_status_observation(payload)

    def _reconcile_failed(self, message):
        if not self.running or not self._reconciling:
            return
        message = str(message)
        if message != self._last_reconcile_error:
            self._last_reconcile_error = message
            self._say("Training status is unavailable; keeping the run busy. " + message)
            self.stage.emit("Training status unavailable; retrying")
        self._schedule_status_poll()

    def _handle_status_observation(self, payload):
        if not self.running or not self._reconciling:
            return
        status = payload.get("status")
        status = str(status).strip() if status is not None else None
        terminal_statuses = {"completed", "cancelled", "failed"}
        process_alive = bool(payload.get("process_alive", payload.get("process_pids")))
        scan_complete = bool(payload.get("scan_complete", True))
        status_valid = bool(payload.get("status_valid", status is not None))
        status_present = bool(payload.get("status_present", status is not None))
        record = payload.get("record")
        if status_valid and isinstance(record, dict) and record.get("run_id", self.run_id) == self.run_id:
            self._normalize_telemetry(record)
        observation = (status, process_alive, scan_complete, status_valid, status_present,
                       json.dumps(self._telemetry, sort_keys=True))
        if observation != self._last_reconcile_observation:
            self._last_reconcile_observation = observation
            shown_status = status or "missing"
            if process_alive:
                detail = f"Target status: {shown_status}; worker process is still alive."
            elif status in terminal_statuses and status_valid:
                detail = f"Target status: {shown_status}; worker process is no longer visible."
            else:
                detail = f"Target status: {shown_status}; worker process is not visible."
            self._say(detail)
            self.progress.emit({
                **self._telemetry,
                "event": "status_reconcile", "run_id": self.run_id,
                "status": status or "unknown", "process_alive": process_alive,
                "scan_complete": scan_complete,
            })
            self.stage.emit("Training status: " + (status or "uncertain"))
            self._last_reconcile_error = None

        if self._force_requested and not process_alive and (scan_complete or (status_valid and status in terminal_statuses)):
            self._finish("cancelled", "Training force-stopped; the latest in-progress checkpoint may not have been saved.")
            return

        if not process_alive and status in terminal_statuses and status_valid:
            message = payload.get("message") or {
                "completed": "Training completed.",
                "cancelled": "Training cancelled after saving its checkpoint.",
                "failed": "Training failed. See the run log for details.",
            }[status]
            self._finish(status, str(message))
            return

        if not process_alive and scan_complete and (not status_present or not status_valid or status not in terminal_statuses):
            detail = payload.get("status_error") or "no terminal target status was found"
            self._finish(
                "failed",
                "Training target stopped without a terminal status; " + str(detail) + ". See the run log for details.",
            )
            return

        if process_alive:
            self._record_status("running", "Target worker process is still alive; status is being monitored.")
        self._schedule_status_poll()

    def cancel(self, force=False):
        if not self.running:
            return
        # Force supersedes a wedged cooperative Docker command. Old callbacks
        # are fenced by membership and cannot clear the new force latch.
        if self._controls:
            if not force or "force" in self._control_kinds.values():
                return
            for process in tuple(self._controls):
                self._controls.discard(process)
                self._control_kinds.pop(process, None)
                _dispose_process(process)
        if self._cancel_requested and (not force or self._force_dispatched):
            return
        prior_force = self._force_requested
        self._cancel_requested = True
        self._force_requested = self._force_requested or bool(force)
        self._force_dispatched = self._force_dispatched or bool(force)
        self._record_status("preparing" if self._phase != "worker" else "unknown" if self._reconciling else "running")
        self.stage.emit("Force-stopping training" if force else "Stop requested; waiting for a safe checkpoint")
        if self._phase != "worker":
            if self.process is None:
                self._finish("cancelled", "Training cancelled during preparation.")
            elif force or os.name == "nt":
                # Windows console probes do not necessarily handle WM_CLOSE.
                # Preparation owns no trainer yet, so stop this client directly.
                self.process.kill()
            else:
                self.process.terminate()
            return
        if isinstance(self._target, backends.LocalTarget):
            try:
                (self.run_dir / f".{self.run_id}.stop").touch()
            except OSError as exc:
                self._say(f"Could not write the stop request: {exc}")
            if force:
                self._force_local()
        else:
            self._run_control(backends.cancel_command(self._target, self.run_id, force=force),
                              force=bool(force), prior_force=prior_force)

    def _force_local(self):
        process = self.process
        if process is None or process.state() == QProcess.ProcessState.NotRunning:
            return
        pid = int(process.processId())
        if os.name == "nt" and pid:
            self._run_control(backends.Command("taskkill", ("/PID", str(pid), "/T", "/F")), force=True)
        elif pid:
            try:
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGKILL)
                else:
                    process.kill()
            except ProcessLookupError:
                pass
            except OSError:
                process.kill()
        else:
            process.kill()

    def _run_control(self, command, *, force=False, prior_force=False):
        process = QProcess(self)
        self._controls.add(process)
        self._control_kinds[process] = "force" if force else "stop"
        self._configure(process, command)
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        def read(final=False):
            if process not in self._controls:
                return
            text = decoder.decode(bytes(process.readAllStandardOutput()), final=final)
            if text.strip():
                self._say(text.strip())

        def done(code, _status, failure_message=""):
            if process not in self._controls:
                return
            kind = self._control_kinds.pop(process, "force" if force else "stop")
            read(final=True)
            self._controls.discard(process)
            _dispose_process(process)
            if code != 0 and self.running:
                message = failure_message or f"Stop command failed (exit code {code}); training status is unchanged."
                self._say(message)
                # A failed cooperative request must not permanently disable
                # the page's Stop button. Exit 3 means no matching PID, which
                # is not proof that the run completed.
                self._cancel_requested = False
                if kind == "force":
                    self._force_dispatched = False
                    self._force_requested = prior_force
                self._record_status("unknown" if self._reconciling else "running")
                self.stop_request_failed.emit(message)
                self.stage.emit("Stop request failed; training is still running")
            elif code == 0 and self.running and kind == "force" and not isinstance(self._target, backends.LocalTarget):
                self._begin_reconcile("Force-stop command finished; checking that the target worker has exited.")
                self._schedule_status_poll()
            self._release()

        def error(value):
            if value == QProcess.ProcessError.FailedToStart:
                message = f"Could not start stop command: {process.errorString() or 'unknown error'}"
                # QProcess may emit finished after FailedToStart. `done` owns
                # cleanup and the membership guard makes this callback safe.
                done(-1, QProcess.ExitStatus.NormalExit, message)

        def timed_out():
            if process not in self._controls:
                return
            process.kill()
            done(-1, QProcess.ExitStatus.CrashExit, "Stop command timed out; retry or force-stop training.")

        process.readyReadStandardOutput.connect(read)
        process.finished.connect(done)
        process.errorOccurred.connect(error)
        process.start(command.program, list(command.args))
        QTimer.singleShot(_CONTROL_TIMEOUT_MS, timed_out)

    def _say(self, message):
        if self._log:
            self._log.write(message + "\n")
        self.output.emit(message)

    def _record_status(self, status, message=""):
        try:
            _json_write(self.run_dir / "status.json", {
                "telemetry": self._telemetry,
                "force_requested": self._force_requested,
                "status": status, "message": message, "run_id": self.run_id,
                "host_run_dir": str(self.run_dir), "target_run_dir": self.target_run_dir,
                "backend": self._settings["backend"],
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
        except OSError as exc:
            self._say(f"Could not save host run status: {exc}")

    def _finish(self, status, message):
        if not self.running:
            return
        self._running = False
        self._reconciling = False
        self._reconcile_timer.stop()
        inspection = self._inspection_process
        self._inspection_process = None
        if inspection is not None:
            _dispose_process(inspection)
        self._queue.clear()
        if self.process is not None:
            process = self.process
            self.process = None
            _dispose_process(process)
        self._record_status(status, message)
        self._say(message)
        if self._log:
            self._log.close()
            self._log = None
        self._release()
        self.finished.emit(status, message)

    def _release(self):
        if not self.running and not self._controls:
            _ACTIVE_JOBS.discard(self)

    def recover(self, run_output):
        """Attach to the newest unresolved container run under ``run_output``.

        Recovery only considers host records that were already running or
        unknown. It never revives a preparation, completed, failed, or
        cancelled record, and it performs all target work through the normal
        asynchronous status inspection path.
        """
        if self.running or self._controls:
            return False
        try:
            root = Path(os.path.expandvars(str(run_output))).expanduser().resolve()
        except (OSError, RuntimeError, ValueError):
            return False
        if not root.is_dir():
            return False
        if (root / "status.json").is_file():
            candidates = [root]
        else:
            try:
                candidates = [path for path in root.iterdir() if path.is_dir()]
            except OSError:
                return False
            candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)

        for run_dir in candidates:
            try:
                record = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
                raw_settings = json.loads((run_dir / "settings.json").read_text(encoding="utf-8"))
                request = json.loads((run_dir / "request.json").read_text(encoding="utf-8"))
                if not isinstance(record, dict) or not isinstance(raw_settings, dict) or not isinstance(request, dict):
                    continue
                if record.get("status") not in {"running", "unknown"}:
                    continue
                if (raw_settings.get("backend") == "docker_compose"
                        and not raw_settings.get("target_dataset_path")
                        and request.get("dataset_path")):
                    # Reconnect using the launched run's container path even if
                    # the host mount configuration changed since it started.
                    raw_settings = {**raw_settings, "target_dataset_path": request["dataset_path"]}
                validated = validate_training_settings(raw_settings, check_paths=False)
                values = validated["settings"]
                if not _container_backend(values):
                    continue
                run_id = str(record.get("run_id") or request.get("run_id") or "").strip()
                if not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", run_id):
                    continue
                target_run_dir = str(record.get("target_run_dir") or request.get("run_dir") or "").strip()
                target_run_dir = _target_path(target_run_dir, "Target run output")
                target = backends.target_from_settings(values, mappings=_target_mappings(values))
                request = dict(request)
                request.update(run_id=run_id, run_dir=target_run_dir, config=validated["config"])
                log_path = run_dir / "stdout.log"
                log = log_path.open("a", encoding="utf-8", buffering=1)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue

            self.run_dir = run_dir
            self.log_path = log_path
            self.target_run_dir = target_run_dir
            self.run_id = run_id
            self._settings = values
            self._target = target
            self._request = request
            self.process = None
            self._log = log
            self._queue = []
            self._phase = "worker"
            self._required = True
            self._worker_launched = True
            self._worker_terminal = None
            self._force_requested = record.get("force_requested") is True
            self._force_dispatched = False
            # Saved force intent classifies a missing terminal record; this
            # controller has no pending stop command and must allow a retry.
            self._cancel_requested = False
            self._telemetry = dict(record.get("telemetry") or {}) if isinstance(record.get("telemetry"), dict) else {}
            self._detaching = False
            self._buffer = ""
            self._decoder = None
            self._running = True
            _ACTIVE_JOBS.add(self)
            self._say(f"Recovered unresolved container run {run_id}; checking target status.")
            self._begin_reconcile(
                "Recovered a container run whose previous desktop connection was unresolved."
            )
            return True
        return False

    def shutdown(self):
        """Request a safe local stop or detach remote work; never wait on the UI."""
        if not self.running and not self._controls:
            return
        self.setParent(None)
        if not self.running:
            return
        if self._phase != "worker" or isinstance(self._target, backends.LocalTarget):
            self.cancel()
            return
        self._detaching = True
        self._say("Detaching from container training. " + self._recovery_guidance())
        if self.process is not None:
            # Kill only the host Docker client, never the shared container/run.
            self.process.kill()
        else:
            self._finish("unknown", "Detached from container training. " + self._recovery_guidance())


class _DatasetImportThread(QThread):
    output = pyqtSignal(str)
    progress = pyqtSignal(object)

    def __init__(self, request):
        super().__init__()
        self.request = request
        self.cancel_event = threading.Event()
        self.result = None
        self.error = None
        self.was_cancelled = False

    def run(self):
        try:
            # Pandas, parsers, and optional native lazer support stay off the UI thread.
            from desktop.training_datasets import ImportCancelled, import_dataset
            if self.cancel_event.is_set():
                self.was_cancelled = True
                return
            request = self.request
            self.output.emit(f"Importing {request['source_path']} into {request['dataset_path']}")
            sources = request.get("selected_paths")
            if sources is None:
                sources = [request["source_path"]]
            self.result = import_dataset(
                sources, request["dataset_path"], status=request["status"],
                user_id=request["mapper_id"], year=request["year"],
                selected_checksums=request.get("selected_checksums"),
                metadata_overrides=request.get("metadata_overrides"),
                api_metadata=request.get("api_metadata"),
                tags_metadata=request.get("tags_metadata"),
                status_metadata=request.get("status_metadata"),
                apply_metadata_to_all_statuses=request.get("apply_metadata_to_all_statuses", False),
                progress=self.progress.emit, cancel=self.cancel_event.is_set,
            )
        except Exception as exc:
            if "ImportCancelled" in locals() and isinstance(exc, ImportCancelled):
                self.was_cancelled = True
            else:
                self.error = str(exc)


class DatasetImportJob(QObject):
    output = pyqtSignal(str)
    progress = pyqtSignal(object)
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._thread = None

    @property
    def running(self):
        # Keep the controller busy until the main thread has delivered completion.
        return self._thread is not None

    def start(self, request):
        if self.running:
            raise RuntimeError("Dataset import is already running")
        if not isinstance(request, dict):
            raise ValueError("Dataset import request must be an object")
        values = dict(request)
        if values.get("source_type", "stable") not in SOURCE_TYPES:
            raise ValueError("Select a supported dataset source")
        source = str(values.get("source_path") or "").strip()
        output = str(values.get("dataset_path") or values.get("dataset_output") or "").strip()
        if not source or not output:
            raise ValueError("An import source and dataset output path are required")
        status = values.get("status", "ranked")
        if status not in STATUSES:
            raise ValueError("Select a supported dataset status")
        try:
            if isinstance(values.get("mapper_id"), bool) or isinstance(values.get("year"), bool):
                raise ValueError
            mapper_id = int(str(values.get("mapper_id", -1)))
            year = int(str(values["year"])) if values.get("year") not in (None, "") else None
            if mapper_id < -1 or (year is not None and not 1 <= year <= 9999):
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError("Mapper ID must be an integer >= -1 and year must be blank or an integer from 1 to 9999") from None
        source_path = Path(os.path.expandvars(source)).expanduser().resolve()
        if values.get("source_type", "stable") == "stable" and (source_path / "Songs").is_dir():
            source_path = source_path / "Songs"
        selected_paths = values.get("selected_paths")
        if selected_paths is not None:
            if not isinstance(selected_paths, (list, tuple)) or not selected_paths:
                raise ValueError("Select at least one local difficulty to import")
            selected = []
            for value in selected_paths:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("Selected difficulties must be local .osu file paths")
                path = Path(os.path.expandvars(value)).expanduser().resolve()
                if path.suffix.lower() != ".osu" or not path.is_file():
                    raise ValueError("A selected .osu difficulty is no longer available; scan the library again")
                try:
                    path.relative_to(source_path)
                except ValueError:
                    raise ValueError("Selected difficulties must belong to the chosen source") from None
                selected.append(str(path))
            selected_paths = list(dict.fromkeys(selected))
        selected_checksums = values.get("selected_checksums")
        if selected_checksums is not None:
            if (not isinstance(selected_checksums, (list, tuple)) or not selected_checksums
                    or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{32}", value)
                           for value in selected_checksums)):
                raise ValueError("Select at least one valid local difficulty checksum")
            selected_checksums = list(dict.fromkeys(value.lower() for value in selected_checksums))
        if not isinstance(values.get("apply_metadata_to_all_statuses", False), bool):
            raise ValueError("apply_metadata_to_all_statuses must be a Boolean")
        apply_metadata_to_all_statuses = values.get("apply_metadata_to_all_statuses", False)
        extras = {}
        for key in ("metadata_overrides", "api_metadata", "tags_metadata", "status_metadata"):
            value = values.get(key)
            if value is not None and not isinstance(value, dict):
                raise ValueError(f"{key} must be an object")
            extras[key] = deepcopy(value)
        output_path = Path(os.path.expandvars(output)).expanduser().resolve()
        if source_path.is_dir() and output_path.is_relative_to(source_path):
            raise ValueError("Choose a dataset output outside the source library")
        thread = _DatasetImportThread({
            "source_path": str(source_path), "dataset_path": str(output_path),
            "status": status, "mapper_id": mapper_id, "year": year,
            "selected_paths": selected_paths, "selected_checksums": selected_checksums,
            "apply_metadata_to_all_statuses": apply_metadata_to_all_statuses,
            **extras,
        })
        self._thread = thread
        _ACTIVE_JOBS.add(self)
        _IMPORT_THREADS.add(thread)
        thread.output.connect(self.output)
        thread.progress.connect(self.progress)
        thread.finished.connect(self._import_finished)
        thread.start()

    def _import_finished(self):
        thread = self._thread
        if thread is None:
            return
        self._thread = None
        _IMPORT_THREADS.discard(thread)
        _ACTIVE_JOBS.discard(self)
        thread.deleteLater()
        if thread.was_cancelled:
            self.output.emit("Dataset import cancelled.")
            self.cancelled.emit()
        elif thread.error is not None:
            self.output.emit("Dataset import failed: " + thread.error)
            self.failed.emit(thread.error)
        else:
            self.output.emit("Dataset import completed.")
            self.completed.emit(thread.result)

    def cancel(self):
        if self._thread is not None:
            self._thread.cancel_event.set()

    def shutdown(self):
        """Cancel and join before QApplication tears down Python/Qt objects."""
        thread = self._thread
        if thread is not None:
            self.setParent(None)
            self.cancel()
            if not thread.wait(5000):
                # Terminating a dataset commit can corrupt its transaction.
                # App quit must wait for the cooperative boundary instead.
                self.output.emit("Waiting for dataset import to finish cancelling.")
                thread.wait()
