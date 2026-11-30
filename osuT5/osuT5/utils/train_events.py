"""Structured JSON-line training events and the cooperative stop request.

This module is intentionally standard-library only, so its behavior can be unit
tested without importing torch-heavy training modules.

Training events
===============
The trainer writes single-line JSON objects (JSON Lines) to ``stdout``. Only the
accelerator main process emits events and the trainer's existing plain-text
logging is untouched, so events stay readable alongside the existing logs::

    {"stage": "train_start", "timestamp": "...", "step": 1, "total_steps": 65536, "epoch": 1}
    {"stage": "train_step", "timestamp": "...", "step": 10, "total_steps": 65536, "epoch": 1,
     "metrics": {"train/loss": 0.1, "train/lr": 0.01, "step": 10, ...}}
    {"stage": "eval", "timestamp": "...", "step": 1000, "total_steps": 65536,
     "metrics": {"test/loss": 0.2, ...}}
    {"stage": "checkpoint", "timestamp": "...", "step": 5000, "total_steps": 65536,
     "checkpoint_path": "checkpoints/checkpoint_0",
     "lora_path": "checkpoints/checkpoint_0/lora", "reason": "scheduled"}
    {"stage": "stop_requested", "timestamp": "...", "step": 5213, "total_steps": 65536}
    {"stage": "cancelled", "timestamp": "...", "step": 5213, "total_steps": 65536,
     "checkpoint_path": "...", "lora_path": "..."}
    {"stage": "completed", "timestamp": "...", "step": 65537, "total_steps": 65536,
     "checkpoint_path": "...", "lora_path": "..."}

``stop_requested`` is emitted when a stop request is observed at a microbatch
boundary, including nonsynchronized gradient-accumulation steps. All ranks reduce
the request before branching, so they leave the loop together. Cooperative ``cancelled`` saves a regular Accelerate
checkpoint and LoRA export, then atomically records status before its terminal
event. A forced process termination can interrupt training and does not promise
a final checkpoint or a clean terminal event.

Cooperative stop request
========================
Set ``TORII_TRAIN_STOP_REQUEST`` to one of the truthy values (``1``, ``true``,
``yes``, ``on``, case-insensitive), or set ``TORII_TRAIN_STOP_FILE`` to a shared
file path and create that file, to ask the trainer to stop. The request is checked
live every microbatch, including when ``accelerator.sync_gradients`` is false,
then reduced across the accelerator so every rank leaves the training loop together. When honored, the
trainer saves a full Accelerate checkpoint plus the LoRA export through the
regular checkpoint path. The desktop worker supplies
``TORII_TRAIN_STATUS_FILE``; the main process atomically writes final status
before emitting the terminal event.
"""

import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, TextIO, Union

STOP_REQUEST_ENV_VAR = "TORII_TRAIN_STOP_REQUEST"
STOP_FILE_ENV_VAR = "TORII_TRAIN_STOP_FILE"
STATUS_FILE_ENV_VAR = "TORII_TRAIN_STATUS_FILE"
_RUN_ID_ENV_VAR = "MAPPERATORINATOR_RUN_ID"
_TRUTHY_STOP_VALUES = frozenset({"1", "true", "yes", "on"})


def is_stop_requested(env: Optional[Mapping[str, str]] = None) -> bool:
    """Return True when the environment explicitly requests a training stop.

    The variable is read live on every call, so an external coordinator can set
    it while training runs. A shared stop file is also checked live so local
    and container coordinators can request cancellation without changing a
    process environment. Only the truthy spellings documented in the module
    docstring count as a variable request; unset, empty, or other values do not.
    """
    environ = os.environ if env is None else env
    value = environ.get(STOP_REQUEST_ENV_VAR)
    if value is not None and value.strip().lower() in _TRUTHY_STOP_VALUES:
        return True
    stop_file = environ.get(STOP_FILE_ENV_VAR)
    return bool(stop_file and os.path.isfile(stop_file))


def save_training_status(
        status: str,
        *,
        step: Optional[int] = None,
        total_steps: Optional[int] = None,
        epoch: Optional[int] = None,
        env: Optional[Mapping[str, str]] = None,
        **details: Any,
) -> bool:
    """Atomically merge current telemetry or a terminal state into the run record.

    Standalone trainer runs without the desktop worker's status path are a
    no-op. Distributed ranks share the path, so callers must invoke this only
    on the accelerator main process.
    """
    environ = os.environ if env is None else env
    status_path = environ.get(STATUS_FILE_ENV_VAR)
    if not status_path:
        return False
    path = Path(status_path)
    payload = {}
    run_id = environ.get(_RUN_ID_ENV_VAR)
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(existing, dict) and existing.get("run_id", run_id) == run_id:
            payload.update(existing)
    except (OSError, ValueError):
        pass
    if "metrics" in details:
        details["metrics"] = {**payload.get("metrics", {}), **details["metrics"]}
    payload.update(details)
    if details.get("timestamp"):
        payload.setdefault("started_at", details["timestamp"])
    payload["status"] = str(status)
    if run_id:
        payload["run_id"] = run_id
    if step is not None:
        payload["step"] = int(step)
    if total_steps is not None:
        payload["total_steps"] = int(total_steps)
    if epoch is not None:
        payload["epoch"] = int(epoch)

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(temporary_path, path)
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
    return True


def _to_jsonable(value: Any) -> Any:
    """Convert common training metric types to JSON-serializable values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    item = getattr(value, "item", None)
    if callable(item):
        try:
            converted = item()
        except (ValueError, TypeError):
            converted = None
        if isinstance(converted, (str, int, float, bool)):
            return converted
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return str(value)


class TrainingEventEmitter:
    """Writes single-line JSON training events to a stream (stdout by default).

    Emission is gated on ``is_main_process`` so multi-process runs emit each
    event exactly once; a disabled emitter makes :meth:`emit` a no-op that
    returns False. Every event is flushed immediately so followers can parse
    the stream while training runs.
    """

    def __init__(
            self,
            is_main_process: bool,
            stream: Optional[TextIO] = None,
            clock: Callable[[], float] = time.time,
    ):
        self._enabled = bool(is_main_process)
        self._stream = stream if stream is not None else sys.stdout
        self._clock = clock

    def emit(
            self,
            stage: str,
            step: Optional[int] = None,
            total_steps: Optional[int] = None,
            epoch: Optional[int] = None,
            metrics: Optional[Mapping[str, Any]] = None,
            checkpoint_path: Optional[Union[str, os.PathLike]] = None,
            lora_path: Optional[Union[str, os.PathLike]] = None,
            reason: Optional[str] = None,
    ) -> bool:
        if not self._enabled:
            return False

        event: dict[str, Any] = {
            "stage": stage,
            "timestamp": datetime.fromtimestamp(self._clock(), tz=timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        if step is not None:
            event["step"] = int(step)
        if total_steps is not None:
            event["total_steps"] = int(total_steps)
        if epoch is not None:
            event["epoch"] = int(epoch)
        if reason is not None:
            event["reason"] = str(reason)
        if metrics is not None:
            event["metrics"] = {str(key): _to_jsonable(value) for key, value in metrics.items()}
        if checkpoint_path is not None:
            event["checkpoint_path"] = _to_jsonable(checkpoint_path)
        if lora_path is not None:
            event["lora_path"] = _to_jsonable(lora_path)

        # Persist before touching the attached Docker stream. A disconnected
        # desktop must neither lose current telemetry nor abort the trainer.
        details = {key: value for key, value in event.items() if key != "stage"}
        details["updated_at"] = event["timestamp"]
        if metrics is not None:
            loss = event["metrics"].get("train/loss", event["metrics"].get("test/loss"))
            if loss is not None:
                details["loss"] = loss
        try:
            save_training_status(
                stage if stage in {"completed", "cancelled", "failed"} else "running",
                **details,
            )
        except OSError:
            # Telemetry is best effort when the output volume is unavailable.
            pass
        try:
            self._stream.write(json.dumps(event, default=str) + "\n")
            self._stream.flush()
        except OSError:
            return False
        return True

    def emit_terminal(
            self,
            status: str,
            *,
            step: Optional[int] = None,
            total_steps: Optional[int] = None,
            epoch: Optional[int] = None,
            checkpoint_path: Optional[Union[str, os.PathLike]] = None,
            lora_path: Optional[Union[str, os.PathLike]] = None,
    ) -> bool:
        """Persist a final status, then emit its terminal event once."""
        if status not in {"completed", "cancelled", "failed"}:
            raise ValueError("Terminal status must be completed, cancelled, or failed")
        if not self._enabled:
            return False
        save_training_status(
            status, step=step, total_steps=total_steps, epoch=epoch)
        return self.emit(
            status,
            step=step,
            total_steps=total_steps,
            epoch=epoch,
            checkpoint_path=checkpoint_path,
            lora_path=lora_path,
        )
