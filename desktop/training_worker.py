"""Subprocess entry point for GUI-managed LoRA training runs."""

import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import sys
import traceback

# When Python executes desktop/training_worker.py directly, sys.path[0] is the
# desktop folder rather than the repository root. Bootstrap before importing
# desktop.core so local and container launch commands both work.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from desktop.core import ROOT as REPOSITORY_ROOT
from desktop.training_core import preflight_mmrs_split

EVENT_PREFIX = "MAPPERATORINATOR_TRAIN_EVENT "
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,100}$")


class _BestEffortTee:
    """Keep target logs while treating a detached Docker stream as optional."""

    def __init__(self, log, stream):
        self.log, self.stream = log, stream

    def write(self, text):
        self.log.write(text)
        stream = self.stream
        if stream is not None:
            try:
                stream.write(text)
            except (OSError, ValueError):
                self.stream = None
        return len(text)

    def flush(self):
        self.log.flush()
        stream = self.stream
        if stream is not None:
            try:
                stream.flush()
            except (OSError, ValueError):
                self.stream = None

    def __getattr__(self, name):
        return getattr(self.log, name)


@contextmanager
def _worker_logs(run_dir):
    with (run_dir / "worker.log").open("a", encoding="utf-8", buffering=1) as log:
        tees, copies = [], []
        try:
            for stream, fd in ((sys.stdout, 1), (sys.stderr, 2)):
                forward = stream
                try:
                    stream_fd = stream.fileno()
                except (AttributeError, OSError, ValueError):
                    stream_fd = None
                if stream_fd == fd:
                    # Native libraries/subprocesses also inherit safe target
                    # descriptors. Python output is additionally forwarded to
                    # a duplicate of the attached Docker pipe while it lasts.
                    try:
                        stream.flush()
                    except OSError:
                        pass
                    forward = os.fdopen(os.dup(fd), "w", encoding="utf-8", errors="replace", buffering=1)
                    os.dup2(log.fileno(), fd)
                    copies.append((fd, forward))
                tees.append(_BestEffortTee(log, forward))
            with redirect_stdout(tees[0]), redirect_stderr(tees[1]):
                yield
        finally:
            for fd, forward in copies:
                # Leave a broken original descriptor pointing at the log;
                # interpreter shutdown must not retry flushing a dead pipe.
                if any(tee.stream is forward for tee in tees):
                    os.dup2(forward.fileno(), fd)
                try:
                    forward.close()
                except OSError:
                    pass


def _print_traceback():
    try:
        traceback.print_exc()
    except (OSError, ValueError):
        pass


def emit(event, **values):
    payload = {"event": event, **values}
    try:
        print(EVENT_PREFIX + json.dumps(payload, ensure_ascii=False, default=str), flush=True)
    except (OSError, ValueError):
        pass


def _write_status(path, status, run_id, **details):
    payload = {}
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(existing, dict):
            payload.update(existing)
    except (OSError, ValueError):
        pass
    payload.update(status=status, run_id=run_id, **details)
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(temporary_path, path)
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


def _absolute_or_repo_path(value):
    if value is None or not str(value).strip():
        return value
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return str(path)
    # Presets predate the desktop worker and are relative to Hydra's
    # logs/<date>/<time> cwd. Resolve that explicit prefix against the repo,
    # independently of the desktop run directory's depth.
    if path.parts[:3] == ("..", "..", ".."):
        return str(REPOSITORY_ROOT.joinpath(*path.parts[3:]).resolve())
    repo_candidate = (REPOSITORY_ROOT / path).resolve()
    if repo_candidate.exists() or str(value).startswith(("./", "../", ".\\", "..\\")):
        return str(repo_candidate)
    # A missing owner/repository may be a Hugging Face identifier.
    return str(value)


def _request_dataset_path(request):
    """Read the new target path or the legacy worker request field."""
    return request.get("target_dataset_path") or request.get("dataset_path") or ""


def _compose(request):
    # Importing the trainer registers its structured Hydra config. It happens
    # only in this subprocess, never in the desktop UI process.
    sys.path.insert(0, str(REPOSITORY_ROOT / "osuT5"))
    import train as trainer
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    with initialize_config_dir(version_base="1.1", config_dir=str(REPOSITORY_ROOT / "configs" / "train")):
        config = compose(config_name=request["preset"])
    overlay = request.get("config") or {}
    if not isinstance(overlay, dict):
        raise ValueError("Run request config must be a YAML/JSON mapping")
    overlay = dict(overlay)
    # Hydra's defaults and hydra sections are composition metadata, not
    # TrainConfig fields. The selected preset owns composition.
    overlay.pop("defaults", None)
    overlay.pop("hydra", None)
    config = OmegaConf.merge(config, OmegaConf.create(overlay))
    if config.get("enable_lora") is not True:
        raise ValueError("GUI-managed training requires enable_lora: true")

    logging = config.get("logging")
    requested_wandb_mode = request.get("wandb_mode")
    inherited_wandb_mode = os.environ.get("WANDB_MODE")
    selected_wandb_mode = requested_wandb_mode or inherited_wandb_mode
    if selected_wandb_mode is None and logging is not None:
        selected_wandb_mode = logging.get("mode")
    if selected_wandb_mode:
        if selected_wandb_mode not in {"offline", "online", "disabled"}:
            raise ValueError("wandb_mode must be offline, online, or disabled")
        if logging is None:
            raise ValueError("Training config logging must be a mapping")
        logging.mode = selected_wandb_mode
        os.environ["WANDB_MODE"] = selected_wandb_mode

    data = config.get("data")
    if data is not None:
        dataset_path = _request_dataset_path(request)
        if dataset_path:
            data.train_dataset_path = str(dataset_path)
            data.test_dataset_path = str(dataset_path)
        elif data.get("dataset_type") == "mmrs":
            raise ValueError("MMRS training requires a dataset path visible to this runtime")
        for key in (
            "train_dataset_path", "test_dataset_path", "sample_weights_path",
            "descriptors_path", "mappers_path", "tags_metadata_path",
        ):
            value = getattr(data, key, None)
            if value:
                setattr(data, key, _absolute_or_repo_path(value))

        if data.get("dataset_type") == "mmrs":
            preflight = preflight_mmrs_split(data.train_dataset_path, data)
            data.train_dataset_start, data.train_dataset_end = preflight["train_range"]
            data.test_dataset_start, data.test_dataset_end = preflight["test_range"]
            emit(
                "preflight",
                run_id=request.get("run_id"),
                dataset_type="mmrs",
                mapset_count=preflight["mapset_count"],
                train_count=preflight["train_count"],
                train_range=preflight["train_range"],
                test_range=preflight["test_range"],
                message=preflight["warning"],
            )

    for key in ("checkpoint_path", "pretrained_path"):
        value = getattr(config, key, None)
        if value:
            setattr(config, key, _absolute_or_repo_path(value))
    OmegaConf.resolve(config)
    return trainer, config, OmegaConf


def _load_request(request_path):
    if str(request_path) == "-":
        request = json.load(sys.stdin)
    else:
        path = Path(request_path).expanduser().resolve()
        request = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(request, dict):
        raise ValueError("Run request must be a JSON object")
    if not str(request.get("preset", "")).strip():
        raise ValueError("Run request must include a training preset")
    if not str(request.get("run_dir", "")).strip():
        raise ValueError("Run request must include a runtime run_dir")
    if "config" in request and not isinstance(request["config"], dict):
        raise ValueError("Run request config must be a YAML/JSON mapping")
    if not _request_dataset_path(request):
        raise ValueError("Run request must include dataset_path or target_dataset_path")
    return request


def run(request_path, run_id):
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError("Invalid training run ID")
    try:
        request = _load_request(request_path)
    except Exception as exc:
        _print_traceback()
        emit("failed", run_id=run_id, error=str(exc))
        return 1

    run_dir = Path(request["run_dir"]).expanduser().resolve()
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _print_traceback()
        emit("failed", run_id=run_id, run_dir=str(run_dir), error=str(exc))
        return 1

    with _worker_logs(run_dir):
        return _run_training(request, run_id, run_dir)


def _detach_session():
    if os.name == "posix":
        # runc may have already made this worker a session/group leader.
        if os.getpgrp() != os.getpid():
            os.setsid()
        signal.signal(signal.SIGHUP, signal.SIG_IGN)


def _run_training(request, run_id, run_dir):
    pid_path = run_dir / f".{run_id}.pid"
    stop_path = run_dir / f".{run_id}.stop"
    status_path = run_dir / f".{run_id}.status.json"
    pid_path.write_text(str(os.getpid()), encoding="ascii")
    os.environ["MAPPERATORINATOR_RUN_ID"] = run_id
    os.environ["TORII_TRAIN_STOP_FILE"] = str(stop_path)
    os.environ["TORII_TRAIN_STATUS_FILE"] = str(status_path)
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    try:
        _detach_session()
        started_at = datetime.now(timezone.utc).isoformat()
        _write_status(status_path, "running", run_id, started_at=started_at, run_dir=str(run_dir))
        request["run_id"] = run_id
        requested_wandb_mode = request.get("wandb_mode")
        if requested_wandb_mode is not None:
            if requested_wandb_mode not in {"offline", "online", "disabled"}:
                raise ValueError("wandb_mode must be offline, online, or disabled")
            os.environ["WANDB_MODE"] = requested_wandb_mode
        trainer, config, OmegaConf = _compose(request)
        # Persist the exact resolved target-side configuration before changing
        # cwd, so even later training errors leave a reproducible config record.
        OmegaConf.save(config, run_dir / "resolved-config.yaml", resolve=True)
        os.chdir(run_dir)
        emit("started", run_id=run_id, run_dir=str(run_dir), started_at=started_at)
        outcome = trainer.run_training(OmegaConf.to_object(config))
        # The trainer's terminal outcome is authoritative. A stop file can be
        # created just as a run finishes, and must not relabel a completed run.
        status = outcome if outcome in {"completed", "cancelled"} else "completed"
        _write_status(status_path, status, run_id)
        emit(status, run_id=run_id, run_dir=str(run_dir))
        return 0
    except BaseException as exc:
        try:
            _write_status(status_path, "failed", run_id, error=str(exc))
        except OSError:
            pass
        _print_traceback()
        emit("failed", run_id=run_id, run_dir=str(run_dir), error=str(exc))
        return 1
    finally:
        try:
            pid_path.unlink()
        except OSError:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    return run(args.request, args.run_id)


if __name__ == "__main__":
    raise SystemExit(main())
