"""Subprocess entry point for GUI-managed LoRA training runs."""

import argparse
import json
import os
from pathlib import Path
import re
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


def emit(event, **values):
    payload = {"event": event, **values}
    print(EVENT_PREFIX + json.dumps(payload, ensure_ascii=False, default=str), flush=True)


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
    repo_candidate = (REPOSITORY_ROOT / path).resolve()
    return str(repo_candidate) if repo_candidate.exists() else str(value)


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
        traceback.print_exc()
        emit("failed", run_id=run_id, error=str(exc))
        return 1

    run_dir = Path(request["run_dir"]).expanduser().resolve()
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        traceback.print_exc()
        emit("failed", run_id=run_id, run_dir=str(run_dir), error=str(exc))
        return 1

    pid_path = run_dir / f".{run_id}.pid"
    stop_path = run_dir / f".{run_id}.stop"
    status_path = run_dir / f".{run_id}.status.json"
    pid_path.write_text(str(os.getpid()), encoding="ascii")
    os.environ["MAPPERATORINATOR_RUN_ID"] = run_id
    os.environ["TORII_TRAIN_STOP_FILE"] = str(stop_path)
    os.environ["TORII_TRAIN_STATUS_FILE"] = str(status_path)
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    try:
        if os.name == "posix":
            # The local job controller can force-stop this run-owned process
            # group without signalling unrelated training jobs.
            os.setsid()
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
        emit("started", run_id=run_id, run_dir=str(run_dir))
        outcome = trainer.run_training(OmegaConf.to_object(config))
        # The trainer's terminal outcome is authoritative. A stop file can be
        # created just as a run finishes, and must not relabel a completed run.
        status = outcome if outcome in {"completed", "cancelled"} else "completed"
        _write_status(status_path, status, run_id)
        emit(status, run_id=run_id, run_dir=str(run_dir))
        return 0
    except BaseException as exc:
        traceback.print_exc()
        try:
            _write_status(status_path, "failed", run_id, error=str(exc))
        except OSError:
            pass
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
