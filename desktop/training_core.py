"""Training-only settings and validation for the native desktop UI."""

from copy import deepcopy
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

import yaml

from desktop.core import ROOT, _number

TRAINING_DEFAULTS = {
    "backend": "local_python",
    "python_path": sys.executable,
    "docker_context": "default",
    "container_name": "",
    "container_project": "/workspace/Mapperatorinator",
    "dataset_path": "",
    "target_dataset_path": "",
    "dataset_output": str(ROOT / "datasets" / "training_dataset"),
    "run_output": str(ROOT / "training-runs"),
    "target_run_output": "",
    "run_name": "lora-run",
    "preset": "lora_v32",
    "config_yaml": "",
    "source_type": "stable",
    "source_path": "",
    "status": "ranked",
    "mapper_id": -1,
    "year": "",
    "wandb_mode": "offline",
}

BACKENDS = {"local_python", "docker_compose", "docker_container", "docker_remote"}
SOURCE_TYPES = {"stable", "lazer", "map_folder", "osz"}
STATUSES = {"graveyard", "wip", "pending", "ranked", "approved", "qualified", "loved"}


def _merge_config(base, overlay):
    result = deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_config(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _training_preset_config(name, *, cache=None, stack=()):
    """Read training YAML inheritance without importing Hydra or model modules."""
    cache = {} if cache is None else cache
    if name in cache:
        return deepcopy(cache[name])
    if name in stack or not isinstance(name, str) or not re.fullmatch(r"[\w-]+", name):
        raise ValueError(f"Invalid or cyclic training preset: {name}")
    path = ROOT / "configs" / "train" / f"{name}.yaml"
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError(f"Could not read training preset {name}: {exc}") from None
    if not isinstance(document, dict):
        raise ValueError(f"Training preset {name} must be a YAML mapping")
    defaults = document.get("defaults", [])
    if not isinstance(defaults, list):
        raise ValueError(f"Training preset {name} defaults must be a list")
    own = {key: value for key, value in document.items() if key not in {"defaults", "hydra"}}
    result = {}
    for entry in defaults:
        if entry == "_self_":
            result = _merge_config(result, own)
        elif isinstance(entry, str) and entry != "/train/base@_here_":
            result = _merge_config(result, _training_preset_config(entry, cache=cache, stack=(*stack, name)))
        # Model-group mappings and the registered base schema do not supply
        # the training fields checked by this lightweight preflight.
    if "_self_" not in defaults:
        result = _merge_config(result, own)
    cache[name] = result
    return deepcopy(result)


def list_training_presets() -> list[str]:
    """List YAML presets whose effective configuration enables LoRA."""
    result = []
    cache = {}
    for path in sorted((ROOT / "configs" / "train").glob("*.yaml")):
        if path.stem in {"base", "default"}:
            continue
        try:
            config = _training_preset_config(path.stem, cache=cache)
        except ValueError:
            continue
        if config.get("enable_lora") is True:
            result.append(path.stem)
    return result


def load_training_preset(name: str) -> str:
    """Read a repository training preset without composing or importing Hydra."""
    if name not in list_training_presets():
        raise ValueError(f"Unknown training preset: {name}")
    return (ROOT / "configs" / "train" / f"{name}.yaml").read_text(encoding="utf-8")


def load_training_settings(data: dict | None) -> dict:
    if data is None:
        return deepcopy(TRAINING_DEFAULTS)
    if not isinstance(data, dict):
        raise ValueError("Training settings must be an object")
    result = deepcopy(TRAINING_DEFAULTS)
    result.update({key: deepcopy(value) for key, value in data.items() if key in TRAINING_DEFAULTS})
    return result


def export_training_settings(settings: dict) -> dict:
    return {"version": 1, "settings": load_training_settings(settings)}


def parse_training_yaml(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Training configuration is empty")
    try:
        config = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid training YAML: {exc}") from None
    if not isinstance(config, dict):
        raise ValueError("Training configuration must be a YAML mapping")
    # `defaults` is a Hydra composition directive, not a training field. The
    # selected preset supplies it; the editor supplies values merged over it.
    config.pop("defaults", None)
    config.pop("hydra", None)
    return config


def _positive_integer(value, key):
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{key} must be a positive integer") from None
    if parsed <= 0 or str(value).strip() not in {str(parsed), f"{parsed}.0"}:
        raise ValueError(f"{key} must be a positive integer")
    return parsed


def _nonnegative_integer(value, key):
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a non-negative integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{key} must be a non-negative integer") from None
    if parsed < 0 or str(value).strip() not in {str(parsed), f"{parsed}.0"}:
        raise ValueError(f"{key} must be a non-negative integer")
    return parsed


def _normalize_target_posix(value, key):
    text = str(value if value is not None else "").strip()
    if not text:
        raise ValueError(f"{key} is required")
    if "\x00" in text or "\\" in text or text.startswith("//"):
        raise ValueError(f"{key} must be an absolute POSIX path")
    path = PurePosixPath(text)
    if not path.is_absolute():
        raise ValueError(f"{key} must be an absolute POSIX path: {text}")
    if ".." in path.parts:
        raise ValueError(f"{key} must be an absolute POSIX path and must not contain '..': {text}")
    return str(path)


def _config_value(config, key, default=None):
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def validate_training_settings(settings: dict, *, check_paths=True) -> dict:
    """Validate UI selections and return normalized settings plus training overrides.

    ``run_output`` is always a host path for GUI logs and run records. The
    ``target_*`` paths are separate POSIX paths used only by container runtimes.
    Validation uses inherited preset values merged with editor overrides; the
    returned ``config`` remains the overrides for worker-side Hydra composition.
    """
    values = load_training_settings(settings)
    if values["backend"] not in BACKENDS:
        raise ValueError("Select a supported training runtime")
    if values["preset"] not in list_training_presets():
        raise ValueError("Select an available training preset")
    if values["source_type"] not in SOURCE_TYPES:
        raise ValueError("Select a supported dataset source")
    if values["status"] not in STATUSES:
        raise ValueError("Dataset status must be a supported osu! status")

    if isinstance(values["mapper_id"], bool):
        raise ValueError("Mapper ID must be an integer")
    try:
        mapper_id = int(values["mapper_id"])
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Mapper ID must be an integer") from None
    if str(values["mapper_id"]).strip() not in {str(mapper_id), f"{mapper_id}.0"}:
        raise ValueError("Mapper ID must be an integer")
    if mapper_id < -1:
        raise ValueError("Mapper ID must be -1 (unknown) or greater")

    backend = values["backend"]
    if backend == "local_python":
        python_path = Path(str(values["python_path"])).expanduser()
        if check_paths and not python_path.is_file():
            raise ValueError(f"Python interpreter does not exist: {python_path}")
    else:
        project = _normalize_target_posix(values["container_project"], "Container project root")
        values["container_project"] = project
        if backend in {"docker_container", "docker_remote"} and not str(values["container_name"]).strip():
            raise ValueError("Select a container name or ID")
        if backend == "docker_remote" and not str(values["docker_context"]).strip():
            raise ValueError("Select a Docker context for the remote host")
        target_run_output = str(values["target_run_output"] or "").strip()
        if not target_run_output:
            target_run_output = str(PurePosixPath(project, "training-runs"))
        values["target_run_output"] = _normalize_target_posix(
            target_run_output, "Target run output path")
        target_dataset_path = str(values["target_dataset_path"] or "").strip()
        if backend in {"docker_container", "docker_remote"} and not target_dataset_path:
            raise ValueError("An explicit target dataset path is required for an existing or remote container")
        if target_dataset_path:
            values["target_dataset_path"] = _normalize_target_posix(
                target_dataset_path, "Target dataset path")

    if not str(values["dataset_output"]).strip():
        raise ValueError("Dataset output is required")
    if not str(values["run_output"]).strip():
        raise ValueError("Run output is required")

    dataset_path = str(values["dataset_path"] or "").strip()
    # Local runs need a host dataset. Compose can map the default dataset mount,
    # but an explicit target path may refer to data that exists only in the container.
    requires_host_dataset = backend == "local_python" or (
        backend == "docker_compose" and not values["target_dataset_path"])
    if requires_host_dataset and not dataset_path:
        raise ValueError("Select or create an MMRS dataset before training")
    if check_paths and requires_host_dataset:
        host_dataset = normalized_local_path(dataset_path)
        if not host_dataset.is_dir():
            raise ValueError(f"Dataset directory does not exist: {host_dataset}")
        if not (host_dataset / "metadata.parquet").is_file():
            raise ValueError("Dataset must contain metadata.parquet")

    validate_run_name(values["run_name"])
    if backend != "local_python":
        from desktop import training_backends as backends

        mappings = backends.default_mappings(ROOT) if backend == "docker_compose" else ()
        target = backends.target_from_settings(values, mappings=mappings)
        if backend == "docker_compose" and not values["target_dataset_path"]:
            backends.map_to_target(target, normalized_local_path(dataset_path))

    config_text = str(values["config_yaml"] or "").strip()
    preset_config = _training_preset_config(values["preset"])
    overrides = parse_training_yaml(config_text) if config_text else parse_training_yaml(load_training_preset(values["preset"]))
    config = _merge_config(preset_config, overrides)
    enable_lora = config.get("enable_lora", False)
    if enable_lora is not True:
        raise ValueError("The Training workspace requires enable_lora: true")
    if values["wandb_mode"] not in {"offline", "online", "disabled"}:
        raise ValueError("W&B mode must be offline, online, or disabled")
    model_precision = config.get("precision")
    if model_precision not in {None, "", "fp32", "fp16", "bf16", "amp"}:
        raise ValueError("precision must be fp32, fp16, bf16, amp, or inherited from the preset")
    mixed_precision = config.get("mixed_precision")
    if mixed_precision not in {None, "", "no", "fp16", "bf16", "fp8"}:
        raise ValueError("mixed_precision must be no, fp16, bf16, fp8, or inherited from the preset")

    optim = config.get("optim", {})
    if not isinstance(optim, dict):
        raise ValueError("optim must be a YAML mapping")
    batch_size = (
        _positive_integer(optim["batch_size"], "optim.batch_size")
        if "batch_size" in optim else None
    )
    grad_acc = (
        _positive_integer(optim["grad_acc"], "optim.grad_acc")
        if "grad_acc" in optim else None
    )
    if batch_size is not None and grad_acc is not None:
        if batch_size % grad_acc:
            raise ValueError("optim.batch_size must be divisible by optim.grad_acc")
        microbatch = batch_size // grad_acc
    else:
        microbatch = None
    if "total_steps" in optim:
        _positive_integer(optim["total_steps"], "optim.total_steps")
    for key in ("base_lr", "base_lr_2"):
        if key in optim:
            number = _number(optim[key], f"optim.{key}", float, 0, None)
            if number is None or number <= 0:
                raise ValueError(f"optim.{key} must be a finite positive number")
    lora = config.get("lora", {})
    if not isinstance(lora, dict):
        raise ValueError("lora must be a YAML mapping")
    if "r" in lora:
        _positive_integer(lora["r"], "lora.r")
    if "lora_alpha" in lora:
        alpha = _number(lora["lora_alpha"], "lora.lora_alpha", float, 0, None)
        if alpha is None or alpha <= 0:
            raise ValueError("lora.lora_alpha must be a finite positive number")
    if "lora_dropout" in lora:
        if _number(lora["lora_dropout"], "lora.lora_dropout", float, 0, 1) is None:
            raise ValueError("lora.lora_dropout must be a finite number between 0 and 1")

    logging = config.get("logging", {})
    if not isinstance(logging, dict):
        raise ValueError("logging must be a YAML mapping")
    if "every_steps" in logging:
        _positive_integer(logging["every_steps"], "logging.every_steps")
    if logging.get("mode") not in {None, "", "offline", "online", "disabled"}:
        raise ValueError("logging.mode must be offline, online, or disabled")
    for section_name in ("eval", "checkpoint"):
        section = config.get(section_name, {})
        if not isinstance(section, dict):
            raise ValueError(f"{section_name} must be a YAML mapping")
        if "every_steps" in section:
            _positive_integer(section["every_steps"], f"{section_name}.every_steps")
    evaluation = config.get("eval", {})
    if "every_steps" in evaluation and "every_steps" in logging:
        if (_positive_integer(evaluation["every_steps"], "eval.every_steps")
                % _positive_integer(logging["every_steps"], "logging.every_steps")):
            raise ValueError("eval.every_steps must be divisible by logging.every_steps")
    if "steps" in evaluation:
        _positive_integer(evaluation["steps"], "eval.steps")
    dataloader = config.get("dataloader", {})
    if not isinstance(dataloader, dict):
        raise ValueError("dataloader must be a YAML mapping")
    if "num_workers" in dataloader:
        _nonnegative_integer(dataloader["num_workers"], "dataloader.num_workers")
    data = config.get("data", {})
    if not isinstance(data, dict):
        raise ValueError("data must be a YAML mapping")
    if data.get("dataset_type", "mmrs") not in {"mmrs", "ors", "web"}:
        raise ValueError("data.dataset_type must be mmrs, ors, or web")
    for split in ("train", "test"):
        start_key, end_key = f"{split}_dataset_start", f"{split}_dataset_end"
        start = _nonnegative_integer(data[start_key], f"data.{start_key}") if start_key in data else None
        end = _nonnegative_integer(data[end_key], f"data.{end_key}") if end_key in data else None
        if start is not None and end is not None and end < start:
            raise ValueError(f"data.{end_key} must be greater than or equal to data.{start_key}")

    run_output = normalized_local_path(values["run_output"])
    values.update(mapper_id=mapper_id, run_output=str(run_output))
    return {
        "settings": values,
        "config": overrides,
        "derived": {"microbatch": microbatch},
    }


def preflight_mmrs_split(dataset_path, data_config) -> dict:
    """Count the exact metadata-filtered MMRS train split before training.

    Preset index ranges are clamped to the available mapsets. If a non-empty
    preset range lies wholly beyond a smaller custom dataset, training falls
    back to that dataset's full range and reports the adjustment in the result.
    An explicitly empty range or a range/filter result with no rows is rejected.
    """
    import pandas as pd

    metadata_path = Path(dataset_path).expanduser() / "metadata.parquet"
    if not metadata_path.is_file():
        raise ValueError(f"MMRS dataset must contain metadata.parquet: {metadata_path}")
    try:
        metadata = pd.read_parquet(metadata_path)
    except Exception as exc:
        raise ValueError(f"Could not read MMRS metadata at {metadata_path}: {exc}") from None
    if not {"BeatmapSetId", "Id"}.issubset(metadata.columns):
        raise ValueError("MMRS metadata must contain BeatmapSetId and Id columns")

    metadata = metadata.copy()
    metadata["BeatmapIdx"] = metadata.index
    metadata = metadata.set_index(["BeatmapSetId", "Id"]).sort_index()
    mapset_ids = metadata.index.get_level_values(0).unique()
    mapset_count = len(mapset_ids)

    def split_range(name):
        start = _nonnegative_integer(
            _config_value(data_config, f"{name}_dataset_start", 0),
            f"data.{name}_dataset_start")
        end = _nonnegative_integer(
            _config_value(data_config, f"{name}_dataset_end", mapset_count),
            f"data.{name}_dataset_end")
        if end < start:
            raise ValueError(
                f"data.{name}_dataset_end must be greater than or equal to "
                f"data.{name}_dataset_start")
        return start, end

    requested_start, requested_end = split_range("train")
    if requested_start < requested_end and requested_start >= mapset_count and mapset_count:
        train_start, train_end = 0, mapset_count
    else:
        train_start = min(requested_start, mapset_count)
        train_end = min(requested_end, mapset_count)
    adjusted = (train_start, train_end) != (requested_start, requested_end)
    if train_start == train_end:
        raise ValueError(
            f"MMRS training range is empty after fitting the preset to {mapset_count} mapsets; "
            "choose a non-empty train_dataset_start/end range")

    if train_start < train_end:
        first_label = mapset_ids[train_start]
        last_label = mapset_ids[train_end - 1]
        filtered = metadata.loc[first_label:last_label]
    else:
        filtered = metadata.iloc[0:0]

    gamemodes = _config_value(data_config, "gamemodes", None)
    if gamemodes is not None:
        if "ModeInt" not in filtered:
            raise ValueError("MMRS metadata must contain ModeInt for gamemode filtering")
        filtered = filtered[filtered["ModeInt"].isin(gamemodes)]
    ranked_statuses = _config_value(data_config, "ranked_statuses", None)
    if ranked_statuses is not None:
        if "Ranked" not in filtered:
            raise ValueError("MMRS metadata must contain Ranked for status filtering")
        filtered = filtered[filtered["Ranked"].isin(ranked_statuses)]
    min_year = _config_value(data_config, "min_year", None)
    if min_year is not None:
        if "RankedDate" not in filtered:
            raise ValueError("MMRS metadata must contain RankedDate for year filtering")
        filtered = filtered[filtered["RankedDate"] >= pd.Timestamp(int(min_year), 1, 1)]
    max_year = _config_value(data_config, "max_year", None)
    if max_year is not None:
        if "RankedDate" not in filtered:
            raise ValueError("MMRS metadata must contain RankedDate for year filtering")
        filtered = filtered[filtered["RankedDate"] < pd.Timestamp(int(max_year) + 1, 1, 1)]
    min_difficulty = _config_value(data_config, "min_difficulty", None)
    if min_difficulty is not None:
        if "DifficultyRating" not in filtered:
            raise ValueError("MMRS metadata must contain DifficultyRating for difficulty filtering")
        filtered = filtered[filtered["DifficultyRating"] >= min_difficulty]
    max_difficulty = _config_value(data_config, "max_difficulty", None)
    if max_difficulty is not None:
        if "DifficultyRating" not in filtered:
            raise ValueError("MMRS metadata must contain DifficultyRating for difficulty filtering")
        filtered = filtered[filtered["DifficultyRating"] <= max_difficulty]

    if filtered.empty:
        raise ValueError(
            "MMRS training split contains no rows after range and filters; adjust the "
            "dataset split, gamemodes, ranked statuses, year, or difficulty filters")

    test_start, test_end = split_range("test")
    test_start, test_end = min(test_start, mapset_count), min(test_end, mapset_count)
    warning = None
    if adjusted:
        warning = (
            f"Preset train range [{requested_start}, {requested_end}) did not fit the "
            f"{mapset_count}-mapset dataset; using [{train_start}, {train_end}) instead.")
    return {
        "mapset_count": mapset_count,
        "train_count": len(filtered),
        "train_range": [train_start, train_end],
        "test_range": [test_start, test_end],
        "train_range_adjusted": adjusted,
        "warning": warning,
    }


def training_settings_json(settings: dict) -> str:
    return json.dumps(export_training_settings(settings), ensure_ascii=False)


def normalized_local_path(value: str, *, base=ROOT) -> Path:
    path = Path(os.path.expandvars(str(value))).expanduser()
    return (path if path.is_absolute() else Path(base) / path).resolve()


def validate_run_name(value: str) -> str:
    name = str(value).strip()
    if not name:
        raise ValueError("Run name is required")
    if not re.fullmatch(r"[\w.-]+", name, re.UNICODE):
        raise ValueError("Run name can contain only letters, numbers, dots, dashes, and underscores")
    return name
