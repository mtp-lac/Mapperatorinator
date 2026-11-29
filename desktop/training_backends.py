"""Runtime adapter seam for LoRA training targets.

This module only *builds* commands; it never executes them. A separate Qt
job controller (desktop.training_jobs) runs each :class:`Command` with
``QProcess.start(command.program, command.args)`` and streams the output.

Invariants every builder in this module guarantees:

- Commands are argument lists (``program`` plus ``args`` tuple), never shell
  strings; no builder calls a shell or relies on shell quoting.
- Every Docker operation encodes its context explicitly with the global
  ``docker --context <name>`` flag, including the local Docker Desktop engine
  (``default``), so commands are unambiguous on any engine/CLI on PATH.
- Local paths, container paths, and the mappings between them are explicit
  (:class:`PathMapping`); unmapped paths raise :class:`PathMappingError`.
  Callers must supply target-visible paths or arrange explicit staging.
- Cancellation targets the run-owned process *inside* the container by run
  id (``MAPPERATORINATOR_RUN_ID`` in ``/proc/<pid>/environ``); it never calls
  ``docker stop`` or ``docker compose stop/down`` — training containers are
  shared and must keep running.
"""

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
import os
import re
import sys

from desktop.core import ROOT

LOCAL_PYTHON = "local_python"
DOCKER_COMPOSE = "docker_compose"
DOCKER_CONTAINER = "docker_container"
DOCKER_REMOTE = "docker_remote"
CONTAINER_BACKENDS = {DOCKER_COMPOSE, DOCKER_CONTAINER, DOCKER_REMOTE}

DOCKER_PROGRAM = "docker"
RUN_ID_ENV = "MAPPERATORINATOR_RUN_ID"
TRAINER_SCRIPT = "osuT5/train.py"

_DEFAULT_CONTEXT = "default"
_DEFAULT_SERVICE = "mapperatorinator"
_DEFAULT_PROJECT_ROOT = "/workspace/Mapperatorinator"
_DEFAULT_DATASETS_ROOT = "/workspace/datasets"

# Tokens that are reused as single argv elements or run-id markers must not
# contain whitespace, path separators, or leading dashes.
_SAFE_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
# Match desktop.training_worker.RUN_ID_PATTERN exactly.
_RUN_ID_TOKEN = re.compile(r"[A-Za-z0-9._-]{1,100}")
_ENV_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CONTAINER_NAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]+")

PYTHON_VERSION_PROBE = """\
import sys
print("python=%d.%d.%d" % sys.version_info[:3])
if sys.version_info < (3, 10):
    print("Training requires Python 3.10 or newer", file=sys.stderr)
    raise SystemExit(2)
"""

GPU_PROBE = """\
try:
    import torch
    available = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if available else ""
except Exception as exc:
    print("cuda_available=False gpu= error=%s" % str(exc).replace("\\n", " "))
else:
    print("cuda_available=%s gpu=%s" % (available, name))
"""

PROJECT_ROOT_PROBE = """\
from pathlib import Path
import sys

root = Path(sys.argv[1])
required = ("desktop/training_worker.py", "desktop/core.py", "osuT5/train.py")
missing = [name for name in required if not (root / name).is_file()]
if not (root / "configs/train").is_dir():
    missing.append("configs/train")
if missing:
    print("Project root is missing: " + ", ".join(missing), file=sys.stderr)
    raise SystemExit(2)
print("project_root=" + str(root))
"""

TRAINING_PATHS_PROBE = """\
import os
from pathlib import Path
import sys

dataset, run_dir = (Path(value) for value in sys.argv[1:3])
errors = []
if not dataset.is_dir() or not (dataset / "metadata.parquet").is_file():
    errors.append("MMRS dataset must contain metadata.parquet: " + str(dataset))
if run_dir.exists() and not run_dir.is_dir():
    errors.append("Run output is not a directory: " + str(run_dir))
parent = run_dir
while not parent.exists() and parent != parent.parent:
    parent = parent.parent
if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
    errors.append("Run output parent is not writable: " + str(parent))
if errors:
    print("; ".join(errors), file=sys.stderr)
    raise SystemExit(2)
print("dataset_path=" + str(dataset))
print("run_dir=" + str(run_dir))
"""

# These scripts run inside Linux containers. Match whole NUL-delimited
# environment entries, never run-id substrings. Exit 3 means no observable
# matching process; exit 1 means a matched process could not be controlled.
_PROCESS_SCAN_SCRIPT = f"""\
import os
import sys

marker = ({(RUN_ID_ENV + "=")!r} + sys.argv[1]).encode("utf-8")

def run_environ(pid):
    with open("/proc/%d/environ" % pid, "rb") as stream:
        return stream.read().split(b"\\x00")

processes = []
for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    pid = int(entry)
    if pid <= 1 or pid == os.getpid():
        continue
    try:
        environ = run_environ(pid)
    except OSError:
        continue
    if marker in environ:
        processes.append((pid, environ))
matched = []
failed = []
"""

CANCEL_SCRIPT = _PROCESS_SCAN_SCRIPT + """\
import errno
import signal

if sys.argv[2] not in ("SIGTERM", "SIGKILL"):
    raise SystemExit("Unsupported cancellation signal")
sig = getattr(signal, sys.argv[2])
# Snapshot all matches before signalling; killing a parent must not hide its
# children from the scan. Recheck identity immediately before each signal.
for pid, _ in reversed(processes):
    pidfd = None
    try:
        if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
            try:
                pidfd = os.pidfd_open(pid)
            except OSError as exc:
                if exc.errno not in (errno.ENOSYS, errno.EINVAL):
                    raise
        if marker not in run_environ(pid):
            continue
        if pidfd is not None:
            signal.pidfd_send_signal(pidfd, sig)
        else:
            os.kill(pid, sig)
        matched.append(pid)
    except ProcessLookupError:
        pass
    except OSError as exc:
        failed.append(pid)
        print("cancel_error=%d:%s" % (pid, exc), file=sys.stderr)
    finally:
        if pidfd is not None:
            os.close(pidfd)
print("cancelled=" + ",".join(str(pid) for pid in matched))
raise SystemExit(1 if failed else (0 if matched else 3))
"""

STOP_SCRIPT = _PROCESS_SCAN_SCRIPT + """\
stop_marker = b"TORII_TRAIN_STOP_FILE="
for pid, environ in processes:
    stop_path = next((os.fsdecode(item.split(b"=", 1)[1]) for item in environ
                      if item.startswith(stop_marker)), "")
    try:
        if not os.path.isabs(stop_path):
            raise OSError("Run has no absolute cooperative stop-file path")
        os.makedirs(os.path.dirname(stop_path), exist_ok=True)
        with open(stop_path, "a"):
            pass
        matched.append(pid)
    except OSError as exc:
        failed.append(pid)
        print("stop_error=%d:%s" % (pid, exc), file=sys.stderr)
print("stop_requested=" + ",".join(str(pid) for pid in matched))
raise SystemExit(1 if failed else (0 if matched else 3))
"""


# This is deliberately read-only. It has no Docker lifecycle operation and no
# signal calls: the controller uses it after a client disconnects to establish
# whether the run-owned worker is still alive and whether the worker published
# a terminal status. The bounded status read prevents a corrupt artifact from
# turning an inspection into an unbounded transfer.
STATUS_SCRIPT = f"""\
import json
import os
import sys

MAX_STATUS_BYTES = 1024 * 1024
run_id = sys.argv[1]
status_path = sys.argv[2]
marker = ({(RUN_ID_ENV + "=")!r} + run_id).encode("utf-8")

status_present = False
status_valid = False
status_record = None
status_error = ""
try:
    status_present = os.path.isfile(status_path)
    if status_present:
        raw = open(status_path, "rb").read(MAX_STATUS_BYTES + 1)
        if len(raw) > MAX_STATUS_BYTES:
            status_error = "status record exceeds inspection limit"
        else:
            candidate = json.loads(raw.decode("utf-8"))
            if isinstance(candidate, dict) and (not candidate.get("run_id") or candidate.get("run_id") == run_id):
                status_record = candidate
                status_valid = True
            else:
                status_error = "status record has the wrong run id or shape"
except (OSError, UnicodeError, ValueError) as exc:
    status_error = str(exc)

pids = []
scan_errors = 0
try:
    proc_entries = os.listdir("/proc")
except OSError:
    proc_entries = []
    scan_errors = 1
for entry in proc_entries:
    if not entry.isdigit():
        continue
    pid = int(entry)
    if pid <= 1 or pid == os.getpid():
        continue
    try:
        with open("/proc/%d/environ" % pid, "rb") as stream:
            environ = stream.read().split(b"\\x00")
    except OSError:
        scan_errors += 1
        continue
    if marker in environ:
        pids.append(pid)

result = {{
    "run_id": run_id,
    "status": status_record.get("status") if status_record else None,
    "message": (status_record or {{}}).get("message") or (status_record or {{}}).get("error") or "",
    "record": status_record,
    "status_present": status_present,
    "status_valid": status_valid,
    "status_error": status_error,
    "process_pids": pids,
    "process_alive": bool(pids),
    "scan_complete": scan_errors == 0,
    "scan_errors": scan_errors,
}}
print(json.dumps(result, separators=(",", ":")), flush=True)
"""


class PathMappingError(ValueError):
    """A path cannot be mapped between the host and the training target."""


@dataclass(frozen=True)
class Command:
    """An argument-list command for the job controller to spawn."""

    program: str
    args: tuple = ()
    cwd: str | None = None
    env: dict | None = None

    def __post_init__(self):
        program = str(self.program)
        args = tuple(str(arg) for arg in self.args)
        cwd = None if self.cwd is None else str(self.cwd)
        if not program.strip() or "\x00" in program:
            raise ValueError("Command program is empty or contains a null character")
        if any("\x00" in arg for arg in args) or (cwd is not None and "\x00" in cwd):
            raise ValueError("Command contains a null character")
        object.__setattr__(self, "program", program)
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "cwd", cwd)
        object.__setattr__(self, "env", None if self.env is None else _validated_env(self.env))

    def argv(self) -> list[str]:
        return [self.program, *self.args]


def _token(value, label, pattern=_SAFE_TOKEN) -> str:
    text = str(value if value is not None else "").strip()
    if not pattern.fullmatch(text):
        raise ValueError(f"{label} is not a valid name: {value!r}")
    return text


def _python_executable(value) -> str:
    """Keep interpreter paths (including spaces) as one argv element."""
    text = str(value if value is not None else "").strip()
    if not text or text.startswith("-") or any(char in text for char in "\x00\r\n"):
        raise ValueError("Python executable is invalid")
    if "/" not in text and "\\" not in text and any(char.isspace() for char in text):
        raise ValueError("Python executable must be a name or a path")
    return text


def _normalize_local(value, *, base=None) -> str:
    text = str(value if value is not None else "").strip()
    if not text:
        raise ValueError("Path is required")
    if "\x00" in text:
        raise ValueError("Path contains a null character")
    path = Path(os.path.expandvars(text)).expanduser()
    if not path.is_absolute():
        if base is None:
            raise ValueError(f"Path must be absolute: {text}")
        path = Path(base) / path
    return str(path.resolve())


def _normalize_posix(value, label) -> str:
    text = str(value if value is not None else "").strip()
    if not text:
        raise ValueError(f"{label} is required")
    if "\x00" in text:
        raise ValueError(f"{label} contains a null character")
    path = PurePosixPath(text)
    if not path.is_absolute():
        raise ValueError(f"{label} must be an absolute POSIX path: {text}")
    if ".." in path.parts:
        raise ValueError(f"{label} must not contain '..': {text}")
    return str(path)


def _validated_env(env) -> dict:
    result = {}
    for key, value in dict(env or {}).items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError(f"Environment variable {key!r} must be a string pair")
        if not _ENV_KEY.fullmatch(key):
            raise ValueError(f"Environment variable name is invalid: {key!r}")
        if "\x00" in value:
            raise ValueError(f"Environment variable {key} contains a null character")
        result[key] = value
    return result


def _validated_overrides(overrides) -> tuple:
    result = []
    for override in tuple(overrides or ()):
        text = str(override)
        key, sep, _ = text.partition("=")
        if not sep or not key or key.startswith("-") or re.search(r"\s", key) or "\x00" in text or "\n" in text or "\r" in text:
            raise ValueError(f"Invalid Hydra override: {override!r}")
        result.append(text)
    return tuple(result)


def _validated_mappings(mappings) -> tuple:
    result = []
    for mapping in tuple(mappings or ()):
        if not isinstance(mapping, PathMapping):
            raise ValueError("Mappings must be PathMapping values")
        result.append(mapping)
    return tuple(result)


@dataclass(frozen=True)
class PathMapping:
    """An explicit mount: ``local`` host directory to ``target`` POSIX directory."""

    local: str
    target: str

    def __post_init__(self):
        object.__setattr__(self, "local", _normalize_local(self.local))
        object.__setattr__(self, "target", _normalize_posix(self.target, "Mapping target"))

    @property
    def local_path(self) -> Path:
        return Path(self.local)


@dataclass(frozen=True)
class LocalTarget:
    """The host Python environment that runs the trainer directly."""

    python_path: str = sys.executable
    project_root: str = str(ROOT)

    def __post_init__(self):
        text = str(self.python_path if self.python_path else "").strip()
        if not text:
            raise ValueError("Python interpreter path is required")
        object.__setattr__(self, "python_path", _python_executable(_expand_local(text)))
        object.__setattr__(self, "project_root", _normalize_local(self.project_root))

    @property
    def kind(self) -> str:
        return LOCAL_PYTHON


def _expand_local(text: str) -> str:
    if "\x00" in text:
        raise ValueError("Path contains a null character")
    return str(Path(os.path.expandvars(text)).expanduser())


@dataclass(frozen=True)
class ComposeTarget:
    """The local Docker Desktop stack managed by a compose file."""

    compose_file: str = str(ROOT / "compose.yaml")
    service: str = _DEFAULT_SERVICE
    project_root: str = _DEFAULT_PROJECT_ROOT
    context: str = ""
    mappings: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "compose_file", _normalize_local(self.compose_file))
        object.__setattr__(self, "service", _token(self.service, "Compose service"))
        object.__setattr__(self, "project_root", _normalize_posix(self.project_root, "Project root"))
        object.__setattr__(self, "context", str(self.context).strip() or _DEFAULT_CONTEXT)
        if _token(self.context, "Docker context") != self.context:
            raise ValueError("Docker context is not a valid name")
        object.__setattr__(self, "mappings", _validated_mappings(self.mappings))

    @property
    def kind(self) -> str:
        return DOCKER_COMPOSE


@dataclass(frozen=True)
class ContainerTarget:
    """A selected existing container, reached through a Docker context."""

    container: str = ""
    project_root: str = ""
    context: str = ""
    mappings: tuple = ()
    kind: str = DOCKER_CONTAINER

    def __post_init__(self):
        if self.kind not in {DOCKER_CONTAINER, DOCKER_REMOTE}:
            raise ValueError(f"Unsupported container backend: {self.kind}")
        object.__setattr__(self, "container", _token(self.container, "Container name"))
        if not _CONTAINER_NAME.fullmatch(self.container):
            raise ValueError(f"Container name is not a valid Docker name: {self.container!r}")
        object.__setattr__(self, "project_root", _normalize_posix(self.project_root, "Project root"))
        object.__setattr__(self, "context", str(self.context).strip() or _DEFAULT_CONTEXT)
        if _token(self.context, "Docker context") != self.context:
            raise ValueError("Docker context is not a valid name")
        object.__setattr__(self, "mappings", _validated_mappings(self.mappings))


def default_mappings(repo_root=ROOT, datasets_dir=None) -> tuple:
    """Compose mount assumptions for a daemon that can access these host paths.

    DATASETS_DIR follows the CLI environment; a caller using a Compose .env
    file or a remote daemon must supply its actual mount mappings explicitly.
    """
    repo = Path(_normalize_local(repo_root))
    datasets = _normalize_local(datasets_dir or os.environ.get("DATASETS_DIR") or "datasets", base=repo)
    return (
        PathMapping(str(repo), _DEFAULT_PROJECT_ROOT),
        PathMapping(datasets, _DEFAULT_DATASETS_ROOT),
    )


def target_from_settings(settings, *, compose_file=None, service=_DEFAULT_SERVICE, mappings=()):
    """Build the runtime target for validated training settings."""
    backend = str(settings.get("backend", ""))
    if backend == LOCAL_PYTHON:
        return LocalTarget(python_path=str(settings.get("python_path") or sys.executable))
    project_root = str(settings.get("container_project", "")).strip()
    context = str(settings.get("docker_context", "")).strip()
    if backend == DOCKER_COMPOSE:
        file = Path(compose_file) if compose_file else ROOT / "compose.yaml"
        return ComposeTarget(
            compose_file=str(file),
            service=service,
            project_root=project_root or _DEFAULT_PROJECT_ROOT,
            context=context,
            mappings=mappings,
        )
    if backend in {DOCKER_CONTAINER, DOCKER_REMOTE}:
        return ContainerTarget(
            container=str(settings.get("container_name", "")).strip(),
            project_root=project_root,
            context=context,
            mappings=mappings,
            kind=backend,
        )
    raise ValueError(f"Unsupported training backend: {backend!r}")


def target_name(target) -> str:
    """The container/service a docker command acts on."""
    if isinstance(target, ComposeTarget):
        return target.service
    if isinstance(target, ContainerTarget):
        return target.container
    if isinstance(target, LocalTarget):
        return "local Python"
    raise TypeError(f"Unsupported training target: {target!r}")


def map_to_target(target, path) -> str:
    """Map a host path onto the target, or raise PathMappingError.

    For Docker targets the path must fall under the most specific mapped
    local root and the result is the POSIX container path. The local Python
    target maps identity (relative paths resolve against its project root).
    """
    text = str(path if path is not None else "")
    if "\x00" in text:
        raise PathMappingError("Path contains a null character")
    if isinstance(target, LocalTarget):
        return _normalize_local(text, base=target.project_root)
    if not isinstance(target, (ComposeTarget, ContainerTarget)):
        raise TypeError(f"Unsupported training target: {target!r}")
    candidate = Path(os.path.expandvars(text)).expanduser() if text.strip() else None
    if candidate is None or not candidate.is_absolute():
        raise PathMappingError(f"Path must be absolute to map onto {target_name(target)}: {text or '(empty)'}")
    candidate = candidate.resolve()
    best = None
    for mapping in sorted(target.mappings, key=lambda item: len(Path(item.local).parts), reverse=True):
        if candidate.is_relative_to(mapping.local_path):
            best = mapping
            break
    if best is None:
        raise PathMappingError(
            f"No path mapping covers {candidate} on {target_name(target)}; "
            "stage it explicitly or add a PathMapping"
        )
    relative = candidate.relative_to(best.local_path)
    return str(PurePosixPath(best.target, *relative.parts))


def map_to_local(target, path) -> Path:
    """Map a target path back onto the host, for retrieving run artifacts."""
    text = str(path if path is not None else "")
    if "\x00" in text:
        raise PathMappingError("Path contains a null character")
    if isinstance(target, LocalTarget):
        return Path(_normalize_local(text, base=target.project_root))
    if not isinstance(target, (ComposeTarget, ContainerTarget)):
        raise TypeError(f"Unsupported training target: {target!r}")
    try:
        posix = PurePosixPath(_normalize_posix(text, "Target path"))
    except ValueError as exc:
        raise PathMappingError(str(exc)) from exc
    best = None
    for mapping in sorted(target.mappings, key=lambda item: len(PurePosixPath(item.target).parts), reverse=True):
        if posix.is_relative_to(PurePosixPath(mapping.target)):
            best = mapping
            break
    if best is None:
        raise PathMappingError(
            f"No path mapping covers {posix} on {target_name(target)}; "
            "copy it explicitly or add a PathMapping"
        )
    relative = posix.relative_to(PurePosixPath(best.target))
    local = best.local_path.joinpath(*relative.parts).resolve()
    if not local.is_relative_to(best.local_path):
        raise PathMappingError(f"Target path escapes its local mapping: {posix}")
    return local


def _docker_head(target) -> list:
    if isinstance(target, ComposeTarget):
        return [DOCKER_PROGRAM, "--context", target.context, "compose", "-f", target.compose_file]
    if isinstance(target, ContainerTarget):
        return [DOCKER_PROGRAM, "--context", target.context]
    raise TypeError(f"Command construction requires a Docker target, not {target!r}")


def _exec_command(target, arguments, *, env_pairs=(), workdir=None, interactive=False) -> Command:
    head = _docker_head(target) + ["exec"]
    if isinstance(target, ComposeTarget):
        head.append("-T")
    if interactive:
        head.append("-i")
    for key, value in _validated_env(dict(env_pairs)).items():
        head += ["-e", f"{key}={value}"]
    if workdir is not None:
        head += ["-w", _normalize_posix(workdir, "Working directory")]
    head.append(target_name(target))
    return Command(head[0], tuple(head[1:]) + tuple(arguments))


@dataclass(frozen=True)
class TrainingLaunch:
    """One training run request in the selected runtime."""

    preset: str
    run_id: str
    overrides: tuple = ()
    env: dict = field(default_factory=dict)
    python: str = "python"

    def __post_init__(self):
        object.__setattr__(self, "preset", _token(self.preset, "Training preset"))
        object.__setattr__(self, "run_id", _token(self.run_id, "Run id", _RUN_ID_TOKEN))
        object.__setattr__(self, "python", _python_executable(self.python))
        object.__setattr__(self, "overrides", _validated_overrides(self.overrides))
        object.__setattr__(self, "env", _validated_env(self.env))


def launch_command(target, launch) -> Command:
    """Build the trainer launch command for the target.

    The launch always carries ``MAPPERATORINATOR_RUN_ID`` so
    :func:`cancel_command` can find exactly this run's process inside the
    container. Docker targets encode the environment and working directory
    as ``exec`` flags; the local target returns them as ``cwd``/``env``.
    """
    if not isinstance(launch, TrainingLaunch):
        raise TypeError("launch must be a TrainingLaunch")
    if isinstance(target, LocalTarget):
        script = str(Path(target.project_root) / "osuT5" / "train.py")
        arguments = ("-u", script, "-cn", launch.preset, *launch.overrides)
        env = {**launch.env, RUN_ID_ENV: launch.run_id, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
        return Command(target.python_path, arguments, cwd=target.project_root, env=env)
    env_pairs = {**launch.env, RUN_ID_ENV: launch.run_id, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}.items()
    arguments = (launch.python, "-u", TRAINER_SCRIPT, "-cn", launch.preset, *launch.overrides)
    return _exec_command(target, arguments, env_pairs=env_pairs, workdir=target.project_root)


def worker_launch_command(target, run_id, stop_file, *, python="python") -> Command:
    """Launch the worker as a module with its JSON request supplied on stdin.

    stop_file must equal request["run_dir"] / f".{run_id}.stop", since the
    worker derives that same path. Stdin is closed by the controller after JSON.
    """
    run_id = _token(run_id, "Run id", _RUN_ID_TOKEN)
    if isinstance(target, LocalTarget):
        stop_path = _normalize_local(stop_file, base=target.project_root)
        env = {
            RUN_ID_ENV: run_id,
            "TORII_TRAIN_STOP_FILE": stop_path,
            "PYTHONUNBUFFERED": "1",
            "PYTHONUTF8": "1",
        }
        return Command(
            target.python_path,
            ("-u", "-m", "desktop.training_worker", "--request", "-", "--run-id", run_id),
            cwd=target.project_root,
            env=env,
        )
    python = _python_executable(python)
    stop_path = _normalize_posix(stop_file, "Stop file")
    env_pairs = [
        (RUN_ID_ENV, run_id),
        ("TORII_TRAIN_STOP_FILE", stop_path),
        ("PYTHONUNBUFFERED", "1"),
        ("PYTHONUTF8", "1"),
    ]
    arguments = (python, "-u", "-m", "desktop.training_worker", "--request", "-", "--run-id", run_id)
    return _exec_command(
        target, arguments, env_pairs=env_pairs, workdir=target.project_root, interactive=True
    )


def exec_command(target, arguments, *, env_pairs=(), workdir=None, interactive=False) -> Command:
    """Build a target-side command for probes and run-scoped staging."""
    if isinstance(target, LocalTarget):
        raise TypeError("exec_command requires a Docker target")
    return _exec_command(target, arguments, env_pairs=env_pairs, workdir=workdir, interactive=interactive)


def copy_to_container_command(target, source, destination) -> Command:
    """Copy a host path to a selected Docker target."""
    local = _normalize_local(source, base=Path.cwd())
    destination = _normalize_posix(destination, "Destination").rstrip("/") + "/"
    if isinstance(target, ComposeTarget):
        return Command(
            DOCKER_PROGRAM,
            ("--context", target.context, "compose", "-f", target.compose_file,
             "cp", local, f"{target.service}:{destination}"),
        )
    if isinstance(target, ContainerTarget):
        return Command(
            DOCKER_PROGRAM,
            ("--context", target.context, "cp", local, f"{target.container}:{destination}"),
        )
    raise TypeError("copy_to_container_command requires a Docker target")


def copy_from_container_command(target, source, destination) -> Command:
    """Copy a target path back to a host directory."""
    local = _normalize_local(destination, base=Path.cwd())
    source = _normalize_posix(source, "Source").rstrip("/") + "/."
    if isinstance(target, ComposeTarget):
        return Command(
            DOCKER_PROGRAM,
            ("--context", target.context, "compose", "-f", target.compose_file,
             "cp", f"{target.service}:{source}", local),
        )
    if isinstance(target, ContainerTarget):
        return Command(
            DOCKER_PROGRAM,
            ("--context", target.context, "cp", f"{target.container}:{source}", local),
        )
    raise TypeError("copy_from_container_command requires a Docker target")


def cancel_command(target, run_id, *, force=False, python="python") -> Command | None:
    """Request a safe stop, or force-kill only the matching run process.

    Docker targets create the run's shared stop file through the launch
    process environment. A force request sends SIGKILL to matching PIDs only.
    Exit 3 means no matching process was observable, not proof of completion.
    Local targets return None: the controller writes the stop file and owns
    process-tree termination. The container is never stopped.
    """
    run_id = _token(run_id, "Run id", _RUN_ID_TOKEN)
    python = _python_executable(python)
    if isinstance(target, LocalTarget):
        return None
    if force:
        return _exec_command(target, (python, "-c", CANCEL_SCRIPT, run_id, "SIGKILL"))
    return _exec_command(target, (python, "-c", STOP_SCRIPT, run_id))


def status_command(target, run_id, status_path, *, python="python") -> Command:
    """Inspect one container run without changing container or process state.

    The target-side script reads the run status artifact and scans every
    visible process environment for an exact run-id marker. It never sends a
    signal and never invokes a Docker lifecycle command.
    """
    run_id = _token(run_id, "Run id", _RUN_ID_TOKEN)
    python = _python_executable(python)
    if isinstance(target, LocalTarget):
        raise TypeError("status_command requires a Docker target")
    status_path = _normalize_posix(status_path, "Status path")
    return _exec_command(target, (python, "-c", STATUS_SCRIPT, run_id, status_path))


# Descriptive aliases keep the inspection seam discoverable to callers that
# use the longer operation name.
run_status_command = status_command
inspect_run_command = status_command


def python_version_probe(target, *, python="python") -> Command | None:
    """Probe the Python version; prints ``python=X.Y.Z`` on success."""
    python = _python_executable(python)
    if isinstance(target, LocalTarget):
        return Command(target.python_path, ("-c", PYTHON_VERSION_PROBE), cwd=target.project_root)
    return _exec_command(target, (python, "-c", PYTHON_VERSION_PROBE))


def project_root_probe(target, *, python="python") -> Command | None:
    """Check container worker, trainer, and config paths without importing them.

    Local targets return ``None``; the controller checks the host filesystem.
    Exit 2 means the selected directory is not a training checkout.
    """
    if isinstance(target, LocalTarget):
        return None
    return _exec_command(target, (_python_executable(python), "-c", PROJECT_ROOT_PROBE, target.project_root))


def training_paths_probe(target, dataset_path, run_dir, *, python="python") -> Command:
    """Check target-visible MMRS input and output paths without creating files.

    Paths are explicit target paths, not implicitly staged or host-mapped.
    A successful output-permission check cannot guarantee future disk space.
    """
    if isinstance(target, LocalTarget):
        dataset = _normalize_local(dataset_path, base=target.project_root)
        output = _normalize_local(run_dir, base=target.project_root)
        return Command(target.python_path, ("-c", TRAINING_PATHS_PROBE, dataset, output), cwd=target.project_root)
    dataset = _normalize_posix(dataset_path, "Dataset path")
    output = _normalize_posix(run_dir, "Run directory")
    return _exec_command(target, (_python_executable(python), "-c", TRAINING_PATHS_PROBE, dataset, output))


def gpu_probe(target, *, python="python") -> Command | None:
    """Probe CUDA availability; prints ``cuda_available=<bool> gpu=<name>``."""
    python = _python_executable(python)
    if isinstance(target, LocalTarget):
        return Command(target.python_path, ("-c", GPU_PROBE), cwd=target.project_root)
    return _exec_command(target, (python, "-c", GPU_PROBE))


def compose_up_command(target) -> Command:
    """Start only the selected Compose service before executing its worker."""
    if not isinstance(target, ComposeTarget):
        raise TypeError("compose_up_command requires a ComposeTarget")
    return Command(
        DOCKER_PROGRAM,
        ("--context", target.context, "compose", "-f", target.compose_file, "up", "-d", "--no-deps", target.service),
    )
