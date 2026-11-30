"""Command-construction contracts for the desktop training runtime adapters.

Docker is never invoked. Commands are checked as argv, and embedded control
scripts run against a synthetic /proc filesystem without sending signals.
Small Python subprocess checks exercise the worker import and read-only path
preflight against temporary fixtures without importing the trainer.
"""

from contextlib import redirect_stdout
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

from desktop.core import ROOT
from desktop.training_backends import (
    CANCEL_SCRIPT,
    Command,
    DOCKER_PROGRAM,
    GPU_PROBE,
    LOCAL_PYTHON,
    PYTHON_VERSION_PROBE,
    PROJECT_ROOT_PROBE,
    RUN_ID_ENV,
    STATUS_SCRIPT,
    STOP_SCRIPT,
    TRAINER_SCRIPT,
    TRAINING_PATHS_PROBE,
    ComposeTarget,
    ContainerTarget,
    LocalTarget,
    PathMapping,
    PathMappingError,
    TrainingLaunch,
    cancel_command,
    compose_up_command,
    copy_from_container_command,
    copy_to_container_command,
    default_mappings,
    exec_command,
    gpu_probe,
    launch_command,
    map_to_local,
    map_to_target,
    project_root_probe,
    python_version_probe,
    status_command,
    target_from_settings,
    training_paths_probe,
    worker_launch_command,
)
from desktop.training_core import load_training_settings


def container_target(**changes):
    values = {
        "container": "mapperatorinator_train",
        "project_root": "/workspace/Mapperatorinator",
        "context": "gpu-box",
        "mappings": default_mappings(datasets_dir=ROOT / "datasets"),
    }
    values.update(changes)
    return ContainerTarget(**values)


def compose_target(**changes):
    values = {"context": "gpu-box", "mappings": default_mappings(datasets_dir=ROOT / "datasets")}
    values.update(changes)
    return ComposeTarget(**values)


def local_target(**changes):
    values = {"python_path": sys.executable, "project_root": str(ROOT)}
    values.update(changes)
    return LocalTarget(**values)


class TargetConstructionTests(unittest.TestCase):
    def test_local_python_settings_build_local_target(self):
        settings = load_training_settings({"backend": "local_python"})
        target = target_from_settings(settings)
        self.assertIsInstance(target, LocalTarget)
        self.assertEqual(target.kind, LOCAL_PYTHON)
        self.assertEqual(target.python_path, sys.executable)

    def test_compose_settings_build_compose_target_with_defaults(self):
        target = target_from_settings(load_training_settings({"backend": "docker_compose"}))
        self.assertIsInstance(target, ComposeTarget)
        self.assertEqual(target.kind, "docker_compose")
        self.assertEqual(target.context, "default")
        self.assertEqual(target.service, "mapperatorinator")
        self.assertEqual(target.project_root, "/workspace/Mapperatorinator")
        self.assertEqual(Path(target.compose_file), (ROOT / "compose.yaml").resolve())

    def test_container_and_remote_settings_select_context_and_kind(self):
        local_container = target_from_settings(load_training_settings({
            "backend": "docker_container",
            "container_name": "mapperatorinator_train",
        }))
        self.assertIsInstance(local_container, ContainerTarget)
        self.assertEqual(local_container.kind, "docker_container")
        self.assertEqual(local_container.context, "default")
        remote = target_from_settings(load_training_settings({
            "backend": "docker_remote",
            "docker_context": "gpu-box",
            "container_name": "train-remote-1",
        }))
        self.assertEqual(remote.kind, "docker_remote")
        self.assertEqual(remote.context, "gpu-box")

    def test_container_backends_require_a_container_name(self):
        for backend in ("docker_container", "docker_remote"):
            settings = load_training_settings({"backend": backend})
            with self.subTest(backend=backend):
                with self.assertRaisesRegex(ValueError, "Container name"):
                    target_from_settings(settings)

    def test_invalid_names_are_rejected(self):
        cases = [
            ("container", {"container": "has space"}),
            ("context", {"context": "has space"}),
            ("project_root", {"project_root": "relative/root"}),
            ("project_root", {"project_root": "C:\\windows\\root"}),
            ("project_root", {"project_root": "/workspace/../escape"}),
        ]
        for field, change in cases:
            with self.subTest(field=field, change=change):
                with self.assertRaises(ValueError):
                    container_target(**change)

    def test_mappings_must_be_absolute_pairs(self):
        with self.assertRaises(ValueError):
            PathMapping("relative/local", "/workspace/x")
        with self.assertRaises(ValueError):
            PathMapping(str(ROOT), "workspace/x")
        with self.assertRaises(ValueError):
            PathMapping(str(ROOT), "C:\\workspace\\x")


class PathMappingTests(unittest.TestCase):
    def setUp(self):
        self._temp = tempfile.TemporaryDirectory()
        self.unmapped_root = Path(self._temp.name)

    def tearDown(self):
        self._temp.cleanup()

    def test_longest_mapping_wins_like_compose_mounts(self):
        target = container_target()
        self.assertEqual(
            map_to_target(target, ROOT / "datasets" / "my_dataset"),
            "/workspace/datasets/my_dataset",
        )
        self.assertEqual(
            map_to_target(target, ROOT / "osuT5" / "train.py"),
            "/workspace/Mapperatorinator/osuT5/train.py",
        )

    def test_unmapped_host_path_raises(self):
        target = container_target()
        with self.assertRaises(PathMappingError):
            map_to_target(target, self.unmapped_root / "run-output" / "adapter")

    def test_relative_paths_require_a_local_base(self):
        with self.assertRaises(PathMappingError):
            map_to_target(container_target(), "datasets/my_dataset")
        local = local_target(project_root=str(ROOT))
        self.assertEqual(
            map_to_target(local, "datasets/my_dataset"),
            str((ROOT / "datasets" / "my_dataset").resolve()),
        )

    def test_map_round_trip_returns_the_original_host_path(self):
        target = container_target()
        host = ROOT / "datasets" / "my_dataset" / "data"
        self.assertEqual(map_to_local(target, map_to_target(target, host)), host.resolve())

    def test_unmapped_target_path_raises_on_retrieval(self):
        with self.assertRaises(PathMappingError):
            map_to_local(container_target(), "/workspace/elsewhere/adapter")
        with self.assertRaises(PathMappingError):
            map_to_local(container_target(), "workspace/relative")

    def test_local_target_maps_identity(self):
        target = local_target(project_root=str(ROOT))
        host = ROOT / "training-runs"
        self.assertEqual(map_to_target(target, host), str(host.resolve()))
        self.assertEqual(map_to_local(target, str(host.resolve())), host.resolve())

    def test_null_bytes_are_rejected(self):
        with self.assertRaises(PathMappingError):
            map_to_target(container_target(), "datasets/a\x00b")
        with self.assertRaises(ValueError):
            PathMapping("a\x00b", "/workspace/x")

    def test_target_paths_must_stay_posix_absolute(self):
        target = container_target()
        self.assertTrue(map_to_target(target, ROOT / "datasets").startswith("/workspace/"))


class LaunchCommandTests(unittest.TestCase):
    def launch(self, **changes):
        values = {
            "preset": "lora_v32",
            "run_id": "run.1-a",
            "overrides": ("optim.batch_size=4",),
            "env": {"WANDB_MODE": "offline"},
        }
        values.update(changes)
        return TrainingLaunch(**values)

    def test_local_launch_is_an_argv_list_with_cwd_and_env(self):
        target = local_target()
        command = launch_command(target, self.launch())
        self.assertEqual(command.program, sys.executable)
        self.assertEqual(
            command.args,
            ("-u", str(ROOT / "osuT5" / "train.py"), "-cn", "lora_v32", "optim.batch_size=4"),
        )
        self.assertEqual(command.cwd, str(ROOT))
        self.assertEqual(command.env[RUN_ID_ENV], "run.1-a")
        self.assertEqual(command.env["PYTHONUNBUFFERED"], "1")
        self.assertEqual(command.env["WANDB_MODE"], "offline")

    def test_container_launch_encodes_context_env_workdir_and_trainer(self):
        command = launch_command(container_target(), self.launch())
        self.assertEqual(command.program, DOCKER_PROGRAM)
        self.assertEqual(
            command.args,
            (
                "--context", "gpu-box", "exec",
                "-e", "WANDB_MODE=offline",
                "-e", f"{RUN_ID_ENV}=run.1-a",
                "-e", "PYTHONUNBUFFERED=1",
                "-e", "PYTHONUTF8=1",
                "-w", "/workspace/Mapperatorinator",
                "mapperatorinator_train",
                "python", "-u", TRAINER_SCRIPT, "-cn", "lora_v32", "optim.batch_size=4",
            ),
        )

    def test_compose_launch_execs_the_service(self):
        target = compose_target()
        command = launch_command(target, self.launch(env={}))
        self.assertEqual(
            command.args,
            (
                "--context", "gpu-box", "compose", "-f", str(Path(target.compose_file)), "exec", "-T",
                "-e", f"{RUN_ID_ENV}=run.1-a",
                "-e", "PYTHONUNBUFFERED=1",
                "-e", "PYTHONUTF8=1",
                "-w", "/workspace/Mapperatorinator",
                "mapperatorinator",
                "python", "-u", TRAINER_SCRIPT, "-cn", "lora_v32", "optim.batch_size=4",
            ),
        )

    def test_launch_input_validation(self):
        target = container_target()
        cases = [
            {"preset": "has space"},
            {"preset": "-cn"},
            {"preset": "../escape"},
            {"run_id": "has space"},
            {"overrides": ("-cn", "lora_v32")},
            {"overrides": ("noequals",)},
            {"overrides": ("key=new\nline",)},
            {"overrides": ("key=val\x00ue",)},
            {"env": {"1BAD": "x"}},
            {"env": {"WANDB_MODE": "a\x00b"}},
            {"python": "py thon"},
        ]
        for change in cases:
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    launch_command(target, self.launch(**change))

    def test_launch_requires_a_training_launch(self):
        with self.assertRaises(TypeError):
            launch_command(container_target(), {"preset": "lora_v32", "run_id": "r1"})

    def test_every_built_command_is_a_clean_argv_list(self):
        targets = (local_target(), container_target(), compose_target())
        built = []
        for target in targets:
            built.append(launch_command(target, self.launch()))
            built.append(python_version_probe(target))
            built.append(gpu_probe(target))
            root_probe = project_root_probe(target)
            if root_probe is not None:
                built.append(root_probe)
            cancel = cancel_command(target, "run.1-a")
            if cancel is not None:
                built.append(cancel)
            if not isinstance(target, LocalTarget):
                built.append(status_command(target, "run.1-a", "/runs/.run.1-a.status.json"))
        built.append(compose_up_command(compose_target()))
        for command in built:
            argv = command.argv()
            self.assertTrue(argv and all(isinstance(arg, str) and arg for arg in argv))


class ContextPropagationTests(unittest.TestCase):
    def commands_for(self, target):
        commands = [
            launch_command(target, TrainingLaunch(preset="lora_v32", run_id="run1")),
            python_version_probe(target),
            gpu_probe(target),
            project_root_probe(target),
            cancel_command(target, "run1"),
            cancel_command(target, "run1", force=True),
            status_command(target, "run1", "/runs/.run1.status.json"),
        ]
        return [command for command in commands if command is not None]

    def test_every_docker_operation_encodes_the_context(self):
        for target in (container_target(), compose_target()):
            with self.subTest(kind=target.kind):
                for command in self.commands_for(target):
                    self.assertEqual(
                        command.argv()[:3], [DOCKER_PROGRAM, "--context", "gpu-box"]
                    )
        local_container = ContainerTarget(
            container="mapperatorinator_train",
            project_root="/workspace/Mapperatorinator",
            mappings=default_mappings(),
        )
        for command in self.commands_for(local_container):
            self.assertEqual(command.argv()[1:3], ["--context", "default"])

    def test_commands_never_rely_on_a_shell(self):
        for target in (container_target(), compose_target()):
            for command in self.commands_for(target):
                argv = command.argv()
                self.assertNotIn("sh", argv)
                self.assertNotIn("bash", argv)
                self.assertNotIn("cmd", argv)
                if "-c" in argv:
                    self.assertTrue(argv[argv.index("-c") - 1].lower().startswith("python"))


class ProbeTests(unittest.TestCase):
    def test_snippets_compile_and_print_machine_readable_output(self):
        for snippet, marker in (
            (PYTHON_VERSION_PROBE, "python="),
            (GPU_PROBE, "cuda_available="),
            (PROJECT_ROOT_PROBE, "project_root="),
            (TRAINING_PATHS_PROBE, "dataset_path="),
            (CANCEL_SCRIPT, "cancelled="),
            (STOP_SCRIPT, "stop_requested="),
            (STATUS_SCRIPT, '"process_alive"'),
        ):
            compile(snippet, "<probe>", "exec")
            self.assertIn(marker, snippet)

    def test_local_probes_use_the_selected_interpreter(self):
        target = local_target()
        version = python_version_probe(target)
        self.assertEqual((version.program, version.args), (sys.executable, ("-c", PYTHON_VERSION_PROBE)))
        gpu = gpu_probe(target)
        self.assertEqual((gpu.program, gpu.args), (sys.executable, ("-c", GPU_PROBE)))
        self.assertIsNone(project_root_probe(target))

    def test_container_probes_exec_into_the_selected_target(self):
        target = container_target()
        version = python_version_probe(target)
        self.assertEqual(
            version.args,
            ("--context", "gpu-box", "exec", "mapperatorinator_train", "python", "-c", PYTHON_VERSION_PROBE),
        )
        gpu = gpu_probe(target)
        self.assertEqual(
            gpu.args,
            ("--context", "gpu-box", "exec", "mapperatorinator_train", "python", "-c", GPU_PROBE),
        )
        root = project_root_probe(target)
        self.assertEqual(
            root.args,
            ("--context", "gpu-box", "exec", "mapperatorinator_train", "python", "-c", PROJECT_ROOT_PROBE, "/workspace/Mapperatorinator"),
        )

    def test_compose_probes_resolve_the_service(self):
        target = compose_target()
        version = python_version_probe(target, python="python3")
        self.assertEqual(
            version.args,
            (
                "--context", "gpu-box", "compose", "-f", str(Path(target.compose_file)),
                "exec", "-T", "mapperatorinator", "python3", "-c", PYTHON_VERSION_PROBE,
            ),
        )


class CancellationTests(unittest.TestCase):
    def test_container_cancellation_requests_a_cooperative_stop_inside_the_container(self):
        command = cancel_command(container_target(), "run.1-a")
        self.assertEqual(
            command.args,
            (
                "--context", "gpu-box", "exec", "mapperatorinator_train",
                "python", "-c", STOP_SCRIPT, "run.1-a",
            ),
        )

    def test_force_escalation_kills_only_the_matching_run(self):
        normal = cancel_command(container_target(), "run1")
        forced = cancel_command(container_target(), "run1", force=True)
        self.assertIn(STOP_SCRIPT, normal.args)
        self.assertEqual(forced.args[-1], "SIGKILL")
        self.assertIn(CANCEL_SCRIPT, forced.args)

    def test_cancellation_never_stops_or_removes_containers(self):
        forbidden = {"stop", "down", "rm", "kill", "pause"}
        for target in (container_target(), compose_target()):
            with self.subTest(kind=target.kind):
                for force in (False, True):
                    command = cancel_command(target, "run1", force=force)
                    argv = command.argv()
                    self.assertNotIn("stop", argv)
                    self.assertTrue(forbidden.isdisjoint(argv))
                    self.assertIn("exec", argv)

    def test_local_cancellation_has_no_container_command(self):
        self.assertIsNone(cancel_command(local_target(), "run1"))

    def test_cancel_validates_the_run_id(self):
        target = container_target()
        for run_id in ("", "   ", "has space", "../escape", "a\x00b"):
            with self.subTest(run_id=run_id):
                with self.assertRaises(ValueError):
                    cancel_command(target, run_id)

    def test_cancel_script_only_matches_the_run_id_process(self):
        self.assertIn(f"{RUN_ID_ENV}=", CANCEL_SCRIPT)
        self.assertIn("/proc", CANCEL_SCRIPT)
        self.assertIn("os.kill", CANCEL_SCRIPT)
        self.assertIn("os.getpid", CANCEL_SCRIPT)
        self.assertIn("pid <= 1", CANCEL_SCRIPT)
        self.assertNotIn("docker", CANCEL_SCRIPT)
    def test_status_command_is_read_only_and_run_scoped(self):
        command = status_command(container_target(), "run1", "/runs/.run1.status.json")
        self.assertEqual(
            command.args,
            ("--context", "gpu-box", "exec", "mapperatorinator_train", "python", "-c", STATUS_SCRIPT,
             "run1", "/runs/.run1.status.json"),
        )
        self.assertNotIn("os.kill", STATUS_SCRIPT)
        for run_id in ("", "has space", "../escape"):
            with self.subTest(run_id=run_id), self.assertRaises(ValueError):
                status_command(container_target(), run_id, "/runs/status.json")


class ComposeLifecycleTests(unittest.TestCase):
    def test_compose_up_encodes_context_and_file(self):
        target = compose_target()
        command = compose_up_command(target)
        self.assertEqual(
            command.args,
            ("--context", "gpu-box", "compose", "-f", str(Path(target.compose_file)), "up", "-d", "--no-deps", target.service),
        )

    def test_compose_up_requires_a_compose_target(self):
        for target in (container_target(), local_target()):
            with self.subTest(kind=target.kind):
                with self.assertRaises(TypeError):
                    compose_up_command(target)


class _ControlScriptHarness:
    def run_control_script(self, script, environments, *, run_id="run1", extra_args=(), os_overrides=None, signal_overrides=None):
        """Execute real script logic against a synthetic Linux /proc filesystem."""
        killed = []
        real_open = open

        def synthetic_open(path, mode="r", *args, **kwargs):
            text = str(path)
            if text.startswith("/proc/") and text.endswith("/environ"):
                pid = int(text.split("/")[2])
                value = environments.get(pid)
                if callable(value):
                    value = value()
                if value is None:
                    raise PermissionError(text)
                return io.BytesIO(value)
            return real_open(path, mode, *args, **kwargs)

        fake_os = SimpleNamespace(
            listdir=lambda path: ["self", "1", "999", *map(str, environments)],
            getpid=lambda: 999,
            kill=lambda pid, sig: killed.append((pid, sig)),
            makedirs=os.makedirs,
            path=os.path,
            fsdecode=os.fsdecode,
        )
        for key, value in (os_overrides or {}).items():
            setattr(fake_os, key, value)
        fake_signal = SimpleNamespace(SIGTERM=15, SIGKILL=9, **(signal_overrides or {}))
        output = io.StringIO()
        with (
            patch.dict(sys.modules, {"os": fake_os, "signal": fake_signal}),
            patch("builtins.open", side_effect=synthetic_open),
            patch.object(sys, "argv", ["control", run_id, *extra_args]),
            patch.object(sys, "stderr", io.StringIO()),
            redirect_stdout(output),
        ):
            with self.assertRaises(SystemExit) as result:
                exec(compile(script, "<container-control>", "exec"), {})
        return result.exception.code, output.getvalue(), killed


class RuntimeRegressionTests(_ControlScriptHarness, unittest.TestCase):
    def test_force_cancel_matches_an_exact_environment_entry(self):
        marker = f"{RUN_ID_ENV}=run1".encode()
        environments = {
            1: marker + b"\0",
            999: marker + b"\0",
            20: marker + b"\0PATH=/bin\0",
            21: marker + b"0\0",
            22: b"NOT_" + marker + b"\0",
            23: b"OTHER=" + marker + b"\0",
            24: None,
        }
        code, output, killed = self.run_control_script(CANCEL_SCRIPT, environments, extra_args=("SIGKILL",))
        self.assertEqual(code, 0)
        self.assertEqual(killed, [(20, 9)])
        self.assertEqual(output, "cancelled=20\n")

    def test_stop_script_creates_only_the_selected_runs_stop_file(self):
        with tempfile.TemporaryDirectory() as directory:
            own = Path(directory) / "run output" / ".run1.stop"
            other = Path(directory) / "other" / ".run10.stop"
            environments = {
                20: f"{RUN_ID_ENV}=run1\0TORII_TRAIN_STOP_FILE={own}\0".encode(),
                21: f"{RUN_ID_ENV}=run10\0TORII_TRAIN_STOP_FILE={other}\0".encode(),
            }
            code, output, killed = self.run_control_script(STOP_SCRIPT, environments)
            self.assertEqual(code, 0)
            self.assertEqual(output, "stop_requested=20\n")
            self.assertTrue(own.is_file())
            self.assertFalse(other.exists())
            self.assertEqual(killed, [])

    def test_worker_launch_uses_module_imports_and_keeps_json_stdin(self):
        target = local_target()
        command = worker_launch_command(target, "run1", ROOT / "training-runs" / ".run1.stop")
        self.assertEqual(command.args[:3], ("-u", "-m", "desktop.training_worker"))
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        env.update(command.env)
        result = subprocess.run(
            [*command.argv(), "--help"], cwd=command.cwd, env=env,
            input="", capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--request", result.stdout)
        for target in (container_target(), compose_target()):
            command = worker_launch_command(target, "run1", "/runs/.run1.stop")
            self.assertIn("-i", command.args)
            self.assertIn("desktop.training_worker", command.args)
            self.assertIn("--request", command.args)

    def test_every_compose_exec_is_non_tty(self):
        target = compose_target()
        commands = ContextPropagationTests().commands_for(target)
        commands.append(worker_launch_command(target, "run1", "/runs/.run1.stop"))
        for command in commands:
            with self.subTest(argv=command.argv()[:8]):
                self.assertIn("-T", command.args)

    def test_reverse_mapping_rejects_parent_traversal(self):
        for path in ("/workspace/Mapperatorinator/../private", "/workspace/datasets/../../private"):
            with self.subTest(path=path), self.assertRaises(PathMappingError):
                map_to_local(container_target(), path)

    def test_reserved_run_marker_cannot_be_overridden(self):
        launch = TrainingLaunch(preset="lora_v32", run_id="run1", env={RUN_ID_ENV: "run10"})
        local = launch_command(local_target(), launch)
        self.assertEqual(local.env[RUN_ID_ENV], "run1")
        remote = launch_command(container_target(), launch)
        markers = [arg for arg in remote.args if arg.startswith(RUN_ID_ENV + "=")]
        self.assertEqual(markers, [RUN_ID_ENV + "=run1"])

    def test_compose_start_limits_startup_to_selected_service(self):
        command = compose_up_command(compose_target(service="trainer"))
        self.assertEqual(command.args[-1], "trainer")
        self.assertIn("--no-deps", command.args)

    def test_explicit_container_python_path_is_a_single_argument(self):
        interpreter = "/opt/train env/bin/python"
        command = worker_launch_command(container_target(), "run1", "/runs/.run1.stop", python=interpreter)
        self.assertIn(interpreter, command.args)


class RuntimeBoundaryTests(_ControlScriptHarness, unittest.TestCase):
    def test_force_cancel_rechecks_identity_after_the_scan(self):
        reads = iter([f"{RUN_ID_ENV}=run1\0".encode(), f"{RUN_ID_ENV}=other\0".encode()])
        code, _, killed = self.run_control_script(CANCEL_SCRIPT, {20: lambda: next(reads)}, extra_args=("SIGKILL",))
        self.assertEqual((code, killed), (3, []))

    def test_force_cancel_uses_and_closes_pidfds_when_available(self):
        sent, closed = [], []
        code, _, killed = self.run_control_script(
            CANCEL_SCRIPT, {20: f"{RUN_ID_ENV}=run1\0".encode()}, extra_args=("SIGKILL",),
            os_overrides={"pidfd_open": lambda pid: 120, "close": closed.append},
            signal_overrides={"pidfd_send_signal": lambda fd, sig: sent.append((fd, sig))},
        )
        self.assertEqual((code, killed, sent, closed), (0, [], [(120, 9)], [120]))

    def test_control_returns_not_found_for_an_unobservable_run(self):
        for script, args in ((STOP_SCRIPT, ()), (CANCEL_SCRIPT, ("SIGKILL",))):
            with self.subTest(script=script[-50:]):
                code, _, killed = self.run_control_script(script, {20: None, 21: b"PATH=/bin\0"}, extra_args=args)
                self.assertEqual((code, killed), (3, []))

    def test_control_reports_permission_errors_for_a_known_run(self):
        def deny_signal(pid, sig):
            raise PermissionError("synthetic permission failure")

        code, _, killed = self.run_control_script(
            CANCEL_SCRIPT, {20: f"{RUN_ID_ENV}=run1\0".encode()}, extra_args=("SIGKILL",),
            os_overrides={"kill": deny_signal},
        )
        self.assertEqual((code, killed), (1, []))
        code, _, killed = self.run_control_script(STOP_SCRIPT, {20: f"{RUN_ID_ENV}=run1\0".encode()})
        self.assertEqual((code, killed), (1, []))

    def test_worker_run_id_contract_is_enforced_before_spawn(self):
        for run_id in ("é-run", "r" * 101):
            with self.subTest(run_id=run_id), self.assertRaises(ValueError):
                worker_launch_command(container_target(), run_id, "/runs/stop")

    def test_command_rejects_nulls_at_the_spawn_boundary(self):
        for values in (("", ()), ("python", ("a\0b",)), ("py\0thon", ())):
            with self.subTest(values=values), self.assertRaises(ValueError):
                Command(*values)
        with self.assertRaises(ValueError):
            exec_command(container_target(), ("python",), env_pairs=(("BAD=NAME", "x"),))
        with self.assertRaises(ValueError):
            exec_command(container_target(), ("python",), workdir="relative")

    def test_shell_metacharacters_remain_literal_argv_and_env_values(self):
        override = "data.path='a b;$(`literal`),[x]'"
        value = 'a b;$(literal)`quote`"'
        launch = TrainingLaunch(preset="lora_v32", run_id="run1", overrides=(override,), env={"VALUE": value})
        for target in (local_target(), container_target(), compose_target()):
            command = launch_command(target, launch)
            self.assertEqual(command.args[-1], override)
            if isinstance(target, LocalTarget):
                self.assertEqual(command.env["VALUE"], value)
            else:
                self.assertIn("VALUE=" + value, command.args)

    def test_artifact_copy_commands_keep_context_and_directory_contents(self):
        destination = ROOT / "training-runs" / "run with spaces"
        for target in (container_target(), compose_target()):
            command = copy_from_container_command(target, "/runs/run with spaces/checkpoints", destination)
            self.assertEqual(command.argv()[:3], [DOCKER_PROGRAM, "--context", "gpu-box"])
            self.assertEqual(command.args[-2:], (f"{target.container if isinstance(target, ContainerTarget) else target.service}:/runs/run with spaces/checkpoints/.", str(destination.resolve())))
            command = copy_to_container_command(target, destination, "/runs/run with spaces")
            self.assertEqual(command.args[-2], str(destination.resolve()))
            self.assertTrue(command.args[-1].endswith(":/runs/run with spaces/"))
        for source, destination in (("", "/runs"), (str(ROOT), "/runs/../escape")):
            with self.subTest(source=source), self.assertRaises(ValueError):
                copy_to_container_command(container_target(), source, destination)
        with self.assertRaises(ValueError):
            copy_from_container_command(container_target(), "/runs", "")

    def test_default_dataset_mapping_honors_explicit_and_environment_paths(self):
        with patch.dict(os.environ, {"DATASETS_DIR": "custom datasets"}):
            mappings = default_mappings()
            self.assertEqual(mappings[1].local_path, (ROOT / "custom datasets").resolve())
            mappings = default_mappings(datasets_dir=ROOT / "explicit datasets")
            self.assertEqual(mappings[1].local_path, (ROOT / "explicit datasets").resolve())

    def test_root_preflight_rejects_an_unrelated_existing_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            command = project_root_probe(container_target(project_root="/target"))
            self.assertIn("-c", command.args)
            script = command.args[command.args.index("-c") + 1]
            result = subprocess.run([sys.executable, "-c", script, directory], capture_output=True, text=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("training_worker.py", result.stderr)
            result = subprocess.run([sys.executable, "-c", script, str(ROOT)], capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)


class PreflightRegressionTests(unittest.TestCase):
    def run_probe(self, command):
        return subprocess.run(command.argv(), cwd=command.cwd, capture_output=True, text=True, timeout=15)

    def test_status_script_reads_terminal_artifact_without_process_actions(self):
        with tempfile.TemporaryDirectory() as directory:
            status_path = Path(directory) / "run.status.json"
            status_path.write_text('{"run_id":"run1","status":"completed","message":"done"}', encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-c", STATUS_SCRIPT, "run1", str(status_path)],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["status"], "completed")
            self.assertTrue(payload["status_valid"])
            self.assertFalse(payload["process_alive"])
            self.assertIn("scan_complete", payload)
    def test_status_inspection_preserves_current_telemetry_record(self):
        with tempfile.TemporaryDirectory() as directory:
            status_path = Path(directory) / "run.status.json"
            record = {"run_id": "run1", "status": "running", "step": 17,
                      "metrics": {"train/loss": .4}, "lora_path": "/runs/run1/checkpoint/lora",
                      "started_at": "2026-01-01T00:00:00Z"}
            status_path.write_text(json.dumps(record), encoding="utf-8")
            result = subprocess.run([sys.executable, "-c", STATUS_SCRIPT, "run1", str(status_path)],
                                    capture_output=True, text=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(result.stdout)
            self.assertTrue(payload["status_valid"])
            self.assertEqual(payload["status"], "running")
            self.assertEqual(payload["record"], record)

    def test_path_preflight_checks_metadata_without_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset with spaces"
            dataset.mkdir()
            output = root / "new runs" / "run1"
            command = training_paths_probe(local_target(), dataset, output)
            result = self.run_probe(command)
            self.assertEqual(result.returncode, 2)
            self.assertIn("metadata.parquet", result.stderr)
            (dataset / "metadata.parquet").write_bytes(b"synthetic metadata fixture")
            before = set(root.rglob("*"))
            result = self.run_probe(command)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("run_dir=" + str(output.resolve()), result.stdout)
            self.assertEqual(set(root.rglob("*")), before)
            self.assertFalse(output.exists())

    def test_path_preflight_rejects_a_file_blocking_the_output_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "metadata.parquet").touch()
            blocked = root / "file"
            blocked.touch()
            for output in (blocked, blocked / "run1"):
                with self.subTest(output=output):
                    result = self.run_probe(training_paths_probe(local_target(), dataset, output))
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("Run output", result.stderr)

    def test_container_path_preflight_uses_explicit_target_paths(self):
        for target in (container_target(), compose_target()):
            command = training_paths_probe(target, "/remote datasets/data", "/remote runs/run1")
            self.assertEqual(command.argv()[:3], [DOCKER_PROGRAM, "--context", "gpu-box"])
            self.assertEqual(command.args[-2:], ("/remote datasets/data", "/remote runs/run1"))
            self.assertIn(TRAINING_PATHS_PROBE, command.args)
            with self.assertRaises(ValueError):
                training_paths_probe(target, "relative/dataset", "/runs/run1")

    def test_local_preflight_uses_the_same_cwd_as_worker_launch(self):
        target = local_target(python_path="venv/python")
        for command in (python_version_probe(target), gpu_probe(target), training_paths_probe(target, "dataset", "runs")):
            self.assertEqual(command.cwd, target.project_root)
            self.assertEqual(command.program, target.python_path)

    def test_cuda_initialization_error_is_reported_in_the_probe_protocol(self):
        def broken_cuda():
            raise RuntimeError("synthetic driver failure")

        output = io.StringIO()
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=broken_cuda))
        with patch.dict(sys.modules, {"torch": fake_torch}), redirect_stdout(output):
            exec(GPU_PROBE, {})
        self.assertIn("cuda_available=False gpu= error=synthetic driver failure", output.getvalue())

    def test_python_preflight_rejects_versions_that_cannot_import_the_worker(self):
        fake_sys = SimpleNamespace(version_info=(3, 9, 18), stderr=io.StringIO())
        with patch.dict(sys.modules, {"sys": fake_sys}), redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                exec(PYTHON_VERSION_PROBE, {})
        self.assertEqual(result.exception.code, 2)
        self.assertIn("Python 3.10", fake_sys.stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
