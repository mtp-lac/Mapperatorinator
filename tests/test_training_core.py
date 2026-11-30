import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from desktop import training_core
from desktop.core import ROOT

from desktop.training_core import (
    TRAINING_DEFAULTS,
    load_training_settings,
    list_training_presets,
    parse_training_yaml,
    validate_training_settings,
)


class TrainingCoreTests(unittest.TestCase):
    def test_training_settings_are_isolated_and_keep_known_fields(self):
        values = load_training_settings({"backend": "docker_remote", "unknown": "ignored"})
        self.assertEqual(values["backend"], "docker_remote")
        self.assertNotIn("unknown", values)
        self.assertEqual(values["preset"], TRAINING_DEFAULTS["preset"])
        self.assertIn("lora_v32", list_training_presets())

    def test_parse_training_yaml_removes_hydra_composition_fields(self):
        config = parse_training_yaml(
            "defaults: [v32]\nhydra:\n  job:\n    chdir: true\n"
            "enable_lora: true\noptim:\n  batch_size: 8\n  grad_acc: 4\n"
        )
        self.assertEqual(config, {"enable_lora": True, "optim": {"batch_size": 8, "grad_acc": 4}})

    def test_validate_reports_derived_microbatch(self):
        settings = load_training_settings({
            "dataset_path": "/dataset",
            "config_yaml": "enable_lora: true\noptim:\n  batch_size: 8\n  grad_acc: 4\n  total_steps: 100\n",
        })
        result = validate_training_settings(settings, check_paths=False)
        self.assertEqual(result["derived"]["microbatch"], 2)

    def test_validate_rejects_invalid_gradient_accumulation(self):
        settings = load_training_settings({
            "dataset_path": "/dataset",
            "config_yaml": "enable_lora: true\noptim:\n  batch_size: 7\n  grad_acc: 4\n",
        })
        with self.assertRaisesRegex(ValueError, "divisible"):
            validate_training_settings(settings, check_paths=False)

    def test_validate_rejects_non_lora_config(self):
        settings = load_training_settings({
            "dataset_path": "/dataset",
            "config_yaml": "enable_lora: false\n",
        })
        with self.assertRaisesRegex(ValueError, "enable_lora: true"):
            validate_training_settings(settings, check_paths=False)
    def test_non_lora_presets_are_rejected_even_when_the_overlay_omits_enable_lora(self):
        settings = load_training_settings({
            "preset": "v32",
            "dataset_path": "/dataset",
            "config_yaml": "",
        })
        with self.assertRaisesRegex(ValueError, "available training preset"):
            validate_training_settings(settings, check_paths=False)

    def test_model_and_mixed_precision_are_validated_as_separate_fields(self):
        settings = load_training_settings({
            "dataset_path": "/dataset",
            "config_yaml": (
                "enable_lora: true\nprecision: fp32\nmixed_precision: bf16\n"
            ),
        })
        result = validate_training_settings(settings, check_paths=False)
        self.assertEqual(result["config"]["precision"], "fp32")
        self.assertEqual(result["config"]["mixed_precision"], "bf16")

    def test_validate_rejects_invalid_partial_accumulation_and_logging_values(self):
        cases = (
            ("enable_lora: true\noptim:\n  grad_acc: 0\n", "optim.grad_acc"),
            ("enable_lora: true\nlogging:\n  every_steps: 0\n", "logging.every_steps"),
            ("enable_lora: true\nprecision: fp8\n", "precision must be"),
        )
        for config_yaml, message in cases:
            settings = load_training_settings({
                "dataset_path": "/dataset", "config_yaml": config_yaml,
            })
            with self.subTest(config=config_yaml), self.assertRaisesRegex(ValueError, message):
                validate_training_settings(settings, check_paths=False)

    def test_presets_filter_effective_lora_inheritance(self):
        presets = list_training_presets()
        self.assertIn("lora", presets)
        self.assertIn("Mattay", presets)
        for name in ("default", "v28", "v29", "v30", "v31", "v32", "v32-mini", "v32_ft", "v32-mini_ft"):
            self.assertNotIn(name, presets)
        with tempfile.TemporaryDirectory() as directory:
            config_dir = Path(directory, "configs", "train")
            config_dir.mkdir(parents=True)
            for name, text in {
                "base_lora": "enable_lora: true\n",
                "inherited": "defaults: [base_lora, _self_]\noptim: {batch_size: 16}\n",
                "disabled": "defaults: [base_lora, _self_]\nenable_lora: false\n",
                "plain": "enable_lora: false\n",
            }.items():
                (config_dir / f"{name}.yaml").write_text(text, encoding="utf-8")
            with patch.object(training_core, "ROOT", Path(directory)):
                self.assertEqual(list_training_presets(), ["base_lora", "inherited"])

    def test_partial_yaml_is_validated_over_all_inherited_preset_values(self):
        cases = (
            ("optim: {batch_size: 10}\n", "divisible by optim.grad_acc"),
            ("eval: {every_steps: 11}\n", "divisible by logging.every_steps"),
            ("logging: {every_steps: 3000}\n", "divisible by logging.every_steps"),
        )
        for text, message in cases:
            with self.subTest(config=text), self.assertRaisesRegex(ValueError, message):
                validate_training_settings({"dataset_path": "/dataset", "config_yaml": text}, check_paths=False)
        result = validate_training_settings({"dataset_path": "/dataset", "config_yaml": "optim: {batch_size: 64}\n"}, check_paths=False)
        self.assertEqual(result["derived"]["microbatch"], 4)
        # The worker still receives only editor overrides; Hydra composes the preset.
        self.assertEqual(result["config"], {"optim": {"batch_size": 64}})

    def test_numeric_training_fields_reject_nonfinite_and_invalid_bounds(self):
        cases = {
            "optim.base_lr": [".nan", ".inf", "-.inf", "0", "-1", "true", "null"],
            "lora.r": [".inf", "0", "-1", "1.5", "true", "null"],
            "lora.lora_alpha": [".nan", ".inf", "0", "-1", "true", "null"],
            "lora.lora_dropout": [".nan", ".inf", "-0.1", "1.1", "true", "null"],
        }
        for field, values in cases.items():
            section, key = field.split(".")
            for value in values:
                text = f"{section}: {{{key}: {value}}}\n"
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, field):
                    validate_training_settings({"dataset_path": "/dataset", "config_yaml": text}, check_paths=False)
        for value in (0, 1):
            validate_training_settings({"dataset_path": "/dataset", "config_yaml": f"lora: {{lora_dropout: {value}}}\n"}, check_paths=False)

    def test_invalid_sections_cannot_discard_inherited_validation_constraints(self):
        for section in ("optim", "lora", "logging", "eval", "checkpoint", "dataloader", "data"):
            for value in ("null", "false", "[]", "text"):
                with self.subTest(section=section, value=value), self.assertRaisesRegex(ValueError, "YAML mapping"):
                    validate_training_settings({"dataset_path": "/dataset", "config_yaml": f"{section}: {value}\n"}, check_paths=False)

    def test_compose_preflight_rejects_unmapped_host_dataset_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = {"backend": "docker_compose", "dataset_path": directory}
            with self.assertRaisesRegex(ValueError, "No path mapping covers"):
                validate_training_settings(settings, check_paths=False)
        settings = {"backend": "docker_compose", "dataset_path": str(ROOT / "datasets" / "custom")}
        validate_training_settings(settings, check_paths=False)
        # Explicit target data does not require a host mount.
        validate_training_settings({**settings, "target_dataset_path": "/data/ready"}, check_paths=False)

    def test_default_import_status_survives_generic_lora_status_filter(self):
        self.assertEqual(TRAINING_DEFAULTS["status"], "ranked")
        generic_lora = training_core._training_preset_config("lora")
        self.assertIn(1, generic_lora["data"]["ranked_statuses"])

    def test_target_path_defaults_are_separate_from_local_run_output(self):
        self.assertEqual(TRAINING_DEFAULTS["target_dataset_path"], "")
        self.assertEqual(TRAINING_DEFAULTS["target_run_output"], "")

    def test_compose_accepts_dataset_available_only_on_target(self):
        settings = load_training_settings({
            "backend": "docker_compose",
            "dataset_path": "",
            "target_dataset_path": "/data/ready",
            "config_yaml": "enable_lora: true\n",
        })
        result = validate_training_settings(settings)
        self.assertEqual(result["settings"]["target_dataset_path"], "/data/ready")

    def test_target_paths_are_posix_and_host_run_output_stays_local(self):
        settings = load_training_settings({
            "backend": "docker_container",
            "container_name": "trainer",
            "dataset_path": "",
            "target_dataset_path": "/workspace/datasets/custom",
            "run_output": "local-training-logs",
            "config_yaml": "enable_lora: true\n",
        })
        result = validate_training_settings(settings, check_paths=False)
        self.assertEqual(result["settings"]["target_dataset_path"], "/workspace/datasets/custom")
        self.assertEqual(
            result["settings"]["target_run_output"],
            "/workspace/Mapperatorinator/training-runs",
        )
        self.assertTrue(Path(result["settings"]["run_output"]).is_absolute())

    def test_container_and_remote_require_a_target_dataset_path(self):
        for backend in ("docker_container", "docker_remote"):
            with self.subTest(backend=backend):
                settings = load_training_settings({
                    "backend": backend,
                    "container_name": "trainer",
                    "config_yaml": "enable_lora: true\n",
                })
                with self.assertRaisesRegex(ValueError, "target dataset path"):
                    validate_training_settings(settings, check_paths=False)

    def test_target_paths_reject_non_posix_relative_and_traversal_paths(self):
        for value in ("workspace/data", "/workspace/../outside", "C:\\\\data"):
            with self.subTest(value=value):
                settings = load_training_settings({
                    "backend": "docker_remote",
                    "container_name": "trainer",
                    "target_dataset_path": value,
                    "config_yaml": "enable_lora: true\n",
                })
                with self.assertRaisesRegex(ValueError, "POSIX path|must not contain"):
                    validate_training_settings(settings, check_paths=False)

    def test_mmrs_preflight_clamps_preset_ranges_to_tiny_custom_dataset(self):
        from datetime import datetime
        from unittest.mock import patch
        import pandas as pd
        from desktop.training_core import preflight_mmrs_split

        frame = pd.DataFrame({
            "BeatmapSetId": [10, 20],
            "Id": [101, 201],
            "ModeInt": [0, 0],
            "Ranked": [-2, 1],
            "RankedDate": [datetime(2020, 1, 1), datetime(2021, 1, 1)],
            "DifficultyRating": [2.5, 4.0],
        })
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "metadata.parquet").touch()
            data = {
                "train_dataset_start": 0,
                "train_dataset_end": 38689,
                "test_dataset_start": 38689,
                "test_dataset_end": 39389,
                "gamemodes": [0],
                "ranked_statuses": [-2, 1],
                "min_year": None,
                "max_year": None,
                "min_difficulty": 0,
                "max_difficulty": 100,
            }
            with patch.object(pd, "read_parquet", return_value=frame):
                result = preflight_mmrs_split(directory, data)

        self.assertEqual(result["mapset_count"], 2)
        self.assertEqual(result["train_count"], 2)
        self.assertEqual(result["train_range"], [0, 2])
        self.assertEqual(result["test_range"], [2, 2])
        self.assertTrue(result["train_range_adjusted"])

    def test_mmrs_preflight_fails_when_filters_remove_every_training_row(self):
        from datetime import datetime
        from unittest.mock import patch
        import pandas as pd
        from desktop.training_core import preflight_mmrs_split

        frame = pd.DataFrame({
            "BeatmapSetId": [10],
            "Id": [101],
            "ModeInt": [3],
            "Ranked": [-2],
            "RankedDate": [datetime(2020, 1, 1)],
            "DifficultyRating": [2.5],
        })
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "metadata.parquet").touch()
            data = {
                "train_dataset_start": 0,
                "train_dataset_end": 1,
                "test_dataset_start": 0,
                "test_dataset_end": 0,
                "gamemodes": [0],
                "ranked_statuses": [-2],
                "min_year": None,
                "max_year": None,
                "min_difficulty": 0,
                "max_difficulty": 100,
            }
            with patch.object(pd, "read_parquet", return_value=frame):
                with self.assertRaisesRegex(ValueError, "no rows after range and filters"):
                    preflight_mmrs_split(directory, data)

    def test_mmrs_preflight_rejects_explicit_empty_training_range(self):
        from unittest.mock import patch
        import pandas as pd
        from desktop.training_core import preflight_mmrs_split

        frame = pd.DataFrame({
            "BeatmapSetId": [10], "Id": [101], "ModeInt": [0], "Ranked": [-2],
            "RankedDate": [None], "DifficultyRating": [2.5],
        })
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "metadata.parquet").touch()
            with patch.object(pd, "read_parquet", return_value=frame):
                with self.assertRaisesRegex(ValueError, "training range is empty"):
                    preflight_mmrs_split(directory, {
                        "train_dataset_start": 0,
                        "train_dataset_end": 0,
                        "test_dataset_start": 0,
                        "test_dataset_end": 0,
                    })


if __name__ == "__main__":
    unittest.main()
