import tempfile
import unittest
from pathlib import Path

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
        with self.assertRaisesRegex(ValueError, "enable_lora: true"):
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
