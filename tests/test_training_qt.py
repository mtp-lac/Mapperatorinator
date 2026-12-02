"""Training workspace integration without weights, Docker, or a GPU."""

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEventLoop, QSettings, QTimer
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox
import yaml

from desktop.app import MainWindow
from desktop.training_backends import Command
from desktop.training_core import TRAINING_DEFAULTS, load_training_preset
from desktop.training_page import TrainingPage, _edit_yaml_field


APP = QApplication.instance() or QApplication([])
APP.setApplicationName("Mapperatorinator Training Tests")
APP.setOrganizationName("Mapperatorinator Tests")


class TrainingPageTests(unittest.TestCase):
    def setUp(self):
        self.page = TrainingPage()

    def tearDown(self):
        self.page.shutdown()
        self.page.deleteLater()
        APP.processEvents()

    def test_metadata_scope_checkbox_is_launch_local_and_starts_unchecked(self):
        checkbox = self.page.apply_metadata_to_all_statuses
        self.assertEqual(checkbox.text(), "Apply metadata overrides to all statuses")
        self.assertIn("Pending", checkbox.toolTip())
        self.assertIn("current selection", checkbox.toolTip())
        self.assertFalse(checkbox.isChecked())
        self.assertNotIn("apply_metadata_to_all_statuses", self.page.settings())

        checkbox.setChecked(True)
        self.page.apply_settings(TRAINING_DEFAULTS)
        self.assertTrue(checkbox.isChecked(), "Settings changes must not overwrite session-only checkbox state")

        recreated = TrainingPage()
        try:
            self.assertFalse(recreated.apply_metadata_to_all_statuses.isChecked())
        finally:
            recreated.shutdown()
            recreated.deleteLater()
            APP.processEvents()

    def test_import_request_defaults_without_picker_and_includes_scope_checkbox(self):
        self.page.source_path.setText(str(Path(tempfile.gettempdir()) / "offline-source"))
        self.page.dataset_path.setText(str(Path(tempfile.gettempdir()) / "offline-dataset"))
        requests = []
        self.page.import_requested.connect(requests.append)

        self.page.apply_metadata_to_all_statuses.setChecked(False)
        self.page._request_import()
        self.page.apply_metadata_to_all_statuses.setChecked(True)
        self.page._request_import()

        self.assertEqual(len(requests), 2)
        self.assertIsNone(requests[0]["status_metadata"])
        self.assertIs(requests[0]["apply_metadata_to_all_statuses"], False)
        self.assertIsNone(requests[1]["status_metadata"])
        self.assertIs(requests[1]["apply_metadata_to_all_statuses"], True)
        self.assertNotIn("selected_paths", requests[0])
        self.assertNotIn("selected_checksums", requests[0])

    def test_common_controls_and_yaml_share_the_same_configuration(self):
        self.page.batch_size.setText("12")
        self.page.grad_acc.setText("3")
        self.page.lora_rank.setText("8")
        self.page.split_fields["train_dataset_end"].setText("25")
        self.page.mixed_precision.setCurrentIndex(self.page.mixed_precision.findData("fp16"))
        config = yaml.safe_load(self.page.settings()["config_yaml"])
        self.assertEqual(config["optim"]["batch_size"], 12)
        self.assertEqual(config["optim"]["grad_acc"], 3)
        self.assertEqual(config["lora"]["r"], 8)
        self.assertEqual(config["data"]["train_dataset_end"], 25)
        self.assertEqual(config["mixed_precision"], "fp16")
        self.assertIn("4 samples", self.page.microbatch_hint.text())

        config["optim"]["batch_size"] = 20
        config["lora"]["target_modules"] = ["Wq", "Wo"]
        config["logging"] = {"mode": "disabled"}
        self.page.config_editor.setPlainText(yaml.safe_dump(config))
        self.assertEqual(self.page.batch_size.text(), "20")
        self.assertEqual(self.page.wandb_mode.currentData(), "disabled")
        self.page.learning_rate.setText("0.002")
        actual = yaml.safe_load(self.page.settings()["config_yaml"])
        self.assertEqual(actual["lora"]["target_modules"], ["Wq", "Wo"])
        self.assertEqual(actual["optim"]["base_lr"], 0.002)

    def test_supported_precision_controls_roundtrip_from_yaml(self):
        config = yaml.safe_load(self.page.settings()["config_yaml"])
        config["precision"] = "amp"
        config["mixed_precision"] = "fp8"
        self.page.config_editor.setPlainText(yaml.safe_dump(config))
        self.assertEqual(self.page.precision.currentData(), "amp")
        self.assertEqual(self.page.mixed_precision.currentData(), "fp8")

        self.page.precision.setCurrentIndex(self.page.precision.findData("amp"))
        self.page.mixed_precision.setCurrentIndex(self.page.mixed_precision.findData("fp8"))
        updated = yaml.safe_load(self.page.settings()["config_yaml"])
        self.assertEqual(updated["precision"], "amp")
        self.assertEqual(updated["mixed_precision"], "fp8")

        invalid = "optim: [\n"
        self.page.config_editor.setPlainText(invalid)
        self.page.batch_size.setText("5")
        self.assertEqual(self.page.config_editor.toPlainText(), invalid)
        self.assertIn("Invalid training YAML", self.page.validation_label.text())
        self.page.config_editor.setPlainText("optim: 4\n")
        self.page.batch_size.setText("6")
        self.assertEqual(self.page.config_editor.toPlainText(), "optim: 4\n")
        self.assertIn("mapping", self.page.validation_label.text())

    def test_lazer_picker_forwards_checksum_selection_without_empty_file_paths(self):
        result = {
            "source_type": "lazer", "source_path": str(Path(tempfile.gettempdir()) / "lazer"),
            "map_count": 1, "mapset_count": 1,
            "selected_paths": None, "selected_checksums": ["a" * 32],
            "metadata_overrides": {"123": {"user_tag_overrides": []}},
            "status_metadata": {"a" * 32: {"status": "pending", "beatmapset_status": "ranked"}},
        }
        requests = []
        self.page.import_requested.connect(requests.append)
        self.page.source_type.setCurrentIndex(self.page.source_type.findData("lazer"))
        self.page.source_path.setText(result["source_path"])
        self.page.dataset_path.setText(str(Path(tempfile.gettempdir()) / "dataset"))
        with patch("desktop.dataset_picker.DatasetPickerDialog") as dialog_type:
            dialog_type.return_value.exec.return_value = 1
            dialog_type.return_value.picker_result.return_value = result
            self.page.choose_maps_button.click()
        self.page.import_button.click()
        self.assertEqual(len(requests), 1)
        self.assertIsNone(requests[0].get("selected_paths"))
        self.assertEqual(requests[0]["selected_checksums"], ["a" * 32])
        self.assertEqual(requests[0]["metadata_overrides"], {"123": {"user_tag_overrides": []}})
        self.assertEqual(requests[0]["status_metadata"], {
            "a" * 32: {"status": "pending", "beatmapset_status": "ranked"},
        })
        result["status_metadata"]["a" * 32]["status"] = "loved"
        self.assertEqual(requests[0]["status_metadata"]["a" * 32]["status"], "pending")
        self.assertIs(requests[0]["apply_metadata_to_all_statuses"], False)

    def test_changing_source_requires_reselecting_maps_or_explicit_whole_source_import(self):
        source = Path(tempfile.gettempdir()) / "picker-source"
        result = {
            "source_type": "stable", "source_path": str(source),
            "map_count": 1, "mapset_count": 1,
            "selected_paths": [str(source / "map.osu")], "selected_checksums": ["b" * 32],
        }
        requests = []
        self.page.import_requested.connect(requests.append)
        self.page.dataset_path.setText(str(source.parent / "dataset"))
        for change in ("path", "type"):
            with self.subTest(change=change):
                self.page.source_type.setCurrentIndex(self.page.source_type.findData("stable"))
                self.page.source_path.setText(str(source))
                with patch("desktop.dataset_picker.DatasetPickerDialog") as dialog_type:
                    dialog_type.return_value.exec.return_value = 1
                    dialog_type.return_value.picker_result.return_value = result
                    self.page.choose_maps_button.click()
                if change == "path":
                    self.page.source_path.setText(str(source.parent / "another-source"))
                else:
                    self.page.source_type.setCurrentIndex(self.page.source_type.findData("lazer"))
                self.page.import_button.click()
                self.assertEqual(requests, [])
                self.assertIn("source changed", self.page.validation_label.text().lower())
        self.page.clear_picker_button.click()
        self.page.import_button.click()
        self.assertEqual(len(requests), 1)
        self.assertNotIn("selected_paths", requests[0])
        self.assertNotIn("selected_checksums", requests[0])

    def test_community_tag_selection_configures_training_and_preserves_custom_yaml(self):
        source = Path(tempfile.gettempdir()) / "tagged-source"
        tags = {"tags": [{"id": 11, "name": "streams"}], "beatmaps": {}}
        overrides = {"c" * 32: {"user_tag_overrides": [11]}}
        result = {
            "source_type": "map_folder", "source_path": str(source),
            "map_count": 1, "mapset_count": 1,
            "selected_paths": [str(source / "map.osu")], "selected_checksums": ["c" * 32],
            "metadata_overrides": overrides, "tags_metadata": tags,
        }
        self.page.config_editor.setPlainText(
            "# Custom training notes\nenable_lora: true\ndata:\n  add_descriptors: false\n"
            "custom: 'preserve this value' # keep this note\n")
        self.page.source_type.setCurrentIndex(self.page.source_type.findData("map_folder"))
        self.page.source_path.setText(str(source))
        self.page.dataset_path.setText(str(source.parent / "dataset"))
        requests = []
        self.page.import_requested.connect(requests.append)
        with patch("desktop.dataset_picker.DatasetPickerDialog") as dialog_type:
            dialog_type.return_value.exec.return_value = 1
            dialog_type.return_value.picker_result.return_value = result
            self.page.choose_maps_button.click()
        text = self.page.config_editor.toPlainText()
        config = yaml.safe_load(text)
        self.assertEqual(config["data"]["descriptor_source"], "user_tags")
        self.assertEqual(config["data"]["tags_metadata_path"], "${data.train_dataset_path}/tags.json")
        self.assertIs(config["data"]["add_descriptors"], True)
        self.assertIn("# Custom training notes", text)
        self.assertIn("custom: 'preserve this value' # keep this note", text)
        self.page.import_button.click()
        self.assertEqual(requests[0]["tags_metadata"], tags)
        self.assertEqual(requests[0]["metadata_overrides"], overrides)

    def test_offline_manual_tag_overrides_activate_user_tags_and_attach_bundled_dictionary(self):
        source = Path(tempfile.gettempdir()) / "offline-tagged-source"
        overrides = {"d" * 32: {"UserTagOverrides": [1, 2]}}
        result = {
            "source_type": "map_folder", "source_path": str(source),
            "map_count": 1, "mapset_count": 1,
            "selected_paths": [str(source / "map.osu")], "selected_checksums": ["d" * 32],
            "metadata_overrides": overrides, "tags_metadata": None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            self.page.source_type.setCurrentIndex(self.page.source_type.findData("map_folder"))
            self.page.source_path.setText(str(source))
            self.page.dataset_path.setText(str(Path(tmp) / "fresh-dataset"))
            requests = []
            self.page.import_requested.connect(requests.append)
            with patch("desktop.dataset_picker.DatasetPickerDialog") as dialog_type:
                dialog_type.return_value.exec.return_value = 1
                dialog_type.return_value.picker_result.return_value = result
                self.page.choose_maps_button.click()
            config = yaml.safe_load(self.page.config_editor.toPlainText())
            self.assertEqual(config["data"]["descriptor_source"], "user_tags")
            self.assertEqual(config["data"]["tags_metadata_path"], "${data.train_dataset_path}/tags.json")
            self.assertIs(config["data"]["add_descriptors"], True)
            self.page.import_button.click()
            self.assertEqual(len(requests), 1)
            self.assertIsInstance(requests[0].get("tags_metadata"), dict)
            self.assertTrue(requests[0]["tags_metadata"].get("tags"))

    def test_choose_maps_requires_non_osz_source_and_path(self):
        self.page.source_type.setCurrentIndex(self.page.source_type.findData("osz"))
        self.assertFalse(self.page.choose_maps_button.isEnabled())
        with patch("desktop.dataset_picker.DatasetPickerDialog") as dialog_type:
            self.page._open_dataset_picker()
        dialog_type.assert_not_called()
        self.assertIn("Map picking is available", self.page.validation_label.text())

        self.page.source_type.setCurrentIndex(self.page.source_type.findData("lazer"))
        self.assertTrue(self.page.choose_maps_button.isEnabled())
        self.page.source_path.setText("")
        with patch("desktop.dataset_picker.DatasetPickerDialog") as dialog_type:
            self.page.choose_maps_button.click()
        dialog_type.assert_not_called()
        self.assertIn("source path", self.page.validation_label.text().lower())

    def test_failed_stop_request_shows_error_and_allows_retry(self):
        self.page.job._running = True
        self.page._refresh_activity()
        try:
            with patch.object(self.page.job, "cancel") as cancel:
                self.page.stop_button.click()
                self.assertFalse(self.page.stop_button.isEnabled())
                self.page.job.stop_request_failed.emit("Docker stop timed out; retry the stop request.")
                self.assertTrue(self.page.stop_button.isEnabled())
                self.assertIn("Docker stop timed out", self.page.validation_label.text())
                self.assertIn("Docker stop timed out", self.page.log_view.toPlainText())
                self.page.stop_button.click()
                self.assertEqual(cancel.call_count, 2)
        finally:
            self.page.job._running = False

    def test_inference_handoff_blocks_import_and_training_without_a_running_page_job(self):
        self.assertFalse(self.page.running)
        changes = []
        self.page.activity_changed.connect(lambda: changes.append(True))
        self.page.set_inference_busy(True)
        self.page.set_inference_busy(True)
        self.assertEqual(len(changes), 1)
        self.assertFalse(self.page.start_button.isEnabled())
        self.assertFalse(self.page.import_button.isEnabled())
        self.assertFalse(self.page.tabs.widget(0).isEnabled())
        with (
            patch.object(self.page.import_job, "start") as start_import,
            patch.object(self.page.job, "start") as start_training,
            patch.object(self.page, "import_requested") as import_requested,
            patch.object(self.page, "train_requested") as train_requested,
        ):
            self.page.start_import({})
            self.page.start_training({})
            self.page._request_import()
            self.page._request_training()
        start_import.assert_not_called()
        start_training.assert_not_called()
        import_requested.emit.assert_not_called()
        train_requested.emit.assert_not_called()
        self.page.set_inference_busy(False)
        self.assertTrue(self.page.start_button.isEnabled())
        self.assertTrue(self.page.import_button.isEnabled())
        self.assertTrue(self.page.tabs.widget(0).isEnabled())

    def test_form_edit_preserves_yaml_comments_and_unrelated_text(self):
        original = (
            "# Custom training notes\n"
            "defaults: [v32, _self_]  # Hydra composition\n"
            "enable_lora: true\n"
            "optim:  # Keep optimizer notes\n"
            "  batch_size: 12  # effective batch\n"
            "  grad_acc: 3\n"
            "  base_lr: 1.0e-3\n"
            "lora: {r: 8, target_modules: ['Wq', 'Wo']}  # custom targets\n"
            "custom: |\n"
            "  Keep # literal content\n"
        )
        self.page.config_editor.setPlainText(original)
        self.page.batch_size.setText("24")
        expected = original.replace("batch_size: 12", "batch_size: 24")
        self.assertEqual(self.page.settings()["config_yaml"], expected)
        self.assertIn("8 samples", self.page.microbatch_hint.text())
        self.page.lora_rank.setText("16")
        self.assertEqual(self.page.settings()["config_yaml"], expected.replace("{r: 8", "{r: 16"))

    def test_form_populates_empty_yaml_scalars_and_keeps_inline_comments(self):
        for comment in ("", " # keep checkpoint note"):
            with self.subTest(comment=comment):
                self.page.config_editor.setPlainText(
                    "enable_lora: true\ncheckpoint_path:" + comment + "\ncheckpoint:\n  every_steps:\n")
                self.page.checkpoint_path.setText("runs/checkpoint_100")
                self.page.save_every.setText("200")
                text = self.page.config_editor.toPlainText()
                config = yaml.safe_load(text)
                self.assertEqual(config["checkpoint_path"], "runs/checkpoint_100")
                self.assertEqual(config["checkpoint"]["every_steps"], 200)
                self.assertIn("checkpoint_path: runs/checkpoint_100", text)
                self.assertIn(comment + "\ncheckpoint:", text)

    def test_form_adds_override_to_flow_mapping_with_trailing_comma(self):
        self.page.config_editor.setPlainText("enable_lora: true\noptim: {batch_size: 4,} # keep note\n")
        self.page.grad_acc.setText("2")
        text = self.page.config_editor.toPlainText()
        self.assertEqual(yaml.safe_load(text)["optim"], {"batch_size": 4, "grad_acc": 2})
        self.assertNotIn(",,", text)
        self.assertIn("# keep note", text)

    def test_yaml_field_edits_do_not_wrap_long_string_values(self):
        value = " ".join(["checkpoint"] * 12)
        self.assertGreater(len(value), 90)
        cases = (
            ("checkpoint_path: old\nkeep: true\n", ("checkpoint_path",)),
            ("keep: true\n", ("checkpoint_path",)),
            ("checkpoint: {}\nkeep: true\n", ("checkpoint", "path")),
            ("checkpoint:\nkeep: true\n", ("checkpoint", "path")),
        )
        for original, path in cases:
            with self.subTest(original=original):
                text = _edit_yaml_field(original, path, value)
                config = yaml.safe_load(text)
                result = config
                for key in path:
                    result = result[key]
                self.assertEqual(result, value)
                self.assertIn(value, text)
                self.assertIn("keep: true\n", text)

    def test_apply_settings_resolves_removed_or_non_lora_presets_before_loading(self):
        default = TRAINING_DEFAULTS["preset"]
        for preset in ("removed_preset", "v32"):
            with self.subTest(preset=preset), patch("desktop.training_page.load_training_preset", wraps=load_training_preset) as load:
                self.page.apply_settings({"preset": preset, "run_name": "restored-run", "config_yaml": ""})
                load.assert_called_once_with(default)
                self.assertEqual(self.page.preset.currentData(), default)
                self.assertEqual(self.page._loaded_preset, default)
                self.assertEqual(self.page._preset_yaml, load_training_preset(default))
                self.assertEqual(self.page.config_editor.toPlainText(), self.page._preset_yaml)
                self.assertEqual(self.page.run_name.text(), "restored-run")

    def test_apply_settings_preset_load_failure_leaves_all_form_state_intact(self):
        self.page.run_name.setText("existing-run")
        self.page.config_editor.setPlainText("enable_lora: true\n# existing notes\n")
        before = self.page.settings()
        loaded, preset_yaml = self.page._loaded_preset, self.page._preset_yaml
        with patch("desktop.training_page.load_training_preset", side_effect=OSError("preset unreadable")):
            with self.assertRaisesRegex(OSError, "preset unreadable"):
                self.page.apply_settings({
                    "preset": "lora_local_6gb", "backend": "docker_container", "container_name": "new-container",
                    "dataset_path": "new-dataset", "run_output": "new-output", "run_name": "new-run",
                })
        self.assertEqual(self.page.settings(), before)
        self.assertEqual(self.page._loaded_preset, loaded)
        self.assertEqual(self.page._preset_yaml, preset_yaml)

    def test_preset_switch_confirms_discarding_custom_yaml_and_restores_cancelled_choice(self):
        previous = self.page.preset.currentData()
        custom = self.page.config_editor.toPlainText() + "\n# My training notes\n"
        self.page.config_editor.setPlainText(custom)
        target = "lora_local_6gb"
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel) as prompt:
            self.page.preset.setCurrentIndex(self.page.preset.findData(target))
        prompt.assert_called_once()
        self.assertEqual(self.page.preset.currentData(), previous)
        self.assertEqual(self.page.config_editor.toPlainText(), custom)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Discard) as prompt:
            self.page.preset.setCurrentIndex(self.page.preset.findData(target))
        prompt.assert_called_once()
        self.assertEqual(self.page.preset.currentData(), target)
        self.assertEqual(self.page.batch_size.text(), "4")
        self.assertNotIn("My training notes", self.page.config_editor.toPlainText())
        with patch.object(QMessageBox, "question") as prompt:
            self.page.preset.setCurrentIndex(self.page.preset.findData(previous))
        prompt.assert_not_called()

    def test_apply_settings_keeps_yaml_and_runtime_logging_in_sync_without_prompt(self):
        with patch.object(QMessageBox, "question") as prompt:
            self.page.apply_settings({
                "preset": "lora_local_6gb",
                "config_yaml": "enable_lora: true\nlogging: {mode: disabled}\n",
                "wandb_mode": "offline",
            })
        prompt.assert_not_called()
        self.assertEqual(self.page.wandb_mode.currentData(), "disabled")
        self.page.batch_size.setText("4")
        actual = yaml.safe_load(self.page.config_editor.toPlainText())
        self.assertEqual(actual["logging"]["mode"], "disabled")
        self.assertEqual(actual["optim"]["batch_size"], 4)

    def test_recovery_hydrates_timer_loss_and_adapter_from_synchronous_status(self):
        started = (datetime.now(timezone.utc) - timedelta(minutes=12, seconds=10)).isoformat()
        telemetry = {
            "event": "status_reconcile", "status": "running",
            "started_at": started, "step": 25, "total_steps": 100, "loss": 0.375,
            "lora_path": "D:/runs/recovered/checkpoints/checkpoint_25/lora",
            "checkpoint_path": "D:/runs/recovered/checkpoints/checkpoint_25",
        }

        def recover(_):
            self.page.job.progress.emit(telemetry)
            return True

        with patch.object(self.page.job, "recover", side_effect=recover):
            self.assertTrue(self.page.recover("D:/runs"))
        self.assertEqual(self.page.progress_bar.value(), 25)
        self.assertIn("Step 25 / 100", self.page.metrics_label.text())
        self.assertIn("train/loss: 0.375", self.page.metrics_label.text())
        self.assertIn("Elapsed 12:", self.page.elapsed_label.text())
        self.assertIn("checkpoint_25/lora", self.page.checkpoint_label.text())
        self.page.job.progress.emit({"event": "status_reconcile", "started_at": "bad timestamp", "step": 26})
        self.assertIn("Step 26", self.page.metrics_label.text())
        self.assertIn("Elapsed 12:", self.page.elapsed_label.text())

    def test_form_adds_and_removes_overrides_without_losing_comments(self):
        for original in (
            "# top\nenable_lora: true\noptim:\n  batch_size: 4  # batch\nlora: {}  # targets\n",
            "# top\nenable_lora: true\noptim: {batch_size: 4}  # batch\nlora: {}  # targets\n",
            "# top\nenable_lora: true\noptim: # batch\nlora: {}  # targets\n",
            "# top\nenable_lora: true\noptim: null # batch\nlora: {}  # targets\n",
        ):
            with self.subTest(original=original):
                self.page.config_editor.setPlainText(original)
                self.page.grad_acc.setText("2")
                self.page.lora_rank.setText("8")
                self.page.precision.setCurrentIndex(self.page.precision.findData("bf16"))
                actual_text = self.page.settings()["config_yaml"]
                actual = yaml.safe_load(actual_text)
                self.assertEqual(actual["optim"]["grad_acc"], 2)
                self.assertEqual(actual["lora"]["r"], 8)
                self.assertEqual(actual["precision"], "bf16")
                for comment in ("# top", "# batch", "# targets"):
                    self.assertIn(comment, actual_text)
                self.page.precision.setCurrentIndex(self.page.precision.findData(""))
                self.assertNotIn("precision", yaml.safe_load(self.page.settings()["config_yaml"]))

    def test_blank_control_removes_only_its_override_and_keeps_mapping_comments(self):
        for section in (
            "optim:\n  batch_size: 4  # batch note\n",
            "optim: {batch_size: 4}  # batch note\n",
            "optim: {batch_size: 4,}  # batch note\n",
            "optim: {batch_size: 4, grad_acc: 2}  # batch note\n",
            "optim: {grad_acc: 2, batch_size: 4}  # batch note\n",
        ):
            with self.subTest(section=section):
                original = "enable_lora: true\n" + section
                self.page.config_editor.setPlainText(original)
                self.page.batch_size.clear()
                text = self.page.settings()["config_yaml"]
                config = yaml.safe_load(text)
                self.assertIsInstance(config["optim"], dict)
                self.assertNotIn("batch_size", config["optim"])
                self.assertIn("# batch note", text)
                if "grad_acc" in section:
                    self.assertEqual(config["optim"]["grad_acc"], 2)

    def test_form_refuses_unsafe_alias_edits_without_changing_yaml(self):
        original = "enable_lora: true\noptim: &shared {batch_size: 4}\ncustom: *shared\n"
        self.page.config_editor.setPlainText(original)
        self.page.batch_size.setText("8")
        self.assertEqual(self.page.settings()["config_yaml"], original)
        self.assertIn("YAML editor", self.page.validation_label.text())
        self.page.config_editor.setPlainText(original.replace("batch_size: 4", "batch_size: 12"))
        self.assertEqual(self.page.batch_size.text(), "12")

    def test_saving_yaml_keeps_comments_and_composition_metadata(self):
        original = "# saved notes\ndefaults: [v32, _self_]\nenable_lora: true\noptim: {batch_size: 4}\n"
        self.page.config_editor.setPlainText(original)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.yaml"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                self.page.save_yaml_button.click()
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            self.page.batch_size.setText("8")
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
                self.page.load_yaml_button.click()
            self.assertEqual(self.page.settings()["config_yaml"], original)
            self.assertEqual(self.page.batch_size.text(), "4")

    def test_archive_browse_selects_a_file(self):
        self.page.source_type.setCurrentIndex(self.page.source_type.findData("osz"))
        with patch.object(QFileDialog, "getOpenFileName", return_value=("D:/maps/set.osz", "")) as choose:
            self.page.source_path_widget.findChildren(type(self.page.import_button))[0].click()
        choose.assert_called_once()
        self.assertEqual(self.page.source_path.text(), "D:/maps/set.osz")

    def test_runtime_paths_roundtrip_separately_from_local_import_paths(self):
        self.page.apply_settings({
            "backend": "docker_remote", "docker_context": "lab", "container_name": "trainer",
            "dataset_path": "D:/local-dataset", "target_dataset_path": "/data/maps",
            "target_run_output": "/outputs", "run_output": "D:/local-records",
        })
        settings = self.page.settings()
        self.assertEqual(settings["dataset_path"], "D:/local-dataset")
        self.assertEqual(settings["target_dataset_path"], "/data/maps")
        self.assertEqual(settings["target_run_output"], "/outputs")
        self.assertEqual(settings["run_output"], "D:/local-records")
        self.assertTrue(self.page.runtime_form.isRowVisible(self.page.target_dataset_path))
        self.assertFalse(self.page.runtime_form.isRowVisible(self.page.python_widget))

    def test_monitor_displays_optimizer_progress_and_saved_adapter(self):
        self.page.job.progress.emit({
            "stage": "train_step", "step": 15, "total_steps": 60, "epoch": 2,
            "metrics": {"train/loss": 0.125, "train/lr": 0.001},
        })
        self.assertEqual(self.page.progress_bar.value(), 25)
        self.assertIn("Step 15 / 60", self.page.metrics_label.text())
        self.assertIn("train/loss: 0.125", self.page.metrics_label.text())
        self.page.job.progress.emit({"stage": "checkpoint", "lora_path": "checkpoints/checkpoint_15/lora"})
        self.assertIn("checkpoint_15/lora", self.page.checkpoint_label.text())
        self.page.job.finished.emit("unknown", "Docker connection lost; inspect target status.")
        self.assertIn("unknown", self.page.stage_label.text())
        self.assertIn("inspect target status", self.page.log_view.toPlainText())


class TrainingWindowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, self.directory.name)
        self.window = MainWindow(restore=False)
        self.window.show()
        APP.processEvents()

    def tearDown(self):
        self.window.job.shutdown()
        self.window.training_page.shutdown()
        self.window.hide()
        self.window.deleteLater()
        APP.processEvents()
        self.directory.cleanup()

    def test_training_navigation_uses_its_own_monitor_and_actions(self):
        self.window.navigation.setCurrentRow(4)
        APP.processEvents()
        self.assertIs(self.window.pages.currentWidget(), self.window.training_page)
        self.assertTrue(self.window.generation_footer.isHidden())
        self.assertTrue(self.window.splitter.widget(1).isHidden())
        self.assertIn("LoRA", self.window.workspace_title.text())
        self.window.navigation.setCurrentRow(0)
        self.assertFalse(self.window.generation_footer.isHidden())
        self.assertFalse(self.window.splitter.widget(1).isHidden())

    def test_training_preferences_and_inference_preferences_are_independent(self):
        self.window.training_page.run_name.setText("style-session")
        self.window.training_page.lora_rank.setText("16")
        self.window.training_page.target_dataset_path.setText("/data/maps")
        self.window._save_preferences()
        training = json.loads(self.window.preferences.value("trainingSettings"))
        generation = json.loads(self.window.preferences.value("generationSettings"))
        self.assertEqual(training["run_name"], "style-session")
        self.assertNotIn("config_yaml", generation["settings"])
        restored = MainWindow(restore=True)
        try:
            self.assertEqual(restored.training_page.run_name.text(), "style-session")
            self.assertEqual(restored.training_page.lora_rank.text(), "16")
            self.assertEqual(restored.training_page.target_dataset_path.text(), "/data/maps")
            self.assertEqual(restored.settings()["model"], "v32")
        finally:
            restored.job.shutdown()
            restored.training_page.shutdown()
            restored.deleteLater()

    def test_startup_recovers_an_unresolved_container_run(self):
        output_root = Path(self.directory.name) / "training-runs"
        run_dir = output_root / "active-run"
        run_dir.mkdir(parents=True)
        settings = self.window.training_page.settings()
        settings.update({
            "backend": "docker_remote",
            "docker_context": "gpu-lab",
            "container_name": "trainer",
            "dataset_path": "",
            "target_dataset_path": "/datasets/ready",
            "run_output": str(output_root),
            "target_run_output": "/runs",
            "config_yaml": "enable_lora: true\n",
        })
        run_id = "run-resume"
        target_run_dir = "/runs/active-run"
        (run_dir / "settings.json").write_text(json.dumps(settings), encoding="utf-8")
        (run_dir / "request.json").write_text(json.dumps({
            "run_id": run_id,
            "preset": settings["preset"],
            "config": {"enable_lora": True},
            "dataset_path": "/datasets/ready",
            "run_dir": target_run_dir,
            "wandb_mode": "offline",
        }), encoding="utf-8")
        (run_dir / "status.json").write_text(json.dumps({
            "status": "unknown",
            "run_id": run_id,
            "target_run_dir": target_run_dir,
            "backend": "docker_remote",
        }), encoding="utf-8")
        (run_dir / "stdout.log").write_text("previous output\n", encoding="utf-8")
        self.window.preferences.setValue("trainingSettings", json.dumps(settings))
        self.window.preferences.sync()

        result = {
            "status": "completed",
            "status_present": True,
            "status_valid": True,
            "process_alive": False,
            "scan_complete": False,
            "scan_errors": 1,
            "message": "Recovered completion",
        }
        script = f"import time; time.sleep(.1); print({json.dumps(json.dumps(result))})"
        command = Command(sys.executable, ("-u", "-c", script))
        status_patch = patch("desktop.training_jobs.backends.status_command", return_value=command)
        status_patch.start()
        self.addCleanup(status_patch.stop)
        restored = MainWindow(restore=True)
        try:
            page = restored.training_page
            self.assertTrue(page.job.running)
            self.assertEqual(page.job.run_id, run_id)
            self.assertEqual(restored.navigation.currentRow(), restored.pages.indexOf(page))
            self.assertFalse(page.start_button.isEnabled())
            self.assertFalse(restored.generate_button.isEnabled())

            loop = QEventLoop()
            page.job.finished.connect(lambda *_: loop.quit())
            QTimer.singleShot(5000, loop.quit)
            loop.exec()
            self.assertFalse(page.job.running)
            self.assertEqual(page.stage_label.text(), "Complete")
            self.assertEqual(page.validation_label.text(), "Recovered completion")
        finally:
            restored.training_page.shutdown()
            restored.job.shutdown()
            restored.deleteLater()

    def test_dataset_button_builds_a_dataset_without_blocking_the_window(self):
        root = Path(self.directory.name)
        source = root / "osu-stable"
        mapset = source / "Songs" / "123 Song"
        mapset.mkdir(parents=True)
        (mapset / "audio.mp3").write_bytes(b"audio fixture")
        (mapset / "map.osu").write_text(
            "osu file format v14\n[General]\nAudioFilename: audio.mp3\nMode: 0\n"
            "[Metadata]\nTitle: Song\nArtist: Artist\nCreator: Mapper\nVersion: Hard\n"
            "BeatmapID: 100\nBeatmapSetID: 123\n"
            "[Difficulty]\nCircleSize: 4\nOverallDifficulty: 5\nHPDrainRate: 5\n"
            "SliderMultiplier: 1.4\nSliderTickRate: 1\n"
            "[TimingPoints]\n0,500,4,2,0,100,1,0\n"
            "[HitObjects]\n256,192,1000,1,0\n256,192,1500,1,0\n",
            encoding="utf-8",
        )
        dataset = root / "dataset"
        page = self.window.training_page
        page.source_path.setText(str(source))
        page.dataset_path.setText(str(dataset))
        loop = QEventLoop()
        page.import_job.completed.connect(loop.quit)
        page.import_job.failed.connect(loop.quit)
        watchdog = QTimer()
        watchdog.setSingleShot(True)
        watchdog.timeout.connect(loop.quit)
        watchdog.start(10000)
        page.import_button.click()
        self.assertTrue(page.import_job.running)
        self.assertFalse(page.start_button.isEnabled())
        self.window.navigation.setCurrentRow(1)
        self.assertEqual(self.window.pages.currentIndex(), 1)
        loop.exec()
        watchdog.stop()
        APP.processEvents()
        self.assertFalse(page.import_job.running)
        self.assertTrue((dataset / "metadata.parquet").is_file(), page.import_status.text())
        self.assertIn("1 beatmaps", page.import_status.text())
        self.assertTrue(page.import_button.isEnabled())
        self.assertTrue(page.start_button.isEnabled())

    def test_generation_prevents_training_start(self):
        self.window.job._done = False
        with patch.object(self.window.training_page.job, "start") as start:
            self.window.start_training({})
        start.assert_not_called()
        self.assertIn("generation", self.window.training_page.validation_label.text())
        self.window.job._done = True

    def test_generation_is_blocked_while_dataset_import_runs(self):
        self.window.training_page.import_job._thread = object()
        try:
            self.window._training_activity_changed()
            self.assertFalse(self.window.generate_button.isEnabled())
            with patch.object(self.window, "_show_error") as show_error:
                self.window.start_generation()
            show_error.assert_called_once_with(
                "Wait for training or dataset import to finish before starting generation."
            )
        finally:
            self.window.training_page.import_job._thread = None


if __name__ == "__main__":
    unittest.main()
