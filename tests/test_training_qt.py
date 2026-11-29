"""Training workspace integration without weights, Docker, or a GPU."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEventLoop, QSettings, QTimer
from PyQt6.QtWidgets import QApplication, QFileDialog
import yaml

from desktop.app import MainWindow
from desktop.training_backends import Command
from desktop.training_page import TrainingPage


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
        with patch("desktop.app.check_bf16_support"), patch("desktop.app.optimal_compute_settings"):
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
        with (
            patch("desktop.app.check_bf16_support"),
            patch("desktop.app.optimal_compute_settings"),
        ):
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
