"""Qt integration tests; no model weights, network, or accelerator required."""

import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QEventLoop, QProcess, QSettings, QTimer, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel, QMessageBox

from desktop.app import MainWindow
from desktop.core import export_settings, validate_settings
from desktop.credits import CreditsDialog
from desktop.jobs import InferenceJob
from desktop.training_backends import Command


APP = QApplication.instance() or QApplication([])
APP.setApplicationName("Mapperatorinator Desktop Tests")
APP.setOrganizationName("Mapperatorinator Tests")


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, self.directory.name)
        self.window = MainWindow(restore=False)
        self.window.show()
        APP.processEvents()

    def tearDown(self):
        self.window.job.shutdown()
        self.window.hide()
        self.window.deleteLater()
        APP.processEvents()
        self.directory.cleanup()

    def test_default_form_and_web_settings_roundtrip(self):
        settings = self.window.settings()
        self.assertEqual(settings["model"], "v32")
        settings.update(title="音楽 — Title", fast_decoder_loop=True, precision="bf16")
        self.window.apply_settings(export_settings(settings))
        actual = self.window.settings()
        for key in ("title", "fast_decoder_loop", "precision"):
            self.assertEqual(actual[key], settings[key])
        self.assertEqual(self.window.pages.count(), 5)
        self.assertEqual(self.window.navigation.item(4).text(), "Training")
        self.assertIs(self.window.pages.widget(4), self.window.training_page)
        self.assertNotIn("config_yaml", actual)

    def test_model_and_mode_capabilities(self):
        self.window.fields["model"].setCurrentIndex(self.window.fields["model"].findData("v30"))
        self.assertFalse(self.window.descriptor_panel.isEnabled())
        self.assertFalse(self.window.fields["gamemode"].model().item(3).isEnabled())
        self.window.fields["model"].setCurrentIndex(self.window.fields["model"].findData("v32"))
        self.window.fields["gamemode"].setCurrentIndex(3)
        self.window.navigation.setCurrentRow(1)
        APP.processEvents()
        self.assertTrue(self.window.fields["keycount"].isVisible())
        self.assertFalse(self.window.fields["circle_size"].isVisible())
        self.assertTrue(self.window.fields["scroll_speed_ratio"].isVisible())

    def test_descriptor_click_and_keyboard_cycle(self):
        self.window.navigation.setCurrentRow(2)
        APP.processEvents()
        panel = self.window.descriptor_panel
        checkbox = panel.items["style/messy"]
        self.assertEqual(checkbox.checkState(), Qt.CheckState.Unchecked)
        QTest.mouseClick(checkbox, Qt.MouseButton.LeftButton, pos=checkbox.rect().center())
        self.assertEqual(panel.selections(), (["style/messy"], []))
        QTest.keyClick(checkbox, Qt.Key.Key_Space)
        self.assertEqual(panel.selections(), ([], ["style/messy"]))
        self.assertIn("Discourage", checkbox.accessibleDescription())
        QTest.keyClick(checkbox, Qt.Key.Key_Space)
        self.assertEqual(panel.selections(), ([], []))

    def test_descriptor_model_mode_filter_and_remembered_states(self):
        panel = self.window.descriptor_panel
        self.assertEqual(len(panel.items), 79)
        panel.set_selections(["skillset/jumps"], ["expression/simple"])
        self.window.fields["gamemode"].setCurrentIndex(1)
        self.assertEqual(len(panel.items), 51)
        self.assertNotIn("skillset/jumps", panel.items)
        self.assertEqual(self.window.settings()["descriptors"], [])
        self.window.fields["gamemode"].setCurrentIndex(0)
        self.assertEqual(self.window.settings()["descriptors"], ["skillset/jumps"])
        self.window.fields["model"].setCurrentIndex(self.window.fields["model"].findData("v30"))
        self.assertEqual(panel.items, {})
        self.assertEqual(panel.selections(), ([], []))
        self.window.fields["model"].setCurrentIndex(self.window.fields["model"].findData("v32"))
        self.assertEqual(self.window.settings()["descriptors"], ["skillset/jumps"])

    def test_descriptor_import_export_and_unknown_filtering(self):
        self.window.apply_settings({
            "version": "1.0", "settings": {"model": "v32", "gamemode": 0},
            "descriptors": {"positive": ["style/messy", "not-supported", "skillset/jumps"], "negative": ["expression/simple", "style/messy"]},
        })
        values = self.window.settings()
        self.assertEqual(values["descriptors"], ["skillset/jumps"])
        self.assertEqual(values["negative_descriptors"], ["style/messy", "expression/simple"])
        exported = export_settings(values)
        self.assertNotIn("not-supported", exported["descriptors"]["positive"])
        self.window.apply_settings(exported)
        self.assertEqual(self.window.settings()["negative_descriptors"], values["negative_descriptors"])

    def test_descriptor_search_does_not_change_submission(self):
        panel = self.window.descriptor_panel
        panel.set_selections(["style/messy"], [])
        panel.search.setText("slider tech")
        self.assertTrue(panel.items["style/messy"].isHidden())
        self.assertEqual(self.window.settings()["descriptors"], ["style/messy"])
        self.assertEqual([key for key, card, _ in panel.groups if not card.isHidden()], ["tech"])
        panel.search.clear()
        self.assertFalse(panel.items["style/messy"].isHidden())

    def test_hidden_reference_actions_do_not_leak_into_generation(self):
        self.window.fields["beatmap_path"].edit.setText("reference.osu")
        self.window.fields["add_to_beatmap"].setChecked(True)
        self.window.fields["overwrite_reference_beatmap"].setChecked(True)
        self.window.contexts["TIMING"].setChecked(True)
        self.window.fields["beatmap_path"].edit.clear()
        values = self.window.settings()
        self.assertFalse(values["add_to_beatmap"])
        self.assertFalse(values["overwrite_reference_beatmap"])
        self.assertEqual(values["in_context"], [])

    def test_reference_fill_and_validation(self):
        directory = Path(self.directory.name)
        audio = directory / "song.mp3"
        audio.touch()
        reference = directory / "reference.osu"
        reference.write_text("osu file format v14\n[General]\nAudioFilename: song.mp3\nMode:3\n[Metadata]\nTitle:音楽\nArtist:Artist\n[Difficulty]\nCircleSize:7\n", encoding="utf-8")
        self.window.fields["beatmap_path"].edit.setText(str(reference))
        self.window.fill_reference()
        values = self.window.settings()
        self.assertEqual(values["title"], "音楽")
        self.assertEqual(values["gamemode"], 3)
        overrides = validate_settings(values)
        self.assertEqual(overrides["keycount"], 7)
        self.assertEqual(overrides["audio_path"], str(audio.resolve()))

    def test_close_during_generation_cancels_then_closes(self):
        self.window.job._done = False
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            self.window.close()
        self.assertTrue(self.window.isVisible())
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes), patch.object(self.window.job, "cancel") as cancel:
            self.window.close()
        cancel.assert_called_once()
        self.assertTrue(self.window._closing)
        self.window.job._done = True
        self.window._job_finished("cancelled", "Generation cancelled.")
        APP.processEvents()
        self.assertFalse(self.window.isVisible())

    def test_second_close_offers_force_stop_for_local_training(self):
        self.window.training_page.job._running = True
        try:
            with (
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes),
                patch.object(self.window.training_page.job, "shutdown") as shutdown,
                patch.object(self.window.training_page.job, "cancel") as cancel,
            ):
                self.window.close()
                shutdown.assert_called_once()
                cancel.assert_not_called()
                self.assertTrue(self.window.isVisible())
                self.window.close()
                cancel.assert_called_once_with(force=True)
        finally:
            self.window.training_page.job._running = False
            self.window._close_poll.stop()
            self.window._force_close_timer.stop()

    def test_force_close_dialog_stops_timer_and_ignores_reentry(self):
        self.window._closing = True
        self.window.training_page.job._running = True
        self.window._force_close_timer.start()
        questions = []

        def answer(*_args):
            questions.append(True)
            self.assertFalse(self.window._force_close_timer.isActive())
            if len(questions) == 1:
                self.window._offer_force_close()
            return QMessageBox.StandardButton.No

        try:
            with patch.object(QMessageBox, "question", side_effect=answer):
                self.window._offer_force_close()
            self.assertEqual(len(questions), 1)
            self.assertFalse(self.window._offering_force_close)
            self.assertTrue(self.window._force_close_timer.isActive())
            with patch.object(QMessageBox, "question", side_effect=RuntimeError("dialog failed")):
                with self.assertRaisesRegex(RuntimeError, "dialog failed"):
                    self.window._offer_force_close()
            self.assertFalse(self.window._offering_force_close)
            self.assertFalse(self.window._force_close_timer.isActive())
            with (
                patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes),
                patch.object(self.window.training_page.job, "cancel") as cancel,
            ):
                self.window._offer_force_close()
            cancel.assert_called_once_with(force=True)
        finally:
            self.window.training_page.job._running = False
            self.window._force_close_timer.stop()

    def test_force_close_stops_timer_when_training_has_already_finished(self):
        self.window._force_close_timer.start()
        with patch.object(QMessageBox, "question") as question:
            self.window._offer_force_close()
        question.assert_not_called()
        self.assertFalse(self.window._force_close_timer.isActive())

    def test_timing_only_export_import(self):
        self.window.fields["output_type"].setCurrentIndex(1)
        settings = export_settings(self.window.settings())
        self.window.fields["output_type"].setCurrentIndex(0)
        self.window.apply_settings(settings)
        self.assertEqual(self.window.settings()["output_type"], ["TIMING"])

    def test_invalid_generation_never_starts_worker(self):
        with patch.object(self.window.job, "start") as start:
            self.window.start_generation()
        start.assert_not_called()
        self.assertFalse(self.window.error_label.isHidden())
        self.assertFalse(self.window.job.running)

    def test_help_about_opens_credits_page(self):
        self.assertIn("Credits", self.window.about_action.text())
        with patch.object(CreditsDialog, "exec", return_value=CreditsDialog.DialogCode.Accepted) as exec_dialog:
            self.window.about_action.trigger()
        exec_dialog.assert_called_once()
        dialog = CreditsDialog(self.window)
        try:
            self.assertIn("Credits", dialog.windowTitle())
            text = "\n".join(label.text() for label in dialog.findChildren(QLabel))
            for expected in ("OliBomby", "osuT5", "Hugging Face", "Jason Won", "Marvin", "osu!dreamer", "MIT License"):
                self.assertIn(expected, text)
        finally:
            dialog.deleteLater()

    def test_training_workspace_shortcuts_are_scoped(self):
        self.window.navigation.setCurrentRow(4)
        self.assertFalse(self.window.generate_action.isEnabled())
        with patch.object(self.window.training_page, "_save_yaml") as save_yaml:
            self.window.export_action.trigger()
        save_yaml.assert_called_once()
        with patch.object(self.window.job, "start") as start:
            self.window.start_generation()
        start.assert_not_called()
        self.window.navigation.setCurrentRow(0)
        self.assertTrue(self.window.generate_action.isEnabled())

    def test_generation_keeps_training_controls_busy_after_start(self):
        audio = Path(self.directory.name) / "song.mp3"
        audio.touch()
        self.window.fields["audio_path"].edit.setText(str(audio))
        def start(*_args):
            self.window.job._done = False
        with patch.object(self.window.job, "start", side_effect=start):
            self.window.start_generation()
        try:
            self.assertFalse(self.window.generate_button.isEnabled())
            self.assertFalse(self.window.training_page.start_button.isEnabled())
            self.assertTrue(self.window.training_page._inference_busy)
        finally:
            self.window.job._done = True
            self.window.clock.stop()
            self.window._job_finished("cancelled", "Test complete.")

    def test_synchronous_generation_start_failure_restores_controls_and_clock(self):
        audio = Path(self.directory.name) / "song.mp3"
        audio.touch()
        self.window.fields["audio_path"].edit.setText(str(audio))

        def fail_to_start(process, *_args):
            process.errorOccurred.emit(QProcess.ProcessError.FailedToStart)

        with (
            patch("desktop.jobs.QStandardPaths.writableLocation", return_value=self.directory.name),
            patch.object(QProcess, "start", new=fail_to_start),
        ):
            self.window.start_generation()
        self.assertFalse(self.window.job.running)
        self.assertFalse(self.window.cancel_button.isEnabled())
        self.assertTrue(self.window.generate_button.isEnabled())
        self.assertFalse(self.window.clock.isActive())
        self.assertFalse(self.window.training_page._inference_busy)
        self.assertEqual(self.window.stage_label.text(), "Failed")

    def test_pending_training_disables_gpu_and_import_controls(self):
        self.window._pending_training_settings = {"preset": "lora_v32"}
        self.window._training_activity_changed()
        self.assertFalse(self.window.generate_button.isEnabled())
        self.assertFalse(self.window.training_page.start_button.isEnabled())
        with patch.object(self.window.job, "start") as start:
            self.window.start_generation()
        start.assert_not_called()
        self.window._pending_training_settings = None
        self.window._training_activity_changed()
        self.assertTrue(self.window.generate_button.isEnabled())

    def test_close_clears_pending_training_before_worker_shutdown(self):
        self.window._pending_training_settings = {"preset": "lora_v32"}
        with patch.object(self.window, "_launch_training") as launch:
            self.window.close()
            self.window._on_model_unloaded()
        self.assertTrue(self.window._closing)
        self.assertIsNone(self.window._pending_training_settings)
        launch.assert_not_called()
        self.assertFalse(self.window.isVisible())

    def test_fast_decoder_defaults_roundtrip_and_indexed_cuda(self):
        values = self.window.settings()
        self.assertIsNone(values["fast_decoder_loop"])
        self.assertIsNone(values["super_timing_fast_loop"])
        values.update(fast_decoder_loop=False, super_timing_fast_loop=True, device="cuda:2")
        self.window.apply_settings(values)
        actual = self.window.settings()
        self.assertIs(actual["fast_decoder_loop"], False)
        self.assertIs(actual["super_timing_fast_loop"], True)
        self.assertEqual(actual["device"], "cuda:2")
        self.assertNotIn("MAP", self.window.contexts)

    def test_bf16_compute_option_and_preference_caching(self):
        precision_box = self.window.fields["precision"]
        auto_idx = precision_box.findData("auto")
        self.assertGreaterEqual(auto_idx, 0)
        self.assertIn("BF16", precision_box.itemText(auto_idx))

        bf16_payload = {
            "supported": True,
            "gpu_name": "RTX Test",
            "compute_capability": "8.9",
            "reason": "GPU supports bf16",
        }
        payload = {"device": "cuda", "precision": "bf16", "bf16": bf16_payload}
        script = "print(" + repr("MAPPERATORINATOR_COMPUTE " + json.dumps(payload)) + ")"
        command = (sys.executable, ["-u", "-c", script])
        with patch.object(self.window, "_compute_probe_command", return_value=command):
            self.window.detect_optimal_compute(refresh=True)
            self.assertFalse(self.window.detect_compute_button.isEnabled())
            loop = QEventLoop()
            self.window._compute_process.finished.connect(loop.quit)
            QTimer.singleShot(10000, loop.quit)
            loop.exec()
        self.assertIsNone(self.window._compute_process)
        self.assertTrue(self.window.detect_compute_button.isEnabled())
        self.assertEqual(self.window.settings()["device"], "cuda")
        self.assertEqual(self.window.settings()["precision"], "bf16")
        self.assertIn("RTX Test", self.window.compute_status_label.text())

        cached_raw = self.window.preferences.value("cachedOptimalCompute", "")
        self.assertTrue(cached_raw)
        self.assertEqual(json.loads(cached_raw)["precision"], "bf16")

        # Reopening with restore=True loads the cached settings without re-probing hardware.
        with patch.object(MainWindow, "detect_optimal_compute", side_effect=AssertionError("Startup must not probe hardware")):
            restored = MainWindow(restore=True)
        try:
            self.assertEqual(restored.settings()["device"], "cuda")
            self.assertEqual(restored.settings()["precision"], "bf16")
            self.assertIn("RTX Test", restored.compute_status_label.text())
        finally:
            restored.job.shutdown()
            restored.deleteLater()

        # A fresh installation stays automatic and never imports PyTorch in the window.
        self.window.preferences.clear()
        self.window.preferences.sync()
        with patch.object(MainWindow, "detect_optimal_compute", side_effect=AssertionError("Startup must not probe hardware")):
            first_launch = MainWindow(restore=True)
        try:
            self.assertEqual(first_launch.settings()["device"], "auto")
            self.assertIsNone(first_launch._compute_process)
            self.assertFalse(first_launch.preferences.value("cachedOptimalCompute", ""))
        finally:
            first_launch.shutdown()
            first_launch.deleteLater()

    def test_first_window_does_not_import_pytorch(self):
        script = (
            "import sys,tempfile; from PyQt6.QtCore import QSettings; "
            "from PyQt6.QtWidgets import QApplication; "
            "from desktop.app import MainWindow; "
            "directory=tempfile.TemporaryDirectory(); "
            "QSettings.setDefaultFormat(QSettings.Format.IniFormat); "
            "QSettings.setPath(QSettings.Format.IniFormat,QSettings.Scope.UserScope,directory.name); "
            "app=QApplication([]); app.setOrganizationName('Startup Test'); "
            "app.setApplicationName('Startup Test'); "
            "window=MainWindow(restore=True); "
            "assert 'torch' not in sys.modules, 'GUI loaded PyTorch'; "
            "assert window.settings()['device']=='auto'; window.shutdown()"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_compute_probe_timeout_clears_state_before_kill_and_preserves_message(self):
        for closing in (False, True):
            with self.subTest(closing=closing):
                process = Mock()
                self.window._closing = closing
                self.window._compute_process = process
                self.window.detect_compute_button.setEnabled(False)

                def finish_during_kill():
                    self.assertIsNone(self.window._compute_process)
                    self.assertEqual(self.window.detect_compute_button.isEnabled(), not closing)
                    self.window._compute_probe_finished(process, -1)

                process.kill.side_effect = finish_during_kill
                self.window._compute_probe_timeout(process)
                self.assertIsNone(self.window._compute_process)
                self.assertEqual(self.window.detect_compute_button.isEnabled(), not closing)
                process.finished.connect.assert_called_once_with(process.deleteLater)
                process.kill.assert_called_once_with()
                self.assertIn("timed out", self.window.compute_status_label.text())
                self.assertEqual(self.window.statusBar().currentMessage(), self.window.compute_status_label.text())
        self.window._closing = False

    def test_stale_compute_probe_timeout_cannot_clear_new_probe(self):
        old, current = Mock(), Mock()
        self.window._compute_process = current
        try:
            self.window._compute_probe_timeout(old)
            self.assertIs(self.window._compute_process, current)
            old.kill.assert_not_called()
            current.kill.assert_not_called()
        finally:
            self.window._compute_process = None

    def test_compute_probe_failure_preserves_automatic_device(self):
        command = (sys.executable, ["-u", "-c", "raise SystemExit(7)"])
        with patch.object(self.window, "_compute_probe_command", return_value=command):
            self.window.detect_optimal_compute()
            loop = QEventLoop()
            self.window._compute_process.finished.connect(loop.quit)
            QTimer.singleShot(10000, loop.quit)
            loop.exec()
        self.assertEqual(self.window.settings()["device"], "auto")
        self.assertTrue(self.window.detect_compute_button.isEnabled())
        self.assertIn("could not complete", self.window.compute_status_label.text())


class JobTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.location = patch("desktop.jobs.QStandardPaths.writableLocation", return_value=self.directory.name)
        self.location.start()
        self.job = InferenceJob()
        self.outputs = []
        self.progress = []
        self.results = []
        self.job.output.connect(self.outputs.append)
        self.job.progress.connect(self.progress.append)
        self.job.finished.connect(lambda *result: self.results.append(result))

    def tearDown(self):
        self.job.shutdown()
        self.location.stop()
        self.directory.cleanup()

    def run_job(self, script=None, program=None, cancel=False):
        loop = QEventLoop()
        self.job.finished.connect(lambda *_: loop.quit())
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        timer.start(12000)
        command = (program, []) if program else (sys.executable, ["-u", "-c", script])
        with patch.object(self.job, "_command", return_value=command):
            self.job.start("v32", {"use_server": False})
        if cancel:
            QTimer.singleShot(150, self.job.cancel)
        loop.exec()
        timer.stop()
        self.assertTrue(self.results, "Worker did not finish before timeout")
        self.assertFalse(self.job.running)
        self.assertIsNone(self.job._request)
        self.assertIsNone(self.job.process)

    def test_success_unicode_cr_progress_and_result(self):
        script = (
            "import json,sys; "
            "sys.stdout.buffer.write('音楽\\n 42%|test\\r 100%|done\\n'.encode('utf-8')); sys.stdout.flush(); "
            "print('MAPPERATORINATOR_RESULT '+json.dumps({'path':'result.osu'}),flush=True)"
        )
        self.run_job(script)
        self.assertEqual(self.results[0][0], "completed")
        self.assertIn("音楽", self.outputs)
        self.assertEqual(self.progress, [42, 100])
        self.assertTrue(self.job.result_path.endswith("result.osu"))
        self.assertIn("音楽", self.job.log_path.read_text(encoding="utf-8"))

    def test_nonzero_exit_flushes_partial_stderr(self):
        self.run_job("import sys; sys.stderr.write('diagnostic without newline'); sys.exit(7)")
        self.assertEqual(self.results[0][0], "failed")
        self.assertIn("diagnostic without newline", self.outputs)
        self.assertIn("7", self.results[0][1])

    def test_failed_to_start(self):
        self.run_job(program=str(Path(self.directory.name) / "missing-python"))
        self.assertEqual(self.results[0][0], "failed")

    def test_cancel_reaps_worker(self):
        self.run_job("import time; print('ready',flush=True); time.sleep(60)", cancel=True)
        self.assertEqual(self.results[0][0], "cancelled")

    def test_request_paths_with_spaces_are_passed_as_arguments(self):
        script = "import json,pathlib,sys; data=json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8')); print(data['model'])"
        with patch.object(self.job, "_command", side_effect=lambda request: (sys.executable, ["-u", "-c", script, str(request)])):
            loop = QEventLoop()
            self.job.finished.connect(lambda *_: loop.quit())
            self.job.start("v32", {"title": "音楽"})
            QTimer.singleShot(10000, loop.quit)
            loop.exec()
        self.assertEqual(self.results[0][0], "completed")
        self.assertIn("v32", self.outputs)

    def _resident_script(self):
        return (
            "import json, os, pathlib, sys\n"
            "print('MAPPERATORINATOR_READY', flush=True)\n"
            "for line in iter(sys.stdin.readline, ''):\n"
            "    line = line.strip()\n"
            "    if not line:\n"
            "        continue\n"
            "    cmd = json.loads(line)\n"
            "    if cmd['cmd'] == 'quit':\n"
            "        print('Unloaded model from memory.', flush=True)\n"
            "        print('MAPPERATORINATOR_UNLOADED', flush=True)\n"
            "        break\n"
            "    if cmd['cmd'] == 'run':\n"
            "        req = json.loads(pathlib.Path(cmd['request_path']).read_text(encoding='utf-8'))\n"
            "        model_name = req['model']\n"
            "        diff = req['overrides'].get('difficulty')\n"
            "        print(f'pid={os.getpid()} model={model_name} diff={diff}', flush=True)\n"
            "        print('MAPPERATORINATOR_RESULT ' + json.dumps({'path': f'out-{model_name}.osu'}), flush=True)\n"
            "        print('MAPPERATORINATOR_DONE ' + json.dumps({'status': 'completed', 'message': 'Generation complete.'}), flush=True)\n"
        )

    def test_resident_worker_reuses_process_and_unloads_after_idle_timeout(self):
        job = InferenceJob(idle_timeout_ms=250)
        outputs, results, unloaded = [], [], []
        job.output.connect(outputs.append)
        job.finished.connect(lambda *res: results.append(res))
        job.model_unloaded.connect(lambda: unloaded.append(True))
        try:
            cmd = (sys.executable, ["-u", "-c", self._resident_script(), "--serve"])
            with patch.object(job, "_command", return_value=cmd):
                # First run spawns resident worker.
                loop = QEventLoop()
                job.finished.connect(lambda *_: loop.quit())
                timer = QTimer()
                timer.setSingleShot(True)
                timer.timeout.connect(loop.quit)
                timer.start(10000)
                job.start("v32", {"difficulty": 5.0})
                loop.exec()
                timer.stop()
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0][0], "completed")
                self.assertIsNotNone(job.process)
                self.assertTrue(job._idle_timer.isActive())

                # Second run reuses the same process PID without respawning.
                loop2 = QEventLoop()
                job.finished.connect(lambda *_: loop2.quit())
                timer2 = QTimer()
                timer2.setSingleShot(True)
                timer2.timeout.connect(loop2.quit)
                timer2.start(10000)
                job.start("v32", {"difficulty": 7.5})
                loop2.exec()
                timer2.stop()
                self.assertEqual(len(results), 2)
                self.assertEqual(results[1][0], "completed")
                pid_lines = [line for line in outputs if line.startswith("pid=")]
                self.assertEqual(len(pid_lines), 2)
                self.assertEqual(pid_lines[0].split()[0], pid_lines[1].split()[0])
                self.assertIn("diff=7.5", pid_lines[1])

                # Wait for idle timeout to unload the worker automatically.
                unload_loop = QEventLoop()
                job.model_unloaded.connect(unload_loop.quit)
                unload_timer = QTimer()
                unload_timer.setSingleShot(True)
                unload_timer.timeout.connect(unload_loop.quit)
                unload_timer.start(10000)
                unload_loop.exec()
                unload_timer.stop()
                self.assertEqual(len(unloaded), 1)
                self.assertIsNone(job.process)
                self.assertIn("Unloaded model from memory.", outputs)
                self.assertNotIn("MAPPERATORINATOR_UNLOADED", outputs)
                self.assertNotIn("MAPPERATORINATOR_READY", outputs)
        finally:
            job.shutdown()

    def test_shutdown_stops_idle_resident_worker(self):
        job = InferenceJob(idle_timeout_ms=60000)
        results = []
        job.finished.connect(lambda *res: results.append(res))
        try:
            cmd = (sys.executable, ["-u", "-c", self._resident_script(), "--serve"])
            with patch.object(job, "_command", return_value=cmd):
                loop = QEventLoop()
                job.finished.connect(lambda *_: loop.quit())
                timer = QTimer()
                timer.setSingleShot(True)
                timer.timeout.connect(loop.quit)
                timer.start(10000)
                job.start("v32", {"difficulty": 5.0})
                loop.exec()
                timer.stop()
                self.assertEqual(len(results), 1)
                self.assertIsNotNone(job.process)
                job.shutdown()
                self.assertIsNone(job.process)
        finally:
            job.shutdown()


if __name__ == "__main__":
    unittest.main()
