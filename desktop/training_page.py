"""Training-only workspace widgets; inference settings stay in desktop.app."""

import sys
import time
from pathlib import Path

import yaml
from PyQt6.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from desktop.training_core import (
    TRAINING_DEFAULTS,
    list_training_presets,
    load_training_preset,
    load_training_settings,
    parse_training_yaml,
    validate_training_settings,
)


class TrainingPage(QWidget):
    train_requested = pyqtSignal(dict)
    import_requested = pyqtSignal(dict)
    activity_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        from desktop.training_jobs import DatasetImportJob, TrainingJob

        self.job = TrainingJob(self)
        self.import_job = DatasetImportJob(self)
        self._inference_busy = False
        self._started_at = None
        self._build_ui()
        self.apply_settings(TRAINING_DEFAULTS)
        self.job.output.connect(self.log_view.appendPlainText)
        self.job.stage.connect(self.stage_label.setText)
        self.job.progress.connect(self._training_progress)
        self.job.finished.connect(self._training_finished)
        self.import_job.output.connect(self.log_view.appendPlainText)
        self.import_job.progress.connect(self._import_progress)
        self.import_job.completed.connect(self._import_completed)
        self.import_job.failed.connect(self._import_failed)
        self.import_job.cancelled.connect(self._import_cancelled)
        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self._tick)
        for edit in (self.pretrained_path, self.batch_size, self.grad_acc, self.total_steps,
                     self.learning_rate, self.lora_rank, self.lora_alpha, self.lora_dropout,
                     self.checkpoint_path, self.save_every, self.num_workers,
                     *self.split_fields.values()):
            edit.textChanged.connect(self._controls_changed)
        self.precision.currentIndexChanged.connect(self._controls_changed)
        self.mixed_precision.currentIndexChanged.connect(self._controls_changed)
        self.wandb_mode.currentIndexChanged.connect(self._controls_changed)

    @property
    def running(self):
        return self.job.running or self.import_job.running

    def shutdown(self):
        self.import_job.shutdown()
        self.job.shutdown()

    def recover(self, run_output=None):
        """Resume monitoring an unresolved container run after a desktop restart."""
        output_root = run_output or self.run_output.text().strip()
        if not self.job.recover(output_root):
            return False
        self._started_at = time.monotonic()
        self.elapsed_label.setText("Elapsed 0:00")
        self.metrics_label.setText("Reconnected; checking training status…")
        self.progress_bar.setRange(0, 0)
        self.tabs.setCurrentIndex(self.monitor_index)
        self.target_label.setText(
            f"Local records: {self.job.run_dir}\nTraining output: {self.job.target_run_dir}"
        )
        self.open_run_button.setEnabled(bool(self.job.run_dir))
        self.open_log_button.setEnabled(bool(self.job.log_path))
        self.clock.start()
        self._refresh_activity()
        return True

    def _path_row(self, caption, *, folder=True, file_filter="All files (*)", folder_choice=None):
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit()
        edit.setClearButtonEnabled(True)
        edit.setAccessibleName(caption)
        browse = QPushButton("Browse…")

        def choose():
            initial = edit.text().strip() or str(Path.home())
            choose_folder = folder_choice() if folder_choice else folder
            if choose_folder:
                value = QFileDialog.getExistingDirectory(self, caption, initial)
            else:
                value, _ = QFileDialog.getOpenFileName(self, caption, initial, file_filter)
            if value:
                edit.setText(value)

        browse.clicked.connect(choose)
        layout.addWidget(edit, 1)
        layout.addWidget(browse)
        return widget, edit

    def _form(self, parent):
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(10)
        parent.addLayout(form)
        return form

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 12, 22, 22)
        title = QLabel("LoRA training")
        title.setObjectName("sectionTitle")
        root.addWidget(title)
        intro = QLabel(
            "Create an MMRS dataset from local osu! libraries or prepared mapsets, "
            "edit the Hydra training configuration, then run locally or in a container."
        )
        intro.setObjectName("hint")
        intro.setWordWrap(True)
        root.addWidget(intro)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        self._dataset_tab()
        self._parameters_tab()
        self._runtime_tab()
        self._monitor_tab()

        actions = QHBoxLayout()
        self.cancel_import_button = QPushButton("Cancel dataset import")
        self.cancel_import_button.clicked.connect(self.import_job.cancel)
        self.cancel_import_button.hide()
        actions.addWidget(self.cancel_import_button)
        self.validation_label = QLabel("Preset values are editable; advanced Hydra fields remain available in the YAML editor.")
        self.validation_label.setObjectName("hint")
        self.validation_label.setWordWrap(True)
        actions.addWidget(self.validation_label, 1)
        self.start_button = QPushButton("Start LoRA training")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self._request_training)
        actions.addWidget(self.start_button)
        root.addLayout(actions)

    def _dataset_tab(self):
        page = QWidget()
        outer = QVBoxLayout(page)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        source_form = self._form(layout)
        self.source_type = QComboBox()
        for label, value in (
            ("osu!Stable Songs folder", "stable"),
            ("osu!lazer installation", "lazer"),
            ("Prepared map folder", "map_folder"),
            (".osz beatmap archive", "osz"),
        ):
            self.source_type.addItem(label, value)
        source_form.addRow("Import source", self.source_type)
        self.source_path_widget, self.source_path = self._path_row(
            "Select osu! source", file_filter="osu! beatmap archive (*.osz);;All files (*)",
            folder_choice=lambda: self.source_type.currentData() != "osz",
        )
        source_form.addRow("Source path", self.source_path_widget)
        self.source_hint = QLabel()
        self.source_hint.setObjectName("hint")
        self.source_hint.setWordWrap(True)
        source_form.addRow("", self.source_hint)
        self.source_type.currentIndexChanged.connect(self._update_source_picker)

        dataset_form = self._form(layout)
        self.dataset_widget, self.dataset_path = self._path_row("Select MMRS dataset", folder=True)
        dataset_form.addRow("Dataset output / training path", self.dataset_widget)
        self.dataset_output = self.dataset_path
        self.import_status = QLabel("No dataset import run yet.")
        self.import_status.setObjectName("hint")
        self.import_status.setWordWrap(True)
        dataset_form.addRow("Import status", self.import_status)

        metadata = self._form(layout)
        self.dataset_status = QComboBox()
        for status in ("graveyard", "wip", "pending", "ranked", "approved", "qualified", "loved"):
            self.dataset_status.addItem(status.title(), status)
        self.mapper_id = QLineEdit("-1")
        self.mapper_id.setToolTip("Use -1 when the map creator is unknown; offline import does not contact osu! servers.")
        self.dataset_year = QLineEdit()
        self.dataset_year.setPlaceholderText("Use .osu file timestamp")
        metadata.addRow("Status written to MMRS metadata", self.dataset_status)
        metadata.addRow("Mapper user ID", self.mapper_id)
        metadata.addRow("Override year", self.dataset_year)
        import_controls = QHBoxLayout()
        self.import_button = QPushButton("Build / append MMRS dataset")
        self.import_button.clicked.connect(self._request_import)
        import_controls.addWidget(self.import_button)
        self.open_dataset_button = QPushButton("Open dataset folder")
        self.open_dataset_button.clicked.connect(lambda: self._open_local(self.dataset_path.text().strip()))
        import_controls.addWidget(self.open_dataset_button)
        import_controls.addStretch(1)
        layout.addLayout(import_controls)
        layout.addStretch(1)
        scroll.setWidget(content)
        outer.addWidget(scroll)
        self.tabs.addTab(page, "Dataset")

    def _parameters_tab(self):
        page = QWidget()
        outer = QVBoxLayout(page)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        form = self._form(layout)
        self.preset = QComboBox()
        for name in list_training_presets():
            self.preset.addItem(name, name)
        self.preset.currentIndexChanged.connect(self._load_selected_preset)
        form.addRow("Base Hydra preset", self.preset)
        self.run_name = QLineEdit("lora-run")
        form.addRow("Run name", self.run_name)

        common = self._form(layout)
        self.pretrained_path = QLineEdit()
        self.precision = QComboBox()
        for label, value in (("FP32", "fp32"), ("FP16", "fp16"), ("BF16", "bf16"),
                             ("AMP", "amp"), ("Inherit preset", "")):
            self.precision.addItem(label, value)
        self.batch_size = QLineEdit()
        self.grad_acc = QLineEdit()
        self.total_steps = QLineEdit()
        self.learning_rate = QLineEdit()
        self.lora_rank = QLineEdit()
        self.lora_alpha = QLineEdit()
        self.lora_dropout = QLineEdit()
        for widget in (self.batch_size, self.grad_acc, self.total_steps, self.learning_rate, self.lora_rank, self.lora_alpha, self.lora_dropout):
            widget.textChanged.connect(self._update_microbatch)
        self.microbatch_hint = QLabel("Effective microbatch is derived from batch size and gradient accumulation.")
        self.microbatch_hint.setObjectName("hint")
        common.addRow("Pretrained model", self.pretrained_path)
        common.addRow("Model precision", self.precision)
        self.mixed_precision = QComboBox()
        for label, value in (("BF16", "bf16"), ("FP16", "fp16"), ("FP8", "fp8"),
                             ("Disabled", "no"), ("Inherit preset", "")):
            self.mixed_precision.addItem(label, value)
        common.addRow("Training mixed precision", self.mixed_precision)
        common.addRow("Optimizer batch size", self.batch_size)
        common.addRow("Gradient accumulation", self.grad_acc)
        common.addRow("Total optimizer steps", self.total_steps)
        common.addRow("Base learning rate", self.learning_rate)
        common.addRow("LoRA rank", self.lora_rank)
        common.addRow("LoRA alpha", self.lora_alpha)
        common.addRow("LoRA dropout", self.lora_dropout)
        common.addRow("Derived microbatch", self.microbatch_hint)
        self.checkpoint_path = QLineEdit()
        self.checkpoint_path.setPlaceholderText("Optional Accelerate checkpoint to resume")
        self.save_every = QLineEdit()
        self.num_workers = QLineEdit()
        common.addRow("Resume checkpoint", self.checkpoint_path)
        common.addRow("Checkpoint interval (steps)", self.save_every)
        common.addRow("Data loader workers", self.num_workers)

        splits = self._form(layout)
        self.split_fields = {}
        for key, label in (("train_dataset_start", "Training start mapset"),
                           ("train_dataset_end", "Training end mapset (exclusive)"),
                           ("test_dataset_start", "Validation start mapset"),
                           ("test_dataset_end", "Validation end mapset (exclusive)")):
            edit = QLineEdit()
            edit.setAccessibleName(label)
            self.split_fields[key] = edit
            splits.addRow(label, edit)
        split_hint = QLabel("Splits use mapset indices. Set validation start and end to the same value to disable validation; filters and game modes are editable below.")
        split_hint.setObjectName("hint")
        split_hint.setWordWrap(True)
        splits.addRow("", split_hint)

        editor_heading = QLabel("Full Hydra YAML override")
        editor_heading.setObjectName("sectionTitle")
        layout.addWidget(editor_heading)
        editor_note = QLabel("All preset fields remain editable here, including dataset filters/splits, optimizer, LoRA targets, evaluation, checkpointing, logging, and profiling. Fields not specified inherit from the selected Hydra preset.")
        editor_note.setObjectName("hint")
        editor_note.setWordWrap(True)
        layout.addWidget(editor_note)
        file_actions = QHBoxLayout()
        self.load_yaml_button = QPushButton("Load YAML…")
        self.load_yaml_button.clicked.connect(self._load_yaml)
        self.save_yaml_button = QPushButton("Save YAML…")
        self.save_yaml_button.clicked.connect(self._save_yaml)
        file_actions.addWidget(self.load_yaml_button)
        file_actions.addWidget(self.save_yaml_button)
        file_actions.addStretch(1)
        layout.addLayout(file_actions)
        self.config_editor = QPlainTextEdit()
        self.config_editor.setAccessibleName("Full Hydra training YAML overrides")
        self.config_editor.setPlaceholderText("Edit all Hydra configuration values as YAML")
        self.config_editor.setMinimumHeight(230)
        self.config_editor.textChanged.connect(self._sync_controls_from_yaml)
        layout.addWidget(self.config_editor, 1)
        layout.addStretch(1)
        scroll.setWidget(content)
        outer.addWidget(scroll)
        self.tabs.addTab(page, "Parameters")
        self._load_selected_preset()

    def _runtime_tab(self):
        page = QWidget()
        outer = QVBoxLayout(page)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        form = self._form(layout)
        self.runtime_form = form
        self.backend = QComboBox()
        for label, value in (
            ("Local Python interpreter", "local_python"),
            ("Docker Desktop / local Compose", "docker_compose"),
            ("Existing Docker container", "docker_container"),
            ("Remote Docker context / host", "docker_remote"),
        ):
            self.backend.addItem(label, value)
        self.backend.currentIndexChanged.connect(self._update_backend_fields)
        form.addRow("Training runtime", self.backend)
        self.python_widget, self.python_path = self._path_row("Select Python interpreter", folder=False, file_filter="Python (*.exe);;All files (*)")
        form.addRow("Python interpreter", self.python_widget)
        self.docker_context = QLineEdit("default")
        self.container_name = QLineEdit()
        self.container_project = QLineEdit("/workspace/Mapperatorinator")
        form.addRow("Docker context", self.docker_context)
        form.addRow("Container name / ID", self.container_name)
        form.addRow("Project root in container", self.container_project)
        self.run_output_widget, self.run_output = self._path_row("Choose local run records folder", folder=True)
        form.addRow("Local run records / logs", self.run_output_widget)
        self.target_dataset_path = QLineEdit()
        self.target_dataset_path.setPlaceholderText("/workspace/datasets/my-dataset")
        self.target_run_output = QLineEdit()
        self.target_run_output.setPlaceholderText("Default: <container project>/training-runs")
        form.addRow("Dataset path inside container", self.target_dataset_path)
        form.addRow("Output root inside container", self.target_run_output)
        self.wandb_mode = QComboBox()
        for label, value in (("Offline", "offline"), ("Online", "online"), ("Disabled", "disabled")):
            self.wandb_mode.addItem(label, value)
        form.addRow("W&B mode", self.wandb_mode)
        self.runtime_hint = QLabel("The selected environment is probed before training. Docker contexts and target paths are kept separate from local paths.")
        self.runtime_hint.setObjectName("hint")
        self.runtime_hint.setWordWrap(True)
        layout.addWidget(self.runtime_hint)
        layout.addStretch(1)
        scroll.setWidget(content)
        outer.addWidget(scroll)
        self.tabs.addTab(page, "Runtime")
        self._update_backend_fields()

    def _monitor_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.stage_label = QLabel("Ready to train")
        self.stage_label.setObjectName("sectionTitle")
        layout.addWidget(self.stage_label)
        self.elapsed_label = QLabel("Elapsed 0:00")
        layout.addWidget(self.elapsed_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)
        self.metrics_label = QLabel("Optimizer steps and losses will appear here.")
        self.metrics_label.setWordWrap(True)
        layout.addWidget(self.metrics_label)
        self.target_label = QLabel()
        self.target_label.setWordWrap(True)
        self.target_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.target_label)
        self.checkpoint_label = QLabel()
        self.checkpoint_label.setWordWrap(True)
        self.checkpoint_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.checkpoint_label)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(10000)
        self.log_view.setAccessibleName("Training and dataset import log")
        layout.addWidget(self.log_view, 1)
        actions = QHBoxLayout()
        self.stop_button = QPushButton("Stop and save checkpoint")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self._stop_training)
        self.force_button = QPushButton("Force stop…")
        self.force_button.setEnabled(False)
        self.force_button.clicked.connect(self._force_stop_training)
        self.open_run_button = QPushButton("Open local run folder")
        self.open_run_button.setEnabled(False)
        self.open_run_button.clicked.connect(lambda: self._open_local(self.job.run_dir))
        self.open_log_button = QPushButton("Open log")
        self.open_log_button.setEnabled(False)
        self.open_log_button.clicked.connect(lambda: self._open_local(self.job.log_path))
        for button in (self.stop_button, self.force_button, self.open_run_button, self.open_log_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.monitor_index = self.tabs.addTab(page, "Run monitor")

    def set_inference_busy(self, busy):
        self._inference_busy = bool(busy)
        self._refresh_activity()

    def _refresh_activity(self):
        training = self.job.running
        importing = self.import_job.running
        self.start_button.setEnabled(not (training or importing or self._inference_busy))
        self.import_button.setEnabled(not (training or importing))
        self.cancel_import_button.setVisible(importing)
        self.stop_button.setEnabled(training)
        self.force_button.setEnabled(training)
        self.tabs.widget(0).setEnabled(not (training or importing))
        self.tabs.widget(1).setEnabled(not training)
        self.tabs.widget(2).setEnabled(not training)
        self.activity_changed.emit()

    def start_training(self, settings):
        if self.running or self._inference_busy:
            self.validation_label.setText("Wait for the active job to finish before starting training.")
            return
        self.log_view.clear()
        self.checkpoint_label.clear()
        self.metrics_label.setText("Preparing training environment…")
        self.progress_bar.setRange(0, 0)
        self.tabs.setCurrentIndex(self.monitor_index)
        try:
            self.job.start(settings)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            self.validation_label.setText(str(exc))
            self.log_view.appendPlainText(str(exc))
            self.stage_label.setText("Could not start training")
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self._refresh_activity()
            return
        self._started_at = time.monotonic()
        self.elapsed_label.setText("Elapsed 0:00")
        if self.job.running:
            self.clock.start()
        self.target_label.setText(
            f"Local records: {self.job.run_dir}\nTraining output: {self.job.target_run_dir}"
        )
        self.open_run_button.setEnabled(bool(self.job.run_dir))
        self.open_log_button.setEnabled(bool(self.job.log_path))
        self._refresh_activity()

    def _training_progress(self, event):
        step, total = event.get("step"), event.get("total_steps")
        if isinstance(step, (int, float)) and isinstance(total, (int, float)) and total > 0:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(max(0, min(100, int(100 * step / total))))
            text = f"Step {int(step)} / {int(total)}"
            if event.get("epoch") is not None:
                text += f" · Epoch {event['epoch']}"
            metrics = event.get("metrics")
            if isinstance(metrics, dict):
                values = [f"{key}: {value:.6g}" if isinstance(value, (int, float)) else f"{key}: {value}"
                          for key, value in metrics.items() if key != "step"]
                if values:
                    text += "\n" + " · ".join(values)
            self.metrics_label.setText(text)
        checkpoint = event.get("lora_path") or event.get("checkpoint_path")
        if checkpoint:
            self.checkpoint_label.setText(f"Saved checkpoint / adapter: {checkpoint}")
        if event.get("event") == "started":
            self.target_label.setText(
                f"Local records: {self.job.run_dir}\nTraining output: {event.get('run_dir', self.job.target_run_dir)}"
            )

    def _training_finished(self, status, message):
        self.clock.stop()
        self._tick()
        self.stage_label.setText({"completed": "Complete", "cancelled": "Cancelled", "failed": "Failed",
                                  "unknown": "Connection lost — run status unknown"}.get(status, status.title()))
        self.validation_label.setText(message)
        self.log_view.appendPlainText(message)
        self.progress_bar.setRange(0, 100)
        if status == "completed":
            self.progress_bar.setValue(100)
        self._refresh_activity()

    def _stop_training(self):
        self.job.cancel()
        self.stop_button.setEnabled(False)

    def _force_stop_training(self):
        answer = QMessageBox.warning(
            self, "Force stop training?",
            "Force stopping can lose steps since the last saved checkpoint. Stop this training process now?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.job.cancel(force=True)

    def start_import(self, request):
        if self.running:
            self.validation_label.setText("Wait for the active training or import job to finish.")
            return
        try:
            self.import_job.start(request)
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            self._import_failed(str(exc))
            return
        self.import_status.setText("Scanning and converting dataset…")
        self._refresh_activity()

    def _import_progress(self, progress):
        self.import_status.setText(f"{progress.stage}: {progress.current} / {progress.total}")

    def _import_completed(self, summary):
        message = (f"Added {summary.maps_added} beatmaps in {summary.mapsets_added} mapsets. "
                   f"Dataset total: {summary.total_maps} beatmaps / {summary.total_mapsets} mapsets. "
                   f"Skipped: {len(summary.skipped)}.")
        self.import_status.setText(message)
        self.validation_label.setText(message)
        self.log_view.appendPlainText(message)
        for skipped in summary.skipped:
            self.log_view.appendPlainText(f"Skipped {skipped.path}: {skipped.reason}")
        self._refresh_activity()

    def _import_failed(self, message):
        self.import_status.setText(f"Import failed: {message}")
        self.validation_label.setText(str(message))
        self.log_view.appendPlainText(str(message))
        self._refresh_activity()

    def _import_cancelled(self):
        self.import_status.setText("Dataset import cancelled.")
        self._refresh_activity()

    def _tick(self):
        elapsed = int(time.monotonic() - self._started_at) if self._started_at is not None else 0
        minutes, seconds = divmod(elapsed, 60)
        self.elapsed_label.setText(f"Elapsed {minutes}:{seconds:02d}")

    def _open_local(self, value):
        if not value or not Path(value).expanduser().exists():
            self.validation_label.setText("The local file or folder is not available yet.")
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(value).expanduser().resolve()))):
            self.validation_label.setText(f"Could not open: {value}")

    def _update_source_picker(self):
        source_type = self.source_type.currentData()
        if source_type == "osz":
            self.source_path_widget.findChild(QLineEdit).setPlaceholderText("Choose one .osz file or a folder containing .osz files")
            self.source_hint.setText("Archives are validated and extracted into a temporary folder before MMRS conversion.")
        elif source_type == "lazer":
            self.source_path_widget.findChild(QLineEdit).setPlaceholderText("Select the osu!lazer storage root")
            self.source_hint.setText("The importer reads the lazer database and hash store without modifying them. If this storage version is unsupported, export beatmaps to .osz or a map folder.")
        elif source_type == "stable":
            self.source_path_widget.findChild(QLineEdit).setPlaceholderText("Select osu!Stable installation or Songs folder")
            self.source_hint.setText("Scans ordinary .osu map files recursively under Songs; audio stays associated with each mapset.")
        else:
            self.source_path_widget.findChild(QLineEdit).setPlaceholderText("Select a mapset folder or folder tree")
            self.source_hint.setText("Prepared folders should contain .osu files and the matching audio referenced by AudioFilename.")

    def _update_backend_fields(self):
        backend = self.backend.currentData()
        local = backend == "local_python"
        self.runtime_form.setRowVisible(self.python_widget, local)
        self.runtime_form.setRowVisible(self.docker_context, not local)
        self.runtime_form.setRowVisible(self.container_name, backend in {"docker_container", "docker_remote"})
        self.runtime_form.setRowVisible(self.container_project, not local)
        self.runtime_form.setRowVisible(self.target_dataset_path, not local)
        self.runtime_form.setRowVisible(self.target_run_output, not local)
        self.runtime_hint.setText({
            "local_python": "The selected interpreter must have the repository's training dependencies and GPU-enabled PyTorch if using CUDA.",
            "docker_compose": "Uses Docker Compose with the local Docker Engine (Docker Desktop is supported through the standard CLI). The run process will not stop the shared container on cancellation.",
            "docker_container": "Uses the selected existing container. Enter its project root and dataset path; the container must already have the repository and training dependencies. Checkpoints stay at the container output path and logs are saved locally.",
            "docker_remote": "Uses the selected Docker context and existing container. Enter paths that exist on that target; files are not uploaded automatically. Logs are saved locally. A lost connection leaves run status unknown, with recovery commands in the log.",
        }.get(backend, ""))

    def _load_selected_preset(self):
        name = self.preset.currentData()
        if not name:
            return
        try:
            self.config_editor.blockSignals(True)
            self.config_editor.setPlainText(load_training_preset(name))
            self.config_editor.blockSignals(False)
            self._sync_controls_from_yaml()
        except (OSError, ValueError) as exc:
            self.validation_label.setText(str(exc))

    def _sync_controls_from_yaml(self):
        try:
            cfg = parse_training_yaml(self.config_editor.toPlainText())
        except ValueError:
            return
        if any(not isinstance(cfg.get(key) or {}, dict) for key in ("optim", "lora", "data", "checkpoint", "dataloader", "logging")):
            return
        self._set_text(self.pretrained_path, cfg.get("pretrained_path"))
        self._set_text(self.checkpoint_path, cfg.get("checkpoint_path"))
        self._set_text(self.save_every, (cfg.get("checkpoint") or {}).get("every_steps"))
        self._set_text(self.num_workers, (cfg.get("dataloader") or {}).get("num_workers"))
        for key, edit in self.split_fields.items():
            self._set_text(edit, (cfg.get("data") or {}).get(key))
        self._select_data(self.mixed_precision, cfg.get("mixed_precision") or "")
        if hasattr(self, "wandb_mode"):
            mode = (cfg.get("logging") or {}).get("mode")
            if isinstance(mode, str) and mode in {"offline", "online", "disabled"}:
                blocked = self.wandb_mode.blockSignals(True)
                self._select_data(self.wandb_mode, mode)
                self.wandb_mode.blockSignals(blocked)
        self._set_text(self.total_steps, (cfg.get("optim") or {}).get("total_steps"))
        self._set_text(self.batch_size, (cfg.get("optim") or {}).get("batch_size"))
        self._set_text(self.grad_acc, (cfg.get("optim") or {}).get("grad_acc"))
        self._set_text(self.learning_rate, (cfg.get("optim") or {}).get("base_lr"))
        lora = cfg.get("lora") or {}
        self._set_text(self.lora_rank, lora.get("r"))
        self._set_text(self.lora_alpha, lora.get("lora_alpha"))
        self._set_text(self.lora_dropout, lora.get("lora_dropout"))
        precision = cfg.get("precision")
        index = self.precision.findData(precision or "")
        if index >= 0:
            self._select_data(self.precision, precision or "")
        self._update_microbatch()

    @staticmethod
    def _set_text(widget, value):
        widget.blockSignals(True)
        widget.setText("" if value is None else str(value))
        widget.blockSignals(False)

    def _update_microbatch(self, *_):
        try:
            batch = int(self.batch_size.text())
            accumulation = int(self.grad_acc.text())
            if batch <= 0 or accumulation <= 0 or batch % accumulation:
                raise ValueError
            self.microbatch_hint.setText(f"{batch // accumulation} samples per loader batch (batch_size ÷ grad_acc)")
        except ValueError:
            self.microbatch_hint.setText("Enter positive integers with batch size divisible by gradient accumulation.")

    def _controls_changed(self, *_):
        try:
            self._write_controls_to_yaml()
        except (ValueError, TypeError) as exc:
            self.validation_label.setText(str(exc))

    def _write_controls_to_yaml(self):
        cfg = parse_training_yaml(self.config_editor.toPlainText())
        for key in ("optim", "lora", "logging", "checkpoint", "dataloader", "data"):
            if cfg.get(key) is None:
                cfg[key] = {}
            elif not isinstance(cfg[key], dict):
                raise ValueError(f"{key} must be a YAML mapping")
        optim = cfg["optim"]
        lora = cfg["lora"]
        self._assign_number(optim, "total_steps", self.total_steps.text(), int)
        self._assign_number(optim, "batch_size", self.batch_size.text(), int)
        self._assign_number(optim, "grad_acc", self.grad_acc.text(), int)
        self._assign_number(optim, "base_lr", self.learning_rate.text(), float)
        self._assign_number(lora, "r", self.lora_rank.text(), int)
        self._assign_number(lora, "lora_alpha", self.lora_alpha.text(), float)
        self._assign_number(lora, "lora_dropout", self.lora_dropout.text(), float)
        if self.pretrained_path.text().strip():
            cfg["pretrained_path"] = self.pretrained_path.text().strip()
        else:
            cfg.pop("pretrained_path", None)
        if self.checkpoint_path.text().strip():
            cfg["checkpoint_path"] = self.checkpoint_path.text().strip()
        else:
            cfg.pop("checkpoint_path", None)
        for key, edit in self.split_fields.items():
            self._assign_number(cfg["data"], key, edit.text(), int)
        self._assign_number(cfg["checkpoint"], "every_steps", self.save_every.text(), int)
        self._assign_number(cfg["dataloader"], "num_workers", self.num_workers.text(), int)
        precision = self.precision.currentData()
        if precision:
            cfg["precision"] = precision
        else:
            cfg.pop("precision", None)
        mixed_precision = self.mixed_precision.currentData()
        if mixed_precision:
            cfg["mixed_precision"] = mixed_precision
        else:
            cfg.pop("mixed_precision", None)
        logging = cfg.setdefault("logging", {})
        logging["mode"] = self.wandb_mode.currentData()
        self.config_editor.blockSignals(True)
        self.config_editor.setPlainText(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        self.config_editor.blockSignals(False)
        return cfg

    @staticmethod
    def _assign_number(mapping, key, value, kind):
        if not value.strip():
            mapping.pop(key, None)
            return
        try:
            mapping[key] = kind(value)
        except (ValueError, TypeError):
            raise ValueError(f"{key} must be a valid {kind.__name__}") from None

    def _load_yaml(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load training YAML", str(Path.home()), "YAML (*.yaml *.yml)")
        if path:
            try:
                text = Path(path).read_text(encoding="utf-8")
                parse_training_yaml(text)
                self.config_editor.setPlainText(text)
            except (OSError, UnicodeError, ValueError) as exc:
                self.validation_label.setText(f"Could not load training YAML: {exc}")

    def _save_yaml(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save training YAML", str(Path.home() / "training.yaml"), "YAML (*.yaml)")
        if path:
            try:
                self._write_controls_to_yaml()
                Path(path).write_text(self.config_editor.toPlainText(), encoding="utf-8")
            except (OSError, ValueError, TypeError) as exc:
                self.validation_label.setText(f"Could not save training YAML: {exc}")

    def _request_import(self):
        request = {
            "source_type": self.source_type.currentData(),
            "source_path": self.source_path.text().strip(),
            "dataset_path": self.dataset_path.text().strip(),
            "status": self.dataset_status.currentData(),
            "mapper_id": self.mapper_id.text().strip(),
            "year": self.dataset_year.text().strip(),
        }
        if not request["source_path"]:
            self.validation_label.setText("Choose a dataset source first.")
            return
        if not request["dataset_path"]:
            self.validation_label.setText("Choose an MMRS output folder first.")
            return
        self.import_requested.emit(request)

    def _request_training(self):
        try:
            self._write_controls_to_yaml()
            settings = self.settings()
            validated = validate_training_settings(settings)
            self.validation_label.setText(
                f"Preflight settings valid · effective microbatch {validated['derived']['microbatch'] or 'from preset'}"
            )
            self.train_requested.emit(settings)
        except (OSError, ValueError, TypeError) as exc:
            self.validation_label.setText(str(exc))
            QMessageBox.warning(self, "Training settings need attention", str(exc))

    def settings(self):
        return {
            "backend": self.backend.currentData(),
            "python_path": self.python_path.text().strip(),
            "docker_context": self.docker_context.text().strip(),
            "container_name": self.container_name.text().strip(),
            "container_project": self.container_project.text().strip(),
            "target_dataset_path": self.target_dataset_path.text().strip(),
            "target_run_output": self.target_run_output.text().strip(),
            "dataset_path": self.dataset_path.text().strip(),
            "dataset_output": self.dataset_path.text().strip(),
            "run_output": self.run_output.text().strip(),
            "preset": self.preset.currentData(),
            "config_yaml": self.config_editor.toPlainText(),
            "source_type": self.source_type.currentData(),
            "source_path": self.source_path.text().strip(),
            "status": self.dataset_status.currentData(),
            "mapper_id": self.mapper_id.text().strip(),
            "year": self.dataset_year.text().strip(),
            "wandb_mode": self.wandb_mode.currentData(),
            "run_name": self.run_name.text().strip(),
        }

    def apply_settings(self, data):
        values = load_training_settings(data)
        self._select_data(self.backend, values["backend"])
        self._set_text(self.python_path, values["python_path"] or sys.executable)
        self._set_text(self.docker_context, values["docker_context"])
        self._set_text(self.container_name, values["container_name"])
        self._set_text(self.container_project, values["container_project"])
        self._set_text(self.target_dataset_path, values.get("target_dataset_path", ""))
        self._set_text(self.target_run_output, values.get("target_run_output", ""))
        self._set_text(self.dataset_path, values["dataset_path"] or values["dataset_output"])
        self._set_text(self.run_output, values["run_output"])
        self._set_text(self.run_name, values.get("run_name", "lora-run"))
        self._select_data(self.preset, values["preset"])
        self.config_editor.setPlainText(values.get("config_yaml") or load_training_preset(values["preset"]))
        self._select_data(self.source_type, values["source_type"])
        self._set_text(self.source_path, values["source_path"])
        self._select_data(self.dataset_status, values["status"])
        self._set_text(self.mapper_id, values["mapper_id"])
        self._set_text(self.dataset_year, values["year"])
        self._select_data(self.wandb_mode, values["wandb_mode"])
        self._update_source_picker()
        self._update_backend_fields()

    @staticmethod
    def _select_data(widget, value):
        index = widget.findData(value)
        if index >= 0:
            blocked = widget.blockSignals(True)
            widget.setCurrentIndex(index)
            widget.blockSignals(blocked)
