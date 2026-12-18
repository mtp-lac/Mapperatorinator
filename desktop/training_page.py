"""Training-only workspace widgets; inference settings stay in desktop.app."""

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
import sys
import time
from pathlib import Path

import yaml
from PyQt6.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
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

from desktop import osu_api
from desktop.core import ROOT
from desktop.training_core import (
    TRAINING_DEFAULTS,
    list_training_presets,
    load_training_preset,
    load_training_settings,
    parse_training_yaml,
    validate_training_settings,
)


def _load_offline_tags_metadata():
    """Return the bundled tags_2026.json dictionary for offline UserTagOverrides, or None."""
    tags_path = ROOT / "datasets" / "tags_2026.json"
    try:
        payload = json.loads(tags_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if isinstance(payload, dict) and isinstance(payload.get("tags"), list) and payload["tags"]:
        return payload
    return None


def _has_curated_tag_overrides(overrides) -> bool:
    if not isinstance(overrides, dict):
        return False
    return any(
        isinstance(patch, dict) and isinstance(patch.get("UserTagOverrides"), (list, tuple))
        for patch in overrides.values()
    )


def _edit_yaml_field(text, path, value):
    """Patch one form field using PyYAML source marks, leaving comments intact."""
    # Aliases share source nodes; editing one could silently change other fields.
    if any(isinstance(token, (yaml.tokens.AnchorToken, yaml.tokens.AliasToken))
           for token in yaml.scan(text)):
        raise ValueError("Edit YAML anchors and aliases directly in the YAML editor.")
    node = yaml.compose(text)
    for depth, name in enumerate(path):
        if not isinstance(node, yaml.MappingNode):
            raise ValueError(f"{'.'.join(path[:depth])} must be a YAML mapping")
        matches = [(key, child) for key, child in node.value if key.value == name]
        if len(matches) > 1 or any(key.tag == "tag:yaml.org,2002:merge" for key, _ in node.value):
            raise ValueError("Edit duplicate or merged YAML keys directly in the YAML editor.")
        if not matches:
            if value is None:
                return text
            added = value
            for key in reversed(path[depth + 1:]):
                added = {key: added}
            if node.flow_style:
                entry = yaml.safe_dump({name: added}, default_flow_style=True, allow_unicode=True, width=10**9).strip()
                offset = node.end_mark.index - 1
                separator = ", " if node.value and not text[:offset].rstrip().endswith(",") else ""
                return text[:offset] + separator + entry[1:-1] + text[offset:]
            entry = yaml.safe_dump({name: added}, sort_keys=False, allow_unicode=True, width=10**9)
            indent = node.value[0][0].start_mark.column if node.value else node.start_mark.column
            entry = "".join(" " * indent + line if line.strip() else line for line in entry.splitlines(True))
            offset = node.end_mark.index - node.end_mark.column
            # If the mark follows a final scalar, insert after its line. If
            # it points at an indented sibling, insert before that whole line.
            if text[offset:node.end_mark.index].strip():
                offset = node.end_mark.index
            prefix = "\n" if offset and text[offset - 1] != "\n" else ""
            return text[:offset] + prefix + entry + text[offset:]
        key, child = matches[0]
        if depth < len(path) - 1:
            if isinstance(child, yaml.ScalarNode) and child.tag == "tag:yaml.org,2002:null":
                if value is None:
                    return text
                added = value
                for part in reversed(path[depth + 1:]):
                    added = {part: added}
                rendered = yaml.safe_dump(added, default_flow_style=True, allow_unicode=True, width=10**9).strip()
                if text[child.start_mark.index - 1:child.start_mark.index] == ":":
                    rendered = " " + rendered
                return text[:child.start_mark.index] + rendered + text[child.end_mark.index:]
            node = child
            continue
        if not isinstance(child, yaml.ScalarNode) or child.style in {"|", ">"}:
            raise ValueError(f"Edit {'.'.join(path)} directly in the YAML editor.")
        if value is None:
            if node.flow_style:
                index = next(i for i, pair in enumerate(node.value) if pair[0] is key)
                lower, upper = child.end_mark.index, node.end_mark.index
                if index + 1 < len(node.value):
                    upper = node.value[index + 1][0].start_mark.index
                elif index:
                    lower, upper = node.value[index - 1][1].end_mark.index, key.start_mark.index
                comma = next((token.start_mark.index for token in yaml.scan(text)
                              if isinstance(token, yaml.tokens.FlowEntryToken)
                              and lower <= token.start_mark.index < upper), None)
                spans = [(key.start_mark.index, child.end_mark.index)]
                if comma is not None:
                    spans.append((comma, comma + 1))
                # Remove only the separator and entry, retaining comments.
                for start, end in sorted(spans, reverse=True):
                    text = text[:start] + text[end:]
                return text
            # An emptied block mapping needs {} to keep inheriting preset keys.
            replacement = "{}" if len(node.value) == 1 else ""
            return text[:key.start_mark.index] + replacement + text[child.end_mark.index:]
        rendered = yaml.safe_dump(value, default_flow_style=True, allow_unicode=True, width=10**9).strip()
        if rendered.endswith("\n..."):
            rendered = rendered[:-4]
        if child.start_mark.index and text[child.start_mark.index - 1] == ":":
            rendered = " " + rendered
        return text[:child.start_mark.index] + rendered + text[child.end_mark.index:]
    return text


class TrainingPage(QWidget):
    train_requested = pyqtSignal(dict)
    import_requested = pyqtSignal(dict)
    activity_changed = pyqtSignal()
    connection_tested = pyqtSignal(bool)

    def __init__(self, parent=None, *, credential_store=None, client_factory=None,
                 browser_opener=None):
        super().__init__(parent)
        from desktop.training_jobs import DatasetImportJob, TrainingJob

        self.job = TrainingJob(self)
        self.import_job = DatasetImportJob(self)
        self._inference_busy = False
        self._stop_pending = False
        self._shutting_down = False
        self._latest_progress = {}
        self._started_at = None
        self._picker_result = None
        self._picker_selection_state = None
        self._picker_dialog = None
        self._credential_store = credential_store
        self._client_factory = client_factory
        self._browser_opener = browser_opener
        self._api_thread = None
        self._api_action = None
        self._signed_in = False
        self._tag_names = {}
        from desktop.training_library import CatalogCache
        self._catalog_cache = CatalogCache()
        self._build_ui()
        self._restore_redirect_uri()
        self.apply_settings(TRAINING_DEFAULTS)
        self._refresh_account_status()
        self._refresh_activity()
        self.job.output.connect(self.log_view.appendPlainText)
        self.job.stage.connect(self.stage_label.setText)
        self.job.progress.connect(self._training_progress)
        self.job.finished.connect(self._training_finished)
        self.job.stop_request_failed.connect(self._stop_request_failed)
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
        self._shutting_down = True
        if self._api_thread is not None:
            self._api_thread.cancel_event.set()
            self._api_thread = None
        self._api_action = None
        dialog = self._picker_dialog
        if dialog is not None:
            dialog.shutdown()
        self.import_job.shutdown()
        self.job.shutdown()

    def recover(self, run_output=None):
        """Resume monitoring an unresolved container run after a desktop restart."""
        output_root = run_output or self.run_output.text().strip()
        self._latest_progress = {}
        if not self.job.recover(output_root):
            return False
        self._stop_pending = False
        self._started_at = time.monotonic()
        self.elapsed_label.setText("Elapsed 0:00")
        self.metrics_label.setText("Reconnected; checking training status…")
        self.checkpoint_label.clear()
        self.progress_bar.setRange(0, 0)
        self.tabs.setCurrentIndex(self.monitor_index)
        self.target_label.setText(
            f"Local records: {self.job.run_dir}\nTraining output: {self.job.target_run_dir}"
        )
        self.open_run_button.setEnabled(bool(self.job.run_dir))
        self.open_log_button.setEnabled(bool(self.job.log_path))
        self._training_progress(self._latest_progress)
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

        selection_row = QHBoxLayout()
        self.choose_maps_button = QPushButton("Choose maps / collections…")
        self.choose_maps_button.setToolTip(
            "Scan the selected library, then pick individual difficulties, collections, "
            "and community tag overrides for the import.")
        self.choose_maps_button.clicked.connect(self._open_dataset_picker)
        selection_row.addWidget(self.choose_maps_button)
        self.clear_picker_button = QPushButton("Use whole source")
        self.clear_picker_button.setToolTip("Forget the picked selection and import every map under the source again.")
        self.clear_picker_button.clicked.connect(self._clear_picker_selection)
        selection_row.addWidget(self.clear_picker_button)
        selection_row.addStretch(1)
        source_form.addRow("Map selection", selection_row)
        self.picker_status = QLabel("Whole-source import: every difficulty found under the source is imported.")
        self.picker_status.setObjectName("hint")
        self.picker_status.setWordWrap(True)
        source_form.addRow("", self.picker_status)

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
        self.apply_metadata_to_all_statuses = QCheckBox("Apply metadata overrides to all statuses")
        self.apply_metadata_to_all_statuses.setToolTip(
            "By default, manual overrides apply to Pending, Graveyard, and Work in Progress maps. "
            "Enable this to include every status in the current selection."
        )
        metadata.addRow("Manual override scope", self.apply_metadata_to_all_statuses)
        import_controls = QHBoxLayout()
        self.import_button = QPushButton("Build / append MMRS dataset")
        self.import_button.clicked.connect(self._request_import)
        import_controls.addWidget(self.import_button)
        self.open_dataset_button = QPushButton("Open dataset folder")
        self.open_dataset_button.clicked.connect(lambda: self._open_local(self.dataset_path.text().strip()))
        import_controls.addWidget(self.open_dataset_button)
        import_controls.addStretch(1)
        layout.addLayout(import_controls)

        api_card = QFrame()
        api_card.setObjectName("pickerCard")
        api_card_layout = QVBoxLayout(api_card)
        api_card_layout.setContentsMargins(16, 14, 16, 14)
        api_card_layout.setSpacing(8)
        api_heading = QLabel("osu! API — community tags and statuses (optional OAuth)")
        api_heading.setObjectName("creditHeading")
        api_card_layout.addWidget(api_heading)
        api_form = self._form(api_card_layout)
        self.client_id_edit = QLineEdit()
        self.client_id_edit.setPlaceholderText("Numeric OAuth client id")
        self.client_id_edit.setAccessibleName("osu! API client ID")
        api_form.addRow("Client ID", self.client_id_edit)
        self.client_secret_edit = QLineEdit()
        self.client_secret_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.client_secret_edit.setClearButtonEnabled(True)
        self.client_secret_edit.setPlaceholderText("OAuth client secret (stored in the OS keyring, never logged)")
        self.client_secret_edit.setAccessibleName("osu! API client secret")
        api_form.addRow("Client secret", self.client_secret_edit)
        self.redirect_uri_edit = QLineEdit(osu_api.DEFAULT_REDIRECT_URI)
        self.redirect_uri_edit.setAccessibleName("osu! OAuth redirect URI")
        self.redirect_uri_edit.setToolTip(
            "Must exactly match the Application Callback URL registered for your osu! OAuth application. "
            "The desktop app listens on this loopback address only while browser sign-in is in progress.")
        redirect_row = QHBoxLayout()
        redirect_row.addWidget(self.redirect_uri_edit, 1)
        self.copy_redirect_button = QPushButton("Copy")
        self.copy_redirect_button.setToolTip(
            "Copy the Redirect URI to use as the Application Callback URL in your osu! OAuth application.")
        self.copy_redirect_button.clicked.connect(self._copy_redirect_uri)
        redirect_row.addWidget(self.copy_redirect_button)
        api_form.addRow("Redirect URI", redirect_row)
        self.redirect_hint = QLabel(
            "In your osu! OAuth application settings, Application Callback URL must exactly match this "
            "Redirect URI (including the path). osu! shows invalid_client at sign-in when it does not "
            "match, or when the Client ID/secret is wrong or the application was revoked.")
        self.redirect_hint.setObjectName("hint")
        self.redirect_hint.setWordWrap(True)
        api_form.addRow("", self.redirect_hint)
        login_buttons = QHBoxLayout()
        self.login_button = QPushButton("Sign in with osu!")
        self.login_button.setToolTip(
            "Open osu.ppy.sh in your browser to authorize this application with your osu! account.")
        self.login_button.clicked.connect(self._sign_in_clicked)
        login_buttons.addWidget(self.login_button)
        self.cancel_login_button = QPushButton("Cancel sign-in")
        self.cancel_login_button.clicked.connect(self._cancel_sign_in_clicked)
        self.cancel_login_button.hide()
        login_buttons.addWidget(self.cancel_login_button)
        self.logout_button = QPushButton("Sign out")
        self.logout_button.clicked.connect(self._sign_out_clicked)
        login_buttons.addWidget(self.logout_button)
        self.open_oauth_settings_button = QPushButton("Open osu! OAuth settings")
        self.open_oauth_settings_button.setToolTip(
            "Open your osu! account settings in the browser to create or edit the OAuth application "
            "and its Application Callback URL.")
        self.open_oauth_settings_button.clicked.connect(self._open_oauth_settings)
        login_buttons.addWidget(self.open_oauth_settings_button)
        login_buttons.addStretch(1)
        api_form.addRow("osu! account", login_buttons)
        self.account_status = QLabel("Not signed in.")
        self.account_status.setObjectName("hint")
        self.account_status.setWordWrap(True)
        api_form.addRow("", self.account_status)
        api_buttons = QHBoxLayout()
        self.connect_button = QPushButton("Save && test connection")
        self.connect_button.clicked.connect(self._connect_clicked)
        api_buttons.addWidget(self.connect_button)
        self.forget_button = QPushButton("Forget credentials")
        self.forget_button.clicked.connect(self._forget_clicked)
        api_buttons.addWidget(self.forget_button)
        api_buttons.addStretch(1)
        api_form.addRow("", api_buttons)
        self.api_status = QLabel(
            "Client credentials and osu! sign-in tokens are stored in your operating system's secure keyring; "
            "they are never written to settings files, labels, or logs. "
            "Browser sign-in opens osu! in your default browser and requests public + identify access; "
            "the Redirect URI must match your OAuth application's callback URL. "
            "Community tags and statuses fetched in the map picker are synchronized when you build or append. "
            "Community tags are saved to <dataset>/tags.json."
        )
        self.api_status.setObjectName("hint")
        self.api_status.setWordWrap(True)
        api_form.addRow("", self.api_status)
        layout.addWidget(api_card)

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
        busy = bool(busy)
        if busy == self._inference_busy:
            return
        self._inference_busy = busy
        self._refresh_activity()

    def _refresh_activity(self):
        training = self.job.running
        importing = self.import_job.running
        api_busy = self._api_thread is not None
        busy = training or importing or self._inference_busy
        self.start_button.setEnabled(not busy)
        self.import_button.setEnabled(not busy)
        self.cancel_import_button.setVisible(importing)
        self.stop_button.setEnabled(training and not self._stop_pending)
        self.force_button.setEnabled(training)
        self.tabs.widget(0).setEnabled(not busy)
        self.tabs.widget(1).setEnabled(not training)
        self.tabs.widget(2).setEnabled(not training)
        self._refresh_choose_maps_button()
        self.connect_button.setEnabled(not self._shutting_down and not api_busy)
        self.forget_button.setEnabled(not self._shutting_down and not api_busy)
        login_busy = api_busy and self._api_action == "login"
        self.login_button.setEnabled(not self._shutting_down and not api_busy)
        self.cancel_login_button.setVisible(login_busy)
        self.cancel_login_button.setEnabled(login_busy and not self._shutting_down)
        self.logout_button.setEnabled(not self._shutting_down and not api_busy and self._signed_in)
        self.activity_changed.emit()

    def _refresh_choose_maps_button(self):
        busy = self.job.running or self.import_job.running or self._inference_busy
        is_osz = self.source_type.currentData() == "osz"
        self.choose_maps_button.setEnabled(not busy and not is_osz)

    def start_training(self, settings):
        if self.running or self._inference_busy:
            self.validation_label.setText("Wait for the active job to finish before starting training.")
            return
        self._stop_pending = False
        self._latest_progress = {}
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
        self._latest_progress = dict(event)
        if event.get("started_at"):
            try:
                started = datetime.fromisoformat(str(event["started_at"]).replace("Z", "+00:00"))
                if started.tzinfo is None:
                    started = started.replace(tzinfo=timezone.utc)
                elapsed = max(0, (datetime.now(timezone.utc) - started).total_seconds())
                self._started_at = time.monotonic() - elapsed
                self._tick()
            except (ValueError, TypeError, OverflowError):
                pass
        step, total = event.get("step"), event.get("total_steps")
        text = ""
        if isinstance(step, (int, float)):
            text = f"Step {int(step)}"
            if isinstance(total, (int, float)) and total > 0:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(max(0, min(100, int(100 * step / total))))
                text += f" / {int(total)}"
            if event.get("epoch") is not None:
                text += f" · Epoch {event['epoch']}"
        metrics = dict(event["metrics"]) if isinstance(event.get("metrics"), dict) else {}
        if event.get("loss") is not None:
            metrics.setdefault("train/loss", event["loss"])
        values = [f"{key}: {value:.6g}" if isinstance(value, (int, float)) else f"{key}: {value}"
                  for key, value in metrics.items() if key != "step"]
        if values:
            text += ("\n" if text else "") + " · ".join(values)
        if text:
            self.metrics_label.setText(text)
        checkpoint = event.get("lora_path") or event.get("checkpoint_path")
        if checkpoint:
            self.checkpoint_label.setText(f"Saved checkpoint / adapter: {checkpoint}")
        if event.get("event") == "started":
            self.target_label.setText(
                f"Local records: {self.job.run_dir}\nTraining output: {event.get('run_dir', self.job.target_run_dir)}"
            )

    def _training_finished(self, status, message):
        self._stop_pending = False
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
        self._stop_pending = True
        self.stop_button.setEnabled(False)
        self.job.cancel()

    def _stop_request_failed(self, message):
        self._stop_pending = False
        self.validation_label.setText(message)
        self.log_view.appendPlainText(message)
        self._refresh_activity()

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
        if self.running or self._inference_busy:
            self.validation_label.setText("Wait for the active job to finish before importing a dataset.")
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
            self.source_hint.setText("Archives are validated and extracted into a temporary folder before MMRS conversion. Map picking is unavailable for .osz archives.")
        elif source_type == "lazer":
            self.source_path_widget.findChild(QLineEdit).setPlaceholderText("Select the osu!lazer storage root")
            self.source_hint.setText("Close osu!lazer before scanning or importing; the importer snapshots client.realm read-only without modifying lazer files. Alternatively, export beatmaps via File > Export as .osz.")
        elif source_type == "stable":
            self.source_path_widget.findChild(QLineEdit).setPlaceholderText("Select osu!Stable installation or Songs folder")
            self.source_hint.setText("Scans ordinary .osu map files recursively under Songs; audio stays associated with each mapset.")
        else:
            self.source_path_widget.findChild(QLineEdit).setPlaceholderText("Select a mapset folder or folder tree")
            self.source_hint.setText("Prepared folders should contain .osu files and the matching audio referenced by AudioFilename.")
        self._refresh_choose_maps_button()

    @staticmethod
    def _normalized_source_key(source_type, source_path):
        raw = str(source_path or "").strip()
        try:
            normalized = str(Path(os.path.expandvars(raw)).expanduser().resolve()) if raw else ""
        except (OSError, RuntimeError, ValueError):
            normalized = raw
        return (str(source_type or ""), normalized)

    def _matching_picker_selection(self, source_type, source_path):
        state = self._picker_selection_state
        if not isinstance(state, dict):
            return None
        if self._normalized_source_key(state.get("source_type"), state.get("source_path")) != self._normalized_source_key(source_type, source_path):
            return None
        return dict(state, source_type=source_type, source_path=source_path)

    def _default_client_factory(self):
        return osu_api.OsuApiClient(credential_store=self._credential_store)

    def _connect_clicked(self):
        if self._api_thread is not None or self._shutting_down:
            return
        client_id = self.client_id_edit.text().strip()
        secret = self.client_secret_edit.text()
        if not client_id.isdigit() or int(client_id) <= 0:
            self.api_status.setText("Enter the numeric osu! OAuth client ID from your account's OAuth settings.")
            return
        if not secret.strip():
            self.api_status.setText("Enter the osu! OAuth client secret; it is stored only in the OS keyring.")
            return
        from desktop.dataset_picker import WorkerThread, run_off_thread

        store = self._credential_store
        factory = self._client_factory or self._default_client_factory
        try:
            redirect_uri = osu_api.validate_redirect_uri(
                self.redirect_uri_edit.text().strip() or osu_api.DEFAULT_REDIRECT_URI)
        except ValueError:
            redirect_uri = None

        def operation(_cancel):
            osu_api.store_credentials(client_id, secret, store=store)
            if redirect_uri:
                osu_api.store_redirect_uri(redirect_uri, store=store)
            return factory().fetch_tags()

        self._api_thread = WorkerThread(operation)
        self._api_action = "connect"
        self.api_status.setText("Storing credentials in the OS keyring and testing the osu! API connection…")
        self._refresh_activity()
        run_off_thread(self._api_thread, self._on_connect_finished)

    def _on_connect_finished(self):
        thread = self._api_thread
        if thread is None:
            return
        self._api_thread = None
        self._api_action = None
        if not self._shutting_down:
            if thread.was_cancelled:
                self.api_status.setText("Connection test cancelled.")
                self.connection_tested.emit(False)
            elif thread.error is not None:
                self.api_status.setText(f"osu! API connection failed: {thread.error}")
                self.connection_tested.emit(False)
            else:
                try:
                    self._tag_names = osu_api.tag_dictionary_from_tags(thread.result or {})
                except osu_api.OsuApiError as exc:
                    self.api_status.setText(f"osu! API connection failed: {exc}")
                    self.connection_tested.emit(False)
                else:
                    self.client_secret_edit.clear()
                    self.api_status.setText(
                        f"Connected — {len(self._tag_names)} community tags available; "
                        "credentials stored in the OS keyring.")
                    self.connection_tested.emit(True)
        self._refresh_activity()

    def _refresh_account_status(self):
        self._signed_in = False
        try:
            session = osu_api.load_user_session(store=self._credential_store)
        except osu_api.OsuApiError as exc:
            self.account_status.setText(f"osu! sign-in status unavailable: {exc}")
            return
        if session is None:
            self.account_status.setText(
                "Not signed in. Sign in with osu! to authorize this app through your browser; "
                "app-only credentials remain usable for public data.")
            return
        self._signed_in = True
        user = session.get("user") if isinstance(session, dict) else None
        username = user.get("username") if isinstance(user, dict) else None
        user_id = user.get("id") if isinstance(user, dict) else None
        if isinstance(username, str) and username:
            suffix = f" (user #{user_id})" if user_id is not None else ""
            self.account_status.setText(f"Signed in as {username}{suffix}.")
        else:
            self.account_status.setText("Signed in with osu!.")

    def _restore_redirect_uri(self):
        try:
            stored = osu_api.load_redirect_uri(store=self._credential_store)
        except osu_api.OsuApiError:
            stored = None
        if stored:
            self.redirect_uri_edit.setText(stored)

    def _copy_redirect_uri(self):
        text = self.redirect_uri_edit.text().strip() or osu_api.DEFAULT_REDIRECT_URI
        QApplication.clipboard().setText(text)
        self.api_status.setText(
            "Redirect URI copied to the clipboard. Use it as the Application Callback URL "
            "in your osu! OAuth application.")

    def _open_oauth_settings(self):
        if not QDesktopServices.openUrl(QUrl("https://osu.ppy.sh/home/account/edit#new-oauth-application")):
            self.api_status.setText("Could not open your web browser for the osu! OAuth settings page.")

    def _sign_in_clicked(self):
        if self._api_thread is not None or self._shutting_down:
            return
        client_id = self.client_id_edit.text().strip()
        secret = self.client_secret_edit.text()
        stored = None
        if (not client_id and not secret.strip()) or (client_id and not secret.strip()):
            try:
                stored = osu_api.load_credentials(store=self._credential_store)
            except osu_api.OsuApiError as exc:
                self.api_status.setText(f"Could not read stored osu! API credentials: {exc}")
                return
        if not client_id and not secret.strip():
            if stored:
                client_id, secret = stored["client_id"], stored["client_secret"]
        elif client_id and not secret.strip() and stored and stored.get("client_id") == client_id:
            secret = stored["client_secret"]
        if not client_id.isdigit() or int(client_id) <= 0:
            self.api_status.setText(
                "Enter the numeric osu! OAuth client ID from your account's OAuth settings.")
            return
        if not secret.strip():
            self.api_status.setText(
                "Enter the osu! OAuth client secret; it is stored only in the OS keyring.")
            return
        redirect_uri = self.redirect_uri_edit.text().strip() or osu_api.DEFAULT_REDIRECT_URI
        try:
            redirect_uri = osu_api.validate_redirect_uri(redirect_uri)
        except ValueError as exc:
            self.api_status.setText(f"Invalid osu! OAuth redirect URI: {exc}")
            return
        from desktop.dataset_picker import OperationCancelled, WorkerThread, run_off_thread

        store = self._credential_store
        factory = self._client_factory or self._default_client_factory
        opener = self._browser_opener
        thread_state = {}

        def operation(cancel):
            osu_api.store_credentials(client_id, secret, store=store)
            osu_api.store_redirect_uri(redirect_uri, store=store)
            client = factory()
            kwargs = {"redirect_uri": redirect_uri, "cancel_event": thread_state["cancel_event"]}
            if opener is not None:
                kwargs["open_browser"] = opener
            try:
                profile = client.login_with_browser(**kwargs)
            except osu_api.OsuAuthError:
                if cancel():
                    raise OperationCancelled() from None
                raise
            result = {"profile": profile, "tags": None, "tags_error": None}
            try:
                result["tags"] = client.fetch_tags()
            except osu_api.OsuApiError as exc:
                result["tags_error"] = str(exc)
            return result

        self._api_thread = WorkerThread(operation)
        thread_state["cancel_event"] = self._api_thread.cancel_event
        self._api_action = "login"
        self.api_status.setText(
            "Waiting for you to sign in at osu.ppy.sh in your browser… "
            "If osu! shows invalid_client, the OAuth application's Application Callback URL must "
            "exactly match the Redirect URI above (use Copy / Open osu! OAuth settings). "
            "Complete the login there, then return to this window. "
            "Use Cancel sign-in to stop waiting.")
        self._refresh_activity()
        run_off_thread(self._api_thread, self._on_sign_in_finished)

    def _cancel_sign_in_clicked(self):
        if self._api_thread is None or self._api_action != "login":
            return
        self._api_thread.cancel_event.set()
        self.api_status.setText("Cancelling osu! sign-in…")

    def _on_sign_in_finished(self):
        thread = self._api_thread
        if thread is None:
            return
        self._api_thread = None
        self._api_action = None
        if not self._shutting_down:
            if thread.was_cancelled:
                self.api_status.setText("osu! sign-in cancelled.")
                self.connection_tested.emit(False)
            elif thread.error is not None:
                self.api_status.setText(f"osu! sign-in failed: {thread.error}")
                self.connection_tested.emit(False)
            else:
                result = thread.result if isinstance(thread.result, dict) else {}
                profile = result.get("profile") if isinstance(result.get("profile"), dict) else {}
                tags = result.get("tags")
                if isinstance(tags, dict):
                    try:
                        self._tag_names = osu_api.tag_dictionary_from_tags(tags)
                    except osu_api.OsuApiError:
                        pass
                self.client_secret_edit.clear()
                self._refresh_account_status()
                username = profile.get("username")
                who = username if isinstance(username, str) and username else "your osu! account"
                if result.get("tags_error"):
                    self.api_status.setText(
                        f"Signed in as {who}. Community tags could not be fetched yet: "
                        f"{result['tags_error']}")
                else:
                    self.api_status.setText(
                        f"Signed in as {who}. User tokens are stored in the OS keyring; "
                        "osu! API requests now use your osu! login.")
                self.connection_tested.emit(True)
        self._refresh_activity()

    def _sign_out_clicked(self):
        if self._api_thread is not None:
            self.api_status.setText("Wait for the running API request to finish before signing out.")
            return
        try:
            osu_api.clear_user_session(store=self._credential_store)
        except osu_api.OsuApiError as exc:
            self.api_status.setText(f"Could not sign out: {exc}")
            return
        self._refresh_account_status()
        self.api_status.setText(
            "Signed out. Stored osu! login tokens were removed from the OS keyring; "
            "saved app-only credentials remain available.")
        self._refresh_activity()

    def _forget_clicked(self):
        if self._api_thread is not None:
            self.api_status.setText("Wait for the running API request to finish before forgetting credentials.")
            return
        try:
            osu_api.clear_credentials(store=self._credential_store)
        except osu_api.OsuApiError as exc:
            self.api_status.setText(f"Could not forget credentials: {exc}")
            return
        self.client_id_edit.clear()
        self.client_secret_edit.clear()
        self.redirect_uri_edit.setText(osu_api.DEFAULT_REDIRECT_URI)
        self._tag_names = {}
        self._refresh_account_status()
        self.api_status.setText(
            "Stored osu! API credentials and sign-in tokens were removed from the OS keyring.")
        self._refresh_activity()

    def _open_dataset_picker(self):
        if self.running or self._inference_busy:
            self.validation_label.setText("Wait for the active job to finish before selecting maps.")
            return
        source_type = self.source_type.currentData()
        if source_type not in {"stable", "lazer", "map_folder"}:
            self.validation_label.setText(
                "Map picking is available for osu!Stable, osu!lazer, and prepared map folders."
            )
            return
        source_path = self.source_path.text().strip()
        if not source_path:
            self.validation_label.setText("Choose a source path before selecting maps.")
            return
        dialog = self._picker_dialog
        if dialog is not None:
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()
            return
        from desktop.dataset_picker import DatasetPickerDialog

        dialog = DatasetPickerDialog(
            self,
            initial_source_type=source_type,
            initial_source_path=source_path,
            dataset_output=self.dataset_path.text().strip(),
            initial_selection=self._matching_picker_selection(source_type, source_path),
            initial_tag_names=dict(self._tag_names),
            persist_geometry=True,
            credential_store=self._credential_store,
            client_factory=self._client_factory,
            catalog_cache=self._catalog_cache,
        )
        self._picker_dialog = dialog
        try:
            if dialog.exec() == QDialog.DialogCode.Accepted:
                dialog_tags = getattr(dialog, "_tag_names", None)
                if isinstance(dialog_tags, dict) and dialog_tags:
                    self._tag_names.update(dialog_tags)
                selection_state_fn = getattr(dialog, "selection_state", None)
                if callable(selection_state_fn):
                    state = selection_state_fn()
                    if isinstance(state, dict):
                        self._picker_selection_state = state
                self._apply_picker_result(dialog.picker_result())
        finally:
            dialog.shutdown()
            dialog.deleteLater()
            if self._picker_dialog is dialog:
                self._picker_dialog = None
            self._refresh_activity()

    def _apply_picker_result(self, result):
        """Store a picker selection as import request fields and sync the form."""
        if not isinstance(result, dict):
            return
        count = result.get("map_count") or 0
        if not count:
            return
        self._picker_result = result
        self._select_data(self.source_type, result.get("source_type") or self.source_type.currentData())
        self._set_text(self.source_path, str(result.get("source_path") or ""))
        self._update_source_picker()
        details = (f"Picker: {count} maps in {result.get('mapset_count', 0)} mapsets selected "
                   f"from {result.get('source_path', '')}.")
        tags_metadata = result.get("tags_metadata")
        has_offline_overrides = (
            not isinstance(tags_metadata, dict)
            and _has_curated_tag_overrides(result.get("metadata_overrides"))
        )
        if isinstance(tags_metadata, dict):
            details += f" Community tags prepared for {len(tags_metadata.get('beatmaps') or {})} maps."
        elif has_offline_overrides:
            details += " Offline manual tag overrides prepared."
        self.picker_status.setText(details)
        if isinstance(tags_metadata, dict) or has_offline_overrides:
            self._apply_descriptor_config()

    def _apply_descriptor_config(self):
        """Point Hydra at the user-tag descriptors written by the importer.

        Only called when the picker actually fetched community tags. The tags
        path is an OmegaConf reference so it resolves both for local runs and
        inside containers after the worker sets data.train_dataset_path.
        """
        text = self.config_editor.toPlainText()
        try:
            for path, value in (
                (("data", "descriptor_source"), "user_tags"),
                (("data", "tags_metadata_path"), "${data.train_dataset_path}/tags.json"),
                (("data", "add_descriptors"), True),
            ):
                text = _edit_yaml_field(text, path, value)
        except (ValueError, yaml.YAMLError) as exc:
            self.validation_label.setText(f"Could not apply user_tags descriptor settings: {exc}")
            return
        self.config_editor.setPlainText(text)  # textChanged re-syncs the controls
        self.picker_status.setText(
            self.picker_status.text()
            + " Training YAML now uses data.descriptor_source=user_tags with "
              "${data.train_dataset_path}/tags.json.")

    def _clear_picker_selection(self):
        self._picker_result = None
        self._picker_selection_state = None
        self.picker_status.setText("Whole-source import: every difficulty found under the source is imported.")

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
        previous = getattr(self, "_loaded_preset", None)
        if previous and self.config_editor.toPlainText() != self._preset_yaml:
            answer = QMessageBox.question(
                self, "Discard custom training YAML?",
                "Switching presets replaces your custom YAML, including form edits and comments. Discard these changes?",
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Discard:
                self._select_data(self.preset, previous)
                return
        try:
            text = load_training_preset(name)
        except (OSError, ValueError) as exc:
            if previous:
                self._select_data(self.preset, previous)
            self.validation_label.setText(str(exc))
            return
        self._loaded_preset = name
        self._preset_yaml = text
        blocked = self.config_editor.blockSignals(True)
        self.config_editor.setPlainText(text)
        self.config_editor.blockSignals(blocked)
        self._sync_controls_from_yaml()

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
        self._yaml_control_values = self._control_values()

    @staticmethod
    def _set_text(widget, value):
        blocked = widget.blockSignals(True)
        widget.setText("" if value is None else str(value))
        widget.blockSignals(blocked)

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

    def _control_values(self):
        fields = {
            ("pretrained_path",): self.pretrained_path,
            ("checkpoint_path",): self.checkpoint_path,
            ("optim", "total_steps"): self.total_steps,
            ("optim", "batch_size"): self.batch_size,
            ("optim", "grad_acc"): self.grad_acc,
            ("optim", "base_lr"): self.learning_rate,
            ("lora", "r"): self.lora_rank,
            ("lora", "lora_alpha"): self.lora_alpha,
            ("lora", "lora_dropout"): self.lora_dropout,
            ("checkpoint", "every_steps"): self.save_every,
            ("dataloader", "num_workers"): self.num_workers,
            **{("data", key): edit for key, edit in self.split_fields.items()},
        }
        values = {path: edit.text().strip() for path, edit in fields.items()}
        values[("precision",)] = self.precision.currentData()
        values[("mixed_precision",)] = self.mixed_precision.currentData()
        if hasattr(self, "wandb_mode"):
            values[("logging", "mode")] = self.wandb_mode.currentData()
        return values

    def _write_controls_to_yaml(self):
        text = self.config_editor.toPlainText()
        cfg = parse_training_yaml(text)
        for key in ("optim", "lora", "logging", "checkpoint", "dataloader", "data"):
            if cfg.get(key) is not None and not isinstance(cfg[key], dict):
                raise ValueError(f"{key} must be a YAML mapping")
        values = self._control_values()
        previous = getattr(self, "_yaml_control_values", {})
        expected = deepcopy(cfg)
        float_fields = {"base_lr", "lora_alpha", "lora_dropout"}
        for path, raw in values.items():
            if previous.get(path) == raw:
                continue
            value = raw or None
            if value is not None and len(path) == 2 and path[0] != "logging":
                kind = float if path[-1] in float_fields else int
                try:
                    value = kind(value)
                except (ValueError, TypeError):
                    raise ValueError(f"{'.'.join(path)} must be a valid {kind.__name__}") from None
            mapping = expected
            for key in path[:-1]:
                if mapping.get(key) is None:
                    mapping[key] = {}
                mapping = mapping[key]
            if value is None:
                mapping.pop(path[-1], None)
            else:
                mapping[path[-1]] = value
            try:
                text = _edit_yaml_field(text, path, value)
            except yaml.YAMLError as exc:
                raise ValueError("Could not safely update this YAML layout; edit the field in the YAML editor.") from exc
        if parse_training_yaml(text) != expected:
            raise ValueError("Could not safely update this YAML layout; edit the field in the YAML editor.")
        if text != self.config_editor.toPlainText():
            blocked = self.config_editor.blockSignals(True)
            self.config_editor.setPlainText(text)
            self.config_editor.blockSignals(blocked)
        self._yaml_control_values = values
        return expected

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
        if self.running or self._inference_busy:
            self.validation_label.setText("Wait for the active job to finish before importing a dataset.")
            return
        request = {
            "source_type": self.source_type.currentData(),
            "source_path": self.source_path.text().strip(),
            "dataset_path": self.dataset_path.text().strip(),
            "status": self.dataset_status.currentData(),
            "mapper_id": self.mapper_id.text().strip(),
            "year": self.dataset_year.text().strip(),
            "status_metadata": None,
            "apply_metadata_to_all_statuses": self.apply_metadata_to_all_statuses.isChecked(),
        }
        if not request["source_path"]:
            self.validation_label.setText("Choose a dataset source first.")
            return
        if not request["dataset_path"]:
            self.validation_label.setText("Choose an MMRS output folder first.")
            return
        picker = self._picker_result
        if picker:
            try:
                picked_source = Path(os.path.expandvars(str(picker.get("source_path") or ""))).expanduser().resolve()
                current_source = Path(os.path.expandvars(request["source_path"])).expanduser().resolve()
            except (OSError, RuntimeError, ValueError) as exc:
                self.validation_label.setText(f"Could not resolve the selected source: {exc}")
                return
            if request["source_type"] != picker.get("source_type") or current_source != picked_source:
                self.validation_label.setText(
                    "The source changed after picking maps. Choose maps again or select Use whole source.")
                return
            for key in ("selected_paths", "selected_checksums"):
                selected = picker.get(key)
                if selected is not None:
                    request[key] = [str(value) for value in selected]
            overrides = picker.get("metadata_overrides")
            request["metadata_overrides"] = dict(overrides) if isinstance(overrides, dict) else {}
            status_metadata = picker.get("status_metadata")
            request["status_metadata"] = deepcopy(status_metadata) if isinstance(status_metadata, dict) else None
            if picker.get("tags_metadata"):
                request["tags_metadata"] = picker["tags_metadata"]
            elif _has_curated_tag_overrides(request["metadata_overrides"]):
                existing_tags = Path(os.path.expandvars(request["dataset_path"])).expanduser() / "tags.json"
                if not existing_tags.is_file():
                    offline_tags = _load_offline_tags_metadata()
                    if offline_tags is not None:
                        request["tags_metadata"] = offline_tags
        self.import_requested.emit(request)

    def _request_training(self):
        if self.running or self._inference_busy:
            self.validation_label.setText("Wait for the active job to finish before starting training.")
            return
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
        preset = values["preset"]
        if preset not in list_training_presets():
            preset = TRAINING_DEFAULTS["preset"]
        preset_yaml = load_training_preset(preset)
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
        self._select_data(self.preset, preset)
        self._loaded_preset = preset
        self._preset_yaml = preset_yaml
        self._select_data(self.wandb_mode, values["wandb_mode"])
        self.config_editor.setPlainText(values.get("config_yaml") or self._preset_yaml)
        self._sync_controls_from_yaml()
        self._select_data(self.source_type, values["source_type"])
        self._set_text(self.source_path, values["source_path"])
        self._select_data(self.dataset_status, values["status"])
        self._set_text(self.mapper_id, values["mapper_id"])
        self._set_text(self.dataset_year, values["year"])
        self._update_source_picker()
        self._update_backend_fields()

    @staticmethod
    def _select_data(widget, value):
        index = widget.findData(value)
        if index >= 0:
            blocked = widget.blockSignals(True)
            widget.setCurrentIndex(index)
            widget.blockSignals(blocked)
