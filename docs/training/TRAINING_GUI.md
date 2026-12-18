# Training GUI  ELoRA fine-tuning in Mapperatorinator Desktop

The desktop app's **Training** page takes you from raw osu! maps to a trained LoRA adapter without touching the command line: build an MMRS dataset from local sources, edit the Hydra training configuration in a form or YAML editor, run locally or in Docker, and watch progress live. The trained adapter can then be selected on the Generation page.

Start with the [step-by-step desktop training tutorial](TRAINING_GUI_TUTORIAL.md) to import your maps, run a short training check, and use the resulting adapter. This page provides the detailed interface reference.

For the manual CLI/Docker workflow this page automates, see [DOCKER_TRAINING_SETUP.md](DOCKER_TRAINING_SETUP.md). For the upstream trainer itself, see the [training section of the main README](../../README.md#training).

---

## Contents

- [Requirements](#requirements)
- [Opening the Training page](#opening-the-training-page)
- [Workflow overview](#workflow-overview)
- [Dataset tab](#dataset-tab)
- [Parameters tab](#parameters-tab)
- [Runtime tab](#runtime-tab)
- [Run monitor tab](#run-monitor-tab)
- [What happens when you start training](#what-happens-when-you-start-training)
- [Stopping a run](#stopping-a-run)
- [Recovery after a restart](#recovery-after-a-restart)
- [Run records and files](#run-records-and-files)
- [W&B logging](#wb-logging)
- [Validated configuration reference](#validated-configuration-reference)
- [Using the trained adapter](#using-the-trained-adapter)
- [Architecture](#architecture)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Tests](#tests)

---

## Requirements

- **The desktop app itself:** `requirements-desktop.txt` installed in your Python environment (see [Desktop GUI](../../README.md#desktop-gui)). The window opens without PyTorch, but *training* needs a real training environment.
- **Local Python runtime:** the interpreter you select must have the repository's training dependencies (`torch`, `hydra`, `omegaconf`, `accelerate`, `transformers`, `peft`, `wandb`) and CUDA-enabled PyTorch if you want GPU training. The app probes all of these before starting.
- **Docker runtimes:** Docker Desktop or a Docker Engine CLI on `PATH`. Existing/remote containers must already contain the repository, training dependencies, and your dataset  Efiles are never uploaded automatically.
- **Dataset import:** standard library + pandas and a Parquet engine for folder/`.osz` sources. Stable collections use `slider`; saved osu! API credentials and browser sign-in tokens use `keyring` and the OS credential store. These packages are included in `requirements.txt`. Direct osu!lazer browsing and import use the compiled self-contained `LazerReader` helper (`tools/lazer_reader/dist/win-x64/LazerReader.exe`, built with `tools/lazer_reader/publish.ps1` or overridden via `MAPPERATORINATOR_LAZER_READER_EXE`) against a temporary read-only snapshot of `client.realm` taken only while osu!lazer is closed.

---

## Opening the Training page

```sh
python desktop-ui.py        # or double-click desktop-ui.bat on Windows
```

Select **Training** in the left navigation (fifth entry). The workspace switches to a training layout  E"Train your own LoRA"  Eand the generation console, footer, and model badge are hidden while you are on this page.

The page has four tabs (**Dataset**, **Parameters**, **Runtime**, **Run monitor**) and a bottom action bar with the **Start LoRA training** button, a validation/status hint, and a **Cancel dataset import** button that only appears while an import is running.

All saved form and runtime settings persist across restarts via the OS application-settings storage (`trainingSettings`). The **Apply metadata overrides to all statuses** checkbox is intentionally launch-local: it starts unchecked each time so a broad manual override is never enabled accidentally. On startup the app restores the other settings and then attempts to [reconnect](#recovery-after-a-restart) to an unfinished container run.

---

## Workflow overview

1. **Dataset**  Eimport maps from osu!Stable Songs folders, prepared map folders, or `.osz` archives into a local MMRS dataset (`metadata.parquet` + `data/` mapset folders). Native osu!lazer database import requires closing lazer and installing the compiled `LazerReader` helper. Imports are additive: run it again to append more maps.
2. **Parameters**  Epick a preset from `configs/train/*.yaml`, tweak the common controls or the full Hydra YAML.
3. **Runtime**  Echoose where training executes: local Python, Docker Compose, an existing container, or a remote Docker context.
4. **Start LoRA training**  Ethe environment is probed, a run record is created, and a worker subprocess (local process or `docker exec`) launches the trainer.
5. **Run monitor**  Efollow progress, metrics, and checkpoints; stop safely at any time.
6. **Generation**  Epoint the Generation page's *LoRA adapter folder* at the exported adapter.

Training, dataset import, and generation run one at a time. Starting training while the inference model is resident unloads it first; training and dataset import stay blocked during that handoff. The inference model loads again on the next generation request, rather than immediately after training. During training the Dataset/Parameters/Runtime tabs are locked.

---

## Dataset tab

Builds or extends a flat MMRS dataset  Ethe layout `osuT5`'s `mmrs_dataset` loader expects:

```
datasets/<name>/
├── metadata.parquet    # one row per beatmap; BeatmapSetId and Id are columns
└── data/
    └── <BeatmapSetFolder>/
        ├── <BeatmapFile>
        └── <AudioFile>
```

The parquet is saved flat (`index=False`), without a `(BeatmapSetId, Id)` MultiIndex. Its `BeatmapSetFolder`, `BeatmapFile`, and `AudioFile` columns identify the files under `data/`; filenames do not have to match numeric beatmap IDs.

### Import source

| Source | What it accepts |
|---|---|
| **osu!Stable Songs folder** | Your osu!Stable installation or its `Songs` folder; scanned recursively for mapset folders with `.osu` files. Audio is resolved per mapset via `AudioFilename`. `.osz` files found inside are imported too. |
| **osu!lazer installation** | Close osu!lazer first. The app verifies no writer holds `client.realm` (via OS exclusive-read sharing on Windows / shared `flock` on POSIX), copies `client.realm` to a private temp snapshot without touching lazer files, and reads stored metadata with the compiled `LazerReader` helper (no PowerShell or `.NET` SDK required at runtime). If lazer must stay open, export maps using *File ↁEExport as .osz* and select the archive(s) or `exports` folder explicitly; selecting the lazer storage root does not import its `exports` folder. |
| **Prepared map folder** | Any folder tree containing mapset folders with `.osu` files and the matching audio referenced by `AudioFilename`. |
| **.osz beatmap archive** | A single `.osz` or a folder of them. Archives are validated and extracted into a private staging directory before conversion. |

Conversion reuses the parsing and ID-allocation helpers from `make_mmrs_dataset.py`, so imported datasets keep the exact MMRS schema. Real `BeatmapSetID`/`BeatmapID` values are kept where valid; collisions and missing ids fall back to synthetic ids.

### Map selection, collections, and community tags

Use **Choose maps / collections…** after setting a Stable, osu!lazer, or prepared-folder source path on the **Dataset** tab (`.osz` archives import directly and do not use map picking). The dedicated Song Browser window auto-scans the configured source (reusing the in-memory catalog cache on repeat opens, with **Refresh** to re-scan disk) and restores your previous map selection and tag overrides when reopened for the same source. Search the local catalog by song, artist, mapper, difficulty, tags, or IDs, then check individual difficulties or add the available maps from an in-game collection. Adding a collection deduplicates maps already selected; missing collection members are reported. An empty selection cannot start an import. If you change the source path or client type after picking maps, choose maps again or explicitly select **Use whole source** before importing.

Scanning stays local. To enrich selected difficulties, register an osu! OAuth application on your [account settings page](https://osu.ppy.sh/home/account/edit#new-oauth-application) and fill in the **osu! API** card on the **Dataset** tab, then explicitly click **Fetch community tags for selected maps** inside the Song Browser. Saved credentials and tokens use the OS credential store through `keyring`; secrets, bearer tokens, refresh tokens, and authorization codes are excluded from application settings, labels, logs, and dataset records.

Two authentication modes are supported:

- **Direct osu! login (recommended):** set the application's **Application Callback URL** to the card's **Redirect URI** (default `http://127.0.0.1:53134/callback`; use **Copy**), enter the OAuth **Client ID** and **Client secret**, and click **Sign in with osu!**. **Open osu! OAuth settings** opens your account's OAuth application page. The app opens `osu.ppy.sh` in your default browser, where you sign in to osu! and approve the request; osu! redirects back to the app's loopback-only listener. The app validates the callback `state` and PKCE verifier, exchanges the single-use code for an access + refresh token (scope `public identify`), loads your osu! profile, and shows **Signed in as &lt;username&gt;**. API requests then use your user token, refreshed automatically; rotating refresh tokens are stored in the keyring. **Sign out** removes the user session while keeping the saved app credentials. The app never sees your osu! password. The loopback listener is active only while sign-in is pending; **Cancel sign-in** stops waiting. The Redirect URI is saved with the app credentials and restored on the next launch; if your registered callback differs, edit **Redirect URI** to match it exactly before signing in.
- **App-only OAuth:** **Save && test connection** stores the client ID and secret and tests the `client_credentials` flow with `public` scope. This mode does not sign in an osu! account or fetch account-specific tag votes, but still enriches public community tags and statuses.

**Forget credentials** clears the saved client ID, client secret, and any browser sign-in session. Changing the client ID also invalidates the saved session because refresh tokens are bound to the OAuth application that issued them.

Community User Tags are per-difficulty votes: `top_tag_ids` contains `{tag_id, count}` entries, and `/api/v2/tags` supplies their names. They are independent of mapper-authored `beatmapset.tags` text. The dataset stores the original votes in `TopTagIds` / `TopTagCounts`, and local edits in `UserTagOverrides`. A null override uses the API votes and the configured vote threshold; an empty override explicitly clears descriptors for that difficulty. Overrides apply to each difficulty independently, including local maps identified by their MD5 checksum. They never change tags on osu!.

The tag dictionary is saved beside the parquet as `tags.json`. Community-tag training uses `data.descriptor_source: user_tags` and `data.tags_metadata_path: '${data.train_dataset_path}/tags.json'`, so the dictionary follows the dataset path selected by the local or container runtime. Existing rows and local edits survive appends and metadata refreshes.

### Metadata fields

- **Status written to MMRS metadata**  Egraveyard / WIP / pending / ranked / approved / qualified / loved. Stored in the parquet and usable by the trainer's `ranked_statuses` filter.
- **Mapper user ID**  Ewritten to metadata; `-1` (default) means unknown creator. Local scanning and conversion work offline; API enrichment is a separate action after selecting maps.
- **Override year**  Eblank uses each `.osu` file's timestamp.

When you fetch community tags for selected maps, the same API responses also retrieve difficulty and beatmapset statuses. Build / append synchronizes those fetched statuses for selected maps of every status; this is separate from manual overrides. By default, the manual **Status**, **Mapper ID**, and **Override year** values apply only when the map's effective status before overrides is Pending, Graveyard, or WIP. Other known statuses are preserved from manual changes. If no known fetched or saved status is available, the importer uses Graveyard as the fallback.

**Apply metadata overrides to all statuses** lifts that restriction for the current Training-page session. It starts unchecked each time the application launches and applies only within the existing import selection; it does not expand the selected maps. Blank **Override year** leaves existing dates unchanged.

### Import behavior

- **Build / append MMRS dataset** imports into the *Dataset output / training path* folder. Existing content is preserved: entries are deduplicated by content hash, and re-importing adds only new beatmaps. Selecting already-imported difficulties can still refresh their fetched status, eligible manual metadata, and tag metadata; this reports zero added maps/mapsets while preserving IDs and copied files.
- **Metadata precedence** uses fetched difficulty status, then fetched beatmapset status, then saved difficulty status, then saved beatmapset status, with Graveyard as the final unknown fallback. Failed requests preserve the last known record; a successful response whose status fields are all unknown still participates in fallback resolution.
- Imports run on a background thread in the UI process with cooperative cancellation at safe boundaries  Ea cancelled import never leaves a partially written dataset behind.
- On completion the status line reports maps/mapsets added, the dataset total, and the number skipped; skipped entries with reasons are listed in the monitor log.
- `.osz` archives are treated as untrusted input: all entries are checked for zip-slip, absolute paths, drive letters, UNC shares, `..`, symlinks/special files, and collisions. Only maps and their resolved audio are staged, with portable filenames and bounded declared/actual sizes. Unused videos and storyboard assets are omitted, so unused Windows-invalid asset names do not prevent import. Malformed maps are reported individually; an unsafe or corrupt archive is rejected without leaving partial files. Import staging uses the destination volume. Source files are never modified.

### osu!lazer installation notes

Native osu!lazer catalog browsing and import require **closing osu!lazer first**. Before copying `client.realm`, Mapperatorinator acquires an OS-level exclusive-read lock (`FILE_SHARE_READ` on Windows / `LOCK_SH` on POSIX) so it fails immediately if osu!lazer is open rather than risking a torn read or mutating `client.realm`. The compiled `LazerReader` helper opens only the temporary snapshot with `IsReadOnly = true`, so zero bytes are modified and zero sidecars are created in your osu!lazer directory. Browsing trusts stored Realm metadata (duration-weighted BPM, playable length in seconds, nullable total object count, built-in rulesets `0 E`; hidden/pending-deletion/custom-ruleset rows are excluded) without opening `.osu` or audio blobs; importing verifies selected `.osu` SHA-256 + MD5 and referenced audio from the hash store. An in-memory catalog cache reuses the scanned catalog across picker reopenings until `client.realm` changes or you click **Refresh**. To import already-exported maps while lazer stays open, select the `.osz` files or the `exports` folder itself.

---

## Parameters tab

### Preset

**Base Hydra preset** lists the LoRA-enabled presets in `configs/train/` (e.g. `lora_v32`, `lora_local_6gb`, `lora_896613`). Selecting a preset loads its text into the YAML editor. If you have customized the YAML or form fields, a **Discard / Cancel** prompt protects those changes; Cancel restores the previous preset selection. **Run name** (default `lora-run`) becomes the run-record folder prefix. Run names may contain letters, numbers, dots, dashes, and underscores.

### Common controls

| Control | Config key |
|---|---|
| Pretrained model | `pretrained_path` |
| Model precision | `precision` (FP32 / FP16 / BF16 / AMP / inherit preset) |
| Training mixed precision | `mixed_precision` (BF16 / FP16 / FP8 / Disabled / inherit preset) |
| Optimizer batch size | `optim.batch_size` |
| Gradient accumulation | `optim.grad_acc` |
| Total optimizer steps | `optim.total_steps` |
| Base learning rate | `optim.base_lr` |
| LoRA rank / alpha / dropout | `lora.r` / `lora.lora_alpha` / `lora.lora_dropout` |
| Resume checkpoint | `checkpoint_path` (optional Accelerate checkpoint) |
| Checkpoint interval (steps) | `checkpoint.every_steps` |
| Data loader workers | `dataloader.num_workers` |

The **Derived microbatch** hint shows `batch_size ÷ grad_acc` live and warns when batch size is not divisible by gradient accumulation.

### Dataset splits

The four split fields use **mapset indices** into the dataset: `train_dataset_start`/`train_dataset_end` (exclusive) and `test_dataset_start`/`test_dataset_end`. Setting the validation start and end to the same value disables validation. Filters (game modes, ranked statuses, year, difficulty) are edited in the YAML under `data`.

### Full Hydra YAML editor

The editor at the bottom holds the complete override configuration and stays in **two-way sync** with the form controls: editing any field updates the YAML; editing the YAML updates the fields. Form edits preserve YAML comments and unrelated formatting. For layouts that cannot be changed safely, such as anchors, aliases, or merged keys, the status hint asks you to edit the YAML directly instead. All preset fields remain editable here  Edataset filters/splits, optimizer, LoRA targets, evaluation, checkpointing, logging, and profiling. Values you leave blank inherit from the selected preset.

**Load YAML…** / **Save YAML…** read and write standalone configuration files. The `defaults` and `hydra` keys remain in the editor and saved file, but are excluded from the worker's override payload: the selected preset owns composition metadata, and the worker merges your overrides over that composed preset config.

The GUI requires `enable_lora: true` in the effective configuration  Eit is enforced at validation time and again in the worker. Full fine-tuning remains a CLI-only workflow.

---

## Runtime tab

For setup commands and complete field examples, follow the tutorial's [existing local container](TRAINING_GUI_TUTORIAL.md#option-c-existing-local-container) and [existing remote container](TRAINING_GUI_TUTORIAL.md#option-d-existing-remote-container) instructions. It also covers [copying the trained adapter back](TRAINING_GUI_TUTORIAL.md#copy-an-adapter-from-an-existing-container).

| Backend | Behavior |
|---|---|
| **Local Python interpreter** | Runs `desktop/training_worker.py` as a subprocess of the selected interpreter. Requires the training dependencies (and CUDA-enabled PyTorch for GPU training) in that environment. |
| **Docker Desktop / local Compose** | Ensures the Compose service from the repository's `compose.yaml` is up, then `docker exec`s into it. Uses the standard `docker` CLI, so Docker Desktop is supported transparently. The shared container is never stopped on cancellation. |
| **Existing Docker container** | `docker exec` into a container you name. It must already have the repository, dependencies, and dataset. Checkpoints stay at the container output path; logs are saved locally. |
| **Remote Docker context / host** | Same as above but against a named Docker context (`docker --context <name>`). Enter paths that exist on that target  Efiles are **not** uploaded automatically. A lost connection leaves run status unknown, with recovery guidance in the log. |

Backend-specific fields:

- **Local:** *Python interpreter* (defaults to the interpreter running the app).
- **All Docker backends:** *Docker context* (default `default`), *Project root in container* (default `/workspace/Mapperatorinator`), *Dataset path inside container* (e.g. `/workspace/datasets/my-dataset`), *Output root inside container* (default `<project>/training-runs`). Container name/ID is required for existing and remote containers, and an explicit container dataset path is required for those two backends.
- **Local run records / logs** is always a *host* folder (default `<repo>/training-runs`) where run records and `stdout.log` are written, independent of where checkpoints land.

Local paths and container paths are kept separate and mapped explicitly (longest-prefix matching against the Compose volume mounts). If a local path has no container mapping, the run fails with a clear error instead of guessing.

### W&B mode

Offline (default) / Online / Disabled. Precedence: this selection ↁE`WANDB_MODE` inherited from the environment ↁEthe preset's `logging.mode`. The chosen mode is exported to the worker as `WANDB_MODE`.

---

## Run monitor tab

- **Stage**  E"Ready to train" ↁE*Preparing training target* ↁEprobe stages (*Checking project root*, *Checking Python interpreter*, *Checking training dependencies*, *Checking target dataset*, *Checking accelerator availability*) ↁE*Launching training worker* ↁE*Training started* ↁE*Training* / *Evaluating* / *Saving checkpoint* ↁEterminal stage.
- **Elapsed** timer and a progress bar (indeterminate during preparation; `step / total_steps` during training).
- **Metrics** line  Eoptimizer step, epoch, and any metrics the trainer reports (e.g. losses).
- **Run locations**  Ethe local record folder and the target-side output directory (selectable text).
- **Checkpoint line**  Ethe most recently saved checkpoint/adapter path.
- **Log**  Emerged worker stdout/stderr, capped at the last 10,000 lines.
- **Buttons**  E*Stop and save checkpoint* (cooperative), *Force stop…* (with confirmation), *Open local run folder*, *Open log*.

---

## What happens when you start training

1. The form controls are written into the YAML and everything is validated (see [below](#validated-configuration-reference)). The hint shows `Preflight settings valid · effective microbatch N`.
2. A **run record** folder is created under *Local run records*: `<run name>-<UTC timestamp>-<12 hex chars>`, containing `request.json`, `settings.json`, and `stdout.log`. A portable ASCII run id (`run-<timestamp>-<hex>`) identifies the run everywhere.
3. **Preparation probes** run sequentially in the target environment (each failure aborts the run with the probe's output in the log):
   - Compose service up (Compose backend only)
   - Project root contains the expected files
   - Python ≥ 3.10
   - Training dependencies importable
   - Dataset visible and contains `metadata.parquet` (non-local backends)
   - GPU/CUDA availability (informational  Ea CPU-configured trainer is still a valid choice)
4. The **worker** launches  Ea local subprocess, or `docker exec` with the run environment injected. It receives a JSON request on stdin, composes the Hydra config (preset + your YAML overlay), enforces `enable_lora: true`, applies the dataset path and W&B mode, and runs the MMRS **preflight split**: the exact metadata-filtered train row count is computed, preset index ranges are clamped to the dataset (a preset range lying wholly beyond a smaller dataset falls back to the full range with a warning; an empty range or zero rows after filters is rejected), and the counts are emitted to the monitor.
5. The worker saves `resolved-config.yaml`  Ethe exact resolved target-side configuration  Einto the run record *before* changing working directory, so every run leaves a reproducible config record even if it fails immediately.
6. Training begins; the trainer emits `MAPPERATORINATOR_TRAIN_EVENT` JSON lines (`train_start`, `train_step`, `eval`, `checkpoint`, `stop_requested`, terminal) that drive the monitor, scoped by run id so parallel runs never cross-talk.

---

## Stopping a run

- **Stop and save checkpoint** writes a stop file (`.run_id.stop`) in the target run directory. The trainer checks it after every microbatch, including during gradient accumulation, and reduces the request across ranks in multi-GPU runs. It saves a checkpoint tagged `reason: "stop"` and finishes with a terminal `completed`/`cancelled` event. The checkpoint preserves the latest optimizer state; pending gradients from an incomplete accumulation window are not serialized by Accelerate and must be recomputed after resuming. If the stop request fails, the error appears in the status hint and log, and the button is enabled again so you can retry.
- **Force stop** kills the worker immediately after a confirmation dialog warning that steps since the last saved checkpoint are lost. Locally the run's own process group is signalled (`setsid` on POSIX, `taskkill /T` on Windows) so no unrelated training is touched. In containers, a cancellation script finds the run's process inside the container via its `MAPPERATORINATOR_RUN_ID` in `/proc/<pid>/environ` (with a pidfd fallback) and kills only that process  E**`docker stop` / `docker compose stop|down` are never called**, because training containers are shared.

---

## Recovery after a restart

If the desktop app closes while a container-backed run is still going (the app detaches rather than killing it), restarting the app scans the run-records folder for the newest record whose status is `running` or `unknown` and reconnects the monitor to it: progress polling resumes through read-only status inspection (`docker exec` reading the run's status file), and the monitor restores the original elapsed time, latest step/loss, and saved adapter path when available. Records that already reached a terminal state, or local-backend runs, are never revived  Ea lost local run simply reports its log path.

---

## Run records and files

Per run, under *Local run records / logs*:

| File | Written by | Purpose |
|---|---|---|
| `request.json` | job controller | The exact worker request (preset, config overlay, dataset/output paths, run id). |
| `settings.json` | job controller | The UI settings that produced the run. |
| `stdout.log` | job controller | Merged probe, worker, and trainer output. |
| `resolved-config.yaml` | worker | The fully resolved training configuration (saved before `chdir`). |
| `status.json` | job controller | Run status used for recovery. |

In the *target* run directory (same folder for local runs), the worker maintains `.run_id.pid`, `.run_id.stop`, and `.run_id.status.json` control files, a durable `worker.log` for Python and native output, and any training checkpoints.

---

## W&B logging

Training logs to Weights & Biases according to the **W&B mode** selected on the Runtime tab:

- **Offline**  Eruns are logged locally; sync later with `wandb sync` if desired.
- **Online**  Erequires `WANDB_API_KEY` in the environment (see [DOCKER_TRAINING_SETUP.md](DOCKER_TRAINING_SETUP.md#step-4--wb-logging) for the Compose setup).
- **Disabled**  Eno W&B at all.

---

## Validated configuration reference

Pressing **Start LoRA training** validates, in order:

- Backend, preset, source type, and dataset status are known values.
- **Mapper ID** is an integer ≥ ∁E.
- **Runtime paths:** the local interpreter exists; container project/dataset/output paths are absolute POSIX paths without `..`; container name is set for existing/remote containers; Docker context is set for remote; local runs and Compose runs without an explicit container dataset path require an existing host dataset containing `metadata.parquet`.
- **`enable_lora` is `true`** in the effective configuration.
- **Precisions:** `precision` ∁E`fp32, fp16, bf16, amp`; `mixed_precision` ∁E`no, fp16, bf16, fp8` (or blank to inherit).
- **Optimization:** `optim.batch_size` and `optim.grad_acc` are positive integers with `batch_size % grad_acc == 0`; `optim.total_steps`, `logging.every_steps`, `eval.every_steps`, `eval.steps`, `checkpoint.every_steps` are positive integers; `dataloader.num_workers` is a non-negative integer.
- **Data:** `data.dataset_type` ∁E`mmrs, ors, web`; the four split ranges are non-negative integers with end ≥ start.
- **Run name** matches `[\w.-]+`.

The MMRS preflight in the worker additionally rejects an empty training range or a range/filter combination with zero rows, reporting which knob to adjust.

> **6 GB GPU hint:** `lora_local_6gb` uses `optim.batch_size: 4`, `optim.grad_acc: 4` (microbatch 1), `lora.r: 16`, `lora.lora_alpha: 32`, `mixed_precision: bf16`, `compile: false`, and `dataloader.num_workers: 1`. `lora_896613` is more demanding: batch size 8, accumulation 4 (microbatch 2), rank 64, alpha 128, and compilation enabled. See [DOCKER_TRAINING_SETUP.md](DOCKER_TRAINING_SETUP.md#key-settings-in-the-two-configs) for the exact values and OOM adjustments.

---

## Using the trained adapter

When the monitor shows *"Saved checkpoint / adapter: …"*, use the exported **adapter directory**, normally `<run output>/checkpoints/checkpoint_<step>/lora`, in the **Generation** page's **LoRA adapter folder** field (`lora_path`). It contains `adapter_config.json`, `adapter_model.safetensors` (or `adapter_model.bin`), and usually `mapperatorinator_lora_metadata.json`. An Accelerate checkpoint directory is for resuming training; select its `lora` subdirectory for inference. Selecting a local weights file in the desktop app resolves to its containing adapter directory; the weights file alone is not a complete adapter.

For local runs the monitor reports an absolute path. Compose paths are mapped to host paths when a matching mount exists. An existing/remote container path may only exist on that target: copy the entire adapter directory to the inference machine before selecting it. Alternatively, `lora_path` accepts a Hugging Face adapter repo ID such as `owner/adapter-repo`; enter the repo ID directly without a local-path prefix.

Inference reads the adapter's metadata and applies it only to compatible model checkpoint subfolders (for example, the `lora_metadata.ckpt_subfolders` rule).

---

## Architecture

The training feature is split so the GUI process never imports PyTorch or Hydra:

| Module | Role |
|---|---|
| `desktop/training_page.py` | The Qt workspace: four tabs, control↔YAML sync, monitor widgets. Emits `train_requested` / `import_requested`. |
| `desktop/dataset_picker.py` | Background local scans, difficulty and collection selection, API authentication, and per-difficulty tag review. |
| `desktop/training_library.py` | Read-only Stable/lazer catalog, local search, and collection membership resolution; lazer scans use a temporary Realm snapshot and the compiled `LazerReader` helper. |
| `desktop/osu_api.py` | App-only OAuth and browser sign-in (authorization code + PKCE S256 with a loopback callback listener), user-token refresh, API payload normalization, and OS credential storage. |
| `desktop/training_jobs.py` | Async controllers. `TrainingJob` runs the probe ↁEspawn ↁEstream ↁEreconcile state machine over `QProcess`; `DatasetImportJob` runs imports on a `QThread`. |
| `desktop/training_backends.py` | Pure command builders for the four backends: argv-list commands only, explicit `docker --context` everywhere, host↔target path mapping, run-scoped cancel/status scripts. Never executes anything itself. |
| `desktop/training_core.py` | Settings defaults, persistence, validation, YAML parsing, and the MMRS preflight split counter. PyQt-free. |
| `desktop/training_datasets.py` | The offline MMRS importer (Stable/lazer/folders/`.osz`) with archive hardening, dedup, atomic commit, and rollback; native lazer imports verify selected maps and audio from the hash store. PyQt- and model-free. |
| `desktop/training_worker.py` | Subprocess entry point: composes Hydra config, enforces LoRA, runs the preflight, saves `resolved-config.yaml`, writes pid/stop/status files, and calls `run_training()`. |
| `osuT5/osuT5/utils/train_events.py` | Stdlib-only JSON-line event emitter and live stop-request plumbing (`TORII_TRAIN_STOP_FILE` / `TORII_TRAIN_STOP_REQUEST`), atomic status file. |
| `osuT5/osuT5/utils/train_utils.py` | Trainer integration: stop flag checked and reduced across ranks every microbatch, including gradient-accumulation steps, checkpoint-on-stop, rank-coordinated checkpoint saves. |
| `osuT5/train.py` | Refactored `run_training()` called directly by the worker with the composed config; the Hydra CLI is unchanged. |

---

## Limitations

- Training, dataset import, and generation are mutually exclusive, including the inference-model unload before training.
- Recovery after an app restart applies to **container** runs only.
- The GUI always trains **LoRA** (`enable_lora: true`); full fine-tuning stays on the CLI.
- Existing/remote containers must be pre-provisioned; nothing is uploaded.
- The Compose backend always uses the repository's `compose.yaml` (service `mapperatorinator`).
- The GPU probe is informational; a CPU-configured trainer will start and simply train slowly.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `optim.batch_size must be divisible by optim.grad_acc` | Set both in Parameters; effective microbatch = `batch_size ÷ grad_acc`. |
| `The Training workspace requires enable_lora: true` | The YAML editor removed or overrode `enable_lora`; restore it (the preset sets it). |
| `Dataset must contain metadata.parquet` | Point *Dataset output / training path* at an imported MMRS dataset, or run an import first. |
| `Missing training dependencies: torch, …` | Install the training requirements into the selected interpreter (local) or the container (Docker). |
| `MMRS training split contains no rows after range and filters` | Widen `train_dataset_start/end` or relax the gamemode/status/year/difficulty filters in `data`. |
| `Preset train range … did not fit` (monitor warning) | Informational  Ethe preflight clamped the preset range to your dataset and trained on the full range. |
| `Select a container name or ID` / explicit dataset path required | Existing/remote backends need both; paths must already exist inside the container. |
| Run status "Connection lost  Erun status unknown" | The Docker connection dropped mid-run. Reopen the app to reconnect, or check the container manually; recovery commands are in the log. |
| CUDA out of memory | Lower `lora.r` (e.g. 16 ↁE8) and/or microbatch; see the 6 GB settings above. |
| Lazer database access | Close osu!lazer before scanning/importing and ensure the compiled `LazerReader` helper is available; alternatively, export `.osz` files or use a Stable/prepared folder. |
| `osu! sign-in failed: could not open your web browser…` | Check the system default browser and click **Sign in with osu!** again. |
| `osu!` shows `invalid_client` / `Client authentication failed` at the authorize page, or sign-in times out | osu! returns `invalid_client` from `/oauth/authorize` when the `redirect_uri` does not exactly match the OAuth application's registered **Application Callback URL** (including path), or when the client ID is wrong/revoked. Set the application's callback URL to the card's **Redirect URI** (use **Copy** / **Open osu! OAuth settings**), or edit **Redirect URI** to the exact registered callback. osu!'s loopback validation ignores the port for `http://127.0.0.1/...`, but the path must match; `localhost` is not treated as loopback by osu! and must match the registered URL exactly. If the error comes from the token exchange, also re-check the **Client secret**. |
| `osu! sign-in is no longer valid; sign in with osu! again` | The refresh token expired or was revoked. Click **Sign in with osu!** again; app-only credentials still work for public data. |
| W&B `NativeCommandError` in console output | Harmless  EW&B writes to stderr; training continues. |

---

## Tests

The feature ships with focused suites mapping 1:1 onto the modules:

```sh
python -m unittest discover -s tests -p "test_training*.py" -v
python -m unittest discover -s tests -p "test_train_events.py" -v
python -m unittest discover -s tests -p "test_desktop_qt.py" -v
```

For headless Qt runs, set `QT_QPA_PLATFORM=offscreen` in the environment. These commands use the standard-library test runner; pytest is not required.

The trainer-module tests (`test_training_train_utils.py`) require PyTorch and skip cleanly under a base interpreter; run them inside the project training environment (e.g. the Compose container or training venv).
