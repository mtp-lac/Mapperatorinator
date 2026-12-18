# Tutorial: train your first LoRA in the desktop GUI

This walkthrough takes you from local osu! beatmaps to a LoRA adapter you can use for generation. A LoRA is a small set of learned changes to a pretrained model; you still need the matching base model when generating maps.

The example uses **osu!standard**, the **V32** base model, and the `lora_local_6gb` preset. First, you will run a short training check to confirm that importing, training, and saving work on your machine. After that, you can train for longer on your chosen maps.

For every field and advanced runtime option, see the [Training GUI reference](TRAINING_GUI.md). The GUI supports LoRA training; full model fine-tuning uses the [CLI training workflow](../../README.md#training).

## 1. Prepare the app and a training environment

From the repository root, install the desktop dependency in the Python environment you use to launch the app:

```sh
python -m pip install -r requirements-desktop.txt
python desktop-ui.py
```

On Windows, you can also double-click `desktop-ui.bat`. It uses the repository's `.venv` when present, or `python` on your PATH otherwise.

Opening the window does not prove that the training dependencies are installed. Choose one training runtime:

| Runtime | What to prepare |
|---|---|
| **Local Python interpreter** | Follow the repository's [installation instructions](../../README.md#installation), including the training dependencies in `requirements.txt` and PyTorch with GPU support. Select that environment's Python executable on the Runtime tab. |
| **Docker Desktop / local Compose** | Start Docker Desktop with Linux containers and working NVIDIA GPU support. The repository's `compose.yaml` supplies the training image and mounts. The GUI starts the Compose service when you start training. |
| **Existing Docker container** | Prepare and start a local training container with the project, dependencies, dataset, and GPU access. See [Option C](#option-c-existing-local-container). |
| **Remote Docker context / host** | Configure a local Docker context for your remote Docker host and prepare a running training container there. See [Option D](#option-d-existing-remote-container). |

The GPU must support the precision you select. The example preset uses BF16 and was configured for a 6 GB NVIDIA GPU; available memory also depends on other programs and the training environment. Model weights must already be cached or available for download on the training target.

Open **Training** in the app's left navigation. You will work through four tabs:

**Dataset → Parameters → Runtime → Run monitor**

## 2. Build a dataset from your maps

Use a small selection of complete maps and their audio for your first run. Pick examples of the mapping style you want to learn. You can add more maps later.

On **Dataset**:

1. Choose the import source that matches your files.
2. Browse to the source path.
3. Set **Dataset output / training path** to a new folder, for example `<repo>/datasets/my-first-lora`. Replace `<repo>` with your actual repository folder.
4. Choose the maps to include, then build the dataset.

### Choose a source

| Your maps are in… | Select… | Source path |
|---|---|---|
| osu!Stable | **osu!Stable Songs folder** | The installation folder or its `Songs` folder. |
| osu!lazer | **osu!lazer installation** | The lazer storage folder containing `client.realm`. Close lazer before scanning or importing. |
| Exported archives | **.osz beatmap archive** | A single `.osz` file or a folder containing archives. |
| A folder you assembled | **Prepared map folder** | A folder tree containing `.osu` files and the audio referenced by those files. |

Native lazer browsing requires the compiled `LazerReader` helper. See its [build instructions](../../tools/lazer_reader/README.md) if it is missing. You can also export maps from lazer as `.osz` and select the archives or their export folder. Select the export folder itself rather than the lazer storage root for that workflow.

### Select difficulties and collections

For Stable, lazer, and prepared-folder sources, click **Choose maps / collections…** to open the Song Browser:

1. Wait for the local scan to finish.
2. Search by song, artist, mapper, difficulty, tags, or beatmap ID.
3. Select the difficulties you want. You can also add maps from an available in-game collection; maps already selected are deduplicated.
4. Click **Use selected maps** to return to Dataset.

Use **Refresh** when the source files have changed. If you change the source path or client type after making a selection, select the maps again. To import everything from the configured source, choose **Use whole source**. `.osz` sources import directly without the Song Browser.

### Set metadata and import

For the first run:

- Set **Status written to MMRS metadata** to the status you want assigned to imported maps. This is an import setting, so do not assume each source map's online ranking status will be looked up automatically.
- Leave **Mapper user ID** at `-1` if unknown, or enter the creator's numeric osu! user ID when appropriate for the imported selection.
- Leave **Override year** blank to use the map files' timestamps.

Click **Build / append MMRS dataset** and wait for the completion message. Check the numbers of imported maps, mapsets, and skipped entries. If anything was skipped, inspect the monitor log for the reason.

Your output folder should now contain:

```text
my-first-lora/
├── metadata.parquet
└── data/
    └── <mapset folders containing maps and audio>
```

Keep this whole folder together. Pointing training at a raw `Songs` folder or a collection of `.osz` files will not work; training consumes the converted dataset.

You can import more maps into the same output folder later. Imports append to the dataset and skip duplicate map content. **Cancel dataset import** stops an import at a safe boundary.

### Optional: community tags

You can complete the first training check without fetching community tags. If you want tag conditioning, configure your osu! OAuth client ID and secret in the **osu! API** card. For direct login, register `http://127.0.0.1:53134/callback` (or the card's **Redirect URI**, using **Copy**) as your OAuth application's **Application Callback URL**, click **Sign in with osu!**, and approve the request in your browser; app-only **Save && test connection** also works for public community tags. If osu! shows `invalid_client`, the callback URL in your OAuth application does not exactly match the card's Redirect URI. Then use **Fetch community tags for selected maps** in the Song Browser. This is an explicit network action.

Review tags per difficulty before importing. These community tags are separate from mapper-authored song tags. Local overrides affect your dataset and do not change tags on osu!. Keep `tags.json` alongside `metadata.parquet`; the training configuration uses it to resolve tag names.

## 3. Configure a short first run

Open **Parameters** and select **Base Hydra preset → lora_local_6gb** before editing the fields. Switching presets replaces the editor contents after you confirm discarding edits.

Use these settings for a short check:

| Field | Value | Why |
|---|---|---|
| Run name | `my-first-lora-check` | Makes the run folder easy to recognize. |
| Pretrained model | `OliBomby/Mapperatorinator-v32` | Matches this preset's model and osu!standard checkpoint. |
| Optimizer batch size | `4` | Combined with accumulation below, keeps each loaded microbatch small. |
| Gradient accumulation | `4` | Produces a microbatch of `1`. |
| Total optimizer steps | `100` | Checks that the pipeline works before a longer run. |
| Base learning rate | `0.0002` | The preset's conservative starting value. |
| LoRA rank / alpha / dropout | `16` / `32` / `0.05` | The preset's adapter settings. |
| Checkpoint interval (steps) | `50` | Saves a usable checkpoint during the short run. |
| Data loader workers | `1` | A modest starting point for local files or bind mounts. |
| Resume checkpoint | Leave blank | Starts a new adapter training run. |

Keep the preset's BF16 model and mixed precision settings on compatible hardware, and leave `compile: false` in the YAML. These settings are a starting point, not a guarantee that every 6 GB environment will fit.

The **Derived microbatch** hint should show `1`:

```text
microbatch = optimizer batch size / gradient accumulation = 4 / 4
```

Batch size must be divisible by accumulation. Increasing accumulation only reduces the microbatch if you keep the optimizer batch size fixed.

### Set the dataset split explicitly

The split numbers count **mapsets**, not individual difficulties. End indices are exclusive.

For the first check, use all mapsets for training and disable validation:

- Training start: `0`.
- Training end: your dataset's mapset count.
- Validation start and end: both `0`.

For example, a dataset with **12 mapsets and 30 difficulties** uses training range `0` to `12`, not `0` to `30`. Do not leave the example preset's training end at `13` if your intended range is different.

For a later run, reserve separate mapsets for validation. With 12 mapsets, training `0` to `10` and validation `10` to `12` creates a non-overlapping split. Avoid training and validating on difficulties from the same mapsets when judging generalization.

### Review the YAML

The form and full Hydra YAML editor stay in sync. Use the form for common controls and the editor for settings such as game modes, year filters, evaluation, and descriptor handling. Edit existing keys rather than adding duplicate `data` or `optim` sections.

For this example, check that:

- `enable_lora: true` remains enabled.
- `data.dataset_type` is `mmrs`.
- `data.gamemodes` is `[0]` for osu!standard.
- Ranked-status and year filters allow your imported maps. The `lora_local_6gb` preset includes all supported ranking statuses and has no year restriction.

Choosing another game mode also requires matching model and adapter metadata settings; changing only the dataset filter is not enough.

If you imported community tags or edited tag overrides, review these settings after returning from the Song Browser. The picker applies tag conditioning to the training YAML when you accept the selection, and the import writes `tags.json` beside `metadata.parquet`. Loading a different preset can replace those edits, so check that the settings remain:

```yaml
data:
  add_descriptors: true
  descriptor_source: user_tags
  tags_metadata_path: '${data.train_dataset_path}/tags.json'
```

Merge these fields into the existing `data` section. The dataset's `tags.json` must exist on the training target. For a first check without descriptor conditioning, set `data.add_descriptors: false` instead.

Use **Save YAML…** if you want a reusable copy of your configuration.

## 4. Choose where training runs

Open **Runtime** and configure one of these options.

### Option A: local Python

Choose **Local Python interpreter** and browse to the Python executable in your training environment, for example:

```text
Windows: <repo>/.venv/Scripts/python.exe
Linux:   <repo>/.venv/bin/python
```

The environment must include the trainer's dependencies, not just PyQt. The app checks the interpreter and dependencies before launching training.

Set **Local run records / logs** to a host folder such as `<repo>/training-runs`. The dataset path remains the host path selected on Dataset.

### Option B: Docker Desktop / local Compose

Choose **Docker Desktop / local Compose**. With the repository's default mounts and the dataset from this tutorial, use:

| Field | Value |
|---|---|
| Docker context | `default`, or the context your Docker Desktop installation uses |
| Project root in container | `/workspace/Mapperatorinator` |
| Dataset path inside container | `/workspace/datasets/my-first-lora` |
| Output root inside container | `/workspace/Mapperatorinator/training-runs` |
| Local run records / logs | `<repo>/training-runs` on the host |

These container paths assume the dataset is under `<repo>/datasets` and you have not overridden `DATASETS_DIR`. If you changed the mounts or placed the dataset elsewhere, use the corresponding container path and ensure it is mounted.

The local log folder always uses a host path. Container fields use absolute Linux paths. A Windows path such as `F:\datasets\my-first-lora` does not identify a dataset inside the container.

### Option C: existing local container

Choose **Existing Docker container** to launch training in a container you already manage. The GUI connects through a Docker context and runs the training worker with `docker exec`. Start the container before launching training; this option does not start a Compose service.

For both existing local and remote containers, prepare:

- The current Mapperatorinator checkout, including `desktop/training_worker.py` and `configs/train/`. Keep the project version and presets consistent with the GUI machine.
- A working `python` command with the training dependencies installed. The GUI uses `python` inside the container; the local **Python interpreter** field does not apply. Activating a virtual environment in an interactive shell does not configure subsequent `docker exec` calls; ensure the container's default `PATH` selects the intended Python.
- GPU access and compatible PyTorch for CUDA training.
- A converted MMRS dataset containing `metadata.parquet` and `data/`, plus `tags.json` when using community-tag conditioning.
- A writable output directory on a persistent volume or bind mount so checkpoints survive container replacement.

For example:

```text
/workspace/Mapperatorinator/          # Project checkout
/workspace/datasets/my-first-lora/    # Converted dataset
/workspace/training-runs/             # Checkpoints and adapters
```

If you built the dataset through the GUI, mount or copy the entire converted dataset folder into the container before starting training. If the dataset already exists in the container, skip the local dataset-building step and enter its path on Runtime. The GUI does not upload the repository or dataset automatically.

From a terminal on the machine running the GUI, identify the context and running container:

```sh
docker context ls
docker --context default ps
```

Replace `default` with your actual context if needed; Docker Desktop may use `desktop-linux`.

On **Training → Runtime**, enter:

| Field | Example |
|---|---|
| Training runtime | **Existing Docker container** |
| Docker context | `default`, or your Docker Desktop context |
| Container name / ID | `mapperatorinator_train` |
| Project root in container | `/workspace/Mapperatorinator` |
| Dataset path inside container | `/workspace/datasets/my-first-lora` |
| Output root inside container | `/workspace/training-runs` |
| Local run records / logs | `<repo>/training-runs` on the GUI machine |

Use the actual paths and container name from your environment. All container paths must be absolute Linux paths. The dataset path is required even when the Dataset tab shows a local dataset.

### Option D: existing remote container

Choose **Remote Docker context / host** to train in a running container on a remote Docker host. Prepare the container as described in [Option C](#option-c-existing-local-container), including its project, dataset, Python environment, and persistent output directory.

On the machine running the GUI, create a named Docker context. For a host reached through SSH:

```sh
docker context create training-server --docker "host=ssh://USER@HOST"
docker --context training-server info
docker --context training-server ps
```

Replace `USER` and `HOST` with your server details. SSH authentication and permission to use the remote Docker daemon must already work. Verify these commands before starting the run; the GUI does not provide an SSH login form. If you already have a working context, use its name instead of creating another one.

On **Training → Runtime**, enter:

| Field | Example |
|---|---|
| Training runtime | **Remote Docker context / host** |
| Docker context | `training-server` |
| Container name / ID | `trainer` |
| Project root in container | `/workspace/Mapperatorinator` |
| Dataset path inside container | `/workspace/datasets/my-first-lora` |
| Output root inside container | `/workspace/training-runs` |
| Local run records / logs | `<repo>/training-runs` on the GUI machine |

The project, dataset, and output paths refer to the remote container's filesystem. Local folders are not uploaded, and local bind-mount paths are not automatically shared with the remote Docker host.

Check the remote environment from your local terminal:

```sh
docker --context training-server exec trainer python --version
docker --context training-server exec trainer python -c "import torch; print(torch.cuda.is_available())"
docker --context training-server exec trainer ls /workspace/datasets/my-first-lora/metadata.parquet
```

Use your actual context, container name, and dataset path. For GPU training, the PyTorch check should print `True`.

Continue with the Parameters settings from this tutorial and click **Start LoRA training**. The GUI checks the target environment and launches the worker. For resuming, enter the checkpoint's absolute container path in **Resume checkpoint**, for example `/workspace/training-runs/previous-run/checkpoints/checkpoint_100`.

For both existing-container options, logs and run records are saved locally, while checkpoints and adapters are saved inside the selected container's output directory. Follow the target output location in Run monitor and see [how to copy the adapter back](#copy-an-adapter-from-an-existing-container) after training. Keep the local run-record folder and Docker context available so the app can reconnect to an unfinished container run after a restart.

See the [runtime reference](TRAINING_GUI.md#runtime-tab) for additional backend details.

### Choose W&B mode

Use **Offline** for the first run to keep W&B logs locally, or **Disabled** to turn W&B logging off. **Online** requires W&B credentials in the training environment. Offline W&B mode does not prevent model downloads or other network access.

## 5. Start training and check progress

Click **Start LoRA training**. The app validates the settings, prepares the target, checks dependencies and dataset access, then launches the worker. If an inference model is loaded, the app unloads it to free memory before training.

In **Run monitor**:

1. Follow **Stage** through preparation and training startup.
2. Read the dataset preflight counts. A training count of zero means the ranges or filters need adjustment.
3. Wait for optimizer steps and loss metrics to appear.
4. At the checkpoint interval, confirm a saved checkpoint or adapter path appears.
5. Wait for the run to reach its terminal completed state.

The progress bar follows optimizer steps. Several microbatches can pass before the optimizer-step counter increases. Initial dependency imports and model loading can take longer than later steps.

During training, the Dataset, Parameters, and Runtime tabs are locked. Dataset import, training, and generation run one at a time.

Use **Open local run folder** and **Open log** to inspect the saved record. Keep `resolved-config.yaml` and `stdout.log` when comparing runs or diagnosing a failure. For container runs, pay attention to both the local record location and the target output location: they may be different folders.

A completed 100-step check confirms that the workflow runs and saves an adapter. It does not establish that the adapter has learned a useful style.

## 6. Stop safely or resume later

To end a run early, click **Stop and save checkpoint** and wait for the save and terminal status. The request is cooperative, so it may take time to finish. **Force stop…** terminates the worker and can lose work since the last checkpoint.

To resume saved training:

1. Keep the original dataset, base model, and LoRA configuration compatible with the run.
2. Set **Resume checkpoint** on Parameters to the full `checkpoint_<step>` directory, using a path visible to the selected runtime.
3. Set **Total optimizer steps** above the saved step. For example, to continue from step `100` to step `1000`, enter `1000`; the value is the overall target, not an additional-step count.
4. Use a new run name and start training.

Resume from the Accelerate checkpoint directory, not its `lora` subfolder. The checkpoint includes training state; the `lora` folder is the exported adapter for generation. A cooperative stop preserves optimizer state, but partial accumulated gradients must be recomputed after resuming.

If the app closes during a container run, restarting it can reconnect the monitor to the newest unfinished container run found under the configured local records folder. This reconnects to an existing run; it does not start training again. Local Python runs are not automatically reattached after an app restart.

## 7. Use your adapter for generation

Find the saved adapter path in Run monitor. The usual layout is:

```text
<run output>/checkpoints/checkpoint_<step>/
├── <training state files>
└── lora/
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── mapperatorinator_lora_metadata.json
```

Some adapters use `adapter_model.bin` instead of `adapter_model.safetensors`.

Return to the generation workflow and select the **LoRA adapter folder**. Choose the entire `lora` directory. Keep its configuration, weights, and metadata together. Use the matching **V32** base model and **osu!standard** game mode for this example.

For a container run, use the host copy exposed by the volume mount. If the adapter only exists in an existing or remote container, copy the entire adapter directory to the machine performing generation first.

### Copy an adapter from an existing container

Run this command on the machine where you want to save the adapter:

```sh
docker --context training-server cp trainer:/workspace/training-runs/RUN_FOLDER/checkpoints/checkpoint_100/lora ./my-trained-lora
```

Replace the context, container name, and source path with the values from your run. Use the saved adapter path shown in Run monitor; `RUN_FOLDER` and `checkpoint_100` are examples. For a local container, use its local Docker context and container name instead.

The command copies the entire `lora` directory to `./my-trained-lora`. Select that local directory in **LoRA adapter folder** for generation. To resume training elsewhere, copy the full parent `checkpoint_<step>` directory, including its training state, rather than only the adapter.

### Compare generation results

Generate the same test audio with the same generation settings and seed, once without the adapter and once with it. Compare several examples. For later training, increase the total step target, use a representative dataset, and evaluate on held-out mapsets; a lower training loss alone does not prove better generated maps.

## Common problems

| What you see | What to check |
|---|---|
| Start is blocked by a validation message | Read the hint beside the start button. Check required paths, batch divisibility, and `enable_lora: true`. |
| Missing `metadata.parquet` | Select the converted dataset folder, or complete **Build / append MMRS dataset** first. |
| No training rows after filtering | Check mapset ranges, `gamemodes`, `ranked_statuses`, and year/difficulty filters. |
| Missing Python dependencies | Install them in the interpreter selected on Runtime, or in the training container. Installing them only in the GUI environment is insufficient for a separate runtime. |
| CUDA out of memory | Close GPU-heavy programs, keep microbatch at `1`, keep compilation disabled, and try rank `8` with alpha `16`. Lowering total steps does not lower the memory needed for an individual step. |
| BF16 or attention backend errors | Confirm hardware and installed PyTorch/attention support. Adjust precision and `attn_implementation` together for your environment. |
| Lazer cannot be scanned | Close lazer and check that `LazerReader` is available. Otherwise use exported `.osz` files. |
| Container cannot see dataset or checkpoint | Check volume mounts and use target-side paths. Host and container paths are different. |
| Adapter cannot be loaded | Select the complete `lora` directory and use a base model/checkpoint compatible with its metadata. |
| Container connection was lost | Check the target run and local log before launching a duplicate. Restart the app to attempt monitor recovery. |
