# TotalClassifier v2

The Fast, Balanced and Large weights use [Apache 2.0](docs/LICENSE-WEIGHTS.txt). The training and inference code uses [MIT](LICENSE). See [notices](docs/NOTICES.md) for dataset and upstream terms.

Predict the presence of 117 anatomical structures on individual CT images and ordered axial, coronal and sagittal stacks. Combine predictions from three planes to localize structures with axis-aligned boxes. Research use only.

[Inference and cropping](docs/INFERENCE.md) · [Reproduce training](docs/REPRODUCE.md) · [Evaluation](docs/EVALUATION.md) · [Experiment ledger](docs/ledger.csv) · [Decisions](docs/DECISION_LOG.md) · [Sources](docs/NOTICES.md)

This repository builds on [SKPv2](https://github.com/i-pan/SKPv2). Configs, datasets, tasks and model implementations retain the native SKPv2 layout. The [inference package](inference) installs independently. [Download the weights on Hugging Face](https://huggingface.co/ianpan/totalclassifier-v2).

| Variant | Recipe | Backbone | Input | Dev AP | Reserve AP | Test AP | Test box IoU |
|---|---|---|---:|---:|---:|---:|---:|
| Fast | [K01](src/skp/configs/k01.py) | MobileNetV4 Conv Small | 192 | 93.58 | 93.24 | 94.19 | 60.41 |
| Balanced (default) | [L02](src/skp/configs/l02.py) | ConvNeXt Atto | 224 | 95.02 | 94.91 | 95.35 | 66.74 |
| Large | [I07](src/skp/configs/i07.py) | ConvNeXt Small | 320 | 96.33 | 96.15 | 96.80 | 72.96 |

Percentages for ordered stacks. AP weights each plane equally. Development and official test cover 117 labels. Reserve has no positive L6 examples and contributes 116 labels. IoU uses unpadded boxes at the development-selected threshold of 0.4. These scores describe the evaluated final EMA checkpoints, with no external pseudo-labels used for training.

## Locked external evaluation

[Evaluate your downloaded RSNA scans](docs/RSNA.md) with a worked DICOM-to-results example.

The 200 held-out RSNA series cover head CT, aneurysm CTA, cervical spine, pulmonary embolism and abdominal trauma. Scores measure agreement with TotalSegmentator 2.11.0 pseudo-labels across 116 shared structures. The reference omits L6. Teacher errors can affect these results.

| Variant | Native AP | Isolated AP | 1.5 mm AP | 1.5 mm box IoU |
|---|---:|---:|---:|---:|
| Fast | 94.00% | 92.92% | 94.29% | 59.37% |
| Balanced | 95.43% | 94.57% | 95.68% | 66.33% |
| Large | 96.66% | 95.85% | 96.92% | 72.86% |

Native inference uses ordered slices without spacing information. Isolated inference repeats the native center slice. The 1.5 mm protocol resamples the CT and interpolates logits back to native centers before scoring. Box IoU uses the development-selected threshold of 0.4 and no padding. The public source includes a workflow for a new external cohort. Replaying the original cohort requires the private study catalog and reference files.

## Start here

```bash
python -m pip install ./inference
```

```python
import nibabel as nib
import numpy as np
from totalclassifier import canonical, crop, load_model, predict

model = load_model("balanced", revision="v2.0.0", device="cuda")
img = canonical(nib.load("ct.nii.gz"))
volume = img.get_fdata(dtype=np.float32)
spacing = img.header.get_zooms()
scores = predict(model, volume, spacing=spacing)
result = crop(model, volume, scores, "liver", spacing=spacing, margin_mm=15)
if result is not None:
    _, bounds = result
    nib.save(img.slicer[bounds], "liver.nii.gz")
```

## Research record

The [experiment history](docs/EXPERIMENT_HISTORY.md) and [decision log](docs/DECISION_LOG.md) explain the research questions, comparisons and exclusions. The [CSV ledger](docs/ledger.csv) covers 71 configured experiments including two interrupted and two unlaunched arms. Percent metrics use final exported predictions. The historical ledger reports development box IoU at 0.5 and 116-label RSNA development pseudo-mask agreement. Blank cells indicate unavailable or uncollected measurements. The `control` column identifies a configuration comparator, which can differ from the teacher. Only I07, K01 and L02 are required for the final recipe.

The original [MobileNet timing](docs/results/mobile/README.md) and [Atto timing](docs/results/atto/README.md) compare complete series on one A6000. Hardware, precision, compiler and batch size can change the ranking. The lightweight loader does not bundle TensorRT engines.

See [combined results](docs/results/evaluation.csv) for development, reserve, official test and locked RSNA measurements, including padding sensitivity. Values there are proportions.

The following upstream framework reference describes general SKPv2 capabilities. Optional agent skills under `.agents/` are omitted from this snapshot. Follow the [project reproduction guide](docs/REPRODUCE.md) for TotalClassifier.

---
# SKPv2

SKPv2 is a personal deep learning experiment framework for rapid prototyping.
It is designed to be cloned at the start of a new experiment, edited directly,
and kept flexible enough for Kaggle-style iteration while still being readable
and reproducible for company work.

The project intentionally uses Python config files. They are more verbose than
YAML, but they make transforms, augmentations, loss composition, and small
experiment-specific decisions explicit and inspectable.

## Quick Start

```bash
git clone <repo-url> my-experiment
cd my-experiment
./skp-init
./skp-env uv run pytest
```

In `.env`, define a non-local `MLFLOW_TRACKING_URI` plus
any required credentials. Normal training fails before launch if that backend is
missing or unreachable. Local tracking requires explicit per-launch
authorization with `--allow_local_mlflow`.

Copy one of the starter configs from `src/skp/configs/templates/` into
`src/skp/configs/` and edit experiment settings. If you change directory variables
in `.env` after initialization, review `./skp-init --plan` and accept the change
with `./skp-init --update-layout` before running:

```bash
./skp-env uv run skp-train my_config --accelerator cuda
```

CUDA training defaults to all visible GPUs (`--devices -1`). Use
`--devices 1 --strategy auto` for a single-GPU run.

For two-GPU DDP:

```bash
./skp-env uv run skp-train my_config --accelerator cuda --devices 2 --strategy ddp
```

The CLI validates CUDA availability, visible device count, NCCL availability,
and SyncBatchNorm compatibility before the Lightning trainer starts.

For a CPU smoke test, use:

```bash
./skp-env uv run skp-train my_config \
  --devices 1 \
  --strategy auto \
  --accelerator cpu \
  --no_sync_batchnorm \
  --debug
```

For a complete toy example using ImageWoof, see `QUICK_START.md`.

## Using SKPv2 For New Projects

The recommended workflow is to treat SKPv2 as a project template, not as a
third-party library dependency.

For a new experiment or company project:

```bash
git clone <skpv2-template-url> my-new-project
cd my-new-project
git remote rename origin template
git remote add origin <new-project-repo-url>
./skp-init
```

Then edit the cloned repository directly. This gives each experiment its own
configs, datasets, custom losses, custom metrics, and project-specific
dependencies without forcing those details back into the reusable template.

Why not install SKPv2 as an editable package from another repo? You can, but it
is usually worse for rapid experimentation. Most real experiments need small
changes to datasets, models, tasks, and configs. Keeping the code in the project
repo makes those changes visible, versioned, and easy to ship with the model.

Why not copy only `src/skp` into a new repo? That works, but cloning the full
template is safer because it keeps tests, README guidance, uv metadata,
dependency groups, templates, and decision history together.

## Project Documentation Contract

Every repository cloned from SKPv2 keeps three complementary documentation
records:

| File | Scope | Primary purpose |
|---|---|---|
| `DECISIONS.md` | SKPv2 template/framework | Why the reusable framework and template changed |
| `docs/EXPERIMENT_HISTORY.md` | Current experiment/project | What ran, its configuration, result, and disposition |
| `docs/DECISION_LOG.md` | Current experiment/project | Detailed reasoning, evidence, alternatives, tradeoffs, and consequences |

`docs/DECISION_LOG.md` is explicitly **not** a replacement for the root
`DECISIONS.md`. A cloned project inherits `DECISIONS.md` as framework history;
project-specific modeling, data, evaluation, and release decisions belong in
`docs/DECISION_LOG.md`.

Experiment History and the project Decision Log are complementary and should
overlap when useful. A consequential experiment will commonly have a concise
tracking entry in `EXPERIMENT_HISTORY.md` and a more detailed analytical entry
in `DECISION_LOG.md`.

Both project documents are required. The normal test suite checks that they
exist, retain their documentation-contract markers, link to each other, and
preserve the distinction from template-level decisions. Replace their starter
content as the project develops, but retain the marker comments at the top.

Root `AGENTS.md` provides the corresponding agent workflow: bootstrap an empty
directory, inspect the framework and project data comprehensively, preserve
these documentation scopes, validate MLflow before launch, and verify changes.

## Training monitoring skill

The template includes a repository-local agent skill at
`.agents/skills/training-monitor/SKILL.md`,
so cloned projects inherit the monitoring workflow and its standard-library
snapshot helper.

- `$training-monitor`: full validation trends, matched-budget ablation comparisons,
  iteration/epoch/validation timing, GPU and host/job RAM, and ETAs.
- `$training-monitor fast`: latest results and matched-epoch baseline delta,
  current progress, GPU/host RAM, and qualified ETAs using existing timings.
  Skips process-memory scans and detailed timing reconstruction.

Monitoring is read-only and does not launch, restart, or alter training. The
helper can also run directly on Linux:

```bash
python .agents/skills/training-monitor/scripts/snapshot.py --fast \
  --service <user-service> --log <training-log>
```

Use `--pid <training-launcher-pid>` when training lives outside the controller's
process tree. Without `--fast`, the helper includes process-tree PSS and GPU
process attribution. The skill reads project-specific metrics and paths from
existing records rather than imposing a particular dataset or primary metric.

## Project initialization

After cloning, `./skp-init` sets up the whole project: environment, source and
created-data directories, experiment outputs, artifact directories, and a local
inventory of effective tool/cache locations. It preserves existing `.env` values
and uses native tool defaults unless overridden. Edit `.env` first when selecting
external storage; otherwise the command copies `.env.example` for you.

```bash
./skp-init --plan   # Optional preview without writes
./skp-init          # Create/sync the environment and directories, save inventory
./skp-init --check  # Verify the established layout
```

The authoritative local record is `.state/storage.json` (Git-ignored). It includes
resolved paths, filesystem identities, the actual interpreter, selected dependency
groups, and observed installed-library caches. Subsequent managed launches check
it for drift. Initialization does not download project datasets or launch training.
See [the initialization and recovery contract](docs/STORAGE.md) for adoption of
existing environments, deliberate layout changes, and supported boundaries.

## Directory configuration

Follow [the storage preflight and recovery procedure](docs/STORAGE.md) before
creating environments, downloading data, or changing storage locations. Agents
must follow the corresponding [directory contract](AGENTS.md#directory-contract).


Copy `.env.example` to `.env` once and set storage locations there. Keep machine
paths out of tracked configs, scripts, and documentation. Exported variables
win over `.env`; unset directory variables use the portable defaults below.
Absolute values may point anywhere outside the repository, including separate
data and checkpoint disks. Relative values resolve against the source checkout
root, even when invoked from another working directory. Loading settings creates no directories.

| Variable | Default | Contents |
|---|---|---|
| `SKP_DATA_DIR` | `data` | Compatibility umbrella for data roots |
| `SKP_SOURCE_DATA_DIR` | `${SKP_DATA_DIR}/raw` | Source/downloaded data |
| `SKP_GENERATED_DATA_DIR` | `${SKP_DATA_DIR}/processed` | Created annotations, converted data, features |
| `SKP_EXPERIMENTS_DIR` | `experiments` | Runs, checkpoints, predictions, training logs |
| `SKP_ARTIFACTS_DIR` | `artifacts` | Artifact umbrella |
| `SKP_PREDICTIONS_DIR` | `${SKP_ARTIFACTS_DIR}/predictions` | Standalone prediction outputs |
| `SKP_REPORTS_DIR` | `${SKP_ARTIFACTS_DIR}/reports` | Reports |
| `SKP_SUBMISSIONS_DIR` | `${SKP_ARTIFACTS_DIR}/submissions` | Submission files |
| `SKP_MODELS_DIR` | `${SKP_ARTIFACTS_DIR}/models` | Packaged model releases |
| `SKP_CACHE_DIR` | `.cache` | Project preprocessing caches |
| `SKP_QUEUE_DIR` | `.state/queue` | Queue database, attempt logs and state |

Use the shared resolver in configs, preprocessing, notebooks, and release scripts:

```python
from skp.paths import project_path

images = project_path("SKP_SOURCE_DATA_DIR", "images")
annotations = project_path("SKP_GENERATED_DATA_DIR", "train.csv")
report = project_path("SKP_REPORTS_DIR", "scores.csv")
```

The helper returns an absolute `Path`; use `str(...)` for config fields that
expect strings. Dataset-relative filenames and run/config/fold subdirectories
remain explicit in code. Add project-specific roots to both `.env` and
`.env.example` when needed. Artifact/cache roots are conventions for project
scripts. Tool environments and caches have separate, optional settings below.

With an installed wheel outside the source checkout, export an absolute
`SKP_PROJECT_ROOT` before invocation. This selects the project's `.env` and anchors
relative paths; do not put `SKP_PROJECT_ROOT` inside `.env` itself.
Python dotenv loading does not export variables into your shell. Shell examples
should resolve paths with `project_path` (as in `QUICK_START.md`) and quote them.

Initialized training requires `cfg.save_dir` under the experiment root and dataset
paths under source/generated roots. Queue `--root` is a separate explicit
override; all clients must agree. Derive config paths from environment roots.
Dry-run diagnostics still use disposable system temporary storage. MLflow server
artifact storage is controlled by the server, independently of client run paths.
Existing files are not moved. To reuse an old queue, set `SKP_QUEUE_DIR` to its
existing location; all clients of a host scheduler must use the same directory.

## Tool environments and caches

Use the dependency-free `./skp-env` launcher for setup and execution. It reads
storage variables before starting uv, so even the first environment creation
uses your selected locations. Initialization/inventory checks require Python 3.11+; the source launcher can
find an already-installed compatible interpreter through uv. Commands execute from the selected project
root. It does not activate an environment or source shell code. It loads only
supported directory variables, not arbitrary credentials from `.env`, and its
path report excludes secrets. Custom scripts needing other dotenv settings must
load them explicitly.

```bash
./skp-init
./skp-env --show-paths
./skp-env uv run skp-train my_config --accelerator cuda
./skp-env uv run python analysis.py
```

Optional settings are listed as commented examples in `.env.example` and `.env`.
Leave them commented to preserve the tool's own defaults and configuration;
uncomment only the locations you want to pin. Exported variables take precedence.
An empty assignment is an error; comment it out to use the default. Paths support
`~`, `${HOME}`, references to other listed directory variables, quoted spaces,
and absolute external-disk locations. Relative paths resolve against the project
root. Directory assignments must be single-line; shell expressions are not run.

| Settings | What they control |
|---|---|
| `UV_PROJECT_ENVIRONMENT` | Project virtualenv (uv normally uses `.venv`) |
| `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR` | uv package cache and managed Python installations |
| `UV_TOOL_DIR`, `UV_TOOL_BIN_DIR` | uv tool environments and executables |
| `XDG_CACHE_HOME`, `PIP_CACHE_DIR` | XDG-aware caches and pip's cache |
| `HF_HOME`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `HF_ASSETS_CACHE`, `HF_XET_CACHE` | Hugging Face storage and specific caches |
| `TORCH_HOME`, `TORCH_EXTENSIONS_DIR` | PyTorch hub weights and compiled extensions |
| `MPLCONFIGDIR` | Matplotlib configuration/cache directory |
| `CONDA_ENVS_PATH`, `CONDA_PKGS_DIRS` | Conda named environments and package caches |

`--show-paths` reports explicit resolved settings and marks unset tool variables
as tool defaults; it does not guess paths affected by external tool configuration.
To inspect effective uv locations (including its own config files), use these
read-only commands. Avoid `uv run` as an inspection shortcut: it may create or
synchronize an environment.

```bash
./skp-env uv cache dir
./skp-env uv python dir
./skp-env uv tool dir
```

For Conda use `./skp-env conda info --json`. An explicit `conda create --prefix`
or tool CLI path flag can override environment settings; record that override.
These settings do not move Conda's base installation or existing environments,
Python installs, or caches. An external virtualenv path must be unique to this
project. Do not replace an existing environment just to adopt these settings.

The installed `skp-train` and `skp-curves` entry points apply storage settings
before importing their dependencies. After updating entry points or dependencies, use `./skp-init --sync` to
regenerate them and refresh the inventory. For notebooks, direct module execution, and
custom scripts, start the interpreter through `./skp-env` so cache settings are
available before the first library import. A running notebook needs a restart
when import-time cache settings change. Plain `uv sync` cannot use settings that
only exist in `.env`; use the launcher or export them before invoking uv.

See the official [uv storage reference](https://docs.astral.sh/uv/reference/storage/),
[Hugging Face environment settings](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables),
and [Conda settings](https://docs.conda.io/projects/conda/en/stable/user-guide/configuration/settings.html).

## Environment Strategy

For an initialized project, edit dependency declarations and use
`./skp-init --sync` to update the environment and inventory together. Add optional
groups with `./skp-init --group medical`. Direct `uv add`/`uv sync` can change the
recorded dependency files and requires a subsequent initializer sync before runs.


Each experiment should own its own uv environment and lockfile. Start from the
template dependency groups, then add project-specific packages in the experiment
repo:

```bash
./skp-init --sync
./skp-init --group medical
```

Use dependency groups to avoid making every project install every optional
stack:

- `dev`: tests and linting.
- `train`: core training stack.
- `medical`: MONAI/DICOM-related tooling.
- `video`: optional video backbones.
- `wds`: WebDataset support.

If a dependency is broadly useful for future experiments, add it to the template
and document why in `DECISIONS.md`. If it is only needed for one project, keep it
in that project's `pyproject.toml`.

The core training environment is pinned to the official PyTorch CUDA 12.4 wheel
family: `torch==2.6.0+cu124` and `torchvision==0.21.0+cu124`. The uv source
mapping uses the PyTorch CUDA 12.4 index only for those packages; everything
else resolves from PyPI.

CUDA runs preserve exported library paths and NCCL settings. On GCP images
that need socket defaults, opt in explicitly:

```bash
SKP_ENV_PROFILE=gcp_socket ./skp-env uv run skp-train ...
```

This sets `NCCL_NET=Socket` and `NCCL_SOCKET_IFNAME=ens` only when unset.
`GCP_NCCL_SOCKET_HACK_DISABLE=1` disables the profile. No profile removes
`LD_LIBRARY_PATH`.

## MLflow Launch Safety

MLflow tracking is fail-closed. Before generating the run directory or
initializing training, `skp-train`:

1. resolves `cfg.mlflow_tracking_uri` or `MLFLOW_TRACKING_URI` (the workstation
   example uses `http://127.0.0.1:5001`);
2. rejects missing, file-based, and SQLite tracking as implicit local storage;
3. queries non-local backends through the MLflow client; and
4. aborts if the backend is unreachable.

Start or repair the tracking server before retrying. If local tracking is
deliberately acceptable for one launch, authorize it explicitly:

```bash
./skp-env uv run skp-train my_config ... --allow_local_mlflow
```

If a remote URI is configured but unreachable, that flag uses an explicit local
fallback under the experiment save directory and emits a prominent warning.
The flag is intentionally CLI-only so permission does not silently persist into
future runs. `--dry_run` remains an explicitly local temporary diagnostic mode.

## Updating The Template From A Project

Most useful template improvements are discovered during real experiments. The
cleanest way to send them back is to keep the template as an upstream remote in
each project.

Suggested remote layout inside an experiment repo:

```bash
git remote -v
# origin    <project repo>
# template  <SKPv2 template repo>
```

When you fix something reusable in a project:

1. Decide whether it is template-worthy. Good candidates are bug fixes,
   reusable datasets/tasks/losses/metrics, docs, tests, and dependency cleanup.
   Project-specific configs, labels, paths, private data logic, and competition
   tricks should usually stay in the project.
2. Put reusable changes on a small branch, separated from experiment-specific
   work when possible.
3. Cherry-pick or patch that branch into the SKPv2 template repo.
4. Add or update tests in the template.
5. Record the reusable template/framework decision in `DECISIONS.md`. Do not
   put the downstream project's modeling decisions there; those belong in that
   project's `docs/DECISION_LOG.md`.
6. Pull the template changes back into active projects when useful.

For small useful changes that are not urgent, write a short note in
`TEMPLATE_BACKLOG.md` instead of pushing a tiny template commit immediately.
Batch those items into a periodic template update once a few have accumulated
or once one becomes important for active work.

Useful commands:

```bash
# In the experiment repo, inspect reusable commits.
git log --oneline

# In the SKPv2 template repo, bring over a reusable fix.
git cherry-pick <commit-sha>

# In an experiment repo, pull template improvements back in.
git fetch template
git merge template/main
```

If a change mixes reusable and project-specific edits, prefer making a clean
patch manually in the template rather than cherry-picking the whole commit.

When several experiment repos are active at the same time, treat the SKPv2
template repo as the single source of truth for reusable framework code. Each
project can move at its own pace:

```bash
# In a project repo, pull the latest reusable template changes when ready.
git fetch template
git merge template/main
```

Do not automatically push every project fix back into the template. First decide
whether the change is broadly reusable, then port it back intentionally with a
small commit, tests, and a `DECISIONS.md` note when the change affects project
direction.

There is intentionally no built-in `update-template` command yet. Git already
handles fetches, merges, cherry-picks, and patches well, and template updates
often require human judgment about whether code is reusable or project-specific.
A future helper command may be useful if it stays thin, for example to inspect
template drift or generate a patch, but it should not hide merge decisions.

## Project Layout

```text
src/skp/
  callbacks/      Lightning callbacks: EMA, MLflow system monitor, GPU stats.
  configs/        Strict Python configs, defaults, and starter templates.
  datasets/       Reusable dataset classes plus copy/paste templates.
  losses/         Core classification, segmentation, combined, and optional MONAI losses.
  metrics/        Explicit custom metric implementations.
  models/         Classification, segmentation, pretraining, decoders, and templates.
  optim/          Optimizer construction, parameter groups, LR schedulers.
  tasks/          LightningModule wrappers and training dataloader/sampler policy.
  toolbox/        Optional analysis/preprocessing utilities outside the core train path.
  search.py       Lightweight built-in Halton-style hyperparameter search helpers.
  runners.py      Optional progressive-resize and hyperparameter-sweep runners.
  train.py        Main training entry point.
```

## Config Philosophy

Configs are strict namespaces. Accessing a missing attribute raises
`AttributeError`; optional values should use `cfg.get("name", default)`.

The normal pattern is:

```python
from skp.configs import Config
from skp.configs.defaults import runtime_defaults, dataloader_defaults

cfg = Config()
runtime_defaults(cfg)
dataloader_defaults(cfg)

cfg.project = "my_experiment"
cfg.task = "classification"
cfg.model = "classification.net2d"
cfg.dataset = "simple2d"
cfg.split_column = "fold"
cfg.fold = 0
```

Defaults are applied first, and experiment-specific overrides are written below.
This keeps templates compact while avoiding silent `None` values for forgotten
settings. Field explanations live in `CONFIG_FIELD_DOCS` inside
`src/skp/configs/defaults.py`.

Core config groups:

- `runtime_defaults`: save paths, MLflow, checkpointing, EMA, debug/profile flags.
- `dataloader_defaults`: worker counts, samplers, WebDataset toggles, inference transforms.
- `classification_2d_defaults`: backbone loading, pooling, MixUp, sampling columns.
- `segmentation_2d_defaults`: decoder options, deep supervision, sliding-window validation.
- `cls_seg_2d_defaults`: joint segmentation/classification extras.
- `segmentation_3d_defaults`: 3D decoder/backbone options, stochastic heads, MONAI mixing.

## Dataset Splits

Every train/val/test dataset config must explicitly set `cfg.split_column`.
Inference mode reads the full annotation file and does not require a split.

For k-fold training, point `cfg.split_column` at the fold column and set the held
out fold:

```python
cfg.split_column = "fold"
cfg.fold = 0
```

SKPv2 trains on rows where `fold != cfg.fold`; validation and test modes use
rows where `fold == cfg.fold`.

For fixed splits, define mutually exclusive values for each mode:

```python
cfg.split_column = "split"
cfg.train_split_values = "train"
cfg.val_split_values = ["val", "valid"]
cfg.test_split_values = "test"
```

The split helper raises clear errors if the split column is missing, fixed split
values overlap, a fixed split mode is not defined, or a selected subset is empty.

## Starter Configs

Available templates:

- `classification_2d.py`
- `segmentation_2d.py`
- `cls_seg_2d.py`
- `segmentation_3d.py`

They are intentionally plain Python files. Copy one, rename it, and edit it
directly. Dataset and model templates also exist under `datasets/templates`,
`models/templates`, `losses/templates`, and `metrics/templates`.

## Training Flow

`skp.train` performs the main orchestration:

1. Parse CLI args and config overrides.
2. Import `skp.configs.<config_name>.cfg`.
3. Build model, loss, datasets, optimizer, scheduler, metrics, and task.
4. Build a Lightning `Trainer`.
5. Train, checkpoint, symlink `best.ckpt`, and save EMA weights if enabled.

Task files are LightningModule wrappers. Datasets define sample loading; tasks
own training-time policy such as samplers and dataloader construction. This is
why `samplers.py` lives under `tasks/`.

## Slice-Wise 3D MIL

`classification.mil_3d` supports volume-level supervision when slice labels are
not available. It expects `batch["x"]` in `(B, C, D, H, W)` format, where `D`
is the slice axis and `C` may contain multiple adjacent slices. A shared 2D timm
backbone encodes each slice, a linear head produces per-slice class logits, and
Log-Sum-Exp pooling produces the volume logits used by the standard
classification task.

```python
cfg.model = "classification.mil_3d"
cfg.num_input_channels = 3
cfg.num_classes = 4
cfg.mil_pool_temperature = 1.0
cfg.mil_pool_normalize = True
```

The model always returns volume-level `logits` and pseudolabel-ready
`slice_logits` with shape `(B, D, num_classes)`. Pass a boolean `(B, D)` tensor
as `batch["mask"]` for padded variable-length volumes. Set
`return_features=True` to also receive `slice_features`.

Length-normalized Log-Mean-Exp is the default because raw Log-Sum-Exp shifts
volume logits as the number of valid slices changes. Set
`cfg.mil_pool_normalize = False` when raw Log-Sum-Exp is explicitly desired.

## CLI Overrides

Unknown CLI args are interpreted as config overrides:

```bash
./skp-env uv run skp-train my_config --optimizer_params.lr 1e-4 --batch_size 16
```

Nested dictionary keys use dot notation for CLI overrides. Built-in sweeps use
double underscores for nested dictionaries, for example
`optimizer_params__lr`.

## Logging And Outputs

MLflow is the only experiment logger. Each config must explicitly set
`cfg.project`, which becomes the MLflow experiment name. This avoids cloned
projects silently logging every run to a generic template experiment.

Remote tracking can be configured with environment variables, either exported in
the shell or loaded from a local `.env` file:

```bash
test -e .env || cp .env.example .env
# Edit .env with MLFLOW_TRACKING_URI and credentials when needed.
```

By default, local outputs are written under:

```text
${SKP_EXPERIMENTS_DIR}/<config_name>/<run_id>/fold<fold>/
```

Run IDs use the human-readable `petname` format `<word>-<word>-<4digit_int>`,
for example `silver-lake-0427`. MLflow run names use
`<config_name>/<run_id>` so shared experiments can be scanned by config.
Fixed-split runs without `cfg.fold` use:

```text
${SKP_EXPERIMENTS_DIR}/<config_name>/<run_id>/fixed_split/
```

Checkpoints are saved under `checkpoints/`, with `best.ckpt` symlinked to the
best monitored checkpoint.

## Optional Features

MONAI is optional and only required when enabling MONAI-backed losses,
3D MixUp/CutMix, or sliding-window inference.

WebDataset is optional and only imported when `cfg.wds = True`.

DICOM utilities live under `skp.toolbox.dicom` and lazily require `pydicom`.
`dicomsdl` is supported as an optional faster backend when installed.

Progressive resizing and built-in hyperparameter sweeps are available but live
outside the main training path in `skp.runners`.

To build every supported optional path into the environment, run:

```bash
./skp-init --group medical --group video --group wds
```

## Hyperparameter Sweeps

Set `cfg.hyperparameter_sweep` to enable the lightweight built-in runner:

```python
cfg.hyperparameter_sweep = {
    "num_trials": 8,
    "optimizer_params__lr": {"min": 1e-5, "max": 1e-3, "scaling": "log"},
    "batch_size": {"feasible_points": [8, 16, 32]},
}
```

This is intentionally simple. For large distributed tuning jobs, prefer an
external orchestrator and pass CLI overrides into `skp-train`.

## Tests

Run:

```bash
./skp-env uv run pytest
```

The current tests cover strict configs, default docs, dataset helpers, search
generation, schedulers, samplers/dataloaders, task base behavior, and toolbox
array helpers. GPU training integration tests are not included yet.

## Development Notes

- Keep experiment-specific files out of the reusable core.
- Prefer copyable templates over deep inheritance.
- Use `cfg.get(...)` only for genuinely optional settings.
- Keep MONAI, WebDataset, pydicom, and dicomsdl optional.
- Record shared cleanup decisions in `DECISIONS.md`.


## Correctness and migration contracts

See [the migration guide](docs/UPSTREAM_MIGRATION.md) for EMA checkpoint/resume
semantics, exact validation and prediction export, explicit loss denominators,
optional provenance tools, group sampling, MIL pooling/chunking and `skp-curves`.
The repository-local `$template-review` skill audits downstream launch paths and
produces classified migration findings without modifying source by default.

For a comprehensive implementation or pre-commit review, use
`$deep-review`. It checks contracts, consumers,
failure paths and final verification within one request, with a fresh-context
reviewer when available. Example: “Use $deep-review to review and fix this change,
complete all review passes, then prepare the commit.”

For storage reclamation, use
`$experiment-cleanup`. It inventories
experiments, results and deployment dependencies, establishes a small justified
keep set, and proposes removing the other checkpoints while preserving configs
sufficient for approximate reproduction; exact historical
code is not required. No experiment artifacts are changed
without explicit approval of the versioned proposal and selected actions.

For model release preparation, use
`$model-upload`. It proposes Hugging Face
publication or private-local packaging and stops for explicit review and approval
before making changes. After approval, it covers checkpoint provenance, payload
inventories, licensing, inference/fine-tuning access, and verification. Model
cards lead with inference instructions and compact source/reproduction links;
detailed training and fine-tuning remain easy to find later. Preparation approval
does not authorize publication; private-local releases have the same approval gate.

## Best and final validation predictions

With `cfg.prediction_export=True`, compatible classification tasks save per-evaluation
archives and, after fit, evaluate both saved checkpoints into
`<split>/predictions/validation_predictions_best.npz` and
`validation_predictions_final.npz`. Final means the latest saved training endpoint,
including an endpoint outside the normal validation cadence. Both files are written
even when best and final coincide. This adds two validation passes after training.

Archives contain sample IDs, predictions, targets, and embedded metadata identifying
checkpoint role/path, epoch, completed epochs, optimizer step, weight variant,
target order and data provenance. Exports retain the validated checkpoint's raw/EMA
weights and disable tracker logging during re-evaluation to preserve training history.
Export failure prevents the run from being reported as successfully exported; missing
checkpoints are errors. The feature remains opt-in for tasks/datasets satisfying the
existing prediction-export contract.
