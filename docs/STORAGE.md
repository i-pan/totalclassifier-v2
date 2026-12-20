# Initialize a project once, then use its recorded layout

After cloning, run:

```bash
./skp-init
```

This is the standard new-project setup command. It copies `.env.example` only if
`.env` is absent, resolves storage locations, creates the project directories,
synchronizes the uv environment with the `train` and `dev` groups, inspects the
installed interpreter and library caches, and writes `.state/storage.json`.
The inventory is local and Git-ignored. Initialization downloads dependencies;
it does not download a dataset, train a model, start MLflow, or start a queue.

To select external storage, edit `.env` before initialization. Keep native tool
variables commented when their own defaults are appropriate. Both home-directory
and external-disk paths are supported. An existing `.env` is never replaced.

```bash
./skp-init --plan     # Preview resolved project/uv locations; no writes or sync
./skp-init            # Initialize and record the resulting layout
./skp-init --check    # Check inventory, interpreter, filesystems and library caches
```

The commands require uv and Python 3.11+. If system `python3` is older, the source
launcher searches for an already-installed compatible interpreter through uv;
it never downloads one during that bootstrap search. If none exists, install
Python deliberately and invoke `skp-init` with it. This initializer supports
standalone POSIX projects; uv workspaces and centralized preview environments
are rejected rather than guessing which environment should be modified.

## What is established

| Destination | Default location or resolution |
|---|---|
| Source/downloaded data | `SKP_SOURCE_DATA_DIR`, `${SKP_DATA_DIR}/raw` |
| Generated annotations, converted images, features | `SKP_GENERATED_DATA_DIR`, `${SKP_DATA_DIR}/processed` |
| Experiment runs, checkpoints, per-run predictions/logs | `SKP_EXPERIMENTS_DIR`, `experiments` |
| Standalone predictions | `SKP_PREDICTIONS_DIR`, `${SKP_ARTIFACTS_DIR}/predictions` |
| Reports | `SKP_REPORTS_DIR`, `${SKP_ARTIFACTS_DIR}/reports` |
| Submissions | `SKP_SUBMISSIONS_DIR`, `${SKP_ARTIFACTS_DIR}/submissions` |
| Packaged models | `SKP_MODELS_DIR`, `${SKP_ARTIFACTS_DIR}/models` |
| Project preprocessing caches | `SKP_CACHE_DIR`, `.cache` |
| Queue state/attempts | `SKP_QUEUE_DIR`, `.state/queue` |
| Project virtualenv | `UV_PROJECT_ENVIRONMENT`, otherwise `.venv` |
| uv cache, managed Python installs, tools, tool executables | Queried from uv with configured overrides applied |
| Hugging Face, PyTorch and Matplotlib caches | Queried using the initialized project's interpreter |
| pip/Conda locations | Queried when those tools are available |
| Disposable temporary storage | Observed using the project's interpreter |
| Initialization status, inventory, prior inventories | Fixed local `.state/` control directory |
| Environment ownership / initialization lock | `.skp-project.json` inside the env / a recorded sibling `.ENV.skp-init.lock` |

`SKP_DATA_DIR=data` and `SKP_ARTIFACTS_DIR=artifacts` remain umbrella roots; their
children can be overridden independently. Changing `SKP_CACHE_DIR` does not
redirect native tool caches. The initializer does not force native defaults into
`.env`; the inventory records the effective results. Missing optional libraries
are recorded as not installed, not given guessed paths. The pre-sync plan labels
library cache inspection as pending; only the completed inventory contains the
post-install observations. Library inspection can create native cache/config
directories through the libraries' normal initialization behavior.

The input directory may initially be empty. Point it at existing data or download
into it explicitly when the dataset is known. Initialization preserves existing
source files and never places generated outputs inside the source root. It
rejects overlapping source/output/environment locations, including configured
native cache roots and observed library cache locations derived from defaults.
Explicit native directories are checked and created before
sync; observed library paths must honor configured overrides rather than silently
falling back to another directory. Existing read-only
source directories are permitted; source content is not modified.

MLflow server artifact storage remains server-managed. The inventory identifies
that boundary, not a guessed server filesystem path. The existing MLflow
preflight still applies before training.

## Day-to-day commands and verification

```bash
./skp-env uv run skp-train my_config --accelerator cuda
./skp-env uv run python preprocessing.py
./skp-env --check
```

For initialized projects, the launcher and installed training/analysis entry
points check the saved paths, relevant environment settings, filesystem device
identities, dependency-file fingerprints and interpreter identity before work.
Training also checks `cfg.save_dir` against the experiment root and `data_dir`,
`seg_data_dir`, and `annotations_file` against source/generated roots after config
and CLI overrides, again after run/split paths are constructed, and before task
construction so runner changes are checked too. Dry-run output may use disposable
temporary storage.

`--check` additionally re-queries installed library cache settings. Run it after
manual changes to installed packages or tool configuration. `--show-paths` still
shows the current environment configuration, including unset native variables;
use `.state/storage.json` for the complete initialized inventory. The initializer
records filesystem capacity at setup, not a permanent free-space guarantee.

Pre-existing projects with no initialization records remain compatible with
`skp-env`; they do not have inventory enforcement until initialized. New projects
must initialize first under [AGENTS.md](../AGENTS.md). Do not delete the inventory
to bypass a failed check. A partial/failed initialization is not a usable baseline.

The launcher runs commands from the project root, exports supported directory
variables before tool/library startup, and does not activate an environment or
export arbitrary credentials from `.env`. Custom scripts load their other dotenv
settings explicitly. Services need an absolute launcher path and the intended
project root. Queue argument arrays do not expand `${VAR}` automatically.
Notebooks need a fresh kernel after changing import-time cache variables.

## Intentional updates and existing projects

```bash
./skp-init --sync                  # Re-sync dependencies; retain recorded groups
./skp-init --group medical         # Add an optional dependency group and sync
./skp-init --locked                # On first init, require the existing lockfile
./skp-init --sync --locked         # Sync without changing the lockfile
```

The first sync defaults to `train` and `dev`; `--group` adds groups.
`--no-default-groups` explicitly selects only supplied groups. Initialization uses
`uv sync --inexact` to avoid removing unrelated installed packages; dependencies
may still be installed or updated. This is a mutating setup operation. A normal
repeat `./skp-init` verifies an unchanged successful setup without syncing again.

To change storage, edit `.env`, inspect `./skp-init --plan`, then run
`./skp-init --update-layout`. This accepts the reviewed destinations, creates
needed directories/environment, re-syncs, archives the old inventory under
`.state/storage-history/`, and records the new layout. It does **not** move or
delete the old files. Plan data migration separately; changing a path is not a
migration. Source files do not automatically appear at a new input location.

An existing valid but unowned environment requires `--adopt-existing-env` after
inspection. A valid environment is marked with its owning project after success;
another project cannot claim it. A common environment lock also prevents two
projects from creating the same environment concurrently. Broken interpreters or incomplete environments
are rejected even with adoption requested. Synchronization preserves an existing
valid interpreter; choose a new environment location for a Python upgrade. Do not delete or replace them as an
incidental repair. A failed setup leaves an explicit status in
`.state/initialization.json` and may leave partial directories or dependencies;
inspect before retrying. No complete inventory is published for a failed first
setup, and a failed re-sync blocks managed launches until repaired.

## Agent obligations and limits

Before the first setup, check intended mounts, existing files, capacity and active
consumers. A path on an absent mount can refer to the wrong filesystem; the
initializer reports the actual device and later detects device changes, but it
cannot infer which unmounted volume the user intended before the first baseline.
Writable sandbox roots are permissions, not instructions to store things there.
Do not choose a fallback disk or recreate an environment after a failed check.

Use `project_path` in code, keeping filenames relative to the recorded roots.
The quick start keeps downloaded images in source storage and writes annotations
into generated storage. A new project-specific root must be documented in both
environment files and explicitly resolved by its consuming code; it is not
inventoried automatically by the standard initializer.

Do not put machine-specific absolute paths or credentials in tracked docs. Record
variable names, rationale, and artifact-relative paths in project documentation;
keep the resolved inventory local. `.state/` is the fixed control-record exception
to configurable storage so changing a root cannot hide its previous baseline.

The inventory is not filesystem confinement. Explicit tool CLI flags, custom
`cache_dir` parameters, remote storage, extra datasets, or custom writers may
bypass it. Record and validate such extensions deliberately. Runtime cache probes
use the installed environment in an isolated Python process; custom import-path
injection is outside that probe. The launcher detects a changed `PYTHONPATH`,
but cannot guarantee what arbitrary injected code does.

Report initialized locations, checks, remaining limitations, active processes,
and whether anything was created, moved, committed, pushed, deployed, or launched.
