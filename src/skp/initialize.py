"""Project initialization and verification; bootstrap uses only the standard library."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib
import uuid

from skp.bootstrap import (
    DIRECTORY_DEFAULTS,
    TOOL_DIRECTORIES,
    PATH_LIST_SEPARATORS,
    project_root,
    resolve_storage_environment,
    storage_settings,
)

SCHEMA = 1
INVENTORY = Path(".state/storage.json")
AMBIENT_PATHS = (
    "HOME",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "HUGGINGFACE_HUB_CACHE",
    "HUGGINGFACE_ASSETS_CACHE",
    "PYTORCH_KERNEL_CACHE_PATH",
    "UV_CONFIG_FILE",
    "PYTHONPATH",
)
UV_QUERIES = {
    "UV_CACHE_DIR": ["cache", "dir"],
    "UV_PYTHON_INSTALL_DIR": ["python", "dir"],
    "UV_TOOL_DIR": ["tool", "dir"],
    "UV_TOOL_BIN_DIR": ["tool", "dir", "--bin"],
}


def _run(command, root, env, timeout=30):
    result = subprocess.run(
        command, cwd=root, env=env, text=True, capture_output=True, timeout=timeout
    )
    if result.returncode:
        # Tool diagnostics may contain private registry URLs; do not persist them.
        raise ValueError(
            f"Storage inspection failed: {Path(command[0]).name} "
            f"(exit {result.returncode}); inspect that tool locally"
        )
    return result.stdout.strip()


def _absolute(value, root):
    path = Path(value).expanduser()
    path = path if path.is_absolute() else root / path
    for component in (path, *path.parents):
        if component.is_symlink() and not component.exists():
            raise ValueError(f"Broken storage symlink: {component}")
    return str(path.resolve())


def _ancestor(path):
    while not path.exists():
        if path.is_symlink():
            raise ValueError(f"Broken storage symlink: {path}")
        path = path.parent
    if not path.is_dir():
        raise ValueError(f"Storage location is not a directory: {path}")
    return path


def _location(path):
    destination = Path(path)
    ancestor = _ancestor(destination)
    usage = shutil.disk_usage(ancestor)
    return {
        "path": path,
        "resolved_path": str(destination.resolve()),
        "exists": destination.exists(),
        "existing_ancestor": str(ancestor),
        "device": ancestor.stat().st_dev,
        "available_bytes": usage.free,
        "writable": os.access(ancestor, os.W_OK),
    }


def _native_directories(paths):
    """Expand all explicitly configured native roots, including directory lists."""
    directories = {}
    for name in TOOL_DIRECTORIES:
        if name not in paths:
            continue
        separator = PATH_LIST_SEPARATORS.get(name)
        values = paths[name].split(separator) if separator else [paths[name]]
        for index, value in enumerate(values):
            label = f"{name}[{index}]" if separator else name
            directories[label] = value
    return directories


def _check_native_separation(paths, native, environment):
    source = Path(paths["SKP_SOURCE_DATA_DIR"])
    # These are search/base directories, not exclusive tool-owned trees. For
    # example TMPDIR=/tmp may contain a temporary test checkout's source root.
    bases = {"XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "TMPDIR"}
    for label, value in native.items():
        candidate = Path(value)
        if (
            source == candidate
            or source in candidate.parents
            or (label not in bases and candidate in source.parents)
        ):
            raise ValueError(f"Source data overlaps native writable storage: {label}")
        if label != "UV_PROJECT_ENVIRONMENT" and (
            candidate == environment
            or environment in candidate.parents
            or (label not in bases and candidate in environment.parents)
        ):
            raise ValueError(f"Virtualenv overlaps native writable storage: {label}")


def _prepare_native_directories(plan):
    # Explicit native roots must be usable before tools can choose a fallback.
    # The virtualenv itself must be created by uv, not mkdir.
    for name, value in _native_directories(plan["configured_paths"]).items():
        if name != "UV_PROJECT_ENVIRONMENT":
            directory = Path(value)
            if not directory.is_dir():
                directory.mkdir(parents=True, exist_ok=True)


def _verify_runtime_overrides(plan, runtime):
    paths = plan["configured_paths"]
    libraries = runtime["libraries"]
    observed = {}
    for library in ("huggingface_hub", "datasets"):
        observed.update(libraries.get(library) or {})
    if libraries.get("matplotlib"):
        observed["MPLCONFIGDIR"] = libraries["matplotlib"]["cache"]
        if (
            "MPLCONFIGDIR" in paths
            and _absolute(libraries["matplotlib"]["config"], Path(plan["project_root"]))
            != paths["MPLCONFIGDIR"]
        ):
            raise ValueError("MPLCONFIGDIR was not honored by the library")
    if libraries.get("torch"):
        if "TORCH_HOME" in paths:
            expected = str(Path(paths["TORCH_HOME"]) / "hub")
            actual = _absolute(libraries["torch"]["hub"], Path(plan["project_root"]))
            if actual != _absolute(expected, Path(plan["project_root"])):
                raise ValueError("TORCH_HOME was not honored by the library")
        if libraries["torch"].get("extensions_base"):
            observed["TORCH_EXTENSIONS_DIR"] = libraries["torch"]["extensions_base"]
    if runtime.get("pip", {}).get("cache"):
        observed["PIP_CACHE_DIR"] = runtime["pip"]["cache"]
    observed["TMPDIR"] = runtime["temporary_directory"]
    for name, actual in observed.items():
        if (
            name in paths
            and _absolute(actual, Path(plan["project_root"])) != paths[name]
        ):
            raise ValueError(
                f"{name} was not honored; refusing an implicit storage fallback"
            )


def build_plan():
    root = project_root()
    if not (root / "pyproject.toml").is_file():
        raise ValueError("Project initialization requires pyproject.toml")
    # uv workspace selection can target a different environment. Require a standalone
    # clone rather than infer which workspace the user intended to initialize.
    for parent in (root, *root.parents):
        config = parent / "pyproject.toml"
        if config.is_file():
            data = tomllib.loads(config.read_text())
            if "workspace" in data.get("tool", {}).get("uv", {}):
                raise ValueError(
                    "skp-init requires a standalone project, not a uv workspace"
                )
    if (
        os.environ.get("UV_PROJECT")
        and Path(os.environ["UV_PROJECT"]).resolve() != root
    ):
        raise ValueError(
            "UV_PROJECT selects another project; correct it before initialization"
        )
    paths = resolve_storage_environment(use_example=not (root / ".env").exists())
    env = {**os.environ, **paths}
    uv = shutil.which("uv", path=env.get("PATH"))
    if uv is None:
        raise ValueError("uv must be installed before running skp-init")
    effective = {
        name: _absolute(_run([uv, *args], root, env), root)
        for name, args in UV_QUERIES.items()
    }
    effective["UV_PROJECT_ENVIRONMENT"] = _absolute(
        paths.get("UV_PROJECT_ENVIRONMENT", str(root / ".venv")), root
    )
    if "centralized-project-envs" in env.get("UV_PREVIEW_FEATURES", ""):
        raise ValueError(
            "Centralized uv project environments are not supported by skp-init"
        )
    source = Path(paths["SKP_SOURCE_DATA_DIR"])
    outputs = [
        Path(value)
        for key, value in paths.items()
        if key in DIRECTORY_DEFAULTS
        and key not in ("SKP_SOURCE_DATA_DIR", "SKP_DATA_DIR")
    ]
    environment = Path(effective["UV_PROJECT_ENVIRONMENT"])
    for destination in [*outputs, environment, root / ".state"]:
        if (
            source == destination
            or source in destination.parents
            or destination in source.parents
        ):
            raise ValueError(
                f"Source data must be separate from writable storage: {destination}"
            )
    if (
        environment == root
        or environment in root.parents
        or environment == root / "src"
    ):
        raise ValueError("The virtualenv must be a dedicated environment directory")
    for destination in outputs:
        if (
            environment == destination
            or environment in destination.parents
            or destination in environment.parents
        ):
            raise ValueError(
                f"Virtualenv overlaps project output storage: {destination}"
            )
    native = {**_native_directories(paths), **effective}
    _check_native_separation(paths, native, environment)
    locations = {
        key: _location(value)
        for key, value in paths.items()
        if key in DIRECTORY_DEFAULTS
    }
    locations.update({key: _location(value) for key, value in native.items()})
    settings = storage_settings(
        root, ".env" if (root / ".env").exists() else ".env.example"
    )
    origins = {
        key: "exported"
        if key in os.environ
        else ".env"
        if key in settings
        else "project default"
        for key in paths
    }
    origins.update(
        {
            key: origins.get(key, "uv effective default/configuration")
            for key in effective
        }
    )
    ambient = {key: os.environ.get(key) for key in AMBIENT_PATHS}
    return {
        "schema": SCHEMA,
        "project_root": str(root),
        "configured_paths": paths,
        "uv": effective,
        "uv_executable": uv,
        "origins": origins,
        "ambient_paths": ambient,
        "locations": locations,
        "runtime_caches": "Inspected with the project interpreter after sync",
        "control_records": {
            "inventory": str(root / INVENTORY),
            "environment_owner": str(environment / ".skp-project.json"),
            "environment_lock": str(
                environment.parent / f".{environment.name}.skp-init.lock"
            ),
        },
        "layout": {
            "run_checkpoints": paths["SKP_EXPERIMENTS_DIR"]
            + "/<config>/<run>/fold<fold>/checkpoints",
            "run_logs": paths["SKP_EXPERIMENTS_DIR"]
            + "/<config>/<run>/fold<fold>/training.log",
            "run_predictions": paths["SKP_EXPERIMENTS_DIR"]
            + "/<config>/<run>/fold<fold>/predictions",
            "mlflow_server_artifacts": "Server-managed; not relocated by project initialization",
        },
    }


def _fingerprints(root):
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        if (root / name).is_file()
        else None
        for name in ("pyproject.toml", "uv.lock", ".python-version")
    }


def _python(environment):
    return Path(environment) / "bin/python"


def _python_identity(environment):
    executable = _python(environment)
    stat = executable.stat()
    return {
        "target": str(executable.resolve()),
        "device": stat.st_dev,
        "inode": stat.st_ino,
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _runtime(plan):
    root = Path(plan["project_root"])
    env = {**os.environ, **plan["configured_paths"]}
    script = Path(__file__).with_name("storage_probe.py")
    runtime = json.loads(
        _run(
            [
                str(_python(plan["uv"]["UV_PROJECT_ENVIRONMENT"])),
                "-I",
                "-c",
                "import runpy,sys; runpy.run_path(sys.argv[1], run_name='__main__')",
                str(script),
            ],
            root,
            env,
            timeout=90,
        )
    )
    if Path(runtime["python"]["prefix"]).resolve() != Path(
        plan["uv"]["UV_PROJECT_ENVIRONMENT"]
    ):
        raise ValueError(
            "Selected interpreter does not belong to the planned environment"
        )
    if runtime["python"]["prefix"] == runtime["python"]["base_prefix"]:
        raise ValueError("Selected interpreter is not a virtual environment")
    conda = shutil.which("conda")
    if conda:
        info = json.loads(_run([conda, "info", "--json"], root, env))
        runtime["conda"] = {
            key: info.get(key) for key in ("envs_dirs", "pkgs_dirs", "root_prefix")
        }
    else:
        runtime["conda"] = {"status": "not installed/on PATH"}
    pip = subprocess.run(
        [
            str(_python(plan["uv"]["UV_PROJECT_ENVIRONMENT"])),
            "-m",
            "pip",
            "cache",
            "dir",
        ],
        cwd=root,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
    )
    runtime["pip"] = (
        {"cache": pip.stdout.strip()}
        if pip.returncode == 0
        else {"status": "not available"}
    )
    # tempfile selection is observed in the project interpreter, never guessed.
    runtime["temporary_directory"] = _run(
        [
            str(_python(plan["uv"]["UV_PROJECT_ENVIRONMENT"])),
            "-c",
            "import tempfile; print(tempfile.gettempdir())",
        ],
        root,
        env,
    )
    _verify_runtime_overrides(plan, runtime)
    # Validate observed tool-owned leaves too: XDG bases may legitimately contain
    # the project, but a derived cache must never become source data or the env.
    owned = {"libraries": runtime["libraries"], "pip": runtime["pip"]}
    conda = runtime["conda"]
    owned["conda"] = {
        key: conda[key] for key in ("envs_dirs", "pkgs_dirs") if key in conda
    }
    observed = {
        label: location["resolved_path"]
        for label, location in _runtime_locations(owned).items()
    }
    _check_native_separation(
        plan["configured_paths"], observed, Path(plan["uv"]["UV_PROJECT_ENVIRONMENT"])
    )
    return runtime


def _runtime_locations(runtime):
    locations = {}

    def visit(value, label):
        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, f"{label}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                visit(item, f"{label}.{index}")
        elif isinstance(value, str) and Path(value).is_absolute():
            locations[label] = _location(value)

    for key, value in runtime.items():
        if key != "python":
            visit(value, key)
    return locations


def _read_inventory(root):
    path = root / INVENTORY
    if not path.is_file():
        raise ValueError("Project has no storage inventory. Run ./skp-init first.")
    try:
        saved = json.loads(path.read_text())
        if saved["schema"] != SCHEMA or saved["status"] != "complete":
            raise ValueError("unsupported or incomplete inventory")
        for key in (
            "configured_paths",
            "uv",
            "ambient_paths",
            "locations",
            "fingerprints",
            "python_identity",
        ):
            if not isinstance(saved[key], dict):
                raise ValueError(f"invalid {key}")
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError(
            "Invalid storage inventory; inspect it before reinitializing"
        ) from error
    return saved


def _drift(saved, plan):
    changes = []
    for section in ("project_root", "configured_paths", "uv", "ambient_paths"):
        if saved.get(section) != plan.get(section):
            changes.append(section)
    for key, location in saved["locations"].items():
        if (
            key in plan["locations"]
            and location["device"] != plan["locations"][key]["device"]
        ):
            changes.append(f"filesystem:{key}")
    return changes


def verify_inventory(*, required=True, deep=False):
    root = project_root()
    if (
        not (root / INVENTORY).exists()
        and not required
        and not (root / ".state/initialization.json").exists()
    ):
        return None
    saved = _read_inventory(root)
    status_file = root / ".state/initialization.json"
    if (
        status_file.exists()
        and json.loads(status_file.read_text()).get("status") != "complete"
    ):
        raise ValueError(
            "Initialization is incomplete or failed; inspect and retry ./skp-init --sync"
        )
    plan = build_plan()
    changes = _drift(saved, plan)
    if saved["fingerprints"] != _fingerprints(root):
        changes.append("dependency files (run ./skp-init --sync)")
    if changes:
        raise ValueError(
            "Storage inventory differs: "
            + ", ".join(changes)
            + ". Inspect ./skp-init --plan; use --update-layout only for intended changes."
        )
    for key in DIRECTORY_DEFAULTS:
        if not Path(saved["configured_paths"][key]).is_dir():
            raise ValueError(f"Initialized storage directory is missing: {key}")
    try:
        if saved["python_identity"] != _python_identity(
            saved["uv"]["UV_PROJECT_ENVIRONMENT"]
        ):
            raise ValueError(
                "Initialized interpreter changed; inspect before running ./skp-init --sync"
            )
    except OSError as error:
        raise ValueError(
            "Initialized interpreter is missing or broken; repair it explicitly"
        ) from error
    for name, location in saved.get("runtime_locations", {}).items():
        current = _location(location["path"])
        if (
            current["device"] != location["device"]
            or current["resolved_path"] != location["resolved_path"]
        ):
            raise ValueError(f"Runtime storage filesystem/path changed: {name}")
    if deep and saved["runtime"] != _runtime(plan):
        raise ValueError(
            "Effective runtime cache/interpreter settings changed; inspect before reinitializing"
        )
    return saved


def validate_training_paths(cfg, *, dry_run=False, output_dir=None):
    """Prevent initialized training configs from silently bypassing agreed roots."""
    saved = verify_inventory(required=False)
    if saved is None:
        return
    paths = saved["configured_paths"]
    fields = {"save_dir": [paths["SKP_EXPERIMENTS_DIR"]]}
    if output_dir is not None:
        fields["split_save_dir"] = [paths["SKP_EXPERIMENTS_DIR"]]
    for field in ("data_dir", "seg_data_dir", "annotations_file"):
        fields[field] = [paths["SKP_SOURCE_DATA_DIR"], paths["SKP_GENERATED_DATA_DIR"]]
    for field, roots in fields.items():
        if field in ("save_dir", "split_save_dir") and dry_run:
            continue
        value = output_dir if field == "split_save_dir" else cfg.get(field)
        if value is None:
            continue
        candidate = Path(value).expanduser().resolve()
        if not any(
            candidate == Path(root) or Path(root) in candidate.parents for root in roots
        ):
            raise ValueError(
                f"cfg.{field} is outside the initialized storage roots. "
                "Use project_path or update .env and review ./skp-init --update-layout"
            )


def _atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".storage-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _validate_environment(plan, adopt):
    environment = Path(plan["uv"]["UV_PROJECT_ENVIRONMENT"])
    owner = environment / ".skp-project.json"
    if owner.exists():
        if json.loads(owner.read_text()).get("project_root") != plan["project_root"]:
            raise ValueError(
                "Virtualenv belongs to a different project; choose a unique location"
            )
    if environment.exists():
        if (
            not (environment / "pyvenv.cfg").is_file()
            or not _python(environment).is_file()
        ):
            raise ValueError(
                "Existing environment is incomplete/broken; refusing automatic replacement"
            )
        if not owner.exists() and not adopt:
            raise ValueError(
                "Existing environment is unowned. Inspect it, then use --adopt-existing-env to sync it"
            )
    elif environment.is_symlink():
        raise ValueError(
            "Existing virtualenv link is broken; refusing automatic replacement"
        )


def initialize(args):
    root = project_root()
    plan = build_plan()
    print(json.dumps(plan, indent=2, sort_keys=True), flush=True)
    if args.plan:
        return
    if args.check:
        verify_inventory(deep=True)
        print("Storage inventory and runtime locations verified.")
        return
    state = root / ".state"
    state.mkdir(exist_ok=True)
    with (state / "initialize.lock").open("a") as lock, ExitStack() as resources:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another initialization is running") from error
        saved = _read_inventory(root) if (root / INVENTORY).exists() else None
        if saved:
            changes = _drift(saved, plan)
            if changes and not args.update_layout:
                raise ValueError(
                    "Layout changed: "
                    + ", ".join(changes)
                    + ". Review --plan before explicitly using --update-layout"
                )
            if (
                not changes
                and not args.sync
                and not args.update_layout
                and not args.group
                and not args.no_default_groups
            ):
                verify_inventory(deep=True)
                print(
                    "Already initialized; no synchronization or relocation performed."
                )
                return
        _validate_environment(plan, args.adopt_existing_env)
        groups = (
            []
            if args.no_default_groups
            else saved["groups"]
            if saved
            else ["train", "dev"]
        )
        groups = list(dict.fromkeys([*groups, *(args.group or [])]))
        metadata = tomllib.loads((root / "pyproject.toml").read_text())
        missing = set(groups) - set(metadata.get("dependency-groups", {}))
        if missing:
            raise ValueError("Unknown dependency groups: " + ", ".join(sorted(missing)))
        for name, location in plan["locations"].items():
            # Existing input data may be read-only. Initialization never modifies it.
            if name in ("UV_TOOL_DIR", "UV_TOOL_BIN_DIR", "UV_PYTHON_INSTALL_DIR"):
                continue
            if name in ("SKP_SOURCE_DATA_DIR", "SKP_DATA_DIR") and location["exists"]:
                continue
            if not location["writable"]:
                raise ValueError(f"Storage destination is not writable: {name}")
        environment_lock_path = Path(plan["control_records"]["environment_lock"])
        environment_lock_path.parent.mkdir(parents=True, exist_ok=True)
        environment_lock = resources.enter_context(environment_lock_path.open("a"))
        try:
            fcntl.flock(environment_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another initializer is using this environment") from error
        # Different projects have different state locks; recheck ownership after
        # acquiring the common environment lock to close the first-creation race.
        _validate_environment(plan, args.adopt_existing_env)
        if not (root / ".env").exists():
            with (root / ".env").open("x") as stream:
                stream.write((root / ".env.example").read_text())
        status_file = state / "initialization.json"
        _atomic(status_file, {"status": "running", "plan": plan})
        try:
            _prepare_native_directories(plan)
            for name in DIRECTORY_DEFAULTS:
                directory = Path(plan["configured_paths"][name])
                if not directory.is_dir():
                    directory.mkdir(parents=True, exist_ok=True)
            env = {
                **os.environ,
                **plan["configured_paths"],
                "UV_PROJECT_ENVIRONMENT": plan["uv"]["UV_PROJECT_ENVIRONMENT"],
            }
            command = [
                plan["uv_executable"],
                "sync",
                "--inexact",
                "--no-default-groups",
            ]
            for group in groups:
                command += ["--group", group]
            existing_python = _python(plan["uv"]["UV_PROJECT_ENVIRONMENT"])
            if existing_python.exists():
                if args.python:
                    selected = _run(
                        [
                            plan["uv_executable"],
                            "python",
                            "find",
                            "--no-project",
                            "--no-python-downloads",
                            args.python,
                        ],
                        root,
                        env,
                    )
                    if Path(selected).resolve() != existing_python.resolve():
                        raise ValueError(
                            "Interpreter replacement is not implicit. Select a new UV_PROJECT_ENVIRONMENT for an upgrade"
                        )
                command += ["--python", str(existing_python)]
            elif args.python:
                command += ["--python", args.python]
            if args.offline:
                command += ["--offline", "--no-python-downloads"]
            if args.locked:
                command.append("--locked")
            result = subprocess.run(command, cwd=root, env=env)
            if result.returncode:
                raise ValueError(
                    f"uv sync failed (exit {result.returncode}); no complete inventory was written"
                )
            runtime = _runtime(plan)
            _atomic(
                Path(plan["uv"]["UV_PROJECT_ENVIRONMENT"]) / ".skp-project.json",
                {"project_root": str(root)},
            )
            completed = {
                **build_plan(),
                "status": "complete",
                "initialized_at": datetime.now(timezone.utc).isoformat(),
                "groups": groups,
                "runtime": runtime,
                "runtime_locations": _runtime_locations(runtime),
                "fingerprints": _fingerprints(root),
                "python_identity": _python_identity(
                    plan["uv"]["UV_PROJECT_ENVIRONMENT"]
                ),
            }
            if _drift(plan, completed):
                raise ValueError(
                    "Storage changed during initialization; refusing to record success"
                )
            if saved:
                _atomic(state / "storage-history" / f"{uuid.uuid4().hex}.json", saved)
            _atomic(root / INVENTORY, completed)
            _atomic(
                status_file, {"status": "complete", "inventory": str(root / INVENTORY)}
            )
            print(json.dumps({"runtime": runtime}, indent=2, sort_keys=True))
            print(f"Initialized. Inventory: {root / INVENTORY}")
        except (Exception, KeyboardInterrupt):
            _atomic(
                status_file,
                {
                    "status": "failed",
                    "plan": plan,
                    "note": "Partial directories/environment may remain; inspect before retrying.",
                },
            )
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan", action="store_true", help="Preview locations without writing"
    )
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify saved paths and installed library caches",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Synchronize dependencies in an initialized project",
    )
    parser.add_argument(
        "--update-layout",
        action="store_true",
        help="Accept reviewed path changes; never move old files",
    )
    parser.add_argument(
        "--adopt-existing-env",
        action="store_true",
        help="Allow synchronization of an existing valid unowned env",
    )
    parser.add_argument(
        "--group",
        action="append",
        help="Additional dependency group (defaults include train and dev)",
    )
    parser.add_argument(
        "--no-default-groups",
        action="store_true",
        help="Omit train/dev; install only explicit groups",
    )
    parser.add_argument("--python", help="Interpreter selection passed to uv sync")
    parser.add_argument(
        "--locked",
        action="store_true",
        help="Require the existing uv.lock to remain unchanged",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use cached dependencies; disable Python downloads",
    )
    args = parser.parse_args(argv)
    try:
        initialize(args)
    except (ValueError, OSError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"skp-init: {error}\n")
