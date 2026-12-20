"""Dependency-free storage configuration, usable before uv creates an environment."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shlex


DIRECTORY_DEFAULTS = {
    "SKP_DATA_DIR": "data",
    "SKP_SOURCE_DATA_DIR": "${SKP_DATA_DIR}/raw",
    "SKP_GENERATED_DATA_DIR": "${SKP_DATA_DIR}/processed",
    "SKP_EXPERIMENTS_DIR": "experiments",
    "SKP_ARTIFACTS_DIR": "artifacts",
    "SKP_PREDICTIONS_DIR": "${SKP_ARTIFACTS_DIR}/predictions",
    "SKP_REPORTS_DIR": "${SKP_ARTIFACTS_DIR}/reports",
    "SKP_SUBMISSIONS_DIR": "${SKP_ARTIFACTS_DIR}/submissions",
    "SKP_MODELS_DIR": "${SKP_ARTIFACTS_DIR}/models",
    "SKP_CACHE_DIR": ".cache",
    "SKP_QUEUE_DIR": ".state/queue",
}
# Unset native variables remain unset: the tools retain their own defaults.
TOOL_DIRECTORIES = (
    "UV_PROJECT_ENVIRONMENT",
    "UV_CACHE_DIR",
    "UV_PYTHON_INSTALL_DIR",
    "UV_TOOL_DIR",
    "UV_TOOL_BIN_DIR",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_CONFIG_HOME",
    "TMPDIR",
    "PIP_CACHE_DIR",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_DATASETS_CACHE",
    "HF_ASSETS_CACHE",
    "HF_XET_CACHE",
    "TORCH_HOME",
    "TORCH_EXTENSIONS_DIR",
    "MPLCONFIGDIR",
    "CONDA_ENVS_PATH",
    "CONDA_PKGS_DIRS",
)
# Conda uses different separators for its two directory lists.
PATH_LIST_SEPARATORS = {"CONDA_ENVS_PATH": os.pathsep, "CONDA_PKGS_DIRS": ","}
VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def project_root() -> Path:
    """Resolve the exported project root or this source checkout, never cwd."""
    value = os.environ.get("SKP_PROJECT_ROOT")
    if value is not None:
        root = Path(value).expanduser()
        if not value.strip() or not root.is_absolute():
            raise ValueError("SKP_PROJECT_ROOT must be an absolute directory path")
    else:
        root = Path(__file__).resolve().parents[2]
        if not (root / "pyproject.toml").is_file():
            raise ValueError("Set SKP_PROJECT_ROOT to the absolute project directory")
    if not root.is_dir():
        raise ValueError(f"Project directory does not exist: {root}")
    return root.resolve()


def storage_settings(root: Path, filename: str = ".env") -> dict[str, str]:
    """Read only directory assignments, without evaluating shell code.

    Directory values support one line, optional quotes, comments, ~, and ${VAR}.
    Other dotenv settings (including credentials) are left to python-dotenv.
    """
    env_file = root / filename
    if not env_file.exists():
        return {}
    settings = {}
    names = set(DIRECTORY_DEFAULTS) | set(TOOL_DIRECTORIES)
    for number, line in enumerate(env_file.read_text().splitlines(), 1):
        match = re.match(
            r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", line
        )
        if not match:
            continue
        name, value = match.groups()
        if name == "SKP_PROJECT_ROOT":
            raise ValueError(
                "Export SKP_PROJECT_ROOT before launch; do not set it in .env"
            )
        if name not in names:
            continue
        if name in settings:
            raise ValueError(
                f"Duplicate directory setting {name} at .env line {number}"
            )
        # Preserve spaces in unquoted dotenv paths, but honor quoted # characters.
        if value.startswith(("'", '"')):
            try:
                parts = shlex.split(value, comments=True, posix=True)
            except ValueError as error:
                raise ValueError(
                    f"Invalid directory setting {name} at line {number}"
                ) from error
            if len(parts) != 1:
                raise ValueError(f"Use a single quoted directory value for {name}")
            value = parts[0]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].strip()
        settings[name] = value
    return settings


def resolve_storage_environment(*, use_example: bool = False) -> dict[str, str]:
    """Return absolute configured paths without creating directories or changing env."""
    root = project_root()
    settings = storage_settings(root, ".env.example" if use_example else ".env")
    raw = {**DIRECTORY_DEFAULTS, **settings}
    names = set(DIRECTORY_DEFAULTS) | set(TOOL_DIRECTORIES)
    raw.update({name: os.environ[name] for name in names if name in os.environ})
    resolved = {}
    visiting = set()

    def resolve(name):
        if name in resolved:
            return resolved[name]
        if name in visiting:
            raise ValueError(f"Circular directory reference involving {name}")
        visiting.add(name)

        def substitute(match):
            key = match[1]
            if key in raw:
                return resolve(key)
            if key in os.environ:
                return os.environ[key]
            raise ValueError(f"Undefined {key} referenced by {name}")

        value = VARIABLE.sub(substitute, raw[name])
        if not value.strip() or "$" in value or "`" in value:
            raise ValueError(
                f"Set {name} to a nonempty directory; use ${{NAME}} references"
            )
        separator = PATH_LIST_SEPARATORS.get(name)
        values = value.split(separator) if separator else [value]
        paths = []
        for part in values:
            if not part.strip():
                raise ValueError(f"Empty directory in {name}")
            path = Path(part).expanduser()
            if not path.is_absolute():
                path = root / path
            for component in (path, *path.parents):
                if component.is_symlink() and not component.exists():
                    raise ValueError(f"Broken storage symlink in {name}: {component}")
            paths.append(str(path.resolve()))
        resolved[name] = (separator or "").join(paths)
        visiting.remove(name)
        return resolved[name]

    for name in raw:
        resolve(name)
    return resolved


def configure_storage_environment() -> dict[str, str]:
    """Apply paths atomically before launching tools or importing cache consumers."""
    paths = resolve_storage_environment()
    os.environ.update(paths)
    return paths


def ensure_python311():
    """Re-exec a source launcher with an existing uv-discovered Python if needed.

    No interpreter is downloaded and no environment is created by this step.
    """
    import subprocess
    import sys

    if sys.version_info >= (3, 11):
        return
    root = project_root()
    paths = resolve_storage_environment(use_example=not (root / ".env").exists())
    env = {**os.environ, **paths}
    result = subprocess.run(
        [
            "uv",
            "python",
            "find",
            "--no-project",
            "--system",
            "--no-python-downloads",
            ">=3.11",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode:
        raise ValueError(
            "Initialization requires Python 3.11+. Run skp-init with an existing 3.11+ interpreter"
        )
    os.execve(result.stdout.strip(), [result.stdout.strip(), *sys.argv], os.environ)
