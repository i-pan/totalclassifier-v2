import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from skp.bootstrap import (
    DIRECTORY_DEFAULTS,
    TOOL_DIRECTORIES,
    resolve_storage_environment,
)

LAUNCHER = Path(__file__).resolve().parents[1] / "skp-env"


@pytest.fixture
def storage_project(tmp_path, monkeypatch):
    root = tmp_path / "project with spaces"
    root.mkdir()
    monkeypatch.setenv("SKP_PROJECT_ROOT", str(root))
    for name in (*DIRECTORY_DEFAULTS, *TOOL_DIRECTORIES):
        monkeypatch.delenv(name, raising=False)
    return root


def launch(*args, **kwargs):
    return subprocess.run(
        [sys.executable, str(LAUNCHER), *args],
        capture_output=True,
        text=True,
        timeout=30,
        **kwargs,
    )


def test_native_defaults_remain_unset_and_report_omits_secrets(storage_project):
    (storage_project / ".env").write_text("MLFLOW_TRACKING_PASSWORD=secret-value\n")
    # -S proves the bootstrap needs no site packages, including python-dotenv.
    result = subprocess.run(
        [sys.executable, "-S", str(LAUNCHER), "--show-paths"],
        capture_output=True,
        text=True,
        check=True,
    )
    report = json.loads(result.stdout)
    assert all(report[name] == "<tool default: unset>" for name in TOOL_DIRECTORIES)
    assert "secret-value" not in result.stdout
    assert not any(name in os.environ for name in TOOL_DIRECTORIES)
    assert list(storage_project.iterdir()) == [storage_project / ".env"]


def test_expansion_external_overrides_and_conda_lists(
    storage_project, monkeypatch, tmp_path
):
    (storage_project / ".env").write_text(
        'UV_CACHE_DIR="cache with spaces" # comment\n'
        "HF_HOME=${UV_CACHE_DIR}/hf\n"
        'TORCH_HOME="~/torch # cache"\n'
        "CONDA_ENVS_PATH=env-one:env-two\n"
        "CONDA_PKGS_DIRS=pkgs-one,pkgs-two\n"
    )
    external = tmp_path / "external disk"
    monkeypatch.setenv("UV_CACHE_DIR", str(external))
    paths = resolve_storage_environment()
    assert paths["UV_CACHE_DIR"] == str(external)
    assert paths["HF_HOME"] == str(external / "hf")
    assert paths["TORCH_HOME"] == str(Path.home() / "torch # cache")
    assert paths["CONDA_ENVS_PATH"] == os.pathsep.join(
        str(storage_project / name) for name in ("env-one", "env-two")
    )
    assert paths["CONDA_PKGS_DIRS"] == ",".join(
        str(storage_project / name) for name in ("pkgs-one", "pkgs-two")
    )
    assert not external.exists()


@pytest.mark.parametrize(
    "setting",
    [
        "UV_CACHE_DIR=",
        "UV_CACHE_DIR=${UNKNOWN}/uv",
        "UV_CACHE_DIR=${HF_HOME}\nHF_HOME=${UV_CACHE_DIR}",
        "UV_CACHE_DIR=$(touch should-not-exist)",
        "UV_CACHE_DIR=first\nUV_CACHE_DIR=second",
    ],
)
def test_invalid_settings_fail_before_command_execution(storage_project, setting):
    (storage_project / ".env").write_text(setting + "\n")
    result = launch(sys.executable, "-c", "raise AssertionError('command executed')")
    assert result.returncode == 1
    assert "command executed" not in result.stderr
    assert not (storage_project / "should-not-exist").exists()


def test_launcher_passes_args_cwd_exit_and_import_time_cache(storage_project, tmp_path):
    hub = tmp_path / "external hub"
    (storage_project / ".env").write_text(f'HF_HUB_CACHE="{hub}"\n')
    result = launch(
        sys.executable,
        "-c",
        "import os,sys; from huggingface_hub import constants; "
        "print(constants.HF_HUB_CACHE); print(os.getcwd()); print(sys.argv[1]); "
        "sys.exit(7)",
        "literal argument with spaces",
        cwd=tmp_path,
    )
    assert result.returncode == 7, result.stderr
    assert result.stdout.splitlines() == [
        str(hub),
        str(storage_project),
        "literal argument with spaces",
    ]
    assert not hub.exists()


def test_uv_creates_environment_at_configured_location(storage_project, tmp_path):
    uv = shutil.which("uv")
    if not uv:
        pytest.skip("uv is not installed")
    (storage_project / "pyproject.toml").write_text(
        '[project]\nname="bootstrap-test"\nversion="0.0.0"\n'
        'requires-python=">=3.11"\ndependencies=[]\n[tool.uv]\npackage=false\n'
    )
    environment = tmp_path / "external environment"
    cache = tmp_path / "external cache"
    (storage_project / ".env").write_text(
        f'UV_PROJECT_ENVIRONMENT="{environment}"\nUV_CACHE_DIR="{cache}"\n'
    )
    result = launch(
        uv, "sync", "--offline", "--no-python-downloads", "--python", sys.executable
    )
    assert result.returncode == 0, result.stderr
    assert (environment / "pyvenv.cfg").is_file()
    assert not (storage_project / ".venv").exists()
    result = launch(uv, "cache", "dir")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(cache)


def test_console_entrypoint_sets_cache_before_training_import(storage_project):
    (storage_project / ".env").write_text("HF_HOME=model-cache\n")
    code = """
import builtins, os
from skp.cli import train
original = builtins.__import__
def intercept(name, *args, **kwargs):
    if name == "skp.train":
        from huggingface_hub import constants
        assert constants.HF_HOME == os.path.join(os.environ["SKP_PROJECT_ROOT"], "model-cache")
        raise SystemExit(0)
    return original(name, *args, **kwargs)
builtins.__import__ = intercept
train()
raise AssertionError("training import not intercepted")
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
