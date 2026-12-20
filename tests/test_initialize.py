import json
from pathlib import Path
import subprocess
import sys

import pytest

from skp.bootstrap import DIRECTORY_DEFAULTS, TOOL_DIRECTORIES
from skp.initialize import INVENTORY, build_plan, verify_inventory

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "new project"
    root.mkdir()
    monkeypatch.setenv("SKP_PROJECT_ROOT", str(root))
    for name in (
        *DIRECTORY_DEFAULTS,
        *TOOL_DIRECTORIES,
        "UV_PROJECT",
        "UV_PREVIEW_FEATURES",
    ):
        monkeypatch.delenv(name, raising=False)
    (root / "pyproject.toml").write_text(
        '[project]\nname="init-probe"\nversion="0.0.0"\n'
        'requires-python=">=3.11"\ndependencies=[]\n[tool.uv]\npackage=false\n'
    )
    (root / ".env.example").write_text(
        f'UV_CACHE_DIR="{tmp_path / "shared cache"}"\n'
        f'UV_PYTHON_INSTALL_DIR="{tmp_path / "managed python"}"\n'
        f'UV_PROJECT_ENVIRONMENT="{tmp_path / "external environment"}"\n'
        "MLFLOW_TRACKING_PASSWORD=do-not-record\n"
    )
    return root


def run_init(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "skp-init"), *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


def initialize():
    result = run_init("--offline", "--no-default-groups", "--python", sys.executable)
    assert result.returncode == 0, result.stderr
    return result


def test_initialization_end_to_end_external_env_and_idempotence(project):
    before = set(project.iterdir())
    preview = run_init("--plan")
    assert preview.returncode == 0, preview.stderr
    assert set(project.iterdir()) == before
    planned = json.loads(preview.stdout)
    assert planned["uv"]["UV_PROJECT_ENVIRONMENT"].endswith("external environment")
    assert "do-not-record" not in preview.stdout
    result = initialize()
    inventory = json.loads((project / INVENTORY).read_text())
    assert inventory["status"] == "complete"
    assert (
        inventory["runtime"]["python"]["prefix"]
        == inventory["uv"]["UV_PROJECT_ENVIRONMENT"]
    )
    assert inventory["runtime"]["libraries"]["torch"] is None
    assert inventory["runtime"]["temporary_directory"]
    assert "do-not-record" not in result.stdout
    assert "do-not-record" not in (project / INVENTORY).read_text()
    for name in DIRECTORY_DEFAULTS:
        assert Path(inventory["configured_paths"][name]).is_dir()
    assert (
        inventory["configured_paths"]["SKP_SOURCE_DATA_DIR"]
        != inventory["configured_paths"]["SKP_GENERATED_DATA_DIR"]
    )
    source_file = (
        Path(inventory["configured_paths"]["SKP_SOURCE_DATA_DIR"]) / "original"
    )
    source_file.write_text("preserve me")
    saved = (project / INVENTORY).read_bytes()
    result = run_init()
    assert result.returncode == 0, result.stderr
    assert "Already initialized" in result.stdout
    assert (project / INVENTORY).read_bytes() == saved
    assert source_file.read_text() == "preserve me"
    assert run_init("--check").returncode == 0


def test_drift_blocks_launcher_before_writes_and_explicit_update_preserves_old(project):
    initialize()
    previous = json.loads((project / INVENTORY).read_text())
    old_output = Path(previous["configured_paths"]["SKP_GENERATED_DATA_DIR"]) / "keep"
    old_output.write_text("original")
    with (project / ".env").open("a") as file:
        file.write('SKP_GENERATED_DATA_DIR="new generated"\n')
    destination = project / "new generated"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "skp-env"),
            sys.executable,
            "-c",
            "raise AssertionError('must not execute')",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "Storage inventory differs" in result.stderr
    assert not destination.exists()
    result = run_init()
    assert result.returncode == 1
    assert not destination.exists()
    result = run_init(
        "--update-layout",
        "--offline",
        "--no-default-groups",
        "--python",
        sys.executable,
    )
    assert result.returncode == 0, result.stderr
    assert destination.is_dir()
    assert old_output.read_text() == "original"
    assert len(list((project / ".state/storage-history").glob("*.json"))) == 1
    assert run_init("--check").returncode == 0


def test_dependency_changes_require_sync(project):
    initialize()
    with (project / "pyproject.toml").open("a") as file:
        file.write("\n# dependency configuration reviewed\n")
    with pytest.raises(ValueError, match="dependency files"):
        verify_inventory()
    result = run_init(
        "--sync", "--offline", "--no-default-groups", "--python", sys.executable
    )
    assert result.returncode == 0, result.stderr
    verify_inventory()


def test_broken_existing_environment_is_preserved(project, tmp_path):
    environment = tmp_path / "external environment"
    (environment / "bin").mkdir(parents=True)
    (environment / "bin/python").symlink_to(tmp_path / "missing-interpreter")
    sentinel = environment / "keep"
    sentinel.write_text("not disposable")
    result = run_init("--adopt-existing-env", "--no-default-groups")
    assert result.returncode == 1
    assert "refusing automatic replacement" in result.stderr
    assert sentinel.read_text() == "not disposable"
    assert not (project / INVENTORY).exists()
    assert not (project / "data").exists()


def test_source_and_generated_cannot_overlap(project):
    (project / ".env").write_text("SKP_SOURCE_DATA_DIR=data\n")
    with pytest.raises(ValueError, match="Source data must be separate"):
        build_plan()
    assert not (project / "data").exists()


def test_failed_sync_is_not_success_and_does_not_leak_secrets(project, monkeypatch):
    from skp.initialize import main

    original = subprocess.run

    def fail_sync(command, **kwargs):
        if command[1] == "sync":
            return subprocess.CompletedProcess(command, 1)
        return original(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", fail_sync)
    with pytest.raises(SystemExit) as error:
        main(["--no-default-groups"])
    assert error.value.code == 1
    assert not (project / INVENTORY).exists()
    failure = (project / ".state/initialization.json").read_text()
    assert json.loads(failure)["status"] == "failed"
    assert "do-not-record" not in failure


def test_missing_output_and_changed_filesystem_are_detected(project, monkeypatch):
    initialize()
    saved = json.loads((project / INVENTORY).read_text())
    reports = Path(saved["configured_paths"]["SKP_REPORTS_DIR"])
    reports.rmdir()
    with pytest.raises(ValueError, match="directory is missing"):
        verify_inventory()
    reports.mkdir()
    import skp.initialize as module

    original = module.build_plan

    def other_device():
        plan = original()
        plan["locations"]["SKP_REPORTS_DIR"]["device"] += 1
        return plan

    monkeypatch.setattr(module, "build_plan", other_device)
    with pytest.raises(ValueError, match="filesystem:SKP_REPORTS_DIR"):
        verify_inventory()


def test_same_environment_cannot_be_claimed_by_another_project(
    project, monkeypatch, tmp_path
):
    initialize()
    other = tmp_path / "other"
    other.mkdir()
    (other / "pyproject.toml").write_bytes((project / "pyproject.toml").read_bytes())
    (other / ".env.example").write_bytes((project / ".env.example").read_bytes())
    monkeypatch.setenv("SKP_PROJECT_ROOT", str(other))
    result = run_init("--adopt-existing-env", "--no-default-groups")
    assert result.returncode == 1
    assert "belongs to a different project" in result.stderr
    assert not (other / INVENTORY).exists()


def test_training_config_cannot_bypass_inventory(project):
    initialize()
    from skp.configs import Config
    from skp.initialize import validate_training_paths

    saved = json.loads((project / INVENTORY).read_text())["configured_paths"]
    cfg = Config(
        save_dir=saved["SKP_EXPERIMENTS_DIR"],
        data_dir=saved["SKP_SOURCE_DATA_DIR"],
        annotations_file=str(Path(saved["SKP_GENERATED_DATA_DIR"]) / "train.csv"),
    )
    validate_training_paths(cfg)
    cfg.save_dir = str(project / "random-checkpoints")
    with pytest.raises(ValueError, match="cfg.save_dir"):
        validate_training_paths(cfg)
    validate_training_paths(cfg, dry_run=True)
    cfg.data_dir = str(project / "other-data")
    with pytest.raises(ValueError, match="cfg.data_dir"):
        validate_training_paths(cfg, dry_run=True)


def test_cache_probe_observes_installed_library_paths(project, tmp_path):
    env = dict(__import__("os").environ)
    env.update(
        HF_HOME=str(tmp_path / "hf cache"),
        TORCH_HOME=str(tmp_path / "torch cache"),
        MPLCONFIGDIR=str(tmp_path / "matplotlib cache"),
    )
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import runpy,sys; runpy.run_path(sys.argv[1], run_name='__main__')",
            str(ROOT / "src/skp/storage_probe.py"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    libraries = json.loads(result.stdout)["libraries"]
    assert libraries["huggingface_hub"]["HF_HOME"] == str(tmp_path / "hf cache")
    assert libraries["torch"]["hub"] == str(tmp_path / "torch cache/hub")
    assert libraries["matplotlib"]["cache"] == str(tmp_path / "matplotlib cache")


def test_broken_environment_directory_symlink_is_not_repaired(project, tmp_path):
    environment = tmp_path / "external environment"
    missing = tmp_path / "missing-volume" / "environment"
    environment.symlink_to(missing)
    result = run_init("--no-default-groups")
    assert result.returncode == 1
    assert "Broken storage symlink" in result.stderr
    assert not missing.exists()
    assert not (project / INVENTORY).exists()


def test_failed_resync_blocks_previous_inventory(project, monkeypatch):
    initialize()
    from skp.initialize import main

    original = subprocess.run

    def fail_sync(command, **kwargs):
        if command[1] == "sync":
            return subprocess.CompletedProcess(command, 1)
        return original(command, **kwargs)

    monkeypatch.setattr(subprocess, "run", fail_sync)
    with pytest.raises(SystemExit):
        main(["--sync", "--offline", "--no-default-groups"])
    assert (project / INVENTORY).is_file()
    with pytest.raises(ValueError, match="incomplete or failed"):
        verify_inventory()


def test_two_projects_cannot_initialize_the_same_environment_concurrently(project):
    import fcntl

    plan = build_plan()
    lock_path = Path(plan["control_records"]["environment_lock"])
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = run_init(
            "--no-default-groups", "--offline", "--python", sys.executable
        )
    assert result.returncode == 1
    assert "Another initializer is using this environment" in result.stderr
    assert not Path(plan["uv"]["UV_PROJECT_ENVIRONMENT"]).exists()
    assert not (project / "data").exists()


@pytest.mark.parametrize(
    "name", ["UV_CACHE_DIR", "MPLCONFIGDIR", "HF_HOME", "CONDA_PKGS_DIRS"]
)
def test_native_writers_cannot_live_in_source_data(project, name):
    (project / ".env").write_text(f"{name}=${{SKP_SOURCE_DATA_DIR}}/native-cache\n")
    with pytest.raises(ValueError, match="Source data"):
        build_plan()
    assert not (project / "data").exists()


@pytest.mark.parametrize(
    "name", ["MPLCONFIGDIR", "HF_HOME", "TMPDIR", "CONDA_ENVS_PATH"]
)
def test_native_directory_type_checked_before_sync(project, name):
    (project / "not-a-directory").write_text("preserve")
    (project / ".env").write_text(f"{name}=not-a-directory\n")
    result = run_init("--offline", "--no-default-groups")
    assert result.returncode == 1
    assert "not a directory" in result.stderr
    assert not (project / ".state").exists()
    assert (project / "not-a-directory").read_text() == "preserve"


@pytest.mark.parametrize("run_id", ["../../../escaped", "/tmp/escaped-run"])
def test_final_training_directory_cannot_escape_inventory(project, run_id):
    from skp.configs import Config
    from skp.train import generate_experiment_save_dir

    initialize()

    saved = json.loads((project / INVENTORY).read_text())["configured_paths"]
    cfg = Config(save_dir=saved["SKP_EXPERIMENTS_DIR"], config="baseline")
    with pytest.raises(ValueError, match="cfg.save_dir"):
        generate_experiment_save_dir(cfg, run_id)


def test_runtime_rejects_matplotlib_fallback(project, tmp_path):
    from skp.initialize import _runtime

    plan = build_plan()
    # Existing interpreter/dependencies only; no package installation.
    plan["uv"]["UV_PROJECT_ENVIRONMENT"] = sys.prefix
    blocker = tmp_path / "not-a-cache-directory"
    blocker.write_text("preserve")
    plan["configured_paths"]["MPLCONFIGDIR"] = str(blocker)
    with pytest.raises(ValueError, match="MPLCONFIGDIR"):
        _runtime(plan)


@pytest.mark.parametrize("consumer", ["get_task", "get_trainer"])
def test_training_consumers_recheck_runner_paths(project, consumer):
    from skp.configs import Config
    from skp import train

    initialize()
    saved = json.loads((project / INVENTORY).read_text())["configured_paths"]
    cfg = Config(save_dir=saved["SKP_EXPERIMENTS_DIR"], data_dir=str(project / "rogue"))
    with pytest.raises(ValueError, match="cfg.data_dir"):
        getattr(train, consumer)(cfg)


def test_training_split_path_cannot_escape_inventory(project):
    from skp.configs import Config
    from skp.train import get_trainer

    initialize()
    saved = json.loads((project / INVENTORY).read_text())["configured_paths"]
    cfg = Config(save_dir=saved["SKP_EXPERIMENTS_DIR"], fold="/../../escaped")
    with pytest.raises(ValueError, match="cfg.split_save_dir"):
        get_trainer(cfg)


def test_observed_native_defaults_cannot_overlap_source(project, monkeypatch):
    from skp.initialize import _runtime

    monkeypatch.setenv("XDG_CONFIG_HOME", str(project / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(project / "cache"))
    monkeypatch.setenv("SKP_SOURCE_DATA_DIR", str(project / "cache/matplotlib"))
    plan = build_plan()
    plan["uv"]["UV_PROJECT_ENVIRONMENT"] = sys.prefix
    with pytest.raises(ValueError, match="Source data"):
        _runtime(plan)
