"""Project storage roots shared by configs, scripts, and command-line tools."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from skp.bootstrap import (
    DIRECTORY_DEFAULTS,
    configure_storage_environment,
    project_root,
)


def load_project_dotenv() -> None:
    """Load only the project .env; exported environment values take precedence."""
    configure_storage_environment()
    load_dotenv(project_root() / ".env", override=False)


def project_path(name: str, *parts: str) -> Path:
    """Resolve a configured directory and optional relative child path.

    Relative roots are anchored to the project, not the process working directory.
    Resolution creates no directories. Empty or unexpanded settings fail clearly.
    Additional project-specific variables must be defined in .env/.env.example.
    """
    load_project_dotenv()
    value = os.environ.get(name, DIRECTORY_DEFAULTS.get(name))
    if value is None or not value.strip() or "$" in value:
        raise ValueError(f"Set {name} to a nonempty directory in .env")
    root = Path(value).expanduser()
    if not root.is_absolute():
        root = project_root() / root
    child = Path(*parts)
    if child.is_absolute() or ".." in child.parts:
        raise ValueError("Child paths must stay under the configured directory")
    return (root / child).resolve()
