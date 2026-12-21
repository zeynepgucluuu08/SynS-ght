"""Application environment loading without overriding process configuration."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

from dotenv import load_dotenv


def load_environment(env_file: str | PathLike[str] | None = None) -> bool:
    """Load a local .env file, preserving values already present in the process."""
    path = Path(env_file) if env_file is not None else Path.cwd() / ".env"
    return load_dotenv(dotenv_path=path, override=False)
