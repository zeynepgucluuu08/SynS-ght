"""Tests for secure .env loading behavior."""

import os
from pathlib import Path

from datasynth.configuration import load_environment


def test_dotenv_loads_missing_process_values_and_preserves_existing_values(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "KSGW_API_KEY=file-secret-must-not-be-printed\nKSGW_LOCAL_MODEL=file-model\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("KSGW_API_KEY", "process-secret")
    monkeypatch.delenv("KSGW_LOCAL_MODEL", raising=False)

    assert load_environment(env_file) is True
    assert os.environ["KSGW_API_KEY"] == "process-secret"
    assert os.environ["KSGW_LOCAL_MODEL"] == "file-model"


def test_missing_dotenv_is_nonfatal(tmp_path: Path) -> None:
    assert load_environment(tmp_path / "absent.env") is False


def test_dotenv_does_not_override_any_existing_gateway_setting(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "KSGW_BASE_URL=https://file.invalid\nKSGW_API_KEY=ksgw_file_secret\nKSGW_LOCAL_MODEL=file-model\n",
        encoding="utf-8",
    )
    expected = {
        "KSGW_BASE_URL": "https://process.invalid",
        "KSGW_API_KEY": "ksgw_process_secret",
        "KSGW_LOCAL_MODEL": "process-model",
    }
    for key, value in expected.items():
        monkeypatch.setenv(key, value)

    load_environment(env_file)
    assert {key: os.environ[key] for key in expected} == expected
