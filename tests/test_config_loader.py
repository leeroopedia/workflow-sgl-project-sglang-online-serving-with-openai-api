"""Tests for configuration loading utilities."""

import tempfile
from pathlib import Path

import pytest

from src.config_loader import (
    get_client_config,
    get_generation_config,
    get_server_config,
    load_config,
)

SAMPLE_CONFIG = """\
server:
  model_path: "meta-llama/Llama-3.1-8B-Instruct"
  host: "0.0.0.0"
  port: 8080
  tp_size: 2

client:
  base_url: "http://localhost:8080/v1"
  api_key: "test-key"
  model: "meta-llama/Llama-3.1-8B-Instruct"

generation:
  temperature: 0.5
  max_tokens: 128
"""


@pytest.fixture()
def config_file(tmp_path: Path) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(SAMPLE_CONFIG)
    return p


def test_load_config(config_file: Path) -> None:
    config = load_config(str(config_file))
    assert "server" in config
    assert "client" in config
    assert "generation" in config


def test_load_config_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path.yaml")


def test_get_server_config(config_file: Path) -> None:
    config = load_config(str(config_file))
    server = get_server_config(config)
    assert server["model_path"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert server["port"] == 8080
    assert server["tp_size"] == 2


def test_get_client_config(config_file: Path) -> None:
    config = load_config(str(config_file))
    client = get_client_config(config)
    assert client["base_url"] == "http://localhost:8080/v1"
    assert client["api_key"] == "test-key"


def test_get_generation_config(config_file: Path) -> None:
    config = load_config(str(config_file))
    gen = get_generation_config(config)
    assert gen["temperature"] == 0.5
    assert gen["max_tokens"] == 128


def test_get_config_missing_section() -> None:
    """Requesting a missing section returns an empty dict."""
    assert get_server_config({}) == {}
    assert get_client_config({}) == {}
    assert get_generation_config({}) == {}
