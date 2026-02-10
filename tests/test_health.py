"""Tests for health check utilities (unit tests using mocks)."""

from unittest.mock import MagicMock, patch

import pytest

from src.monitoring.health import check_health, get_metrics, get_server_info


@patch("src.monitoring.health.requests.get")
def test_check_health_ok(mock_get: MagicMock) -> None:
    mock_get.return_value = MagicMock(status_code=200)
    assert check_health(host="localhost", port=30000) is True


@patch("src.monitoring.health.requests.get")
def test_check_health_unhealthy(mock_get: MagicMock) -> None:
    mock_get.return_value = MagicMock(status_code=503)
    assert check_health(host="localhost", port=30000) is False


@patch("src.monitoring.health.requests.get")
def test_check_health_connection_error(mock_get: MagicMock) -> None:
    import requests

    mock_get.side_effect = requests.ConnectionError("refused")
    assert check_health(host="localhost", port=30000) is False


@patch("src.monitoring.health.requests.get")
def test_get_server_info_ok(mock_get: MagicMock) -> None:
    mock_get.return_value = MagicMock(
        status_code=200,
        json=lambda: {"model_path": "test-model", "version": "0.4.0"},
    )
    mock_get.return_value.raise_for_status = MagicMock()
    info = get_server_info(host="localhost", port=30000)
    assert info is not None
    assert info["model_path"] == "test-model"


@patch("src.monitoring.health.requests.get")
def test_get_server_info_failure(mock_get: MagicMock) -> None:
    import requests

    mock_get.side_effect = requests.ConnectionError("refused")
    assert get_server_info(host="localhost", port=30000) is None


@patch("src.monitoring.health.requests.get")
def test_get_metrics_ok(mock_get: MagicMock) -> None:
    mock_get.return_value = MagicMock(
        status_code=200,
        text="# HELP sglang_requests Total requests\nsglang_requests 42\n",
    )
    mock_get.return_value.raise_for_status = MagicMock()
    metrics = get_metrics(host="localhost", port=30000)
    assert metrics is not None
    assert "sglang_requests" in metrics


@patch("src.monitoring.health.requests.get")
def test_get_metrics_not_enabled(mock_get: MagicMock) -> None:
    import requests

    mock_get.side_effect = requests.ConnectionError("refused")
    assert get_metrics(host="localhost", port=30000) is None
