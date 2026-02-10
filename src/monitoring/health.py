"""
Server health checking and metrics collection.

Provides utilities to check the SGLang server health endpoint,
retrieve server information, and fetch Prometheus metrics.
"""

import logging
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__name__)


def check_health(
    host: str = "127.0.0.1",
    port: int = 30000,
    timeout: int = 5,
) -> bool:
    """Check if the SGLang server is healthy.

    Args:
        host: Server host address.
        port: Server port number.
        timeout: Request timeout in seconds.

    Returns:
        True if the server responds with HTTP 200, False otherwise.
    """
    url = f"http://{host}:{port}/health"
    try:
        resp = requests.get(url, timeout=timeout)
        healthy = resp.status_code == 200
        logger.info("Health check %s: %s", url, "OK" if healthy else resp.status_code)
        return healthy
    except requests.RequestException as exc:
        logger.warning("Health check failed for %s: %s", url, exc)
        return False


def get_server_info(
    host: str = "127.0.0.1",
    port: int = 30000,
    timeout: int = 5,
) -> Optional[Dict[str, Any]]:
    """Retrieve server information from the /server_info endpoint.

    Args:
        host: Server host address.
        port: Server port number.
        timeout: Request timeout in seconds.

    Returns:
        JSON dict with model info, version, and internal state,
        or None if the request fails.
    """
    url = f"http://{host}:{port}/server_info"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        info = resp.json()
        logger.info("Server info retrieved: model=%s", info.get("model_path", "N/A"))
        return info
    except requests.RequestException as exc:
        logger.warning("Failed to get server info from %s: %s", url, exc)
        return None


def get_metrics(
    host: str = "127.0.0.1",
    port: int = 30000,
    timeout: int = 5,
) -> Optional[str]:
    """Fetch Prometheus metrics from the /metrics endpoint.

    The server must have been started with ``--enable-metrics``.

    Args:
        host: Server host address.
        port: Server port number.
        timeout: Request timeout in seconds.

    Returns:
        Raw Prometheus metrics text, or None if unavailable.
    """
    url = f"http://{host}:{port}/metrics"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        logger.info("Metrics fetched (%d bytes)", len(resp.text))
        return resp.text
    except requests.RequestException as exc:
        logger.warning("Failed to fetch metrics from %s: %s", url, exc)
        return None
