"""
SGLang server launcher.

Provides utilities to launch an SGLang server as a subprocess and wait
for it to become ready before accepting client requests.
"""

import logging
import subprocess
import sys
import time
from typing import List, Optional

import requests

logger = logging.getLogger(__name__)


def build_launch_command(
    model_path: str,
    host: str = "127.0.0.1",
    port: int = 30000,
    tp_size: int = 1,
    dtype: str = "auto",
    mem_fraction_static: Optional[float] = None,
    enable_metrics: bool = False,
    extra_args: Optional[List[str]] = None,
) -> List[str]:
    """Build the command-line arguments for launching the SGLang server.

    Args:
        model_path: HuggingFace model ID or local path.
        host: Host address to bind.
        port: Port number for the HTTP server.
        tp_size: Tensor parallelism degree (number of GPUs).
        dtype: Weight data type ("auto", "float16", "bfloat16").
        mem_fraction_static: Fraction of GPU memory for KV cache.
        enable_metrics: Whether to expose a Prometheus /metrics endpoint.
        extra_args: Additional CLI arguments passed through to the server.

    Returns:
        List of command-line tokens.
    """
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--host",
        host,
        "--port",
        str(port),
        "--tp-size",
        str(tp_size),
        "--dtype",
        dtype,
    ]

    if mem_fraction_static is not None:
        cmd.extend(["--mem-fraction-static", str(mem_fraction_static)])

    if enable_metrics:
        cmd.append("--enable-metrics")

    if extra_args:
        cmd.extend(extra_args)

    return cmd


def launch_server(
    model_path: str,
    host: str = "127.0.0.1",
    port: int = 30000,
    tp_size: int = 1,
    dtype: str = "auto",
    mem_fraction_static: Optional[float] = None,
    enable_metrics: bool = False,
    extra_args: Optional[List[str]] = None,
    startup_timeout: int = 300,
) -> subprocess.Popen:
    """Launch an SGLang server and wait until it is ready.

    Args:
        model_path: HuggingFace model ID or local path.
        host: Host address to bind.
        port: Port number for the HTTP server.
        tp_size: Tensor parallelism degree.
        dtype: Weight data type.
        mem_fraction_static: Fraction of GPU memory for KV cache.
        enable_metrics: Whether to expose Prometheus metrics.
        extra_args: Additional CLI arguments.
        startup_timeout: Seconds to wait for the server to become healthy.

    Returns:
        The subprocess.Popen handle for the running server.

    Raises:
        TimeoutError: If the server does not become healthy within the timeout.
    """
    cmd = build_launch_command(
        model_path=model_path,
        host=host,
        port=port,
        tp_size=tp_size,
        dtype=dtype,
        mem_fraction_static=mem_fraction_static,
        enable_metrics=enable_metrics,
        extra_args=extra_args,
    )

    logger.info("Launching SGLang server: %s", " ".join(cmd))
    process = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)

    health_url = f"http://{host}:{port}/health"
    logger.info("Waiting for server health at %s ...", health_url)

    wait_for_server(health_url, timeout=startup_timeout, process=process)
    logger.info("SGLang server is ready at http://%s:%d", host, port)
    return process


def wait_for_server(
    health_url: str,
    timeout: int = 300,
    poll_interval: float = 2.0,
    process: Optional[subprocess.Popen] = None,
) -> None:
    """Poll the server health endpoint until it responds with 200.

    Args:
        health_url: Full URL to the /health endpoint.
        timeout: Maximum seconds to wait.
        poll_interval: Seconds between poll attempts.
        process: Optional subprocess handle; checked for premature exit.

    Raises:
        TimeoutError: If the server does not respond within the timeout.
        RuntimeError: If the server process exits unexpectedly.
    """
    start = time.monotonic()
    session = requests.Session()

    while time.monotonic() - start < timeout:
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"Server process exited with code {process.returncode} "
                "before becoming healthy."
            )
        try:
            resp = session.get(health_url, timeout=5)
            if resp.status_code == 200:
                session.close()
                return
        except requests.ConnectionError:
            pass
        except requests.Timeout:
            logger.debug("Health check timed out, retrying...")

        time.sleep(poll_interval)

    session.close()
    raise TimeoutError(
        f"Server did not become healthy at {health_url} "
        f"within {timeout} seconds."
    )
