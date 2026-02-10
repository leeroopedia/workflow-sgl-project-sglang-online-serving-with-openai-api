#!/usr/bin/env python3
"""
Launch an SGLang server with OpenAI-compatible API endpoints.

This script starts the SGLang inference server and waits until it is
ready to accept requests. It can be configured via command-line arguments
or a YAML config file.

Usage:
    # Minimal launch with defaults
    python scripts/launch_server.py --model-path meta-llama/Llama-3.1-8B-Instruct

    # Custom port and tensor parallelism
    python scripts/launch_server.py \\
        --model-path meta-llama/Llama-3.1-8B-Instruct \\
        --port 8080 --tp-size 2

    # Using a config file
    python scripts/launch_server.py --config config/serving_config.yaml

    # With Prometheus metrics enabled
    python scripts/launch_server.py \\
        --model-path meta-llama/Llama-3.1-8B-Instruct \\
        --enable-metrics
"""

import argparse
import logging
import signal
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config_loader import get_server_config, load_config
from src.server.launcher import launch_server

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch an SGLang server with OpenAI-compatible endpoints.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (overrides other arguments).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="HuggingFace model ID or local model path.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host address to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=30000,
        help="HTTP port (default: 30000).",
    )
    parser.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="Tensor parallelism degree (default: 1).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        help='Weight data type (default: "auto").',
    )
    parser.add_argument(
        "--mem-fraction-static",
        type=float,
        default=None,
        help="Fraction of GPU memory for KV cache (default: auto).",
    )
    parser.add_argument(
        "--enable-metrics",
        action="store_true",
        help="Expose Prometheus /metrics endpoint.",
    )
    parser.add_argument(
        "--startup-timeout",
        type=int,
        default=300,
        help="Seconds to wait for server readiness (default: 300).",
    )

    args = parser.parse_args()

    # Load from config file if provided
    if args.config:
        config = load_config(args.config)
        server_cfg = get_server_config(config)
        model_path = server_cfg.get("model_path", args.model_path)
        host = server_cfg.get("host", args.host)
        port = server_cfg.get("port", args.port)
        tp_size = server_cfg.get("tp_size", args.tp_size)
        dtype = server_cfg.get("dtype", args.dtype)
        mem_fraction_static = server_cfg.get("mem_fraction_static", args.mem_fraction_static)
        enable_metrics = server_cfg.get("enable_metrics", args.enable_metrics)
    else:
        model_path = args.model_path
        host = args.host
        port = args.port
        tp_size = args.tp_size
        dtype = args.dtype
        mem_fraction_static = args.mem_fraction_static
        enable_metrics = args.enable_metrics

    if not model_path:
        parser.error("--model-path is required (or set server.model_path in config).")

    process = launch_server(
        model_path=model_path,
        host=host,
        port=port,
        tp_size=tp_size,
        dtype=dtype,
        mem_fraction_static=mem_fraction_static,
        enable_metrics=enable_metrics,
        startup_timeout=args.startup_timeout,
    )

    # Handle Ctrl+C gracefully
    def shutdown(signum, frame):
        logger.info("Received signal %s, shutting down server...", signum)
        process.terminate()
        process.wait()
        logger.info("Server stopped.")
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    logger.info("Server is running. Press Ctrl+C to stop.")
    process.wait()


if __name__ == "__main__":
    main()
