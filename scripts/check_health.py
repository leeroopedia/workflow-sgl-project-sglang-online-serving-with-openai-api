#!/usr/bin/env python3
"""
Check the health and metrics of a running SGLang server.

Usage:
    # Basic health check
    python scripts/check_health.py

    # Custom host/port
    python scripts/check_health.py --host 0.0.0.0 --port 8080

    # Show server info
    python scripts/check_health.py --server-info

    # Fetch Prometheus metrics
    python scripts/check_health.py --metrics
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.monitoring.health import check_health, get_metrics, get_server_info

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check SGLang server health and metrics.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Server host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=30000,
        help="Server port (default: 30000).",
    )
    parser.add_argument(
        "--server-info",
        action="store_true",
        help="Print server information (model, version, etc.).",
    )
    parser.add_argument(
        "--metrics",
        action="store_true",
        help="Fetch and print Prometheus metrics.",
    )

    args = parser.parse_args()

    # Always run health check
    healthy = check_health(host=args.host, port=args.port)
    if healthy:
        print(f"Server at {args.host}:{args.port} is HEALTHY")
    else:
        print(f"Server at {args.host}:{args.port} is UNREACHABLE or UNHEALTHY")
        if not args.server_info and not args.metrics:
            sys.exit(1)

    # Optionally fetch server info
    if args.server_info:
        info = get_server_info(host=args.host, port=args.port)
        if info:
            print("\nServer Information:")
            print(json.dumps(info, indent=2))
        else:
            print("\nCould not retrieve server information.")

    # Optionally fetch metrics
    if args.metrics:
        metrics = get_metrics(host=args.host, port=args.port)
        if metrics:
            print("\nPrometheus Metrics:")
            print(metrics)
        else:
            print(
                "\nCould not retrieve metrics. "
                "Ensure the server was started with --enable-metrics."
            )


if __name__ == "__main__":
    main()
