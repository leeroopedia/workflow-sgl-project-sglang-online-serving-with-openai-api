#!/usr/bin/env python3
"""
End-to-end demonstration of the SGLang online serving workflow.

Launches a server, sends chat completion requests (both standard and
streaming), checks health/metrics, and then shuts down.

Usage:
    python scripts/end_to_end.py --model-path meta-llama/Llama-3.1-8B-Instruct

    python scripts/end_to_end.py --config config/serving_config.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.openai_client import (
    chat_completion,
    chat_completion_stream,
    create_client,
)
from src.config_loader import (
    get_client_config,
    get_generation_config,
    get_server_config,
    load_config,
)
from src.monitoring.health import check_health, get_server_info
from src.server.launcher import launch_server

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full online serving workflow end-to-end.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="HuggingFace model ID or local model path.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--tp-size", type=int, default=1)

    args = parser.parse_args()

    # Resolve configuration
    if args.config:
        config = load_config(args.config)
        server_cfg = get_server_config(config)
        client_cfg = get_client_config(config)
        gen_cfg = get_generation_config(config)
        model_path = server_cfg.get("model_path", args.model_path)
        host = server_cfg.get("host", args.host)
        port = server_cfg.get("port", args.port)
        tp_size = server_cfg.get("tp_size", args.tp_size)
        model_name = client_cfg.get("model", model_path)
    else:
        model_path = args.model_path
        host = args.host
        port = args.port
        tp_size = args.tp_size
        model_name = model_path
        gen_cfg = {}

    if not model_path:
        parser.error("--model-path is required (or set server.model_path in config).")

    # ── Step 1: Launch the server ──────────────────────────────────
    logger.info("Step 1: Launching SGLang server...")
    process = launch_server(
        model_path=model_path,
        host=host,
        port=port,
        tp_size=tp_size,
        enable_metrics=True,
    )

    try:
        # ── Step 2: Configure OpenAI client ────────────────────────
        logger.info("Step 2: Configuring OpenAI client...")
        client = create_client(base_url=f"http://{host}:{port}/v1")

        # ── Step 3: Send a chat completion request ─────────────────
        logger.info("Step 3: Sending chat completion request...")
        messages = [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": "What are the three laws of thermodynamics? Be concise."},
        ]
        response = chat_completion(
            client=client,
            messages=messages,
            model=model_name,
            temperature=gen_cfg.get("temperature", 0.7),
            max_tokens=gen_cfg.get("max_tokens", 256),
        )
        print(f"\n{'='*60}")
        print("Chat Completion Response:")
        print(f"{'='*60}")
        print(response.choices[0].message.content)
        if response.usage:
            print(
                f"\n[Tokens: prompt={response.usage.prompt_tokens}, "
                f"completion={response.usage.completion_tokens}]"
            )

        # ── Step 4: Stream a chat completion ───────────────────────
        logger.info("Step 4: Streaming chat completion...")
        stream_messages = [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": "Write a haiku about machine learning."},
        ]
        print(f"\n{'='*60}")
        print("Streaming Response:")
        print(f"{'='*60}")
        for token in chat_completion_stream(
            client=client,
            messages=stream_messages,
            model=model_name,
            temperature=0.7,
            max_tokens=64,
        ):
            print(token, end="", flush=True)
        print()

        # ── Step 5: Check health and metrics ───────────────────────
        logger.info("Step 5: Checking server health and metrics...")
        healthy = check_health(host=host, port=port)
        print(f"\n{'='*60}")
        print(f"Health Check: {'HEALTHY' if healthy else 'UNHEALTHY'}")

        info = get_server_info(host=host, port=port)
        if info:
            print(f"Model: {info.get('model_path', 'N/A')}")
        print(f"{'='*60}")

    finally:
        # Shutdown
        logger.info("Shutting down server...")
        process.terminate()
        process.wait()
        logger.info("Server stopped. Workflow complete.")


if __name__ == "__main__":
    main()
