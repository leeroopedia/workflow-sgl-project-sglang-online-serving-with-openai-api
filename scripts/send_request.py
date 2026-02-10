#!/usr/bin/env python3
"""
Send chat completion requests to a running SGLang server.

Demonstrates both non-streaming and streaming request patterns using
the OpenAI-compatible API.

Usage:
    # Basic chat request
    python scripts/send_request.py --prompt "Explain quantum computing in simple terms."

    # Streaming response
    python scripts/send_request.py --prompt "Write a short poem about coding." --stream

    # Custom server URL and model
    python scripts/send_request.py \\
        --base-url http://localhost:8080/v1 \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --prompt "Hello, how are you?"

    # Using a config file
    python scripts/send_request.py --config config/serving_config.yaml --prompt "Hello!"

    # Multi-turn conversation from a JSON file
    python scripts/send_request.py --messages-file examples/conversation.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.openai_client import (
    chat_completion,
    chat_completion_stream,
    create_client,
)
from src.config_loader import get_client_config, get_generation_config, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Send chat completion requests to an SGLang server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:30000/v1",
        help="SGLang server URL with /v1 suffix.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="EMPTY",
        help="API key (default: EMPTY).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="default",
        help="Model name for the request.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="User message to send.",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default="You are a helpful AI assistant.",
        help="System prompt.",
    )
    parser.add_argument(
        "--messages-file",
        type=str,
        default=None,
        help="Path to a JSON file with a messages array.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate (default: 256).",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Enable streaming output.",
    )

    args = parser.parse_args()

    # Load config if provided
    if args.config:
        config = load_config(args.config)
        client_cfg = get_client_config(config)
        gen_cfg = get_generation_config(config)
        base_url = client_cfg.get("base_url", args.base_url)
        api_key = client_cfg.get("api_key", args.api_key)
        model = client_cfg.get("model", args.model)
        temperature = gen_cfg.get("temperature", args.temperature)
        max_tokens = gen_cfg.get("max_tokens", args.max_tokens)
        stream = gen_cfg.get("stream", args.stream)
    else:
        base_url = args.base_url
        api_key = args.api_key
        model = args.model
        temperature = args.temperature
        max_tokens = args.max_tokens
        stream = args.stream

    # Build messages
    if args.messages_file:
        with open(args.messages_file) as f:
            messages = json.load(f)
    elif args.prompt:
        messages = [
            {"role": "system", "content": args.system_prompt},
            {"role": "user", "content": args.prompt},
        ]
    else:
        parser.error("Provide either --prompt or --messages-file.")
        return

    # Create client and send request
    client = create_client(base_url=base_url, api_key=api_key)

    if stream or args.stream:
        print("Assistant: ", end="", flush=True)
        for token in chat_completion_stream(
            client=client,
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            print(token, end="", flush=True)
        print()
    else:
        response = chat_completion(
            client=client,
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content
        print(f"Assistant: {content}")

        # Print usage info
        if response.usage:
            print(
                f"\n[Tokens: prompt={response.usage.prompt_tokens}, "
                f"completion={response.usage.completion_tokens}, "
                f"total={response.usage.total_tokens}]"
            )


if __name__ == "__main__":
    main()
