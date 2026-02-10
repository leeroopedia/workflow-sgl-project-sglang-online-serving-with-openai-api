# SGLang Online Serving with OpenAI-Compatible API

> Deploy a large language model as a persistent HTTP server with OpenAI-compatible endpoints using SGLang.

## Overview

### What is this?

This workflow deploys a language model as a long-running HTTP server that speaks the same API as OpenAI. Any application already using the OpenAI Python SDK, `curl`, or another OpenAI-compatible client can switch to a self-hosted model by changing a single URL.

### Why use this?

Running your own inference server gives you full control over model choice, data privacy, and cost. SGLang adds high-throughput optimizations such as continuous batching, RadixAttention prefix caching, paged attention, and CUDA graph compilation. These features are enabled automatically.

### When to use this?

Use this workflow when you need a persistent, low-latency inference endpoint for:

- Chatbots and conversational agents
- Code assistants and developer tools
- Backend APIs that generate text in real time
- Any service that currently calls the OpenAI API and could benefit from a self-hosted alternative

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 12+ (the model must fit in GPU memory)
- `sglang` with GPU extras installed

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-sgl-project-sglang-online-serving-with-openai-api.git
cd workflow-sgl-project-sglang-online-serving-with-openai-api
pip install -r requirements.txt
```

### Basic Usage

**1. Start the server** (in one terminal):

```bash
python scripts/launch_server.py \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --port 30000
```

**2. Send a request** (in another terminal):

```bash
python scripts/send_request.py \
    --prompt "Explain quantum computing in simple terms."
```

**3. Stream a response:**

```bash
python scripts/send_request.py \
    --prompt "Write a short poem about coding." \
    --stream
```

**4. Check server health:**

```bash
python scripts/check_health.py --server-info
```

---

## Project Structure

```
workflow-sgl-project-sglang-online-serving-with-openai-api/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── serving_config.yaml        # Server, client, and generation defaults
├── src/
│   ├── __init__.py
│   ├── config_loader.py           # YAML config reader
│   ├── server/
│   │   ├── __init__.py
│   │   └── launcher.py            # Server launch and health-wait logic
│   ├── client/
│   │   ├── __init__.py
│   │   └── openai_client.py       # OpenAI SDK wrapper (chat, stream, completions)
│   └── monitoring/
│       ├── __init__.py
│       └── health.py              # /health, /server_info, /metrics utilities
├── scripts/
│   ├── launch_server.py           # Entry point: start the server
│   ├── send_request.py            # Entry point: send chat requests
│   ├── check_health.py            # Entry point: health and metrics
│   └── end_to_end.py             # Full workflow demo (launch → request → shutdown)
├── examples/
│   └── conversation.json          # Sample multi-turn message array
└── tests/
    ├── __init__.py
    ├── test_config_loader.py      # Config parsing tests
    └── test_health.py             # Health check tests (mocked)
```

**Why this structure?** The workflow has three distinct concerns — launching/managing the server, sending requests as a client, and monitoring health. Each gets its own module under `src/`. Entry-point scripts in `scripts/` keep the interface clear: one script per task.

---

## Configuration

All defaults live in `config/serving_config.yaml`. You can pass `--config config/serving_config.yaml` to any script to use it, or override individual values with CLI flags.

### Key Parameters

| Parameter | CLI Flag | Config Key | Default | Description |
|-----------|----------|------------|---------|-------------|
| Model path | `--model-path` | `server.model_path` | — | HuggingFace model ID or local path |
| Host | `--host` | `server.host` | `127.0.0.1` | Bind address |
| Port | `--port` | `server.port` | `30000` | HTTP port |
| Tensor parallelism | `--tp-size` | `server.tp_size` | `1` | Number of GPUs for model sharding |
| Memory fraction | `--mem-fraction-static` | `server.mem_fraction_static` | auto | GPU memory fraction for KV cache |
| Temperature | `--temperature` | `generation.temperature` | `0.7` | Sampling temperature |
| Max tokens | `--max-tokens` | `generation.max_tokens` | `256` | Maximum tokens per response |
| Streaming | `--stream` | `generation.stream` | `false` | Enable streaming by default |
| Metrics | `--enable-metrics` | `server.enable_metrics` | `false` | Expose Prometheus /metrics |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps:

1. **Launch the SGLang server** — starts the model, allocates GPU memory, compiles CUDA graphs, and opens HTTP endpoints.
2. **Configure the OpenAI client** — point the standard `openai` Python SDK at the SGLang server URL.
3. **Send chat completion requests** — use the standard messages format with system/user/assistant roles.
4. **Handle streaming responses** — set `stream=True` to receive tokens incrementally via Server-Sent Events.
5. **Monitor health and metrics** — use `/health` for liveness probes and `/metrics` for Prometheus scraping.

### End-to-End Demo

Run all five steps in a single command:

```bash
python scripts/end_to_end.py \
    --model-path meta-llama/Llama-3.1-8B-Instruct
```

### Using with curl

Once the server is running, you can also use `curl` directly:

```bash
curl http://127.0.0.1:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Hello!"}
    ],
    "temperature": 0.7,
    "max_tokens": 128
  }'
```

### Multi-Turn Conversations

Pass a JSON file with the full message history:

```bash
python scripts/send_request.py \
    --messages-file examples/conversation.json
```

### Multi-GPU Serving

For models that don't fit on a single GPU, use tensor parallelism:

```bash
python scripts/launch_server.py \
    --model-path meta-llama/Llama-3.1-70B-Instruct \
    --tp-size 4
```

### LoRA Adapter Serving

SGLang supports serving LoRA adapters alongside the base model. Start the server with adapters:

```bash
python -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --port 30000 \
    --enable-lora \
    --lora-paths sql=/path/to/sql python=/path/to/python
```

Then reference the adapter in requests using the `model:adapter` syntax:

```bash
python scripts/send_request.py \
    --model "meta-llama/Llama-3.1-8B-Instruct:sql" \
    --prompt "Convert to SQL: show all active users"
```

### Monitoring with Prometheus and Grafana

1. Start the server with metrics enabled:
   ```bash
   python scripts/launch_server.py \
       --model-path meta-llama/Llama-3.1-8B-Instruct \
       --enable-metrics
   ```

2. Verify metrics are available:
   ```bash
   python scripts/check_health.py --metrics
   ```

3. Configure Prometheus to scrape `http://<host>:<port>/metrics`.

---

## Development

### Running Tests

```bash
pip install pytest pyyaml
pytest tests/ -v
```

### Code Style

The project uses type hints on all function signatures and follows standard Python conventions. Lint with:

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## References

- [SGLang GitHub Repository](https://github.com/sgl-project/sglang)
- [SGLang Documentation](https://docs.sglang.io)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)
- [SGLang Monitoring Setup](https://github.com/sgl-project/sglang/tree/main/examples/monitoring)

---

## License

This project is provided under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0), consistent with the SGLang project.
