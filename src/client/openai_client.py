"""
OpenAI-compatible client for SGLang server.

Wraps the standard ``openai`` Python SDK and provides convenience methods
for chat completions, text completions, and streaming.
"""

import logging
from typing import Any, Dict, Iterator, List, Optional

import openai

logger = logging.getLogger(__name__)


def create_client(
    base_url: str = "http://127.0.0.1:30000/v1",
    api_key: str = "EMPTY",
) -> openai.Client:
    """Create an OpenAI client pointing at the SGLang server.

    Args:
        base_url: SGLang server URL with ``/v1`` suffix.
        api_key: API key string. SGLang ignores this unless
            ``--api-key`` was set on the server.

    Returns:
        Configured ``openai.Client`` instance.
    """
    client = openai.Client(base_url=base_url, api_key=api_key)
    logger.info("OpenAI client configured with base_url=%s", base_url)
    return client


def chat_completion(
    client: openai.Client,
    messages: List[Dict[str, str]],
    model: str = "default",
    temperature: float = 0.7,
    max_tokens: int = 256,
    top_p: float = 0.95,
    stream: bool = False,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Any:
    """Send a chat completion request.

    Args:
        client: OpenAI client instance.
        messages: Conversation messages (role/content dicts).
        model: Model name (should match the served model or use
            ``model:adapter`` syntax for LoRA).
        temperature: Sampling temperature.
        max_tokens: Maximum tokens to generate.
        top_p: Nucleus sampling probability.
        stream: Whether to return a streaming response.
        extra_body: Additional fields for SGLang-specific features
            (e.g. ``continue_final_message``, ``lora_path``).

    Returns:
        ``ChatCompletion`` object (non-streaming) or an iterator of
        ``ChatCompletionChunk`` objects (streaming).
    """
    kwargs: Dict[str, Any] = dict(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        stream=stream,
    )
    if extra_body:
        kwargs["extra_body"] = extra_body

    logger.info(
        "Sending chat completion (model=%s, stream=%s, messages=%d)",
        model,
        stream,
        len(messages),
    )
    return client.chat.completions.create(**kwargs)


def chat_completion_stream(
    client: openai.Client,
    messages: List[Dict[str, str]],
    model: str = "default",
    temperature: float = 0.7,
    max_tokens: int = 256,
    top_p: float = 0.95,
    extra_body: Optional[Dict[str, Any]] = None,
) -> Iterator[str]:
    """Stream a chat completion and yield content tokens as they arrive.

    Args:
        client: OpenAI client instance.
        messages: Conversation messages.
        model: Model name.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens to generate.
        top_p: Nucleus sampling probability.
        extra_body: Additional SGLang-specific fields.

    Yields:
        Content strings from each streamed chunk.
    """
    response = chat_completion(
        client=client,
        messages=messages,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        stream=True,
        extra_body=extra_body,
    )

    for chunk in response:
        if chunk.choices and chunk.choices[0].delta.content is not None:
            yield chunk.choices[0].delta.content


def text_completion(
    client: openai.Client,
    prompt: str,
    model: str = "default",
    temperature: float = 0.7,
    max_tokens: int = 256,
    top_p: float = 0.95,
) -> Any:
    """Send a text completion request (non-chat format).

    Args:
        client: OpenAI client instance.
        prompt: Text prompt to complete.
        model: Model name.
        temperature: Sampling temperature.
        max_tokens: Maximum tokens to generate.
        top_p: Nucleus sampling probability.

    Returns:
        ``Completion`` object.
    """
    logger.info("Sending text completion (model=%s, prompt_len=%d)", model, len(prompt))
    return client.completions.create(
        model=model,
        prompt=prompt,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
    )
