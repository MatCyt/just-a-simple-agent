"""AI chat client for OpenRouter API."""

from __future__ import annotations

from typing import Any

import requests

from config import DEFAULT_MODEL, OPENROUTER_API_KEY

_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_REQUEST_TIMEOUT = 60


def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    model: str = DEFAULT_MODEL,
    system_prompt: str | None = None,
    max_output_tokens: int = 4096,
    response_format: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send a chat completion request to the OpenRouter API."""
    all_messages = list(messages)
    if system_prompt is not None:
        all_messages.insert(0, {"role": "system", "content": system_prompt})

    payload: dict[str, Any] = {
        "model": model,
        "messages": all_messages,
        "max_tokens": max_output_tokens,
    }

    if tools:
        payload["tools"] = tools
    if response_format is not None:
        payload["response_format"] = response_format

    response = requests.post(
        _OPENROUTER_URL,
        headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
        json=payload,
        timeout=_REQUEST_TIMEOUT,
    )
    response.raise_for_status()

    data: dict[str, Any] = response.json()
    if "error" in data:
        raise ValueError(data["error"].get("message", data["error"]))

    return data
