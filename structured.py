"""Structured output support via OpenAI-compatible JSON Schema mode.

Supports three response modes:

1. **Pydantic model** — pass a ``BaseModel`` subclass, get a validated instance back::

       class City(BaseModel):
           name: str

       result = structured("Extract the city", "extraction", City)
       print(result.name)

2. **Raw dict schema** — pass a JSON Schema dict, get a plain dict back::

       result = structured("Extract the city", "extraction", {"type": "object", ...})

3. **Plain text** — pass no response_model, get the raw string content.
"""

from __future__ import annotations

import json
from typing import Any, TypeVar, Union

from pydantic import BaseModel

from ai import chat

T = TypeVar("T", bound=BaseModel)


def _add_additional_properties(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively add ``additionalProperties: false`` to all object types.

    Required by OpenAI's strict structured output mode — schemas without
    this field are rejected.
    """
    if isinstance(schema, dict):
        if schema.get("type") == "object" and "additionalProperties" not in schema:
            schema["additionalProperties"] = False
        for value in schema.values():
            if isinstance(value, dict):
                _add_additional_properties(value)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        _add_additional_properties(item)
    return schema


def structured(
    user_prompt: str,
    task_name: str,
    response_model: Union[type[T], dict[str, Any], None] = None,
    *,
    system_prompt: str = "You are a helpful assistant.",
    model: str = "openai/gpt-4o-mini",
    max_output_tokens: int = 4096,
) -> Any:
    """Call the AI with structured output constraints.

    Args:
        user_prompt: The user message / task description.
        task_name: Schema name (used in the ``json_schema`` envelope).
        response_model: A Pydantic BaseModel subclass, a raw JSON Schema dict,
            or None for plain text.
        system_prompt: System-level instruction for the model.
        model: OpenRouter model identifier.
        max_output_tokens: Token cap per response.

    Returns:
        A validated Pydantic instance, a plain dict, or a raw string
        depending on ``response_model``.
    """
    response_format: dict[str, Any] | None = None

    if response_model is not None:
        if isinstance(response_model, dict):
            schema = _add_additional_properties(response_model)
        else:
            schema = _add_additional_properties(response_model.model_json_schema())

        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": task_name,
                "strict": True,
                "schema": schema,
            },
        }

    messages = [{"role": "user", "content": user_prompt}]

    data = chat(
        messages,
        model=model,
        system_prompt=system_prompt,
        max_output_tokens=max_output_tokens,
        response_format=response_format,
    )

    content: str = data["choices"][0]["message"]["content"]

    if response_model is None:
        return content
    if isinstance(response_model, dict):
        return json.loads(content)
    return response_model.model_validate_json(content)
