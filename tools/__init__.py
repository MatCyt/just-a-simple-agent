"""Tool dataclass and registry utilities.

The Tool dataclass unifies a tool's schema and implementation into a single object.

Two ways to create a Tool:

1. **from_function()** — auto-infers schema from type hints and docstring.
   Good for simple tools where type hints tell the whole story::

       Tool.from_function(add)

2. **Explicit construction** — pass your own parameters dict.
   Required when the schema needs descriptions, defaults, or enums
   that type hints can't express::

       Tool(name="generate_image", description="...", parameters={...}, execute=generate_image)
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints

_JSON_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _infer_parameters(fn: Callable[..., Any]) -> dict[str, Any]:
    """Infer a JSON Schema ``parameters`` object from function type hints.

    Maps Python types to JSON Schema types via ``_JSON_TYPE_MAP``.
    Parameters without a default value are marked as required.
    """
    hints = get_type_hints(fn)
    sig = inspect.signature(fn)
    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in sig.parameters.items():
        json_type = _JSON_TYPE_MAP.get(hints.get(param_name, str), "string")
        properties[param_name] = {"type": json_type}
        if param.default is inspect.Parameter.empty:
            required.append(param_name)

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


@dataclass
class Tool:
    """A self-contained tool: schema + execution logic."""

    name: str
    description: str
    parameters: dict[str, Any]
    execute: Callable[..., Any]

    @staticmethod
    def from_function(
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> Tool:
        """Build a Tool by inferring schema from a Python function.

        Args:
            fn: The function to wrap. Can be sync or return any JSON-serialisable value.
            name: Override for the tool name (defaults to ``fn.__name__``).
            description: Override for the description (defaults to docstring).
            parameters: Override for the JSON Schema parameters dict.
                When provided, skips inference entirely — use this for rich
                schemas with per-parameter descriptions, defaults, or enums.
        """
        tool_name = name or fn.__name__
        tool_desc = description or (inspect.getdoc(fn) or tool_name)

        if parameters is None:
            parameters = _infer_parameters(fn)

        def _execute(**kwargs: Any) -> str:
            result = fn(**kwargs)
            if not isinstance(result, str):
                result = json.dumps(result)
            return result

        return Tool(
            name=tool_name,
            description=tool_desc,
            parameters=parameters,
            execute=_execute,
        )

    def to_schema(self) -> dict[str, Any]:
        """Convert to OpenAI function-calling tool format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
