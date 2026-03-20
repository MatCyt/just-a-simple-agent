# Tool Dataclass, Configurable AI, and Structured Output — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace manual tool definitions with a `Tool` dataclass, make `ai.py` configurable, and add a standalone structured output module.

**Architecture:** Three independent improvements layered bottom-up: `ai.py` gains parameters (no new deps), `structured.py` is added as a new standalone module (uses existing `pydantic` dep), then `agent.py` gets the `Tool` dataclass and its agent function is refactored to accept tools as a parameter.

**Tech Stack:** Python 3.14, requests, pydantic, pytest, ruff

**Spec:** `docs/superpowers/specs/2026-03-20-tool-dataclass-and-ai-improvements-design.md`

---

### Task 1: Make `ai.py` configurable

**Files:**
- Modify: `ai.py`
- Create: `tests/test_ai.py`

- [ ] **Step 1: Create test file with tests for new parameters**

```python
"""Tests for ai.chat() parameter handling."""

from unittest.mock import MagicMock, patch

import pytest

from ai import chat


@pytest.fixture
def _mock_openrouter_response():
    """Mock a successful OpenRouter API response."""
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "choices": [{"message": {"role": "assistant", "content": "hello"}}],
    }
    mock_response.raise_for_status = MagicMock()
    return mock_response


class TestChatParameters:
    """Test that chat() sends correct parameters to the API."""

    def test_default_model_is_haiku(self, _mock_openrouter_response: MagicMock) -> None:
        """Default model should be anthropic/claude-haiku-4.5."""
        with patch("ai.requests.post", return_value=_mock_openrouter_response) as mock_post:
            chat([{"role": "user", "content": "hi"}])
            payload = mock_post.call_args.kwargs["json"]
            assert payload["model"] == "anthropic/claude-haiku-4.5"

    def test_custom_model(self, _mock_openrouter_response: MagicMock) -> None:
        """Caller can override the model."""
        with patch("ai.requests.post", return_value=_mock_openrouter_response) as mock_post:
            chat([{"role": "user", "content": "hi"}], model="openai/gpt-4o")
            payload = mock_post.call_args.kwargs["json"]
            assert payload["model"] == "openai/gpt-4o"

    def test_system_prompt_prepended(self, _mock_openrouter_response: MagicMock) -> None:
        """System prompt should be prepended as first message."""
        with patch("ai.requests.post", return_value=_mock_openrouter_response) as mock_post:
            messages = [{"role": "user", "content": "hi"}]
            chat(messages, system_prompt="Be brief.")
            payload = mock_post.call_args.kwargs["json"]
            assert payload["messages"][0] == {"role": "system", "content": "Be brief."}
            assert payload["messages"][1] == {"role": "user", "content": "hi"}

    def test_system_prompt_does_not_mutate_caller_list(self, _mock_openrouter_response: MagicMock) -> None:
        """Caller's message list should not be modified."""
        with patch("ai.requests.post", return_value=_mock_openrouter_response):
            messages = [{"role": "user", "content": "hi"}]
            chat(messages, system_prompt="Be brief.")
            assert len(messages) == 1

    def test_no_system_prompt_by_default(self, _mock_openrouter_response: MagicMock) -> None:
        """Without system_prompt, messages should pass through unchanged."""
        with patch("ai.requests.post", return_value=_mock_openrouter_response) as mock_post:
            messages = [{"role": "user", "content": "hi"}]
            chat(messages)
            payload = mock_post.call_args.kwargs["json"]
            assert payload["messages"] == messages

    def test_max_output_tokens_sent(self, _mock_openrouter_response: MagicMock) -> None:
        """max_output_tokens should be sent as max_tokens in payload."""
        with patch("ai.requests.post", return_value=_mock_openrouter_response) as mock_post:
            chat([{"role": "user", "content": "hi"}], max_output_tokens=1024)
            payload = mock_post.call_args.kwargs["json"]
            assert payload["max_tokens"] == 1024

    def test_max_output_tokens_default(self, _mock_openrouter_response: MagicMock) -> None:
        """Default max_output_tokens should be 4096."""
        with patch("ai.requests.post", return_value=_mock_openrouter_response) as mock_post:
            chat([{"role": "user", "content": "hi"}])
            payload = mock_post.call_args.kwargs["json"]
            assert payload["max_tokens"] == 4096

    def test_tools_passed_through(self, _mock_openrouter_response: MagicMock) -> None:
        """Tools should still be passed through when provided."""
        tools = [{"type": "function", "function": {"name": "test"}}]
        with patch("ai.requests.post", return_value=_mock_openrouter_response) as mock_post:
            chat([{"role": "user", "content": "hi"}], tools)
            payload = mock_post.call_args.kwargs["json"]
            assert payload["tools"] == tools

    def test_backward_compatible_positional_args(self, _mock_openrouter_response: MagicMock) -> None:
        """Existing callers using positional args should still work."""
        with patch("ai.requests.post", return_value=_mock_openrouter_response):
            # This is how agent.py currently calls chat()
            result = chat([{"role": "user", "content": "hi"}], None)
            assert result["choices"][0]["message"]["content"] == "hello"
```

Write this to `tests/test_ai.py`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_ai.py -v`
Expected: FAIL — `chat()` does not accept `model`, `system_prompt`, or `max_output_tokens` yet.

- [ ] **Step 3: Implement the changes in `ai.py`**

Replace the entire `chat()` function in `ai.py` with:

```python
"""AI chat client for OpenRouter API."""

from __future__ import annotations

from typing import Any

import requests

from config import OPENROUTER_API_KEY

_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_REQUEST_TIMEOUT = 60


def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    model: str = "anthropic/claude-haiku-4.5",
    system_prompt: str | None = None,
    max_output_tokens: int = 4096,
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_ai.py -v`
Expected: All 9 tests PASS.

- [ ] **Step 5: Run linter**

Run: `ruff check ai.py tests/test_ai.py`
Expected: No errors (or fix any that appear).

- [ ] **Step 6: Commit**

```bash
git add ai.py tests/test_ai.py
git commit -m "feat: make ai.chat() configurable with model, system_prompt, max_output_tokens"
```

---

### Task 2: Add structured output module

**Files:**
- Create: `structured.py`
- Create: `tests/test_structured.py`

- [ ] **Step 1: Write tests for `_add_additional_properties` and `call_structured`**

```python
"""Tests for structured output module."""

import json
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from structured import _add_additional_properties, call_structured


class TestAddAdditionalProperties:
    """Test the recursive additionalProperties injection."""

    def test_adds_to_simple_object(self) -> None:
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        result = _add_additional_properties(schema)
        assert result["additionalProperties"] is False

    def test_does_not_overwrite_existing(self) -> None:
        schema = {"type": "object", "additionalProperties": True}
        result = _add_additional_properties(schema)
        assert result["additionalProperties"] is True

    def test_recurses_into_nested_objects(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "inner": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}},
                },
            },
        }
        result = _add_additional_properties(schema)
        assert result["additionalProperties"] is False
        assert result["properties"]["inner"]["additionalProperties"] is False

    def test_recurses_into_arrays(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "items": [
                    {"type": "object", "properties": {"a": {"type": "string"}}},
                ],
            },
        }
        result = _add_additional_properties(schema)
        assert result["properties"]["items"][0]["additionalProperties"] is False

    def test_ignores_non_object_types(self) -> None:
        schema = {"type": "string"}
        result = _add_additional_properties(schema)
        assert "additionalProperties" not in result


class SampleModel(BaseModel):
    """A test Pydantic model."""

    name: str
    age: int


@pytest.fixture
def _mock_response():
    """Mock a successful OpenRouter response with structured content."""
    mock = MagicMock()
    mock.raise_for_status = MagicMock()
    mock.json.return_value = {
        "choices": [{"message": {"content": '{"name": "Alice", "age": 30}'}}],
    }
    return mock


class TestCallStructured:
    """Test call_structured return modes."""

    def test_returns_pydantic_model(self, _mock_response: MagicMock) -> None:
        with patch("structured.requests.post", return_value=_mock_response):
            result = call_structured("test", "task", response_model=SampleModel)
            assert isinstance(result, SampleModel)
            assert result.name == "Alice"
            assert result.age == 30

    def test_returns_dict_for_dict_schema(self, _mock_response: MagicMock) -> None:
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"],
        }
        with patch("structured.requests.post", return_value=_mock_response):
            result = call_structured("test", "task", response_model=schema)
            assert isinstance(result, dict)
            assert result == {"name": "Alice", "age": 30}

    def test_returns_raw_string_when_no_model(self) -> None:
        mock = MagicMock()
        mock.raise_for_status = MagicMock()
        mock.json.return_value = {
            "choices": [{"message": {"content": "plain text answer"}}],
        }
        with patch("structured.requests.post", return_value=mock):
            result = call_structured("test", "task", response_model=None)
            assert result == "plain text answer"

    def test_payload_includes_response_format_for_pydantic(self, _mock_response: MagicMock) -> None:
        with patch("structured.requests.post", return_value=_mock_response) as mock_post:
            call_structured("test", "task", response_model=SampleModel)
            payload = mock_post.call_args.kwargs["json"]
            assert "response_format" in payload
            assert payload["response_format"]["type"] == "json_schema"
            assert payload["response_format"]["json_schema"]["name"] == "task"
            assert payload["response_format"]["json_schema"]["strict"] is True

    def test_payload_has_no_response_format_when_none(self) -> None:
        mock = MagicMock()
        mock.raise_for_status = MagicMock()
        mock.json.return_value = {
            "choices": [{"message": {"content": "hi"}}],
        }
        with patch("structured.requests.post", return_value=mock) as mock_post:
            call_structured("test", "task", response_model=None)
            payload = mock_post.call_args.kwargs["json"]
            assert "response_format" not in payload

    def test_custom_model_and_system_prompt(self, _mock_response: MagicMock) -> None:
        with patch("structured.requests.post", return_value=_mock_response) as mock_post:
            call_structured(
                "test",
                "task",
                response_model=SampleModel,
                model="openai/gpt-4o",
                system_prompt="Be precise.",
            )
            payload = mock_post.call_args.kwargs["json"]
            assert payload["model"] == "openai/gpt-4o"
            assert payload["messages"][0] == {"role": "system", "content": "Be precise."}
```

Write this to `tests/test_structured.py`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_structured.py -v`
Expected: FAIL — `structured` module does not exist yet.

- [ ] **Step 3: Create `structured.py`**

```python
"""Structured output via OpenRouter with optional Pydantic validation."""

from __future__ import annotations

import json
from typing import Any, TypeVar, Union

import requests
from pydantic import BaseModel

from config import OPENROUTER_API_KEY

_OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
_REQUEST_TIMEOUT = 60

T = TypeVar("T", bound=BaseModel)


def _add_additional_properties(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively add additionalProperties: false to all object types.

    Required for OpenAI strict structured outputs mode.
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


def call_structured(
    user_prompt: str,
    task_name: str,
    response_model: Union[type[T], dict[str, Any], None] = None,
    *,
    system_prompt: str = "You are a helpful assistant.",
    model: str = "anthropic/claude-haiku-4.5",
    timeout: int = 60,
) -> Any:
    """Call OpenRouter and return a structured or plain-text response.

    Args:
        user_prompt: The user message / task description.
        task_name: The name of the task (used as the json_schema name).
        response_model: A Pydantic BaseModel subclass, a raw JSON-schema dict,
                        or None to get back the raw string content.
        system_prompt: System-level instruction for the model.
        model: OpenRouter model identifier.
        timeout: Request timeout in seconds.

    Returns:
        A validated Pydantic instance when response_model is a BaseModel subclass,
        a plain dict when response_model is a dict schema,
        or a raw string when response_model is None.
    """
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    if response_model is not None:
        if isinstance(response_model, dict):
            schema = _add_additional_properties(response_model)
        else:
            schema = _add_additional_properties(response_model.model_json_schema())

        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": task_name,
                "strict": True,
                "schema": schema,
            },
        }

    response = requests.post(
        _OPENROUTER_URL,
        headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}"},
        json=payload,
        timeout=timeout,
    )
    response.raise_for_status()
    content = response.json()["choices"][0]["message"]["content"]

    if response_model is None:
        return content
    if isinstance(response_model, dict):
        return json.loads(content)
    return response_model.model_validate_json(content)
```

Write this to `structured.py`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_structured.py -v`
Expected: All 11 tests PASS.

- [ ] **Step 5: Run linter**

Run: `ruff check structured.py tests/test_structured.py`
Expected: No errors (or fix any that appear).

- [ ] **Step 6: Commit**

```bash
git add structured.py tests/test_structured.py
git commit -m "feat: add structured output module with Pydantic validation"
```

---

### Task 3: Add `Tool` dataclass and `_infer_parameters` to `agent.py`

**Files:**
- Modify: `agent.py`
- Create: `tests/test_tool.py`

- [ ] **Step 1: Write tests for `_infer_parameters`, `Tool.from_function`, and `Tool.to_openai_schema`**

```python
"""Tests for Tool dataclass, from_function, and _infer_parameters."""

import json

import pytest

from agent import Tool, _infer_parameters


# ── _infer_parameters ──────────────────────────────────────


class TestInferParameters:
    """Test JSON Schema inference from function signatures."""

    def test_basic_types(self) -> None:
        def fn(a: str, b: int, c: float, d: bool) -> None: ...
        result = _infer_parameters(fn)
        assert result["properties"]["a"] == {"type": "string"}
        assert result["properties"]["b"] == {"type": "integer"}
        assert result["properties"]["c"] == {"type": "number"}
        assert result["properties"]["d"] == {"type": "boolean"}

    def test_collection_types(self) -> None:
        def fn(a: list, b: dict) -> None: ...
        result = _infer_parameters(fn)
        assert result["properties"]["a"] == {"type": "array"}
        assert result["properties"]["b"] == {"type": "object"}

    def test_no_hint_defaults_to_string(self) -> None:
        def fn(a) -> None: ...
        result = _infer_parameters(fn)
        assert result["properties"]["a"] == {"type": "string"}

    def test_required_vs_optional(self) -> None:
        def fn(required: str, optional: str = "default") -> None: ...
        result = _infer_parameters(fn)
        assert result["required"] == ["required"]

    def test_all_required(self) -> None:
        def fn(a: int, b: int) -> None: ...
        result = _infer_parameters(fn)
        assert result["required"] == ["a", "b"]

    def test_none_required(self) -> None:
        def fn(a: int = 1, b: int = 2) -> None: ...
        result = _infer_parameters(fn)
        assert result["required"] == []

    def test_schema_structure(self) -> None:
        def fn(x: str) -> None: ...
        result = _infer_parameters(fn)
        assert result["type"] == "object"
        assert "properties" in result
        assert "required" in result


# ── Tool.from_function ─────────────────────────────────────


class TestToolFromFunction:
    """Test Tool construction from plain functions."""

    def test_infers_name(self) -> None:
        def my_tool(x: str) -> str:
            """A tool."""
            return x
        tool = Tool.from_function(my_tool)
        assert tool.name == "my_tool"

    def test_infers_description_from_docstring(self) -> None:
        def my_tool(x: str) -> str:
            """Does something useful."""
            return x
        tool = Tool.from_function(my_tool)
        assert tool.description == "Does something useful."

    def test_falls_back_to_name_when_no_docstring(self) -> None:
        def my_tool(x: str) -> str:
            return x
        tool = Tool.from_function(my_tool)
        assert tool.description == "my_tool"

    def test_explicit_name_overrides(self) -> None:
        def my_tool(x: str) -> str:
            """A tool."""
            return x
        tool = Tool.from_function(my_tool, name="custom_name")
        assert tool.name == "custom_name"

    def test_explicit_description_overrides(self) -> None:
        def my_tool(x: str) -> str:
            """Original."""
            return x
        tool = Tool.from_function(my_tool, description="Custom description")
        assert tool.description == "Custom description"

    def test_explicit_parameters_overrides_inference(self) -> None:
        def my_tool(x: str) -> str:
            """A tool."""
            return x
        custom_params = {
            "type": "object",
            "properties": {"x": {"type": "string", "description": "The input"}},
            "required": ["x"],
        }
        tool = Tool.from_function(my_tool, parameters=custom_params)
        assert tool.parameters == custom_params

    def test_infers_parameters_when_not_provided(self) -> None:
        def my_tool(a: int, b: float) -> str:
            """A tool."""
            return "ok"
        tool = Tool.from_function(my_tool)
        assert tool.parameters["properties"]["a"] == {"type": "integer"}
        assert tool.parameters["properties"]["b"] == {"type": "number"}

    def test_execute_unpacks_dict_to_kwargs(self) -> None:
        def add(a: float, b: float) -> float:
            """Add."""
            return a + b
        tool = Tool.from_function(add)
        result = tool.execute({"a": 10, "b": 20})
        assert result == "30.0"

    def test_execute_returns_string_for_non_string_result(self) -> None:
        def get_list() -> list:
            """Return a list."""
            return [1, 2, 3]
        tool = Tool.from_function(get_list)
        result = tool.execute({})
        assert result == "[1, 2, 3]"

    def test_execute_passes_through_string_result(self) -> None:
        def greet(name: str) -> str:
            """Greet."""
            return f"hello {name}"
        tool = Tool.from_function(greet)
        result = tool.execute({"name": "world"})
        assert result == "hello world"


# ── Tool.to_openai_schema ─────────────────────────────────


class TestToolToOpenaiSchema:
    """Test OpenAI tool schema generation."""

    def test_schema_structure(self) -> None:
        def my_tool(x: str) -> str:
            """A tool."""
            return x
        tool = Tool.from_function(my_tool)
        schema = tool.to_openai_schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "my_tool"
        assert schema["function"]["description"] == "A tool."
        assert schema["function"]["parameters"]["properties"]["x"] == {"type": "string"}
```

Write this to `tests/test_tool.py`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_tool.py -v`
Expected: FAIL — `Tool` and `_infer_parameters` don't exist in `agent.py` yet.

- [ ] **Step 3: Add `Tool` dataclass and `_infer_parameters` to top of `agent.py`**

Replace the entire contents of `agent.py` with:

```python
"""Agent orchestrator with Tool dataclass and tool-calling loop."""

from __future__ import annotations

import inspect
import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints

from ai import chat

logger = logging.getLogger(__name__)

_JSON_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _infer_parameters(fn: Callable) -> dict[str, Any]:
    """Infer JSON Schema parameters from function type hints."""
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
    execute: Callable[[dict[str, Any]], str]

    @staticmethod
    def from_function(
        fn: Callable,
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
    ) -> "Tool":
        """Build a Tool from a Python function.

        Infers name from fn.__name__, description from docstring,
        and parameters from type hints when not provided explicitly.
        """
        tool_name = name or fn.__name__
        tool_desc = description or (inspect.getdoc(fn) or tool_name)

        if parameters is None:
            parameters = _infer_parameters(fn)

        def _execute(args: dict[str, Any]) -> str:
            result = fn(**args)
            if not isinstance(result, str):
                result = json.dumps(result)
            return result

        return Tool(
            name=tool_name,
            description=tool_desc,
            parameters=parameters,
            execute=_execute,
        )

    def to_openai_schema(self) -> dict[str, Any]:
        """Convert to OpenAI function-calling tool format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _execute_tools(
    tool_calls: list[dict[str, Any]],
    tool_map: dict[str, Tool],
) -> list[dict[str, Any]]:
    """Execute a batch of tool calls and return the corresponding tool messages."""
    tool_messages: list[dict[str, Any]] = []
    for tc in tool_calls:
        fn_name = tc["function"]["name"]
        call_id = tc["id"]

        try:
            args = json.loads(tc["function"]["arguments"])
        except json.JSONDecodeError as e:
            tool_messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": fn_name,
                "content": f"Error: malformed tool arguments: {e}",
            })
            continue

        tool = tool_map.get(fn_name)
        if not tool:
            tool_messages.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": fn_name,
                "content": f"Error: unknown tool '{fn_name}'. Available: {', '.join(tool_map)}",
            })
            continue

        try:
            result = tool.execute(args)
        except Exception as e:  # noqa: BLE001
            result = f"Error executing tool '{fn_name}': {e}"

        tool_messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": fn_name,
            "content": result,
        })
    return tool_messages


def agent(
    user_input: str,
    history: list[dict[str, Any]],
    tools: list[Tool] | None = None,
    *,
    model: str = "anthropic/claude-haiku-4.5",
    system_prompt: str | None = None,
    max_tool_calls: int = 10,
) -> str | None:
    """Run the agent loop: send user input, execute tools, and return the final response."""
    tool_map = {t.name: t for t in tools} if tools else {}
    tool_schemas = [t.to_openai_schema() for t in tools] if tools else None

    history.append({"role": "user", "content": user_input})

    for i in range(max_tool_calls):
        answer = chat(history, tool_schemas, model=model, system_prompt=system_prompt)
        message: dict[str, Any] = answer["choices"][0]["message"]
        logger.debug("message %d: %s", i, message)
        tool_calls = message.get("tool_calls")

        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": message.get("content"),
        }
        if tool_calls:
            assistant_message["tool_calls"] = tool_calls
        history.append(assistant_message)

        if not tool_calls:
            return message.get("content")

        history.extend(_execute_tools(tool_calls, tool_map))

    logger.warning("Agent reached max tool call limit (%d) without producing a final response", max_tool_calls)
    return None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_tool.py -v`
Expected: All 18 tests PASS.

- [ ] **Step 5: Run linter**

Run: `ruff check agent.py tests/test_tool.py`
Expected: No errors.

- [ ] **Step 6: Commit**

```bash
git add agent.py tests/test_tool.py
git commit -m "feat: add Tool dataclass with from_function() and refactor agent loop"
```

---

### Task 4: Migrate tool files to use `Tool` instances

**Files:**
- Modify: `tools/add.py`
- Modify: `tools/multiply.py`
- Modify: `tools/web_search.py`
- Modify: `tools/generate_image.py`
- Modify: `interaction.py`

- [ ] **Step 1: Rewrite `tools/add.py`**

```python
"""Tool for adding two numbers."""

from agent import Tool


def add(a: float, b: float) -> float:
    """Add two numbers and return the result."""
    return a + b


tool = Tool.from_function(add)
```

- [ ] **Step 2: Rewrite `tools/multiply.py`**

```python
"""Tool for multiplying two numbers."""

from agent import Tool


def multiply(a: float, b: float) -> float:
    """Multiply two numbers and return the result."""
    return a * b


tool = Tool.from_function(multiply)
```

- [ ] **Step 3: Rewrite `tools/web_search.py`**

Replace the `definition` dict and add `Tool` import. Keep the `web_search` function body unchanged:

```python
"""Tool for web search via OpenRouter."""

import requests

from agent import Tool
from config import OPENROUTER_API_KEY

_REQUEST_TIMEOUT = 60


def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for real-time information. Returns an AI-generated answer with source citations."""
    response = requests.post(
        "https://openrouter.ai/api/v1/responses",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": "openai/o4-mini",
            "input": query,
            "plugins": [{"id": "web", "max_results": max_results}],
            "max_output_tokens": 9000,
        },
        timeout=_REQUEST_TIMEOUT,
    )
    response.raise_for_status()

    data = response.json()

    if data.get("status") != "completed":
        return f"Web search failed: {data.get('error', 'unknown error')}"

    output = data.get("output", [])
    message = next((o for o in output if o.get("type") == "message"), None)
    if not message:
        return "No results found."

    content = message.get("content", [])
    text_content = next((c for c in content if c.get("type") == "output_text"), None)
    if not text_content:
        return "No results found."

    text = text_content.get("text", "")
    annotations = text_content.get("annotations", [])

    citations = [a for a in annotations if a.get("type") == "url_citation"]
    if citations:
        unique_urls = list(dict.fromkeys(a["url"] for a in citations))
        footnotes = "\n".join(f"[{i + 1}] {url}" for i, url in enumerate(unique_urls))
        return f"{text}\n\nSources:\n{footnotes}"

    return text


tool = Tool.from_function(
    web_search,
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query to look up on the web",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of search results to retrieve (1-25, default 5)",
            },
        },
        "required": ["query"],
    },
)
```

- [ ] **Step 4: Rewrite `tools/generate_image.py`**

Replace the `definition` dict and add `Tool` import. Keep the function bodies unchanged:

```python
"""Tool for AI image generation."""

import base64
import re
from datetime import UTC, datetime
from pathlib import Path

import requests

from agent import Tool
from config import OPENROUTER_API_KEY

OUTPUT_DIR = Path(__file__).parent.parent / "output"

_REQUEST_TIMEOUT = 120


def _slugify(text: str, max_len: int = 40) -> str:
    """Convert text to a filesystem-safe slug."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len]


def generate_image(prompt: str, aspect_ratio: str = "1:1") -> str:
    """Generate an image from a text prompt and save it to disk."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": "google/gemini-3.1-flash-image-preview",
        "messages": [{"role": "user", "content": prompt}],
        "modalities": ["image"],
        "image_config": {"aspect_ratio": aspect_ratio},
    }

    response = requests.post(url, headers=headers, json=payload, timeout=_REQUEST_TIMEOUT)
    response.raise_for_status()
    result = response.json()

    if "error" in result:
        return f"Error: {result['error'].get('message', result['error'])}"

    message = result["choices"][0]["message"]
    images = message.get("images", [])

    if not images:
        return "No images were returned by the model."

    saved_paths: list[str] = []
    timestamp = datetime.now(tz=UTC).strftime("%Y%m%d_%H%M%S")
    slug = _slugify(prompt)

    for i, image in enumerate(images):
        data_url = image["image_url"]["url"]
        header, b64_data = data_url.split(",", 1)
        ext = "png"
        if "image/jpeg" in header:
            ext = "jpg"
        elif "image/webp" in header:
            ext = "webp"

        suffix = f"_{i}" if len(images) > 1 else ""
        filename = f"{timestamp}_{slug}{suffix}.{ext}"
        filepath = OUTPUT_DIR / filename

        filepath.write_bytes(base64.b64decode(b64_data))
        saved_paths.append(str(filepath))

    return f"Saved {len(saved_paths)} image(s): {', '.join(saved_paths)}"


tool = Tool.from_function(
    generate_image,
    parameters={
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "description": "A detailed text description of the image to generate",
            },
            "aspect_ratio": {
                "type": "string",
                "description": "Aspect ratio for the image (e.g. '1:1', '16:9', '9:16', '4:3')",
                "default": "1:1",
            },
        },
        "required": ["prompt"],
    },
)
```

- [ ] **Step 5: Update `interaction.py`**

```python
"""Example interaction script for the agent."""

import logging
from typing import Any

from agent import agent
from tools.add import tool as add_tool
from tools.generate_image import tool as generate_image_tool
from tools.multiply import tool as multiply_tool
from tools.web_search import tool as web_search_tool

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

tools = [add_tool, multiply_tool, generate_image_tool, web_search_tool]

history: list[dict[str, Any]] = []
answer = agent("what is the 10 + 20 * 30 + 10?", history, tools=tools)
logger.info(answer)

# "how much is 10+30? and how much is 10*30?"
```

- [ ] **Step 6: Run all tests**

Run: `pytest tests/ -v`
Expected: All tests PASS (test_ai + test_structured + test_tool).

- [ ] **Step 7: Run linter on all changed files**

Run: `ruff check tools/add.py tools/multiply.py tools/web_search.py tools/generate_image.py interaction.py`
Expected: No errors.

- [ ] **Step 8: Commit**

```bash
git add tools/add.py tools/multiply.py tools/web_search.py tools/generate_image.py interaction.py
git commit -m "refactor: migrate all tools to Tool dataclass, update interaction.py"
```

---

### Task 5: Final validation

**Files:** None (verification only)

- [ ] **Step 1: Run full test suite**

Run: `pytest tests/ -v`
Expected: All tests PASS.

- [ ] **Step 2: Run linter on entire project**

Run: `ruff check .`
Expected: No errors.

- [ ] **Step 3: Verify imports work end-to-end**

Run: `python -c "from interaction import *"` (or `python -c "from tools.add import tool; print(tool.to_openai_schema())"`)
Expected: No import errors. Schema prints correctly.
