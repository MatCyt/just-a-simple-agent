# Tool Dataclass, Configurable AI, and Structured Output

**Date:** 2026-03-20
**Status:** Approved

## Summary

Three improvements to the agent framework, inspired by a reviewed reference project:

1. **Configurable system prompt & model in `ai.py`**
2. **Standalone structured output module (`structured.py`)**
3. **`Tool` dataclass with `from_function()` in `agent.py`**, replacing the current manual definition dict + function pattern

## 1. `ai.py` — Configurable System Prompt & Model

### Current State

`chat()` takes `messages` and `tools`. Model is hardcoded to `"anthropic/claude-haiku-4.5"`.

### Change

Add `model`, `system_prompt`, and `max_output_tokens` as parameters with defaults:

```python
def chat(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    model: str = "anthropic/claude-haiku-4.5",
    system_prompt: str | None = None,
    max_output_tokens: int = 4096,
) -> dict[str, Any]:
```

- `system_prompt`: when provided, a **copy** of the messages list is created with `{"role": "system", ...}` prepended. The caller's list is never mutated.
- `max_output_tokens`: sent as `"max_tokens"` in the API payload. This is a behavior change — currently the API chooses its own default; now it will default to 4096 explicitly.
- `*` forces keyword-only for new params — existing callers (`chat(history, tools_definitions)`) work unchanged.

## 2. `structured.py` — Standalone Structured Output Module

### New file, new dependency

A single `call_structured()` function that calls OpenRouter with JSON Schema response format.

```python
def call_structured(
    user_prompt: str,
    task_name: str,
    response_model: type[BaseModel] | dict[str, Any] | None = None,
    *,
    system_prompt: str = "You are a helpful assistant.",
    model: str = "anthropic/claude-haiku-4.5",
    timeout: int = 60,
) -> BaseModel | dict | str:
```

**Three return modes** based on `response_model`:
- `BaseModel` subclass — returns a validated Pydantic instance
- `dict` (raw JSON Schema) — returns a parsed `dict`
- `None` — returns raw string (no structured format)

**Includes** `_add_additional_properties()` recursive helper — OpenAI strict mode requires `additionalProperties: false` on all object types.

**Uses `requests` directly**, not `ai.chat()`. Structured output has a different payload shape (`response_format` instead of `tools`), so sharing the HTTP call would mean awkward conditional logic.

**New dependency:** `pydantic` added to `pyproject.toml`.

## 3. `Tool` Dataclass & Agent Refactor in `agent.py`

### Tool dataclass

Lives at the top of `agent.py`:

```python
@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    execute: Callable[[dict], str]
```

- `from_function(fn, *, name=None, description=None, parameters=None)` — static factory. Infers name from `fn.__name__`, description from docstring, parameters from type hints. Explicit `parameters` override inference for tools needing rich schemas.
- `to_openai_schema()` — returns `{"type": "function", "function": {...}}` dict.

### `_infer_parameters(fn)` helper

Reads type hints via `get_type_hints()` + `inspect.signature()`. Detects required vs optional from default values.

**Complete type mapping:**

| Python type | JSON Schema type |
|-------------|-----------------|
| `str` | `"string"` |
| `int` | `"integer"` |
| `float` | `"number"` |
| `bool` | `"boolean"` |
| `list` | `"array"` |
| `dict` | `"object"` |
| (no hint) | `"string"` (fallback) |

**Limitation:** `_infer_parameters` produces bare-bones schemas — just `"type"` and `"required"`. It cannot infer per-parameter `"description"` or `"default"` fields. Tools needing those (like `generate_image`, `web_search`) pass explicit `parameters` to `from_function()`.

### Key difference from reference: synchronous

The `_execute` wrapper in `from_function()` calls `fn(**args)` directly (no async/await). It unpacks the dict into keyword arguments, so the original function receives named params. Non-string return values are `json.dumps()`'d to ensure `execute` always returns `str`.

**`execute` contract:** `Tool.execute` takes a single `dict` argument (the parsed tool call arguments from the LLM) and returns a `str`. The `agent()` loop calls `tool.execute(args)` — it does not unpack or stringify.

### Agent function signature change

```python
def agent(
    user_input: str,
    history: list[dict[str, Any]],
    tools: list[Tool] | None = None,
    *,
    model: str = "anthropic/claude-haiku-4.5",
    system_prompt: str | None = None,
    max_tool_calls: int = 10,
) -> str | None:
```

- `tools` becomes a parameter instead of module-level globals.
- `model` and `system_prompt` pass through to `chat()`.
- Module-level `TOOLS` dict and `tools_definitions` list removed — built from the `tools` parameter.
- `_execute_tools` uses `tool.execute(args)` instead of dict lookup.

### Circular import note

Tool files use `from agent import Tool`. This is safe because after the refactor, `agent.py` no longer imports from `tools/` — that responsibility moves to `interaction.py` (or whatever script assembles the tool list). The import graph is: `interaction.py` → `tools/*.py` → `agent.py` → `ai.py` — no cycles.

## 4. Tool File Changes

### Simple tools (`add.py`, `multiply.py`)

Drop the `definition` dict. Export a `Tool` instance via `from_function()`:

```python
from agent import Tool

def add(a: float, b: float) -> float:
    """Add two numbers and return the result."""
    return a + b

tool = Tool.from_function(add)
```

### Complex tools (`web_search.py`, `generate_image.py`)

Pass explicit `parameters` to `from_function()` to preserve per-parameter descriptions:

```python
from agent import Tool

def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for real-time information..."""
    ...

tool = Tool.from_function(web_search, parameters={...})
```

### `interaction.py`

Imports `tool` from each module, passes list to `agent()`:

```python
from tools.add import tool as add_tool
# ...
answer = agent("...", history, tools=[add_tool, ...])
```

## Files Changed

| File | Action |
|------|--------|
| `ai.py` | Modified — add `model`, `system_prompt`, `max_output_tokens` params |
| `structured.py` | **New** — standalone structured output with Pydantic support |
| `agent.py` | Modified — add `Tool` dataclass, `_infer_parameters`, refactor `agent()` signature |
| `tools/add.py` | Modified — export `Tool` instance, drop `definition` dict |
| `tools/multiply.py` | Modified — export `Tool` instance, drop `definition` dict |
| `tools/web_search.py` | Modified — export `Tool` instance with explicit params, drop `definition` dict |
| `tools/generate_image.py` | Modified — export `Tool` instance with explicit params, drop `definition` dict |
| `interaction.py` | Modified — import `Tool` instances, pass to `agent()` |
| `pyproject.toml` | Modified — add `pydantic` dependency |
