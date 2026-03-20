"""Agent orchestrator that runs tool-calling loops against the AI chat API."""

from __future__ import annotations

import json
import logging
from typing import Any

from ai import chat
from tools import Tool
from tools.add import tool as add_tool
from tools.generate_image import tool as generate_image_tool
from tools.multiply import tool as multiply_tool
from tools.web_search import tool as web_search_tool

logger = logging.getLogger(__name__)

ALL_TOOLS: list[Tool] = [
    add_tool,
    multiply_tool,
    generate_image_tool,
    web_search_tool,
]


def _execute_tools(
    tool_calls: list[dict[str, Any]],
    tool_map: dict[str, Tool],
) -> list[dict[str, Any]]:
    """Execute a batch of tool calls and return the corresponding tool messages."""
    tool_messages: list[dict[str, Any]] = []
    for tc in tool_calls:
        name = tc["function"]["name"]
        try:
            args = json.loads(tc["function"]["arguments"])
            tool = tool_map[name]
            result = tool.execute(**args)
        except KeyError:
            result = f"Error: unknown tool '{name}'. Available tools: {', '.join(tool_map)}"
        except json.JSONDecodeError as e:
            result = f"Error: malformed tool arguments: {e}"
        except Exception as e:  # noqa: BLE001
            result = f"Error executing tool '{name}': {e}"
        tool_messages.append(
            {
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": name,
                "content": str(result),
            }
        )
    return tool_messages


def agent(
    user_input: str,
    history: list[dict[str, Any]],
    *,
    tools: list[Tool] | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    max_tool_calls: int = 10,
) -> str | None:
    """Run the agent loop: send user input, execute tools, and return the final response.

    Args:
        user_input: The user's message.
        history: Mutable conversation history (appended in-place).
        tools: Tools available to the agent. Defaults to ALL_TOOLS.
        model: Model identifier. Passed through to chat() (uses its default if None).
        system_prompt: System prompt. Passed through to chat() if provided.
        max_tool_calls: Maximum tool-calling iterations before giving up.
    """
    if tools is None:
        tools = ALL_TOOLS

    tool_map = {t.name: t for t in tools}
    tool_schemas = [t.to_schema() for t in tools] if tools else None

    history.append({"role": "user", "content": user_input})

    chat_kwargs: dict[str, Any] = {}
    if model is not None:
        chat_kwargs["model"] = model
    if system_prompt is not None:
        chat_kwargs["system_prompt"] = system_prompt

    for i in range(max_tool_calls):
        answer = chat(history, tool_schemas, **chat_kwargs)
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
