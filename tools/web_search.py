"""Tool for web search via OpenRouter."""

import requests

from config import OPENROUTER_API_KEY
from tools import Tool

_REQUEST_TIMEOUT = 60


def web_search(query: str, max_results: int = 5) -> str:
    """Search the web using OpenRouter's Responses API with the web plugin."""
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


# Explicit parameters — preserves per-field descriptions and optional max_results.
tool = Tool(
    name="web_search",
    description="Search the web for real-time information. Returns an AI-generated answer with source citations.",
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
    execute=web_search,
)
