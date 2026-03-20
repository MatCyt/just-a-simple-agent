"""Centralised configuration loaded once from environment."""

import os

from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]

# Defaults — override via env vars or pass explicitly to agent()/chat().
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "anthropic/claude-haiku-4.5")
DEFAULT_SYSTEM_PROMPT = os.environ.get(
    "DEFAULT_SYSTEM_PROMPT",
    "You are a helpful assistant.",
)
