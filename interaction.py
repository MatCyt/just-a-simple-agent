"""Example interaction script for the agent."""

import logging
from typing import Any

from agent import agent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)




history: list[dict[str, Any]] = []

# Read test.txt content
import pathlib
test_txt_path = pathlib.Path("test.txt")
with test_txt_path.open("r", encoding="utf-8") as f:
    webpage_content = f.read()

# Compose prompt for the model
prompt = ("Generate a picture of a flying keyboard in pixelart")



answer = agent(prompt, history)
logger.info(answer)
