"""Tool for adding two numbers."""

from tools import Tool


def add(a: float, b: float) -> float:
    """Add two numbers and return the result."""
    return a + b


tool = Tool.from_function(add)
