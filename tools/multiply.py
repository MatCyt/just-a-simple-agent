"""Tool for multiplying two numbers."""

from tools import Tool


def multiply(a: float, b: float) -> float:
    """Multiply two numbers and return the result."""
    return a * b


tool = Tool.from_function(multiply)
