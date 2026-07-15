from __future__ import annotations

import ast
import operator
from typing import Any

from langchain_core.tools import tool

from schema import RouteCategory


# ---------------------------------------------------------------------------
# Safe math evaluator – only allows numeric literals and basic operators
# ---------------------------------------------------------------------------

_SAFE_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        left: float = _safe_eval(node.left)
        right: float = _safe_eval(node.right)
        return _SAFE_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return _SAFE_UNARY_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


# ---------------------------------------------------------------------------
# Tools exposed to the LLM
# ---------------------------------------------------------------------------

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Supports +, -, *, /, //, %, ** and parentheses.

    Args:
        expression: A math expression, e.g. "2 + 3 * (4 - 1)"
    """
    try:
        tree: ast.Expression = ast.parse(expression.strip(), mode="eval")
        result: float = _safe_eval(tree)
        return str(int(result)) if result == int(result) else str(result)
    except Exception as exc:
        return f"Error evaluating '{expression}': {exc}"


@tool
def word_count(text: str) -> str:
    """Count the number of words in a piece of text.

    Args:
        text: Any text to count words in.
    """
    words: list[str] = text.split()
    return str(len(words))


@tool
def text_stats(text: str) -> str:
    """Return statistics about a piece of text: word count, character count, and sentence count.

    Args:
        text: Any text to analyze.
    """
    words: list[str] = text.split()
    chars: int = len(text)
    sentences: int = text.count(".") + text.count("!") + text.count("?")
    return (
        f"Words: {len(words)}\n"
        f"Characters (incl. spaces): {chars}\n"
        f"Sentences (approx): {sentences}"
    )


@tool
def route(category: RouteCategory) -> str:
    """Classify the user request and route it to the appropriate handler.

    Args:
        category: One of 'math', 'code', or 'general'.
    """
    return f"Routed to {category.value}"


# ---------------------------------------------------------------------------
# Collections for easy import
# ---------------------------------------------------------------------------

REAL_TOOLS: list[Any] = [calculator, word_count, text_stats]
ALL_TOOLS: list[Any] = REAL_TOOLS + [route]
