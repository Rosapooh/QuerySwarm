"""Tool registry: turn plain Python functions into tools agents can call.

@tool(
    description="Add two numbers",
    schema={"a": {"type": "number"}, "b": {"type": "number"}},
)
def add(a: float, b: float) -> float:
    return a + b
"""

from __future__ import annotations

import ast
import inspect
import operator
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    properties: dict[str, Any]
    func: Callable[..., Any]

    def definition(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "strict": True,
            "input_schema": {
                "type": "object",
                "properties": self.properties,
                "required": list(self.properties),
                "additionalProperties": False,
            },
        }

    async def __call__(self, args: dict[str, Any]) -> str:
        unknown = set(args) - set(self.properties)
        missing = set(self.properties) - set(args)
        if unknown or missing:
            raise ValueError(f"bad arguments (missing={sorted(missing)}, unknown={sorted(unknown)})")
        result = self.func(**args)
        if inspect.isawaitable(result):
            result = await result
        return str(result)


def tool(*, description: str, schema: dict[str, Any], name: str | None = None):
    """Decorator that wraps a function (sync or async) as a Tool."""

    def wrap(func: Callable[..., Any]) -> Tool:
        return Tool(name=name or func.__name__, description=description, properties=schema, func=func)

    return wrap


def web_search(max_uses: int = 5) -> dict[str, Any]:
    """Anthropic-hosted web search (a server tool: nothing runs locally)."""
    return {"type": "web_search_20260318", "name": "web_search", "max_uses": max_uses}


# ---------------------------------------------------------------- built-in tools

_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("only numbers and + - * / // % ** ( ) are allowed")


@tool(
    description="Evaluate an arithmetic expression exactly, e.g. '(1200 * 0.07) / 12'. Use for any maths.",
    schema={"expression": {"type": "string"}},
)
def calculator(expression: str) -> float:
    if len(expression) > 200:
        raise ValueError("expression too long")
    return _safe_eval(ast.parse(expression, mode="eval"))


@tool(description="Return the current UTC date and time in ISO 8601 format.", schema={})
def current_datetime() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
