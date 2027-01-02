# Author: kelexine <https://github.com/kelexine>
"""Independent ground truth for calc expressions (mirrors the documented 4dp contract)."""
from __future__ import annotations

import ast
from fractions import Fraction

_OPS = {
    ast.Add: Fraction.__add__,
    ast.Sub: Fraction.__sub__,
    ast.Mult: Fraction.__mul__,
    ast.Div: Fraction.__truediv__,
}


def evaluate(expr: str) -> Fraction:
    """Exact value of a +-*/ expression; raises ValueError/ZeroDivisionError otherwise."""

    def walk(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            seg = ast.get_source_segment(expr, node)
            if seg is None:
                raise ValueError(f"missing segment in {expr!r}")
            return Fraction(seg)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -walk(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        raise ValueError(f"unsupported expression: {expr!r}")

    try:
        return walk(ast.parse(expr, mode="eval").body)
    except SyntaxError as exc:
        raise ValueError(f"bad expression: {expr!r}") from exc


def render(expr: str) -> str:
    """Tool result string: exact integer, half-away-from-zero 4dp trimmed, or typed error."""
    try:
        v = evaluate(expr)
    except ZeroDivisionError:
        return "error:div0"
    except ValueError:
        return "error:calc"
    q = int(abs(v) * 10_000 + Fraction(1, 2))
    whole, frac = divmod(q, 10_000)
    text = f"{whole}.{frac:04d}".rstrip("0").rstrip(".")
    return f"-{text}" if v < 0 and q else text
