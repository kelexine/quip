# Author: kelexine <https://github.com/kelexine>
"""Bounded integer calculator with precedence and parentheses.
Semantics match C: checked int64 arithmetic, division truncates toward zero."""
from __future__ import annotations

LIMIT_MAX = 2**63 - 1
LIMIT_MIN = -(2**63)
MAX_EXPR_LEN = 64
MAX_DEPTH = 16
MAX_OPS = 16


class CalcError(ValueError):
    """Malformed expression, division by zero, or int64 overflow."""


def _check_i64(val: int) -> int:
    if val < LIMIT_MIN or val > LIMIT_MAX:
        raise CalcError("overflow")
    return val


class _Parser:
    def __init__(self, expr: str) -> None:
        self.s = expr
        self.pos = 0
        self.ops = 0

    def parse(self) -> int:
        if not self.s or len(self.s) > MAX_EXPR_LEN:
            raise CalcError("bad expression")
        val = self._parse_add(0)
        if self.pos != len(self.s) or self.ops == 0:
            raise CalcError("bad expression")
        return val

    def _parse_add(self, depth: int) -> int:
        val = self._parse_mul(depth)
        while self.pos < len(self.s) and self.s[self.pos] in "+-":
            op = self.s[self.pos]
            self.pos += 1
            self.ops += 1
            if self.ops > MAX_OPS:
                raise CalcError("too many operators")
            rhs = self._parse_mul(depth)
            val = _check_i64(val + rhs if op == "+" else val - rhs)
        return val

    def _parse_mul(self, depth: int) -> int:
        val = self._parse_unary(depth)
        while self.pos < len(self.s) and self.s[self.pos] in "*/":
            op = self.s[self.pos]
            self.pos += 1
            self.ops += 1
            if self.ops > MAX_OPS:
                raise CalcError("too many operators")
            rhs = self._parse_unary(depth)
            if op == "*":
                val = _check_i64(val * rhs)
            else:
                if rhs == 0 or (val == LIMIT_MIN and rhs == -1):
                    raise CalcError("division by zero")
                quot = (abs(val) // abs(rhs)) * (-1 if (val < 0) != (rhs < 0) else 1)
                val = _check_i64(quot)
        return val

    def _parse_unary(self, depth: int) -> int:
        if depth > MAX_DEPTH:
            raise CalcError("nesting too deep")
        if self.pos >= len(self.s):
            raise CalcError("unexpected end")
        if self.s[self.pos] == "-":
            self.pos += 1
            return _check_i64(-self._parse_primary(depth + 1))
        return self._parse_primary(depth)

    def _parse_primary(self, depth: int) -> int:
        if self.pos >= len(self.s):
            raise CalcError("unexpected end")
        if self.s[self.pos] == "(":
            if depth >= MAX_DEPTH:
                raise CalcError("nesting too deep")
            self.pos += 1
            val = self._parse_add(depth + 1)
            if self.pos >= len(self.s) or self.s[self.pos] != ")":
                raise CalcError("unclosed parenthesis")
            self.pos += 1
            return val
        start = self.pos
        while self.pos < len(self.s) and "0" <= self.s[self.pos] <= "9":
            self.pos += 1
        digits = self.pos - start
        if digits == 0 or digits > 18:
            raise CalcError("bad integer")
        return int(self.s[start:self.pos])


def calculate(expr: str) -> int:
    return _Parser(expr).parse()
