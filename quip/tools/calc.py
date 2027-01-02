# Author: kelexine <https://github.com/kelexine>
"""Bounded checked-int64 rational calculator with precedence, parentheses, and 4-decimal rounding.
Matches pure-64-bit C11 and Rust engines byte-for-byte (safe on 32-bit ARM without __int128)."""
from __future__ import annotations

import math

LIMIT_MAX = 2**63 - 1
LIMIT_MIN = -(2**63)
MAX_DEN = 10**18
MAX_EXPR_LEN = 64
MAX_DEPTH = 16
MAX_OPS = 16
MAX_INT_DIGITS = 18
MAX_FRAC_DIGITS = 9
DECIMAL_PLACES = 4


class CalcError(ValueError):
    """Malformed expression, division by zero, or int64/denominator overflow."""

    def __init__(self, message: str, code: str = "calc") -> None:
        super().__init__(message)
        self.code = code


def _check_i64(val: int) -> int:
    if val < LIMIT_MIN or val > LIMIT_MAX:
        raise CalcError("overflow", code="overflow")
    return val


def _norm(num: int, den: int) -> tuple[int, int]:
    if den == 0:
        raise CalcError("division by zero", code="div0")
    if den < 0:
        if num == LIMIT_MIN or den == LIMIT_MIN:
            raise CalcError("overflow", code="overflow")
        num, den = -num, -den
    if num == 0:
        return 0, 1
    g = math.gcd(abs(num), den)
    num //= g
    den //= g
    _check_i64(num)
    if den > MAX_DEN:
        raise CalcError("denominator overflow", code="overflow")
    return num, den


def _rat_add(a: tuple[int, int], b: tuple[int, int], sub: bool) -> tuple[int, int]:
    an, ad = a
    bn, bd = b
    g = math.gcd(ad, bd)
    ad_g, bd_g = ad // g, bd // g
    lhs = _check_i64(an * bd_g)
    rhs = _check_i64(bn * ad_g)
    num = _check_i64(lhs - rhs if sub else lhs + rhs)
    den = _check_i64(ad * bd_g)
    return _norm(num, den)


def _rat_mul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    an, ad = a
    bn, bd = b
    g1 = math.gcd(abs(an), bd)
    g2 = math.gcd(abs(bn), ad)
    num = _check_i64((an // g1) * (bn // g2))
    den = _check_i64((ad // g2) * (bd // g1))
    return _norm(num, den)


def _rat_div(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    bn, bd = b
    if bn == 0:
        raise CalcError("division by zero", code="div0")
    if bn == LIMIT_MIN:
        raise CalcError("overflow", code="overflow")
    if bn < 0:
        return _rat_mul(a, (-bd, -bn))
    return _rat_mul(a, (bd, bn))


def _format_rat(rat: tuple[int, int]) -> str:
    num, den = rat
    if den == 1:
        return str(num)
    neg = num < 0
    anum = -num if neg else num
    q, r = divmod(anum, den)
    digits = []
    for _ in range(DECIMAL_PLACES + 1):
        r *= 10
        digits.append(r // den)
        r %= den
    frac = digits[0] * 1000 + digits[1] * 100 + digits[2] * 10 + digits[3]
    if digits[4] >= 5:
        frac += 1
        if frac == 10_000:
            frac = 0
            q += 1
    if q == 0 and frac == 0:
        return "0"
    sign = "-" if neg else ""
    if frac == 0:
        return f"{sign}{q}"
    frac_s = f"{frac:04d}".rstrip("0")
    return f"{sign}{q}.{frac_s}"


class _Parser:
    def __init__(self, expr: str) -> None:
        self.s = expr
        self.pos = 0
        self.ops = 0

    def parse(self) -> tuple[int, int]:
        if not self.s or len(self.s) > MAX_EXPR_LEN:
            raise CalcError("bad expression")
        val = self._parse_add(0)
        if self.pos != len(self.s) or self.ops == 0:
            raise CalcError("bad expression")
        return val

    def _parse_add(self, depth: int) -> tuple[int, int]:
        val = self._parse_mul(depth)
        while self.pos < len(self.s) and self.s[self.pos] in "+-":
            op = self.s[self.pos]
            self.pos += 1
            self.ops += 1
            if self.ops > MAX_OPS:
                raise CalcError("too many operators")
            rhs = self._parse_mul(depth)
            val = _rat_add(val, rhs, sub=(op == "-"))
        return val

    def _parse_mul(self, depth: int) -> tuple[int, int]:
        val = self._parse_unary(depth)
        while self.pos < len(self.s) and self.s[self.pos] in "*/":
            op = self.s[self.pos]
            self.pos += 1
            self.ops += 1
            if self.ops > MAX_OPS:
                raise CalcError("too many operators")
            rhs = self._parse_unary(depth)
            val = _rat_mul(val, rhs) if op == "*" else _rat_div(val, rhs)
        return val

    def _parse_unary(self, depth: int) -> tuple[int, int]:
        if depth > MAX_DEPTH:
            raise CalcError("nesting too deep")
        if self.pos >= len(self.s):
            raise CalcError("unexpected end")
        if self.s[self.pos] == "-":
            self.pos += 1
            num, den = self._parse_primary(depth + 1)
            return _check_i64(-num), den
        return self._parse_primary(depth)

    def _parse_primary(self, depth: int) -> tuple[int, int]:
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
        return self._parse_number()

    def _parse_number(self) -> tuple[int, int]:
        start = self.pos
        while self.pos < len(self.s) and "0" <= self.s[self.pos] <= "9":
            self.pos += 1
        int_digits = self.pos - start
        if int_digits == 0 or int_digits > MAX_INT_DIGITS:
            raise CalcError("bad number")
        val = int(self.s[start:self.pos])
        if self.pos < len(self.s) and self.s[self.pos] == ".":
            self.pos += 1
            fstart = self.pos
            while self.pos < len(self.s) and "0" <= self.s[self.pos] <= "9":
                self.pos += 1
            fdigits = self.pos - fstart
            if fdigits == 0 or fdigits > MAX_FRAC_DIGITS or int_digits + fdigits > MAX_INT_DIGITS:
                raise CalcError("bad decimal")
            den = 10**fdigits
            num = _check_i64(val * den + int(self.s[fstart:self.pos]))
            return _norm(num, den)
        return val, 1


def calculate(expr: str) -> str:
    """Evaluate expression and return exact integer or 4-decimal rounded string."""
    return _format_rat(_Parser(expr).parse())
