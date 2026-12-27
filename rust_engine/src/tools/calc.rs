// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Bounded recursive-descent int64 calculator matching quip/tools/calc.py and c_engine/quip_tools.c.

const CALC_MAX_EXPR_LEN: usize = 64;
const CALC_MAX_DEPTH: usize = 16;
const CALC_MAX_OPS: usize = 16;
const MAX_DIGITS: usize = 18;

struct CalcParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    ops: usize,
}

impl<'a> CalcParser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_uint18(&mut self) -> Option<i64> {
        let mut digits = 0usize;
        let mut val = 0i64;
        while let Some(b) = self.peek() {
            if !b.is_ascii_digit() {
                break;
            }
            digits += 1;
            if digits > MAX_DIGITS {
                return None;
            }
            val = val * 10 + i64::from(b - b'0');
            self.pos += 1;
        }
        if digits == 0 { None } else { Some(val) }
    }

    fn parse_primary(&mut self, depth: usize) -> Option<i64> {
        if self.peek() == Some(b'(') {
            if depth >= CALC_MAX_DEPTH {
                return None;
            }
            self.pos += 1;
            let v = self.parse_add(depth + 1)?;
            if self.peek() != Some(b')') {
                return None;
            }
            self.pos += 1;
            return Some(v);
        }
        self.parse_uint18()
    }

    fn parse_unary(&mut self, depth: usize) -> Option<i64> {
        if depth > CALC_MAX_DEPTH {
            return None;
        }
        if self.peek() == Some(b'-') {
            self.pos += 1;
            let v = self.parse_primary(depth + 1)?;
            return v.checked_neg();
        }
        self.parse_primary(depth)
    }

    fn parse_mul(&mut self, depth: usize) -> Option<i64> {
        let mut acc = self.parse_unary(depth)?;
        while let Some(op @ (b'*' | b'/')) = self.peek() {
            self.pos += 1;
            self.ops += 1;
            if self.ops > CALC_MAX_OPS {
                return None;
            }
            let rhs = self.parse_unary(depth)?;
            acc = if op == b'*' {
                acc.checked_mul(rhs)?
            } else {
                // Rust integer division truncates toward zero, matching C11 and Python int(a / b).
                acc.checked_div(rhs)?
            };
        }
        Some(acc)
    }

    fn parse_add(&mut self, depth: usize) -> Option<i64> {
        let mut acc = self.parse_mul(depth)?;
        while let Some(op @ (b'+' | b'-')) = self.peek() {
            self.pos += 1;
            self.ops += 1;
            if self.ops > CALC_MAX_OPS {
                return None;
            }
            let rhs = self.parse_mul(depth)?;
            acc = if op == b'+' {
                acc.checked_add(rhs)?
            } else {
                acc.checked_sub(rhs)?
            };
        }
        Some(acc)
    }
}

/// Evaluate a strict bounded int64 arithmetic expression (`+`, `-`, `*`, `/`, unary `-`, `(...)`).
/// Requires at least one binary operator and rejects whitespace, overflow, or division by zero.
#[must_use]
pub fn calc(expr: &str) -> Option<i64> {
    if expr.is_empty() || expr.len() > CALC_MAX_EXPR_LEN {
        return None;
    }
    let mut parser = CalcParser {
        bytes: expr.as_bytes(),
        pos: 0,
        ops: 0,
    };
    let val = parser.parse_add(0)?;
    if parser.pos != parser.bytes.len() || parser.ops == 0 {
        return None;
    }
    Some(val)
}

#[cfg(test)]
mod tests {
    use super::calc;

    #[test]
    fn calc_precedence_and_bounds() {
        assert_eq!(calc("47*83"), Some(3901));
        assert_eq!(calc("-7/2"), Some(-3));
        assert_eq!(calc("-12+30"), Some(18));
        assert_eq!(calc("9*1234"), Some(11106));
        assert_eq!(calc("2+2*3"), Some(8));
        assert_eq!(calc("(2+2)*3"), Some(12));
        assert_eq!(calc("100-5*12+4"), Some(44));
        assert_eq!(calc("-12+30/5"), Some(-6));
        assert_eq!(calc("-(2+3)*4"), Some(-20));
        assert_eq!(calc("0*-999999999999999999"), Some(0));
        assert_eq!(
            calc("-999999999999999999*1"),
            Some(-999_999_999_999_999_999)
        );

        assert_eq!(calc("1/0"), None);
        assert_eq!(calc("42"), None);
        assert_eq!(calc("(1+2"), None);
        assert_eq!(calc("()"), None);
        assert_eq!(calc("2**8"), None);
        assert_eq!(calc("100000000000000000*100000000000000000"), None);
        assert_eq!(calc("-100000000000000000*100000000000000000"), None);
        assert_eq!(calc("1+2;rm"), None);
    }
}
