// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Bounded checked-int64 rational calculator with 4-decimal rounding (32-bit safe,
//          matching quip/tools/calc.py and c_engine/quip_tools.c byte-for-byte).

const CALC_MAX_EXPR_LEN: usize = 64;
const CALC_MAX_DEPTH: usize = 16;
const CALC_MAX_OPS: usize = 16;
const MAX_INT_DIGITS: usize = 18;
const MAX_FRAC_DIGITS: usize = 9;
const MAX_DEN: i64 = 1_000_000_000_000_000_000;

/// Typed error returned by `calc_fmt_typed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CalcErr {
    DivZero,
    Overflow,
    Invalid,
}

impl CalcErr {
    /// Canonical protocol error string (`error:<kind>`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DivZero => "error:div0",
            Self::Overflow => "error:overflow",
            Self::Invalid => "error:calc",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rat {
    num: i64,
    den: i64,
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn rat_norm(mut num: i64, mut den: i64) -> Result<Rat, CalcErr> {
    if den == 0 {
        return Err(CalcErr::DivZero);
    }
    if den < 0 {
        num = num.checked_neg().ok_or(CalcErr::Overflow)?;
        den = den.checked_neg().ok_or(CalcErr::Overflow)?;
    }
    if num == 0 {
        return Ok(Rat { num: 0, den: 1 });
    }
    let g = gcd_u64(num.unsigned_abs(), den as u64);
    let g_i64 = i64::try_from(g).map_err(|_| CalcErr::Overflow)?;
    num /= g_i64;
    den /= g_i64;
    if den > MAX_DEN {
        return Err(CalcErr::Overflow);
    }
    Ok(Rat { num, den })
}

fn rat_add(a: Rat, b: Rat, sub: bool) -> Result<Rat, CalcErr> {
    let g = i64::try_from(gcd_u64(a.den as u64, b.den as u64)).map_err(|_| CalcErr::Overflow)?;
    let ad_g = a.den / g;
    let bd_g = b.den / g;
    let lhs = a.num.checked_mul(bd_g).ok_or(CalcErr::Overflow)?;
    let rhs = b.num.checked_mul(ad_g).ok_or(CalcErr::Overflow)?;
    let num = if sub {
        lhs.checked_sub(rhs).ok_or(CalcErr::Overflow)?
    } else {
        lhs.checked_add(rhs).ok_or(CalcErr::Overflow)?
    };
    let den = a.den.checked_mul(bd_g).ok_or(CalcErr::Overflow)?;
    rat_norm(num, den)
}

fn rat_mul(a: Rat, b: Rat) -> Result<Rat, CalcErr> {
    let g1 = i64::try_from(gcd_u64(a.num.unsigned_abs(), b.den as u64))
        .map_err(|_| CalcErr::Overflow)?;
    let g2 = i64::try_from(gcd_u64(b.num.unsigned_abs(), a.den as u64))
        .map_err(|_| CalcErr::Overflow)?;
    let num = (a.num / g1)
        .checked_mul(b.num / g2)
        .ok_or(CalcErr::Overflow)?;
    let den = (a.den / g2)
        .checked_mul(b.den / g1)
        .ok_or(CalcErr::Overflow)?;
    rat_norm(num, den)
}

fn rat_div(a: Rat, b: Rat) -> Result<Rat, CalcErr> {
    if b.num == 0 {
        return Err(CalcErr::DivZero);
    }
    if b.num < 0 {
        rat_mul(
            a,
            Rat {
                num: b.den.checked_neg().ok_or(CalcErr::Overflow)?,
                den: b.num.checked_neg().ok_or(CalcErr::Overflow)?,
            },
        )
    } else {
        rat_mul(
            a,
            Rat {
                num: b.den,
                den: b.num,
            },
        )
    }
}

fn format_rat(r: Rat) -> String {
    if r.den == 1 {
        return r.num.to_string();
    }
    let neg = r.num < 0;
    let anum = r.num.unsigned_abs();
    let uden = r.den as u64;
    let mut q = anum / uden;
    let mut rem = anum % uden;
    let mut d = [0u64; 5];
    for slot in &mut d {
        // rem < uden <= 10^18, so rem * 10 < 10^19 < u64::MAX (32-bit safe, no u128).
        rem *= 10;
        *slot = rem / uden;
        rem %= uden;
    }
    let mut frac = d[0] * 1000 + d[1] * 100 + d[2] * 10 + d[3];
    if d[4] >= 5 {
        frac += 1;
        if frac == 10_000 {
            frac = 0;
            q += 1;
        }
    }
    if q == 0 && frac == 0 {
        return "0".to_string();
    }
    let sign = if neg { "-" } else { "" };
    if frac == 0 {
        return format!("{sign}{q}");
    }
    let frac_raw = format!("{frac:04}");
    let frac_trimmed = frac_raw.trim_end_matches('0');
    format!("{sign}{q}.{frac_trimmed}")
}

struct CalcParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    ops: usize,
}

impl<'a> CalcParser<'a> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_number(&mut self) -> Result<Rat, CalcErr> {
        let mut int_digits = 0usize;
        let mut val = 0i64;
        while let Some(b) = self.peek() {
            if !b.is_ascii_digit() {
                break;
            }
            int_digits += 1;
            if int_digits > MAX_INT_DIGITS {
                return Err(CalcErr::Invalid);
            }
            val = val * 10 + i64::from(b - b'0');
            self.pos += 1;
        }
        if int_digits == 0 {
            return Err(CalcErr::Invalid);
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let mut fdigits = 0usize;
            let mut fval = 0i64;
            let mut den = 1i64;
            while let Some(b) = self.peek() {
                if !b.is_ascii_digit() {
                    break;
                }
                fdigits += 1;
                if fdigits > MAX_FRAC_DIGITS || int_digits + fdigits > MAX_INT_DIGITS {
                    return Err(CalcErr::Invalid);
                }
                fval = fval * 10 + i64::from(b - b'0');
                den *= 10;
                self.pos += 1;
            }
            if fdigits == 0 {
                return Err(CalcErr::Invalid);
            }
            let num = val
                .checked_mul(den)
                .and_then(|s| s.checked_add(fval))
                .ok_or(CalcErr::Overflow)?;
            return rat_norm(num, den);
        }
        Ok(Rat { num: val, den: 1 })
    }

    fn parse_primary(&mut self, depth: usize) -> Result<Rat, CalcErr> {
        if self.peek() == Some(b'(') {
            if depth >= CALC_MAX_DEPTH {
                return Err(CalcErr::Invalid);
            }
            self.pos += 1;
            let v = self.parse_add(depth + 1)?;
            if self.peek() != Some(b')') {
                return Err(CalcErr::Invalid);
            }
            self.pos += 1;
            return Ok(v);
        }
        self.parse_number()
    }

    fn parse_unary(&mut self, depth: usize) -> Result<Rat, CalcErr> {
        if depth > CALC_MAX_DEPTH {
            return Err(CalcErr::Invalid);
        }
        if self.peek() == Some(b'-') {
            self.pos += 1;
            let v = self.parse_primary(depth + 1)?;
            return Ok(Rat {
                num: v.num.checked_neg().ok_or(CalcErr::Overflow)?,
                den: v.den,
            });
        }
        self.parse_primary(depth)
    }

    fn parse_mul(&mut self, depth: usize) -> Result<Rat, CalcErr> {
        let mut acc = self.parse_unary(depth)?;
        while let Some(op @ (b'*' | b'/')) = self.peek() {
            self.pos += 1;
            self.ops += 1;
            if self.ops > CALC_MAX_OPS {
                return Err(CalcErr::Invalid);
            }
            let rhs = self.parse_unary(depth)?;
            acc = if op == b'*' {
                rat_mul(acc, rhs)?
            } else {
                rat_div(acc, rhs)?
            };
        }
        Ok(acc)
    }

    fn parse_add(&mut self, depth: usize) -> Result<Rat, CalcErr> {
        let mut acc = self.parse_mul(depth)?;
        while let Some(op @ (b'+' | b'-')) = self.peek() {
            self.pos += 1;
            self.ops += 1;
            if self.ops > CALC_MAX_OPS {
                return Err(CalcErr::Invalid);
            }
            let rhs = self.parse_mul(depth)?;
            acc = rat_add(acc, rhs, op == b'-')?;
        }
        Ok(acc)
    }
}

fn eval_rat(expr: &str) -> Result<Rat, CalcErr> {
    if expr.is_empty() || expr.len() > CALC_MAX_EXPR_LEN {
        return Err(CalcErr::Invalid);
    }
    let mut parser = CalcParser {
        bytes: expr.as_bytes(),
        pos: 0,
        ops: 0,
    };
    let val = parser.parse_add(0)?;
    if parser.pos != parser.bytes.len() || parser.ops == 0 {
        return Err(CalcErr::Invalid);
    }
    Ok(val)
}

/// Evaluate a bounded expression and format as exact integer or 4-decimal rounded string,
/// returning a typed `CalcErr` on division by zero, overflow, or invalid syntax.
pub fn calc_fmt_typed(expr: &str) -> Result<String, CalcErr> {
    eval_rat(expr).map(format_rat)
}

/// Evaluate a bounded expression and format as exact integer or 4-decimal rounded string.
#[must_use]
pub fn calc_fmt(expr: &str) -> Option<String> {
    calc_fmt_typed(expr).ok()
}

/// Evaluate a bounded arithmetic expression returning its truncating int64 quotient (C-ABI compat).
#[must_use]
pub fn calc(expr: &str) -> Option<i64> {
    eval_rat(expr).ok().and_then(|r| r.num.checked_div(r.den))
}

#[cfg(test)]
mod tests {
    use super::{calc, calc_fmt};

    #[test]
    fn calc_precedence_decimals_and_bounds() {
        assert_eq!(calc("47*83"), Some(3901));
        assert_eq!(calc("-7/2"), Some(-3));
        assert_eq!(calc_fmt("47*83").as_deref(), Some("3901"));
        assert_eq!(calc_fmt("-7/2").as_deref(), Some("-3.5"));
        assert_eq!(calc_fmt("1000/9000").as_deref(), Some("0.1111"));
        assert_eq!(calc_fmt("2000/3000").as_deref(), Some("0.6667"));
        assert_eq!(calc_fmt("(90-40)/4").as_deref(), Some("12.5"));
        assert_eq!(calc_fmt("10/2").as_deref(), Some("5"));
        assert_eq!(calc_fmt("(1/3)*3").as_deref(), Some("1"));
        assert_eq!(calc_fmt("0.1111+5").as_deref(), Some("5.1111"));
        assert_eq!(calc_fmt("2.5*4").as_deref(), Some("10"));
        assert_eq!(calc_fmt("-1/100000").as_deref(), Some("0"));
        assert_eq!(calc_fmt("99999/100000").as_deref(), Some("1"));
        assert_eq!(calc_fmt("-12+30").as_deref(), Some("18"));
        assert_eq!(calc_fmt("9*1234").as_deref(), Some("11106"));
        assert_eq!(calc_fmt("2+2*3").as_deref(), Some("8"));
        assert_eq!(calc_fmt("(2+2)*3").as_deref(), Some("12"));
        assert_eq!(calc_fmt("100-5*12+4").as_deref(), Some("44"));
        assert_eq!(calc_fmt("-12+30/5").as_deref(), Some("-6"));
        assert_eq!(calc_fmt("-(2+3)*4").as_deref(), Some("-20"));
        assert_eq!(calc_fmt("0*-999999999999999999").as_deref(), Some("0"));
        assert_eq!(
            calc_fmt("-999999999999999999*1").as_deref(),
            Some("-999999999999999999")
        );

        assert_eq!(calc_fmt("1/0"), None);
        assert_eq!(calc_fmt("42"), None);
        assert_eq!(calc_fmt("(1+2"), None);
        assert_eq!(calc_fmt("()"), None);
        assert_eq!(calc_fmt("1.+2"), None);
        assert_eq!(calc_fmt("1.2.3+1"), None);
        assert_eq!(calc_fmt("2**8"), None);
        assert_eq!(calc_fmt("100000000000000000*100000000000000000"), None);
        assert_eq!(calc_fmt("-100000000000000000*100000000000000000"), None);
        assert_eq!(calc_fmt("1+2;rm"), None);
    }
}
