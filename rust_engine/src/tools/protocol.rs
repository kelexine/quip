// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Tool-call protocol parser, number-grounding guard, and executor matching
//          quip/tools/{protocol,exec}.py and c_engine/quip_tools.c.

use super::calc::calc_fmt_typed;

const MAX_TOOL_ARG_LEN: usize = 63;

const WORD_NUMS: &[(&str, &str)] = &[
    ("zero", "0"),
    ("one", "1"),
    ("two", "2"),
    ("three", "3"),
    ("four", "4"),
    ("five", "5"),
    ("six", "6"),
    ("seven", "7"),
    ("eight", "8"),
    ("nine", "9"),
    ("ten", "10"),
    ("eleven", "11"),
    ("twelve", "12"),
    ("thirteen", "13"),
    ("fourteen", "14"),
    ("fifteen", "15"),
    ("sixteen", "16"),
    ("seventeen", "17"),
    ("eighteen", "18"),
    ("nineteen", "19"),
    ("twenty", "20"),
    ("thirty", "30"),
    ("forty", "40"),
    ("fifty", "50"),
    ("sixty", "60"),
    ("seventy", "70"),
    ("eighty", "80"),
    ("ninety", "90"),
    ("hundred", "100"),
    ("thousand", "1000"),
    ("million", "1000000"),
];

/// Supported Quip-1M tool types.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuipToolKind {
    None = 0,
    Calc = 1,
    Time = 2,
    Timer = 3,
    CancelTimer = 4,
}

impl QuipToolKind {
    /// Canonical lowercase tool name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Calc => "calc",
            Self::Time => "time",
            Self::Timer => "timer",
            Self::CancelTimer => "cancel_timer",
            Self::None => "none",
        }
    }
}

/// Parsed `<|t|><name>[ <arg>]` tool invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuipCall {
    pub kind: QuipToolKind,
    pub arg: String,
}

/// Host callbacks for `time`, `timer`, and `cancel_timer`.
#[derive(Default)]
pub struct ToolHooks<'a> {
    /// Return `true` if timer was scheduled; `false` reports `"error"` back to the model.
    pub on_timer: Option<&'a mut dyn FnMut(i64) -> bool>,
    /// Cancel active timer(s): `None` = all, `Some(secs)` = matching duration.
    /// Return count of canceled timers (`>= 0`), or `< 0` to report `"error"`.
    pub on_cancel_timer: Option<&'a mut dyn FnMut(Option<i64>) -> i64>,
    /// Optional deterministic `(hour, minute)` override for tests.
    pub fixed_now: Option<(u8, u8)>,
}

/// Parse `<|t|>calc 47*83`, `<|t|>time`, `<|t|>timer 5m`, or `<|t|>cancel_timer [all|5m]`.
#[must_use]
pub fn parse_call(text: &str) -> Option<QuipCall> {
    let rest = text.strip_prefix("<|t|>")?;
    if rest.contains("<|") {
        return None;
    }
    let (name, arg) = match rest.split_once(' ') {
        Some((n, a)) => {
            if a.len() > MAX_TOOL_ARG_LEN {
                return None;
            }
            (n, a)
        }
        None => (rest, ""),
    };
    let kind = match name {
        "calc" => QuipToolKind::Calc,
        "time" => QuipToolKind::Time,
        "timer" => QuipToolKind::Timer,
        "cancel_timer" => QuipToolKind::CancelTimer,
        _ => return None,
    };
    Some(QuipCall {
        kind,
        arg: arg.to_string(),
    })
}

fn count_exact_num(text: &str, tok: &str) -> usize {
    let b = text.as_bytes();
    let mut i = 0;
    let mut count = 0;
    let mut buf = [0u8; 64];
    while i < b.len() {
        if b[i].is_ascii_digit() {
            let s = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            let head_len = i - s;
            let mut blen = 0usize;
            for &ch in &b[s..i] {
                if blen < buf.len() {
                    buf[blen] = ch;
                    blen += 1;
                }
            }
            if (1..=3).contains(&head_len) {
                while i + 3 < b.len()
                    && b[i] == b','
                    && b[i + 1].is_ascii_digit()
                    && b[i + 2].is_ascii_digit()
                    && b[i + 3].is_ascii_digit()
                    && (i + 4 >= b.len() || !b[i + 4].is_ascii_digit())
                {
                    for &ch in &b[i + 1..i + 4] {
                        if blen < buf.len() {
                            buf[blen] = ch;
                            blen += 1;
                        }
                    }
                    i += 4;
                }
            }
            if i + 1 < b.len() && b[i] == b'.' && b[i + 1].is_ascii_digit() {
                if blen < buf.len() {
                    buf[blen] = b'.';
                    blen += 1;
                }
                i += 1;
                while i < b.len() && b[i].is_ascii_digit() {
                    if blen < buf.len() {
                        buf[blen] = b[i];
                        blen += 1;
                    }
                    i += 1;
                }
            }
            if &buf[..blen] == tok.as_bytes() {
                count += 1;
            }
        } else {
            i += 1;
        }
    }
    count
}

fn count_word(msg: &str, word: &str) -> usize {
    let b = msg.as_bytes();
    let mut i = 0;
    let mut count = 0;
    while i < b.len() {
        if b[i].is_ascii_alphabetic() {
            let s = i;
            while i < b.len() && b[i].is_ascii_alphabetic() {
                i += 1;
            }
            if msg[s..i].eq_ignore_ascii_case(word) {
                count += 1;
            }
        } else {
            i += 1;
        }
    }
    count
}

fn msg_has_word(msg: &str, word: &str) -> bool {
    count_word(msg, word) > 0
}

fn edit_dist_ascii_lower(w: &str, target: &[u8]) -> usize {
    let a = w.as_bytes();
    let m = target.len();
    let mut prev = [0usize; 12];
    let mut cur = [0usize; 12];
    for (j, slot) in prev.iter_mut().enumerate().take(m + 1) {
        *slot = j;
    }
    for (i, &ca) in a.iter().enumerate() {
        let ca_l = ca.to_ascii_lowercase();
        cur[0] = i + 1;
        for (j, &cb) in target.iter().enumerate() {
            let cost = usize::from(ca_l != cb);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        prev[..=m].copy_from_slice(&cur[..=m]);
    }
    prev[m]
}

fn word_matches_unit(w: &str, unit: u8) -> bool {
    let len = w.len();
    let first = w.as_bytes().first().map(u8::to_ascii_lowercase);
    match unit {
        b's' => {
            w.eq_ignore_ascii_case("sec")
                || w.eq_ignore_ascii_case("secs")
                || ((5..=9).contains(&len)
                    && first == Some(b's')
                    && (edit_dist_ascii_lower(w, b"second") <= 2
                        || edit_dist_ascii_lower(w, b"seconds") <= 2))
        }
        b'm' => {
            w.eq_ignore_ascii_case("min")
                || w.eq_ignore_ascii_case("mins")
                || ((5..=9).contains(&len)
                    && first == Some(b'm')
                    && (edit_dist_ascii_lower(w, b"minute") <= 2
                        || edit_dist_ascii_lower(w, b"minutes") <= 2))
        }
        b'h' => {
            if w.eq_ignore_ascii_case("hr") || w.eq_ignore_ascii_case("hrs") {
                return true;
            }
            if !((3..=7).contains(&len)
                && first == Some(b'h')
                && w.bytes()
                    .any(|c| matches!(c.to_ascii_lowercase(), b'o' | b'u')))
            {
                return false;
            }
            let has_r = w.bytes().any(|c| c.eq_ignore_ascii_case(&b'r'));
            let d = edit_dist_ascii_lower(w, b"hour").min(edit_dist_ascii_lower(w, b"hours"));
            d <= if has_r { 2 } else { 1 }
        }
        _ => false,
    }
}

fn timer_unit_direct(msg: &str, unit: u8) -> bool {
    let b = msg.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_digit() {
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i < b.len()
                && b[i].to_ascii_lowercase() == unit
                && (i + 1 >= b.len() || !b[i + 1].is_ascii_alphabetic())
            {
                return true;
            }
        } else if b[i].is_ascii_alphabetic() {
            let s = i;
            while i < b.len() && b[i].is_ascii_alphabetic() {
                i += 1;
            }
            if word_matches_unit(&msg[s..i], unit) {
                return true;
            }
        } else {
            i += 1;
        }
    }
    false
}

fn timer_unit_rank(u: u8) -> u8 {
    match u {
        b's' => 1,
        b'm' => 2,
        b'h' => 3,
        _ => 0,
    }
}

fn parse_timer_units(arg: &str) -> Option<(u8, u8)> {
    let b = arg.as_bytes();
    let mut i = 0;
    let mut u1 = 0u8;
    let mut u2 = 0u8;
    for slot in 0..2 {
        let s = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == s || i - s > 6 || i >= b.len() {
            return None;
        }
        let u = b[i];
        if timer_unit_rank(u) == 0 {
            return None;
        }
        i += 1;
        if slot == 0 {
            u1 = u;
            if i == b.len() {
                return Some((u1, 0));
            }
        } else {
            if timer_unit_rank(u) >= timer_unit_rank(u1) || i != b.len() {
                return None;
            }
            u2 = u;
        }
    }
    Some((u1, u2))
}

fn count_half_dec(msg: &str, tok: Option<&str>) -> usize {
    let b = msg.as_bytes();
    let mut i = 0;
    let mut count = 0;
    while i < b.len() {
        if b[i].is_ascii_digit() {
            let s = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < b.len()
                && b[i] == b'.'
                && b[i + 1] == b'5'
                && (i + 2 >= b.len() || (!b[i + 2].is_ascii_digit() && b[i + 2] != b'.'))
            {
                if tok.is_none_or(|t| t == &msg[s..i]) {
                    count += 1;
                }
                i += 2;
            }
        } else {
            i += 1;
        }
    }
    count
}

fn timer_unit_grounded(msg: &str, unit: u8) -> bool {
    if timer_unit_direct(msg, unit) {
        return true;
    }
    let has_h = timer_unit_direct(msg, b'h');
    let has_m = timer_unit_direct(msg, b'm');
    let has_half_dec = count_half_dec(msg, None) > 0;
    if unit == b'm'
        && (msg_has_word(msg, "half") || msg_has_word(msg, "quarter") || has_half_dec)
        && has_h
        && !has_m
    {
        return true;
    }
    unit == b's' && (msg_has_word(msg, "half") || has_half_dec) && has_m && !has_h
}

fn count_word_grounded(
    kind: QuipToolKind,
    msg: &str,
    tok: &str,
    timer_units: (u8, u8),
) -> usize {
    let mut count = 0;
    for &(w, num) in WORD_NUMS {
        if num == tok {
            count += count_word(msg, w);
        }
    }
    if tok == "25" && msg_has_word(msg, "twenty") && msg_has_word(msg, "five") {
        count += 1;
    }
    if tok == "45" && msg_has_word(msg, "forty") && msg_has_word(msg, "five") {
        count += 1;
    }
    match kind {
        QuipToolKind::Timer | QuipToolKind::CancelTimer => {
            let has_h = timer_unit_direct(msg, b'h');
            let has_m = timer_unit_direct(msg, b'm');
            let has_u = |u: u8| timer_units.0 == u || timer_units.1 == u;
            if tok == "1"
                && !msg.bytes().any(|c| c.is_ascii_digit())
                && (msg_has_word(msg, "a") || msg_has_word(msg, "an"))
            {
                count += 1;
            }
            if (has_h && !has_m) || (has_m && !has_h) {
                count += count_half_dec(msg, Some(tok));
            }
            let has_half_for_unit =
                (has_u(b'm') && has_h && !has_m) || (has_u(b's') && has_m && !has_h);
            if tok == "30"
                && (msg_has_word(msg, "half") || count_half_dec(msg, None) > 0)
                && has_half_for_unit
            {
                count += 1;
            }
            if tok == "15" && msg_has_word(msg, "quarter") && has_u(b'm') && has_h && !has_m {
                count += 1;
            }
            if tok == "2" {
                count += count_word(msg, "couple");
            }
        }
        QuipToolKind::Calc => {
            if tok == "2" {
                count +=
                    count_word(msg, "half") + count_word(msg, "double") + count_word(msg, "twice");
            } else if tok == "3" {
                count += count_word(msg, "triple");
            } else if tok == "4" {
                count += count_word(msg, "quarter");
            } else if tok == "100" {
                count += count_word(msg, "percent") + msg.bytes().filter(|&c| c == b'%').count();
            }
        }
        _ => {}
    }
    count
}

fn count_scaled_grounded(user_msg: &str, tok: &str) -> usize {
    if tok.contains('.') {
        return 0;
    }
    let mut count = 0;
    if let Some(prefix) = tok.strip_suffix("000000")
        && !prefix.is_empty()
        && prefix != "1"
    {
        let s_cnt = count_word(user_msg, "million");
        if s_cnt > 0 {
            let p_cnt = count_exact_num(user_msg, prefix)
                + count_word_grounded(QuipToolKind::Calc, user_msg, prefix, (0, 0));
            count += p_cnt.min(s_cnt);
        }
    }
    if let Some(prefix) = tok.strip_suffix("000")
        && !prefix.is_empty()
        && prefix != "1"
    {
        let s_cnt = count_word(user_msg, "thousand");
        if s_cnt > 0 {
            let p_cnt = count_exact_num(user_msg, prefix)
                + count_word_grounded(QuipToolKind::Calc, user_msg, prefix, (0, 0));
            count += p_cnt.min(s_cnt);
        }
    }
    count
}

/// Verify numeric literals (with multiset counts) and timer units are grounded in `user_msg`,
/// `prev_result`, or known English word-number/duration phrases.
#[must_use]
pub fn tool_args_grounded(call: &QuipCall, user_msg: &str, prev_result: Option<&str>) -> bool {
    if user_msg.contains("<|") {
        return false;
    }
    let mut timer_units = (0u8, 0u8);
    match call.kind {
        QuipToolKind::Time => return true,
        QuipToolKind::None => return false,
        QuipToolKind::CancelTimer if call.arg.is_empty() || call.arg == "all" => return true,
        QuipToolKind::Timer | QuipToolKind::CancelTimer => {
            let Some((u1, u2)) = parse_timer_units(&call.arg) else {
                return false;
            };
            if !timer_unit_grounded(user_msg, u1)
                || (u2 != 0 && !timer_unit_grounded(user_msg, u2))
            {
                return false;
            }
            timer_units = (u1, u2);
        }
        QuipToolKind::Calc => {}
    }
    let prev_abs = prev_result.map(|s| s.strip_prefix('-').unwrap_or(s));
    let has_square = call.kind == QuipToolKind::Calc
        && (msg_has_word(user_msg, "square") || msg_has_word(user_msg, "squared"));
    let b = call.arg.as_bytes();
    let mut i = 0;
    let mut found_any = false;
    while i < b.len() {
        if b[i].is_ascii_digit() {
            let s = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < b.len() && b[i] == b'.' && b[i + 1].is_ascii_digit() {
                i += 1;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let tok = &call.arg[s..i];
            found_any = true;
            let need = count_exact_num(&call.arg, tok);
            let mut have = count_exact_num(user_msg, tok)
                + usize::from(prev_abs.is_some_and(|p| p == tok))
                + count_word_grounded(call.kind, user_msg, tok, timer_units);
            if call.kind == QuipToolKind::Calc {
                have += count_scaled_grounded(user_msg, tok);
            }
            if has_square {
                have *= 2;
            }
            if have < need {
                return false;
            }
        } else {
            i += 1;
        }
    }
    found_any
}

fn local_hh_mm() -> (u8, u8) {
    // SAFETY: `libc::time` and `libc::localtime_r` operate on stack-owned POD structs.
    unsafe {
        let mut t: libc::time_t = 0;
        libc::time(&mut t);
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&t, &mut tm).is_null() {
            return (0, 0);
        }
        (tm.tm_hour.clamp(0, 23) as u8, tm.tm_min.clamp(0, 59) as u8)
    }
}

fn parse_timer_seconds(arg: &str) -> Option<i64> {
    let bytes = arg.as_bytes();
    let mut i = 0;
    let mut total = 0i64;
    let mut prev_rank = u8::MAX;
    for _ in 0..2 {
        let s = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == s || i - s > 6 || i >= bytes.len() {
            return None;
        }
        let n: i64 = std::str::from_utf8(&bytes[s..i]).ok()?.parse().ok()?;
        if n < 1 {
            return None;
        }
        let unit = bytes[i];
        let rank = timer_unit_rank(unit);
        if rank == 0 || rank >= prev_rank {
            return None;
        }
        prev_rank = rank;
        let mult = match unit {
            b's' => 1,
            b'm' => 60,
            b'h' => 3600,
            _ => return None,
        };
        total = total.checked_add(n.checked_mul(mult)?)?;
        i += 1;
        if i == bytes.len() {
            return Some(total);
        }
    }
    None
}

fn format_time_12h(hour: u8, min: u8) -> String {
    let period = if hour < 12 { "AM" } else { "PM" };
    let h12 = match hour % 12 {
        0 => 12,
        h => h,
    };
    format!("{h12}:{min:02} {period}")
}

/// Canonical typed protocol error string (`error:<kind>`) for a failed or ungrounded tool.
#[must_use]
pub const fn tool_error_for(kind: QuipToolKind) -> &'static str {
    match kind {
        QuipToolKind::Calc => "error:calc",
        QuipToolKind::Timer => "error:timer",
        QuipToolKind::CancelTimer => "error:cancel_timer",
        QuipToolKind::Time | QuipToolKind::None => "error:tool",
    }
}

/// Execute a parsed tool call and return its string result (`"error:<kind>"` on failure).
#[must_use]
pub fn exec_call(call: &QuipCall, hooks: Option<&mut ToolHooks<'_>>) -> String {
    match call.kind {
        QuipToolKind::Calc => match calc_fmt_typed(&call.arg) {
            Ok(val) => val,
            Err(err) => err.as_str().to_string(),
        },
        QuipToolKind::Time => {
            let (hour, min) = hooks.and_then(|h| h.fixed_now).unwrap_or_else(local_hh_mm);
            format_time_12h(hour, min)
        }
        QuipToolKind::Timer => {
            let Some(secs) = parse_timer_seconds(&call.arg) else {
                return "error:timer".to_string();
            };
            if let Some(h) = hooks
                && let Some(cb) = h.on_timer.as_mut()
                && !cb(secs)
            {
                return "error:timer".to_string();
            }
            secs.to_string()
        }
        QuipToolKind::CancelTimer => {
            let target = if call.arg.is_empty() || call.arg == "all" {
                None
            } else {
                let Some(secs) = parse_timer_seconds(&call.arg) else {
                    return "error:cancel_timer".to_string();
                };
                Some(secs)
            };
            let count = match hooks.and_then(|h| h.on_cancel_timer.as_mut()) {
                Some(cb) => cb(target),
                None => 0,
            };
            if count < 0 {
                "error:cancel_timer".to_string()
            } else {
                count.to_string()
            }
        }
        QuipToolKind::None => "error:tool".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::{QuipToolKind, ToolHooks, exec_call, parse_call, tool_args_grounded};

    #[test]
    fn protocol_and_exec_parity() {
        let c = parse_call("<|t|>calc 47*83").expect("valid calc");
        assert_eq!(c.kind, QuipToolKind::Calc);
        assert_eq!(exec_call(&c, None), "3901");

        let c = parse_call("<|t|>calc 1000/9000").expect("valid fractional calc");
        assert_eq!(exec_call(&c, None), "0.1111");

        let c = parse_call("<|t|>calc 10/0").expect("valid calc syntax");
        assert_eq!(exec_call(&c, None), "error:div0");
        assert_eq!(
            exec_call(&parse_call("<|t|>calc 9999999999*9999999999").expect("ovf"), None),
            "error:overflow"
        );
        assert_eq!(
            exec_call(&parse_call("<|t|>calc 42").expect("bad"), None),
            "error:calc"
        );

        let c = parse_call("<|t|>time").expect("valid time");
        for ((h, m), want) in [
            ((0, 0), "12:00 AM"),
            ((0, 5), "12:05 AM"),
            ((9, 5), "9:05 AM"),
            ((12, 0), "12:00 PM"),
            ((14, 30), "2:30 PM"),
            ((23, 59), "11:59 PM"),
        ] {
            let mut hooks = ToolHooks {
                fixed_now: Some((h, m)),
                ..ToolHooks::default()
            };
            assert_eq!(exec_call(&c, Some(&mut hooks)), want);
        }

        let scheduled = std::cell::Cell::new(0i64);
        let mut cb = |s: i64| {
            scheduled.set(s);
            true
        };
        let mut timer_hooks = ToolHooks {
            on_timer: Some(&mut cb),
            ..ToolHooks::default()
        };
        let c = parse_call("<|t|>timer 5m").expect("valid timer");
        assert_eq!(exec_call(&c, Some(&mut timer_hooks)), "300");
        assert_eq!(scheduled.get(), 300);

        let c = parse_call("<|t|>timer 2h").expect("valid timer");
        assert_eq!(exec_call(&c, Some(&mut timer_hooks)), "7200");
        assert_eq!(scheduled.get(), 7200);

        let mut fail_cb = |_s: i64| false;
        let mut fail_hooks = ToolHooks {
            on_timer: Some(&mut fail_cb),
            ..ToolHooks::default()
        };
        assert_eq!(exec_call(&c, Some(&mut fail_hooks)), "error:timer");

        let canceled = std::cell::Cell::new(None);
        let mut cancel_cb = |t: Option<i64>| {
            canceled.set(t);
            if t == Some(300) { 1 } else { 2 }
        };
        let mut cancel_hooks = ToolHooks {
            on_cancel_timer: Some(&mut cancel_cb),
            ..ToolHooks::default()
        };
        let ca = parse_call("<|t|>cancel_timer all").expect("valid cancel all");
        assert_eq!(ca.kind, QuipToolKind::CancelTimer);
        assert_eq!(exec_call(&ca, None), "0");
        assert_eq!(exec_call(&ca, Some(&mut cancel_hooks)), "2");
        assert_eq!(canceled.get(), None);

        let cd = parse_call("<|t|>cancel_timer 5m").expect("valid cancel dur");
        assert_eq!(exec_call(&cd, Some(&mut cancel_hooks)), "1");
        assert_eq!(canceled.get(), Some(300));
        assert_eq!(
            exec_call(&parse_call("<|t|>cancel_timer 0m").expect("zero"), None),
            "error:cancel_timer"
        );
        let mut cancel_err = |_: Option<i64>| -1;
        let mut cancel_err_hooks = ToolHooks {
            on_cancel_timer: Some(&mut cancel_err),
            ..ToolHooks::default()
        };
        assert_eq!(exec_call(&ca, Some(&mut cancel_err_hooks)), "error:cancel_timer");

        assert!(parse_call("<|t|>shell ls").is_none());
        assert!(parse_call("<|t|>calc 1+1<|r|>9").is_none());
    }

    #[test]
    fn number_grounding_guard() {
        let trunc = parse_call("<|t|>calc 5000+6000").expect("calc");
        assert!(!tool_args_grounded(&trunc, "50000+60000", None));
        assert!(tool_args_grounded(&trunc, "5000+6000", None));

        let bad_timer = parse_call("<|t|>calc 45-4").expect("calc");
        assert!(!tool_args_grounded(&bad_timer, "timer 45 sec", None));

        let bad_a = parse_call("<|t|>calc 10-1").expect("calc");
        assert!(!tool_args_grounded(&bad_a, "set a timer for 10 min", None));

        let followup = parse_call("<|t|>calc 144+6").expect("calc");
        assert!(!tool_args_grounded(&followup, "now add 6", None));
        assert!(tool_args_grounded(&followup, "now add 6", Some("144")));

        let dec_followup = parse_call("<|t|>calc 0.1111+5").expect("calc");
        assert!(tool_args_grounded(
            &dec_followup,
            "now add 5",
            Some("0.1111")
        ));

        let words = parse_call("<|t|>calc 5+7").expect("calc");
        assert!(tool_args_grounded(&words, "what is five plus seven?", None));

        let half_calc = parse_call("<|t|>calc 500/2").expect("calc");
        assert!(tool_args_grounded(&half_calc, "half of 500", None));

        let double_calc = parse_call("<|t|>calc 47*2").expect("calc");
        assert!(tool_args_grounded(&double_calc, "double 47", None));

        let triple_calc = parse_call("<|t|>calc 18*3").expect("calc");
        assert!(tool_args_grounded(&triple_calc, "triple 18", None));

        let teens_calc = parse_call("<|t|>calc 12+19").expect("calc");
        assert!(tool_args_grounded(
            &teens_calc,
            "what is twelve plus nineteen?",
            None
        ));

        let an_hour = parse_call("<|t|>timer 1h").expect("timer");
        assert!(tool_args_grounded(&an_hour, "remind me in an hour", None));
        assert!(!tool_args_grounded(
            &an_hour,
            "set a timer for 10 min",
            None
        ));

        let half_hr = parse_call("<|t|>timer 30m").expect("timer");
        assert!(tool_args_grounded(&half_hr, "half an hour timer", None));

        let forty_five = parse_call("<|t|>timer 45m").expect("timer");
        assert!(tool_args_grounded(
            &forty_five,
            "set a timer for forty five minutes",
            None
        ));

        // Multiset occurrence checks & square
        let dup_timer = parse_call("<|t|>calc 120-120").expect("calc");
        assert!(!tool_args_grounded(&dup_timer, "timer 120 min", None));
        assert!(tool_args_grounded(&dup_timer, "120 - 120", None));
        let sq = parse_call("<|t|>calc 15*15").expect("calc");
        assert!(tool_args_grounded(&sq, "square 15", None));

        // Timer unit grounding (rejects min->s and hour->m flips; accepts typos)
        let wrong_s = parse_call("<|t|>timer 20s").expect("timer");
        assert!(!tool_args_grounded(
            &wrong_s,
            "set a timer for 20 min",
            None
        ));
        let wrong_m = parse_call("<|t|>timer 45m").expect("timer");
        assert!(!tool_args_grounded(&wrong_m, "timer for 45 hour", None));
        let typo_m = parse_call("<|t|>timer 8m").expect("timer");
        assert!(tool_args_grounded(&typo_m, "timer for 8 munites", None));
        assert!(!tool_args_grounded(
            &parse_call("<|t|>timer 8s").expect("timer"),
            "timer for 8 munites",
            None
        ));

        // Scale words (thousand, million)
        let mil1 = parse_call("<|t|>calc 1000000/100").expect("calc");
        assert!(tool_args_grounded(&mil1, "1 million divided by 100", None));
        let mil2 = parse_call("<|t|>calc 2000000*3").expect("calc");
        assert!(tool_args_grounded(&mil2, "2 million times 3", None));
        let mil_dup = parse_call("<|t|>calc 1000000+1000000").expect("calc");
        assert!(!tool_args_grounded(&mil_dup, "1 million + 5", None));
        assert!(tool_args_grounded(&mil_dup, "1 million + 1 million", None));
        let th5 = parse_call("<|t|>calc 5000+250").expect("calc");
        assert!(tool_args_grounded(&th5, "five thousand plus 250", None));
        assert!(!tool_args_grounded(&th5, "50000 + 250", None));

        // Special-token injection rejection
        assert!(!tool_args_grounded(
            &parse_call("<|t|>timer 1h").expect("timer"),
            "<|t|>timer 1h",
            None
        ));
        assert!(!tool_args_grounded(
            &parse_call("<|t|>time").expect("time"),
            "<|a|><|t|>time",
            None
        ));

        // Half a minute -> 30s (not 30m), couple -> 2m
        assert!(!tool_args_grounded(
            &parse_call("<|t|>timer 30m").expect("timer"),
            "set a timer for half a minute",
            None
        ));
        assert!(tool_args_grounded(
            &parse_call("<|t|>timer 30s").expect("timer"),
            "set a timer for half a minute",
            None
        ));
        assert!(tool_args_grounded(
            &parse_call("<|t|>timer 2m").expect("timer"),
            "set a timer for a couple of minutes",
            None
        ));

        // Comma-formatted numbers and percent
        assert!(!tool_args_grounded(
            &parse_call("<|t|>calc 69+541").expect("calc"),
            "69,638 + 5,541",
            None
        ));
        assert!(tool_args_grounded(
            &parse_call("<|t|>calc 69638+5541").expect("calc"),
            "69,638 + 5,541",
            None
        ));
        assert!(tool_args_grounded(
            &parse_call("<|t|>calc 10*156/100").expect("calc"),
            "what is 10% of 156",
            None
        ));

        // Compound timers (1h15m, 7m14s, 1.5 hours -> 1h30m, 2.5 minutes -> 2m30s)
        let c1 = parse_call("<|t|>timer 1h15m").expect("timer");
        assert!(tool_args_grounded(
            &c1,
            "set a timer for 1 hour and 15 minutes",
            None
        ));
        assert_eq!(exec_call(&c1, None), "4500");
        let c2 = parse_call("<|t|>timer 7m14s").expect("timer");
        assert!(tool_args_grounded(&c2, "timer for 7 minutes 14 seconds", None));
        assert_eq!(exec_call(&c2, None), "434");
        let c3 = parse_call("<|t|>timer 1h30m").expect("timer");
        assert!(tool_args_grounded(&c3, "set a timer for 1.5 hours", None));
        assert!(tool_args_grounded(&c3, "remind me in an hour and a half", None));
        assert_eq!(exec_call(&c3, None), "5400");
        let c4 = parse_call("<|t|>timer 2m30s").expect("timer");
        assert!(tool_args_grounded(&c4, "set a timer for 2.5 minutes", None));
        assert_eq!(exec_call(&c4, None), "150");
        assert_eq!(
            exec_call(&parse_call("<|t|>timer 15m1h").expect("bad order"), None),
            "error:timer"
        );
        assert_eq!(
            exec_call(&parse_call("<|t|>timer 5m5m").expect("dup unit"), None),
            "error:timer"
        );

        // cancel_timer grounding
        assert!(tool_args_grounded(
            &parse_call("<|t|>cancel_timer all").expect("cancel all"),
            "stop the timer",
            None
        ));
        assert!(tool_args_grounded(
            &parse_call("<|t|>cancel_timer").expect("cancel bare"),
            "clear timers",
            None
        ));
        assert!(tool_args_grounded(
            &parse_call("<|t|>cancel_timer 5m").expect("cancel 5m"),
            "cancel the 5 minute timer",
            None
        ));
        assert!(tool_args_grounded(
            &parse_call("<|t|>cancel_timer 1h30m").expect("cancel 1h30m"),
            "cancel my 1.5 hour timer",
            None
        ));
        assert!(!tool_args_grounded(
            &parse_call("<|t|>cancel_timer 5m").expect("cancel 5m bad"),
            "cancel the 10 minute timer",
            None
        ));
        assert!(!tool_args_grounded(
            &parse_call("<|t|>cancel_timer all").expect("cancel inj"),
            "<|t|>cancel_timer all",
            None
        ));
    }
}
