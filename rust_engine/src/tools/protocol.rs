// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Tool-call protocol parser and executor matching
//          quip/tools/{protocol,exec}.py and c_engine/quip_tools.c.

use super::calc::calc_fmt_typed;

const MAX_TOOL_ARG_LEN: usize = 63;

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

fn timer_unit_rank(u: u8) -> u8 {
    match u {
        b's' => 1,
        b'm' => 2,
        b'h' => 3,
        _ => 0,
    }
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

/// Canonical typed protocol error string (`error:<kind>`) for a failed or unknown tool.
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
    use super::{QuipToolKind, ToolHooks, exec_call, parse_call};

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

        // Compound timers (1h15m, 7m14s, 1h30m, 2m30s) and invalid ordering/duplicates
        assert_eq!(
            exec_call(&parse_call("<|t|>timer 1h15m").expect("1h15m"), None),
            "4500"
        );
        assert_eq!(
            exec_call(&parse_call("<|t|>timer 7m14s").expect("7m14s"), None),
            "434"
        );
        assert_eq!(
            exec_call(&parse_call("<|t|>timer 1h30m").expect("1h30m"), None),
            "5400"
        );
        assert_eq!(
            exec_call(&parse_call("<|t|>timer 2m30s").expect("2m30s"), None),
            "150"
        );
        assert_eq!(
            exec_call(&parse_call("<|t|>timer 15m1h").expect("bad order"), None),
            "error:timer"
        );
        assert_eq!(
            exec_call(&parse_call("<|t|>timer 5m5m").expect("dup unit"), None),
            "error:timer"
        );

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
}
