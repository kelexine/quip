// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Tool-call protocol parser and executor matching quip/tools/{protocol,exec}.py and c_engine/quip_tools.c.

use super::calc::calc;

const MAX_TOOL_ARG_LEN: usize = 63;

/// Supported Quip-1M tool types.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuipToolKind {
    None = 0,
    Calc = 1,
    Time = 2,
    Timer = 3,
}

impl QuipToolKind {
    /// Canonical lowercase tool name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Calc => "calc",
            Self::Time => "time",
            Self::Timer => "timer",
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

/// Host callbacks for `time` (optional deterministic clock) and `timer` (e.g., Android AlarmManager).
#[derive(Default)]
pub struct ToolHooks<'a> {
    /// Return `true` if timer was scheduled; `false` reports `"error"` back to the model.
    pub on_timer: Option<&'a mut dyn FnMut(i64) -> bool>,
    /// Optional deterministic `(hour, minute)` override for tests.
    pub fixed_now: Option<(u8, u8)>,
}

/// Parse `<|t|>calc 47*83`, `<|t|>time`, or `<|t|>timer 5m`.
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
        _ => return None,
    };
    Some(QuipCall {
        kind,
        arg: arg.to_string(),
    })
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
    if bytes.len() < 2 {
        return None;
    }
    let unit = *bytes.last()?;
    let num_bytes = &bytes[..bytes.len() - 1];
    if num_bytes.is_empty() || num_bytes.len() > 6 || !num_bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let n: i64 = std::str::from_utf8(num_bytes).ok()?.parse().ok()?;
    if n < 1 {
        return None;
    }
    let mult = match unit {
        b's' => 1,
        b'm' => 60,
        b'h' => 3600,
        _ => return None,
    };
    n.checked_mul(mult)
}

/// Execute a parsed tool call and return its string result (`"error"` on failure).
#[must_use]
pub fn exec_call(call: &QuipCall, hooks: Option<&mut ToolHooks<'_>>) -> String {
    match call.kind {
        QuipToolKind::Calc => calc(&call.arg)
            .map(|v| v.to_string())
            .unwrap_or_else(|| "error".to_string()),
        QuipToolKind::Time => {
            let (hour, min) = hooks.and_then(|h| h.fixed_now).unwrap_or_else(local_hh_mm);
            format!("{hour:02}:{min:02}")
        }
        QuipToolKind::Timer => {
            let Some(secs) = parse_timer_seconds(&call.arg) else {
                return "error".to_string();
            };
            if let Some(h) = hooks
                && let Some(cb) = h.on_timer.as_mut()
                && !cb(secs)
            {
                return "error".to_string();
            }
            secs.to_string()
        }
        QuipToolKind::None => "error".to_string(),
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

        let c = parse_call("<|t|>calc 10/0").expect("valid calc syntax");
        assert_eq!(exec_call(&c, None), "error");

        let mut hooks = ToolHooks {
            on_timer: None,
            fixed_now: Some((9, 5)),
        };
        let c = parse_call("<|t|>time").expect("valid time");
        assert_eq!(exec_call(&c, Some(&mut hooks)), "09:05");

        let scheduled = std::cell::Cell::new(0i64);
        let mut cb = |s: i64| {
            scheduled.set(s);
            true
        };
        let mut timer_hooks = ToolHooks {
            on_timer: Some(&mut cb),
            fixed_now: None,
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
            fixed_now: None,
        };
        assert_eq!(exec_call(&c, Some(&mut fail_hooks)), "error");

        assert!(parse_call("<|t|>shell ls").is_none());
        assert!(parse_call("<|t|>calc 1+1<|r|>9").is_none());
    }
}
