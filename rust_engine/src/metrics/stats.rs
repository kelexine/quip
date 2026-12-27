// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Monotonic nanosecond timing, percentiles, VmHWM RSS measurement, and text/JSON metrics.

use std::sync::OnceLock;
use std::time::Instant;

/// Per-turn timing and token statistics.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct QuipTurnStats {
    pub prompt_tokens: i32,
    pub reply_tokens: i32,
    pub decode_steps: i32,
    pub tool_calls: i32,
    pub prefill_ns: u64,
    pub ttft_ns: u64,
    pub decode_ns: u64,
    pub tool_ns: u64,
}

/// Cumulative session statistics across turns.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct QuipSessionStats {
    pub turns: i32,
    pub ttft_turns: i32,
    pub sum: QuipTurnStats,
}

impl QuipSessionStats {
    /// Accumulate a turn's stats into the session totals.
    pub fn add(&mut self, t: &QuipTurnStats) {
        self.turns += 1;
        if t.ttft_ns > 0 {
            self.ttft_turns += 1;
            self.sum.ttft_ns += t.ttft_ns;
        }
        self.sum.prompt_tokens += t.prompt_tokens;
        self.sum.reply_tokens += t.reply_tokens;
        self.sum.decode_steps += t.decode_steps;
        self.sum.tool_calls += t.tool_calls;
        self.sum.prefill_ns += t.prefill_ns;
        self.sum.decode_ns += t.decode_ns;
        self.sum.tool_ns += t.tool_ns;
    }
}

/// Monotonic nanoseconds since process-local epoch.
#[must_use]
pub fn now_ns() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    let base = START.get_or_init(Instant::now);
    base.elapsed().as_nanos() as u64
}

/// Tokens per second from `count` and elapsed nanoseconds.
#[must_use]
pub fn rate(count: i32, ns: u64) -> f64 {
    if count > 0 && ns > 0 {
        f64::from(count) * 1e9 / (ns as f64)
    } else {
        0.0
    }
}

/// Linearly interpolated percentile over `vals` (sorts `vals` in-place).
#[must_use]
pub fn percentile(vals: &mut [f64], pct: f64) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(f64::total_cmp);
    if pct <= 0.0 {
        return vals[0];
    }
    if pct >= 100.0 {
        return vals[vals.len() - 1];
    }
    let idx = (pct / 100.0) * ((vals.len() - 1) as f64);
    let lo = idx as usize;
    let hi = (lo + 1).min(vals.len() - 1);
    let frac = idx - (lo as f64);
    vals[lo] * (1.0 - frac) + vals[hi] * frac
}

/// Process peak resident set size in KiB (`VmHWM` on Linux, `getrusage` fallback).
#[must_use]
pub fn peak_rss_kib() -> i64 {
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:")
                && let Some(num) = rest.split_whitespace().next()
                && let Ok(hwm) = num.parse::<i64>()
                && hwm > 0
            {
                return hwm;
            }
        }
    }

    // SAFETY: `getrusage` populates a stack-owned zeroed `libc::rusage`.
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) != 0 {
            return -1;
        }
        #[cfg(target_os = "macos")]
        {
            (usage.ru_maxrss / 1024) as i64
        }
        #[cfg(not(target_os = "macos"))]
        {
            usage.ru_maxrss as i64
        }
    }
}

/// Format per-turn metrics matching `c_engine/quip_metrics.c`.
#[must_use]
pub fn format_turn_stats(t: &QuipTurnStats, ctx_used: usize, ctx_max: usize, json: bool) -> String {
    let prefill_tps = rate(t.prompt_tokens, t.prefill_ns);
    let decode_tps = rate(t.decode_steps, t.decode_ns);
    let tpot_ms = if t.decode_steps > 0 {
        (t.decode_ns as f64) / 1e6 / f64::from(t.decode_steps)
    } else {
        0.0
    };
    let ttft_ms = (t.ttft_ns as f64) / 1e6;
    let tool_us = (t.tool_ns as f64) / 1e3;

    if json {
        return format!(
            "{{\"prompt_tokens\":{},\"prefill_tps\":{prefill_tps:.2},\"ttft_ms\":{ttft_ms:.3},\
\"reply_tokens\":{},\"decode_tps\":{decode_tps:.2},\"tpot_ms\":{tpot_ms:.3},\
\"tool_calls\":{},\"tool_us\":{tool_us:.2},\"ctx_used\":{ctx_used},\"ctx_max\":{ctx_max}}}",
            t.prompt_tokens, t.reply_tokens, t.tool_calls
        );
    }

    let mut out = format!(
        "[prefill {} tok @ {prefill_tps:.0} tk/s | ttft {ttft_ms:.2} ms | decode {} tok @ {decode_tps:.0} tk/s ({tpot_ms:.2} ms/tok)",
        t.prompt_tokens, t.reply_tokens
    );
    if t.tool_calls > 0 {
        out.push_str(&format!(" | tools {} ({tool_us:.1} us)", t.tool_calls));
    }
    out.push_str(&format!(" | ctx {ctx_used}/{ctx_max}]"));
    out
}

/// Format session summary metrics matching `c_engine/quip_metrics.c`.
#[must_use]
pub fn format_session_stats(
    s: &QuipSessionStats,
    simd_name: &str,
    state_bytes: usize,
    json: bool,
) -> String {
    if s.turns == 0 {
        return if json {
            "{\"turns\":0}".to_string()
        } else {
            "[no turns yet]".to_string()
        };
    }
    let prefill_tps = rate(s.sum.prompt_tokens, s.sum.prefill_ns);
    let decode_tps = rate(s.sum.decode_steps, s.sum.decode_ns);
    let tpot_ms = if s.sum.decode_steps > 0 {
        (s.sum.decode_ns as f64) / 1e6 / f64::from(s.sum.decode_steps)
    } else {
        0.0
    };
    let avg_ttft = if s.ttft_turns > 0 {
        (s.sum.ttft_ns as f64) / 1e6 / f64::from(s.ttft_turns)
    } else {
        0.0
    };
    let rss_kib = peak_rss_kib();
    let state_kib = (state_bytes as f64) / 1024.0;

    if json {
        return format!(
            "{{\"turns\":{},\"in_tokens\":{},\"out_tokens\":{},\"tool_calls\":{},\
\"prefill_tps\":{prefill_tps:.2},\"decode_tps\":{decode_tps:.2},\"tpot_ms\":{tpot_ms:.3},\
\"avg_ttft_ms\":{avg_ttft:.3},\"state_kib\":{state_kib:.2},\"peak_rss_kib\":{rss_kib},\"simd\":\"{simd_name}\"}}",
            s.turns, s.sum.prompt_tokens, s.sum.reply_tokens, s.sum.tool_calls
        );
    }

    format!(
        "[session: {} turns | {} in / {} out tok | tools {} | prefill {prefill_tps:.0} tk/s | \
decode {decode_tps:.0} tk/s ({tpot_ms:.2} ms/tok) | avg ttft {avg_ttft:.2} ms | state {state_kib:.1} KiB | \
peak RSS {rss_kib} KiB | SIMD {simd_name}]",
        s.turns, s.sum.prompt_tokens, s.sum.reply_tokens, s.sum.tool_calls
    )
}

#[cfg(test)]
mod tests {
    use super::{QuipSessionStats, QuipTurnStats, percentile, rate};

    #[test]
    fn rate_percentile_and_session_totals() {
        assert_eq!(rate(0, 100), 0.0);
        assert_eq!(rate(5, 0), 0.0);
        assert!((rate(4, 2_000_000_000) - 2.0).abs() < 1e-9);

        let mut xs = [50.0, 10.0, 40.0, 20.0, 30.0];
        assert!((percentile(&mut xs, 0.0) - 10.0).abs() < 1e-9);
        assert!((percentile(&mut xs, 50.0) - 30.0).abs() < 1e-9);
        assert!((percentile(&mut xs, 100.0) - 50.0).abs() < 1e-9);

        let mut s = QuipSessionStats::default();
        let t1 = QuipTurnStats {
            prompt_tokens: 4,
            reply_tokens: 2,
            decode_steps: 2,
            ttft_ns: 1_000_000,
            ..Default::default()
        };
        let t2 = QuipTurnStats {
            prompt_tokens: 4,
            ..Default::default()
        };
        s.add(&t1);
        s.add(&t2);
        assert_eq!(s.turns, 2);
        assert_eq!(s.ttft_turns, 1);
        assert_eq!(s.sum.ttft_ns, 1_000_000);
    }
}
