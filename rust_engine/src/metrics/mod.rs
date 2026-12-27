// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Public exports for Quip-1M turn/session performance metrics and formatting.

mod stats;

pub use stats::{
    QuipSessionStats, QuipTurnStats, format_session_stats, format_turn_stats, now_ns, peak_rss_kib,
    percentile, rate,
};
