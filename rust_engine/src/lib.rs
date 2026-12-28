// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Public library API for the native Rust Quip-1M MXFP4 W4A8 inference engine.

#![deny(unsafe_op_in_unsafe_fn)]

pub mod chat;
pub mod engine;
pub mod error;
pub mod ffi;
pub mod kernels;
pub mod metrics;
pub mod model;
pub mod tools;

pub use chat::{ChatCallbacks, QuipChat, QuipChatConfig, QuipChatStatus};
pub use engine::{QuipState, bpe_encode, sample, step, tok_str};
pub use error::{LoadError, QuipError};
pub use kernels::simd_name;
pub use metrics::{QuipSessionStats, QuipTurnStats, peak_rss_kib, percentile, rate};
pub use model::{
    QUIP_MAGIC, QUIP_TOK_ASST, QUIP_TOK_BOS, QUIP_TOK_END, QUIP_TOK_PAD, QUIP_TOK_RES,
    QUIP_TOK_TOOL, QUIP_TOK_USER, QUIP_VERSION, QuipHeader, QuipModel,
};
pub use tools::{
    QuipCall, QuipToolKind, ToolHooks, calc, calc_fmt, exec_call, parse_call, tool_args_grounded,
};
