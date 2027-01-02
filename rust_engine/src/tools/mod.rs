// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Public exports for Quip-1M calculator, tool protocol parser, and dispatcher.

mod calc;
mod protocol;

pub use calc::{CalcErr, calc, calc_fmt, calc_fmt_typed};
pub use protocol::{
    QuipCall, QuipToolKind, ToolHooks, exec_call, parse_call, tool_args_grounded, tool_error_for,
};
