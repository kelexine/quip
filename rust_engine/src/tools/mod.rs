// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Public exports for Quip-1M calculator, tool protocol parser, and dispatcher.

mod calc;
mod protocol;

pub use calc::{calc, calc_fmt};
pub use protocol::{QuipCall, QuipToolKind, ToolHooks, exec_call, parse_call, tool_args_grounded};
