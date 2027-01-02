// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Reentrant, zero-global chat session with streaming callbacks, tool loop, and cancellation.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::engine::{QuipState, bpe_encode, bpe_encode_plain, sample, step, tok_str};
use crate::error::LoadError;
use crate::metrics::{QuipSessionStats, QuipTurnStats, now_ns};
use crate::model::{
    QUIP_TOK_ASST, QUIP_TOK_END, QUIP_TOK_RES, QUIP_TOK_TOOL, QUIP_TOK_USER, QuipModel,
};
use crate::tools::{QuipToolKind, ToolHooks, exec_call, parse_call};

pub const QUIP_CHAT_MAX_INPUT: usize = 256;
pub const QUIP_CHAT_MAX_NEW: usize = 128;

/// Normalize Unicode math operators/quotes to ASCII and strip thousands commas in digit groups.
pub(crate) fn normalize_input(msg: &str) -> String {
    let mut mapped = String::with_capacity(msg.len());
    for ch in msg.chars() {
        match ch {
            '\u{00D7}' => mapped.push('*'),
            '\u{00F7}' => mapped.push('/'),
            '\u{2212}' | '\u{2013}' | '\u{2014}' => mapped.push('-'),
            '\u{2018}' | '\u{2019}' => mapped.push('\''),
            '\u{201C}' | '\u{201D}' => mapped.push('"'),
            _ => mapped.push(ch),
        }
    }
    let b = mapped.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_digit() {
            let start = i;
            let preceded_by_dot = start > 0 && b[start - 1] == b'.';
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            let head_len = i - start;
            let mut valid = !preceded_by_dot && (1..=3).contains(&head_len);
            let mut groups = 0usize;
            while i + 1 < b.len() && b[i] == b',' && b[i + 1].is_ascii_digit() {
                let g_start = i + 1;
                i = g_start;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
                if i - g_start != 3 {
                    valid = false;
                }
                groups += 1;
            }
            let strip = valid && groups > 0;
            for &ch in &b[start..i] {
                if strip && ch == b',' {
                    continue;
                }
                out.push(ch);
            }
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    // SAFETY: `mapped` was valid UTF-8 and we only skipped ASCII `,` bytes.
    String::from_utf8(out).unwrap_or(mapped)
}

/// Sampling and tool-execution parameters for a `QuipChat` session.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QuipChatConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub rep_penalty: f32,
    pub max_new: i32,
    pub enable_tools: bool,
    pub seed: u32,
    pub n_loops: u32,
    pub last_loop_kv: bool,
}

impl QuipChatConfig {
    /// Default chat configuration matching `quip_chat_default_config`.
    #[must_use]
    pub fn with_seed(seed: u32) -> Self {
        Self {
            temperature: 0.5,
            top_p: 0.85,
            rep_penalty: 1.12,
            max_new: 48,
            enable_tools: true,
            seed,
            n_loops: 0,
            last_loop_kv: false,
        }
    }
}

/// Callback invoked when a tool call finishes executing.
pub type ToolCallback<'a> = &'a mut dyn FnMut(QuipToolKind, &str, &str);

/// Optional host callbacks invoked during `QuipChat::turn`.
#[derive(Default)]
pub struct ChatCallbacks<'a> {
    pub on_token: Option<&'a mut dyn FnMut(&str)>,
    pub on_tool: Option<ToolCallback<'a>>,
    pub on_timer: Option<&'a mut dyn FnMut(i64) -> bool>,
    pub on_cancel_timer: Option<&'a mut dyn FnMut(Option<i64>) -> i64>,
    pub fixed_now: Option<(u8, u8)>,
}

/// Status returned by `QuipChat::turn`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuipChatStatus {
    Ok = 0,
    OkAfterReset = 1,
    Empty = 2,
    TooLong = 3,
}

/// Reentrant chat session holding model weights, recurrent/KV state, config, and metrics.
#[derive(Debug, Clone)]
pub struct QuipChat {
    pub model: QuipModel,
    pub state: QuipState,
    pub cfg: QuipChatConfig,
    pub session: QuipSessionStats,
}

impl QuipChat {
    /// Open a `.qbin` model file and initialize a chat session.
    pub fn open(path: impl AsRef<Path>, cfg: QuipChatConfig) -> Result<Self, LoadError> {
        let model = QuipModel::load(path)?;
        Self::from_model(model, cfg)
    }

    /// Construct a chat session from an already-loaded `QuipModel`.
    pub fn from_model(model: QuipModel, mut cfg: QuipChatConfig) -> Result<Self, LoadError> {
        if cfg.n_loops > model.header.n_loops
            || (cfg.n_loops > 0 && model.adaptive.is_none() && cfg.n_loops != model.header.n_loops)
        {
            return Err(LoadError::InvalidHeader("n_loops"));
        }
        cfg.max_new = cfg.max_new.clamp(1, QUIP_CHAT_MAX_NEW as i32);
        let state = QuipState::new_with_options(
            &model,
            model.header.max_seq_len as usize,
            cfg.seed,
            cfg.n_loops as usize,
            cfg.last_loop_kv,
        )?;
        Ok(Self {
            model,
            state,
            cfg,
            session: QuipSessionStats::default(),
        })
    }

    /// Clear conversation context while preserving the RNG stream.
    pub fn reset(&mut self) {
        let rng = self.state.rng_state;
        self.state.reset(rng);
    }

    /// Execute one user turn with optional streaming callbacks, tool execution, and cancellation.
    /// Deliberately omits `<|e|>` between turns so multi-turn memory matches training format.
    pub fn turn(
        &mut self,
        msg: &str,
        mut cb: Option<&mut ChatCallbacks<'_>>,
        stop: Option<&AtomicBool>,
    ) -> (QuipChatStatus, QuipTurnStats) {
        let mut stats = QuipTurnStats::default();
        if msg.len() > QUIP_CHAT_MAX_INPUT {
            return (QuipChatStatus::TooLong, stats);
        }

        let norm = normalize_input(msg);

        let max_new = self.cfg.max_new.clamp(1, QUIP_CHAT_MAX_NEW as i32) as usize;
        if self.state.max_seq <= max_new + 2 {
            return (QuipChatStatus::TooLong, stats);
        }
        let max_prompt = self.state.max_seq - max_new - 2;
        let enc_cap = max_prompt.min(QUIP_CHAT_MAX_INPUT);

        let encoded = bpe_encode_plain(&self.model, &norm, enc_cap + 1);
        if encoded.is_empty() {
            return (QuipChatStatus::Empty, stats);
        }
        if encoded.len() > enc_cap {
            return (QuipChatStatus::TooLong, stats);
        }

        let mut prompt_ids = Vec::with_capacity(encoded.len() + 2);
        prompt_ids.push(QUIP_TOK_USER);
        prompt_ids.extend_from_slice(&encoded);
        prompt_ids.push(QUIP_TOK_ASST);

        let is_stopped = || stop.is_some_and(|s| s.load(Ordering::Acquire));
        if is_stopped() {
            return (QuipChatStatus::Ok, stats);
        }

        let mut status = QuipChatStatus::Ok;
        let headroom = max_new + if self.cfg.enable_tools { 24 } else { 0 };
        if self.state.pos + prompt_ids.len() + headroom > self.state.max_seq {
            self.reset();
            status = QuipChatStatus::OkAfterReset;
        }

        let t0 = now_ns();
        for &tid in &prompt_ids {
            if is_stopped() {
                return (status, stats);
            }
            step(&mut self.state, &self.model, tid);
        }
        stats.prompt_tokens = prompt_ids.len() as i32;
        stats.prefill_ns = now_ns().saturating_sub(t0);

        let mut reply = Vec::with_capacity(max_new);
        let mut tool_mode = false;
        let mut call_buf = String::new();
        let mut decode_start = 0u64;

        while reply.len() < max_new && !is_stopped() {
            // Tool-call args must be copied verbatim; a penalty on repeated digits drops zeros.
            let rep_penalty = if tool_mode { 1.0 } else { self.cfg.rep_penalty };
            let tok = sample(
                &mut self.state,
                &reply,
                self.cfg.temperature,
                self.cfg.top_p,
                rep_penalty,
            );
            if reply.is_empty() {
                decode_start = now_ns();
                stats.ttft_ns = decode_start.saturating_sub(t0);
                if self.cfg.enable_tools && tok == QUIP_TOK_TOOL {
                    tool_mode = true;
                }
            }
            if tok == QUIP_TOK_END || tok == QUIP_TOK_USER {
                break;
            }
            if tool_mode && tok == QUIP_TOK_RES {
                break;
            }

            reply.push(tok);
            let piece = tok_str(&self.model, tok);
            if tool_mode {
                if call_buf.len() + piece.len() < 127 {
                    call_buf.push_str(&piece);
                }
            } else if let Some(cbs) = cb.as_deref_mut()
                && let Some(on_tok) = cbs.on_token.as_mut()
            {
                let out_s = if reply.len() == 1 {
                    piece.strip_prefix(' ').unwrap_or(piece.as_ref())
                } else {
                    piece.as_ref()
                };
                on_tok(out_s);
            }
            step(&mut self.state, &self.model, tok);
            stats.decode_steps += 1;
        }
        if decode_start > 0 {
            stats.decode_ns += now_ns().saturating_sub(decode_start);
        }
        stats.reply_tokens += reply.len() as i32;

        if tool_mode && !is_stopped() {
            self.run_tool_followup(&call_buf, max_new, cb, stop, &mut stats);
        }

        self.session.add(&stats);
        (status, stats)
    }

    fn run_tool_followup(
        &mut self,
        call_buf: &str,
        max_new: usize,
        mut cb: Option<&mut ChatCallbacks<'_>>,
        stop: Option<&AtomicBool>,
        stats: &mut QuipTurnStats,
    ) {
        let is_stopped = || stop.is_some_and(|s| s.load(Ordering::Acquire));

        let tt0 = now_ns();
        let parsed = parse_call(call_buf);
        let (kind, arg, result) = if let Some(call) = parsed {
            let res = if let Some(cbs) = cb.as_deref_mut() {
                let fixed_now = cbs.fixed_now;
                let on_timer_ref = cbs.on_timer.as_deref_mut();
                let on_cancel_ref = cbs.on_cancel_timer.as_deref_mut();
                let mut fwd_timer;
                let mut fwd_cancel;
                let mut hooks = ToolHooks {
                    on_timer: match on_timer_ref {
                        Some(f) => {
                            fwd_timer = |secs: i64| f(secs);
                            Some(&mut fwd_timer)
                        }
                        None => None,
                    },
                    on_cancel_timer: match on_cancel_ref {
                        Some(f) => {
                            fwd_cancel = |target: Option<i64>| f(target);
                            Some(&mut fwd_cancel)
                        }
                        None => None,
                    },
                    fixed_now,
                };
                exec_call(&call, Some(&mut hooks))
            } else {
                exec_call(&call, None)
            };
            (call.kind, call.arg, res)
        } else {
            (QuipToolKind::None, String::new(), "error:tool".to_string())
        };
        stats.tool_ns += now_ns().saturating_sub(tt0);
        stats.tool_calls += 1;
        if let Some(cbs) = cb.as_deref_mut()
            && let Some(on_tool) = cbs.on_tool.as_mut()
        {
            on_tool(kind, &arg, &result);
        }

        let enc_res = bpe_encode(&self.model, &result, 120);
        let tp0 = now_ns();
        let mut res_ids = Vec::with_capacity(enc_res.len() + 2);
        res_ids.push(QUIP_TOK_RES);
        res_ids.extend_from_slice(&enc_res);
        res_ids.push(QUIP_TOK_ASST);
        for &tid in &res_ids {
            if is_stopped() {
                break;
            }
            step(&mut self.state, &self.model, tid);
        }
        stats.prefill_ns += now_ns().saturating_sub(tp0);
        stats.prompt_tokens += res_ids.len() as i32;

        let mut r_reply = Vec::with_capacity(max_new);
        let td0 = now_ns();
        while r_reply.len() < max_new && !is_stopped() {
            let tok = sample(
                &mut self.state,
                &r_reply,
                self.cfg.temperature,
                self.cfg.top_p,
                self.cfg.rep_penalty,
            );
            if tok == QUIP_TOK_END || tok == QUIP_TOK_USER {
                break;
            }
            r_reply.push(tok);
            if let Some(cbs) = cb.as_deref_mut()
                && let Some(on_tok) = cbs.on_token.as_mut()
            {
                let piece = tok_str(&self.model, tok);
                let out_s = if r_reply.len() == 1 {
                    piece.strip_prefix(' ').unwrap_or(piece.as_ref())
                } else {
                    piece.as_ref()
                };
                on_tok(out_s);
            }
            step(&mut self.state, &self.model, tok);
            stats.decode_steps += 1;
        }
        stats.decode_ns += now_ns().saturating_sub(td0);
        stats.reply_tokens += r_reply.len() as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::normalize_input;

    #[test]
    fn normalize_input_maps_unicode_and_thousands_commas() {
        assert_eq!(normalize_input("find 166 \u{00D7} 29"), "find 166 * 29");
        assert_eq!(normalize_input("find 90 \u{00F7} 5"), "find 90 / 5");
        assert_eq!(
            normalize_input("10 \u{2212} 3 \u{2013} 2 \u{2014} 1"),
            "10 - 3 - 2 - 1"
        );
        assert_eq!(
            normalize_input("what\u{2019}s \u{201C}1,234,567\u{201D} + $70,483.50?"),
            "what's \"1234567\" + $70483.50?"
        );
        assert_eq!(
            normalize_input("keep 1,2345 and 1, 2, 3 intact"),
            "keep 1,2345 and 1, 2, 3 intact"
        );
        assert_eq!(
            normalize_input("keep 1234,567 and 1234,567,890 intact"),
            "keep 1234,567 and 1234,567,890 intact"
        );
        assert_eq!(
            normalize_input("keep 1,234,5678 and 0.123,456 intact"),
            "keep 1,234,5678 and 0.123,456 intact"
        );
        assert_eq!(
            normalize_input("compute 1,234, then add 5"),
            "compute 1234, then add 5"
        );
    }
}
