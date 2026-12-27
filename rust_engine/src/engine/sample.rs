// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Token sampler with repetition penalty, greedy mode, top-32 nucleus sampling, and xorshift32 RNG.

use crate::model::{QUIP_TOK_BOS, QUIP_TOK_PAD};

use super::state::QuipState;

const TOP_K_CAP: usize = 32;
const REP_WINDOW: usize = 24;

#[inline]
fn xorshift32(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

/// Sample the next token ID from `state.logits`, matching `c_engine/quip_engine.c::quip_sample`.
#[must_use]
pub fn sample(
    state: &mut QuipState,
    history: &[usize],
    temperature: f32,
    top_p: f32,
    rep_penalty: f32,
) -> usize {
    let vocab_size = state.logits.len();
    state.sample_logits.copy_from_slice(&state.logits);
    let logits = &mut state.sample_logits;

    logits[QUIP_TOK_PAD] = -1e9;
    logits[QUIP_TOK_BOS] = -1e9;

    if rep_penalty > 1.0 && !history.is_empty() {
        state.sample_seen.fill(0);
        let start = history.len().saturating_sub(REP_WINDOW);
        for &tid in &history[start..] {
            if tid < vocab_size && state.sample_seen[tid] == 0 {
                state.sample_seen[tid] = 1;
                logits[tid] = if logits[tid] > 0.0 {
                    logits[tid] / rep_penalty
                } else {
                    logits[tid] * rep_penalty
                };
            }
        }
    }

    if temperature <= 0.0 {
        let mut best = 0usize;
        for i in 1..vocab_size {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        return best;
    }

    let inv_t = 1.0 / temperature;
    let mut top_idx = [0usize; TOP_K_CAP];
    let mut top_val = [0.0f32; TOP_K_CAP];
    let mut k = 0usize;

    for (i, &v) in logits.iter().enumerate() {
        if k < TOP_K_CAP {
            let mut j = k;
            k += 1;
            while j > 0 && top_val[j - 1] < v {
                top_val[j] = top_val[j - 1];
                top_idx[j] = top_idx[j - 1];
                j -= 1;
            }
            top_val[j] = v;
            top_idx[j] = i;
        } else if v > top_val[TOP_K_CAP - 1] {
            let mut j = TOP_K_CAP - 1;
            while j > 0 && top_val[j - 1] < v {
                top_val[j] = top_val[j - 1];
                top_idx[j] = top_idx[j - 1];
                j -= 1;
            }
            top_val[j] = v;
            top_idx[j] = i;
        }
    }

    let max_v = top_val[0];
    let mut sum = 0.0f32;
    for val in &mut top_val[..k] {
        *val = ((*val - max_v) * inv_t).exp();
        sum += *val;
    }
    let inv_s = 1.0 / sum;
    let mut cum = 0.0f32;
    let mut keep = 1usize;
    for (i, val) in top_val[..k].iter_mut().enumerate() {
        *val *= inv_s;
        cum += *val;
        keep = i + 1;
        if cum >= top_p {
            break;
        }
    }

    let r = ((xorshift32(&mut state.rng_state) & 0x00FF_FFFF) as f32 / 16_777_216.0) * cum;
    let mut acc = 0.0f32;
    for i in 0..keep {
        acc += top_val[i];
        if r <= acc {
            return top_idx[i];
        }
    }
    top_idx[keep - 1]
}
