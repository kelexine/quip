// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Preallocated inference state and zero-allocation forward step for Quip-1M / CalcSeek-K3.

use crate::error::{LoadError, try_vec_filled};
use crate::kernels::{
    E2M1_X2, axpy_f32, dot_f32, exp2_i8_minus_1, fast_sigmoid, fast_silu, fast_softplus,
    fp32_matvec_bias, kda_head_step, l2_normalize, mxfp4_matvec, mxfp4_matvec_t, rmsnorm_fp32,
};
use crate::model::{QUIP_MAX_STATE_BYTES, QuipLayerLayout, QuipModel, QuipPassLayout};

const DEFAULT_RNG_SEED: u32 = 0x1234_5678;

/// Preallocated recurrent/KV caches and scratch buffers (zero heap allocations in `step()`).
#[derive(Debug, Clone)]
pub struct QuipState {
    pub pos: usize,
    pub max_seq: usize,
    pub n_loops_run: usize,
    pub last_loop_kv: bool,
    pub gqa_slots: usize,
    pub rng_state: u32,

    // Recurrent & head-major contiguous FP32 KV caches
    pub kda_s: Vec<f32>,
    pub kda_conv: Vec<f32>,
    pub gqa_k: Vec<f32>,
    pub gqa_v: Vec<f32>,

    // Output logits
    pub logits: Vec<f32>,

    // Step scratch buffers
    s0: Vec<f32>,
    s1: Vec<f32>,
    history: Vec<f32>,
    h_in: Vec<f32>,
    h_mid: Vec<f32>,
    h_norm: Vec<f32>,
    h_conv: Vec<f32>,
    h_in_emb: Vec<f32>,
    s0_prev: Vec<f32>,
    s1_prev: Vec<f32>,
    s_tilde: Vec<f32>,
    loop_beta: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    abg: Vec<f32>,
    attn_out: Vec<f32>,
    ffn_g: Vec<f32>,
    ffn_u: Vec<f32>,
    ffn_out: Vec<f32>,
    attn_scores: Vec<f32>,
    ar_scores: Vec<f32>,
    kda_pred: Vec<f32>,
    kda_delta: Vec<f32>,
    h_emb: Vec<f32>,
    pub(super) sample_logits: Vec<f32>,
    xq: Vec<i8>,
    pub(super) sample_seen: Vec<u8>,
}

impl QuipState {
    /// Allocate inference state for `model` with sequence limit `max_seq` and RNG `seed`.
    pub fn new(model: &QuipModel, max_seq: usize, seed: u32) -> Result<Self, LoadError> {
        Self::new_with_options(model, max_seq, seed, 0, false)
    }

    /// Allocate inference state with explicit loop-count override (`0` = model default) and
    /// optional Dory2.0 last-loop KV cache sharing (`last_loop_kv`).
    pub fn new_with_options(
        model: &QuipModel,
        max_seq: usize,
        seed: u32,
        n_loops_run: usize,
        last_loop_kv: bool,
    ) -> Result<Self, LoadError> {
        let h = &model.header;
        let max_seq = if max_seq == 0 || max_seq > h.max_seq_len as usize {
            h.max_seq_len as usize
        } else {
            max_seq
        };
        let n_loops_run = if n_loops_run == 0 {
            h.n_loops as usize
        } else if n_loops_run <= h.n_loops as usize
            && (model.adaptive.is_some() || n_loops_run == h.n_loops as usize)
        {
            n_loops_run
        } else {
            return Err(LoadError::InvalidHeader("n_loops"));
        };
        let gqa_slots = if last_loop_kv {
            h.n_gqa_unique as usize
        } else {
            h.n_gqa_eff as usize
        };
        let d_emb = h.d_emb as usize;
        let d_model = h.d_model as usize;
        let d_ff = h.d_ff as usize;
        let d_head = h.d_head as usize;
        let d_kv = h.d_kv as usize;
        let n_q = h.n_q_heads as usize;
        let n_eff = h.n_eff_layers as usize;
        let vocab_size = h.vocab_size as usize;

        let max_dim = d_ff.max(d_model).max(d_emb);
        let max_bytes = QUIP_MAX_STATE_BYTES as u64;
        let overflow_err = || LoadError::StateTooLarge {
            bytes: u64::MAX,
            max: max_bytes,
        };

        let kda_s_u64 = u64::from(h.n_kda_eff)
            .checked_mul(u64::from(h.n_q_heads))
            .and_then(|v| v.checked_mul(u64::from(h.d_head)))
            .and_then(|v| v.checked_mul(u64::from(h.d_head)))
            .ok_or_else(overflow_err)?;
        let kda_c_u64 = u64::from(h.n_kda_eff)
            .checked_mul(3)
            .and_then(|v| v.checked_mul(u64::from(h.d_model)))
            .ok_or_else(overflow_err)?;
        let gqa_u64 = (gqa_slots as u64)
            .checked_mul(u64::from(h.n_kv_heads))
            .and_then(|v| v.checked_mul(max_seq as u64))
            .and_then(|v| v.checked_mul(u64::from(h.d_head)))
            .ok_or_else(overflow_err)?;
        let hist_u64 = (n_eff as u64 + 1)
            .checked_mul(u64::from(h.d_model))
            .ok_or_else(overflow_err)?;

        let total_f32 = kda_s_u64
            .checked_add(kda_c_u64)
            .and_then(|v| v.checked_add(gqa_u64))
            .and_then(|v| v.checked_add(gqa_u64))
            .and_then(|v| v.checked_add(u64::from(h.vocab_size)))
            .and_then(|v| v.checked_add(hist_u64))
            .and_then(|v| v.checked_add(14 * u64::from(h.d_model)))
            .and_then(|v| v.checked_add(2 * u64::from(h.d_kv)))
            .and_then(|v| v.checked_add(3 * u64::from(h.n_q_heads)))
            .and_then(|v| v.checked_add(2 * u64::from(h.d_ff)))
            .and_then(|v| v.checked_add(max_seq as u64))
            .and_then(|v| v.checked_add(n_eff as u64 + 1))
            .and_then(|v| v.checked_add(2 * u64::from(h.d_head)))
            .and_then(|v| v.checked_add(u64::from(h.d_emb)))
            .and_then(|v| v.checked_add(u64::from(h.vocab_size)))
            .ok_or_else(overflow_err)?;
        let total_bytes = total_f32
            .checked_mul(std::mem::size_of::<f32>() as u64)
            .and_then(|v| v.checked_add(max_dim as u64))
            .and_then(|v| v.checked_add(u64::from(h.vocab_size)))
            .ok_or_else(overflow_err)?;
        if total_bytes > max_bytes || usize::try_from(total_bytes).is_err() {
            return Err(LoadError::StateTooLarge {
                bytes: total_bytes,
                max: max_bytes,
            });
        }

        let kda_s_n = kda_s_u64 as usize;
        let kda_c_n = kda_c_u64 as usize;
        let gqa_n = gqa_u64 as usize;
        let hist_n = hist_u64 as usize;

        Ok(Self {
            pos: 0,
            max_seq,
            n_loops_run,
            last_loop_kv,
            gqa_slots,
            rng_state: if seed != 0 { seed } else { DEFAULT_RNG_SEED },
            kda_s: try_vec_filled(kda_s_n, 0.0, "kda_s")?,
            kda_conv: try_vec_filled(kda_c_n, 0.0, "kda_conv")?,
            gqa_k: try_vec_filled(gqa_n, 0.0, "gqa_k")?,
            gqa_v: try_vec_filled(gqa_n, 0.0, "gqa_v")?,
            logits: try_vec_filled(vocab_size, 0.0, "logits")?,
            s0: try_vec_filled(d_model, 0.0, "s0")?,
            s1: try_vec_filled(d_model, 0.0, "s1")?,
            history: try_vec_filled(hist_n, 0.0, "history")?,
            h_in: try_vec_filled(d_model, 0.0, "h_in")?,
            h_mid: try_vec_filled(d_model, 0.0, "h_mid")?,
            h_norm: try_vec_filled(d_model, 0.0, "h_norm")?,
            h_conv: try_vec_filled(d_model, 0.0, "h_conv")?,
            h_in_emb: try_vec_filled(d_model, 0.0, "h_in_emb")?,
            s0_prev: try_vec_filled(d_model, 0.0, "s0_prev")?,
            s1_prev: try_vec_filled(d_model, 0.0, "s1_prev")?,
            s_tilde: try_vec_filled(d_model, 0.0, "s_tilde")?,
            loop_beta: try_vec_filled(d_model, 0.0, "loop_beta")?,
            q: try_vec_filled(d_model, 0.0, "q")?,
            k: try_vec_filled(d_kv, 0.0, "k")?,
            v: try_vec_filled(d_kv, 0.0, "v")?,
            abg: try_vec_filled(3 * n_q, 0.0, "abg")?,
            attn_out: try_vec_filled(d_model, 0.0, "attn_out")?,
            ffn_g: try_vec_filled(d_ff, 0.0, "ffn_g")?,
            ffn_u: try_vec_filled(d_ff, 0.0, "ffn_u")?,
            ffn_out: try_vec_filled(d_model, 0.0, "ffn_out")?,
            attn_scores: try_vec_filled(max_seq, 0.0, "attn_scores")?,
            ar_scores: try_vec_filled(n_eff + 1, 0.0, "ar_scores")?,
            kda_pred: try_vec_filled(d_head, 0.0, "kda_pred")?,
            kda_delta: try_vec_filled(d_head, 0.0, "kda_delta")?,
            h_emb: try_vec_filled(d_emb, 0.0, "h_emb")?,
            sample_logits: try_vec_filled(vocab_size, 0.0, "sample_logits")?,
            xq: try_vec_filled(max_dim, 0, "xq")?,
            sample_seen: try_vec_filled(vocab_size, 0, "sample_seen")?,
        })
    }

    /// Clear all recurrent, KV, and logit buffers and set `rng_state`.
    pub fn reset(&mut self, seed: u32) {
        self.pos = 0;
        self.rng_state = if seed != 0 { seed } else { DEFAULT_RNG_SEED };
        self.kda_s.fill(0.0);
        self.kda_conv.fill(0.0);
        self.gqa_k.fill(0.0);
        self.gqa_v.fill(0.0);
        self.logits.fill(0.0);
    }

    /// Exact byte size of persistent KV, KDA recurrent state, and output logits.
    #[must_use]
    pub fn state_bytes(&self) -> usize {
        (self.kda_s.len()
            + self.kda_conv.len()
            + self.gqa_k.len()
            + self.gqa_v.len()
            + self.logits.len())
            * std::mem::size_of::<f32>()
    }
}

fn shift_gqa_cache(st: &mut QuipState, model: &QuipModel) {
    let h = &model.header;
    let d_head = h.d_head as usize;
    let n_kv = h.n_kv_heads as usize;
    let head_stride = st.max_seq * d_head;
    let keep = (st.max_seq - 1) * d_head;

    for g in 0..st.gqa_slots {
        for kh in 0..n_kv {
            let base = (g * n_kv + kh) * head_stride;
            st.gqa_k
                .copy_within((base + d_head)..(base + d_head + keep), base);
            st.gqa_v
                .copy_within((base + d_head)..(base + d_head + keep), base);
        }
    }
}

fn run_kda_branch(
    st: &mut QuipState,
    model: &QuipModel,
    pl: &QuipPassLayout,
    ll: &QuipLayerLayout,
    kda_slot: usize,
) {
    let h = &model.header;
    let fp = &model.fp32_params;
    let d_model = h.d_model as usize;
    let d_head = h.d_head as usize;
    let d_kv = h.d_kv as usize;
    let n_q = h.n_q_heads as usize;
    let n_kv = h.n_kv_heads as usize;
    let gqa_rep = n_q / n_kv;

    let extra = ll.extra_fp16_off;
    let cw0 = &fp[extra..extra + d_model];
    let cw1 = &fp[extra + d_model..extra + 2 * d_model];
    let cw2 = &fp[extra + 2 * d_model..extra + 3 * d_model];
    let cw3 = &fp[extra + 3 * d_model..extra + 4 * d_model];
    let cb = &fp[extra + 4 * d_model..extra + 5 * d_model];
    let abg_w = extra + 5 * d_model;
    let abg_b = abg_w + 3 * n_q * d_model;

    let conv_base = kda_slot * 3 * d_model;
    let (c1, rest) = st.kda_conv[conv_base..conv_base + 3 * d_model].split_at_mut(d_model);
    let (c2, c3) = rest.split_at_mut(d_model);
    for (((((((((&w0, &w1), &w2), &w3), &b), &v0), hc), c1_i), c2_i), c3_i) in cw0
        .iter()
        .zip(cw1.iter())
        .zip(cw2.iter())
        .zip(cw3.iter())
        .zip(cb.iter())
        .zip(st.h_norm[..d_model].iter())
        .zip(st.h_conv[..d_model].iter_mut())
        .zip(c1.iter_mut())
        .zip(c2.iter_mut())
        .zip(c3.iter_mut())
    {
        let v1 = *c1_i;
        let v2 = *c2_i;
        let v3 = *c3_i;
        let acc = w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3 + b;
        *hc = fast_silu(acc);
        *c3_i = v2;
        *c2_i = v1;
        *c1_i = v0;
    }

    mxfp4_matvec(
        model, &mut st.xq, &mut st.q, &st.h_conv, ll.wq_blk, d_model, d_model,
    );
    mxfp4_matvec(
        model, &mut st.xq, &mut st.k, &st.h_conv, ll.wk_blk, d_kv, d_model,
    );
    mxfp4_matvec(
        model, &mut st.xq, &mut st.v, &st.h_norm, ll.wv_blk, d_kv, d_model,
    );
    fp32_matvec_bias(
        model,
        &mut st.abg,
        &st.h_norm,
        abg_w,
        abg_b,
        3 * n_q,
        d_model,
    );

    for qh in 0..n_q {
        let qh_slice = &mut st.q[qh * d_head..(qh + 1) * d_head];
        rmsnorm_inplace_l2(model, qh_slice, pl.q_norm_off);
    }
    for kh in 0..n_kv {
        let kh_slice = &mut st.k[kh * d_head..(kh + 1) * d_head];
        rmsnorm_inplace_l2(model, kh_slice, pl.k_norm_off);
    }

    let s_layer_base = kda_slot * n_q * d_head * d_head;
    for qh in 0..n_q {
        let kh = qh / gqa_rep;
        let qp = &st.q[qh * d_head..(qh + 1) * d_head];
        let kp = &st.k[kh * d_head..(kh + 1) * d_head];
        let vp = &st.v[kh * d_head..(kh + 1) * d_head];
        let alpha = fast_sigmoid(st.abg[qh * 3]);
        let beta = fast_sigmoid(st.abg[qh * 3 + 1]);
        let gate = fast_sigmoid(st.abg[qh * 3 + 2]);
        let s_base = s_layer_base + qh * d_head * d_head;
        let s_mat = &mut st.kda_s[s_base..s_base + d_head * d_head];
        let out_h = &mut st.h_mid[qh * d_head..(qh + 1) * d_head];
        kda_head_step(
            s_mat,
            &mut st.kda_pred,
            &mut st.kda_delta,
            out_h,
            qp,
            kp,
            vp,
            alpha,
            beta,
            gate,
        );
    }
    mxfp4_matvec(
        model,
        &mut st.xq,
        &mut st.attn_out,
        &st.h_mid,
        ll.wo_blk,
        d_model,
        d_model,
    );
}

fn run_gqa_branch(
    st: &mut QuipState,
    model: &QuipModel,
    pl: &QuipPassLayout,
    ll: &QuipLayerLayout,
    gqa_slot: usize,
    kv_pos: usize,
    inv_sqrt_head: f32,
) {
    let h = &model.header;
    let d_model = h.d_model as usize;
    let d_head = h.d_head as usize;
    let d_kv = h.d_kv as usize;
    let n_q = h.n_q_heads as usize;
    let n_kv = h.n_kv_heads as usize;
    let gqa_rep = n_q / n_kv;

    let gw_off = ll.extra_fp16_off;
    let gb_off = gw_off + n_q * d_model;

    mxfp4_matvec(
        model, &mut st.xq, &mut st.q, &st.h_norm, ll.wq_blk, d_model, d_model,
    );
    mxfp4_matvec(
        model, &mut st.xq, &mut st.k, &st.h_norm, ll.wk_blk, d_kv, d_model,
    );
    mxfp4_matvec(
        model, &mut st.xq, &mut st.v, &st.h_norm, ll.wv_blk, d_kv, d_model,
    );
    fp32_matvec_bias(model, &mut st.abg, &st.h_norm, gw_off, gb_off, n_q, d_model);

    for qh in 0..n_q {
        let qp = &mut st.q[qh * d_head..(qh + 1) * d_head];
        crate::kernels::rmsnorm_fp32_inplace(model, qp, pl.q_norm_off);
    }
    let head_stride = st.max_seq * d_head;
    for kh in 0..n_kv {
        let kp = &mut st.k[kh * d_head..(kh + 1) * d_head];
        crate::kernels::rmsnorm_fp32_inplace(model, kp, pl.k_norm_off);
        let off = (gqa_slot * n_kv + kh) * head_stride + kv_pos * d_head;
        st.gqa_k[off..off + d_head].copy_from_slice(kp);
        st.gqa_v[off..off + d_head].copy_from_slice(&st.v[kh * d_head..(kh + 1) * d_head]);
    }

    let seq_n = kv_pos + 1;
    for qh in 0..n_q {
        let kh = qh / gqa_rep;
        let qp = &st.q[qh * d_head..(qh + 1) * d_head];
        let hbase = (gqa_slot * n_kv + kh) * head_stride;

        let mut max_a = -1e30f32;
        let scores = &mut st.attn_scores[..seq_n];
        let k_head = &st.gqa_k[hbase..hbase + seq_n * d_head];
        for (sc_dst, k_t) in scores.iter_mut().zip(k_head.chunks_exact(d_head)) {
            let sc = dot_f32(qp, k_t) * inv_sqrt_head;
            *sc_dst = sc;
            if sc > max_a {
                max_a = sc;
            }
        }
        let mut sum_a = 0.0f32;
        for score in scores.iter_mut() {
            let e = (*score - max_a).exp();
            *score = e;
            sum_a += e;
        }
        let gate_inv_sa = fast_sigmoid(st.abg[qh]) / sum_a;
        let out_h = &mut st.h_mid[qh * d_head..(qh + 1) * d_head];
        out_h.fill(0.0);
        let v_head = &st.gqa_v[hbase..hbase + seq_n * d_head];
        for (&score, v_t) in scores.iter().zip(v_head.chunks_exact(d_head)) {
            axpy_f32(out_h, v_t, score * gate_inv_sa);
        }
    }
    mxfp4_matvec(
        model,
        &mut st.xq,
        &mut st.attn_out,
        &st.h_mid,
        ll.wo_blk,
        d_model,
        d_model,
    );
}

#[inline]
fn rmsnorm_inplace_l2(model: &QuipModel, x: &mut [f32], w_off: usize) {
    crate::kernels::rmsnorm_fp32_inplace(model, x, w_off);
    l2_normalize(x);
}

/// Advance the model by one input token and populate `st.logits`.
pub fn step(st: &mut QuipState, model: &QuipModel, tok_id: usize) {
    let h = &model.header;
    let fp = &model.fp32_params;
    let d_emb = h.d_emb as usize;
    let d_model = h.d_model as usize;
    let d_ff = h.d_ff as usize;
    let inv_sqrt_d = 1.0 / (d_model as f32).sqrt();
    let inv_sqrt_head = 1.0 / (h.d_head as f32).sqrt();

    let tok_id = if tok_id < h.vocab_size as usize {
        tok_id
    } else {
        0
    };

    // 1. Tied factorized embedding
    let emb_blks_per_row = d_emb >> 5;
    let row_blk = model.emb_blk + tok_id * emb_blks_per_row;
    for b in 0..emb_blks_per_row {
        let sc = exp2_i8_minus_1(model.mxfp4_exp[row_blk + b]);
        let dst = &mut st.h_emb[b * 32..(b + 1) * 32];
        let nib = &model.mxfp4_nib[(row_blk + b) * 16..(row_blk + b + 1) * 16];
        for (i, &p) in nib.iter().enumerate() {
            dst[2 * i] = f32::from(E2M1_X2[(p & 0x0F) as usize]) * sc;
            dst[2 * i + 1] = f32::from(E2M1_X2[(p >> 4) as usize]) * sc;
        }
    }
    mxfp4_matvec(
        model,
        &mut st.xq,
        &mut st.s0,
        &st.h_emb,
        model.emb_proj_blk,
        d_model,
        d_emb,
    );
    if model.adaptive.is_some() {
        st.h_in_emb.copy_from_slice(&st.s0);
    }
    st.s1.copy_from_slice(&st.s0);
    st.history[..d_model].copy_from_slice(&st.s0);

    let kv_pos = if st.pos >= st.max_seq {
        shift_gqa_cache(st, model);
        st.pos = st.max_seq - 1;
        st.pos
    } else {
        st.pos
    };

    let n_unique = h.n_unique_layers as usize;
    let n_loops_run = st.n_loops_run;

    // 2. Looped passes
    for loop_idx in 0..n_loops_run {
        if let Some(adp_loop) = model.adaptive {
            st.s0_prev.copy_from_slice(&st.s0);
            st.s1_prev.copy_from_slice(&st.s1);
            for (((dst, &a), &b), &emb_i) in st.s_tilde[..d_model]
                .iter_mut()
                .zip(&st.s0_prev[..d_model])
                .zip(&st.s1_prev[..d_model])
                .zip(&st.h_in_emb[..d_model])
            {
                *dst = 0.5 * (a + b) + emb_i;
            }
            if loop_idx == 0 {
                for ((((s0_i, s1_i), &p0), &p1), &emb_i) in st.s0[..d_model]
                    .iter_mut()
                    .zip(&mut st.s1[..d_model])
                    .zip(&st.s0_prev[..d_model])
                    .zip(&st.s1_prev[..d_model])
                    .zip(&st.h_in_emb[..d_model])
                {
                    *s0_i = p0 + emb_i;
                    *s1_i = p1 + emb_i;
                }
            } else {
                let es = ((n_loops_run - 1) * (n_loops_run - 2) / 2) + (loop_idx - 1);
                let ss = dot_f32(&st.s_tilde[..d_model], &st.s_tilde[..d_model]);
                let inv = 1.0 / (ss / (d_model as f32) + 1e-6).sqrt();
                let escale = &fp[adp_loop.entry_scale_off + es * d_model
                    ..adp_loop.entry_scale_off + (es + 1) * d_model];
                let eshift = &fp[adp_loop.entry_shift_off + es * d_model
                    ..adp_loop.entry_shift_off + (es + 1) * d_model];
                let ehin = &fp[adp_loop.entry_hin_off + es * d_model
                    ..adp_loop.entry_hin_off + (es + 1) * d_model];
                for ((((s0_i, s1_i), &st_i), &emb_i), ((&sc, &sh), &hi)) in st.s0[..d_model]
                    .iter_mut()
                    .zip(&mut st.s1[..d_model])
                    .zip(&st.s_tilde[..d_model])
                    .zip(&st.h_in_emb[..d_model])
                    .zip(escale.iter().zip(eshift.iter()).zip(ehin.iter()))
                {
                    let z = (1.0 + sc) * (st_i * inv) + sh + hi * emb_i;
                    *s0_i = z;
                    *s1_i = z;
                }
            }
        }

        for li in 0..n_unique {
            let p = loop_idx * n_unique + li;
            let hist_len = p + 1;
            let pl = &model.passes[p];
            let ll = &model.layers[li];

            // mHC doubly-stochastic stream mixing
            let mp = fast_sigmoid(fp[pl.mhc_p_off]);
            let qmp = 1.0 - mp;
            let w0 = fp[pl.mhc_in_off];
            let w1 = fp[pl.mhc_in_off + 1];
            let wm = w0.max(w1);
            let e0 = (w0 - wm).exp();
            let e1 = (w1 - wm).exp();
            let inv_e = 1.0 / (e0 + e1);
            let wi0 = e0 * inv_e;
            let wi1 = e1 * inv_e;

            for ((s0_i, s1_i), h_in_i) in st.s0[..d_model]
                .iter_mut()
                .zip(&mut st.s1[..d_model])
                .zip(&mut st.h_in[..d_model])
            {
                let a = *s0_i;
                let b = *s1_i;
                let ns0 = mp * a + qmp * b;
                let ns1 = qmp * a + mp * b;
                *s0_i = ns0;
                *s1_i = ns1;
                *h_in_i = 0.5 * (wi0 * ns0 + wi1 * ns1);
            }

            // AttnRes depth history attention
            let arq = &fp[pl.attn_res_q_off..pl.attn_res_q_off + d_model];
            let mut max_s = -1e30f32;
            let ar_scores = &mut st.ar_scores[..hist_len];
            let hist_slice = &st.history[..hist_len * d_model];
            for (sc_dst, hk) in ar_scores.iter_mut().zip(hist_slice.chunks_exact(d_model)) {
                let s = dot_f32(hk, arq) * inv_sqrt_d;
                *sc_dst = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f32;
            for sc in ar_scores.iter_mut() {
                *sc = (*sc - max_s).exp();
                sum_e += *sc;
            }
            let half_inv_se = 0.5 / sum_e;
            let h_in_slice = &mut st.h_in[..d_model];
            for (&sc, hk) in ar_scores.iter().zip(hist_slice.chunks_exact(d_model)) {
                axpy_f32(h_in_slice, hk, sc * half_inv_se);
            }
            if let Some(lb_off) = pl.loop_bias_off {
                let lb = &fp[lb_off..lb_off + d_model];
                for (dst, &b) in st.h_in[..d_model].iter_mut().zip(lb.iter()) {
                    *dst += b;
                }
            }

            rmsnorm_fp32(
                model,
                &mut st.h_norm[..d_model],
                &st.h_in[..d_model],
                pl.norm1_off,
            );

            if let Some(kda_slot) = pl.kda_slot {
                run_kda_branch(st, model, pl, ll, kda_slot);
            } else if let Some(gqa_slot) = if st.last_loop_kv {
                ll.gqa_unique_slot
            } else {
                pl.gqa_slot
            } {
                run_gqa_branch(st, model, pl, ll, gqa_slot, kv_pos, inv_sqrt_head);
            }

            for ((dst, &hin), &aout) in st.h_mid[..d_model]
                .iter_mut()
                .zip(&st.h_in[..d_model])
                .zip(&st.attn_out[..d_model])
            {
                *dst = hin + aout;
            }
            rmsnorm_fp32(
                model,
                &mut st.h_norm[..d_model],
                &st.h_mid[..d_model],
                pl.norm2_off,
            );
            mxfp4_matvec(
                model,
                &mut st.xq,
                &mut st.ffn_g,
                &st.h_norm,
                ll.wg_blk,
                d_ff,
                d_model,
            );
            mxfp4_matvec(
                model,
                &mut st.xq,
                &mut st.ffn_u,
                &st.h_norm,
                ll.wu_blk,
                d_ff,
                d_model,
            );
            for (g_ref, &u_raw) in st.ffn_g[..d_ff].iter_mut().zip(&st.ffn_u[..d_ff]) {
                let g = g_ref.clamp(-6.0, 6.0);
                let u = u_raw.clamp(-6.0, 6.0);
                // g is already clamped to [-6, 6], so sigmoid cannot saturate past +/-16.
                *g_ref = (g * (1.0 / (1.0 + (-g).exp()))) * u;
            }
            mxfp4_matvec(
                model,
                &mut st.xq,
                &mut st.ffn_out,
                &st.ffn_g,
                ll.wd_blk,
                d_model,
                d_ff,
            );

            let wo0 = fast_sigmoid(fp[pl.mhc_out_off]) * 2.0;
            let wo1 = fast_sigmoid(fp[pl.mhc_out_off + 1]) * 2.0;
            let hdst = &mut st.history[hist_len * d_model..(hist_len + 1) * d_model];
            for ((((s0_i, s1_i), hdst_i), &aout), &fout) in st.s0[..d_model]
                .iter_mut()
                .zip(&mut st.s1[..d_model])
                .zip(hdst.iter_mut())
                .zip(&st.attn_out[..d_model])
                .zip(&st.ffn_out[..d_model])
            {
                let delta_v = aout + fout;
                let ns0 = *s0_i + wo0 * delta_v;
                let ns1 = *s1_i + wo1 * delta_v;
                *s0_i = ns0;
                *s1_i = ns1;
                *hdst_i = 0.5 * (ns0 + ns1);
            }
        }

        if let Some(adp_loop) = model.adaptive {
            fp32_matvec_bias(
                model,
                &mut st.loop_beta,
                &st.s_tilde,
                adp_loop.gate_w_off,
                adp_loop.gate_b_off,
                d_model,
                d_model,
            );
            let slot = (n_loops_run * (n_loops_run - 1) / 2) + loop_idx;
            let pi = if loop_idx == 0 { 1.0f32 } else { 0.0f32 };
            let gamma = &fp[adp_loop.gamma_off..adp_loop.gamma_off + d_model];
            let egate = &fp[adp_loop.exit_gate_off + slot * d_model
                ..adp_loop.exit_gate_off + (slot + 1) * d_model];
            let last_h_idx = (loop_idx + 1) * n_unique;
            let hlast = &mut st.history[last_h_idx * d_model..(last_h_idx + 1) * d_model];
            for ((((s0_i, s1_i), h_i), (&p0, &p1)), (&bl, (&gm, &eg))) in st.s0[..d_model]
                .iter_mut()
                .zip(&mut st.s1[..d_model])
                .zip(hlast.iter_mut())
                .zip(st.s0_prev[..d_model].iter().zip(&st.s1_prev[..d_model]))
                .zip(
                    st.loop_beta[..d_model]
                        .iter()
                        .zip(gamma.iter().zip(egate.iter())),
                )
            {
                let beta_i = fast_sigmoid(bl) * fast_softplus(gm);
                let step_i = (pi + eg) * beta_i;
                let ns0 = p0 + step_i * (*s0_i - p0);
                let ns1 = p1 + step_i * (*s1_i - p1);
                *s0_i = ns0;
                *s1_i = ns1;
                *h_i = 0.5 * (ns0 + ns1);
            }
        }
    }

    for ((dst, &s0_i), &s1_i) in st.h_in[..d_model]
        .iter_mut()
        .zip(&st.s0[..d_model])
        .zip(&st.s1[..d_model])
    {
        *dst = 0.5 * (s0_i + s1_i);
    }
    rmsnorm_fp32(
        model,
        &mut st.h_norm[..d_model],
        &st.h_in[..d_model],
        model.final_norm_off,
    );
    if let Some(adp_loop) = model.adaptive {
        let fscale = &fp[adp_loop.final_scale_off + (n_loops_run - 1) * d_model
            ..adp_loop.final_scale_off + n_loops_run * d_model];
        let fshift = &fp[adp_loop.final_shift_off + (n_loops_run - 1) * d_model
            ..adp_loop.final_shift_off + n_loops_run * d_model];
        for ((dst, &sc), &sh) in st.h_norm[..d_model]
            .iter_mut()
            .zip(fscale.iter())
            .zip(fshift.iter())
        {
            *dst = (1.0 + sc) * *dst + sh;
        }
    }
    mxfp4_matvec_t(
        model,
        &mut st.xq,
        &mut st.h_emb,
        &st.h_norm,
        model.emb_proj_blk,
        d_model,
        d_emb,
    );
    mxfp4_matvec(
        model,
        &mut st.xq,
        &mut st.logits,
        &st.h_emb,
        model.emb_blk,
        h.vocab_size as usize,
        d_emb,
    );
    st.pos += 1;
}
