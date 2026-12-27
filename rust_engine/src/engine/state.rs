// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Preallocated inference state and zero-allocation forward step for Quip-1M / CalcSeek-K3.

use crate::kernels::{
    E2M1_X2, axpy_f32, dot_f32, exp2_i8_minus_1, fast_sigmoid, fast_silu, fp32_matvec_bias,
    kda_head_step, l2_normalize, mxfp4_matvec, mxfp4_matvec_t, rmsnorm_fp32,
};
use crate::model::{QuipLayerLayout, QuipModel, QuipPassLayout};

const DEFAULT_RNG_SEED: u32 = 0x1234_5678;

/// Preallocated recurrent/KV caches and scratch buffers (zero heap allocations in `step()`).
#[derive(Debug, Clone)]
pub struct QuipState {
    pub pos: usize,
    pub max_seq: usize,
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
    #[must_use]
    pub fn new(model: &QuipModel, max_seq: usize, seed: u32) -> Self {
        let h = &model.header;
        let max_seq = if max_seq == 0 || max_seq > h.max_seq_len as usize {
            h.max_seq_len as usize
        } else {
            max_seq
        };
        let d_emb = h.d_emb as usize;
        let d_model = h.d_model as usize;
        let d_ff = h.d_ff as usize;
        let d_head = h.d_head as usize;
        let d_kv = h.d_kv as usize;
        let n_q = h.n_q_heads as usize;
        let n_kv = h.n_kv_heads as usize;
        let n_eff = h.n_eff_layers as usize;
        let vocab_size = h.vocab_size as usize;

        let max_dim = d_ff.max(d_model).max(d_emb);
        let kda_s_n = (h.n_kda_eff as usize) * n_q * d_head * d_head;
        let kda_c_n = (h.n_kda_eff as usize) * 3 * d_model;
        let gqa_n = (h.n_gqa_eff as usize) * n_kv * max_seq * d_head;

        Self {
            pos: 0,
            max_seq,
            rng_state: if seed != 0 { seed } else { DEFAULT_RNG_SEED },
            kda_s: vec![0.0; kda_s_n],
            kda_conv: vec![0.0; kda_c_n],
            gqa_k: vec![0.0; gqa_n],
            gqa_v: vec![0.0; gqa_n],
            logits: vec![0.0; vocab_size],
            s0: vec![0.0; d_model],
            s1: vec![0.0; d_model],
            history: vec![0.0; (n_eff + 1) * d_model],
            h_in: vec![0.0; d_model],
            h_mid: vec![0.0; d_model],
            h_norm: vec![0.0; d_model],
            h_conv: vec![0.0; d_model],
            q: vec![0.0; d_model],
            k: vec![0.0; d_kv],
            v: vec![0.0; d_kv],
            abg: vec![0.0; 3 * n_q],
            attn_out: vec![0.0; d_model],
            ffn_g: vec![0.0; d_ff],
            ffn_u: vec![0.0; d_ff],
            ffn_out: vec![0.0; d_model],
            attn_scores: vec![0.0; max_seq],
            ar_scores: vec![0.0; n_eff + 1],
            kda_pred: vec![0.0; d_head],
            kda_delta: vec![0.0; d_head],
            h_emb: vec![0.0; d_emb],
            sample_logits: vec![0.0; vocab_size],
            xq: vec![0; max_dim],
            sample_seen: vec![0; vocab_size],
        }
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

    for g in 0..(h.n_gqa_eff as usize) {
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
    for i in 0..d_model {
        let v0 = st.h_norm[i];
        let c1 = st.kda_conv[conv_base + i];
        let c2 = st.kda_conv[conv_base + d_model + i];
        let c3 = st.kda_conv[conv_base + 2 * d_model + i];
        let acc = cw0[i] * v0 + cw1[i] * c1 + cw2[i] * c2 + cw3[i] * c3 + cb[i];
        st.h_conv[i] = fast_silu(acc);
        st.kda_conv[conv_base + 2 * d_model + i] = c2;
        st.kda_conv[conv_base + d_model + i] = c1;
        st.kda_conv[conv_base + i] = v0;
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
        for t in 0..seq_n {
            let k_t = &st.gqa_k[hbase + t * d_head..hbase + (t + 1) * d_head];
            let sc = dot_f32(qp, k_t) * inv_sqrt_head;
            st.attn_scores[t] = sc;
            if sc > max_a {
                max_a = sc;
            }
        }
        let mut sum_a = 0.0f32;
        for score in &mut st.attn_scores[..seq_n] {
            let e = (*score - max_a).exp();
            *score = e;
            sum_a += e;
        }
        let gate_inv_sa = fast_sigmoid(st.abg[qh]) / sum_a;
        let out_h = &mut st.h_mid[qh * d_head..(qh + 1) * d_head];
        out_h.fill(0.0);
        for t in 0..seq_n {
            let v_t = &st.gqa_v[hbase + t * d_head..hbase + (t + 1) * d_head];
            axpy_f32(out_h, v_t, st.attn_scores[t] * gate_inv_sa);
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
    st.s1.copy_from_slice(&st.s0);
    st.history[..d_model].copy_from_slice(&st.s0);

    let kv_pos = if st.pos >= st.max_seq {
        shift_gqa_cache(st, model);
        st.pos = st.max_seq - 1;
        st.pos
    } else {
        st.pos
    };

    // 2. Looped passes
    for p in 0..(h.n_eff_layers as usize) {
        let hist_len = p + 1;
        let pl = &model.passes[p];
        let ll = &model.layers[p % (h.n_unique_layers as usize)];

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

        for i in 0..d_model {
            let ns0 = mp * st.s0[i] + qmp * st.s1[i];
            let ns1 = qmp * st.s0[i] + mp * st.s1[i];
            st.s0[i] = ns0;
            st.s1[i] = ns1;
            st.h_in[i] = 0.5 * (wi0 * ns0 + wi1 * ns1);
        }

        // AttnRes depth history attention
        let arq = &fp[pl.attn_res_q_off..pl.attn_res_q_off + d_model];
        let mut max_s = -1e30f32;
        for k in 0..hist_len {
            let hk = &st.history[k * d_model..(k + 1) * d_model];
            let s = dot_f32(hk, arq) * inv_sqrt_d;
            st.ar_scores[k] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_e = 0.0f32;
        for sc in &mut st.ar_scores[..hist_len] {
            *sc = (*sc - max_s).exp();
            sum_e += *sc;
        }
        let half_inv_se = 0.5 / sum_e;
        for k in 0..hist_len {
            let hk = &st.history[k * d_model..(k + 1) * d_model];
            axpy_f32(&mut st.h_in, hk, st.ar_scores[k] * half_inv_se);
        }
        if let Some(lb_off) = pl.loop_bias_off {
            let lb = &fp[lb_off..lb_off + d_model];
            for (dst, &b) in st.h_in.iter_mut().zip(lb.iter()) {
                *dst += b;
            }
        }

        rmsnorm_fp32(model, &mut st.h_norm, &st.h_in, pl.norm1_off);

        if let Some(kda_slot) = pl.kda_slot {
            run_kda_branch(st, model, pl, ll, kda_slot);
        } else if let Some(gqa_slot) = pl.gqa_slot {
            run_gqa_branch(st, model, pl, ll, gqa_slot, kv_pos, inv_sqrt_head);
        }

        for i in 0..d_model {
            st.h_mid[i] = st.h_in[i] + st.attn_out[i];
        }
        rmsnorm_fp32(model, &mut st.h_norm, &st.h_mid, pl.norm2_off);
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
        for i in 0..d_ff {
            let g = st.ffn_g[i].clamp(-6.0, 6.0);
            let u = st.ffn_u[i].clamp(-6.0, 6.0);
            st.ffn_g[i] = fast_silu(g) * u;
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
        let hdst_off = hist_len * d_model;
        for i in 0..d_model {
            let delta_v = st.attn_out[i] + st.ffn_out[i];
            st.s0[i] += wo0 * delta_v;
            st.s1[i] += wo1 * delta_v;
            st.history[hdst_off + i] = 0.5 * (st.s0[i] + st.s1[i]);
        }
    }

    for i in 0..d_model {
        st.h_in[i] = 0.5 * (st.s0[i] + st.s1[i]);
    }
    rmsnorm_fp32(model, &mut st.h_norm, &st.h_in, model.final_norm_off);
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
