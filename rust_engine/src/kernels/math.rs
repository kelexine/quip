// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: MXFP4 W4A8 matvec, activation quantization, RMSNorm, L2 norm, and scalar activations.

use crate::model::QuipModel;

use super::simd::dot_f32;

/// `2 * E2M1` lookup table indexed by 4-bit MXFP4 nibble.
pub const E2M1_X2: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Precomputed `2^(e - 1)` for every `e: i8` (`e as u8`), eliminating branches in hot MXFP4 loops.
const EXP2_I8_MINUS_1: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let e = (i as u8) as i8 as i32 - 1;
        lut[i] = if e < -126 {
            0.0
        } else {
            f32::from_bits(((e + 127) as u32) << 23)
        };
        i += 1;
    }
    lut
};

/// Branchless lookup for `2^(e - 1)` where `e` is a signed E8M0 block exponent.
#[must_use]
#[inline(always)]
pub fn exp2_i8_minus_1(e: i8) -> f32 {
    EXP2_I8_MINUS_1[(e as u8) as usize]
}

/// Fast power-of-two `2^e` via IEEE-754 exponent bit construction.
#[must_use]
#[inline]
pub fn fast_exp2_i(e: i32) -> f32 {
    if e < -126 {
        return 0.0;
    }
    let clamped = e.min(127);
    f32::from_bits(((clamped + 127) as u32) << 23)
}

/// Clamped sigmoid matching `c_engine/quip_engine.c`.
#[must_use]
#[inline]
pub fn fast_sigmoid(x: f32) -> f32 {
    if x < -16.0 {
        0.0
    } else if x > 16.0 {
        1.0
    } else {
        1.0 / (1.0 + (-x).exp())
    }
}

/// Clamped SiLU activation (`x * fast_sigmoid(x)`).
#[must_use]
#[inline]
pub fn fast_silu(x: f32) -> f32 {
    x * fast_sigmoid(x)
}

/// Numerically stable softplus matching PyTorch `F.softplus(x, beta=1, threshold=20)`.
#[must_use]
#[inline]
pub fn fast_softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// Per-vector symmetric INT8 activation quantization (ties-to-even matching C `nearbyintf`).
#[must_use]
pub fn quantize_act_i8(x: &[f32], xq: &mut [i8]) -> f32 {
    let n = x.len();
    debug_assert!(xq.len() >= n);
    let mut amax = 1e-8f32;
    for &v in x {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let scale = amax * (1.0 / 127.0);
    let inv_scale = 127.0 / amax;
    for (dst, &v) in xq.iter_mut().take(n).zip(x.iter()) {
        let iv = (v * inv_scale).round_ties_even() as i32;
        *dst = iv.clamp(-127, 127) as i8;
    }
    scale
}

/// MXFP4 W4A8 matrix-vector multiply: `y[rows] = W[rows, cols] @ x[cols]`.
pub fn mxfp4_matvec(
    model: &QuipModel,
    xq_buf: &mut [i8],
    y: &mut [f32],
    x: &[f32],
    blk_start: usize,
    rows: usize,
    cols: usize,
) {
    let blks_per_row = cols >> 5;
    let total_blks = rows * blks_per_row;
    let nib = &model.mxfp4_nib[blk_start * 16..(blk_start + total_blks) * 16];
    let exp = &model.mxfp4_exp[blk_start..blk_start + total_blks];
    super::simd::mxfp4_matvec_fused(nib, exp, &x[..cols], xq_buf, y, rows, blks_per_row);
}

/// Transposed MXFP4 W4A8 matrix-vector multiply: `y[cols] = W[rows, cols]^T @ x[rows]`.
pub fn mxfp4_matvec_t(
    model: &QuipModel,
    xq_buf: &mut [i8],
    y: &mut [f32],
    x: &[f32],
    blk_start: usize,
    rows: usize,
    cols: usize,
) {
    let x_scale = quantize_act_i8(&x[..rows], xq_buf);
    let blks_per_row = cols >> 5;
    y[..cols].fill(0.0);

    let mut blk_idx = blk_start;
    let total_blks = rows * blks_per_row;
    let exps = &model.mxfp4_exp[blk_start..blk_start + total_blks];
    let nibs = &model.mxfp4_nib[blk_start * 16..(blk_start + total_blks) * 16];
    for &xq_r in xq_buf.iter().take(rows) {
        let xr = f32::from(xq_r) * x_scale;
        for yc in y[..cols].as_chunks_mut::<32>().0 {
            let local_blk = blk_idx - blk_start;
            let sc = xr * exp2_i8_minus_1(exps[local_blk]);
            let nib = &nibs[local_blk * 16..(local_blk + 1) * 16];
            for (pair, &p) in yc.as_chunks_mut::<2>().0.iter_mut().zip(nib.iter()) {
                pair[0] += sc * f32::from(E2M1_X2[(p & 0x0F) as usize]);
                pair[1] += sc * f32::from(E2M1_X2[(p >> 4) as usize]);
            }
            blk_idx += 1;
        }
    }
}

/// Dense FP32 matrix-vector multiply with bias (`y = W @ x + b`).
pub fn fp32_matvec_bias(
    model: &QuipModel,
    y: &mut [f32],
    x: &[f32],
    w_off: usize,
    b_off: usize,
    rows: usize,
    cols: usize,
) {
    let w = &model.fp32_params[w_off..w_off + rows * cols];
    let b = &model.fp32_params[b_off..b_off + rows];
    let x = &x[..cols];
    for ((yr, &br), row) in y[..rows].iter_mut().zip(b.iter()).zip(w.chunks_exact(cols)) {
        *yr = br + dot_f32(row, x);
    }
}

/// RMSNorm using unpacked FP32 weights (`y[i] = x[i] * rsqrt(mean(x^2) + 1e-6) * w[i]`).
pub fn rmsnorm_fp32(model: &QuipModel, y: &mut [f32], x: &[f32], w_off: usize) {
    let n = x.len();
    let ss = dot_f32(x, x);
    let inv = 1.0 / (ss / (n as f32) + 1e-6).sqrt();
    let w = &model.fp32_params[w_off..w_off + n];
    for ((yi, &xi), &wi) in y[..n].iter_mut().zip(x.iter()).zip(w.iter()) {
        *yi = xi * inv * wi;
    }
}

/// In-place RMSNorm using unpacked FP32 weights.
pub fn rmsnorm_fp32_inplace(model: &QuipModel, x: &mut [f32], w_off: usize) {
    let n = x.len();
    let ss = dot_f32(x, x);
    let inv = 1.0 / (ss / (n as f32) + 1e-6).sqrt();
    let w = &model.fp32_params[w_off..w_off + n];
    for (xi, &wi) in x.iter_mut().zip(w.iter()) {
        *xi = *xi * inv * wi;
    }
}

/// In-place L2 normalization with `1e-12` epsilon.
pub fn l2_normalize(x: &mut [f32]) {
    let ss = dot_f32(x, x);
    let inv = 1.0 / (ss + 1e-12).sqrt();
    for xi in x.iter_mut() {
        *xi *= inv;
    }
}
