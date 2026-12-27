// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: AArch64 NEON SIMD kernels for mobile/Android (Phonon Pocket) and ARM64 hosts.

use std::arch::aarch64::*;

use super::math::{E2M1_X2, exp2_i8_minus_1};

#[target_feature(enable = "neon")]
#[inline]
pub unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
        }
        i += 8;
    }
    while i + 4 <= n {
        unsafe {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
        }
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    while i < n {
        sum += unsafe { *ap.add(i) * *bp.add(i) };
        i += 1;
    }
    sum
}

#[target_feature(enable = "neon")]
#[inline]
pub unsafe fn axpy_f32_neon(y: &mut [f32], x: &[f32], a: f32) {
    let n = y.len().min(x.len());
    let yp = y.as_mut_ptr();
    let xp = x.as_ptr();
    let va = vdupq_n_f32(a);
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            vst1q_f32(
                yp.add(i),
                vfmaq_f32(vld1q_f32(yp.add(i)), va, vld1q_f32(xp.add(i))),
            );
            vst1q_f32(
                yp.add(i + 4),
                vfmaq_f32(vld1q_f32(yp.add(i + 4)), va, vld1q_f32(xp.add(i + 4))),
            );
        }
        i += 8;
    }
    while i + 4 <= n {
        unsafe {
            vst1q_f32(
                yp.add(i),
                vfmaq_f32(vld1q_f32(yp.add(i)), va, vld1q_f32(xp.add(i))),
            );
        }
        i += 4;
    }
    while i < n {
        unsafe {
            *yp.add(i) += a * *xp.add(i);
        }
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
#[inline]
pub unsafe fn kda_head_step_neon(
    s_mat: &mut [f32],
    pred: &mut [f32],
    delta: &mut [f32],
    out_h: &mut [f32],
    qp: &[f32],
    kp: &[f32],
    vp: &[f32],
    alpha: f32,
    beta: f32,
    gate: f32,
) {
    let d = qp.len();
    pred[..d].fill(0.0);
    let va = vdupq_n_f32(alpha);
    let sp_base = s_mat.as_mut_ptr();
    let pp = pred.as_mut_ptr();
    let dp = delta.as_mut_ptr();
    let op = out_h.as_mut_ptr();

    for (r, &kr) in kp[..d].iter().enumerate() {
        let sp = unsafe { sp_base.add(r * d) };
        let vk = vdupq_n_f32(kr);
        let mut j = 0usize;
        while j + 4 <= d {
            unsafe {
                let sv = vmulq_f32(vld1q_f32(sp.add(j)), va);
                vst1q_f32(sp.add(j), sv);
                vst1q_f32(pp.add(j), vfmaq_f32(vld1q_f32(pp.add(j)), vk, sv));
            }
            j += 4;
        }
        while j < d {
            unsafe {
                let sv = *sp.add(j) * alpha;
                *sp.add(j) = sv;
                *pp.add(j) += kr * sv;
            }
            j += 1;
        }
    }

    for j in 0..d {
        unsafe {
            *dp.add(j) = beta * (*vp.get_unchecked(j) - *pp.add(j));
        }
    }

    out_h[..d].fill(0.0);
    for r in 0..d {
        let kr = unsafe { *kp.get_unchecked(r) };
        let qr = unsafe { *qp.get_unchecked(r) };
        let sp = unsafe { sp_base.add(r * d) };
        let vk = vdupq_n_f32(kr);
        let vq = vdupq_n_f32(qr);
        let mut j = 0usize;
        while j + 4 <= d {
            unsafe {
                let sv = vfmaq_f32(vld1q_f32(sp.add(j)), vk, vld1q_f32(dp.add(j)));
                vst1q_f32(sp.add(j), sv);
                vst1q_f32(op.add(j), vfmaq_f32(vld1q_f32(op.add(j)), vq, sv));
            }
            j += 4;
        }
        while j < d {
            unsafe {
                let sv = *sp.add(j) + kr * *dp.add(j);
                *sp.add(j) = sv;
                *op.add(j) += qr * sv;
            }
            j += 1;
        }
    }

    for j in 0..d {
        unsafe {
            *op.add(j) *= gate;
        }
    }
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn quant4_neon(
    ptr: *const f32,
    inv_scale: float32x4_t,
    lo_clamp: int32x4_t,
    hi_clamp: int32x4_t,
) -> int16x4_t {
    unsafe {
        let r = vrndnq_f32(vmulq_f32(vld1q_f32(ptr), inv_scale));
        let iv = vminq_s32(vmaxq_s32(vcvtq_s32_f32(r), lo_clamp), hi_clamp);
        vqmovn_s32(iv)
    }
}

/// Quantize `blks_per_row * 32` floats into `[even_16 | odd_16]` de-interleaved `i8` blocks so
/// `mxfp4_matvec_neon` consumes lo/hi nibbles directly without per-block `vzipq_u8`.
#[target_feature(enable = "neon")]
#[inline]
unsafe fn quantize_act_i8_deinterleaved_neon(
    x: &[f32],
    xq: &mut [i8],
    blks_per_row: usize,
) -> f32 {
    let xp = x.as_ptr();
    let xqp = xq.as_mut_ptr();
    let mut vmax0 = vdupq_n_f32(1e-8);
    let mut vmax1 = vmax0;
    let mut vmax2 = vmax0;
    let mut vmax3 = vmax0;

    for b in 0..blks_per_row {
        let base = b << 5;
        unsafe {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xp.add(base))));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xp.add(base + 4))));
            vmax2 = vmaxq_f32(vmax2, vabsq_f32(vld1q_f32(xp.add(base + 8))));
            vmax3 = vmaxq_f32(vmax3, vabsq_f32(vld1q_f32(xp.add(base + 12))));
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xp.add(base + 16))));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xp.add(base + 20))));
            vmax2 = vmaxq_f32(vmax2, vabsq_f32(vld1q_f32(xp.add(base + 24))));
            vmax3 = vmaxq_f32(vmax3, vabsq_f32(vld1q_f32(xp.add(base + 28))));
        }
    }
    let amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmax0, vmax1), vmaxq_f32(vmax2, vmax3)));
    let scale = amax * (1.0 / 127.0);
    let inv_scale = vdupq_n_f32(127.0 / amax);
    let lo_clamp = vdupq_n_s32(-127);
    let hi_clamp = vdupq_n_s32(127);

    for b in 0..blks_per_row {
        let base = b << 5;
        unsafe {
            let s01 = vcombine_s16(
                quant4_neon(xp.add(base), inv_scale, lo_clamp, hi_clamp),
                quant4_neon(xp.add(base + 4), inv_scale, lo_clamp, hi_clamp),
            );
            let s23 = vcombine_s16(
                quant4_neon(xp.add(base + 8), inv_scale, lo_clamp, hi_clamp),
                quant4_neon(xp.add(base + 12), inv_scale, lo_clamp, hi_clamp),
            );
            let s45 = vcombine_s16(
                quant4_neon(xp.add(base + 16), inv_scale, lo_clamp, hi_clamp),
                quant4_neon(xp.add(base + 20), inv_scale, lo_clamp, hi_clamp),
            );
            let s67 = vcombine_s16(
                quant4_neon(xp.add(base + 24), inv_scale, lo_clamp, hi_clamp),
                quant4_neon(xp.add(base + 28), inv_scale, lo_clamp, hi_clamp),
            );

            let b0 = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
            let b1 = vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67));
            let even = vuzp1q_s8(b0, b1);
            let odd = vuzp2q_s8(b0, b1);
            vst1q_s8(xqp.add(base), even);
            vst1q_s8(xqp.add(base + 16), odd);
        }
    }
    scale
}

#[target_feature(enable = "neon")]
#[inline]
unsafe fn dot32_deint_neon(
    nib_ptr: *const u8,
    x_even: int8x16_t,
    x_odd: int8x16_t,
    mask: uint8x16_t,
    lut: int8x16_t,
) -> i32 {
    unsafe {
        let packed = vld1q_u8(nib_ptr);
        let w_even = vqtbl1q_s8(lut, vandq_u8(packed, mask));
        let w_odd = vqtbl1q_s8(lut, vshrq_n_u8(packed, 4));

        let p0 = vmull_s8(vget_low_s8(w_even), vget_low_s8(x_even));
        let p1 = vmull_s8(vget_high_s8(w_even), vget_high_s8(x_even));
        let p2 = vmull_s8(vget_low_s8(w_odd), vget_low_s8(x_odd));
        let p3 = vmull_s8(vget_high_s8(w_odd), vget_high_s8(x_odd));

        let mut acc32 = vpaddlq_s16(p0);
        acc32 = vpadalq_s16(acc32, p1);
        acc32 = vpadalq_s16(acc32, p2);
        acc32 = vpadalq_s16(acc32, p3);
        vaddvq_s32(acc32)
    }
}

/// 4-row tiled MXFP4 W4A8 NEON matvec reusing de-interleaved `xq` loads across 4 rows.
#[target_feature(enable = "neon")]
#[inline]
pub unsafe fn mxfp4_matvec_neon(
    nib: &[u8],
    exp: &[i8],
    x: &[f32],
    xq: &mut [i8],
    y: &mut [f32],
    rows: usize,
    blks_per_row: usize,
) {
    let x_scale = unsafe { quantize_act_i8_deinterleaved_neon(x, xq, blks_per_row) };
    let mask = vdupq_n_u8(0x0F);
    let lut = unsafe { vld1q_s8(E2M1_X2.as_ptr()) };

    let nib_base = nib.as_ptr();
    let exp_base = exp.as_ptr();
    let xq_ptr = xq.as_ptr();
    let y_ptr = y.as_mut_ptr();
    let row_nib_stride = blks_per_row * 16;

    let mut r = 0usize;
    while r + 4 <= rows {
        let n0 = unsafe { nib_base.add(r * row_nib_stride) };
        let n1 = unsafe { n0.add(row_nib_stride) };
        let n2 = unsafe { n1.add(row_nib_stride) };
        let n3 = unsafe { n2.add(row_nib_stride) };

        let e0 = unsafe { exp_base.add(r * blks_per_row) };
        let e1 = unsafe { e0.add(blks_per_row) };
        let e2 = unsafe { e1.add(blks_per_row) };
        let e3 = unsafe { e2.add(blks_per_row) };

        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;

        for b in 0..blks_per_row {
            let boff = b * 16;
            unsafe {
                let x_even = vld1q_s8(xq_ptr.add(b << 5));
                let x_odd = vld1q_s8(xq_ptr.add((b << 5) + 16));
                let s0 = dot32_deint_neon(n0.add(boff), x_even, x_odd, mask, lut);
                let s1 = dot32_deint_neon(n1.add(boff), x_even, x_odd, mask, lut);
                let s2 = dot32_deint_neon(n2.add(boff), x_even, x_odd, mask, lut);
                let s3 = dot32_deint_neon(n3.add(boff), x_even, x_odd, mask, lut);
                acc0 += (s0 as f32) * exp2_i8_minus_1(*e0.add(b));
                acc1 += (s1 as f32) * exp2_i8_minus_1(*e1.add(b));
                acc2 += (s2 as f32) * exp2_i8_minus_1(*e2.add(b));
                acc3 += (s3 as f32) * exp2_i8_minus_1(*e3.add(b));
            }
        }
        unsafe {
            *y_ptr.add(r) = acc0 * x_scale;
            *y_ptr.add(r + 1) = acc1 * x_scale;
            *y_ptr.add(r + 2) = acc2 * x_scale;
            *y_ptr.add(r + 3) = acc3 * x_scale;
        }
        r += 4;
    }

    while r < rows {
        let n0 = unsafe { nib_base.add(r * row_nib_stride) };
        let e0 = unsafe { exp_base.add(r * blks_per_row) };
        let mut acc = 0.0f32;
        for b in 0..blks_per_row {
            unsafe {
                let x_even = vld1q_s8(xq_ptr.add(b << 5));
                let x_odd = vld1q_s8(xq_ptr.add((b << 5) + 16));
                let isum = dot32_deint_neon(n0.add(b * 16), x_even, x_odd, mask, lut);
                acc += (isum as f32) * exp2_i8_minus_1(*e0.add(b));
            }
        }
        unsafe {
            *y_ptr.add(r) = acc * x_scale;
        }
        r += 1;
    }
}
