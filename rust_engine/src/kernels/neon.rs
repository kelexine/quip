// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: AArch64 NEON SIMD kernels for mobile/Android (Phonon Pocket) and ARM64 hosts.

use std::arch::aarch64::*;

use super::math::{E2M1_X2, exp2_i8_minus_1};

#[inline]
pub unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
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

#[inline]
pub unsafe fn axpy_f32_neon(y: &mut [f32], x: &[f32], a: f32) {
    let n = y.len();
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

#[inline]
pub unsafe fn mxfp4_matvec_neon(
    nib: &[u8],
    exp: &[i8],
    xq: &[i8],
    y: &mut [f32],
    rows: usize,
    blks_per_row: usize,
    x_scale: f32,
) {
    let mask = vdupq_n_u8(0x0F);
    let lut = unsafe { vld1q_s8(E2M1_X2.as_ptr()) };
    let mut nib_ptr = nib.as_ptr();
    let mut exp_ptr = exp.as_ptr();
    let xq_ptr = xq.as_ptr();

    for yr in y.iter_mut().take(rows) {
        let mut acc = 0.0f32;
        for b in 0..blks_per_row {
            let isum = unsafe {
                let packed = vld1q_u8(nib_ptr);
                nib_ptr = nib_ptr.add(16);
                let lo = vandq_u8(packed, mask);
                let hi = vshrq_n_u8(packed, 4);
                let z = vzipq_u8(lo, hi);

                let w0 = vqtbl1q_s8(lut, z.0);
                let w1 = vqtbl1q_s8(lut, z.1);
                let x0 = vld1q_s8(xq_ptr.add(b << 5));
                let x1 = vld1q_s8(xq_ptr.add((b << 5) + 16));

                let p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
                let p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(x0));
                let p2 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
                let p3 = vmull_s8(vget_high_s8(w1), vget_high_s8(x1));
                let mut acc32 = vpaddlq_s16(p0);
                acc32 = vpadalq_s16(acc32, p1);
                acc32 = vpadalq_s16(acc32, p2);
                acc32 = vpadalq_s16(acc32, p3);
                vaddvq_s32(acc32)
            };
            let e = unsafe {
                let v = *exp_ptr;
                exp_ptr = exp_ptr.add(1);
                v
            };
            acc += (isum as f32) * exp2_i8_minus_1(e);
        }
        *yr = acc * x_scale;
    }
}
