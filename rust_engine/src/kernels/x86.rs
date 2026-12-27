// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: x86_64 AVX2/FMA SIMD kernels (4-row tiled MXFP4 matvec, de-interleaved i8 quantizer, KDA, dot, axpy).

use std::arch::x86_64::*;

use super::math::{E2M1_X2, exp2_i8_minus_1};

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn dot_f32_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: loop condition guarantees 8 elements remain in both slices.
        let va = unsafe { _mm256_loadu_ps(ap.add(i)) };
        let vb = unsafe { _mm256_loadu_ps(bp.add(i)) };
        acc = _mm256_fmadd_ps(va, vb, acc);
        i += 8;
    }
    let mut sum = unsafe { hsum256_ps(acc) };
    while i < n {
        sum += unsafe { *ap.add(i) * *bp.add(i) };
        i += 1;
    }
    sum
}

#[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
#[target_feature(enable = "avx2")]
pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let va = unsafe { _mm256_loadu_ps(ap.add(i)) };
        let vb = unsafe { _mm256_loadu_ps(bp.add(i)) };
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
        i += 8;
    }
    let mut sum = unsafe { hsum256_ps(acc) };
    while i < n {
        sum += unsafe { *ap.add(i) * *bp.add(i) };
        i += 1;
    }
    sum
}

#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn axpy_f32_avx2_fma(y: &mut [f32], x: &[f32], a: f32) {
    let n = y.len();
    let yp = y.as_mut_ptr();
    let xp = x.as_ptr();
    let va = _mm256_set1_ps(a);
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let vy = _mm256_loadu_ps(yp.add(i));
            let vx = _mm256_loadu_ps(xp.add(i));
            _mm256_storeu_ps(yp.add(i), _mm256_fmadd_ps(va, vx, vy));
        }
        i += 8;
    }
    while i < n {
        unsafe {
            *yp.add(i) += a * *xp.add(i);
        }
        i += 1;
    }
}

#[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
#[target_feature(enable = "avx2")]
pub unsafe fn axpy_f32_avx2(y: &mut [f32], x: &[f32], a: f32) {
    let n = y.len();
    let yp = y.as_mut_ptr();
    let xp = x.as_ptr();
    let va = _mm256_set1_ps(a);
    let mut i = 0usize;
    while i + 8 <= n {
        unsafe {
            let vy = _mm256_loadu_ps(yp.add(i));
            let vx = _mm256_loadu_ps(xp.add(i));
            _mm256_storeu_ps(yp.add(i), _mm256_add_ps(vy, _mm256_mul_ps(va, vx)));
        }
        i += 8;
    }
    while i < n {
        unsafe {
            *yp.add(i) += a * *xp.add(i);
        }
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn kda_head_step_avx2_fma(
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
    let va = _mm256_set1_ps(alpha);
    let sp_base = s_mat.as_mut_ptr();
    let pp = pred.as_mut_ptr();
    let dp = delta.as_mut_ptr();
    let op = out_h.as_mut_ptr();

    for (r, &kr) in kp[..d].iter().enumerate() {
        let sp = unsafe { sp_base.add(r * d) };
        let vk = _mm256_set1_ps(kr);
        let mut j = 0usize;
        while j + 8 <= d {
            unsafe {
                let sv = _mm256_mul_ps(_mm256_loadu_ps(sp.add(j)), va);
                _mm256_storeu_ps(sp.add(j), sv);
                let pv = _mm256_fmadd_ps(vk, sv, _mm256_loadu_ps(pp.add(j)));
                _mm256_storeu_ps(pp.add(j), pv);
            }
            j += 8;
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
        let vk = _mm256_set1_ps(kr);
        let vq = _mm256_set1_ps(qr);
        let mut j = 0usize;
        while j + 8 <= d {
            unsafe {
                let sv =
                    _mm256_fmadd_ps(vk, _mm256_loadu_ps(dp.add(j)), _mm256_loadu_ps(sp.add(j)));
                let ov = _mm256_fmadd_ps(vq, sv, _mm256_loadu_ps(op.add(j)));
                _mm256_storeu_ps(sp.add(j), sv);
                _mm256_storeu_ps(op.add(j), ov);
            }
            j += 8;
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

#[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2")]
pub unsafe fn kda_head_step_avx2(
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
    let va = _mm256_set1_ps(alpha);
    let sp_base = s_mat.as_mut_ptr();
    let pp = pred.as_mut_ptr();
    let dp = delta.as_mut_ptr();
    let op = out_h.as_mut_ptr();

    for (r, &kr) in kp[..d].iter().enumerate() {
        let sp = unsafe { sp_base.add(r * d) };
        let vk = _mm256_set1_ps(kr);
        let mut j = 0usize;
        while j + 8 <= d {
            unsafe {
                let sv = _mm256_mul_ps(_mm256_loadu_ps(sp.add(j)), va);
                _mm256_storeu_ps(sp.add(j), sv);
                let pv = _mm256_add_ps(_mm256_loadu_ps(pp.add(j)), _mm256_mul_ps(vk, sv));
                _mm256_storeu_ps(pp.add(j), pv);
            }
            j += 8;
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
        let vk = _mm256_set1_ps(kr);
        let vq = _mm256_set1_ps(qr);
        let mut j = 0usize;
        while j + 8 <= d {
            unsafe {
                let sv = _mm256_add_ps(
                    _mm256_loadu_ps(sp.add(j)),
                    _mm256_mul_ps(vk, _mm256_loadu_ps(dp.add(j))),
                );
                let ov = _mm256_add_ps(_mm256_loadu_ps(op.add(j)), _mm256_mul_ps(vq, sv));
                _mm256_storeu_ps(sp.add(j), sv);
                _mm256_storeu_ps(op.add(j), ov);
            }
            j += 8;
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

/// Quantize `blks_per_row * 32` floats into `[even_16 | odd_16]` de-interleaved `i8` blocks so
/// `mxfp4_matvec_avx2` consumes lo/hi nibbles directly without per-block `vpunpcklbw`/`vpunpckhbw`.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn quantize_act_i8_deinterleaved_avx2(x: &[f32], xq: &mut [i8], blks_per_row: usize) -> f32 {
    let xp = x.as_ptr();
    let xqp = xq.as_mut_ptr();
    let sign_mask = _mm256_set1_ps(-0.0);
    let mut vmax0 = _mm256_set1_ps(1e-8);
    let mut vmax1 = vmax0;
    let mut vmax2 = vmax0;
    let mut vmax3 = vmax0;

    for b in 0..blks_per_row {
        let base = b << 5;
        unsafe {
            vmax0 = _mm256_max_ps(
                vmax0,
                _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp.add(base))),
            );
            vmax1 = _mm256_max_ps(
                vmax1,
                _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp.add(base + 8))),
            );
            vmax2 = _mm256_max_ps(
                vmax2,
                _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp.add(base + 16))),
            );
            vmax3 = _mm256_max_ps(
                vmax3,
                _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xp.add(base + 24))),
            );
        }
    }
    let vmax = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1), _mm256_max_ps(vmax2, vmax3));
    let lo = _mm256_castps256_ps128(vmax);
    let hi = _mm256_extractf128_ps(vmax, 1);
    let m = _mm_max_ps(lo, hi);
    let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    let m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    let amax = _mm_cvtss_f32(m);

    let scale = amax * (1.0 / 127.0);
    let inv_scale = _mm256_set1_ps(127.0 / amax);
    let lo_clamp = _mm256_set1_epi32(-127);
    let hi_clamp = _mm256_set1_epi32(127);
    let shuf_eo = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5,
        7, 9, 11, 13, 15,
    );
    const ROUND_NEAREST_NO_EXC: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;

    for b in 0..blks_per_row {
        let base = b << 5;
        unsafe {
            let r0 = _mm256_round_ps(
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(base)), inv_scale),
                ROUND_NEAREST_NO_EXC,
            );
            let r1 = _mm256_round_ps(
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(base + 8)), inv_scale),
                ROUND_NEAREST_NO_EXC,
            );
            let r2 = _mm256_round_ps(
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(base + 16)), inv_scale),
                ROUND_NEAREST_NO_EXC,
            );
            let r3 = _mm256_round_ps(
                _mm256_mul_ps(_mm256_loadu_ps(xp.add(base + 24)), inv_scale),
                ROUND_NEAREST_NO_EXC,
            );

            let i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(r0), lo_clamp), hi_clamp);
            let i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(r1), lo_clamp), hi_clamp);
            let i2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(r2), lo_clamp), hi_clamp);
            let i3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(r3), lo_clamp), hi_clamp);

            let p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
            let p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
            let bytes = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
            let deint = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(bytes, shuf_eo), 0xD8);
            _mm256_storeu_si256(xqp.add(base).cast::<__m256i>(), deint);
        }
    }
    scale
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dot32_prod32_deint(
    nib_ptr: *const u8,
    xv: __m256i,
    mask256: __m256i,
    lut: __m256i,
    ones: __m256i,
) -> __m256i {
    unsafe {
        let packed = _mm_loadu_si128(nib_ptr.cast::<__m128i>());
        let hi = _mm_srli_epi16(packed, 4);
        let idx = _mm256_and_si256(
            _mm256_inserti128_si256(_mm256_castsi128_si256(packed), hi, 1),
            mask256,
        );
        let w = _mm256_shuffle_epi8(lut, idx);
        let abs_w = _mm256_abs_epi8(w);
        let sx = _mm256_sign_epi8(xv, w);
        let prod16 = _mm256_maddubs_epi16(abs_w, sx);
        _mm256_madd_epi16(prod16, ones)
    }
}

/// 4-row fused MXFP4 W4A8 matvec: reuses each `xq` block across 4 rows, fuses horizontal reductions
/// via `_mm256_hadd_epi32`, and maintains 4 independent FP32 accumulators with exact left-to-right order.
#[target_feature(enable = "avx2")]
#[inline]
pub unsafe fn mxfp4_matvec_avx2(
    nib: &[u8],
    exp: &[i8],
    x: &[f32],
    xq: &mut [i8],
    y: &mut [f32],
    rows: usize,
    blks_per_row: usize,
) {
    let x_scale = unsafe { quantize_act_i8_deinterleaved_avx2(x, xq, blks_per_row) };
    let mask256 = _mm256_set1_epi8(0x0F);
    let lut128 = unsafe { _mm_loadu_si128(E2M1_X2.as_ptr().cast::<__m128i>()) };
    let lut = _mm256_broadcastsi128_si256(lut128);
    let ones = _mm256_set1_epi16(1);
    let vx_scale = _mm_set1_ps(x_scale);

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

        let mut acc4 = _mm_setzero_ps();
        for b in 0..blks_per_row {
            let boff = b * 16;
            unsafe {
                let xv = _mm256_loadu_si256(xq_ptr.add(b << 5).cast::<__m256i>());
                let p0 = dot32_prod32_deint(n0.add(boff), xv, mask256, lut, ones);
                let p1 = dot32_prod32_deint(n1.add(boff), xv, mask256, lut, ones);
                let p2 = dot32_prod32_deint(n2.add(boff), xv, mask256, lut, ones);
                let p3 = dot32_prod32_deint(n3.add(boff), xv, mask256, lut, ones);

                let h01 = _mm256_hadd_epi32(p0, p1);
                let h23 = _mm256_hadd_epi32(p2, p3);
                let h0123 = _mm256_hadd_epi32(h01, h23);
                let sum4 = _mm_add_epi32(
                    _mm256_castsi256_si128(h0123),
                    _mm256_extracti128_si256(h0123, 1),
                );
                let fsum4 = _mm_cvtepi32_ps(sum4);
                let sc4 = _mm_set_ps(
                    exp2_i8_minus_1(*e3.add(b)),
                    exp2_i8_minus_1(*e2.add(b)),
                    exp2_i8_minus_1(*e1.add(b)),
                    exp2_i8_minus_1(*e0.add(b)),
                );
                acc4 = _mm_add_ps(acc4, _mm_mul_ps(fsum4, sc4));
            }
        }
        unsafe {
            _mm_storeu_ps(y_ptr.add(r), _mm_mul_ps(acc4, vx_scale));
        }
        r += 4;
    }

    while r < rows {
        let n0 = unsafe { nib_base.add(r * row_nib_stride) };
        let e0 = unsafe { exp_base.add(r * blks_per_row) };
        let mut acc = 0.0f32;
        for b in 0..blks_per_row {
            unsafe {
                let xv = _mm256_loadu_si256(xq_ptr.add(b << 5).cast::<__m256i>());
                let p = dot32_prod32_deint(n0.add(b * 16), xv, mask256, lut, ones);
                let s128 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                let s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
                let s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
                let isum = _mm_cvtsi128_si32(s128);
                acc += (isum as f32) * exp2_i8_minus_1(*e0.add(b));
            }
        }
        unsafe {
            *y_ptr.add(r) = acc * x_scale;
        }
        r += 1;
    }
}
