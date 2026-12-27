// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Zero-overhead compile-time/runtime SIMD dispatch with safe portable scalar fallback.

#[cfg(not(any(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
)))]
use std::sync::OnceLock;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use super::neon;
#[cfg(target_arch = "x86_64")]
use super::x86;

#[cfg(not(any(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
)))]
use super::math::{E2M1_X2, exp2_i8_minus_1};

#[cfg(not(any(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
)))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    #[cfg(target_arch = "x86_64")]
    Avx2Fma,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Scalar,
}

#[cfg(not(any(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
)))]
#[inline]
fn active_backend() -> Backend {
    static BACKEND: OnceLock<Backend> = OnceLock::new();
    *BACKEND.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return Backend::Avx2Fma;
            }
            if is_x86_feature_detected!("avx2") {
                return Backend::Avx2;
            }
        }
        Backend::Scalar
    })
}

/// Name of the active SIMD backend (`"AVX2"`, `"NEON"`, or `"SCALAR"`).
#[must_use]
pub fn simd_name() -> &'static str {
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        "AVX2"
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        "NEON"
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ),
        all(target_arch = "aarch64", target_feature = "neon"),
    )))]
    {
        match active_backend() {
            #[cfg(target_arch = "x86_64")]
            Backend::Avx2Fma | Backend::Avx2 => "AVX2",
            Backend::Scalar => "SCALAR",
        }
    }
}

/// Dot product of two equal-length `f32` slices.
#[must_use]
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len().min(b.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        // SAFETY: compile-time target features guarantee AVX2 + FMA.
        unsafe { x86::dot_f32_avx2_fma(&a[..n], &b[..n]) }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: compile-time target feature guarantees AArch64 NEON.
        unsafe { neon::dot_f32_neon(&a[..n], &b[..n]) }
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ),
        all(target_arch = "aarch64", target_feature = "neon"),
    )))]
    {
        match active_backend() {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: runtime feature detection verified AVX2 + FMA.
            Backend::Avx2Fma => unsafe { x86::dot_f32_avx2_fma(&a[..n], &b[..n]) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: runtime feature detection verified AVX2.
            Backend::Avx2 => unsafe { x86::dot_f32_avx2(&a[..n], &b[..n]) },
            Backend::Scalar => dot_f32_scalar(&a[..n], &b[..n]),
        }
    }
}

/// Computes `y[i] += a * x[i]` over equal-length slices.
#[inline]
pub fn axpy_f32(y: &mut [f32], x: &[f32], a: f32) {
    debug_assert_eq!(y.len(), x.len());
    let n = y.len().min(x.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        // SAFETY: compile-time target features guarantee AVX2 + FMA.
        unsafe { x86::axpy_f32_avx2_fma(&mut y[..n], &x[..n], a) }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: compile-time target feature guarantees AArch64 NEON.
        unsafe { neon::axpy_f32_neon(&mut y[..n], &x[..n], a) }
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ),
        all(target_arch = "aarch64", target_feature = "neon"),
    )))]
    {
        match active_backend() {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: runtime feature detection verified AVX2 + FMA.
            Backend::Avx2Fma => unsafe { x86::axpy_f32_avx2_fma(&mut y[..n], &x[..n], a) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: runtime feature detection verified AVX2.
            Backend::Avx2 => unsafe { x86::axpy_f32_avx2(&mut y[..n], &x[..n], a) },
            Backend::Scalar => axpy_f32_scalar(&mut y[..n], &x[..n], a),
        }
    }
}

/// Full 1-step DeltaNet head recurrence fused inside one SIMD dispatch boundary.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn kda_head_step(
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
    let d_head = qp.len();
    assert!(s_mat.len() >= d_head * d_head);
    assert!(pred.len() >= d_head && delta.len() >= d_head && out_h.len() >= d_head);
    assert!(kp.len() >= d_head && vp.len() >= d_head);

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        // SAFETY: compile-time target features guarantee AVX2 + FMA and bounds are verified above.
        unsafe {
            x86::kda_head_step_avx2_fma(s_mat, pred, delta, out_h, qp, kp, vp, alpha, beta, gate)
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: compile-time target feature guarantees NEON and bounds are verified above.
        unsafe {
            neon::kda_head_step_neon(s_mat, pred, delta, out_h, qp, kp, vp, alpha, beta, gate)
        }
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ),
        all(target_arch = "aarch64", target_feature = "neon"),
    )))]
    {
        match active_backend() {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: runtime feature detection verified AVX2 + FMA and bounds are verified above.
            Backend::Avx2Fma => unsafe {
                x86::kda_head_step_avx2_fma(
                    s_mat, pred, delta, out_h, qp, kp, vp, alpha, beta, gate,
                )
            },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: runtime feature detection verified AVX2 and bounds are verified above.
            Backend::Avx2 => unsafe {
                x86::kda_head_step_avx2(s_mat, pred, delta, out_h, qp, kp, vp, alpha, beta, gate)
            },
            Backend::Scalar => {
                kda_head_step_scalar(s_mat, pred, delta, out_h, qp, kp, vp, alpha, beta, gate)
            }
        }
    }
}

/// Fused activation quantization + MXFP4 matrix-vector multiply (`y[rows] = W @ x`).
#[inline]
pub(super) fn mxfp4_matvec_fused(
    nib: &[u8],
    exp: &[i8],
    x: &[f32],
    xq: &mut [i8],
    y: &mut [f32],
    rows: usize,
    blks_per_row: usize,
) {
    let cols = blks_per_row * 32;
    assert!(y.len() >= rows);
    assert!(x.len() >= cols && xq.len() >= cols);
    assert!(exp.len() >= rows * blks_per_row);
    assert!(nib.len() >= rows * blks_per_row * 16);

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        // SAFETY: compile-time target features guarantee AVX2 and all slices are bounds-checked above.
        unsafe { x86::mxfp4_matvec_avx2(nib, exp, x, xq, y, rows, blks_per_row) }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let x_scale = super::math::quantize_act_i8(&x[..cols], xq);
        // SAFETY: compile-time target feature guarantees NEON and all slices are bounds-checked above.
        unsafe { neon::mxfp4_matvec_neon(nib, exp, xq, y, rows, blks_per_row, x_scale) }
    }
    #[cfg(not(any(
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        ),
        all(target_arch = "aarch64", target_feature = "neon"),
    )))]
    {
        match active_backend() {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: runtime feature detection verified AVX2 and all slices are bounds-checked above.
            Backend::Avx2Fma | Backend::Avx2 => unsafe {
                x86::mxfp4_matvec_avx2(nib, exp, x, xq, y, rows, blks_per_row)
            },
            Backend::Scalar => {
                let x_scale = super::math::quantize_act_i8(&x[..cols], xq);
                mxfp4_matvec_scalar(nib, exp, xq, y, rows, blks_per_row, x_scale);
            }
        }
    }
}

#[cfg(not(any(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
)))]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[cfg(not(any(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
)))]
fn axpy_f32_scalar(y: &mut [f32], x: &[f32], a: f32) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += a * xi;
    }
}

#[cfg(not(any(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
)))]
#[allow(clippy::too_many_arguments)]
fn kda_head_step_scalar(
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
    let d_head = qp.len();
    pred[..d_head].fill(0.0);
    for (r, &kr) in kp[..d_head].iter().enumerate() {
        let s_row = &mut s_mat[r * d_head..(r + 1) * d_head];
        for (s, p) in s_row.iter_mut().zip(pred[..d_head].iter_mut()) {
            let sv = *s * alpha;
            *s = sv;
            *p += kr * sv;
        }
    }
    for j in 0..d_head {
        delta[j] = beta * (vp[j] - pred[j]);
    }
    out_h[..d_head].fill(0.0);
    for r in 0..d_head {
        let kr = kp[r];
        let qr = qp[r];
        let s_row = &mut s_mat[r * d_head..(r + 1) * d_head];
        for ((s, &d), o) in s_row
            .iter_mut()
            .zip(delta[..d_head].iter())
            .zip(out_h[..d_head].iter_mut())
        {
            let sv = *s + kr * d;
            *s = sv;
            *o += qr * sv;
        }
    }
    for o in &mut out_h[..d_head] {
        *o *= gate;
    }
}

#[cfg(not(any(
    all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ),
    all(target_arch = "aarch64", target_feature = "neon"),
)))]
fn mxfp4_matvec_scalar(
    nib: &[u8],
    exp: &[i8],
    xq: &[i8],
    y: &mut [f32],
    rows: usize,
    blks_per_row: usize,
    x_scale: f32,
) {
    let mut blk_idx = 0usize;
    for yr in y.iter_mut().take(rows) {
        let mut acc = 0.0f32;
        for b in 0..blks_per_row {
            let x_blk = &xq[b * 32..(b + 1) * 32];
            let n_blk = &nib[blk_idx * 16..(blk_idx + 1) * 16];
            let mut isum = 0i32;
            for (i, &p) in n_blk.iter().enumerate() {
                isum += i32::from(x_blk[2 * i]) * i32::from(E2M1_X2[(p & 0x0F) as usize]);
                isum += i32::from(x_blk[2 * i + 1]) * i32::from(E2M1_X2[(p >> 4) as usize]);
            }
            acc += (isum as f32) * exp2_i8_minus_1(exp[blk_idx]);
            blk_idx += 1;
        }
        *yr = acc * x_scale;
    }
}
