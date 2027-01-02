/* Author: kelexine <https://github.com/kelexine> */
/* Zero-dependency C11 MXFP4 W4A8 inference engine for Quip-1M / CalcSeek-K3 models.
 * Fully SIMD-vectorized MXFP4 matvec, KDA recurrence, GQA KV attention, RMSNorm, and AttnRes
 * for x86_64 AVX2 and AArch64 NEON, with clean portable 32-bit/64-bit scalar fallback. */
#include "quip_engine.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#include <arm_neon.h>
#endif

static const int8_t E2M1_X2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

const char *quip_simd_name(void) {
#if defined(__AVX2__)
    return "AVX2";
#elif defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
    return "NEON";
#else
    return "SCALAR";
#endif
}

static inline float fast_exp2_i(int e) {
    if (e < -126) return 0.0f;
    if (e > 127) e = 127;
    uint32_t bits = (uint32_t)(e + 127) << 23;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline float fast_sigmoid(float x) {
    if (x < -16.0f) return 0.0f;
    if (x >  16.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-x));
}

static inline float fast_silu(float x) {
    return x * fast_sigmoid(x);
}

static inline float fast_softplus(float x) {
    if (x >  20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

/* ---- SIMD FP32 primitives (AVX2, AArch64 NEON, scalar fallback) ---- */

static inline float dot_f32(const float *a, const float *b, int n) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(va, vb, acc);
#else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
#endif
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float sum = _mm_cvtss_f32(s);
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
#elif defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
#endif
}

static inline void axpy_f32(float *y, const float *x, float a, int n) {
#if defined(__AVX2__)
    __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vy = _mm256_loadu_ps(y + i);
        __m256 vx = _mm256_loadu_ps(x + i);
#if defined(__FMA__)
        vy = _mm256_fmadd_ps(va, vx, vy);
#else
        vy = _mm256_add_ps(vy, _mm256_mul_ps(va, vx));
#endif
        _mm256_storeu_ps(y + i, vy);
    }
    for (; i < n; i++) y[i] += a * x[i];
#elif defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
    float32x4_t va = vdupq_n_f32(a);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(y + i,     vfmaq_f32(vld1q_f32(y + i),     va, vld1q_f32(x + i)));
        vst1q_f32(y + i + 4, vfmaq_f32(vld1q_f32(y + i + 4), va, vld1q_f32(x + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vld1q_f32(x + i)));
    }
    for (; i < n; i++) y[i] += a * x[i];
#else
    for (int i = 0; i < n; i++) y[i] += a * x[i];
#endif
}

/* Fused KDA pass 1: S_row *= alpha; pred += kr * S_row */
static inline void kda_decay_pred_row(float *Sr, float *pred, float alpha, float kr, int n) {
#if defined(__AVX2__)
    __m256 va = _mm256_set1_ps(alpha);
    __m256 vk = _mm256_set1_ps(kr);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        __m256 sv = _mm256_mul_ps(_mm256_loadu_ps(Sr + j), va);
        _mm256_storeu_ps(Sr + j, sv);
        __m256 pv = _mm256_loadu_ps(pred + j);
#if defined(__FMA__)
        pv = _mm256_fmadd_ps(vk, sv, pv);
#else
        pv = _mm256_add_ps(pv, _mm256_mul_ps(vk, sv));
#endif
        _mm256_storeu_ps(pred + j, pv);
    }
    for (; j < n; j++) {
        float sv = Sr[j] * alpha;
        Sr[j] = sv;
        pred[j] += kr * sv;
    }
#elif defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
    float32x4_t va = vdupq_n_f32(alpha);
    float32x4_t vk = vdupq_n_f32(kr);
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        float32x4_t sv = vmulq_f32(vld1q_f32(Sr + j), va);
        vst1q_f32(Sr + j, sv);
        vst1q_f32(pred + j, vfmaq_f32(vld1q_f32(pred + j), vk, sv));
    }
    for (; j < n; j++) {
        float sv = Sr[j] * alpha;
        Sr[j] = sv;
        pred[j] += kr * sv;
    }
#else
    for (int j = 0; j < n; j++) {
        float sv = Sr[j] * alpha;
        Sr[j] = sv;
        pred[j] += kr * sv;
    }
#endif
}

/* Fused KDA pass 2: S_row += kr * delta; out_h += qr * S_row */
static inline void kda_update_read_row(float *Sr, const float *delta, float *out_h,
                                       float kr, float qr, int n) {
#if defined(__AVX2__)
    __m256 vk = _mm256_set1_ps(kr);
    __m256 vq = _mm256_set1_ps(qr);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        __m256 sv = _mm256_loadu_ps(Sr + j);
        __m256 dv = _mm256_loadu_ps(delta + j);
        __m256 ov = _mm256_loadu_ps(out_h + j);
#if defined(__FMA__)
        sv = _mm256_fmadd_ps(vk, dv, sv);
        ov = _mm256_fmadd_ps(vq, sv, ov);
#else
        sv = _mm256_add_ps(sv, _mm256_mul_ps(vk, dv));
        ov = _mm256_add_ps(ov, _mm256_mul_ps(vq, sv));
#endif
        _mm256_storeu_ps(Sr + j, sv);
        _mm256_storeu_ps(out_h + j, ov);
    }
    for (; j < n; j++) {
        float sv = Sr[j] + kr * delta[j];
        Sr[j] = sv;
        out_h[j] += qr * sv;
    }
#elif defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
    float32x4_t vk = vdupq_n_f32(kr);
    float32x4_t vq = vdupq_n_f32(qr);
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        float32x4_t sv = vfmaq_f32(vld1q_f32(Sr + j), vk, vld1q_f32(delta + j));
        vst1q_f32(Sr + j, sv);
        vst1q_f32(out_h + j, vfmaq_f32(vld1q_f32(out_h + j), vq, sv));
    }
    for (; j < n; j++) {
        float sv = Sr[j] + kr * delta[j];
        Sr[j] = sv;
        out_h[j] += qr * sv;
    }
#else
    for (int j = 0; j < n; j++) {
        float sv = Sr[j] + kr * delta[j];
        Sr[j] = sv;
        out_h[j] += qr * sv;
    }
#endif
}

/* ---- MXFP4 W4A8 kernels ---- */

static float quantize_act_i8(const float *x, int8_t *xq, int n) {
    float amax = 1e-8f;
    for (int i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    float scale = amax * (1.0f / 127.0f);
    float inv_scale = 127.0f / amax;
    for (int i = 0; i < n; i++) {
        float v = x[i] * inv_scale;
        int iv = (int)nearbyintf(v);
        if (iv >  127) iv =  127;
        if (iv < -127) iv = -127;
        xq[i] = (int8_t)iv;
    }
    return scale;
}

#if defined(__AVX2__)
/* Quantize blks_per_row * 32 floats into [even_16 | odd_16] de-interleaved int8 blocks so
 * mxfp4_matvec consumes lo/hi nibbles directly without per-block vpunpcklbw/vpunpckhbw. */
static inline float quantize_act_i8_deint_avx2(const float *x, int8_t *xq, int blks_per_row) {
    __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax0 = _mm256_set1_ps(1e-8f);
    __m256 vmax1 = vmax0, vmax2 = vmax0, vmax3 = vmax0;
    for (int b = 0; b < blks_per_row; b++) {
        int base = b << 5;
        vmax0 = _mm256_max_ps(vmax0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + base)));
        vmax1 = _mm256_max_ps(vmax1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + base + 8)));
        vmax2 = _mm256_max_ps(vmax2, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + base + 16)));
        vmax3 = _mm256_max_ps(vmax3, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + base + 24)));
    }
    __m256 vmax = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1), _mm256_max_ps(vmax2, vmax3));
    __m128 lo = _mm256_castps256_ps128(vmax);
    __m128 hi = _mm256_extractf128_ps(vmax, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    float amax = _mm_cvtss_f32(m);

    float scale = amax * (1.0f / 127.0f);
    __m256 inv_scale = _mm256_set1_ps(127.0f / amax);
    __m256i lo_clamp = _mm256_set1_epi32(-127);
    __m256i hi_clamp = _mm256_set1_epi32(127);
    __m256i shuf_eo = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15,
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15
    );

    for (int b = 0; b < blks_per_row; b++) {
        int base = b << 5;
        __m256 r0 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + base),      inv_scale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r1 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + base + 8),  inv_scale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r2 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + base + 16), inv_scale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r3 = _mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + base + 24), inv_scale), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

        __m256i i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(r0), lo_clamp), hi_clamp);
        __m256i i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(r1), lo_clamp), hi_clamp);
        __m256i i2 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(r2), lo_clamp), hi_clamp);
        __m256i i3 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(r3), lo_clamp), hi_clamp);

        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        __m256i bytes = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        __m256i deint = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(bytes, shuf_eo), 0xD8);
        _mm256_storeu_si256((__m256i *)(xq + base), deint);
    }
    return scale;
}

static inline __m256i dot32_prod32_deint_avx2(const uint8_t *nib, __m256i xv,
                                              __m256i mask256, __m256i lut, __m256i ones) {
    __m128i packed = _mm_loadu_si128((const __m128i *)nib);
    __m128i hi = _mm_srli_epi16(packed, 4);
    __m256i idx = _mm256_and_si256(
        _mm256_inserti128_si256(_mm256_castsi128_si256(packed), hi, 1),
        mask256
    );
    __m256i w = _mm256_shuffle_epi8(lut, idx);
    __m256i abs_w = _mm256_abs_epi8(w);
    __m256i sx = _mm256_sign_epi8(xv, w);
    __m256i prod16 = _mm256_maddubs_epi16(abs_w, sx);
    return _mm256_madd_epi16(prod16, ones);
}
#else
static inline int32_t dot32_mxfp4_i8(const int8_t *xq, const uint8_t *nib) {
#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
    uint8x16_t packed = vld1q_u8(nib);
    uint8x16_t mask = vdupq_n_u8(0x0F);
    uint8x16_t lo = vandq_u8(packed, mask);
    uint8x16_t hi = vshrq_n_u8(packed, 4);
    uint8x16x2_t z = vzipq_u8(lo, hi);

    int8x16_t lut = vld1q_s8(E2M1_X2);
    int8x16_t w0 = vqtbl1q_s8(lut, z.val[0]);
    int8x16_t w1 = vqtbl1q_s8(lut, z.val[1]);
    int8x16_t x0 = vld1q_s8(xq);
    int8x16_t x1 = vld1q_s8(xq + 16);

    int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
    int16x8_t p1 = vmull_s8(vget_high_s8(w0), vget_high_s8(x0));
    int16x8_t p2 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
    int16x8_t p3 = vmull_s8(vget_high_s8(w1), vget_high_s8(x1));
    int32x4_t acc = vpaddlq_s16(p0);
    acc = vpadalq_s16(acc, p1);
    acc = vpadalq_s16(acc, p2);
    acc = vpadalq_s16(acc, p3);
    return vaddvq_s32(acc);
#else
    int32_t isum = 0;
    for (int i = 0; i < 16; i++) {
        uint8_t p = nib[i];
        isum += (int32_t)xq[2 * i]     * (int32_t)E2M1_X2[p & 0x0Fu];
        isum += (int32_t)xq[2 * i + 1] * (int32_t)E2M1_X2[p >> 4];
    }
    return isum;
#endif
}
#endif

static void mxfp4_matvec(const QuipModel *m, int8_t *xq_buf, float *y, const float *x,
                         size_t blk_start, int rows, int cols) {
    int blks_per_row = cols >> 5;
    const uint8_t *nib = m->mxfp4_nib + blk_start * 16;
    const int8_t  *exp = m->mxfp4_exp + blk_start;
#if defined(__AVX2__)
    float x_scale = quantize_act_i8_deint_avx2(x, xq_buf, blks_per_row);
    __m256i mask256 = _mm256_set1_epi8(0x0F);
    __m128i lut128 = _mm_loadu_si128((const __m128i *)E2M1_X2);
    __m256i lut = _mm256_broadcastsi128_si256(lut128);
    __m256i ones = _mm256_set1_epi16(1);
    __m128 vx_scale = _mm_set1_ps(x_scale);
    size_t row_nib_stride = (size_t)blks_per_row * 16u;

    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const uint8_t *n0 = nib + (size_t)r * row_nib_stride;
        const uint8_t *n1 = n0 + row_nib_stride;
        const uint8_t *n2 = n1 + row_nib_stride;
        const uint8_t *n3 = n2 + row_nib_stride;

        const int8_t *e0 = exp + (size_t)r * (size_t)blks_per_row;
        const int8_t *e1 = e0 + blks_per_row;
        const int8_t *e2 = e1 + blks_per_row;
        const int8_t *e3 = e2 + blks_per_row;

        __m128 acc4 = _mm_setzero_ps();
        for (int b = 0; b < blks_per_row; b++) {
            size_t boff = (size_t)b * 16u;
            __m256i xv = _mm256_loadu_si256((const __m256i *)(xq_buf + (b << 5)));
            __m256i p0 = dot32_prod32_deint_avx2(n0 + boff, xv, mask256, lut, ones);
            __m256i p1 = dot32_prod32_deint_avx2(n1 + boff, xv, mask256, lut, ones);
            __m256i p2 = dot32_prod32_deint_avx2(n2 + boff, xv, mask256, lut, ones);
            __m256i p3 = dot32_prod32_deint_avx2(n3 + boff, xv, mask256, lut, ones);

            __m256i h01 = _mm256_hadd_epi32(p0, p1);
            __m256i h23 = _mm256_hadd_epi32(p2, p3);
            __m256i h0123 = _mm256_hadd_epi32(h01, h23);
            __m128i sum4 = _mm_add_epi32(
                _mm256_castsi256_si128(h0123),
                _mm256_extracti128_si256(h0123, 1)
            );
            __m128 fsum4 = _mm_cvtepi32_ps(sum4);
            __m128 sc4 = _mm_set_ps(
                fast_exp2_i((int)e3[b] - 1),
                fast_exp2_i((int)e2[b] - 1),
                fast_exp2_i((int)e1[b] - 1),
                fast_exp2_i((int)e0[b] - 1)
            );
            acc4 = _mm_add_ps(acc4, _mm_mul_ps(fsum4, sc4));
        }
        _mm_storeu_ps(y + r, _mm_mul_ps(acc4, vx_scale));
    }

    for (; r < rows; r++) {
        const uint8_t *n0 = nib + (size_t)r * row_nib_stride;
        const int8_t  *e0 = exp + (size_t)r * (size_t)blks_per_row;
        float acc = 0.0f;
        for (int b = 0; b < blks_per_row; b++) {
            __m256i xv = _mm256_loadu_si256((const __m256i *)(xq_buf + (b << 5)));
            __m256i p = dot32_prod32_deint_avx2(n0 + (size_t)b * 16u, xv, mask256, lut, ones);
            __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
            s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
            s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
            acc += (float)_mm_cvtsi128_si32(s128) * fast_exp2_i((int)e0[b] - 1);
        }
        y[r] = acc * x_scale;
    }
#else
    float x_scale = quantize_act_i8(x, xq_buf, cols);
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < blks_per_row; b++) {
            int32_t isum = dot32_mxfp4_i8(xq_buf + (b << 5), nib);
            nib += 16;
            acc += (float)isum * fast_exp2_i((int)(*exp++) - 1);
        }
        y[r] = acc * x_scale;
    }
#endif
}

static void mxfp4_matvec_t(const QuipModel *m, int8_t *xq_buf, float *y, const float *x,
                           size_t blk_start, int rows, int cols) {
    float x_scale = quantize_act_i8(x, xq_buf, rows);
    int blks_per_row = cols >> 5;
    memset(y, 0, (size_t)cols * sizeof(float));
    const uint8_t *nib = m->mxfp4_nib + blk_start * 16;
    const int8_t  *exp = m->mxfp4_exp + blk_start;

    for (int r = 0; r < rows; r++) {
        float xr = (float)xq_buf[r] * x_scale;
        for (int b = 0; b < blks_per_row; b++) {
            float sc = xr * fast_exp2_i((int)(*exp++) - 1);
            float *yc = y + (b << 5);
            for (int i = 0; i < 16; i++) {
                uint8_t p = nib[i];
                yc[2 * i]     += sc * (float)E2M1_X2[p & 0x0Fu];
                yc[2 * i + 1] += sc * (float)E2M1_X2[p >> 4];
            }
            nib += 16;
        }
    }
}

static void fp32_matvec_bias(const QuipModel *m, float *y, const float *x,
                             size_t w_off, size_t b_off, int rows, int cols) {
    const float *w = m->fp32_params + w_off;
    const float *b = m->fp32_params + b_off;
    for (int r = 0; r < rows; r++) {
        y[r] = b[r] + dot_f32(w + (size_t)r * (size_t)cols, x, cols);
    }
}

static void rmsnorm_fp32(const QuipModel *m, float *y, const float *x, size_t w_off, int n) {
    float ss = dot_f32(x, x, n);
    float inv = 1.0f / sqrtf(ss / (float)n + 1e-6f);
    const float *w = m->fp32_params + w_off;
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
}

static void l2_normalize(float *x, int n) {
    float ss = dot_f32(x, x, n);
    float inv = 1.0f / sqrtf(ss + 1e-12f);
    for (int i = 0; i < n; i++) x[i] *= inv;
}

static int read_exact(FILE *f, void *buf, size_t n) {
    return n == 0 || fread(buf, 1, n, f) == n;
}

static int mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static int add_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) return 0;
    *out = a + b;
    return 1;
}

static void compute_layout(QuipModel *m, uint64_t *out_blks, uint64_t *out_fp16) {
    const QuipHeader *h = &m->h;
    uint64_t blk = 0;
    m->emb_blk = (size_t)blk;
    blk += ((uint64_t)h->vocab_size * h->d_emb) >> 5;
    m->emb_proj_blk = (size_t)blk;
    blk += ((uint64_t)h->d_model * h->d_emb) >> 5;

    uint64_t fp16 = 0;
    int gqa_unique = 0;
    for (uint32_t i = 0; i < h->n_unique_layers; i++) {
        QuipLayerLayout *l = &m->layers[i];
        l->is_kda = (int)((h->kda_mask >> i) & 1u);
        l->gqa_unique_slot = l->is_kda ? -1 : gqa_unique++;
        l->wq_blk = (size_t)blk; blk += ((uint64_t)h->d_model * h->d_model) >> 5;
        l->wk_blk = (size_t)blk; blk += ((uint64_t)h->d_kv    * h->d_model) >> 5;
        l->wv_blk = (size_t)blk; blk += ((uint64_t)h->d_kv    * h->d_model) >> 5;
        l->wo_blk = (size_t)blk; blk += ((uint64_t)h->d_model * h->d_model) >> 5;
        l->wg_blk = (size_t)blk; blk += ((uint64_t)h->d_ff    * h->d_model) >> 5;
        l->wu_blk = (size_t)blk; blk += ((uint64_t)h->d_ff    * h->d_model) >> 5;
        l->wd_blk = (size_t)blk; blk += ((uint64_t)h->d_model * h->d_ff)    >> 5;

        l->extra_fp16_off = (size_t)fp16;
        if (l->is_kda) {
            fp16 += 4ull * h->d_model + h->d_model + 3ull * h->n_q_heads * (h->d_model + 1ull);
        } else {
            fp16 += (uint64_t)h->n_q_heads * (h->d_model + 1ull);
        }
    }

    int kda_slot = 0, gqa_slot = 0;
    for (uint32_t p = 0; p < h->n_eff_layers; p++) {
        QuipPassLayout *pl = &m->passes[p];
        uint32_t li = p % h->n_unique_layers;
        if (m->layers[li].is_kda) {
            pl->kda_slot = kda_slot++;
            pl->gqa_slot = -1;
        } else {
            pl->kda_slot = -1;
            pl->gqa_slot = gqa_slot++;
        }
        pl->norm1_off = (size_t)fp16; fp16 += h->d_model;
        pl->norm2_off = (size_t)fp16; fp16 += h->d_model;
        pl->q_norm_off = (size_t)fp16; fp16 += h->d_head;
        pl->k_norm_off = (size_t)fp16; fp16 += h->d_head;
        if (h->n_loops > 1) {
            pl->loop_bias_off = (size_t)fp16; fp16 += h->d_model;
        } else {
            pl->loop_bias_off = SIZE_MAX;
        }
        pl->attn_res_q_off = (size_t)fp16; fp16 += h->d_model;
        pl->mhc_p_off = (size_t)fp16; fp16 += 1;
        pl->mhc_in_off = (size_t)fp16; fp16 += 2;
        pl->mhc_out_off = (size_t)fp16; fp16 += 2;
    }
    m->final_norm_off = (size_t)fp16;
    fp16 += h->d_model;

    if (h->version == QUIP_VERSION_V2) {
        uint64_t K = h->n_loops;
        uint64_t n_slots = (K * (K + 1ull)) / 2ull;
        uint64_t n_entry = (K * (K - 1ull)) / 2ull;
        uint64_t d = h->d_model;
        m->adaptive.gate_w_off      = (size_t)fp16; fp16 += d * d;
        m->adaptive.gate_b_off      = (size_t)fp16; fp16 += d;
        m->adaptive.gamma_off       = (size_t)fp16; fp16 += d;
        m->adaptive.entry_scale_off = (size_t)fp16; fp16 += n_entry * d;
        m->adaptive.entry_shift_off = (size_t)fp16; fp16 += n_entry * d;
        m->adaptive.entry_hin_off   = (size_t)fp16; fp16 += n_entry * d;
        m->adaptive.exit_gate_off   = (size_t)fp16; fp16 += n_slots * d;
        m->adaptive.final_scale_off = (size_t)fp16; fp16 += K * d;
        m->adaptive.final_shift_off = (size_t)fp16; fp16 += K * d;
    }

    *out_blks = blk;
    *out_fp16 = fp16;
}

int quip_load(QuipModel *m, const char *path) {
    memset(m, 0, sizeof(*m));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    uint32_t raw[16];
    uint32_t kda_mask = 0;
    if (!read_exact(f, raw, sizeof(raw)) || !read_exact(f, &kda_mask, sizeof(kda_mask))) {
        fclose(f);
        return -2;
    }
    if (raw[0] != QUIP_MAGIC || (raw[1] != QUIP_VERSION && raw[1] != QUIP_VERSION_V2)) {
        fclose(f);
        return -3;
    }

    QuipHeader *h = &m->h;
    h->version          = raw[1];
    h->vocab_size       = raw[2];
    h->d_emb            = raw[3];
    h->d_model          = raw[4];
    h->d_ff             = raw[5];
    h->n_unique_layers  = raw[6];
    h->n_loops          = raw[7];
    h->n_q_heads        = raw[8];
    h->n_kv_heads       = raw[9];
    h->max_seq_len      = raw[10];
    h->n_specials       = raw[11];
    h->n_mxfp4_blocks   = raw[12];
    h->n_fp16_params    = raw[13];
    h->vocab_blob_bytes = raw[14];
    h->n_merges         = raw[15];
    h->kda_mask         = kda_mask;

    if (h->vocab_size < 7u || h->vocab_size > QUIP_MAX_VOCAB ||
        h->n_specials > h->vocab_size ||
        h->d_emb == 0 || h->d_emb > QUIP_MAX_DIM || (h->d_emb % 32u) ||
        h->d_model == 0 || h->d_model > QUIP_MAX_DIM || (h->d_model % 32u) ||
        h->d_ff == 0 || h->d_ff > QUIP_MAX_DIM || (h->d_ff % 32u) ||
        h->n_q_heads == 0 || h->n_kv_heads == 0 ||
        (h->d_model % h->n_q_heads) || (h->n_q_heads % h->n_kv_heads) ||
        h->n_unique_layers == 0 || h->n_unique_layers > QUIP_MAX_LAYERS ||
        h->n_loops == 0 || h->n_loops > QUIP_MAX_LOOPS ||
        (uint64_t)h->n_unique_layers * h->n_loops > QUIP_MAX_EFF_LAYERS ||
        h->max_seq_len == 0 || h->max_seq_len > QUIP_MAX_SEQ ||
        h->vocab_blob_bytes > QUIP_MAX_BLOB ||
        h->n_merges > QUIP_MAX_MERGES) {
        fclose(f);
        return -4;
    }

    h->d_head       = h->d_model / h->n_q_heads;
    h->d_kv         = h->n_kv_heads * h->d_head;
    h->n_eff_layers = h->n_unique_layers * h->n_loops;
    h->n_kda_eff    = 0;
    h->n_gqa_eff    = 0;
    h->n_gqa_unique = 0;
    for (uint32_t i = 0; i < h->n_unique_layers; i++) {
        if ((kda_mask >> i) & 1u) {
            h->n_kda_eff += h->n_loops;
        } else {
            h->n_gqa_eff += h->n_loops;
            h->n_gqa_unique += 1u;
        }
    }

    m->layers = calloc(h->n_unique_layers, sizeof(QuipLayerLayout));
    m->passes = calloc(h->n_eff_layers, sizeof(QuipPassLayout));
    if (!m->layers || !m->passes) {
        fclose(f);
        quip_free(m);
        return -5;
    }

    uint64_t exp_blks = 0, exp_fp16 = 0;
    compute_layout(m, &exp_blks, &exp_fp16);
    if ((uint64_t)h->n_mxfp4_blocks != exp_blks || (uint64_t)h->n_fp16_params != exp_fp16) {
        fclose(f);
        quip_free(m);
        return -6;
    }

    size_t fp16_tmp_bytes = 0, nib_bytes = 0, fp32_bytes = 0;
    size_t vocab_off_bytes = 0, vocab_len_bytes = 0, merges_alloc_bytes = 0, merges_read_bytes = 0;
    size_t merges_alloc_n = h->n_merges ? (size_t)h->n_merges : 1u;
    if (!mul_size((size_t)h->n_fp16_params, sizeof(uint16_t), &fp16_tmp_bytes) ||
        !mul_size((size_t)h->n_mxfp4_blocks, 16u, &nib_bytes) ||
        !mul_size((size_t)h->n_fp16_params, sizeof(float), &fp32_bytes) ||
        !mul_size((size_t)h->vocab_size, sizeof(uint32_t), &vocab_off_bytes) ||
        !mul_size((size_t)h->vocab_size, sizeof(uint16_t), &vocab_len_bytes) ||
        !mul_size(merges_alloc_n, 3u * sizeof(uint16_t), &merges_alloc_bytes) ||
        !mul_size((size_t)h->n_merges, 3u * sizeof(uint16_t), &merges_read_bytes)) {
        fclose(f);
        quip_free(m);
        return -5;
    }

    uint16_t *fp16_tmp = malloc(fp16_tmp_bytes);
    m->mxfp4_nib   = malloc(nib_bytes);
    m->mxfp4_exp   = malloc((size_t)h->n_mxfp4_blocks);
    m->fp32_params = malloc(fp32_bytes);
    m->vocab_blob  = malloc((size_t)h->vocab_blob_bytes + 1u);
    m->vocab_off   = malloc(vocab_off_bytes);
    m->vocab_len   = malloc(vocab_len_bytes);
    m->bpe_merges  = malloc(merges_alloc_bytes);

    if (!fp16_tmp || !m->mxfp4_nib || !m->mxfp4_exp || !m->fp32_params || !m->vocab_blob ||
        !m->vocab_off || !m->vocab_len || !m->bpe_merges) {
        free(fp16_tmp);
        fclose(f);
        quip_free(m);
        return -5;
    }

    int ok = read_exact(f, m->mxfp4_nib,   nib_bytes)
          && read_exact(f, m->mxfp4_exp,   (size_t)h->n_mxfp4_blocks)
          && read_exact(f, fp16_tmp,       fp16_tmp_bytes)
          && read_exact(f, m->vocab_blob,  (size_t)h->vocab_blob_bytes)
          && read_exact(f, m->vocab_off,   vocab_off_bytes)
          && read_exact(f, m->vocab_len,   vocab_len_bytes)
          && read_exact(f, m->byte_to_tok, sizeof(m->byte_to_tok))
          && read_exact(f, m->bpe_merges,  merges_read_bytes);
    int extra = fgetc(f);
    fclose(f);
    if (!ok || extra != EOF) {
        free(fp16_tmp);
        quip_free(m);
        return -7;
    }

    for (uint32_t i = 0; i < h->n_fp16_params; i++) {
        m->fp32_params[i] = fp16_to_f32(fp16_tmp[i]);
    }
    free(fp16_tmp);
    m->vocab_blob[h->vocab_blob_bytes] = '\0';

    for (uint32_t i = 0; i < h->vocab_size; i++) {
        if ((uint64_t)m->vocab_off[i] + (uint64_t)m->vocab_len[i] > (uint64_t)h->vocab_blob_bytes) {
            quip_free(m);
            return -8;
        }
    }
    for (int b = 0; b < 128; b++) {
        if (m->byte_to_tok[b] < -1 || m->byte_to_tok[b] >= (int32_t)h->vocab_size) {
            quip_free(m);
            return -9;
        }
    }
    for (uint32_t r = 0; r < h->n_merges; r++) {
        const uint16_t *mr = m->bpe_merges + (size_t)r * 3u;
        if (mr[0] >= h->vocab_size || mr[1] >= h->vocab_size || mr[2] >= h->vocab_size) {
            quip_free(m);
            return -10;
        }
    }
    return 0;
}

void quip_free(QuipModel *m) {
    free(m->mxfp4_nib);
    free(m->mxfp4_exp);
    free(m->fp32_params);
    free(m->vocab_blob);
    free(m->vocab_off);
    free(m->vocab_len);
    free(m->bpe_merges);
    free(m->layers);
    free(m->passes);
    memset(m, 0, sizeof(*m));
}

int quip_state_init_ex(QuipState *st, const QuipModel *m, int max_seq, uint32_t seed,
                       int n_loops_run, int last_loop_kv) {
    memset(st, 0, sizeof(*st));
    const QuipHeader *h = &m->h;
    if (max_seq <= 0 || (uint32_t)max_seq > h->max_seq_len) max_seq = (int)h->max_seq_len;
    if (n_loops_run <= 0) n_loops_run = (int)h->n_loops;
    if ((uint32_t)n_loops_run > h->n_loops) return -2;
    if (h->version != QUIP_VERSION_V2 && (uint32_t)n_loops_run != h->n_loops) return -2;

    st->m = m;
    st->max_seq = max_seq;
    st->n_loops_run = n_loops_run;
    st->last_loop_kv = last_loop_kv ? 1 : 0;
    st->gqa_slots = st->last_loop_kv ? h->n_gqa_unique : h->n_gqa_eff;

    size_t max_dim = h->d_ff > h->d_model ? h->d_ff : h->d_model;
    if (h->d_emb > max_dim) max_dim = h->d_emb;

    size_t kda_s_n = 0, kda_c_n = 0, gqa_n = 0, hist_n = 0;
    size_t tmp = 0;
    if (!mul_size((size_t)h->n_kda_eff, (size_t)h->n_q_heads, &tmp) ||
        !mul_size(tmp, (size_t)h->d_head, &tmp) ||
        !mul_size(tmp, (size_t)h->d_head, &kda_s_n) ||
        !mul_size((size_t)h->n_kda_eff, 3u, &tmp) ||
        !mul_size(tmp, (size_t)h->d_model, &kda_c_n) ||
        !mul_size((size_t)st->gqa_slots, (size_t)h->n_kv_heads, &tmp) ||
        !mul_size(tmp, (size_t)max_seq, &tmp) ||
        !mul_size(tmp, (size_t)h->d_head, &gqa_n) ||
        !mul_size((size_t)h->n_eff_layers + 1u, (size_t)h->d_model, &hist_n)) {
        memset(st, 0, sizeof(*st));
        return -3;
    }

    size_t total_f32 = 0, total_bytes = 0, scratch_f32 = 0;
    if (!add_size(kda_s_n, kda_c_n, &total_f32) ||
        !add_size(total_f32, gqa_n, &total_f32) ||
        !add_size(total_f32, gqa_n, &total_f32) ||
        !add_size(total_f32, (size_t)h->vocab_size, &total_f32) ||
        !add_size(total_f32, hist_n, &total_f32) ||
        !mul_size(14u, (size_t)h->d_model, &scratch_f32) ||
        !add_size(total_f32, scratch_f32, &total_f32) ||
        !add_size(total_f32, 2u * (size_t)h->d_kv, &total_f32) ||
        !add_size(total_f32, 3u * (size_t)h->n_q_heads, &total_f32) ||
        !add_size(total_f32, 2u * (size_t)h->d_ff, &total_f32) ||
        !add_size(total_f32, (size_t)max_seq, &total_f32) ||
        !add_size(total_f32, (size_t)h->n_eff_layers + 1u, &total_f32) ||
        !add_size(total_f32, 2u * (size_t)h->d_head, &total_f32) ||
        !add_size(total_f32, (size_t)h->d_emb, &total_f32) ||
        !add_size(total_f32, (size_t)h->vocab_size, &total_f32) ||
        !mul_size(total_f32, sizeof(float), &total_bytes) ||
        !add_size(total_bytes, max_dim, &total_bytes) ||
        !add_size(total_bytes, (size_t)h->vocab_size, &total_bytes) ||
        total_bytes > (size_t)QUIP_MAX_STATE_BYTES) {
        memset(st, 0, sizeof(*st));
        return -3;
    }

    st->kda_s_n = kda_s_n;
    st->kda_c_n = kda_c_n;
    st->gqa_n   = gqa_n;

    st->kda_s         = calloc(kda_s_n ? kda_s_n : 1, sizeof(float));
    st->kda_conv      = calloc(kda_c_n ? kda_c_n : 1, sizeof(float));
    st->gqa_k         = calloc(gqa_n   ? gqa_n   : 1, sizeof(float));
    st->gqa_v         = calloc(gqa_n   ? gqa_n   : 1, sizeof(float));
    st->logits        = calloc(h->vocab_size, sizeof(float));
    st->s0            = calloc(h->d_model, sizeof(float));
    st->s1            = calloc(h->d_model, sizeof(float));
    st->history       = calloc(hist_n, sizeof(float));
    st->h_in          = calloc(h->d_model, sizeof(float));
    st->h_mid         = calloc(h->d_model, sizeof(float));
    st->h_norm        = calloc(h->d_model, sizeof(float));
    st->h_conv        = calloc(h->d_model, sizeof(float));
    st->h_in_emb      = calloc(h->d_model, sizeof(float));
    st->s0_prev       = calloc(h->d_model, sizeof(float));
    st->s1_prev       = calloc(h->d_model, sizeof(float));
    st->s_tilde       = calloc(h->d_model, sizeof(float));
    st->loop_beta     = calloc(h->d_model, sizeof(float));
    st->q             = calloc(h->d_model, sizeof(float));
    st->k             = calloc(h->d_kv, sizeof(float));
    st->v             = calloc(h->d_kv, sizeof(float));
    st->abg           = calloc(3u * h->n_q_heads, sizeof(float));
    st->attn_out      = calloc(h->d_model, sizeof(float));
    st->ffn_g         = calloc(h->d_ff, sizeof(float));
    st->ffn_u         = calloc(h->d_ff, sizeof(float));
    st->ffn_out       = calloc(h->d_model, sizeof(float));
    st->attn_scores   = calloc((size_t)max_seq, sizeof(float));
    st->ar_scores     = calloc((size_t)(h->n_eff_layers + 1u), sizeof(float));
    st->kda_pred      = calloc(h->d_head, sizeof(float));
    st->kda_delta     = calloc(h->d_head, sizeof(float));
    st->h_emb         = calloc(h->d_emb, sizeof(float));
    st->sample_logits = calloc(h->vocab_size, sizeof(float));
    st->xq            = calloc(max_dim, sizeof(int8_t));
    st->sample_seen   = calloc(h->vocab_size, sizeof(uint8_t));

    if (!st->kda_s || !st->kda_conv || !st->gqa_k || !st->gqa_v || !st->logits || !st->s0 ||
        !st->s1 || !st->history || !st->h_in || !st->h_mid || !st->h_norm || !st->h_conv ||
        !st->h_in_emb || !st->s0_prev || !st->s1_prev || !st->s_tilde || !st->loop_beta ||
        !st->q || !st->k || !st->v || !st->abg || !st->attn_out || !st->ffn_g || !st->ffn_u ||
        !st->ffn_out || !st->attn_scores || !st->ar_scores || !st->kda_pred || !st->kda_delta ||
        !st->h_emb || !st->sample_logits || !st->xq || !st->sample_seen) {
        quip_state_free(st);
        return -1;
    }
    quip_state_reset(st, seed);
    return 0;
}

int quip_state_init(QuipState *st, const QuipModel *m, int max_seq, uint32_t seed) {
    return quip_state_init_ex(st, m, max_seq, seed, (int)m->h.n_loops, 0);
}

void quip_state_reset(QuipState *st, uint32_t seed) {
    const QuipHeader *h = &st->m->h;
    st->pos = 0;
    st->rng_state = seed ? seed : 0x12345678u;
    if (st->kda_s_n) memset(st->kda_s, 0, st->kda_s_n * sizeof(float));
    if (st->kda_c_n) memset(st->kda_conv, 0, st->kda_c_n * sizeof(float));
    if (st->gqa_n) {
        memset(st->gqa_k, 0, st->gqa_n * sizeof(float));
        memset(st->gqa_v, 0, st->gqa_n * sizeof(float));
    }
    memset(st->logits, 0, (size_t)h->vocab_size * sizeof(float));
}

void quip_state_free(QuipState *st) {
    free(st->kda_s);
    free(st->kda_conv);
    free(st->gqa_k);
    free(st->gqa_v);
    free(st->logits);
    free(st->s0);
    free(st->s1);
    free(st->history);
    free(st->h_in);
    free(st->h_mid);
    free(st->h_norm);
    free(st->h_conv);
    free(st->h_in_emb);
    free(st->s0_prev);
    free(st->s1_prev);
    free(st->s_tilde);
    free(st->loop_beta);
    free(st->q);
    free(st->k);
    free(st->v);
    free(st->abg);
    free(st->attn_out);
    free(st->ffn_g);
    free(st->ffn_u);
    free(st->ffn_out);
    free(st->attn_scores);
    free(st->ar_scores);
    free(st->kda_pred);
    free(st->kda_delta);
    free(st->h_emb);
    free(st->sample_logits);
    free(st->xq);
    free(st->sample_seen);
    memset(st, 0, sizeof(*st));
}

size_t quip_state_bytes(const QuipState *st) {
    const QuipHeader *h = &st->m->h;
    return (st->kda_s_n + st->kda_c_n + 2u * st->gqa_n + (size_t)h->vocab_size) * sizeof(float);
}

void quip_step(QuipState *st, int tok_id) {
    const QuipModel *m = st->m;
    const QuipHeader *h = &m->h;
    const float *fp = m->fp32_params;
    const int d_emb   = (int)h->d_emb;
    const int d_model = (int)h->d_model;
    const int d_ff    = (int)h->d_ff;
    const int d_head  = (int)h->d_head;
    const int d_kv    = (int)h->d_kv;
    const int n_q     = (int)h->n_q_heads;
    const int n_kv    = (int)h->n_kv_heads;
    const int gqa_rep = n_q / n_kv;
    const float inv_sqrt_d    = 1.0f / sqrtf((float)d_model);
    const float inv_sqrt_head = 1.0f / sqrtf((float)d_head);

    if (tok_id < 0 || tok_id >= (int)h->vocab_size) tok_id = 0;

    /* 1. Tied factorized embedding */
    size_t emb_blks_per_row = (size_t)(d_emb >> 5);
    size_t row_blk = m->emb_blk + (size_t)tok_id * emb_blks_per_row;
    const uint8_t *enib = m->mxfp4_nib + row_blk * 16u;
    const int8_t  *eexp = m->mxfp4_exp + row_blk;
    for (int b = 0; b < (int)emb_blks_per_row; b++) {
        float sc = fast_exp2_i((int)eexp[b] - 1);
        float *dst = st->h_emb + (b << 5);
        for (int i = 0; i < 16; i++) {
            uint8_t p = enib[b * 16 + i];
            dst[2 * i]     = (float)E2M1_X2[p & 0x0Fu] * sc;
            dst[2 * i + 1] = (float)E2M1_X2[p >> 4]    * sc;
        }
    }
    mxfp4_matvec(m, st->xq, st->s0, st->h_emb, m->emb_proj_blk, d_model, d_emb);
    const int adaptive = (h->version == QUIP_VERSION_V2);
    const uint32_t n_loops_run = (uint32_t)st->n_loops_run;
    if (adaptive) {
        memcpy(st->h_in_emb, st->s0, (size_t)d_model * sizeof(float));
    }
    memcpy(st->s1, st->s0, (size_t)d_model * sizeof(float));
    memcpy(st->history, st->s0, (size_t)d_model * sizeof(float));

    int hist_len = 1;
    int kv_pos = st->pos;
    if (kv_pos >= st->max_seq) {
        size_t head_stride = (size_t)st->max_seq * (size_t)d_head;
        size_t shift_bytes = (size_t)(st->max_seq - 1) * (size_t)d_head * sizeof(float);
        for (uint32_t g = 0; g < st->gqa_slots; g++) {
            for (int kh = 0; kh < n_kv; kh++) {
                size_t base = ((size_t)g * (size_t)n_kv + (size_t)kh) * head_stride;
                memmove(st->gqa_k + base, st->gqa_k + base + d_head, shift_bytes);
                memmove(st->gqa_v + base, st->gqa_v + base + d_head, shift_bytes);
            }
        }
        kv_pos = st->max_seq - 1;
        st->pos = kv_pos;
    }

    /* 2. Looped passes */
    for (uint32_t loop_idx = 0; loop_idx < n_loops_run; loop_idx++) {
        if (adaptive) {
            memcpy(st->s0_prev, st->s0, (size_t)d_model * sizeof(float));
            memcpy(st->s1_prev, st->s1, (size_t)d_model * sizeof(float));
            for (int i = 0; i < d_model; i++) {
                st->s_tilde[i] = 0.5f * (st->s0_prev[i] + st->s1_prev[i]) + st->h_in_emb[i];
            }
            if (loop_idx == 0) {
                for (int i = 0; i < d_model; i++) {
                    st->s0[i] = st->s0_prev[i] + st->h_in_emb[i];
                    st->s1[i] = st->s1_prev[i] + st->h_in_emb[i];
                }
            } else {
                size_t es = ((size_t)(n_loops_run - 1u) * (size_t)(n_loops_run - 2u) / 2u)
                          + (size_t)(loop_idx - 1u);
                float ss = dot_f32(st->s_tilde, st->s_tilde, d_model);
                float inv = 1.0f / sqrtf(ss / (float)d_model + 1e-6f);
                const float *escale = fp + m->adaptive.entry_scale_off + es * (size_t)d_model;
                const float *eshift = fp + m->adaptive.entry_shift_off + es * (size_t)d_model;
                const float *ehin   = fp + m->adaptive.entry_hin_off   + es * (size_t)d_model;
                for (int i = 0; i < d_model; i++) {
                    float z = (1.0f + escale[i]) * (st->s_tilde[i] * inv)
                            + eshift[i] + ehin[i] * st->h_in_emb[i];
                    st->s0[i] = z;
                    st->s1[i] = z;
                }
            }
        }

        for (uint32_t li = 0; li < h->n_unique_layers; li++) {
            uint32_t p = loop_idx * h->n_unique_layers + li;
            const QuipPassLayout  *pl = &m->passes[p];
            const QuipLayerLayout *ll = &m->layers[li];

            /* mHC doubly-stochastic stream mixing */
            float mp = fast_sigmoid(fp[pl->mhc_p_off]);
            float qmp = 1.0f - mp;
            float w0 = fp[pl->mhc_in_off];
            float w1 = fp[pl->mhc_in_off + 1];
            float wm = w0 > w1 ? w0 : w1;
            float e0 = expf(w0 - wm), e1 = expf(w1 - wm);
            float inv_e = 1.0f / (e0 + e1);
            float wi0 = e0 * inv_e, wi1 = e1 * inv_e;

            for (int i = 0; i < d_model; i++) {
                float ns0 = mp * st->s0[i] + qmp * st->s1[i];
                float ns1 = qmp * st->s0[i] + mp * st->s1[i];
                st->s0[i] = ns0;
                st->s1[i] = ns1;
                st->h_in[i] = 0.5f * (wi0 * ns0 + wi1 * ns1);
            }

            /* AttnRes depth history attention (SIMD dot + axpy) */
            const float *arq = fp + pl->attn_res_q_off;
            float max_s = -1e30f;
            float *scs = st->ar_scores;
            for (int k = 0; k < hist_len; k++) {
                const float *hk = st->history + (size_t)k * (size_t)d_model;
                float s = dot_f32(hk, arq, d_model) * inv_sqrt_d;
                scs[k] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (int k = 0; k < hist_len; k++) {
                scs[k] = expf(scs[k] - max_s);
                sum_e += scs[k];
            }
            float half_inv_se = 0.5f / sum_e;
            for (int k = 0; k < hist_len; k++) {
                axpy_f32(st->h_in, st->history + (size_t)k * (size_t)d_model,
                         scs[k] * half_inv_se, d_model);
            }
            if (pl->loop_bias_off != SIZE_MAX) {
                const float *lb = fp + pl->loop_bias_off;
                for (int i = 0; i < d_model; i++) st->h_in[i] += lb[i];
            }

            rmsnorm_fp32(m, st->h_norm, st->h_in, pl->norm1_off, d_model);

            if (ll->is_kda) {
                const float *cw0 = fp + ll->extra_fp16_off;
                const float *cw1 = cw0 + d_model;
                const float *cw2 = cw1 + d_model;
                const float *cw3 = cw2 + d_model;
                const float *cb  = cw3 + d_model;
                size_t abg_w = ll->extra_fp16_off + (size_t)5 * (size_t)d_model;
                size_t abg_b = abg_w + (size_t)(3 * n_q * d_model);

                float *c1 = st->kda_conv + (size_t)pl->kda_slot * 3u * (size_t)d_model;
                float *c2 = c1 + d_model;
                float *c3 = c2 + d_model;
                for (int i = 0; i < d_model; i++) {
                    float v0 = st->h_norm[i];
                    float acc = cw0[i] * v0 + cw1[i] * c1[i] + cw2[i] * c2[i] + cw3[i] * c3[i] + cb[i];
                    st->h_conv[i] = fast_silu(acc);
                    c3[i] = c2[i];
                    c2[i] = c1[i];
                    c1[i] = v0;
                }

                mxfp4_matvec(m, st->xq, st->q, st->h_conv, ll->wq_blk, d_model, d_model);
                mxfp4_matvec(m, st->xq, st->k, st->h_conv, ll->wk_blk, d_kv,    d_model);
                mxfp4_matvec(m, st->xq, st->v, st->h_norm, ll->wv_blk, d_kv,    d_model);
                fp32_matvec_bias(m, st->abg, st->h_norm, abg_w, abg_b, 3 * n_q, d_model);

                for (int qh = 0; qh < n_q; qh++) {
                    float *qh_ptr = st->q + qh * d_head;
                    rmsnorm_fp32(m, qh_ptr, qh_ptr, pl->q_norm_off, d_head);
                    l2_normalize(qh_ptr, d_head);
                }
                for (int kh = 0; kh < n_kv; kh++) {
                    float *kh_ptr = st->k + kh * d_head;
                    rmsnorm_fp32(m, kh_ptr, kh_ptr, pl->k_norm_off, d_head);
                    l2_normalize(kh_ptr, d_head);
                }

                /* SIMD-vectorized 1-step DeltaNet recurrence */
                float *S_layer = st->kda_s + (size_t)pl->kda_slot * (size_t)n_q * (size_t)d_head * (size_t)d_head;
                float *pred  = st->kda_pred;
                float *delta = st->kda_delta;
                for (int qh = 0; qh < n_q; qh++) {
                    int kh = qh / gqa_rep;
                    const float *qp = st->q + qh * d_head;
                    const float *kp = st->k + kh * d_head;
                    const float *vp = st->v + kh * d_head;
                    float alpha = fast_sigmoid(st->abg[qh * 3 + 0]);
                    float beta  = fast_sigmoid(st->abg[qh * 3 + 1]);
                    float gate  = fast_sigmoid(st->abg[qh * 3 + 2]);
                    float *S = S_layer + (size_t)qh * (size_t)d_head * (size_t)d_head;

                    memset(pred, 0, (size_t)d_head * sizeof(float));
                    for (int r = 0; r < d_head; r++) {
                        kda_decay_pred_row(S + (size_t)r * (size_t)d_head, pred, alpha, kp[r], d_head);
                    }
                    for (int j = 0; j < d_head; j++) delta[j] = beta * (vp[j] - pred[j]);

                    float *out_h = st->h_mid + qh * d_head;
                    memset(out_h, 0, (size_t)d_head * sizeof(float));
                    for (int r = 0; r < d_head; r++) {
                        kda_update_read_row(S + (size_t)r * (size_t)d_head, delta, out_h,
                                            kp[r], qp[r], d_head);
                    }
                    for (int j = 0; j < d_head; j++) out_h[j] *= gate;
                }
                mxfp4_matvec(m, st->xq, st->attn_out, st->h_mid, ll->wo_blk, d_model, d_model);
            } else {
                /* SIMD-vectorized Gated GQA with head-major contiguous FP32 KV cache */
                size_t gw_off = ll->extra_fp16_off;
                size_t gb_off = gw_off + (size_t)(n_q * d_model);
                size_t gqa_slot = (size_t)(st->last_loop_kv ? ll->gqa_unique_slot : pl->gqa_slot);

                mxfp4_matvec(m, st->xq, st->q, st->h_norm, ll->wq_blk, d_model, d_model);
                mxfp4_matvec(m, st->xq, st->k, st->h_norm, ll->wk_blk, d_kv,    d_model);
                mxfp4_matvec(m, st->xq, st->v, st->h_norm, ll->wv_blk, d_kv,    d_model);
                fp32_matvec_bias(m, st->abg, st->h_norm, gw_off, gb_off, n_q, d_model);

                for (int qh = 0; qh < n_q; qh++) {
                    float *qp = st->q + qh * d_head;
                    rmsnorm_fp32(m, qp, qp, pl->q_norm_off, d_head);
                }
                size_t head_stride = (size_t)st->max_seq * (size_t)d_head;
                for (int kh = 0; kh < n_kv; kh++) {
                    float *kp = st->k + kh * d_head;
                    rmsnorm_fp32(m, kp, kp, pl->k_norm_off, d_head);
                    size_t off = (gqa_slot * (size_t)n_kv + (size_t)kh) * head_stride
                               + (size_t)kv_pos * (size_t)d_head;
                    memcpy(st->gqa_k + off, kp, (size_t)d_head * sizeof(float));
                    memcpy(st->gqa_v + off, st->v + kh * d_head, (size_t)d_head * sizeof(float));
                }

                int seq_n = kv_pos + 1;
                for (int qh = 0; qh < n_q; qh++) {
                    int kh = qh / gqa_rep;
                    const float *qp = st->q + qh * d_head;
                    size_t hbase = (gqa_slot * (size_t)n_kv + (size_t)kh) * head_stride;
                    const float *k_base = st->gqa_k + hbase;
                    const float *v_base = st->gqa_v + hbase;

                    float max_a = -1e30f;
                    for (int t = 0; t < seq_n; t++) {
                        float sc = dot_f32(qp, k_base + (size_t)t * (size_t)d_head, d_head) * inv_sqrt_head;
                        st->attn_scores[t] = sc;
                        if (sc > max_a) max_a = sc;
                    }
                    float sum_a = 0.0f;
                    for (int t = 0; t < seq_n; t++) {
                        float e = expf(st->attn_scores[t] - max_a);
                        st->attn_scores[t] = e;
                        sum_a += e;
                    }
                    float gate_inv_sa = fast_sigmoid(st->abg[qh]) / sum_a;
                    float *out_h = st->h_mid + qh * d_head;
                    memset(out_h, 0, (size_t)d_head * sizeof(float));
                    for (int t = 0; t < seq_n; t++) {
                        axpy_f32(out_h, v_base + (size_t)t * (size_t)d_head,
                                 st->attn_scores[t] * gate_inv_sa, d_head);
                    }
                }
                mxfp4_matvec(m, st->xq, st->attn_out, st->h_mid, ll->wo_blk, d_model, d_model);
            }

            for (int i = 0; i < d_model; i++) st->h_mid[i] = st->h_in[i] + st->attn_out[i];
            rmsnorm_fp32(m, st->h_norm, st->h_mid, pl->norm2_off, d_model);
            mxfp4_matvec(m, st->xq, st->ffn_g, st->h_norm, ll->wg_blk, d_ff, d_model);
            mxfp4_matvec(m, st->xq, st->ffn_u, st->h_norm, ll->wu_blk, d_ff, d_model);
            for (int i = 0; i < d_ff; i++) {
                float g = st->ffn_g[i];
                float u = st->ffn_u[i];
                if (g >  6.0f) g =  6.0f;
                if (g < -6.0f) g = -6.0f;
                if (u >  6.0f) u =  6.0f;
                if (u < -6.0f) u = -6.0f;
                st->ffn_g[i] = fast_silu(g) * u;
            }
            mxfp4_matvec(m, st->xq, st->ffn_out, st->ffn_g, ll->wd_blk, d_model, d_ff);

            float wo0 = fast_sigmoid(fp[pl->mhc_out_off])     * 2.0f;
            float wo1 = fast_sigmoid(fp[pl->mhc_out_off + 1]) * 2.0f;
            float *hdst = st->history + (size_t)hist_len * (size_t)d_model;
            for (int i = 0; i < d_model; i++) {
                float delta_v = st->attn_out[i] + st->ffn_out[i];
                st->s0[i] += wo0 * delta_v;
                st->s1[i] += wo1 * delta_v;
                hdst[i] = 0.5f * (st->s0[i] + st->s1[i]);
            }
            hist_len++;
        }

        if (adaptive) {
            fp32_matvec_bias(m, st->loop_beta, st->s_tilde,
                             m->adaptive.gate_w_off, m->adaptive.gate_b_off, d_model, d_model);
            size_t slot = ((size_t)n_loops_run * (size_t)(n_loops_run - 1u) / 2u) + (size_t)loop_idx;
            float pi = (loop_idx == 0) ? 1.0f : 0.0f;
            const float *gamma = fp + m->adaptive.gamma_off;
            const float *egate = fp + m->adaptive.exit_gate_off + slot * (size_t)d_model;
            float *hlast = st->history + (size_t)(hist_len - 1) * (size_t)d_model;
            for (int i = 0; i < d_model; i++) {
                float beta_i = fast_sigmoid(st->loop_beta[i]) * fast_softplus(gamma[i]);
                float step_i = (pi + egate[i]) * beta_i;
                st->s0[i] = st->s0_prev[i] + step_i * (st->s0[i] - st->s0_prev[i]);
                st->s1[i] = st->s1_prev[i] + step_i * (st->s1[i] - st->s1_prev[i]);
                hlast[i] = 0.5f * (st->s0[i] + st->s1[i]);
            }
        }
    }

    for (int i = 0; i < d_model; i++) st->h_in[i] = 0.5f * (st->s0[i] + st->s1[i]);
    rmsnorm_fp32(m, st->h_norm, st->h_in, m->final_norm_off, d_model);
    if (adaptive) {
        const float *fscale = fp + m->adaptive.final_scale_off
                            + (size_t)(n_loops_run - 1u) * (size_t)d_model;
        const float *fshift = fp + m->adaptive.final_shift_off
                            + (size_t)(n_loops_run - 1u) * (size_t)d_model;
        for (int i = 0; i < d_model; i++) {
            st->h_norm[i] = (1.0f + fscale[i]) * st->h_norm[i] + fshift[i];
        }
    }
    mxfp4_matvec_t(m, st->xq, st->h_emb, st->h_norm, m->emb_proj_blk, d_model, d_emb);
    mxfp4_matvec(m, st->xq, st->logits, st->h_emb, m->emb_blk, (int)h->vocab_size, d_emb);
    st->pos++;
}

int quip_sample(QuipState *st, const int *history, int hist_len,
                float temperature, float top_p, float rep_penalty) {
    const int V = (int)st->m->h.vocab_size;
    float *l = st->sample_logits;
    memcpy(l, st->logits, (size_t)V * sizeof(float));

    l[QUIP_TOK_PAD] = -1e9f;
    l[QUIP_TOK_BOS] = -1e9f;

    if (rep_penalty > 1.0f && history && hist_len > 0) {
        memset(st->sample_seen, 0, (size_t)V);
        int start = hist_len > 24 ? hist_len - 24 : 0;
        for (int i = start; i < hist_len; i++) {
            int tid = history[i];
            if (tid >= 0 && tid < V && !st->sample_seen[tid]) {
                st->sample_seen[tid] = 1;
                l[tid] = (l[tid] > 0.0f) ? (l[tid] / rep_penalty) : (l[tid] * rep_penalty);
            }
        }
    }

    if (temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < V; i++) if (l[i] > l[best]) best = i;
        return best;
    }

    float inv_t = 1.0f / temperature;
    int top_idx[32];
    float top_val[32];
    int k = 0;
    for (int i = 0; i < V; i++) {
        float v = l[i];
        if (k < 32) {
            int j = k++;
            while (j > 0 && top_val[j - 1] < v) {
                top_val[j] = top_val[j - 1];
                top_idx[j] = top_idx[j - 1];
                j--;
            }
            top_val[j] = v;
            top_idx[j] = i;
        } else if (v > top_val[31]) {
            int j = 31;
            while (j > 0 && top_val[j - 1] < v) {
                top_val[j] = top_val[j - 1];
                top_idx[j] = top_idx[j - 1];
                j--;
            }
            top_val[j] = v;
            top_idx[j] = i;
        }
    }

    float max_v = top_val[0];
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
        top_val[i] = expf((top_val[i] - max_v) * inv_t);
        sum += top_val[i];
    }
    float inv_s = 1.0f / sum;
    float cum = 0.0f;
    int keep = 1;
    for (int i = 0; i < k; i++) {
        top_val[i] *= inv_s;
        cum += top_val[i];
        keep = i + 1;
        if (cum >= top_p) break;
    }

    uint32_t rng = st->rng_state;
    float r = ((float)(xorshift32(&rng) & 0xFFFFFFu) / 16777216.0f) * cum;
    st->rng_state = rng;
    float acc = 0.0f;
    for (int i = 0; i < keep; i++) {
        acc += top_val[i];
        if (r <= acc) return top_idx[i];
    }
    return top_idx[keep - 1];
}

static int bpe_encode_chunk(const QuipModel *m, const char *s, int len,
                            int *out_ids, int max_out) {
    int toks[256];
    int n = 0;
    for (int i = 0; i < len && n < 256; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c < 128 && m->byte_to_tok[c] >= 0) {
            toks[n++] = (int)m->byte_to_tok[c];
        }
    }
    while (n >= 2) {
        int best_rank = (int)m->h.n_merges;
        int best_pos = -1;
        int best_merged = -1;
        for (int i = 0; i < n - 1; i++) {
            uint16_t a = (uint16_t)toks[i];
            uint16_t b = (uint16_t)toks[i + 1];
            for (int r = 0; r < best_rank; r++) {
                const uint16_t *mr = m->bpe_merges + (size_t)r * 3u;
                if (mr[0] == a && mr[1] == b) {
                    best_rank = r;
                    best_pos = i;
                    best_merged = (int)mr[2];
                    break;
                }
            }
        }
        if (best_pos < 0) break;
        toks[best_pos] = best_merged;
        for (int i = best_pos + 1; i < n - 1; i++) toks[i] = toks[i + 1];
        n--;
    }
    int written = 0;
    for (int i = 0; i < n && written < max_out; i++) out_ids[written++] = toks[i];
    return written;
}

static int match_special(const QuipModel *m, const char *s, int *tok_out) {
    if (s[0] != '<' || s[1] != '|') return 0;
    for (uint32_t t = 0; t < m->h.n_specials && t < m->h.vocab_size; t++) {
        int slen = (int)m->vocab_len[t];
        if (slen > 0 && strncmp(s, m->vocab_blob + m->vocab_off[t], (size_t)slen) == 0) {
            *tok_out = (int)t;
            return slen;
        }
    }
    return 0;
}

static int is_ascii_alpha(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
static int is_ascii_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}
static int is_ascii_punct(unsigned char c) {
    return c >= 33 && c <= 126 && !is_ascii_alpha(c) && !is_ascii_digit(c);
}

static int bpe_encode_impl(const QuipModel *m, const char *text, int *out_ids, int max_out,
                           int allow_specials) {
    int total = 0;
    const char *p = text;
    while (*p && total < max_out) {
        if (allow_specials) {
            int sp_tok = -1;
            int sp_len = match_special(m, p, &sp_tok);
            if (sp_len > 0) {
                out_ids[total++] = sp_tok;
                p += sp_len;
                continue;
            }
        }
        if (is_ascii_digit((unsigned char)*p)) {
            int tid = m->byte_to_tok[(unsigned char)*p];
            if (tid >= 0) out_ids[total++] = tid;
            p++;
            continue;
        }
        if (*p == '\'' && p[1]) {
            char c1 = (char)tolower((unsigned char)p[1]);
            char c2 = (char)tolower((unsigned char)p[2]);
            int clen = 0;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') clen = 2;
            else if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                     (c1 == 'l' && c2 == 'l')) clen = 3;
            if (clen > 0) {
                total += bpe_encode_chunk(m, p, clen, out_ids + total, max_out - total);
                p += clen;
                continue;
            }
        }
        const char *start = p;
        if (*p == ' ' && p[1] && !is_ascii_digit((unsigned char)p[1]) &&
            !(p[1] == '<' && p[2] == '|')) {
            if (is_ascii_alpha((unsigned char)p[1])) {
                p += 2;
                while (*p && is_ascii_alpha((unsigned char)*p)) p++;
            } else if (is_ascii_punct((unsigned char)p[1])) {
                p += 2;
                while (*p && is_ascii_punct((unsigned char)*p) &&
                       !(*p == '<' && p[1] == '|')) p++;
            } else {
                p++;
                while (*p == ' ' && p[1] == ' ') p++;
            }
        } else if (is_ascii_alpha((unsigned char)*p)) {
            p++;
            while (*p && is_ascii_alpha((unsigned char)*p)) p++;
        } else if (is_ascii_punct((unsigned char)*p)) {
            p++;
            while (*p && is_ascii_punct((unsigned char)*p) &&
                   !(*p == '<' && p[1] == '|')) p++;
        } else {
            p++;
        }
        total += bpe_encode_chunk(m, start, (int)(p - start), out_ids + total, max_out - total);
    }
    return total;
}

int quip_bpe_encode(const QuipModel *m, const char *text, int *out_ids, int max_out) {
    return bpe_encode_impl(m, text, out_ids, max_out, 1);
}

int quip_bpe_encode_plain(const QuipModel *m, const char *text, int *out_ids, int max_out) {
    return bpe_encode_impl(m, text, out_ids, max_out, 0);
}

int quip_tok_str(const QuipModel *m, int tok_id, char *buf, int buf_sz) {
    if (tok_id < 0 || tok_id >= (int)m->h.vocab_size || buf_sz <= 0) {
        if (buf_sz > 0) buf[0] = '\0';
        return 0;
    }
    int len = (int)m->vocab_len[tok_id];
    if (len >= buf_sz) len = buf_sz - 1;
    memcpy(buf, m->vocab_blob + m->vocab_off[tok_id], (size_t)len);
    buf[len] = '\0';
    return len;
}
