// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Public exports for MXFP4 W4A8, KDA, GQA, and SIMD math kernels.

mod math;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
mod simd;
#[cfg(target_arch = "x86_64")]
mod x86;

pub use math::{
    E2M1_X2, exp2_i8_minus_1, fast_exp2_i, fast_sigmoid, fast_silu, fast_softplus,
    fp32_matvec_bias, l2_normalize, mxfp4_matvec, mxfp4_matvec_t, quantize_act_i8, rmsnorm_fp32,
    rmsnorm_fp32_inplace,
};
pub use simd::{axpy_f32, dot_f32, kda_head_step, simd_name};
