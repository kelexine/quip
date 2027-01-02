// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Binary `.qbin` constants, header metadata, layout offsets, and QuipModel container.

use std::collections::HashMap;

pub const QUIP_MAGIC: u32 = 0x5049_5551; // "QUIP" LE
pub const QUIP_VERSION: u32 = 1;
pub const QUIP_VERSION_V2: u32 = 2;

pub const QUIP_MAX_VOCAB: u32 = 65_536;
pub const QUIP_MAX_DIM: u32 = 4_096;
pub const QUIP_MAX_LAYERS: u32 = 32;
pub const QUIP_MAX_LOOPS: u32 = 32;
pub const QUIP_MAX_EFF_LAYERS: u32 = 128;
pub const QUIP_MAX_SEQ: u32 = 8_192;
pub const QUIP_MAX_BLOB: u32 = 4 * 1024 * 1024;
pub const QUIP_MAX_MERGES: u32 = 65_536;
pub const QUIP_MAX_STATE_BYTES: usize = 256 * 1024 * 1024;

pub const QUIP_TOK_PAD: usize = 0;
pub const QUIP_TOK_BOS: usize = 1;
pub const QUIP_TOK_END: usize = 2;
pub const QUIP_TOK_USER: usize = 3;
pub const QUIP_TOK_ASST: usize = 4;
pub const QUIP_TOK_TOOL: usize = 5;
pub const QUIP_TOK_RES: usize = 6;

/// Validated metadata extracted from a `.qbin` file header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuipHeader {
    pub version: u32,
    pub vocab_size: u32,
    pub d_emb: u32,
    pub d_model: u32,
    pub d_ff: u32,
    pub n_unique_layers: u32,
    pub n_loops: u32,
    pub n_q_heads: u32,
    pub n_kv_heads: u32,
    pub max_seq_len: u32,
    pub n_specials: u32,
    pub n_mxfp4_blocks: u32,
    pub n_fp16_params: u32,
    pub vocab_blob_bytes: u32,
    pub n_merges: u32,
    pub kda_mask: u32,
    pub d_head: u32,
    pub d_kv: u32,
    pub n_eff_layers: u32,
    pub n_kda_eff: u32,
    pub n_gqa_eff: u32,
    pub n_gqa_unique: u32,
}

impl QuipHeader {
    /// Total parameter count represented by packed MXFP4 blocks plus FP16 parameters.
    #[must_use]
    pub fn total_params(&self) -> u64 {
        u64::from(self.n_mxfp4_blocks) * 32 + u64::from(self.n_fp16_params)
    }
}

/// Block and FP32 parameter offsets for one unique transformer layer.
#[derive(Debug, Clone, Copy)]
pub struct QuipLayerLayout {
    pub wq_blk: usize,
    pub wk_blk: usize,
    pub wv_blk: usize,
    pub wo_blk: usize,
    pub wg_blk: usize,
    pub wu_blk: usize,
    pub wd_blk: usize,
    pub extra_fp16_off: usize,
    pub is_kda: bool,
    pub gqa_unique_slot: Option<usize>,
}

/// FP32 parameter offsets for Dory2.0 adaptive-loop gate and per-`(loop, k)` conditioning (`.qbin` v2).
#[derive(Debug, Clone, Copy, Default)]
pub struct AdaptiveLoopLayout {
    pub gate_w_off: usize,
    pub gate_b_off: usize,
    pub gamma_off: usize,
    pub entry_scale_off: usize,
    pub entry_shift_off: usize,
    pub entry_hin_off: usize,
    pub exit_gate_off: usize,
    pub final_scale_off: usize,
    pub final_shift_off: usize,
}

/// FP32 parameter offsets and cache slot indices for one looped pass.
#[derive(Debug, Clone, Copy)]
pub struct QuipPassLayout {
    pub norm1_off: usize,
    pub norm2_off: usize,
    pub q_norm_off: usize,
    pub k_norm_off: usize,
    pub loop_bias_off: Option<usize>,
    pub attn_res_q_off: usize,
    pub mhc_p_off: usize,
    pub mhc_in_off: usize,
    pub mhc_out_off: usize,
    pub kda_slot: Option<usize>,
    pub gqa_slot: Option<usize>,
}

/// Immutable loaded Quip-1M model weights and BPE tokenizer tables.
#[derive(Debug, Clone)]
pub struct QuipModel {
    pub header: QuipHeader,
    pub mxfp4_nib: Vec<u8>,
    pub mxfp4_exp: Vec<i8>,
    pub fp32_params: Vec<f32>,
    pub vocab_blob: Vec<u8>,
    pub vocab_off: Vec<u32>,
    pub vocab_len: Vec<u16>,
    pub byte_to_tok: [i16; 128],
    pub bpe_merges: Vec<[u16; 3]>,
    pub merge_lookup: HashMap<(u16, u16), (usize, u16)>,
    pub emb_blk: usize,
    pub emb_proj_blk: usize,
    pub final_norm_off: usize,
    pub adaptive: Option<AdaptiveLoopLayout>,
    pub layers: Vec<QuipLayerLayout>,
    pub passes: Vec<QuipPassLayout>,
}

impl QuipModel {
    /// Load and validate a `.qbin` model from disk.
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self, crate::error::LoadError> {
        super::load_model(path)
    }

    /// Return the raw byte slice of a token piece in the vocabulary blob.
    #[must_use]
    pub fn token_bytes(&self, tok_id: usize) -> &[u8] {
        if tok_id >= self.header.vocab_size as usize {
            return &[];
        }
        let off = self.vocab_off[tok_id] as usize;
        let len = self.vocab_len[tok_id] as usize;
        &self.vocab_blob[off..off + len]
    }
}
