// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Strict binary parser and bounds validator for Quip-1M `.qbin` files.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::error::{LoadError, try_vec_with_capacity};

use super::format::{
    AdaptiveLoopLayout, QUIP_MAGIC, QUIP_MAX_BLOB, QUIP_MAX_DIM, QUIP_MAX_EFF_LAYERS,
    QUIP_MAX_LAYERS, QUIP_MAX_LOOPS, QUIP_MAX_MERGES, QUIP_MAX_SEQ, QUIP_MAX_VOCAB, QUIP_VERSION,
    QUIP_VERSION_V2, QuipHeader, QuipLayerLayout, QuipModel, QuipPassLayout,
};

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take_bytes(&mut self, len: usize, label: &'static str) -> Result<&'a [u8], LoadError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(LoadError::Truncated(label))?;
        if end > self.data.len() {
            return Err(LoadError::Truncated(label));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32_le(&mut self, label: &'static str) -> Result<u32, LoadError> {
        let b = self.take_bytes(4, label)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn is_eof(&self) -> bool {
        self.pos == self.data.len()
    }
}

/// Convert an IEEE-754 binary16 bit pattern to `f32` matching `c_engine/quip_engine.c`.
#[must_use]
pub fn fp16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let mut exp = u32::from((h >> 10) & 0x001F);
    let mut mant = u32::from(h & 0x03FF);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            exp = 1;
            while (mant & 0x0400) == 0 {
                mant <<= 1;
                exp = exp.wrapping_sub(1);
            }
            mant &= 0x03FF;
            sign | (exp.wrapping_add(112) << 23) | (mant << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn parse_header(cur: &mut Cursor<'_>) -> Result<QuipHeader, LoadError> {
    let mut raw = [0u32; 16];
    for slot in &mut raw {
        *slot = cur.read_u32_le("header")?;
    }
    let kda_mask = cur.read_u32_le("kda_mask")?;
    if raw[0] != QUIP_MAGIC || (raw[1] != QUIP_VERSION && raw[1] != QUIP_VERSION_V2) {
        return Err(LoadError::InvalidMagic {
            magic: raw[0],
            version: raw[1],
        });
    }

    let version = raw[1];
    let vocab_size = raw[2];
    let d_emb = raw[3];
    let d_model = raw[4];
    let d_ff = raw[5];
    let n_unique_layers = raw[6];
    let n_loops = raw[7];
    let n_q_heads = raw[8];
    let n_kv_heads = raw[9];
    let max_seq_len = raw[10];
    let n_specials = raw[11];
    let n_mxfp4_blocks = raw[12];
    let n_fp16_params = raw[13];
    let vocab_blob_bytes = raw[14];
    let n_merges = raw[15];

    validate_header_bounds(
        vocab_size,
        d_emb,
        d_model,
        d_ff,
        n_unique_layers,
        n_loops,
        n_q_heads,
        n_kv_heads,
        max_seq_len,
        n_specials,
        vocab_blob_bytes,
        n_merges,
    )?;

    let d_head = d_model / n_q_heads;
    let d_kv = n_kv_heads * d_head;
    let n_eff_layers = n_unique_layers * n_loops;
    let mut n_kda_eff = 0u32;
    let mut n_gqa_eff = 0u32;
    let mut n_gqa_unique = 0u32;
    for i in 0..n_unique_layers {
        if (kda_mask >> i) & 1 != 0 {
            n_kda_eff += n_loops;
        } else {
            n_gqa_eff += n_loops;
            n_gqa_unique += 1;
        }
    }

    Ok(QuipHeader {
        version,
        vocab_size,
        d_emb,
        d_model,
        d_ff,
        n_unique_layers,
        n_loops,
        n_q_heads,
        n_kv_heads,
        max_seq_len,
        n_specials,
        n_mxfp4_blocks,
        n_fp16_params,
        vocab_blob_bytes,
        n_merges,
        kda_mask,
        d_head,
        d_kv,
        n_eff_layers,
        n_kda_eff,
        n_gqa_eff,
        n_gqa_unique,
    })
}

#[allow(clippy::too_many_arguments)]
fn validate_header_bounds(
    vocab_size: u32,
    d_emb: u32,
    d_model: u32,
    d_ff: u32,
    n_unique_layers: u32,
    n_loops: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    max_seq_len: u32,
    n_specials: u32,
    vocab_blob_bytes: u32,
    n_merges: u32,
) -> Result<(), LoadError> {
    if !(7..=QUIP_MAX_VOCAB).contains(&vocab_size) || n_specials > vocab_size {
        return Err(LoadError::InvalidHeader("vocab_size or n_specials"));
    }
    if d_emb == 0 || d_emb > QUIP_MAX_DIM || !d_emb.is_multiple_of(32) {
        return Err(LoadError::InvalidHeader("d_emb"));
    }
    if d_model == 0 || d_model > QUIP_MAX_DIM || !d_model.is_multiple_of(32) {
        return Err(LoadError::InvalidHeader("d_model"));
    }
    if d_ff == 0 || d_ff > QUIP_MAX_DIM || !d_ff.is_multiple_of(32) {
        return Err(LoadError::InvalidHeader("d_ff"));
    }
    if n_q_heads == 0
        || n_kv_heads == 0
        || !d_model.is_multiple_of(n_q_heads)
        || !n_q_heads.is_multiple_of(n_kv_heads)
    {
        return Err(LoadError::InvalidHeader("attention head counts"));
    }
    if n_unique_layers == 0
        || n_unique_layers > QUIP_MAX_LAYERS
        || n_loops == 0
        || n_loops > QUIP_MAX_LOOPS
        || u64::from(n_unique_layers) * u64::from(n_loops) > u64::from(QUIP_MAX_EFF_LAYERS)
    {
        return Err(LoadError::InvalidHeader("layer or loop counts"));
    }
    if max_seq_len == 0 || max_seq_len > QUIP_MAX_SEQ {
        return Err(LoadError::InvalidHeader("max_seq_len"));
    }
    if vocab_blob_bytes > QUIP_MAX_BLOB || n_merges > QUIP_MAX_MERGES {
        return Err(LoadError::InvalidHeader("vocab_blob_bytes or n_merges"));
    }
    Ok(())
}

struct ComputedLayout {
    emb_blk: usize,
    emb_proj_blk: usize,
    final_norm_off: usize,
    adaptive: Option<AdaptiveLoopLayout>,
    layers: Vec<QuipLayerLayout>,
    passes: Vec<QuipPassLayout>,
    exp_blks: u64,
    exp_fp16: u64,
}

fn compute_layout(h: &QuipHeader) -> ComputedLayout {
    let mut blk = 0u64;
    let emb_blk = blk as usize;
    blk += (u64::from(h.vocab_size) * u64::from(h.d_emb)) >> 5;
    let emb_proj_blk = blk as usize;
    blk += (u64::from(h.d_model) * u64::from(h.d_emb)) >> 5;

    let mut fp16 = 0u64;
    let mut layers = Vec::with_capacity(h.n_unique_layers as usize);
    let mut gqa_unique = 0usize;
    for i in 0..h.n_unique_layers {
        let is_kda = ((h.kda_mask >> i) & 1) != 0;
        let gqa_unique_slot = if is_kda {
            None
        } else {
            let s = gqa_unique;
            gqa_unique += 1;
            Some(s)
        };
        let wq_blk = blk as usize;
        blk += (u64::from(h.d_model) * u64::from(h.d_model)) >> 5;
        let wk_blk = blk as usize;
        blk += (u64::from(h.d_kv) * u64::from(h.d_model)) >> 5;
        let wv_blk = blk as usize;
        blk += (u64::from(h.d_kv) * u64::from(h.d_model)) >> 5;
        let wo_blk = blk as usize;
        blk += (u64::from(h.d_model) * u64::from(h.d_model)) >> 5;
        let wg_blk = blk as usize;
        blk += (u64::from(h.d_ff) * u64::from(h.d_model)) >> 5;
        let wu_blk = blk as usize;
        blk += (u64::from(h.d_ff) * u64::from(h.d_model)) >> 5;
        let wd_blk = blk as usize;
        blk += (u64::from(h.d_model) * u64::from(h.d_ff)) >> 5;

        let extra_fp16_off = fp16 as usize;
        if is_kda {
            fp16 += 4 * u64::from(h.d_model)
                + u64::from(h.d_model)
                + 3 * u64::from(h.n_q_heads) * (u64::from(h.d_model) + 1);
        } else {
            fp16 += u64::from(h.n_q_heads) * (u64::from(h.d_model) + 1);
        }
        layers.push(QuipLayerLayout {
            wq_blk,
            wk_blk,
            wv_blk,
            wo_blk,
            wg_blk,
            wu_blk,
            wd_blk,
            extra_fp16_off,
            is_kda,
            gqa_unique_slot,
        });
    }

    let mut passes = Vec::with_capacity(h.n_eff_layers as usize);
    let mut kda_slot = 0usize;
    let mut gqa_slot = 0usize;
    for p in 0..h.n_eff_layers {
        let li = (p % h.n_unique_layers) as usize;
        let (ks, gs) = if layers[li].is_kda {
            let s = kda_slot;
            kda_slot += 1;
            (Some(s), None)
        } else {
            let s = gqa_slot;
            gqa_slot += 1;
            (None, Some(s))
        };
        let norm1_off = fp16 as usize;
        fp16 += u64::from(h.d_model);
        let norm2_off = fp16 as usize;
        fp16 += u64::from(h.d_model);
        let q_norm_off = fp16 as usize;
        fp16 += u64::from(h.d_head);
        let k_norm_off = fp16 as usize;
        fp16 += u64::from(h.d_head);
        let loop_bias_off = if h.n_loops > 1 {
            let off = fp16 as usize;
            fp16 += u64::from(h.d_model);
            Some(off)
        } else {
            None
        };
        let attn_res_q_off = fp16 as usize;
        fp16 += u64::from(h.d_model);
        let mhc_p_off = fp16 as usize;
        fp16 += 1;
        let mhc_in_off = fp16 as usize;
        fp16 += 2;
        let mhc_out_off = fp16 as usize;
        fp16 += 2;
        passes.push(QuipPassLayout {
            norm1_off,
            norm2_off,
            q_norm_off,
            k_norm_off,
            loop_bias_off,
            attn_res_q_off,
            mhc_p_off,
            mhc_in_off,
            mhc_out_off,
            kda_slot: ks,
            gqa_slot: gs,
        });
    }
    let final_norm_off = fp16 as usize;
    fp16 += u64::from(h.d_model);

    let adaptive = if h.version == QUIP_VERSION_V2 {
        let k = u64::from(h.n_loops);
        let n_slots = (k * (k + 1)) / 2;
        let n_entry = (k * (k - 1)) / 2;
        let d = u64::from(h.d_model);
        let gate_w_off = fp16 as usize;
        fp16 += d * d;
        let gate_b_off = fp16 as usize;
        fp16 += d;
        let gamma_off = fp16 as usize;
        fp16 += d;
        let entry_scale_off = fp16 as usize;
        fp16 += n_entry * d;
        let entry_shift_off = fp16 as usize;
        fp16 += n_entry * d;
        let entry_hin_off = fp16 as usize;
        fp16 += n_entry * d;
        let exit_gate_off = fp16 as usize;
        fp16 += n_slots * d;
        let final_scale_off = fp16 as usize;
        fp16 += k * d;
        let final_shift_off = fp16 as usize;
        fp16 += k * d;
        Some(AdaptiveLoopLayout {
            gate_w_off,
            gate_b_off,
            gamma_off,
            entry_scale_off,
            entry_shift_off,
            entry_hin_off,
            exit_gate_off,
            final_scale_off,
            final_shift_off,
        })
    } else {
        None
    };

    ComputedLayout {
        emb_blk,
        emb_proj_blk,
        final_norm_off,
        adaptive,
        layers,
        passes,
        exp_blks: blk,
        exp_fp16: fp16,
    }
}

/// Load and validate a `.qbin` model from a byte buffer.
pub fn load_from_bytes(bytes: &[u8]) -> Result<QuipModel, LoadError> {
    let mut cur = Cursor::new(bytes);
    let header = parse_header(&mut cur)?;
    let layout = compute_layout(&header);

    if u64::from(header.n_mxfp4_blocks) != layout.exp_blks
        || u64::from(header.n_fp16_params) != layout.exp_fp16
    {
        return Err(LoadError::LayoutMismatch {
            expected_blocks: layout.exp_blks,
            expected_fp16: layout.exp_fp16,
            actual_blocks: u64::from(header.n_mxfp4_blocks),
            actual_fp16: u64::from(header.n_fp16_params),
        });
    }

    let n_blks = usize::try_from(header.n_mxfp4_blocks)
        .map_err(|_| LoadError::InvalidHeader("n_mxfp4_blocks"))?;
    let n_fp16 = usize::try_from(header.n_fp16_params)
        .map_err(|_| LoadError::InvalidHeader("n_fp16_params"))?;
    let vocab_size = header.vocab_size as usize;
    let blob_len = header.vocab_blob_bytes as usize;
    let n_merges = header.n_merges as usize;

    let nib_bytes = n_blks
        .checked_mul(16)
        .ok_or(LoadError::Truncated("mxfp4_nib"))?;
    let fp16_bytes = n_fp16
        .checked_mul(2)
        .ok_or(LoadError::Truncated("fp16_params"))?;
    let vocab_off_bytes = vocab_size
        .checked_mul(4)
        .ok_or(LoadError::Truncated("vocab_off"))?;
    let vocab_len_bytes = vocab_size
        .checked_mul(2)
        .ok_or(LoadError::Truncated("vocab_len"))?;
    let merges_bytes = n_merges
        .checked_mul(6)
        .ok_or(LoadError::Truncated("bpe_merges"))?;

    let nib_slice = cur.take_bytes(nib_bytes, "mxfp4_nib")?;
    let mut mxfp4_nib = try_vec_with_capacity(nib_bytes, "mxfp4_nib")?;
    mxfp4_nib.extend_from_slice(nib_slice);

    let exp_slice = cur.take_bytes(n_blks, "mxfp4_exp")?;
    let mut mxfp4_exp = try_vec_with_capacity(n_blks, "mxfp4_exp")?;
    mxfp4_exp.extend(exp_slice.iter().map(|&b| b as i8));

    let fp16_raw = cur.take_bytes(fp16_bytes, "fp16_params")?;
    let mut fp32_params = try_vec_with_capacity(n_fp16, "fp32_params")?;
    fp32_params.extend(
        fp16_raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| fp16_to_f32(u16::from_le_bytes(c))),
    );

    let blob_slice = cur.take_bytes(blob_len, "vocab_blob")?;
    let mut vocab_blob = try_vec_with_capacity(blob_len, "vocab_blob")?;
    vocab_blob.extend_from_slice(blob_slice);

    let off_slice = cur.take_bytes(vocab_off_bytes, "vocab_off")?;
    let mut vocab_off = try_vec_with_capacity(vocab_size, "vocab_off")?;
    vocab_off.extend(
        off_slice
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c)),
    );

    let len_slice = cur.take_bytes(vocab_len_bytes, "vocab_len")?;
    let mut vocab_len = try_vec_with_capacity(vocab_size, "vocab_len")?;
    vocab_len.extend(
        len_slice
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c)),
    );

    let b2t_raw = cur.take_bytes(128 * 2, "byte_to_tok")?;
    let mut byte_to_tok = [0i16; 128];
    for (dst, &c) in byte_to_tok
        .iter_mut()
        .zip(b2t_raw.as_chunks::<2>().0.iter())
    {
        *dst = i16::from_le_bytes(c);
    }

    let merges_raw = cur.take_bytes(merges_bytes, "bpe_merges")?;
    let mut bpe_merges = try_vec_with_capacity(n_merges, "bpe_merges")?;
    for c in merges_raw.as_chunks::<6>().0 {
        bpe_merges.push([
            u16::from_le_bytes([c[0], c[1]]),
            u16::from_le_bytes([c[2], c[3]]),
            u16::from_le_bytes([c[4], c[5]]),
        ]);
    }

    if !cur.is_eof() {
        return Err(LoadError::TrailingBytes);
    }

    validate_tables(&header, &vocab_off, &vocab_len, &byte_to_tok, &bpe_merges)?;

    let mut merge_lookup = HashMap::new();
    merge_lookup
        .try_reserve(n_merges)
        .map_err(|_| LoadError::OutOfMemory {
            what: "merge_lookup",
        })?;
    for (rank, &[a, b, merged]) in bpe_merges.iter().enumerate() {
        merge_lookup.entry((a, b)).or_insert((rank, merged));
    }

    Ok(QuipModel {
        header,
        mxfp4_nib,
        mxfp4_exp,
        fp32_params,
        vocab_blob,
        vocab_off,
        vocab_len,
        byte_to_tok,
        bpe_merges,
        merge_lookup,
        emb_blk: layout.emb_blk,
        emb_proj_blk: layout.emb_proj_blk,
        final_norm_off: layout.final_norm_off,
        adaptive: layout.adaptive,
        layers: layout.layers,
        passes: layout.passes,
    })
}

fn validate_tables(
    h: &QuipHeader,
    vocab_off: &[u32],
    vocab_len: &[u16],
    byte_to_tok: &[i16; 128],
    bpe_merges: &[[u16; 3]],
) -> Result<(), LoadError> {
    let blob_bytes = u64::from(h.vocab_blob_bytes);
    for (i, (&off, &len)) in vocab_off.iter().zip(vocab_len.iter()).enumerate() {
        if u64::from(off) + u64::from(len) > blob_bytes {
            return Err(LoadError::VocabOutOfBounds { token_id: i });
        }
    }
    let vocab_i32 = h.vocab_size as i32;
    for (b, &tid) in byte_to_tok.iter().enumerate() {
        if i32::from(tid) < -1 || i32::from(tid) >= vocab_i32 {
            return Err(LoadError::ByteMapOutOfBounds {
                byte: b,
                tok_id: tid,
            });
        }
    }
    let vocab_limit = h.vocab_size;
    for (rank, &[a, b, m]) in bpe_merges.iter().enumerate() {
        if u32::from(a) >= vocab_limit || u32::from(b) >= vocab_limit || u32::from(m) >= vocab_limit
        {
            return Err(LoadError::MergeOutOfBounds { rank });
        }
    }
    Ok(())
}

/// Read a `.qbin` file into memory using fallible reservations so OOM returns an error.
fn read_file_fallible(path: &Path) -> Result<Vec<u8>, LoadError> {
    let mut file = File::open(path)?;
    let hint = file.metadata().ok().map(|m| m.len()).unwrap_or(0);
    let cap = usize::try_from(hint).map_err(|_| LoadError::OutOfMemory { what: "model file" })?;
    let mut bytes = try_vec_with_capacity(cap, "model file")?;
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        bytes
            .try_reserve(n)
            .map_err(|_| LoadError::OutOfMemory { what: "model file" })?;
        bytes.extend_from_slice(&chunk[..n]);
    }
    Ok(bytes)
}

/// Load and validate a `.qbin` model from a file path.
pub fn load_model(path: impl AsRef<Path>) -> Result<QuipModel, LoadError> {
    let bytes = read_file_fallible(path.as_ref())?;
    load_from_bytes(&bytes)
}

#[cfg(test)]
mod tests {
    use super::fp16_to_f32;

    #[test]
    fn fp16_conversions_match_ieee754() {
        assert_eq!(fp16_to_f32(0x0000), 0.0);
        assert!(fp16_to_f32(0x8000).is_sign_negative() && fp16_to_f32(0x8000) == 0.0);
        assert_eq!(fp16_to_f32(0x3C00), 1.0);
        assert_eq!(fp16_to_f32(0xBC00), -1.0);
        assert_eq!(fp16_to_f32(0x4000), 2.0);
        assert!((fp16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
        assert!(fp16_to_f32(0x7C00).is_infinite());
        assert!(fp16_to_f32(0x7E00).is_nan());
    }
}
