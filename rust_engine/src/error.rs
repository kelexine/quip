// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Typed error definitions for Quip-1M model loading and execution.

use thiserror::Error;

/// Errors returned while loading and validating a `.qbin` model file.
#[derive(Debug, Error)]
pub enum LoadError {
    #[error("failed to read model file: {0}")]
    Io(#[from] std::io::Error),
    #[error("truncated .qbin file while reading {0}")]
    Truncated(&'static str),
    #[error("invalid .qbin header: magic=0x{magic:08x}, version={version}")]
    InvalidMagic { magic: u32, version: u32 },
    #[error("invalid model dimensions or bounds in header: {0}")]
    InvalidHeader(&'static str),
    #[error(
        "layout mismatch: expected {expected_blocks} MXFP4 blocks and {expected_fp16} FP16 params, got {actual_blocks} and {actual_fp16}"
    )]
    LayoutMismatch {
        expected_blocks: u64,
        expected_fp16: u64,
        actual_blocks: u64,
        actual_fp16: u64,
    },
    #[error("unexpected trailing bytes at end of .qbin file")]
    TrailingBytes,
    #[error("vocab slice out of bounds for token {token_id}")]
    VocabOutOfBounds { token_id: usize },
    #[error("byte_to_tok[{byte}] = {tok_id} out of vocab range")]
    ByteMapOutOfBounds { byte: usize, tok_id: i16 },
    #[error("BPE merge {rank} references out-of-range token id")]
    MergeOutOfBounds { rank: usize },
}

/// Top-level error type for the `quip-engine` library.
#[derive(Debug, Error)]
pub enum QuipError {
    #[error(transparent)]
    Load(#[from] LoadError),
}
