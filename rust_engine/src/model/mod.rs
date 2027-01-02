// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Public exports for `.qbin` model types and loader.

mod format;
mod loader;

pub use format::{
    AdaptiveLoopLayout, QUIP_MAGIC, QUIP_MAX_BLOB, QUIP_MAX_DIM, QUIP_MAX_EFF_LAYERS,
    QUIP_MAX_LAYERS, QUIP_MAX_LOOPS, QUIP_MAX_MERGES, QUIP_MAX_SEQ, QUIP_MAX_STATE_BYTES,
    QUIP_MAX_VOCAB, QUIP_TOK_ASST, QUIP_TOK_BOS, QUIP_TOK_END, QUIP_TOK_PAD, QUIP_TOK_RES,
    QUIP_TOK_TOOL, QUIP_TOK_USER, QUIP_VERSION, QUIP_VERSION_V2, QuipHeader, QuipLayerLayout,
    QuipModel, QuipPassLayout,
};
pub use loader::{fp16_to_f32, load_from_bytes, load_model};
