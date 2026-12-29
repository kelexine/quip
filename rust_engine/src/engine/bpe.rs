// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Byte-level BPE encoder and token decoder matching c_engine/quip_engine.c and HF tokenizers.

use crate::model::QuipModel;

fn is_ascii_alpha(c: u8) -> bool {
    c.is_ascii_alphabetic()
}

fn is_ascii_digit(c: u8) -> bool {
    c.is_ascii_digit()
}

fn is_ascii_punct(c: u8) -> bool {
    (33..=126).contains(&c) && !is_ascii_alpha(c) && !is_ascii_digit(c)
}

fn match_special(model: &QuipModel, s: &[u8]) -> Option<(usize, usize)> {
    if s.len() < 2 || s[0] != b'<' || s[1] != b'|' {
        return None;
    }
    let limit = (model.header.n_specials as usize).min(model.header.vocab_size as usize);
    for t in 0..limit {
        let tok_bytes = model.token_bytes(t);
        if !tok_bytes.is_empty() && s.starts_with(tok_bytes) {
            return Some((t, tok_bytes.len()));
        }
    }
    None
}

fn bpe_encode_chunk(model: &QuipModel, chunk: &[u8], out: &mut Vec<usize>, max_out: usize) {
    let mut toks = [0u16; 256];
    let mut n = 0usize;
    for &c in chunk {
        if n >= 256 {
            break;
        }
        if c < 128 {
            let tid = model.byte_to_tok[c as usize];
            if tid >= 0 {
                toks[n] = tid as u16;
                n += 1;
            }
        }
    }
    while n >= 2 {
        let mut best_rank = model.header.n_merges as usize;
        let mut best_pos: Option<usize> = None;
        let mut best_merged = 0u16;
        for i in 0..(n - 1) {
            if let Some(&(rank, merged)) = model.merge_lookup.get(&(toks[i], toks[i + 1]))
                && rank < best_rank
            {
                best_rank = rank;
                best_pos = Some(i);
                best_merged = merged;
            }
        }
        let Some(pos) = best_pos else {
            break;
        };
        toks[pos] = best_merged;
        toks.copy_within((pos + 2)..n, pos + 1);
        n -= 1;
    }
    for &t in &toks[..n] {
        if out.len() >= max_out {
            break;
        }
        out.push(usize::from(t));
    }
}

fn bpe_encode_impl(
    model: &QuipModel,
    text: &str,
    max_out: usize,
    allow_specials: bool,
) -> Vec<usize> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut p = 0usize;

    while p < bytes.len() && out.len() < max_out {
        if allow_specials && let Some((sp_tok, sp_len)) = match_special(model, &bytes[p..]) {
            out.push(sp_tok);
            p += sp_len;
            continue;
        }
        if is_ascii_digit(bytes[p]) {
            let tid = model.byte_to_tok[bytes[p] as usize];
            if tid >= 0 {
                out.push(tid as usize);
            }
            p += 1;
            continue;
        }
        if bytes[p] == b'\'' && p + 1 < bytes.len() {
            let c1 = bytes[p + 1].to_ascii_lowercase();
            let c2 = if p + 2 < bytes.len() {
                bytes[p + 2].to_ascii_lowercase()
            } else {
                0
            };
            let clen = match (c1, c2) {
                (b's' | b't' | b'm' | b'd', _) => 2,
                (b'r', b'e') | (b'v', b'e') | (b'l', b'l') => 3,
                _ => 0,
            };
            if clen > 0 {
                bpe_encode_chunk(model, &bytes[p..p + clen], &mut out, max_out);
                p += clen;
                continue;
            }
        }

        let start = p;
        if bytes[p] == b' '
            && p + 1 < bytes.len()
            && !is_ascii_digit(bytes[p + 1])
            && !(bytes[p + 1] == b'<' && p + 2 < bytes.len() && bytes[p + 2] == b'|')
        {
            if is_ascii_alpha(bytes[p + 1]) {
                p += 2;
                while p < bytes.len() && is_ascii_alpha(bytes[p]) {
                    p += 1;
                }
            } else if is_ascii_punct(bytes[p + 1]) {
                p += 2;
                while p < bytes.len()
                    && is_ascii_punct(bytes[p])
                    && !(bytes[p] == b'<' && p + 1 < bytes.len() && bytes[p + 1] == b'|')
                {
                    p += 1;
                }
            } else {
                p += 1;
                while p + 1 < bytes.len() && bytes[p] == b' ' && bytes[p + 1] == b' ' {
                    p += 1;
                }
            }
        } else if is_ascii_alpha(bytes[p]) {
            p += 1;
            while p < bytes.len() && is_ascii_alpha(bytes[p]) {
                p += 1;
            }
        } else if is_ascii_punct(bytes[p]) {
            p += 1;
            while p < bytes.len()
                && is_ascii_punct(bytes[p])
                && !(bytes[p] == b'<' && p + 1 < bytes.len() && bytes[p + 1] == b'|')
            {
                p += 1;
            }
        } else {
            p += 1;
        }
        bpe_encode_chunk(model, &bytes[start..p], &mut out, max_out);
    }

    out
}

/// Encode ASCII text (including special tokens `<|...|>` and GPT-style contractions) into BPE IDs.
#[must_use]
pub fn bpe_encode(model: &QuipModel, text: &str, max_out: usize) -> Vec<usize> {
    bpe_encode_impl(model, text, max_out, true)
}

/// Encode untrusted user text as literal ASCII without matching `<|...|>` special control tokens.
#[must_use]
pub fn bpe_encode_plain(model: &QuipModel, text: &str, max_out: usize) -> Vec<usize> {
    bpe_encode_impl(model, text, max_out, false)
}

/// Decode a single token ID into its UTF-8 string slice (lossy if non-UTF-8).
#[must_use]
pub fn tok_str(model: &QuipModel, tok_id: usize) -> std::borrow::Cow<'_, str> {
    String::from_utf8_lossy(model.token_bytes(tok_id))
}
