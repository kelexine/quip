// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Integration tests verifying C11 parity, malformed .qbin rejection, and C-ABI FFI safety.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;

use quip_engine::chat::{QuipChat, QuipChatConfig, QuipChatStatus};
use quip_engine::engine::{QuipState, bpe_encode, sample, step};
use quip_engine::error::LoadError;
use quip_engine::ffi::{
    QuipFfiCallbacks, quip_ffi_calc, quip_ffi_chat_cancel, quip_ffi_chat_close,
    quip_ffi_chat_default_config, quip_ffi_chat_open, quip_ffi_chat_reset, quip_ffi_chat_turn,
    quip_ffi_session_stats, quip_ffi_simd_name, quip_ffi_state_bytes,
};
use quip_engine::metrics::{QuipSessionStats, QuipTurnStats};
use quip_engine::model::{
    QUIP_MAGIC, QUIP_TOK_END, QUIP_VERSION, QUIP_VERSION_V2, QuipModel, load_from_bytes,
};
use quip_engine::tools::QuipToolKind;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("rust_engine has parent dir")
        .to_path_buf()
}

fn real_qbin_path() -> PathBuf {
    if let Ok(p) = std::env::var("QUIP_TEST_QBIN") {
        return PathBuf::from(p);
    }
    let artifacts = repo_root().join("artifacts");
    let mut candidates: Vec<((u32, u32, u32), String, PathBuf)> = std::fs::read_dir(&artifacts)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let rest = name.strip_prefix('v')?;
            let qbin = e.path().join("quip-1m.qbin");
            if !qbin.is_file() {
                return None;
            }
            let mut parts = rest.split('.').map(|s| s.parse::<u32>().unwrap_or(0));
            let key = (
                parts.next().unwrap_or(0),
                parts.next().unwrap_or(0),
                parts.next().unwrap_or(0),
            );
            Some((key, name, qbin))
        })
        .collect();
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    candidates
        .pop()
        .map(|(_, _, p)| p)
        .unwrap_or_else(|| artifacts.join("v0.8.0/quip-1m.qbin"))
}

fn c_binary_path() -> PathBuf {
    repo_root().join("c_engine/quip")
}

struct SynthSpec {
    version: u32,
    d_model: u32,
    d_ff: u32,
    n_unique_layers: u32,
    n_loops: u32,
    n_q_heads: u32,
    n_kv_heads: u32,
    max_seq_len: u32,
    kda_mask: u32,
}

/// Build a valid self-contained `.qbin` with caller-chosen version and dimensions.
fn build_synthetic_qbin_with(spec: SynthSpec) -> Vec<u8> {
    let SynthSpec {
        version,
        d_model,
        d_ff,
        n_unique_layers,
        n_loops,
        n_q_heads,
        n_kv_heads,
        max_seq_len,
        kda_mask,
    } = spec;
    let vocab_size: u32 = 128;
    let d_emb: u32 = 32;
    let n_specials: u32 = 7;

    let d_head = d_model / n_q_heads;
    let d_kv = n_kv_heads * d_head;
    let n_eff_layers = n_unique_layers * n_loops;

    // Exact block count matching loader::compute_layout
    let mut n_blks: u32 = (vocab_size * d_emb) / 32 + (d_model * d_emb) / 32;
    let mut n_fp16: u32 = 0;
    for i in 0..n_unique_layers {
        n_blks += (d_model * d_model) / 32
            + (d_kv * d_model) / 32
            + (d_kv * d_model) / 32
            + (d_model * d_model) / 32
            + (d_ff * d_model) / 32
            + (d_ff * d_model) / 32
            + (d_model * d_ff) / 32;
        if ((kda_mask >> i) & 1) != 0 {
            n_fp16 += 4 * d_model + d_model + 3 * n_q_heads * (d_model + 1);
        } else {
            n_fp16 += n_q_heads * (d_model + 1);
        }
    }
    for _ in 0..n_eff_layers {
        let loop_bias = if n_loops > 1 { d_model } else { 0 };
        n_fp16 += d_model + d_model + d_head + d_head + loop_bias + d_model + 1 + 2 + 2;
    }
    n_fp16 += d_model; // final_norm
    if version == QUIP_VERSION_V2 {
        let n_slots = (n_loops * (n_loops + 1)) / 2;
        let n_entry = (n_loops * (n_loops - 1)) / 2;
        n_fp16 += d_model * d_model
            + 2 * d_model
            + 3 * n_entry * d_model
            + n_slots * d_model
            + 2 * n_loops * d_model;
    }

    // Vocab: 7 specials + printable ASCII + padding tokens
    let specials = [
        "<|pad|>", "<|bos|>", "<|e|>", "<|u|>", "<|a|>", "<|t|>", "<|r|>",
    ];
    let mut vocab_blob = Vec::<u8>::new();
    let mut vocab_off = Vec::<u32>::with_capacity(vocab_size as usize);
    let mut vocab_len = Vec::<u16>::with_capacity(vocab_size as usize);
    let mut byte_to_tok = [-1i16; 128];

    for sp in specials {
        vocab_off.push(vocab_blob.len() as u32);
        vocab_len.push(sp.len() as u16);
        vocab_blob.extend_from_slice(sp.as_bytes());
    }
    for b in 32u8..127u8 {
        let tid = vocab_off.len() as i16;
        byte_to_tok[b as usize] = tid;
        vocab_off.push(vocab_blob.len() as u32);
        vocab_len.push(1);
        vocab_blob.push(b);
    }
    // Add one multi-char merged token ("hi") for BPE merge testing
    let hi_tid = vocab_off.len() as u16;
    vocab_off.push(vocab_blob.len() as u32);
    vocab_len.push(2);
    vocab_blob.extend_from_slice(b"hi");
    while vocab_off.len() < vocab_size as usize {
        vocab_off.push(vocab_blob.len() as u32);
        vocab_len.push(1);
        vocab_blob.push(b'?');
    }
    let merges: [[u16; 3]; 1] = [[
        byte_to_tok[b'h' as usize] as u16,
        byte_to_tok[b'i' as usize] as u16,
        hi_tid,
    ]];

    let mut buf = Vec::new();
    let hdr = [
        QUIP_MAGIC,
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
        n_blks,
        n_fp16,
        vocab_blob.len() as u32,
        merges.len() as u32,
        kda_mask,
    ];
    for w in hdr {
        buf.extend_from_slice(&w.to_le_bytes());
    }
    // Deterministic non-zero MXFP4 nibbles & exponents
    let mut rng = 0x9E37_79B9u32;
    for _ in 0..(n_blks as usize * 16) {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        buf.push((rng >> 24) as u8);
    }
    for i in 0..(n_blks as usize) {
        buf.push((-3i8 + (i % 3) as i8) as u8);
    }
    // FP16 params: 0x3C00 = 1.0f16 (safe for norms/gates)
    for i in 0..(n_fp16 as usize) {
        let h: u16 = if i % 5 == 0 { 0x3800 } else { 0x3C00 };
        buf.extend_from_slice(&h.to_le_bytes());
    }
    buf.extend_from_slice(&vocab_blob);
    for off in vocab_off {
        buf.extend_from_slice(&off.to_le_bytes());
    }
    for len in vocab_len {
        buf.extend_from_slice(&len.to_le_bytes());
    }
    for b2t in byte_to_tok {
        buf.extend_from_slice(&b2t.to_le_bytes());
    }
    for m in merges {
        for x in m {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    buf
}

/// Build a tiny, valid self-contained `.qbin` (2 unique layers: 1 KDA + 1 GQA, 2 loops = 4 passes)
/// so malformed-file fuzz tests, FFI tests, and C-vs-Rust parity always execute in CI.
fn build_synthetic_qbin() -> Vec<u8> {
    build_synthetic_qbin_with(SynthSpec {
        version: QUIP_VERSION,
        d_model: 32,
        d_ff: 32,
        n_unique_layers: 2,
        n_loops: 2,
        n_q_heads: 2,
        n_kv_heads: 2,
        max_seq_len: 64,
        kda_mask: 0b01,
    })
}

fn check_c_parity_on_qbin(qbin: &Path, c_bin: &Path, prompts: &[&str]) {
    let mut chat = QuipChat::open(qbin, QuipChatConfig::with_seed(1)).expect("load qbin");
    for prompt in prompts {
        let out = Command::new(c_bin)
            .args(["-m", qbin.to_str().unwrap(), "-P", prompt, "-n", "12"])
            .output()
            .expect("run c_engine parity");
        assert!(out.status.success(), "c_engine parity failed");
        let stdout = String::from_utf8(out.stdout).expect("utf8 stdout");

        let mut c_bpe: Vec<usize> = Vec::new();
        let mut c_logits: Vec<f32> = Vec::new();
        let mut c_greedy: Vec<usize> = Vec::new();
        for line in stdout.lines() {
            if let Some(rest) = line.strip_prefix("BPE:") {
                c_bpe = rest
                    .split_whitespace()
                    .map(|s| s.parse().unwrap())
                    .collect();
            } else if let Some(rest) = line.strip_prefix("LOGITS:") {
                c_logits = rest
                    .split_whitespace()
                    .map(|s| s.parse().unwrap())
                    .collect();
            } else if let Some(rest) = line.strip_prefix("GREEDY:") {
                c_greedy = rest
                    .split_whitespace()
                    .map(|s| s.parse().unwrap())
                    .collect();
            }
        }

        let r_bpe = bpe_encode(&chat.model, prompt, 512);
        assert_eq!(r_bpe, c_bpe, "BPE mismatch on {prompt:?}");

        chat.state.reset(1);
        for &id in &r_bpe {
            step(&mut chat.state, &chat.model, id);
        }
        let max_err = c_logits
            .iter()
            .zip(chat.state.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "logit max_err={max_err} too large on {prompt:?}: C={c_logits:?} vs RS={:?}",
            &chat.state.logits[..c_logits.len()]
        );

        let mut r_greedy = Vec::new();
        for _ in 0..12 {
            let tok = sample(&mut chat.state, &[], 0.0, 1.0, 1.0);
            r_greedy.push(tok);
            if tok == QUIP_TOK_END {
                break;
            }
            step(&mut chat.state, &chat.model, tok);
        }
        assert_eq!(r_greedy, c_greedy, "greedy mismatch on {prompt:?}");
    }
}

#[test]
fn c_engine_exact_parity_on_synthetic_and_real_qbin() {
    let c_bin = c_binary_path();
    let synth_path =
        std::env::temp_dir().join(format!("quip_synth_parity_{}.qbin", std::process::id()));
    std::fs::write(&synth_path, build_synthetic_qbin()).expect("write synthetic qbin");
    if c_bin.exists() {
        check_c_parity_on_qbin(
            &synth_path,
            &c_bin,
            &["<|u|>hi there<|a|>", "<|u|>what is 47*83?<|a|>"],
        );
    }
    let _ = std::fs::remove_file(&synth_path);

    let qbin = real_qbin_path();
    if qbin.exists() && c_bin.exists() {
        check_c_parity_on_qbin(
            &qbin,
            &c_bin,
            &[
                "<|u|>what is 47 times 83?<|a|>",
                "<|u|>what is -12 + 30?<|a|><|t|>calc -12+30<|r|>18<|a|>",
                "<|u|>Hello! How's it going?<|a|>",
                "<|u|>set a timer for 5 minutes<|a|>",
            ],
        );
    }
}

#[test]
fn malformed_qbin_rejected_safely() {
    let good = build_synthetic_qbin();
    let model = load_from_bytes(&good).expect("synthetic qbin loads");
    let h = model.header;

    let patch_u32 = |buf: &mut [u8], idx: usize, val: u32| {
        buf[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
    };

    // 1. Bad magic
    let mut b = good.clone();
    patch_u32(&mut b, 0, 0xDEAD_BEEF);
    assert!(load_from_bytes(&b).is_err());

    // 2. n_loops = 20 (layout mismatch / loop bound)
    let mut b = good.clone();
    patch_u32(&mut b, 7, 20);
    assert!(load_from_bytes(&b).is_err());

    // 3. Wrong MXFP4 block count
    let mut b = good.clone();
    patch_u32(&mut b, 12, h.n_mxfp4_blocks + 1);
    assert!(load_from_bytes(&b).is_err());

    // 4. Truncated file
    assert!(load_from_bytes(&good[..good.len() - 10]).is_err());

    // 5. Trailing extra byte
    let mut b = good.clone();
    b.push(0);
    assert!(load_from_bytes(&b).is_err());

    // 6. Out-of-bounds vocab_off
    let vocab_off_pos = 68
        + (h.n_mxfp4_blocks as usize) * 16
        + (h.n_mxfp4_blocks as usize)
        + (h.n_fp16_params as usize) * 2
        + (h.vocab_blob_bytes as usize);
    let mut b = good.clone();
    b[vocab_off_pos..vocab_off_pos + 4].copy_from_slice(&(h.vocab_blob_bytes + 999).to_le_bytes());
    assert!(load_from_bytes(&b).is_err());

    // 7. Out-of-bounds byte_to_tok
    let b2t_pos = vocab_off_pos + (h.vocab_size as usize) * 4 + (h.vocab_size as usize) * 2;
    let mut b = good.clone();
    b[b2t_pos + 65 * 2..b2t_pos + 65 * 2 + 2]
        .copy_from_slice(&((h.vocab_size + 5) as i16).to_le_bytes());
    assert!(load_from_bytes(&b).is_err());

    // 8. Out-of-bounds BPE merge id
    assert!(h.n_merges > 0);
    let merges_pos = b2t_pos + 128 * 2;
    let mut b = good.clone();
    b[merges_pos..merges_pos + 2].copy_from_slice(&((h.vocab_size + 1) as u16).to_le_bytes());
    assert!(load_from_bytes(&b).is_err());
}

#[test]
fn ffi_round_trip_cancel_and_null_safety() {
    let synth_path =
        std::env::temp_dir().join(format!("quip_synth_ffi_{}.qbin", std::process::id()));
    std::fs::write(&synth_path, build_synthetic_qbin()).expect("write synthetic qbin");

    // SAFETY: exercising C-ABI with valid pointers and intentional null probes.
    unsafe {
        let simd = CStr::from_ptr(quip_ffi_simd_name()).to_str().unwrap();
        assert!(matches!(simd, "AVX2" | "NEON" | "SCALAR"));

        let mut val = 0i64;
        assert_eq!(quip_ffi_calc(c"(10+5)*4".as_ptr(), &mut val), 1);
        assert_eq!(val, 60);
        assert_eq!(quip_ffi_calc(std::ptr::null(), &mut val), 0);
        assert_eq!(quip_ffi_state_bytes(std::ptr::null()), 0);
        quip_ffi_chat_cancel(std::ptr::null());
        quip_ffi_chat_close(std::ptr::null_mut());

        let path_c = CString::new(synth_path.to_str().unwrap()).unwrap();
        let mut cfg = quip_ffi_chat_default_config(42);
        assert_eq!(cfg.n_loops, 0);
        assert_eq!(cfg.last_loop_kv, 0);
        cfg.temperature = 0.0;
        cfg.max_new = 8;

        // Invalid n_loops values must fail cleanly (return null).
        let mut bad_cfg = cfg;
        bad_cfg.n_loops = -1;
        assert!(quip_ffi_chat_open(path_c.as_ptr(), &bad_cfg).is_null());
        bad_cfg.n_loops = 99;
        assert!(quip_ffi_chat_open(path_c.as_ptr(), &bad_cfg).is_null());

        let handle = quip_ffi_chat_open(path_c.as_ptr(), &cfg);
        assert!(!handle.is_null());
        let full_state = quip_ffi_state_bytes(handle);
        assert!(full_state > 0);

        // Legacy v1 models must reject reduced n_loops overrides (< model.n_loops).
        let mut reduced_cfg = cfg;
        reduced_cfg.n_loops = 1;
        assert!(quip_ffi_chat_open(path_c.as_ptr(), &reduced_cfg).is_null());

        // Adaptive v2 models must accept n_loops=1 override cleanly.
        let v2_path = std::env::temp_dir().join("quip_rust_ffi_synth_v2.qbin");
        std::fs::write(
            &v2_path,
            build_synthetic_qbin_with(SynthSpec {
                version: QUIP_VERSION_V2,
                d_model: 32,
                d_ff: 32,
                n_unique_layers: 2,
                n_loops: 2,
                n_q_heads: 2,
                n_kv_heads: 2,
                max_seq_len: 64,
                kda_mask: 0b01,
            }),
        )
        .unwrap();
        let v2_path_c = CString::new(v2_path.to_str().unwrap()).unwrap();
        let h_v2_full = quip_ffi_chat_open(v2_path_c.as_ptr(), &cfg);
        assert!(!h_v2_full.is_null());
        let v2_full_state = quip_ffi_state_bytes(h_v2_full);
        quip_ffi_chat_close(h_v2_full);
        let h_loop1 = quip_ffi_chat_open(v2_path_c.as_ptr(), &reduced_cfg);
        assert!(!h_loop1.is_null());
        assert_eq!(quip_ffi_state_bytes(h_loop1), v2_full_state);
        let mut loop1_stats = QuipTurnStats::default();
        assert_eq!(
            quip_ffi_chat_turn(h_loop1, c"hi there".as_ptr(), std::ptr::null(), &mut loop1_stats),
            QuipChatStatus::Ok
        );
        assert!(loop1_stats.prompt_tokens > 0);
        quip_ffi_chat_close(h_loop1);
        let _ = std::fs::remove_file(&v2_path);

        let mut shared_kv_cfg = cfg;
        shared_kv_cfg.last_loop_kv = 1;
        let h_shared_kv = quip_ffi_chat_open(path_c.as_ptr(), &shared_kv_cfg);
        assert!(!h_shared_kv.is_null());
        assert!(quip_ffi_state_bytes(h_shared_kv) < full_state);
        quip_ffi_chat_close(h_shared_kv);

        struct Collector {
            text: String,
            tools: usize,
            cancel_handle: *const quip_engine::ffi::QuipFfiHandle,
        }
        unsafe extern "C" fn on_tok(piece: *const c_char, user: *mut c_void) {
            let col = unsafe { &mut *(user.cast::<Collector>()) };
            let s = unsafe { CStr::from_ptr(piece) }.to_str().unwrap_or("");
            col.text.push_str(s);
            if !col.cancel_handle.is_null() {
                unsafe { quip_ffi_chat_cancel(col.cancel_handle) };
            }
        }
        unsafe extern "C" fn on_tool(
            _kind: QuipToolKind,
            _arg: *const c_char,
            _res: *const c_char,
            user: *mut c_void,
        ) {
            let col = unsafe { &mut *(user.cast::<Collector>()) };
            col.tools += 1;
        }

        let mut col = Collector {
            text: String::new(),
            tools: 0,
            cancel_handle: std::ptr::null(),
        };
        let cb = QuipFfiCallbacks {
            on_token: Some(on_tok),
            on_tool: Some(on_tool),
            on_timer: None,
            on_cancel_timer: None,
            fixed_hour: 14,
            fixed_min: 30,
            user: (&raw mut col).cast::<c_void>(),
        };
        let mut turn_stats = QuipTurnStats::default();
        let st = quip_ffi_chat_turn(handle, c"hi there".as_ptr(), &cb, &mut turn_stats);
        assert_eq!(st, QuipChatStatus::Ok);
        assert!(turn_stats.prompt_tokens > 0);

        // Verify cooperative cancellation from inside a callback does not UB or run past max_new
        col.cancel_handle = handle;
        let mut cancel_stats = QuipTurnStats::default();
        let st2 = quip_ffi_chat_turn(handle, c"hi again".as_ptr(), &cb, &mut cancel_stats);
        assert!(matches!(
            st2,
            QuipChatStatus::Ok | QuipChatStatus::OkAfterReset
        ));
        assert!(cancel_stats.decode_steps <= 1);

        // Verify a cancel issued *before* quip_ffi_chat_turn is honored and cleared on exit.
        col.cancel_handle = std::ptr::null();
        col.text.clear();
        quip_ffi_chat_cancel(handle);
        let mut pre_cancel_stats = QuipTurnStats::default();
        let st3 = quip_ffi_chat_turn(
            handle,
            c"should cancel".as_ptr(),
            &cb,
            &mut pre_cancel_stats,
        );
        assert_eq!(st3, QuipChatStatus::Ok);
        assert_eq!(pre_cancel_stats.prompt_tokens, 0);
        assert_eq!(pre_cancel_stats.decode_steps, 0);
        assert!(col.text.is_empty());

        // Subsequent turn after exit drop guard must run normally.
        let mut after_stats = QuipTurnStats::default();
        let st4 = quip_ffi_chat_turn(handle, c"hi after".as_ptr(), &cb, &mut after_stats);
        assert!(matches!(
            st4,
            QuipChatStatus::Ok | QuipChatStatus::OkAfterReset
        ));
        assert!(after_stats.prompt_tokens > 0);

        let mut sess = QuipSessionStats::default();
        assert_eq!(quip_ffi_session_stats(handle, &mut sess), 1);
        assert_eq!(sess.turns, 3);

        quip_ffi_chat_reset(handle);
        quip_ffi_chat_close(handle);
    }
    let _ = std::fs::remove_file(&synth_path);
}

#[test]
fn oversized_state_qbin_rejected_without_abort() {
    // 4 unique GQA layers * 32 loops = 128 GQA passes, d_model=128, max_seq=8192 -> ~1 GiB KV cache
    // packed inside a ~250 KiB valid .qbin file (both v1 and v2).
    for version in [QUIP_VERSION, QUIP_VERSION_V2] {
        let bytes = build_synthetic_qbin_with(SynthSpec {
            version,
            d_model: 128,
            d_ff: 128,
            n_unique_layers: 4,
            n_loops: 32,
            n_q_heads: 4,
            n_kv_heads: 4,
            max_seq_len: 8192,
            kda_mask: 0,
        });
        let model = load_from_bytes(&bytes).expect("crafted valid weights load");
        assert!(matches!(
            QuipState::new(&model, 0, 1),
            Err(LoadError::StateTooLarge { .. })
        ));
        assert!(matches!(
            QuipChat::from_model(model, QuipChatConfig::with_seed(1)),
            Err(LoadError::StateTooLarge { .. })
        ));

        let path = std::env::temp_dir().join(format!(
            "quip_oversized_v{version}_{}.qbin",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).expect("write oversized qbin");
        let path_c = CString::new(path.to_str().unwrap()).unwrap();
        // SAFETY: valid NUL-terminated path, null cfg uses defaults.
        let handle = unsafe { quip_ffi_chat_open(path_c.as_ptr(), std::ptr::null()) };
        assert!(handle.is_null(), "FFI open must return null, never abort");
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn model_loads_with_expected_param_count() {
    let synth = load_from_bytes(&build_synthetic_qbin()).expect("load synthetic model");
    assert!(synth.header.total_params() > 0);

    let qbin = real_qbin_path();
    if qbin.exists() {
        let m = QuipModel::load(&qbin).expect("load real model");
        let expected = if m.header.version == QUIP_VERSION_V2 {
            1_036_336
        } else {
            1_008_116
        };
        assert_eq!(m.header.total_params(), expected);
    }
}
