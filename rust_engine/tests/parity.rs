// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Integration tests verifying C11 parity, malformed .qbin rejection, and C-ABI FFI safety.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;
use std::process::Command;

use quip_engine::chat::{QuipChat, QuipChatConfig, QuipChatStatus};
use quip_engine::engine::{bpe_encode, sample, step};
use quip_engine::ffi::{
    QuipFfiCallbacks, quip_ffi_calc, quip_ffi_chat_close, quip_ffi_chat_default_config,
    quip_ffi_chat_open, quip_ffi_chat_reset, quip_ffi_chat_turn, quip_ffi_session_stats,
    quip_ffi_simd_name, quip_ffi_state_bytes,
};
use quip_engine::metrics::{QuipSessionStats, QuipTurnStats};
use quip_engine::model::{QUIP_TOK_END, QuipModel, load_from_bytes};
use quip_engine::tools::QuipToolKind;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("rust_engine has parent dir")
        .to_path_buf()
}

fn real_qbin_path() -> PathBuf {
    repo_root().join("artifacts/v0.2.0/quip-1m.qbin")
}

fn c_binary_path() -> PathBuf {
    repo_root().join("c_engine/quip")
}

#[test]
fn c_engine_exact_parity_on_real_qbin() {
    let qbin = real_qbin_path();
    let c_bin = c_binary_path();
    if !qbin.exists() || !c_bin.exists() {
        return;
    }

    let mut chat = QuipChat::open(&qbin, QuipChatConfig::with_seed(1)).expect("load real qbin");
    let prompts = [
        "<|u|>what is 47 times 83?<|a|>",
        "<|u|>what is -12 + 30?<|a|><|t|>calc -12+30<|r|>18<|a|>",
        "<|u|>Hello! How's it going?<|a|>",
        "<|u|>set a timer for 5 minutes<|a|>",
    ];

    for prompt in prompts {
        let out = Command::new(&c_bin)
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
fn malformed_qbin_rejected_safely() {
    let qbin = real_qbin_path();
    if !qbin.exists() {
        return;
    }
    let good = std::fs::read(&qbin).expect("read good qbin");
    let model = load_from_bytes(&good).expect("good qbin loads");
    let h = model.header;

    let patch_u32 = |buf: &mut [u8], idx: usize, val: u32| {
        buf[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
    };

    // 1. Bad magic
    let mut b = good.clone();
    patch_u32(&mut b, 0, 0xDEAD_BEEF);
    assert!(load_from_bytes(&b).is_err());

    // 2. n_loops = 20 (> 128 effective layers with 6 unique layers -> wait: 6*20=120, mismatch layout!)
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
    if h.n_merges > 0 {
        let merges_pos = b2t_pos + 128 * 2;
        let mut b = good.clone();
        b[merges_pos..merges_pos + 2].copy_from_slice(&((h.vocab_size + 1) as u16).to_le_bytes());
        assert!(load_from_bytes(&b).is_err());
    }
}

#[test]
fn ffi_round_trip_and_null_safety() {
    // SAFETY: exercising C-ABI with valid pointers and intentional null probes.
    unsafe {
        let simd = CStr::from_ptr(quip_ffi_simd_name()).to_str().unwrap();
        assert!(matches!(simd, "AVX2" | "NEON" | "SCALAR"));

        let mut val = 0i64;
        assert_eq!(quip_ffi_calc(c"(10+5)*4".as_ptr(), &mut val), 1);
        assert_eq!(val, 60);
        assert_eq!(quip_ffi_calc(std::ptr::null(), &mut val), 0);
        assert_eq!(quip_ffi_state_bytes(std::ptr::null()), 0);
        quip_ffi_chat_close(std::ptr::null_mut());

        let qbin = real_qbin_path();
        if !qbin.exists() {
            return;
        }
        let path_c = CString::new(qbin.to_str().unwrap()).unwrap();
        let mut cfg = quip_ffi_chat_default_config(42);
        cfg.temperature = 0.0;
        let handle = quip_ffi_chat_open(path_c.as_ptr(), &cfg);
        assert!(!handle.is_null());
        assert!(quip_ffi_state_bytes(handle) > 0);

        struct Collector {
            text: String,
            tools: usize,
        }
        unsafe extern "C" fn on_tok(piece: *const c_char, user: *mut c_void) {
            let col = unsafe { &mut *(user.cast::<Collector>()) };
            let s = unsafe { CStr::from_ptr(piece) }.to_str().unwrap_or("");
            col.text.push_str(s);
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
        };
        let cb = QuipFfiCallbacks {
            on_token: Some(on_tok),
            on_tool: Some(on_tool),
            on_timer: None,
            fixed_hour: 14,
            fixed_min: 30,
            user: (&raw mut col).cast::<c_void>(),
        };
        let mut turn_stats = QuipTurnStats::default();
        let st = quip_ffi_chat_turn(
            handle,
            c"what is 47 times 83?".as_ptr(),
            &cb,
            &mut turn_stats,
        );
        assert_eq!(st, QuipChatStatus::Ok);
        assert!(turn_stats.prompt_tokens > 0);
        assert!(turn_stats.reply_tokens > 0);
        assert!(!col.text.is_empty());

        let mut sess = QuipSessionStats::default();
        assert_eq!(quip_ffi_session_stats(handle, &mut sess), 1);
        assert_eq!(sess.turns, 1);

        quip_ffi_chat_reset(handle);
        quip_ffi_chat_close(handle);
    }
}

#[test]
fn model_loads_with_expected_param_count() {
    let qbin = real_qbin_path();
    if !qbin.exists() {
        return;
    }
    let m = QuipModel::load(&qbin).expect("load model");
    assert_eq!(m.header.total_params(), 1_008_116);
}
