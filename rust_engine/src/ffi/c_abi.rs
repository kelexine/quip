// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Panic-safe C-ABI facade matching c_engine/quip_chat.h for Android JNI / C callers.

use std::cell::UnsafeCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::chat::{ChatCallbacks, QuipChat, QuipChatConfig, QuipChatStatus};
use crate::kernels::simd_name;
use crate::metrics::{QuipSessionStats, QuipTurnStats};
use crate::tools::{QuipToolKind, calc};

/// Opaque handle representing a heap-allocated `QuipChat` session across FFI.
///
/// `chat` is wrapped in `UnsafeCell` so `quip_ffi_chat_cancel` can legally touch `stop`
/// concurrently from another thread while `quip_ffi_chat_turn` holds `&mut QuipChat`,
/// without ever creating aliasing `&QuipFfiHandle` / `&mut QuipFfiHandle` references.
pub struct QuipFfiHandle {
    chat: UnsafeCell<QuipChat>,
    stop: AtomicBool,
}

/// C-compatible chat configuration matching `QuipChatConfig` in `quip_chat.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QuipFfiChatConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub rep_penalty: f32,
    pub max_new: c_int,
    pub enable_tools: c_int,
    pub seed: u32,
    pub n_loops: c_int,
    pub last_loop_kv: c_int,
}

/// C-compatible callback table matching `QuipChatCallbacks` in `quip_chat.h`.
#[repr(C)]
pub struct QuipFfiCallbacks {
    pub on_token: Option<unsafe extern "C" fn(*const c_char, *mut c_void)>,
    pub on_tool:
        Option<unsafe extern "C" fn(QuipToolKind, *const c_char, *const c_char, *mut c_void)>,
    pub on_timer: Option<unsafe extern "C" fn(i64, *mut c_void) -> c_int>,
    pub on_cancel_timer: Option<unsafe extern "C" fn(i64, *mut c_void) -> c_int>,
    pub fixed_hour: c_int,
    pub fixed_min: c_int,
    pub user: *mut c_void,
}

fn ffi_guard<T, F>(fallback: T, f: F) -> T
where
    F: FnOnce() -> T,
{
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(fallback)
}

/// Return a static NUL-terminated SIMD backend name (`"AVX2"`, `"NEON"`, or `"SCALAR"`).
#[unsafe(no_mangle)]
pub extern "C" fn quip_ffi_simd_name() -> *const c_char {
    match simd_name() {
        "AVX2" => c"AVX2".as_ptr(),
        "NEON" => c"NEON".as_ptr(),
        _ => c"SCALAR".as_ptr(),
    }
}

/// Return default C-ABI chat configuration.
#[unsafe(no_mangle)]
pub extern "C" fn quip_ffi_chat_default_config(seed: u32) -> QuipFfiChatConfig {
    let cfg = QuipChatConfig::with_seed(seed);
    QuipFfiChatConfig {
        temperature: cfg.temperature,
        top_p: cfg.top_p,
        rep_penalty: cfg.rep_penalty,
        max_new: cfg.max_new as c_int,
        enable_tools: i32::from(cfg.enable_tools),
        seed: cfg.seed,
        n_loops: cfg.n_loops as c_int,
        last_loop_kv: i32::from(cfg.last_loop_kv),
    }
}

/// Evaluate a bounded int64 calculator expression across FFI. Returns `1` on success, `0` on failure.
///
/// # Safety
/// `expr` must be a valid NUL-terminated UTF-8/ASCII string pointer and `out` must be writable if non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn quip_ffi_calc(expr: *const c_char, out: *mut i64) -> c_int {
    ffi_guard(0, || {
        if expr.is_null() || out.is_null() {
            return 0;
        }
        // SAFETY: caller guarantees `expr` is a valid NUL-terminated C string.
        let Ok(s) = unsafe { CStr::from_ptr(expr) }.to_str() else {
            return 0;
        };
        let Some(val) = calc(s) else {
            return 0;
        };
        // SAFETY: caller guarantees `out` is a valid aligned writable pointer.
        unsafe { *out = val };
        1
    })
}

/// Open a `.qbin` model file and return an opaque `QuipFfiHandle` (null on error).
///
/// # Safety
/// `qbin_path` must be a valid NUL-terminated C string; `cfg` may be null for defaults.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn quip_ffi_chat_open(
    qbin_path: *const c_char,
    cfg: *const QuipFfiChatConfig,
) -> *mut QuipFfiHandle {
    ffi_guard(std::ptr::null_mut(), || {
        if qbin_path.is_null() {
            return std::ptr::null_mut();
        }
        // SAFETY: caller guarantees `qbin_path` is a valid NUL-terminated C string.
        let Ok(path_str) = unsafe { CStr::from_ptr(qbin_path) }.to_str() else {
            return std::ptr::null_mut();
        };
        let rust_cfg = if cfg.is_null() {
            QuipChatConfig::with_seed(1)
        } else {
            // SAFETY: non-null pointer checked above.
            let c = unsafe { *cfg };
            if c.n_loops < 0 {
                return std::ptr::null_mut();
            }
            QuipChatConfig {
                temperature: c.temperature,
                top_p: c.top_p,
                rep_penalty: c.rep_penalty,
                max_new: c.max_new,
                enable_tools: c.enable_tools != 0,
                seed: c.seed,
                n_loops: c.n_loops as u32,
                last_loop_kv: c.last_loop_kv != 0,
            }
        };
        match QuipChat::open(path_str, rust_cfg) {
            Ok(chat) => Box::into_raw(Box::new(QuipFfiHandle {
                chat: UnsafeCell::new(chat),
                stop: AtomicBool::new(false),
            })),
            Err(_) => std::ptr::null_mut(),
        }
    })
}

/// Close and free a `QuipFfiHandle` allocated by `quip_ffi_chat_open`.
///
/// # Safety
/// `handle` must be null or a pointer previously returned by `quip_ffi_chat_open` and not yet freed.
/// No other thread may access `handle` concurrently (including `quip_ffi_chat_cancel`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn quip_ffi_chat_close(handle: *mut QuipFfiHandle) {
    ffi_guard((), || {
        if !handle.is_null() {
            // SAFETY: caller transfers unique ownership back to Rust.
            drop(unsafe { Box::from_raw(handle) });
        }
    });
}

/// Reset conversation context while preserving the RNG stream.
///
/// # Safety
/// `handle` must be a valid non-null pointer returned by `quip_ffi_chat_open`, with no concurrent turn.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn quip_ffi_chat_reset(handle: *mut QuipFfiHandle) {
    ffi_guard((), || {
        if !handle.is_null() {
            // SAFETY: caller guarantees valid pointer and exclusive access to `chat`.
            unsafe {
                (*handle).stop.store(false, Ordering::Release);
                (*(*handle).chat.get()).reset();
            }
        }
    });
}

/// Request cooperative cancellation of an in-flight `quip_ffi_chat_turn`.
///
/// # Safety
/// `handle` must be a valid pointer to a live `QuipFfiHandle` (safe to call from another thread
/// concurrently with `quip_ffi_chat_turn`, as long as `quip_ffi_chat_close` is not called yet).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn quip_ffi_chat_cancel(handle: *const QuipFfiHandle) {
    ffi_guard((), || {
        if !handle.is_null() {
            // SAFETY: only accesses the atomic `stop` field via raw projection, never aliasing `chat`.
            unsafe {
                (*std::ptr::addr_of!((*handle).stop)).store(true, Ordering::Release);
            }
        }
    });
}

/// Return persistent recurrent/KV state bytes for `handle`.
///
/// # Safety
/// `handle` must be null or a valid pointer to a live `QuipFfiHandle` with no concurrent turn/reset.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn quip_ffi_state_bytes(handle: *const QuipFfiHandle) -> usize {
    ffi_guard(0, || {
        if handle.is_null() {
            return 0;
        }
        // SAFETY: caller guarantees valid pointer and no concurrent mutation of `chat`.
        unsafe { (*(*handle).chat.get()).state.state_bytes() }
    })
}

/// Copy cumulative session statistics into `out`. Returns `1` on success, `0` on null pointers.
///
/// # Safety
/// `handle` and `out` must be valid pointers if non-null, with no concurrent turn/reset.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn quip_ffi_session_stats(
    handle: *const QuipFfiHandle,
    out: *mut QuipSessionStats,
) -> c_int {
    ffi_guard(0, || {
        if handle.is_null() || out.is_null() {
            return 0;
        }
        // SAFETY: caller guarantees valid pointers and no concurrent mutation of `chat`.
        unsafe { *out = (*(*handle).chat.get()).session };
        1
    })
}

/// Run one chat turn across FFI with optional callbacks and per-turn stats output.
///
/// # Safety
/// `handle` and `msg` must be valid; `cb` and `out_stats` may be null.
/// No concurrent call may mutate `chat` (`quip_ffi_chat_cancel` from another thread is safe).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn quip_ffi_chat_turn(
    handle: *mut QuipFfiHandle,
    msg: *const c_char,
    cb: *const QuipFfiCallbacks,
    out_stats: *mut QuipTurnStats,
) -> QuipChatStatus {
    ffi_guard(QuipChatStatus::TooLong, || {
        if handle.is_null() || msg.is_null() {
            return QuipChatStatus::TooLong;
        }
        let Ok(msg_str) = (unsafe { CStr::from_ptr(msg) }).to_str() else {
            return QuipChatStatus::TooLong;
        };
        // SAFETY: project disjoint fields via raw pointers so `stop` can be shared concurrently
        // with `quip_ffi_chat_cancel` while `chat` is uniquely borrowed for this turn.
        let (chat, stop) = unsafe {
            (
                &mut *(*handle).chat.get(),
                &*std::ptr::addr_of!((*handle).stop),
            )
        };
        struct ClearStopOnExit<'a>(&'a AtomicBool);
        impl Drop for ClearStopOnExit<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        // Preserve any cancel issued right before turn entry, then clear on exit for the next turn.
        let _clear_stop = ClearStopOnExit(stop);

        let (status, stats) = if let Some(c_cb) = unsafe { cb.as_ref() } {
            let user = c_cb.user;
            let on_token_fn = c_cb.on_token;
            let on_tool_fn = c_cb.on_tool;
            let on_timer_fn = c_cb.on_timer;
            let on_cancel_fn = c_cb.on_cancel_timer;

            let mut tok_closure = |piece: &str| {
                if let Some(f) = on_token_fn
                    && let Ok(cs) = CString::new(piece)
                {
                    unsafe { f(cs.as_ptr(), user) };
                }
            };
            let mut tool_closure = |kind: QuipToolKind, arg: &str, res: &str| {
                if let Some(f) = on_tool_fn
                    && let (Ok(ca), Ok(cr)) = (CString::new(arg), CString::new(res))
                {
                    unsafe { f(kind, ca.as_ptr(), cr.as_ptr(), user) };
                }
            };
            let mut timer_closure = |secs: i64| -> bool {
                if let Some(f) = on_timer_fn {
                    unsafe { f(secs, user) == 0 }
                } else {
                    true
                }
            };
            let mut cancel_closure = |target: Option<i64>| -> i64 {
                if let Some(f) = on_cancel_fn {
                    unsafe { i64::from(f(target.unwrap_or(0), user)) }
                } else {
                    0
                }
            };
            let fixed_now =
                if (0..=23).contains(&c_cb.fixed_hour) && (0..=59).contains(&c_cb.fixed_min) {
                    Some((c_cb.fixed_hour as u8, c_cb.fixed_min as u8))
                } else {
                    None
                };

            let mut rust_cb = ChatCallbacks {
                on_token: on_token_fn.map(|_| &mut tok_closure as &mut dyn FnMut(&str)),
                on_tool: on_tool_fn
                    .map(|_| &mut tool_closure as &mut dyn FnMut(QuipToolKind, &str, &str)),
                on_timer: on_timer_fn.map(|_| &mut timer_closure as &mut dyn FnMut(i64) -> bool),
                on_cancel_timer: on_cancel_fn
                    .map(|_| &mut cancel_closure as &mut dyn FnMut(Option<i64>) -> i64),
                fixed_now,
            };
            chat.turn(msg_str, Some(&mut rust_cb), Some(stop))
        } else {
            chat.turn(msg_str, None, Some(stop))
        };

        if !out_stats.is_null() {
            unsafe { *out_stats = stats };
        }
        status
    })
}
