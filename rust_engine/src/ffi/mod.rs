// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Public exports for panic-safe C-ABI FFI bindings (for C/C++ and Android JNI hosts).

mod c_abi;

pub use c_abi::{
    QuipFfiCallbacks, QuipFfiChatConfig, QuipFfiHandle, quip_ffi_calc, quip_ffi_chat_cancel,
    quip_ffi_chat_close, quip_ffi_chat_default_config, quip_ffi_chat_open, quip_ffi_chat_reset,
    quip_ffi_chat_turn, quip_ffi_session_stats, quip_ffi_simd_name, quip_ffi_state_bytes,
};
