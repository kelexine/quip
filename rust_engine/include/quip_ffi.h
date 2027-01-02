/* Author: kelexine <https://github.com/kelexine> */
/* C-ABI header for the native Rust Quip-1M MXFP4 inference library (libquip_engine). */
#ifndef QUIP_FFI_H
#define QUIP_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct QuipFfiHandle QuipFfiHandle;

typedef enum {
    QUIP_TOOL_NONE = 0,
    QUIP_TOOL_CALC = 1,
    QUIP_TOOL_TIME = 2,
    QUIP_TOOL_TIMER = 3,
    QUIP_TOOL_CANCEL_TIMER = 4
} QuipToolKind;

typedef enum {
    QUIP_CHAT_OK = 0,
    QUIP_CHAT_OK_AFTER_RESET = 1,
    QUIP_CHAT_EMPTY = 2,
    QUIP_CHAT_TOO_LONG = 3
} QuipChatStatus;

typedef struct {
    float temperature;
    float top_p;
    float rep_penalty;
    int max_new;
    int enable_tools;
    uint32_t seed;
    int n_loops;      /* 0 = model default, else 1..header.n_loops */
    int last_loop_kv; /* non-zero = Dory2.0 last-loop KV cache sharing */
} QuipFfiChatConfig;

typedef struct {
    void (*on_token)(const char *piece, void *user);
    void (*on_tool)(QuipToolKind kind, const char *arg, const char *result, void *user);
    int  (*on_timer)(int64_t seconds, void *user);
    int  (*on_cancel_timer)(int64_t seconds, void *user); /* 0 = all, >0 = duration; >=0 count, <0 error */
    int  fixed_hour; /* 0-23 to override clock, <0 for local system time */
    int  fixed_min;  /* 0-59 to override clock, <0 for local system time */
    void *user;
} QuipFfiCallbacks;

typedef struct {
    int32_t prompt_tokens;
    int32_t reply_tokens;
    int32_t decode_steps;
    int32_t tool_calls;
    uint64_t prefill_ns;
    uint64_t ttft_ns;
    uint64_t decode_ns;
    uint64_t tool_ns;
} QuipTurnStats;

typedef struct {
    int32_t turns;
    int32_t ttft_turns;
    QuipTurnStats sum;
} QuipSessionStats;

const char       *quip_ffi_simd_name(void);
QuipFfiChatConfig quip_ffi_chat_default_config(uint32_t seed);
int               quip_ffi_calc(const char *expr, int64_t *out);

QuipFfiHandle    *quip_ffi_chat_open(const char *qbin_path, const QuipFfiChatConfig *cfg);
void              quip_ffi_chat_close(QuipFfiHandle *handle);
void              quip_ffi_chat_reset(QuipFfiHandle *handle);
void              quip_ffi_chat_cancel(const QuipFfiHandle *handle);
size_t            quip_ffi_state_bytes(const QuipFfiHandle *handle);
int               quip_ffi_session_stats(const QuipFfiHandle *handle, QuipSessionStats *out);
QuipChatStatus    quip_ffi_chat_turn(QuipFfiHandle *handle, const char *msg,
                                     const QuipFfiCallbacks *cb, QuipTurnStats *out_stats);

#ifdef __cplusplus
}
#endif

#endif
