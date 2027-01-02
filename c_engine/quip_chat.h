/* Author: kelexine <https://github.com/kelexine> */
/* Reentrant, zero-global C11 chat & tool-execution library for CLI and Android JNI (Phonon Pocket). */
#ifndef QUIP_CHAT_H
#define QUIP_CHAT_H

#include <signal.h>
#include <stdint.h>
#include <time.h>

#include "quip_engine.h"
#include "quip_metrics.h"
#include "quip_tools.h"

#define QUIP_CHAT_MAX_INPUT 256
#define QUIP_CHAT_MAX_NEW   128

typedef struct {
    float temperature;
    float top_p;
    float rep_penalty;
    int max_new;
    int enable_tools;
    uint32_t seed;
    int n_loops;      /* 0 = model default, else 1..header.n_loops */
    int last_loop_kv; /* non-zero = Dory2.0 last-loop KV cache sharing */
} QuipChatConfig;

typedef struct {
    void (*on_token)(const char *piece, void *user);
    void (*on_tool)(QuipToolKind kind, const char *arg, const char *result, void *user);
    /* Return 0 if timer was scheduled, non-zero to report "error" back to the model. */
    int  (*on_timer)(int64_t seconds, void *user);
    /* Cancel active timer(s): 0 = all, >0 = matching duration. Return count (>= 0) or < 0 on error. */
    int  (*on_cancel_timer)(int64_t seconds, void *user);
    const struct tm *fixed_now;
    void *user;
} QuipChatCallbacks;

typedef enum {
    QUIP_CHAT_OK = 0,
    QUIP_CHAT_OK_AFTER_RESET,
    QUIP_CHAT_EMPTY,
    QUIP_CHAT_TOO_LONG
} QuipChatStatus;

typedef struct {
    QuipModel model;
    QuipState state;
    QuipChatConfig cfg;
    QuipSessionStats session;
    char last_tool_result[64];
} QuipChat;

QuipChatConfig quip_chat_default_config(uint32_t seed);
int  quip_chat_open(QuipChat *c, const char *qbin_path, const QuipChatConfig *cfg);
void quip_chat_close(QuipChat *c);
void quip_chat_reset(QuipChat *c);

/* Runs one user turn (with optional tool execution). cb, stop, and out may be NULL.
 * Does NOT feed <|e|> between turns so multi-turn memory matches training format. */
QuipChatStatus quip_chat_turn(QuipChat *c, const char *msg,
                              const QuipChatCallbacks *cb,
                              const volatile sig_atomic_t *stop,
                              QuipTurnStats *out);

#endif
