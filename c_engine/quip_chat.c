/* Author: kelexine <https://github.com/kelexine> */
#include "quip_chat.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

QuipChatConfig quip_chat_default_config(uint32_t seed) {
    QuipChatConfig cfg = {
        .temperature  = 0.5f,
        .top_p        = 0.85f,
        .rep_penalty  = 1.12f,
        .max_new      = 48,
        .enable_tools = 1,
        .seed         = seed,
        .n_loops      = 0,
        .last_loop_kv = 0
    };
    return cfg;
}

int quip_chat_open(QuipChat *c, const char *qbin_path, const QuipChatConfig *cfg) {
    memset(c, 0, sizeof(*c));
    c->cfg = cfg ? *cfg : quip_chat_default_config(1);
    if (c->cfg.max_new < 1) c->cfg.max_new = 1;
    if (c->cfg.max_new > QUIP_CHAT_MAX_NEW) c->cfg.max_new = QUIP_CHAT_MAX_NEW;

    int rc = quip_load(&c->model, qbin_path);
    if (rc != 0) return rc;
    if (c->cfg.n_loops < 0 || (uint32_t)c->cfg.n_loops > c->model.h.n_loops ||
        (c->cfg.n_loops > 0 && c->model.h.version != QUIP_VERSION_V2 &&
         (uint32_t)c->cfg.n_loops != c->model.h.n_loops)) {
        quip_free(&c->model);
        return -101;
    }
    if (quip_state_init_ex(&c->state, &c->model, (int)c->model.h.max_seq_len, c->cfg.seed,
                           c->cfg.n_loops, c->cfg.last_loop_kv) != 0) {
        quip_free(&c->model);
        return -100;
    }
    return 0;
}

void quip_chat_close(QuipChat *c) {
    quip_state_free(&c->state);
    quip_free(&c->model);
    memset(c, 0, sizeof(*c));
}

void quip_chat_reset(QuipChat *c) {
    /* Preserve RNG stream so resets do not replay identical samples */
    quip_state_reset(&c->state, c->state.rng_state);
}

static int stopped(const volatile sig_atomic_t *stop) {
    return stop && *stop;
}

static int is_ascii_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}

/* Normalize Unicode math operators/quotes to ASCII and strip thousands commas in digit groups. */
static void normalize_input(const char *src, char *dst, size_t dst_cap) {
    char tmp[QUIP_CHAT_MAX_INPUT + 1];
    size_t tlen = 0;
    const unsigned char *s = (const unsigned char *)src;
    while (*s && tlen + 1 < sizeof(tmp)) {
        if (s[0] == 0xC3u && (s[1] == 0x97u || s[1] == 0xB7u)) {
            tmp[tlen++] = (s[1] == 0x97u) ? '*' : '/';
            s += 2;
        } else if (s[0] == 0xE2u && s[1] == 0x88u && s[2] == 0x92u) {
            tmp[tlen++] = '-';
            s += 3;
        } else if (s[0] == 0xE2u && s[1] == 0x80u && (s[2] == 0x93u || s[2] == 0x94u)) {
            tmp[tlen++] = '-';
            s += 3;
        } else if (s[0] == 0xE2u && s[1] == 0x80u && (s[2] == 0x98u || s[2] == 0x99u)) {
            tmp[tlen++] = '\'';
            s += 3;
        } else if (s[0] == 0xE2u && s[1] == 0x80u && (s[2] == 0x9Cu || s[2] == 0x9Du)) {
            tmp[tlen++] = '"';
            s += 3;
        } else {
            tmp[tlen++] = (char)*s++;
        }
    }
    tmp[tlen] = '\0';

    size_t out = 0;
    size_t i = 0;
    while (i < tlen && out + 1 < dst_cap) {
        if (is_ascii_digit((unsigned char)tmp[i])) {
            size_t start = i;
            int preceded_by_dot = (start > 0 && tmp[start - 1] == '.');
            while (i < tlen && is_ascii_digit((unsigned char)tmp[i])) i++;
            size_t head_len = i - start;
            int valid = !preceded_by_dot && head_len >= 1 && head_len <= 3;
            int groups = 0;
            while (i + 1 < tlen && tmp[i] == ',' && is_ascii_digit((unsigned char)tmp[i + 1])) {
                size_t g_start = i + 1;
                i = g_start;
                while (i < tlen && is_ascii_digit((unsigned char)tmp[i])) i++;
                if (i - g_start != 3) valid = 0;
                groups++;
            }
            int strip = valid && groups > 0;
            for (size_t k = start; k < i && out + 1 < dst_cap; k++) {
                if (strip && tmp[k] == ',') continue;
                dst[out++] = tmp[k];
            }
        } else {
            dst[out++] = tmp[i++];
        }
    }
    dst[out] = '\0';
}

QuipChatStatus quip_chat_turn(QuipChat *c, const char *msg,
                              const QuipChatCallbacks *cb,
                              const volatile sig_atomic_t *stop,
                              QuipTurnStats *out) {
    QuipTurnStats local;
    QuipTurnStats *t = out ? out : &local;
    memset(t, 0, sizeof(*t));

    if (!msg || strlen(msg) > QUIP_CHAT_MAX_INPUT) return QUIP_CHAT_TOO_LONG;

    char norm[QUIP_CHAT_MAX_INPUT + 1];
    normalize_input(msg, norm, sizeof(norm));

    QuipState *st = &c->state;
    const QuipChatConfig *cfg = &c->cfg;
    int max_new = cfg->max_new;
    if (max_new < 1) max_new = 1;
    if (max_new > QUIP_CHAT_MAX_NEW) max_new = QUIP_CHAT_MAX_NEW;

    int ids[QUIP_CHAT_MAX_INPUT + 4];
    int max_prompt = st->max_seq - max_new - 2;
    if (max_prompt < 1) return QUIP_CHAT_TOO_LONG;
    int enc_cap = max_prompt < QUIP_CHAT_MAX_INPUT ? max_prompt : QUIP_CHAT_MAX_INPUT;

    ids[0] = QUIP_TOK_USER;
    int n = quip_bpe_encode_plain(st->m, norm, ids + 1, enc_cap + 1);
    if (n == 0) return QUIP_CHAT_EMPTY;
    if (n > enc_cap) return QUIP_CHAT_TOO_LONG;
    ids[n + 1] = QUIP_TOK_ASST;
    int prompt_n = n + 2;

    if (stopped(stop)) return QUIP_CHAT_OK;

    QuipChatStatus status = QUIP_CHAT_OK;
    int headroom = max_new + (cfg->enable_tools ? 24 : 0);
    if (st->pos + prompt_n + headroom > st->max_seq) {
        quip_chat_reset(c);
        status = QUIP_CHAT_OK_AFTER_RESET;
    }

    uint64_t t0 = quip_now_ns();
    for (int i = 0; i < prompt_n && !stopped(stop); i++) {
        quip_step(st, ids[i]);
    }
    if (stopped(stop)) return status;
    t->prompt_tokens = prompt_n;
    t->prefill_ns = quip_now_ns() - t0;

    int reply[QUIP_CHAT_MAX_NEW];
    int count = 0;
    int tool_mode = 0;
    char call_buf[128] = "";
    int call_len = 0;
    uint64_t decode_start = 0;

    while (count < max_new && !stopped(stop)) {
        /* Tool-call args must be copied verbatim; a penalty on repeated digits drops zeros. */
        float rep_penalty = tool_mode ? 1.0f : cfg->rep_penalty;
        int tok = quip_sample(st, reply, count, cfg->temperature, cfg->top_p, rep_penalty);
        if (count == 0) {
            decode_start = quip_now_ns();
            t->ttft_ns = decode_start - t0;
            if (cfg->enable_tools && tok == QUIP_TOK_TOOL) {
                tool_mode = 1;
            }
        }
        if (tok == QUIP_TOK_END || tok == QUIP_TOK_USER) break;
        if (tool_mode && tok == QUIP_TOK_RES) break;

        reply[count++] = tok;
        char piece[64];
        int plen = quip_tok_str(st->m, tok, piece, sizeof(piece));
        if (tool_mode) {
            if (call_len + plen < (int)sizeof(call_buf) - 1) {
                memcpy(call_buf + call_len, piece, (size_t)plen);
                call_len += plen;
                call_buf[call_len] = '\0';
            }
        } else if (cb && cb->on_token) {
            const char *s = (count == 1 && piece[0] == ' ') ? piece + 1 : piece;
            cb->on_token(s, cb->user);
        }
        quip_step(st, tok);
        t->decode_steps++;
    }
    if (decode_start) t->decode_ns += quip_now_ns() - decode_start;
    t->reply_tokens += count;

    if (tool_mode && !stopped(stop)) {
        uint64_t tt0 = quip_now_ns();
        QuipCall call;
        memset(&call, 0, sizeof(call));
        char result[64] = "error:tool";
        QuipToolHooks hooks = {
            .on_timer        = cb ? cb->on_timer        : NULL,
            .on_cancel_timer = cb ? cb->on_cancel_timer : NULL,
            .fixed_now       = cb ? cb->fixed_now       : NULL,
            .user            = cb ? cb->user            : NULL
        };
        if (quip_parse_call(call_buf, &call)) {
            quip_exec_call(&call, result, sizeof(result), &hooks);
        }
        t->tool_ns += quip_now_ns() - tt0;
        t->tool_calls++;
        if (cb && cb->on_tool) {
            cb->on_tool(call.kind, call.arg, result, cb->user);
        }

        int r_ids[128];
        r_ids[0] = QUIP_TOK_RES;
        int rn = quip_bpe_encode(st->m, result, r_ids + 1, 120);
        r_ids[rn + 1] = QUIP_TOK_ASST;
        uint64_t tp0 = quip_now_ns();
        for (int i = 0; i < rn + 2 && !stopped(stop); i++) {
            quip_step(st, r_ids[i]);
        }
        t->prefill_ns += quip_now_ns() - tp0;
        t->prompt_tokens += rn + 2;

        int r_reply[QUIP_CHAT_MAX_NEW];
        int r_count = 0;
        uint64_t td0 = quip_now_ns();
        while (r_count < max_new && !stopped(stop)) {
            int tok = quip_sample(st, r_reply, r_count, cfg->temperature,
                                  cfg->top_p, cfg->rep_penalty);
            if (tok == QUIP_TOK_END || tok == QUIP_TOK_USER) break;
            r_reply[r_count++] = tok;
            if (cb && cb->on_token) {
                char piece[64];
                quip_tok_str(st->m, tok, piece, sizeof(piece));
                const char *s = (r_count == 1 && piece[0] == ' ') ? piece + 1 : piece;
                cb->on_token(s, cb->user);
            }
            quip_step(st, tok);
            t->decode_steps++;
        }
        t->decode_ns += quip_now_ns() - td0;
        t->reply_tokens += r_count;
    }

    /* Deliberately omit <|e|> between turns so multi-turn context stays intact. */
    quip_metrics_add(&c->session, t);
    return status;
}
