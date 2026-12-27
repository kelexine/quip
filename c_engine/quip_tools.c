/* Author: kelexine <https://github.com/kelexine> */
/* Bounded int64 calculator & tool dispatcher matching quip/tools/{calc,protocol,exec}.py.
 * Uses pure C11 64-bit arithmetic (no __int128) for 32-bit ARM / Android armeabi-v7a support. */
#include "quip_tools.h"

#include <limits.h>
#include <stdio.h>
#include <string.h>

const char *quip_tool_name(QuipToolKind kind) {
    switch (kind) {
    case QUIP_TOOL_CALC:  return "calc";
    case QUIP_TOOL_TIME:  return "time";
    case QUIP_TOOL_TIMER: return "timer";
    default:              return "none";
    }
}

#define CALC_MAX_EXPR_LEN 64
#define CALC_MAX_DEPTH    16
#define CALC_MAX_OPS      16

typedef struct {
    const char *p;
    int ops;
} CalcParser;

static int parse_uint18(const char **pp, int64_t *out) {
    const char *p = *pp;
    int digits = 0;
    int64_t v = 0;
    while (*p >= '0' && *p <= '9') {
        if (++digits > 18) return 0;
        v = v * 10 + (*p - '0');
        p++;
    }
    if (digits == 0) return 0;
    *out = v;
    *pp = p;
    return 1;
}

static int add_i64_checked(int64_t a, int64_t b, int64_t *out) {
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return 0;
    *out = a + b;
    return 1;
}

static int sub_i64_checked(int64_t a, int64_t b, int64_t *out) {
    if ((b < 0 && a > INT64_MAX + b) || (b > 0 && a < INT64_MIN + b)) return 0;
    *out = a - b;
    return 1;
}

static int mul_i64_checked(int64_t a, int64_t b, int64_t *out) {
    if (a == 0 || b == 0) {
        *out = 0;
        return 1;
    }
    int neg = (a < 0) != (b < 0);
    uint64_t ua = (a < 0) ? (uint64_t)(-(a + 1)) + 1u : (uint64_t)a;
    uint64_t ub = (b < 0) ? (uint64_t)(-(b + 1)) + 1u : (uint64_t)b;
    uint64_t max_mag = neg ? ((uint64_t)INT64_MAX + 1u) : (uint64_t)INT64_MAX;
    if (ua > max_mag / ub) return 0;
    uint64_t prod = ua * ub;
    if (neg) {
        *out = (prod == (uint64_t)INT64_MAX + 1u) ? INT64_MIN : -(int64_t)prod;
    } else {
        *out = (int64_t)prod;
    }
    return 1;
}

static int parse_add(CalcParser *cp, int depth, int64_t *out);

static int parse_primary(CalcParser *cp, int depth, int64_t *out) {
    if (*cp->p == '(') {
        if (depth >= CALC_MAX_DEPTH) return 0;
        cp->p++;
        if (!parse_add(cp, depth + 1, out)) return 0;
        if (*cp->p != ')') return 0;
        cp->p++;
        return 1;
    }
    return parse_uint18(&cp->p, out);
}

static int parse_unary(CalcParser *cp, int depth, int64_t *out) {
    if (depth > CALC_MAX_DEPTH) return 0;
    if (*cp->p == '-') {
        cp->p++;
        int64_t v = 0;
        if (!parse_primary(cp, depth + 1, &v)) return 0;
        if (v == INT64_MIN) return 0;
        *out = -v;
        return 1;
    }
    return parse_primary(cp, depth, out);
}

static int parse_mul(CalcParser *cp, int depth, int64_t *out) {
    int64_t acc = 0;
    if (!parse_unary(cp, depth, &acc)) return 0;
    while (*cp->p == '*' || *cp->p == '/') {
        char op = *cp->p++;
        if (++cp->ops > CALC_MAX_OPS) return 0;
        int64_t rhs = 0;
        if (!parse_unary(cp, depth, &rhs)) return 0;
        if (op == '*') {
            if (!mul_i64_checked(acc, rhs, &acc)) return 0;
        } else {
            if (rhs == 0 || (acc == INT64_MIN && rhs == -1)) return 0;
            acc /= rhs; /* C11 integer division truncates toward zero */
        }
    }
    *out = acc;
    return 1;
}

static int parse_add(CalcParser *cp, int depth, int64_t *out) {
    int64_t acc = 0;
    if (!parse_mul(cp, depth, &acc)) return 0;
    while (*cp->p == '+' || *cp->p == '-') {
        char op = *cp->p++;
        if (++cp->ops > CALC_MAX_OPS) return 0;
        int64_t rhs = 0;
        if (!parse_mul(cp, depth, &rhs)) return 0;
        if (op == '+') {
            if (!add_i64_checked(acc, rhs, &acc)) return 0;
        } else {
            if (!sub_i64_checked(acc, rhs, &acc)) return 0;
        }
    }
    *out = acc;
    return 1;
}

int quip_calc(const char *expr, int64_t *out) {
    if (!expr || !*expr || strlen(expr) > CALC_MAX_EXPR_LEN) return 0;
    CalcParser cp = {.p = expr, .ops = 0};
    int64_t val = 0;
    if (!parse_add(&cp, 0, &val) || *cp.p != '\0' || cp.ops == 0) return 0;
    *out = val;
    return 1;
}

int quip_parse_call(const char *text, QuipCall *out) {
    memset(out, 0, sizeof(*out));
    if (!text || strncmp(text, "<|t|>", 5) != 0) return 0;
    const char *p = text + 5;
    if (strstr(p, "<|") != NULL) return 0;

    const char *sp = strchr(p, ' ');
    size_t nlen = sp ? (size_t)(sp - p) : strlen(p);
    if (nlen == 4 && strncmp(p, "calc", 4) == 0)       out->kind = QUIP_TOOL_CALC;
    else if (nlen == 4 && strncmp(p, "time", 4) == 0)  out->kind = QUIP_TOOL_TIME;
    else if (nlen == 5 && strncmp(p, "timer", 5) == 0) out->kind = QUIP_TOOL_TIMER;
    else return 0;

    if (sp) {
        const char *arg = sp + 1;
        if (strlen(arg) >= sizeof(out->arg)) return 0;
        strcpy(out->arg, arg);
    }
    return 1;
}

void quip_exec_call(const QuipCall *call, char *buf, int buf_sz, const QuipToolHooks *hooks) {
    if (buf_sz <= 0) return;
    if (call->kind == QUIP_TOOL_CALC) {
        int64_t val = 0;
        if (quip_calc(call->arg, &val)) {
            snprintf(buf, (size_t)buf_sz, "%lld", (long long)val);
            return;
        }
    } else if (call->kind == QUIP_TOOL_TIME) {
        struct tm now_tm;
        if (hooks && hooks->fixed_now) {
            now_tm = *hooks->fixed_now;
        } else {
            time_t t = time(NULL);
            localtime_r(&t, &now_tm);
        }
        snprintf(buf, (size_t)buf_sz, "%02d:%02d", now_tm.tm_hour, now_tm.tm_min);
        return;
    } else if (call->kind == QUIP_TOOL_TIMER) {
        const char *p = call->arg;
        int digits = 0;
        int64_t n = 0;
        while (*p >= '0' && *p <= '9') {
            if (++digits > 6) { digits = 0; break; }
            n = n * 10 + (*p - '0');
            p++;
        }
        if (digits > 0 && n >= 1 && (*p == 's' || *p == 'm' || *p == 'h') && p[1] == '\0') {
            int64_t mult = (*p == 'h') ? 3600 : ((*p == 'm') ? 60 : 1);
            int64_t secs = n * mult;
            if (hooks && hooks->on_timer) {
                if (hooks->on_timer(secs, hooks->user) != 0) {
                    snprintf(buf, (size_t)buf_sz, "error");
                    return;
                }
            }
            snprintf(buf, (size_t)buf_sz, "%lld", (long long)secs);
            return;
        }
    }
    snprintf(buf, (size_t)buf_sz, "error");
}
