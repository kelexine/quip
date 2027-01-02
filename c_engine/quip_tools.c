/* Author: kelexine <https://github.com/kelexine> */
/* Bounded checked-int64 rational calculator, tool-call parser, and tool dispatcher
 * matching quip/tools/{calc,protocol,exec}.py and rust_engine/src/tools/{calc,protocol}.rs.
 * Pure C11 64-bit arithmetic (no __int128) for 32-bit ARM / Android armeabi-v7a support. */
#include "quip_tools.h"

#include <limits.h>
#include <stdio.h>
#include <string.h>

const char *quip_tool_name(QuipToolKind kind) {
    switch (kind) {
    case QUIP_TOOL_CALC:         return "calc";
    case QUIP_TOOL_TIME:         return "time";
    case QUIP_TOOL_TIMER:        return "timer";
    case QUIP_TOOL_CANCEL_TIMER: return "cancel_timer";
    default:                     return "none";
    }
}

const char *quip_tool_error(QuipToolKind kind) {
    switch (kind) {
    case QUIP_TOOL_CALC:         return "error:calc";
    case QUIP_TOOL_TIMER:        return "error:timer";
    case QUIP_TOOL_CANCEL_TIMER: return "error:cancel_timer";
    default:                     return "error:tool";
    }
}

typedef enum {
    CALC_OK = 0,
    CALC_ERR_SYNTAX = 1,
    CALC_ERR_DIV0 = 2,
    CALC_ERR_OVERFLOW = 3
} CalcStatus;

#define CALC_MAX_EXPR_LEN    64
#define CALC_MAX_DEPTH       16
#define CALC_MAX_OPS         16
#define CALC_MAX_INT_DIGITS  18
#define CALC_MAX_FRAC_DIGITS 9
#define CALC_MAX_DEN         1000000000000000000LL

typedef struct {
    int64_t num;
    int64_t den;
} Rat;

typedef struct {
    const char *p;
    int ops;
    CalcStatus err;
} CalcParser;

static uint64_t abs_u64(int64_t v) {
    return (v < 0) ? (uint64_t)(-(v + 1)) + 1u : (uint64_t)v;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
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
    uint64_t ua = abs_u64(a);
    uint64_t ub = abs_u64(b);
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

static CalcStatus rat_norm(int64_t num, int64_t den, Rat *out) {
    if (den == 0) return CALC_ERR_DIV0;
    if (den < 0) {
        if (num == INT64_MIN || den == INT64_MIN) return CALC_ERR_OVERFLOW;
        num = -num;
        den = -den;
    }
    if (num == 0) {
        out->num = 0;
        out->den = 1;
        return CALC_OK;
    }
    uint64_t g = gcd_u64(abs_u64(num), (uint64_t)den);
    if (g > (uint64_t)INT64_MAX) return CALC_ERR_OVERFLOW;
    int64_t gi = (int64_t)g;
    num /= gi;
    den /= gi;
    if (den > CALC_MAX_DEN) return CALC_ERR_OVERFLOW;
    out->num = num;
    out->den = den;
    return CALC_OK;
}

static CalcStatus rat_add(Rat a, Rat b, int sub, Rat *out) {
    int64_t g = (int64_t)gcd_u64((uint64_t)a.den, (uint64_t)b.den);
    int64_t ad_g = a.den / g;
    int64_t bd_g = b.den / g;
    int64_t lhs = 0, rhs = 0, num = 0, den = 0;
    if (!mul_i64_checked(a.num, bd_g, &lhs)) return CALC_ERR_OVERFLOW;
    if (!mul_i64_checked(b.num, ad_g, &rhs)) return CALC_ERR_OVERFLOW;
    if (sub ? !sub_i64_checked(lhs, rhs, &num) : !add_i64_checked(lhs, rhs, &num)) {
        return CALC_ERR_OVERFLOW;
    }
    if (!mul_i64_checked(a.den, bd_g, &den)) return CALC_ERR_OVERFLOW;
    return rat_norm(num, den, out);
}

static CalcStatus rat_mul(Rat a, Rat b, Rat *out) {
    uint64_t g1 = gcd_u64(abs_u64(a.num), (uint64_t)b.den);
    uint64_t g2 = gcd_u64(abs_u64(b.num), (uint64_t)a.den);
    if (g1 > (uint64_t)INT64_MAX || g2 > (uint64_t)INT64_MAX) return CALC_ERR_OVERFLOW;
    int64_t num = 0, den = 0;
    if (!mul_i64_checked(a.num / (int64_t)g1, b.num / (int64_t)g2, &num)) return CALC_ERR_OVERFLOW;
    if (!mul_i64_checked(a.den / (int64_t)g2, b.den / (int64_t)g1, &den)) return CALC_ERR_OVERFLOW;
    return rat_norm(num, den, out);
}

static CalcStatus rat_div(Rat a, Rat b, Rat *out) {
    if (b.num == 0) return CALC_ERR_DIV0;
    if (b.num == INT64_MIN) return CALC_ERR_OVERFLOW;
    Rat inv = (b.num < 0) ? (Rat){.num = -b.den, .den = -b.num}
                          : (Rat){.num = b.den, .den = b.num};
    return rat_mul(a, inv, out);
}

static int rat_format(Rat r, char *buf, int buf_sz) {
    if (!buf || buf_sz <= 0) return 0;
    int n = 0;
    if (r.den == 1) {
        n = snprintf(buf, (size_t)buf_sz, "%lld", (long long)r.num);
        return n > 0 && n < buf_sz;
    }
    int neg = r.num < 0;
    uint64_t anum = abs_u64(r.num);
    uint64_t uden = (uint64_t)r.den;
    uint64_t q = anum / uden;
    uint64_t rem = anum % uden;
    uint64_t d[5];
    for (int i = 0; i < 5; i++) {
        /* rem < uden <= 10^18, so rem * 10 < 10^19 < UINT64_MAX (32-bit safe). */
        rem *= 10u;
        d[i] = rem / uden;
        rem %= uden;
    }
    uint64_t frac = d[0] * 1000u + d[1] * 100u + d[2] * 10u + d[3];
    if (d[4] >= 5u) {
        frac += 1u;
        if (frac == 10000u) {
            frac = 0u;
            q += 1u;
        }
    }
    if (q == 0u && frac == 0u) {
        n = snprintf(buf, (size_t)buf_sz, "0");
        return n > 0 && n < buf_sz;
    }
    const char *sign = neg ? "-" : "";
    if (frac == 0u) {
        n = snprintf(buf, (size_t)buf_sz, "%s%llu", sign, (unsigned long long)q);
        return n > 0 && n < buf_sz;
    }
    char fbuf[5];
    unsigned f = (unsigned)(frac % 10000u);
    fbuf[0] = (char)('0' + (f / 1000u) % 10u);
    fbuf[1] = (char)('0' + (f / 100u) % 10u);
    fbuf[2] = (char)('0' + (f / 10u) % 10u);
    fbuf[3] = (char)('0' + f % 10u);
    int flen = 4;
    while (flen > 0 && fbuf[flen - 1] == '0') flen--;
    fbuf[flen] = '\0';
    n = snprintf(buf, (size_t)buf_sz, "%s%llu.%s", sign, (unsigned long long)q, fbuf);
    return n > 0 && n < buf_sz;
}

static int parse_number(CalcParser *cp, Rat *out) {
    const char *p = cp->p;
    int int_digits = 0;
    int64_t val = 0;
    while (*p >= '0' && *p <= '9') {
        if (++int_digits > CALC_MAX_INT_DIGITS) { cp->err = CALC_ERR_SYNTAX; return 0; }
        val = val * 10 + (*p - '0');
        p++;
    }
    if (int_digits == 0) { cp->err = CALC_ERR_SYNTAX; return 0; }
    if (*p == '.') {
        p++;
        int fdigits = 0;
        int64_t fval = 0;
        int64_t den = 1;
        while (*p >= '0' && *p <= '9') {
            if (++fdigits > CALC_MAX_FRAC_DIGITS || int_digits + fdigits > CALC_MAX_INT_DIGITS) {
                cp->err = CALC_ERR_SYNTAX;
                return 0;
            }
            fval = fval * 10 + (*p - '0');
            den *= 10;
            p++;
        }
        if (fdigits == 0) { cp->err = CALC_ERR_SYNTAX; return 0; }
        int64_t scaled = 0, num = 0;
        if (!mul_i64_checked(val, den, &scaled) || !add_i64_checked(scaled, fval, &num)) {
            cp->err = CALC_ERR_OVERFLOW;
            return 0;
        }
        CalcStatus st = rat_norm(num, den, out);
        if (st != CALC_OK) { cp->err = st; return 0; }
        cp->p = p;
        return 1;
    }
    out->num = val;
    out->den = 1;
    cp->p = p;
    return 1;
}

static int parse_add(CalcParser *cp, int depth, Rat *out);

static int parse_primary(CalcParser *cp, int depth, Rat *out) {
    if (*cp->p == '(') {
        if (depth >= CALC_MAX_DEPTH) { cp->err = CALC_ERR_SYNTAX; return 0; }
        cp->p++;
        if (!parse_add(cp, depth + 1, out)) return 0;
        if (*cp->p != ')') { cp->err = CALC_ERR_SYNTAX; return 0; }
        cp->p++;
        return 1;
    }
    return parse_number(cp, out);
}

static int parse_unary(CalcParser *cp, int depth, Rat *out) {
    if (depth > CALC_MAX_DEPTH) { cp->err = CALC_ERR_SYNTAX; return 0; }
    if (*cp->p == '-') {
        cp->p++;
        Rat v;
        if (!parse_primary(cp, depth + 1, &v)) return 0;
        if (v.num == INT64_MIN) { cp->err = CALC_ERR_OVERFLOW; return 0; }
        out->num = -v.num;
        out->den = v.den;
        return 1;
    }
    return parse_primary(cp, depth, out);
}

static int parse_mul(CalcParser *cp, int depth, Rat *out) {
    Rat acc;
    if (!parse_unary(cp, depth, &acc)) return 0;
    while (*cp->p == '*' || *cp->p == '/') {
        char op = *cp->p++;
        if (++cp->ops > CALC_MAX_OPS) { cp->err = CALC_ERR_SYNTAX; return 0; }
        Rat rhs;
        if (!parse_unary(cp, depth, &rhs)) return 0;
        CalcStatus st = (op == '*') ? rat_mul(acc, rhs, &acc) : rat_div(acc, rhs, &acc);
        if (st != CALC_OK) { cp->err = st; return 0; }
    }
    *out = acc;
    return 1;
}

static int parse_add(CalcParser *cp, int depth, Rat *out) {
    Rat acc;
    if (!parse_mul(cp, depth, &acc)) return 0;
    while (*cp->p == '+' || *cp->p == '-') {
        char op = *cp->p++;
        if (++cp->ops > CALC_MAX_OPS) { cp->err = CALC_ERR_SYNTAX; return 0; }
        Rat rhs;
        if (!parse_mul(cp, depth, &rhs)) return 0;
        CalcStatus st = rat_add(acc, rhs, op == '-', &acc);
        if (st != CALC_OK) { cp->err = st; return 0; }
    }
    *out = acc;
    return 1;
}

static CalcStatus eval_rat(const char *expr, Rat *out) {
    if (!expr || !*expr || strlen(expr) > CALC_MAX_EXPR_LEN) return CALC_ERR_SYNTAX;
    CalcParser cp = {.p = expr, .ops = 0, .err = CALC_OK};
    Rat val;
    if (!parse_add(&cp, 0, &val)) return cp.err != CALC_OK ? cp.err : CALC_ERR_SYNTAX;
    if (*cp.p != '\0' || cp.ops == 0) return CALC_ERR_SYNTAX;
    *out = val;
    return CALC_OK;
}

int quip_calc_fmt(const char *expr, char *buf, int buf_sz) {
    Rat r;
    if (eval_rat(expr, &r) != CALC_OK) return 0;
    return rat_format(r, buf, buf_sz);
}

int quip_calc(const char *expr, int64_t *out) {
    if (!out) return 0;
    Rat r;
    if (eval_rat(expr, &r) != CALC_OK) return 0;
    if (r.num == INT64_MIN && r.den == -1) return 0;
    *out = r.num / r.den;
    return 1;
}

int quip_parse_call(const char *text, QuipCall *out) {
    memset(out, 0, sizeof(*out));
    if (!text || strncmp(text, "<|t|>", 5) != 0) return 0;
    const char *p = text + 5;
    if (strstr(p, "<|") != NULL) return 0;

    const char *sp = strchr(p, ' ');
    size_t nlen = sp ? (size_t)(sp - p) : strlen(p);
    if (nlen == 4 && strncmp(p, "calc", 4) == 0)               out->kind = QUIP_TOOL_CALC;
    else if (nlen == 4 && strncmp(p, "time", 4) == 0)          out->kind = QUIP_TOOL_TIME;
    else if (nlen == 5 && strncmp(p, "timer", 5) == 0)         out->kind = QUIP_TOOL_TIMER;
    else if (nlen == 12 && strncmp(p, "cancel_timer", 12) == 0) out->kind = QUIP_TOOL_CANCEL_TIMER;
    else return 0;

    if (sp) {
        const char *arg = sp + 1;
        if (strlen(arg) >= sizeof(out->arg)) return 0;
        strcpy(out->arg, arg);
    }
    return 1;
}

static int timer_unit_rank(char u) {
    if (u == 's') return 1;
    if (u == 'm') return 2;
    if (u == 'h') return 3;
    return 0;
}

static int parse_timer_seconds_c(const char *arg, int64_t *out) {
    const char *p = arg;
    int64_t secs = 0;
    int prev_rank = 99;
    for (int slot = 0; slot < 2; slot++) {
        int digits = 0;
        int64_t n = 0;
        while (*p >= '0' && *p <= '9') {
            if (++digits > 6) return 0;
            n = n * 10 + (*p - '0');
            p++;
        }
        int rank = timer_unit_rank(*p);
        if (digits == 0 || n < 1 || rank == 0 || rank >= prev_rank) return 0;
        int64_t mult = (*p == 'h') ? 3600 : ((*p == 'm') ? 60 : 1);
        secs += n * mult;
        prev_rank = rank;
        p++;
        if (*p == '\0') {
            *out = secs;
            return 1;
        }
    }
    return 0;
}

void quip_exec_call(const QuipCall *call, char *buf, int buf_sz, const QuipToolHooks *hooks) {
    if (buf_sz <= 0) return;
    if (call->kind == QUIP_TOOL_CALC) {
        Rat r;
        CalcStatus st = eval_rat(call->arg, &r);
        if (st == CALC_OK && rat_format(r, buf, buf_sz)) return;
        const char *err = (st == CALC_ERR_DIV0) ? "error:div0"
                          : (st == CALC_ERR_OVERFLOW) ? "error:overflow"
                          : "error:calc";
        snprintf(buf, (size_t)buf_sz, "%s", err);
        return;
    } else if (call->kind == QUIP_TOOL_TIME) {
        struct tm now_tm;
        if (hooks && hooks->fixed_now) {
            now_tm = *hooks->fixed_now;
        } else {
            time_t t = time(NULL);
            localtime_r(&t, &now_tm);
        }
        int hr = now_tm.tm_hour;
        if (hr < 0) hr = 0;
        if (hr > 23) hr = 23;
        int mn = now_tm.tm_min;
        if (mn < 0) mn = 0;
        if (mn > 59) mn = 59;
        const char *period = (hr < 12) ? "AM" : "PM";
        int h12 = hr % 12;
        if (h12 == 0) h12 = 12;
        snprintf(buf, (size_t)buf_sz, "%d:%02d %s", h12, mn, period);
        return;
    } else if (call->kind == QUIP_TOOL_TIMER) {
        int64_t secs = 0;
        if (parse_timer_seconds_c(call->arg, &secs)) {
            if (hooks && hooks->on_timer) {
                if (hooks->on_timer(secs, hooks->user) != 0) {
                    snprintf(buf, (size_t)buf_sz, "error:timer");
                    return;
                }
            }
            snprintf(buf, (size_t)buf_sz, "%lld", (long long)secs);
            return;
        }
        snprintf(buf, (size_t)buf_sz, "error:timer");
        return;
    } else if (call->kind == QUIP_TOOL_CANCEL_TIMER) {
        int64_t target = 0;
        int valid = (call->arg[0] == '\0' || strcmp(call->arg, "all") == 0)
                        ? 1
                        : parse_timer_seconds_c(call->arg, &target);
        if (valid) {
            int removed = (hooks && hooks->on_cancel_timer)
                              ? hooks->on_cancel_timer(target, hooks->user)
                              : 0;
            if (removed < 0) {
                snprintf(buf, (size_t)buf_sz, "error:cancel_timer");
            } else {
                snprintf(buf, (size_t)buf_sz, "%d", removed);
            }
            return;
        }
        snprintf(buf, (size_t)buf_sz, "error:cancel_timer");
        return;
    }
    snprintf(buf, (size_t)buf_sz, "error:tool");
}
