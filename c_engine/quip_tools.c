/* Author: kelexine <https://github.com/kelexine> */
/* Bounded checked-int64 rational calculator, number-grounding guard, and tool dispatcher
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

static int is_digit_c(char c) { return c >= '0' && c <= '9'; }
static int is_alpha_c(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
static char to_lower_c(char c) { return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c; }

static int count_exact_num(const char *text, const char *tok, size_t len) {
    int count = 0;
    const char *p = text;
    char buf[64];
    while (*p) {
        if (is_digit_c(*p)) {
            const char *s = p;
            size_t blen = 0;
            while (is_digit_c(*p)) {
                if (blen < sizeof(buf)) buf[blen++] = *p;
                p++;
            }
            size_t head_len = (size_t)(p - s);
            if (head_len >= 1 && head_len <= 3) {
                while (*p == ',' && is_digit_c(p[1]) && is_digit_c(p[2]) &&
                       is_digit_c(p[3]) && !is_digit_c(p[4])) {
                    for (int k = 1; k <= 3; k++) {
                        if (blen < sizeof(buf)) buf[blen++] = p[k];
                    }
                    p += 4;
                }
            }
            if (*p == '.' && is_digit_c(p[1])) {
                if (blen < sizeof(buf)) buf[blen++] = '.';
                p++;
                while (is_digit_c(*p)) {
                    if (blen < sizeof(buf)) buf[blen++] = *p;
                    p++;
                }
            }
            if (blen == len && memcmp(buf, tok, len) == 0) count++;
        } else {
            p++;
        }
    }
    return count;
}

static int count_word(const char *msg, const char *word) {
    size_t wlen = strlen(word);
    int count = 0;
    const char *p = msg;
    while (*p) {
        if (is_alpha_c(*p)) {
            const char *s = p;
            while (is_alpha_c(*p)) p++;
            if ((size_t)(p - s) == wlen) {
                size_t i = 0;
                while (i < wlen && to_lower_c(s[i]) == word[i]) i++;
                if (i == wlen) count++;
            }
        } else {
            p++;
        }
    }
    return count;
}

static int msg_has_word(const char *msg, const char *word) {
    return count_word(msg, word) > 0;
}

static int word_eq_ci(const char *s, size_t len, const char *lit) {
    if (strlen(lit) != len) return 0;
    for (size_t i = 0; i < len; i++) {
        if (to_lower_c(s[i]) != lit[i]) return 0;
    }
    return 1;
}

static int edit_dist_ci(const char *s, size_t n, const char *target) {
    size_t m = strlen(target);
    int prev[12], cur[12];
    for (size_t j = 0; j <= m; j++) prev[j] = (int)j;
    for (size_t i = 0; i < n; i++) {
        char ca = to_lower_c(s[i]);
        cur[0] = (int)(i + 1);
        for (size_t j = 0; j < m; j++) {
            int cost = (ca != target[j]) ? 1 : 0;
            int a = prev[j + 1] + 1;
            int b = cur[j] + 1;
            int c = prev[j] + cost;
            int mn = a < b ? a : b;
            cur[j + 1] = mn < c ? mn : c;
        }
        memcpy(prev, cur, (m + 1) * sizeof(int));
    }
    return prev[m];
}

static int word_matches_unit(const char *s, size_t len, char unit) {
    char first = len > 0 ? to_lower_c(s[0]) : '\0';
    if (unit == 's') {
        if (word_eq_ci(s, len, "sec") || word_eq_ci(s, len, "secs")) return 1;
        return len >= 5 && len <= 9 && first == 's' &&
               (edit_dist_ci(s, len, "second") <= 2 || edit_dist_ci(s, len, "seconds") <= 2);
    }
    if (unit == 'm') {
        if (word_eq_ci(s, len, "min") || word_eq_ci(s, len, "mins")) return 1;
        return len >= 5 && len <= 9 && first == 'm' &&
               (edit_dist_ci(s, len, "minute") <= 2 || edit_dist_ci(s, len, "minutes") <= 2);
    }
    if (unit == 'h') {
        if (word_eq_ci(s, len, "hr") || word_eq_ci(s, len, "hrs")) return 1;
        if (len < 3 || len > 7 || first != 'h') return 0;
        int has_ou = 0, has_r = 0;
        for (size_t i = 0; i < len; i++) {
            char c = to_lower_c(s[i]);
            if (c == 'o' || c == 'u') has_ou = 1;
            if (c == 'r') has_r = 1;
        }
        if (!has_ou) return 0;
        int d1 = edit_dist_ci(s, len, "hour");
        int d2 = edit_dist_ci(s, len, "hours");
        int d = d1 < d2 ? d1 : d2;
        return d <= (has_r ? 2 : 1);
    }
    return 0;
}

static int timer_unit_direct(const char *msg, char unit) {
    const char *p = msg;
    while (*p) {
        if (is_digit_c(*p)) {
            while (is_digit_c(*p)) p++;
            if (*p && to_lower_c(*p) == unit && !is_alpha_c(p[1])) return 1;
        } else if (is_alpha_c(*p)) {
            const char *s = p;
            while (is_alpha_c(*p)) p++;
            if (word_matches_unit(s, (size_t)(p - s), unit)) return 1;
        } else {
            p++;
        }
    }
    return 0;
}

static int timer_unit_rank(char u) {
    if (u == 's') return 1;
    if (u == 'm') return 2;
    if (u == 'h') return 3;
    return 0;
}

static int parse_timer_units(const char *arg, char *u1, char *u2) {
    *u1 = 0;
    *u2 = 0;
    const char *p = arg;
    for (int slot = 0; slot < 2; slot++) {
        int digits = 0;
        while (is_digit_c(*p)) { digits++; p++; }
        if (digits < 1 || digits > 6) return 0;
        int r = timer_unit_rank(*p);
        if (r == 0) return 0;
        if (slot == 0) {
            *u1 = *p++;
            if (*p == '\0') return 1;
        } else {
            if (r >= timer_unit_rank(*u1)) return 0;
            *u2 = *p++;
            return *p == '\0';
        }
    }
    return 0;
}

static int count_half_dec(const char *msg, const char *tok, size_t len) {
    int count = 0;
    const char *p = msg;
    while (*p) {
        if (is_digit_c(*p)) {
            const char *s = p;
            while (is_digit_c(*p)) p++;
            if (*p == '.' && p[1] == '5' && !is_digit_c(p[2]) && p[2] != '.') {
                if (!tok || ((size_t)(p - s) == len && memcmp(s, tok, len) == 0)) count++;
                p += 2;
            }
        } else {
            p++;
        }
    }
    return count;
}

static int timer_unit_grounded(const char *msg, char unit) {
    if (timer_unit_direct(msg, unit)) return 1;
    int has_h = timer_unit_direct(msg, 'h');
    int has_m = timer_unit_direct(msg, 'm');
    int has_half_dec = count_half_dec(msg, NULL, 0) > 0;
    if (unit == 'm' && (msg_has_word(msg, "half") || msg_has_word(msg, "quarter") || has_half_dec) &&
        has_h && !has_m) {
        return 1;
    }
    return unit == 's' && (msg_has_word(msg, "half") || has_half_dec) && has_m && !has_h;
}

static int msg_has_any_digit(const char *msg) {
    for (const char *p = msg; *p; p++) {
        if (is_digit_c(*p)) return 1;
    }
    return 0;
}

static int count_char(const char *msg, char target) {
    int count = 0;
    for (const char *p = msg; *p; p++) {
        if (*p == target) count++;
    }
    return count;
}

static int count_word_grounded(QuipToolKind kind, const char *msg, const char *tok, size_t len,
                               char u1, char u2) {
    static const struct { const char *word; const char *num; } kWords[] = {
        {"zero", "0"}, {"one", "1"}, {"two", "2"}, {"three", "3"}, {"four", "4"},
        {"five", "5"}, {"six", "6"}, {"seven", "7"}, {"eight", "8"}, {"nine", "9"},
        {"ten", "10"}, {"eleven", "11"}, {"twelve", "12"}, {"thirteen", "13"},
        {"fourteen", "14"}, {"fifteen", "15"}, {"sixteen", "16"}, {"seventeen", "17"},
        {"eighteen", "18"}, {"nineteen", "19"}, {"twenty", "20"}, {"thirty", "30"},
        {"forty", "40"}, {"fifty", "50"}, {"sixty", "60"}, {"seventy", "70"},
        {"eighty", "80"}, {"ninety", "90"}, {"hundred", "100"},
        {"thousand", "1000"}, {"million", "1000000"},
    };
    int count = 0;
    for (size_t i = 0; i < sizeof(kWords) / sizeof(kWords[0]); i++) {
        if (strlen(kWords[i].num) == len && memcmp(kWords[i].num, tok, len) == 0) {
            count += count_word(msg, kWords[i].word);
        }
    }
    if (len == 2 && memcmp(tok, "25", 2) == 0 &&
        msg_has_word(msg, "twenty") && msg_has_word(msg, "five")) {
        count++;
    }
    if (len == 2 && memcmp(tok, "45", 2) == 0 &&
        msg_has_word(msg, "forty") && msg_has_word(msg, "five")) {
        count++;
    }
    if (kind == QUIP_TOOL_TIMER || kind == QUIP_TOOL_CANCEL_TIMER) {
        int has_h = timer_unit_direct(msg, 'h');
        int has_m = timer_unit_direct(msg, 'm');
        int has_u_m = (u1 == 'm' || u2 == 'm');
        int has_u_s = (u1 == 's' || u2 == 's');
        if (len == 1 && tok[0] == '1' && !msg_has_any_digit(msg) &&
            (msg_has_word(msg, "a") || msg_has_word(msg, "an"))) {
            count++;
        }
        if ((has_h && !has_m) || (has_m && !has_h)) {
            count += count_half_dec(msg, tok, len);
        }
        if (len == 2 && memcmp(tok, "30", 2) == 0 &&
            (msg_has_word(msg, "half") || count_half_dec(msg, NULL, 0) > 0) &&
            ((has_u_m && has_h && !has_m) || (has_u_s && has_m && !has_h))) {
            count++;
        }
        if (len == 2 && memcmp(tok, "15", 2) == 0 && msg_has_word(msg, "quarter") &&
            has_u_m && has_h && !has_m) {
            count++;
        }
        if (len == 1 && tok[0] == '2') {
            count += count_word(msg, "couple");
        }
    } else if (kind == QUIP_TOOL_CALC) {
        if (len == 1 && tok[0] == '2') {
            count += count_word(msg, "half") + count_word(msg, "double") + count_word(msg, "twice");
        } else if (len == 1 && tok[0] == '3') {
            count += count_word(msg, "triple");
        } else if (len == 1 && tok[0] == '4') {
            count += count_word(msg, "quarter");
        } else if (len == 3 && memcmp(tok, "100", 3) == 0) {
            count += count_word(msg, "percent") + count_char(msg, '%');
        }
    }
    return count;
}

static int count_scaled_grounded(const char *msg, const char *tok, size_t len) {
    for (size_t i = 0; i < len; i++) {
        if (tok[i] == '.') return 0;
    }
    int count = 0;
    if (len > 6 && memcmp(tok + len - 6, "000000", 6) == 0) {
        size_t plen = len - 6;
        if (!(plen == 1 && tok[0] == '1')) {
            int s_cnt = count_word(msg, "million");
            if (s_cnt > 0) {
                int p_cnt = count_exact_num(msg, tok, plen) +
                            count_word_grounded(QUIP_TOOL_CALC, msg, tok, plen, 0, 0);
                count += p_cnt < s_cnt ? p_cnt : s_cnt;
            }
        }
    }
    if (len > 3 && memcmp(tok + len - 3, "000", 3) == 0) {
        size_t plen = len - 3;
        if (!(plen == 1 && tok[0] == '1')) {
            int s_cnt = count_word(msg, "thousand");
            if (s_cnt > 0) {
                int p_cnt = count_exact_num(msg, tok, plen) +
                            count_word_grounded(QUIP_TOOL_CALC, msg, tok, plen, 0, 0);
                count += p_cnt < s_cnt ? p_cnt : s_cnt;
            }
        }
    }
    return count;
}

int quip_tool_args_grounded(const QuipCall *call, const char *user_msg, const char *prev_result) {
    if (!call || !user_msg) return 0;
    if (strstr(user_msg, "<|") != NULL) return 0;
    if (call->kind == QUIP_TOOL_TIME) return 1;
    if (call->kind == QUIP_TOOL_NONE) return 0;
    if (call->kind == QUIP_TOOL_CANCEL_TIMER &&
        (call->arg[0] == '\0' || strcmp(call->arg, "all") == 0)) {
        return 1;
    }
    char u1 = 0, u2 = 0;
    if (call->kind == QUIP_TOOL_TIMER || call->kind == QUIP_TOOL_CANCEL_TIMER) {
        if (!parse_timer_units(call->arg, &u1, &u2)) return 0;
        if (!timer_unit_grounded(user_msg, u1) || (u2 && !timer_unit_grounded(user_msg, u2))) {
            return 0;
        }
    }

    const char *prev_abs = (prev_result && prev_result[0] == '-') ? prev_result + 1 : prev_result;
    size_t prev_len = prev_abs ? strlen(prev_abs) : 0;
    int has_square = (call->kind == QUIP_TOOL_CALC) &&
                     (msg_has_word(user_msg, "square") || msg_has_word(user_msg, "squared"));

    int found_any = 0;
    const char *p = call->arg;
    while (*p) {
        if (is_digit_c(*p)) {
            const char *s = p;
            while (is_digit_c(*p)) p++;
            if (*p == '.' && is_digit_c(p[1])) {
                p++;
                while (is_digit_c(*p)) p++;
            }
            size_t len = (size_t)(p - s);
            found_any = 1;
            int need = count_exact_num(call->arg, s, len);
            int have = count_exact_num(user_msg, s, len) +
                       ((prev_len == len && len > 0 && memcmp(prev_abs, s, len) == 0) ? 1 : 0) +
                       count_word_grounded(call->kind, user_msg, s, len, u1, u2) +
                       (call->kind == QUIP_TOOL_CALC ? count_scaled_grounded(user_msg, s, len) : 0);
            if (has_square) have *= 2;
            if (have < need) return 0;
        } else {
            p++;
        }
    }
    return found_any;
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
