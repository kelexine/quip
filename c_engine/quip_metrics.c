/* Author: kelexine <https://github.com/kelexine> */
#include "quip_metrics.h"

#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>

uint64_t quip_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

double quip_rate(int count, uint64_t ns) {
    return (count > 0 && ns > 0) ? (double)count * 1e9 / (double)ns : 0.0;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

double quip_percentile(double *vals, int n, double pct) {
    if (!vals || n <= 0) return 0.0;
    qsort(vals, (size_t)n, sizeof(double), cmp_double);
    if (pct <= 0.0) return vals[0];
    if (pct >= 100.0) return vals[n - 1];
    double idx = (pct / 100.0) * (double)(n - 1);
    int lo = (int)idx;
    int hi = lo + 1 < n ? lo + 1 : lo;
    double frac = idx - (double)lo;
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

#include <string.h>

long quip_peak_rss_kib(void) {
#if defined(__linux__)
    FILE *f = fopen("/proc/self/status", "r");
    if (f) {
        char line[256];
        long hwm = -1;
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "VmHWM:", 6) == 0) {
                char *p = line + 6;
                while (*p == ' ' || *p == '\t') p++;
                hwm = strtol(p, NULL, 10);
                break;
            }
        }
        fclose(f);
        if (hwm > 0) return hwm;
    }
#endif
    struct rusage u;
    if (getrusage(RUSAGE_SELF, &u) != 0) return -1;
#if defined(__APPLE__)
    return u.ru_maxrss / 1024L;
#else
    return u.ru_maxrss;
#endif
}

void quip_metrics_add(QuipSessionStats *s, const QuipTurnStats *t) {
    s->turns++;
    if (t->ttft_ns > 0) {
        s->ttft_turns++;
        s->sum.ttft_ns += t->ttft_ns;
    }
    s->sum.prompt_tokens += t->prompt_tokens;
    s->sum.reply_tokens  += t->reply_tokens;
    s->sum.decode_steps  += t->decode_steps;
    s->sum.tool_calls    += t->tool_calls;
    s->sum.prefill_ns    += t->prefill_ns;
    s->sum.decode_ns     += t->decode_ns;
    s->sum.tool_ns       += t->tool_ns;
}

void quip_metrics_print_turn(FILE *f, const QuipTurnStats *t,
                             int ctx_used, int ctx_max, int json_mode) {
    double prefill_tps = quip_rate(t->prompt_tokens, t->prefill_ns);
    double decode_tps  = quip_rate(t->decode_steps, t->decode_ns);
    double tpot_ms     = (t->decode_steps > 0) ? ((double)t->decode_ns / 1e6 / t->decode_steps) : 0.0;
    double ttft_ms     = (double)t->ttft_ns / 1e6;
    double tool_us     = (double)t->tool_ns / 1e3;

    if (json_mode) {
        fprintf(f, "{\"prompt_tokens\":%d,\"prefill_tps\":%.2f,\"ttft_ms\":%.3f,"
                   "\"reply_tokens\":%d,\"decode_tps\":%.2f,\"tpot_ms\":%.3f,"
                   "\"tool_calls\":%d,\"tool_us\":%.2f,\"ctx_used\":%d,\"ctx_max\":%d}\n",
                t->prompt_tokens, prefill_tps, ttft_ms, t->reply_tokens, decode_tps,
                tpot_ms, t->tool_calls, tool_us, ctx_used, ctx_max);
        return;
    }
    fprintf(f, "[prefill %d tok @ %.0f tk/s | ttft %.2f ms | decode %d tok @ %.0f tk/s (%.2f ms/tok)",
            t->prompt_tokens, prefill_tps, ttft_ms, t->reply_tokens, decode_tps, tpot_ms);
    if (t->tool_calls > 0) {
        fprintf(f, " | tools %d (%.1f us)", t->tool_calls, tool_us);
    }
    fprintf(f, " | ctx %d/%d]\n", ctx_used, ctx_max);
}

void quip_metrics_print_session(FILE *f, const QuipSessionStats *s,
                                const char *simd_name, size_t state_bytes, int json_mode) {
    if (s->turns == 0) {
        fprintf(f, json_mode ? "{\"turns\":0}\n" : "[no turns yet]\n");
        return;
    }
    double prefill_tps = quip_rate(s->sum.prompt_tokens, s->sum.prefill_ns);
    double decode_tps  = quip_rate(s->sum.decode_steps, s->sum.decode_ns);
    double tpot_ms     = (s->sum.decode_steps > 0)
                         ? ((double)s->sum.decode_ns / 1e6 / s->sum.decode_steps) : 0.0;
    double avg_ttft    = (s->ttft_turns > 0)
                         ? ((double)s->sum.ttft_ns / 1e6 / s->ttft_turns) : 0.0;
    long rss_kib       = quip_peak_rss_kib();

    if (json_mode) {
        fprintf(f, "{\"turns\":%d,\"in_tokens\":%d,\"out_tokens\":%d,\"tool_calls\":%d,"
                   "\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"tpot_ms\":%.3f,"
                   "\"avg_ttft_ms\":%.3f,\"state_kib\":%.2f,\"peak_rss_kib\":%ld,\"simd\":\"%s\"}\n",
                s->turns, s->sum.prompt_tokens, s->sum.reply_tokens, s->sum.tool_calls,
                prefill_tps, decode_tps, tpot_ms, avg_ttft,
                (double)state_bytes / 1024.0, rss_kib, simd_name);
        return;
    }
    fprintf(f, "[session: %d turns | %d in / %d out tok | tools %d | prefill %.0f tk/s | "
               "decode %.0f tk/s (%.2f ms/tok) | avg ttft %.2f ms | state %.1f KiB | "
               "peak RSS %ld KiB | SIMD %s]\n",
            s->turns, s->sum.prompt_tokens, s->sum.reply_tokens, s->sum.tool_calls,
            prefill_tps, decode_tps, tpot_ms, avg_ttft,
            (double)state_bytes / 1024.0, rss_kib, simd_name);
}
