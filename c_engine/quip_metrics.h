/* Author: kelexine <https://github.com/kelexine> */
#ifndef QUIP_METRICS_H
#define QUIP_METRICS_H

#include <stdint.h>
#include <stdio.h>

typedef struct {
    int prompt_tokens;
    int reply_tokens;
    int decode_steps;
    int tool_calls;
    uint64_t prefill_ns;
    uint64_t ttft_ns;
    uint64_t decode_ns;
    uint64_t tool_ns;
} QuipTurnStats;

typedef struct {
    int turns;
    int ttft_turns; /* turns that actually emitted >= 1 token */
    QuipTurnStats sum;
} QuipSessionStats;

uint64_t quip_now_ns(void);
double   quip_rate(int count, uint64_t ns);
double   quip_percentile(double *vals, int n, double pct);
long     quip_peak_rss_kib(void);
void     quip_metrics_add(QuipSessionStats *s, const QuipTurnStats *t);
void     quip_metrics_print_turn(FILE *f, const QuipTurnStats *t,
                                 int ctx_used, int ctx_max, int json_mode);
void     quip_metrics_print_session(FILE *f, const QuipSessionStats *s,
                                    const char *simd_name, size_t state_bytes, int json_mode);

#endif
