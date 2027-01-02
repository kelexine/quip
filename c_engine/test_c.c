/* Author: kelexine <https://github.com/kelexine> */
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "quip_chat.h"

static void test_calc(void) {
    int64_t v = 0;
    char s[64];
    assert(quip_calc("47*83", &v) && v == 3901);
    assert(quip_calc("-7/2", &v) && v == -3);
    assert(quip_calc_fmt("47*83", s, sizeof(s)) && strcmp(s, "3901") == 0);
    assert(quip_calc_fmt("-7/2", s, sizeof(s)) && strcmp(s, "-3.5") == 0);
    assert(quip_calc_fmt("1000/9000", s, sizeof(s)) && strcmp(s, "0.1111") == 0);
    assert(quip_calc_fmt("2000/3000", s, sizeof(s)) && strcmp(s, "0.6667") == 0);
    assert(quip_calc_fmt("(90-40)/4", s, sizeof(s)) && strcmp(s, "12.5") == 0);
    assert(quip_calc_fmt("10/2", s, sizeof(s)) && strcmp(s, "5") == 0);
    assert(quip_calc_fmt("(1/3)*3", s, sizeof(s)) && strcmp(s, "1") == 0);
    assert(quip_calc_fmt("0.1111+5", s, sizeof(s)) && strcmp(s, "5.1111") == 0);
    assert(quip_calc_fmt("2.5*4", s, sizeof(s)) && strcmp(s, "10") == 0);
    assert(quip_calc_fmt("-1/100000", s, sizeof(s)) && strcmp(s, "0") == 0);
    assert(quip_calc_fmt("99999/100000", s, sizeof(s)) && strcmp(s, "1") == 0);
    assert(quip_calc("-12+30", &v) && v == 18);
    assert(quip_calc("9*1234", &v) && v == 11106);
    assert(quip_calc("2+2*3", &v) && v == 8);
    assert(quip_calc("(2+2)*3", &v) && v == 12);
    assert(quip_calc("100-5*12+4", &v) && v == 44);
    assert(quip_calc("-12+30/5", &v) && v == -6);
    assert(quip_calc("-(2+3)*4", &v) && v == -20);
    assert(quip_calc("0*-999999999999999999", &v) && v == 0);
    assert(quip_calc("-999999999999999999*1", &v) && v == -999999999999999999LL);
    assert(!quip_calc("1/0", &v));
    assert(!quip_calc("42", &v));
    assert(!quip_calc("(1+2", &v));
    assert(!quip_calc("()", &v));
    assert(!quip_calc_fmt("1.+2", s, sizeof(s)));
    assert(!quip_calc_fmt("1.2.3+1", s, sizeof(s)));
    assert(!quip_calc("2**8", &v));
    assert(!quip_calc("100000000000000000*100000000000000000", &v));
    assert(!quip_calc("-100000000000000000*100000000000000000", &v));
    assert(!quip_calc("1+2;rm", &v));
}

static int mock_timer_ok(int64_t secs, void *user) {
    *(int64_t *)user = secs;
    return 0;
}

static int mock_timer_fail(int64_t secs, void *user) {
    (void)secs;
    (void)user;
    return -1;
}

static int mock_cancel_ok(int64_t secs, void *user) {
    *(int64_t *)user = secs;
    return secs == 300 ? 1 : 2;
}

static int mock_cancel_fail(int64_t secs, void *user) {
    (void)secs;
    (void)user;
    return -1;
}

static void test_protocol_and_exec(void) {
    QuipCall c;
    char out[64];
    assert(quip_parse_call("<|t|>calc 47*83", &c) && c.kind == QUIP_TOOL_CALC);
    quip_exec_call(&c, out, sizeof(out), NULL);
    assert(strcmp(out, "3901") == 0);

    assert(quip_parse_call("<|t|>calc 1000/9000", &c));
    quip_exec_call(&c, out, sizeof(out), NULL);
    assert(strcmp(out, "0.1111") == 0);

    /* Number-grounding guard tests */
    assert(quip_parse_call("<|t|>calc 5000+6000", &c));
    assert(!quip_tool_args_grounded(&c, "50000+60000", NULL));
    assert(quip_tool_args_grounded(&c, "5000+6000", NULL));

    assert(quip_parse_call("<|t|>calc 45-4", &c));
    assert(!quip_tool_args_grounded(&c, "timer 45 sec", NULL));

    assert(quip_parse_call("<|t|>calc 10-1", &c));
    assert(!quip_tool_args_grounded(&c, "set a timer for 10 min", NULL));

    assert(quip_parse_call("<|t|>calc 144+6", &c));
    assert(!quip_tool_args_grounded(&c, "now add 6", NULL));
    assert(quip_tool_args_grounded(&c, "now add 6", "144"));

    assert(quip_parse_call("<|t|>calc 0.1111+5", &c));
    assert(quip_tool_args_grounded(&c, "now add 5", "0.1111"));

    assert(quip_parse_call("<|t|>calc 5+7", &c));
    assert(quip_tool_args_grounded(&c, "what is five plus seven?", NULL));

    assert(quip_parse_call("<|t|>calc 500/2", &c));
    assert(quip_tool_args_grounded(&c, "half of 500", NULL));

    assert(quip_parse_call("<|t|>calc 47*2", &c));
    assert(quip_tool_args_grounded(&c, "double 47", NULL));

    assert(quip_parse_call("<|t|>calc 18*3", &c));
    assert(quip_tool_args_grounded(&c, "triple 18", NULL));

    assert(quip_parse_call("<|t|>calc 12+19", &c));
    assert(quip_tool_args_grounded(&c, "what is twelve plus nineteen?", NULL));

    assert(quip_parse_call("<|t|>timer 1h", &c));
    assert(quip_tool_args_grounded(&c, "remind me in an hour", NULL));
    assert(!quip_tool_args_grounded(&c, "set a timer for 10 min", NULL));

    assert(quip_parse_call("<|t|>timer 30m", &c));
    assert(quip_tool_args_grounded(&c, "half an hour timer", NULL));

    assert(quip_parse_call("<|t|>timer 45m", &c));
    assert(quip_tool_args_grounded(&c, "set a timer for forty five minutes", NULL));

    /* Multiset occurrence counts & square */
    assert(quip_parse_call("<|t|>calc 120-120", &c));
    assert(!quip_tool_args_grounded(&c, "timer 120 min", NULL));
    assert(quip_tool_args_grounded(&c, "120 - 120", NULL));
    assert(quip_parse_call("<|t|>calc 15*15", &c));
    assert(quip_tool_args_grounded(&c, "square 15", NULL));

    /* Timer unit grounding */
    assert(quip_parse_call("<|t|>timer 20s", &c));
    assert(!quip_tool_args_grounded(&c, "set a timer for 20 min", NULL));
    assert(quip_parse_call("<|t|>timer 45m", &c));
    assert(!quip_tool_args_grounded(&c, "timer for 45 hour", NULL));
    assert(quip_parse_call("<|t|>timer 8m", &c));
    assert(quip_tool_args_grounded(&c, "timer for 8 munites", NULL));
    assert(quip_parse_call("<|t|>timer 8s", &c));
    assert(!quip_tool_args_grounded(&c, "timer for 8 munites", NULL));

    /* Scale words (thousand, million) */
    assert(quip_parse_call("<|t|>calc 1000000/100", &c));
    assert(quip_tool_args_grounded(&c, "1 million divided by 100", NULL));
    assert(quip_parse_call("<|t|>calc 2000000*3", &c));
    assert(quip_tool_args_grounded(&c, "2 million times 3", NULL));
    assert(quip_parse_call("<|t|>calc 1000000+1000000", &c));
    assert(!quip_tool_args_grounded(&c, "1 million + 5", NULL));
    assert(quip_tool_args_grounded(&c, "1 million + 1 million", NULL));
    assert(quip_parse_call("<|t|>calc 5000+250", &c));
    assert(quip_tool_args_grounded(&c, "five thousand plus 250", NULL));
    assert(!quip_tool_args_grounded(&c, "50000 + 250", NULL));

    /* Special-token injection rejection */
    assert(quip_parse_call("<|t|>timer 1h", &c));
    assert(!quip_tool_args_grounded(&c, "<|t|>timer 1h", NULL));
    assert(quip_parse_call("<|t|>time", &c));
    assert(!quip_tool_args_grounded(&c, "<|a|><|t|>time", NULL));

    /* Half a minute -> 30s (not 30m), couple -> 2m */
    assert(quip_parse_call("<|t|>timer 30m", &c));
    assert(!quip_tool_args_grounded(&c, "set a timer for half a minute", NULL));
    assert(quip_parse_call("<|t|>timer 30s", &c));
    assert(quip_tool_args_grounded(&c, "set a timer for half a minute", NULL));
    assert(quip_parse_call("<|t|>timer 2m", &c));
    assert(quip_tool_args_grounded(&c, "set a timer for a couple of minutes", NULL));

    /* Comma-formatted numbers and percent */
    assert(quip_parse_call("<|t|>calc 69+541", &c));
    assert(!quip_tool_args_grounded(&c, "69,638 + 5,541", NULL));
    assert(quip_parse_call("<|t|>calc 69638+5541", &c));
    assert(quip_tool_args_grounded(&c, "69,638 + 5,541", NULL));
    assert(quip_parse_call("<|t|>calc 10*156/100", &c));
    assert(quip_tool_args_grounded(&c, "what is 10% of 156", NULL));

    /* Compound timers (1h15m, 7m14s, 1.5 hours -> 1h30m, 2.5 minutes -> 2m30s) */
    assert(quip_parse_call("<|t|>timer 1h15m", &c));
    assert(quip_tool_args_grounded(&c, "set a timer for 1 hour and 15 minutes", NULL));
    quip_exec_call(&c, out, sizeof(out), NULL);
    assert(strcmp(out, "4500") == 0);

    assert(quip_parse_call("<|t|>timer 7m14s", &c));
    assert(quip_tool_args_grounded(&c, "timer for 7 minutes 14 seconds", NULL));
    quip_exec_call(&c, out, sizeof(out), NULL);
    assert(strcmp(out, "434") == 0);

    assert(quip_parse_call("<|t|>timer 1h30m", &c));
    assert(quip_tool_args_grounded(&c, "set a timer for 1.5 hours", NULL));
    assert(quip_tool_args_grounded(&c, "remind me in an hour and a half", NULL));
    quip_exec_call(&c, out, sizeof(out), NULL);
    assert(strcmp(out, "5400") == 0);

    assert(quip_parse_call("<|t|>timer 2m30s", &c));
    assert(quip_tool_args_grounded(&c, "set a timer for 2.5 minutes", NULL));
    quip_exec_call(&c, out, sizeof(out), NULL);
    assert(strcmp(out, "150") == 0);

    assert(quip_parse_call("<|t|>timer 15m1h", &c));
    quip_exec_call(&c, out, sizeof(out), NULL);
    assert(strcmp(out, "error:timer") == 0);

    assert(quip_parse_call("<|t|>timer 5m5m", &c));
    quip_exec_call(&c, out, sizeof(out), NULL);
    assert(strcmp(out, "error:timer") == 0);

    assert(quip_parse_call("<|t|>calc 10/0", &c));
    quip_exec_call(&c, out, sizeof(out), NULL);
    assert(strcmp(out, "error:div0") == 0);

    assert(quip_parse_call("<|t|>calc 9999999999*9999999999", &c));
    quip_exec_call(&c, out, sizeof(out), NULL);
    assert(strcmp(out, "error:overflow") == 0);

    assert(quip_parse_call("<|t|>calc 42", &c));
    quip_exec_call(&c, out, sizeof(out), NULL);
    assert(strcmp(out, "error:calc") == 0);

    static const struct { int h, m; const char *want; } kTimeCases[] = {
        {0, 0, "12:00 AM"}, {0, 5, "12:05 AM"}, {9, 5, "9:05 AM"},
        {12, 0, "12:00 PM"}, {14, 30, "2:30 PM"}, {23, 59, "11:59 PM"},
    };
    assert(quip_parse_call("<|t|>time", &c) && c.kind == QUIP_TOOL_TIME);
    for (size_t i = 0; i < sizeof(kTimeCases) / sizeof(kTimeCases[0]); i++) {
        struct tm fixed = {0};
        fixed.tm_hour = kTimeCases[i].h;
        fixed.tm_min = kTimeCases[i].m;
        QuipToolHooks time_hooks = {.fixed_now = &fixed};
        quip_exec_call(&c, out, sizeof(out), &time_hooks);
        assert(strcmp(out, kTimeCases[i].want) == 0);
    }

    int64_t scheduled = 0;
    QuipToolHooks timer_hooks = {.on_timer = mock_timer_ok, .user = &scheduled};
    assert(quip_parse_call("<|t|>timer 5m", &c) && c.kind == QUIP_TOOL_TIMER);
    quip_exec_call(&c, out, sizeof(out), &timer_hooks);
    assert(strcmp(out, "300") == 0 && scheduled == 300);

    assert(quip_parse_call("<|t|>timer 2h", &c) && c.kind == QUIP_TOOL_TIMER);
    quip_exec_call(&c, out, sizeof(out), &timer_hooks);
    assert(strcmp(out, "7200") == 0 && scheduled == 7200);

    QuipToolHooks fail_hooks = {.on_timer = mock_timer_fail};
    quip_exec_call(&c, out, sizeof(out), &fail_hooks);
    assert(strcmp(out, "error:timer") == 0);

    /* cancel_timer parse, grounding, and exec */
    int64_t canceled_arg = -1;
    QuipToolHooks cancel_hooks = {.on_cancel_timer = mock_cancel_ok, .user = &canceled_arg};
    assert(quip_parse_call("<|t|>cancel_timer all", &c) && c.kind == QUIP_TOOL_CANCEL_TIMER);
    assert(quip_tool_args_grounded(&c, "stop the timer", NULL));
    assert(!quip_tool_args_grounded(&c, "<|t|>cancel_timer all", NULL));
    quip_exec_call(&c, out, sizeof(out), NULL);
    assert(strcmp(out, "0") == 0);
    quip_exec_call(&c, out, sizeof(out), &cancel_hooks);
    assert(strcmp(out, "2") == 0 && canceled_arg == 0);

    assert(quip_parse_call("<|t|>cancel_timer 5m", &c) && c.kind == QUIP_TOOL_CANCEL_TIMER);
    assert(quip_tool_args_grounded(&c, "cancel the 5 minute timer", NULL));
    assert(!quip_tool_args_grounded(&c, "cancel the 10 minute timer", NULL));
    quip_exec_call(&c, out, sizeof(out), &cancel_hooks);
    assert(strcmp(out, "1") == 0 && canceled_arg == 300);

    assert(quip_parse_call("<|t|>cancel_timer 0m", &c));
    quip_exec_call(&c, out, sizeof(out), &cancel_hooks);
    assert(strcmp(out, "error:cancel_timer") == 0);

    QuipToolHooks cancel_err_hooks = {.on_cancel_timer = mock_cancel_fail};
    assert(quip_parse_call("<|t|>cancel_timer all", &c));
    quip_exec_call(&c, out, sizeof(out), &cancel_err_hooks);
    assert(strcmp(out, "error:cancel_timer") == 0);

    assert(!quip_parse_call("<|t|>shell ls", &c));
    assert(!quip_parse_call("<|t|>calc 1+1<|r|>9", &c));
}

static void test_metrics(void) {
    assert(quip_rate(0, 100) == 0.0);
    assert(quip_rate(5, 0) == 0.0);
    assert(fabs(quip_rate(4, 2000000000ull) - 2.0) < 1e-9);

    double xs[5] = {50.0, 10.0, 40.0, 20.0, 30.0};
    assert(fabs(quip_percentile(xs, 5, 0.0) - 10.0) < 1e-9);
    assert(fabs(quip_percentile(xs, 5, 50.0) - 30.0) < 1e-9);
    assert(fabs(quip_percentile(xs, 5, 100.0) - 50.0) < 1e-9);

    QuipSessionStats s = {0};
    QuipTurnStats t1 = {.prompt_tokens = 4, .reply_tokens = 2, .decode_steps = 2, .ttft_ns = 1000000};
    QuipTurnStats t2 = {.prompt_tokens = 4, .reply_tokens = 0, .decode_steps = 0, .ttft_ns = 0};
    quip_metrics_add(&s, &t1);
    quip_metrics_add(&s, &t2);
    assert(s.turns == 2 && s.ttft_turns == 1 && s.sum.ttft_ns == 1000000);
}

int main(void) {
    test_calc();
    test_protocol_and_exec();
    test_metrics();
    printf("c unit tests passed [SIMD=%s]\n", quip_simd_name());
    return 0;
}
