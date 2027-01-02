/* Author: kelexine <https://github.com/kelexine> */
/* Thin CLI wrapper over libquip (quip_chat.h) with active timer tracking and benchmark metrics. */
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "quip_chat.h"

#define MAX_TIMERS 16

typedef struct {
    uint64_t due_ns;
    int64_t secs;
    int active;
} ActiveTimer;

typedef struct {
    int quiet;
    int json_mode;
    ActiveTimer timers[MAX_TIMERS];
} CliCtx;

static volatile sig_atomic_t g_stop = 0;
static void on_sigint(int sig) { (void)sig; g_stop = 1; }

static int parse_double(const char *s, double lo, double hi, double *out) {
    if (!s || !*s) return 0;
    char *end = NULL;
    errno = 0;
    double v = strtod(s, &end);
    if (errno || *end || !isfinite(v) || v < lo || v > hi) return 0;
    *out = v;
    return 1;
}

static int parse_int(const char *s, long long lo, long long hi, long long *out) {
    if (!s || !*s) return 0;
    char *end = NULL;
    errno = 0;
    long long v = strtoll(s, &end, 10);
    if (errno || *end || v < lo || v > hi) return 0;
    *out = v;
    return 1;
}

static int usage(const char *prog, int code) {
    fprintf(code ? stderr : stdout,
        "usage: %s -m MODEL.qbin [options]\n"
        "  -m PATH       path to exported .qbin model (required)\n"
        "  -p TEXT       one-shot prompt\n"
        "  -b N          benchmark: N greedy runs with p50/p95/min/max stats (1-10000)\n"
        "  -t TEMP       temperature 0-5, 0 = greedy (default 0.5)\n"
        "  -k TOP_P      0.01-1 (default 0.85)\n"
        "  -r PENALTY    repetition penalty 1-2 (default 1.12)\n"
        "  -n TOKENS     max reply tokens 1-%d (default 48)\n"
        "  -s SEED       RNG seed (integer)\n"
        "  -L LOOPS      inference loop count 1..model_loops (default model max)\n"
        "  -K            [experimental] last-loop KV caching (degrades quality when loops > 1)\n"
        "  -T            disable automatic tool execution\n"
        "  -j            output metrics as JSON\n"
        "  -q            hide per-turn metrics\n"
        "  -P TEXT       parity mode: dump BPE ids, first-token logits, and greedy rollout\n"
        "  -h            show help\n", prog, QUIP_CHAT_MAX_NEW);
    return code;
}

static void cli_on_token(const char *piece, void *user) {
    (void)user;
    fputs(piece, stdout);
    fflush(stdout);
}

static void cli_on_tool(QuipToolKind kind, const char *arg, const char *result, void *user) {
    const CliCtx *ctx = (const CliCtx *)user;
    if (ctx && !ctx->quiet) {
        printf("[tool %s(%s) -> %s] ", quip_tool_name(kind), arg, result);
        fflush(stdout);
    }
}

static int cli_on_timer(int64_t seconds, void *user) {
    CliCtx *ctx = (CliCtx *)user;
    if (!ctx) return 0;
    uint64_t now = quip_now_ns();
    for (int i = 0; i < MAX_TIMERS; i++) {
        if (!ctx->timers[i].active) {
            ctx->timers[i].active = 1;
            ctx->timers[i].secs = seconds;
            ctx->timers[i].due_ns = now + (uint64_t)seconds * 1000000000ull;
            return 0;
        }
    }
    return -1; /* timer slots full */
}

static int cli_on_cancel_timer(int64_t seconds, void *user) {
    CliCtx *ctx = (CliCtx *)user;
    if (!ctx) return 0;
    uint64_t now = quip_now_ns();
    int removed = 0;
    for (int i = 0; i < MAX_TIMERS; i++) {
        if (!ctx->timers[i].active) continue;
        if (now >= ctx->timers[i].due_ns) {
            ctx->timers[i].active = 0;
            continue;
        }
        if (seconds == 0 || ctx->timers[i].secs == seconds) {
            ctx->timers[i].active = 0;
            removed++;
        }
    }
    return removed;
}

static int cli_next_timer_timeout_ms(const CliCtx *ctx) {
    uint64_t now = quip_now_ns();
    int has = 0;
    uint64_t min_ns = 0;
    for (int i = 0; i < MAX_TIMERS; i++) {
        if (!ctx->timers[i].active) continue;
        uint64_t rem = ctx->timers[i].due_ns > now ? (ctx->timers[i].due_ns - now) : 0;
        if (!has || rem < min_ns) {
            min_ns = rem;
            has = 1;
        }
    }
    if (!has) return -1;
    if (min_ns == 0) return 0;
    uint64_t ms = (min_ns + 999999ull) / 1000000ull;
    if (ms < 1) ms = 1;
    if (ms > (uint64_t)INT_MAX) ms = (uint64_t)INT_MAX;
    return (int)ms;
}

static int cli_check_timers(CliCtx *ctx, int show_all, int clear_prompt) {
    uint64_t now = quip_now_ns();
    int any = 0, rang = 0;
    for (int i = 0; i < MAX_TIMERS; i++) {
        if (!ctx->timers[i].active) continue;
        any = 1;
        if (now >= ctx->timers[i].due_ns) {
            printf("%s\a[timer done: %llds]\n", (clear_prompt && !rang) ? "\r" : "",
                   (long long)ctx->timers[i].secs);
            ctx->timers[i].active = 0;
            rang = 1;
        } else if (show_all) {
            double rem = (double)(ctx->timers[i].due_ns - now) / 1e9;
            printf("[timer %d: %.1fs left of %llds]\n", i + 1, rem, (long long)ctx->timers[i].secs);
        }
    }
    if (show_all && !any) puts("(no active timers)");
    if (rang) fflush(stdout);
    return rang;
}

static void cli_wait_stdin_or_timers(CliCtx *ctx) {
    if (!isatty(STDIN_FILENO)) return;
    for (;;) {
        int timeout_ms = cli_next_timer_timeout_ms(ctx);
        if (timeout_ms < 0) return;
        struct pollfd pfd = {.fd = STDIN_FILENO, .events = POLLIN, .revents = 0};
        int rc = poll(&pfd, 1, timeout_ms);
        if (rc == 0) {
            if (cli_check_timers(ctx, 0, 1)) {
                fputs("You: ", stdout);
                fflush(stdout);
            }
            continue;
        }
        if (rc > 0 || errno != EINTR) return;
    }
}

static int run_parity(QuipChat *c, const char *text, int steps) {
    int ids[512];
    int n = quip_bpe_encode(&c->model, text, ids, 512);
    printf("BPE:");
    for (int i = 0; i < n; i++) printf(" %d", ids[i]);
    putchar('\n');

    quip_state_reset(&c->state, 1);
    for (int i = 0; i < n; i++) quip_step(&c->state, ids[i]);
    int dump_k = (int)c->model.h.vocab_size < 16 ? (int)c->model.h.vocab_size : 16;
    printf("LOGITS:");
    for (int i = 0; i < dump_k; i++) printf(" %.6f", c->state.logits[i]);
    putchar('\n');

    printf("GREEDY:");
    for (int s = 0; s < steps; s++) {
        int tok = quip_sample(&c->state, NULL, 0, 0.0f, 1.0f, 1.0f);
        printf(" %d", tok);
        if (tok == QUIP_TOK_END) break;
        quip_step(&c->state, tok);
    }
    putchar('\n');
    return 0;
}

static int run_benchmark(QuipChat *c, int runs, int json_mode) {
    c->cfg.temperature = 0.0f;
    c->cfg.enable_tools = 0;
    memset(&c->session, 0, sizeof(c->session));

    double *rates = malloc((size_t)runs * sizeof(double));
    if (!rates) return 1;
    int done = 0;
    for (int i = 0; i < runs && !g_stop; i++) {
        QuipTurnStats t;
        quip_state_reset(&c->state, 1);
        QuipChatStatus st = quip_chat_turn(c, "what is 47 times 83?", NULL, &g_stop, &t);
        if (st != QUIP_CHAT_OK && st != QUIP_CHAT_OK_AFTER_RESET) {
            free(rates);
            return 1;
        }
        rates[done++] = quip_rate(t.decode_steps, t.decode_ns);
    }
    quip_metrics_print_session(stdout, &c->session, quip_simd_name(),
                               quip_state_bytes(&c->state), json_mode);
    if (done > 0) {
        double pmin = quip_percentile(rates, done, 0.0);
        double p50  = quip_percentile(rates, done, 50.0);
        double p95  = quip_percentile(rates, done, 95.0);
        double pmax = quip_percentile(rates, done, 100.0);
        if (json_mode) {
            printf("{\"decode_min_tps\":%.2f,\"decode_p50_tps\":%.2f,"
                   "\"decode_p95_tps\":%.2f,\"decode_max_tps\":%.2f}\n",
                   pmin, p50, p95, pmax);
        } else {
            printf("[decode tk/s: min %.0f | p50 %.0f | p95 %.0f | max %.0f]\n",
                   pmin, p50, p95, pmax);
        }
    }
    free(rates);
    return 0;
}

static int cli_turn(QuipChat *c, CliCtx *ctx, const char *line) {
    QuipChatCallbacks cb = {
        .on_token        = cli_on_token,
        .on_tool         = cli_on_tool,
        .on_timer        = cli_on_timer,
        .on_cancel_timer = cli_on_cancel_timer,
        .fixed_now       = NULL,
        .user            = ctx
    };
    QuipTurnStats t;
    fputs("Quip: ", stdout);
    fflush(stdout);
    QuipChatStatus st = quip_chat_turn(c, line, &cb, &g_stop, &t);
    if (st == QUIP_CHAT_EMPTY)    { puts("(type something in ASCII)"); return 1; }
    if (st == QUIP_CHAT_TOO_LONG) { puts("(message too long)"); return 1; }
    putchar('\n');
    if (st == QUIP_CHAT_OK_AFTER_RESET) puts("(context was full, so it was reset)");
    if (!ctx->quiet) {
        quip_metrics_print_turn(stdout, &t, c->state.pos, c->state.max_seq, ctx->json_mode);
    }
    return 0;
}

static int run_repl(QuipChat *c, CliCtx *ctx) {
    char line[QUIP_CHAT_MAX_INPUT + 2];
    printf("Quip-1M native C engine [SIMD %s | %u params | state %.1f KiB]\n",
           quip_simd_name(),
           c->model.h.n_mxfp4_blocks * 32u + c->model.h.n_fp16_params,
           (double)quip_state_bytes(&c->state) / 1024.0);
    puts("Commands: /reset /stats /tools /timers /quit, Ctrl-C stops a reply.");

    for (;;) {
        g_stop = 0;
        cli_check_timers(ctx, 0, 0);
        fputs("\nYou: ", stdout);
        fflush(stdout);
        cli_wait_stdin_or_timers(ctx);
        if (!fgets(line, sizeof(line), stdin)) break;
        char *nl = strchr(line, '\n');
        if (nl) {
            *nl = '\0';
        } else if (!feof(stdin)) {
            int ch;
            while ((ch = getchar()) != '\n' && ch != EOF) {}
            puts("(message too long)");
            continue;
        }
        char *p = line;
        while (*p && isspace((unsigned char)*p)) p++;
        size_t plen = strlen(p);
        while (plen > 0 && isspace((unsigned char)p[plen - 1])) p[--plen] = '\0';
        if (!*p) continue;
        if (!strcmp(p, "/quit") || !strcmp(p, "/exit")) break;
        if (!strcmp(p, "/reset"))  { quip_chat_reset(c); puts("(cleared)"); continue; }
        if (!strcmp(p, "/timers")) { cli_check_timers(ctx, 1, 0); continue; }
        if (!strcmp(p, "/stats")) {
            quip_metrics_print_session(stdout, &c->session, quip_simd_name(),
                                       quip_state_bytes(&c->state), ctx->json_mode);
            continue;
        }
        if (!strcmp(p, "/tools")) {
            c->cfg.enable_tools = !c->cfg.enable_tools;
            printf("(tools %s)\n", c->cfg.enable_tools ? "on" : "off");
            continue;
        }
        cli_turn(c, ctx, p);
    }
    putchar('\n');
    cli_check_timers(ctx, 0, 0);
    quip_metrics_print_session(stdout, &c->session, quip_simd_name(),
                               quip_state_bytes(&c->state), ctx->json_mode);
    return 0;
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt = NULL;
    const char *parity_text = NULL;
    QuipChatConfig cfg = quip_chat_default_config((uint32_t)(time(NULL) ^ getpid()));
    CliCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    int runs = 0, opt;
    double dv;
    long long iv;

    while ((opt = getopt(argc, argv, "m:p:b:t:k:r:n:s:L:P:KTjqh")) != -1) {
        switch (opt) {
        case 'm': model_path = optarg; break;
        case 'p': prompt = optarg; break;
        case 'P': parity_text = optarg; break;
        case 'K': cfg.last_loop_kv = 1; break;
        case 'T': cfg.enable_tools = 0; break;
        case 'j': ctx.json_mode = 1; break;
        case 'q': ctx.quiet = 1; break;
        case 'h': return usage(argv[0], 0);
        case 'b': if (!parse_int(optarg, 1, 10000, &iv)) return usage(argv[0], 2); runs = (int)iv; break;
        case 't': if (!parse_double(optarg, 0.0, 5.0, &dv)) return usage(argv[0], 2); cfg.temperature = (float)dv; break;
        case 'k': if (!parse_double(optarg, 0.01, 1.0, &dv)) return usage(argv[0], 2); cfg.top_p = (float)dv; break;
        case 'r': if (!parse_double(optarg, 1.0, 2.0, &dv)) return usage(argv[0], 2); cfg.rep_penalty = (float)dv; break;
        case 'n': if (!parse_int(optarg, 1, QUIP_CHAT_MAX_NEW, &iv)) return usage(argv[0], 2); cfg.max_new = (int)iv; break;
        case 's': if (!parse_int(optarg, 0, 4294967295LL, &iv)) return usage(argv[0], 2); cfg.seed = (uint32_t)iv; break;
        case 'L': if (!parse_int(optarg, 1, QUIP_MAX_LOOPS, &iv)) return usage(argv[0], 2); cfg.n_loops = (int)iv; break;
        default:  return usage(argv[0], 2);
        }
    }
    if (optind < argc || !model_path) return usage(argv[0], 2);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sigint;
    sigaction(SIGINT, &sa, NULL);

    QuipChat chat;
    int lrc = quip_chat_open(&chat, model_path, &cfg);
    if (lrc != 0) {
        fprintf(stderr, "failed to load %s (err %d)\n", model_path, lrc);
        return 1;
    }
    if (chat.state.last_loop_kv && chat.state.n_loops_run > 1) {
        fputs("warning: -K (last-loop KV) is experimental and degrades quality when loops > 1\n", stderr);
    }

    int rc = 0;
    if (parity_text)  rc = run_parity(&chat, parity_text, cfg.max_new);
    else if (runs > 0) rc = run_benchmark(&chat, runs, ctx.json_mode);
    else if (prompt)  rc = cli_turn(&chat, &ctx, prompt);
    else              rc = run_repl(&chat, &ctx);

    quip_chat_close(&chat);
    return rc;
}
