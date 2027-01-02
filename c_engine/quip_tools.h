/* Author: kelexine <https://github.com/kelexine> */
#ifndef QUIP_TOOLS_H
#define QUIP_TOOLS_H

#include <stdint.h>
#include <time.h>

typedef enum {
    QUIP_TOOL_NONE = 0,
    QUIP_TOOL_CALC,
    QUIP_TOOL_TIME,
    QUIP_TOOL_TIMER,
    QUIP_TOOL_CANCEL_TIMER
} QuipToolKind;

typedef struct {
    QuipToolKind kind;
    char arg[64];
} QuipCall;

/* Optional hooks for host/JNI integration (e.g. Android AlarmManager for timer).
 * on_timer returns 0 on success, non-zero to report "error" back to the model.
 * on_cancel_timer takes seconds (0 = all, >0 = matching duration) and returns
 * canceled timer count (>= 0), or < 0 to report "error". */
typedef struct {
    int (*on_timer)(int64_t seconds, void *user);
    int (*on_cancel_timer)(int64_t seconds, void *user);
    const struct tm *fixed_now;
    void *user;
} QuipToolHooks;

int  quip_calc(const char *expr, int64_t *out);
int  quip_calc_fmt(const char *expr, char *buf, int buf_sz);
int  quip_parse_call(const char *text, QuipCall *out);
int  quip_tool_args_grounded(const QuipCall *call, const char *user_msg, const char *prev_result);
void quip_exec_call(const QuipCall *call, char *buf, int buf_sz, const QuipToolHooks *hooks);
const char *quip_tool_name(QuipToolKind kind);
const char *quip_tool_error(QuipToolKind kind);

#endif
