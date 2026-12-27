/* Author: kelexine <https://github.com/kelexine> */
#ifndef QUIP_TOOLS_H
#define QUIP_TOOLS_H

#include <stdint.h>
#include <time.h>

typedef enum {
    QUIP_TOOL_NONE = 0,
    QUIP_TOOL_CALC,
    QUIP_TOOL_TIME,
    QUIP_TOOL_TIMER
} QuipToolKind;

typedef struct {
    QuipToolKind kind;
    char arg[64];
} QuipCall;

/* Optional hooks for host/JNI integration (e.g. Android AlarmManager for timer).
 * on_timer returns 0 on success, non-zero to report "error" back to the model. */
typedef struct {
    int (*on_timer)(int64_t seconds, void *user);
    const struct tm *fixed_now;
    void *user;
} QuipToolHooks;

int  quip_calc(const char *expr, int64_t *out);
int  quip_parse_call(const char *text, QuipCall *out);
void quip_exec_call(const QuipCall *call, char *buf, int buf_sz, const QuipToolHooks *hooks);
const char *quip_tool_name(QuipToolKind kind);

#endif
