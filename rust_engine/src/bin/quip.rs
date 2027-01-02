// Author: kelexine <https://github.com/kelexine>
// Date: 2026-12-27
// Purpose: Thin CLI wrapper over quip-engine matching c_engine/main.c flags, REPL, parity, and benchmarks.

use std::cell::RefCell;
use std::env;
use std::io::{self, BufRead, Write};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use quip_engine::chat::{
    ChatCallbacks, QUIP_CHAT_MAX_INPUT, QUIP_CHAT_MAX_NEW, QuipChat, QuipChatConfig, QuipChatStatus,
};
use quip_engine::engine::{bpe_encode, sample, step};
use quip_engine::kernels::simd_name;
use quip_engine::metrics::{
    QuipSessionStats, format_session_stats, format_turn_stats, now_ns, percentile, rate,
};
use quip_engine::model::{QUIP_MAX_LOOPS, QUIP_TOK_END};
use quip_engine::tools::QuipToolKind;

const MAX_TIMERS: usize = 16;

static G_STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_sigint(_sig: libc::c_int) {
    G_STOP.store(true, Ordering::Relaxed);
}

fn install_sigint_handler() {
    // SAFETY: installs an async-signal-safe atomic store handler for SIGINT.
    unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = on_sigint as *const () as usize;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGINT, &sa, std::ptr::null_mut());
    }
}

#[derive(Default, Clone, Copy)]
struct ActiveTimer {
    due_ns: u64,
    secs: i64,
    active: bool,
}

struct CliCtx {
    quiet: bool,
    json_mode: bool,
    timers: RefCell<[ActiveTimer; MAX_TIMERS]>,
}

fn write_out(s: &str) -> bool {
    let mut out = io::stdout().lock();
    out.write_all(s.as_bytes())
        .and_then(|()| out.flush())
        .is_ok()
}

fn writeln_out(s: &str) -> bool {
    let mut out = io::stdout().lock();
    out.write_all(s.as_bytes())
        .and_then(|()| out.write_all(b"\n"))
        .and_then(|()| out.flush())
        .is_ok()
}

impl CliCtx {
    fn new(quiet: bool, json_mode: bool) -> Self {
        Self {
            quiet,
            json_mode,
            timers: RefCell::new([ActiveTimer::default(); MAX_TIMERS]),
        }
    }

    fn schedule_timer(&self, seconds: i64) -> bool {
        let now = now_ns();
        let mut timers = self.timers.borrow_mut();
        for slot in &mut *timers {
            if !slot.active {
                slot.active = true;
                slot.secs = seconds;
                slot.due_ns = now.saturating_add((seconds as u64).saturating_mul(1_000_000_000));
                return true;
            }
        }
        false
    }

    fn cancel_timers(&self, target_secs: Option<i64>) -> i64 {
        let now = now_ns();
        let mut timers = self.timers.borrow_mut();
        let mut removed = 0i64;
        for slot in &mut *timers {
            if !slot.active {
                continue;
            }
            if now >= slot.due_ns {
                slot.active = false;
                continue;
            }
            if target_secs.is_none_or(|t| slot.secs == t) {
                slot.active = false;
                removed += 1;
            }
        }
        removed
    }

    fn next_timer_timeout_ms(&self) -> libc::c_int {
        let now = now_ns();
        let timers = self.timers.borrow();
        let mut soonest: Option<u64> = None;
        for slot in timers.iter() {
            if !slot.active {
                continue;
            }
            let rem_ns = slot.due_ns.saturating_sub(now);
            soonest = Some(soonest.map_or(rem_ns, |cur| cur.min(rem_ns)));
        }
        match soonest {
            None => -1,
            Some(0) => 0,
            Some(ns) => {
                let ms = ns.saturating_add(999_999) / 1_000_000;
                ms.clamp(1, libc::c_int::MAX as u64) as libc::c_int
            }
        }
    }

    fn check_timers(&self, show_all: bool, clear_prompt: bool) -> bool {
        let now = now_ns();
        let mut timers = self.timers.borrow_mut();
        let mut any = false;
        let mut rang = false;
        for (idx, slot) in timers.iter_mut().enumerate() {
            if !slot.active {
                continue;
            }
            any = true;
            if now >= slot.due_ns {
                let prefix = if clear_prompt && !rang { "\r" } else { "" };
                let _ = writeln_out(&format!("{prefix}\x07[timer done: {}s]", slot.secs));
                slot.active = false;
                rang = true;
            } else if show_all {
                let rem = (slot.due_ns - now) as f64 / 1e9;
                let _ = writeln_out(&format!(
                    "[timer {}: {rem:.1}s left of {}s]",
                    idx + 1,
                    slot.secs
                ));
            }
        }
        if show_all && !any {
            let _ = writeln_out("(no active timers)");
        }
        rang
    }
}

struct CliArgs {
    model_path: String,
    prompt: Option<String>,
    parity_text: Option<String>,
    runs: usize,
    cfg: QuipChatConfig,
    quiet: bool,
    json_mode: bool,
}

fn default_seed() -> u32 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as u32)
        .unwrap_or(1);
    secs ^ std::process::id()
}

fn usage(prog: &str, to_stderr: bool) {
    let text = format!(
        "usage: {prog} -m MODEL.qbin [options]\n\
  -m PATH       path to exported .qbin model (required)\n\
  -p TEXT       one-shot prompt\n\
  -b N          benchmark: N greedy runs with p50/p95/min/max stats (1-10000)\n\
  -t TEMP       temperature 0-5, 0 = greedy (default 0.5)\n\
  -k TOP_P      0.01-1 (default 0.85)\n\
  -r PENALTY    repetition penalty 1-2 (default 1.12)\n\
  -n TOKENS     max reply tokens 1-{QUIP_CHAT_MAX_NEW} (default 48)\n\
  -s SEED       RNG seed (integer)\n\
  -L LOOPS      inference loop count 1..model_loops (default model max)\n\
  -K            [experimental] last-loop KV caching (degrades quality when loops > 1)\n\
  -T            disable automatic tool execution\n\
  -j            output metrics as JSON\n\
  -q            hide per-turn metrics\n\
  -P TEXT       parity mode: dump BPE ids, first-token logits, and greedy rollout\n\
  -h            show help\n"
    );
    if to_stderr {
        eprint!("{text}");
    } else {
        let _ = write_out(&text);
    }
}

fn parse_f64_range(s: &str, lo: f64, hi: f64) -> Option<f64> {
    let v: f64 = s.parse().ok()?;
    if v.is_finite() && (lo..=hi).contains(&v) {
        Some(v)
    } else {
        None
    }
}

fn parse_i64_range(s: &str, lo: i64, hi: i64) -> Option<i64> {
    let v: i64 = s.parse().ok()?;
    if (lo..=hi).contains(&v) {
        Some(v)
    } else {
        None
    }
}

fn parse_cli(argv: &[String]) -> Result<Option<CliArgs>, ()> {
    let prog = argv.first().map(String::as_str).unwrap_or("quip");
    let mut model_path: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut parity_text: Option<String> = None;
    let mut runs = 0usize;
    let mut cfg = QuipChatConfig::with_seed(default_seed());
    let mut quiet = false;
    let mut json_mode = false;

    let mut i = 1usize;
    while i < argv.len() {
        let arg = &argv[i];
        if !arg.starts_with('-') || arg == "-" {
            usage(prog, true);
            return Err(());
        }
        let bytes = arg.as_bytes();
        let mut j = 1usize;
        while j < bytes.len() {
            let opt = bytes[j] as char;
            j += 1;
            let takes_val = matches!(
                opt,
                'm' | 'p' | 'b' | 't' | 'k' | 'r' | 'n' | 's' | 'L' | 'P'
            );
            let val_str = if takes_val {
                if j < bytes.len() {
                    let s = arg[j..].to_string();
                    j = bytes.len();
                    Some(s)
                } else {
                    i += 1;
                    argv.get(i).cloned()
                }
            } else {
                None
            };

            match opt {
                'h' => {
                    usage(prog, false);
                    return Ok(None);
                }
                'K' => cfg.last_loop_kv = true,
                'T' => cfg.enable_tools = false,
                'j' => json_mode = true,
                'q' => quiet = true,
                'm' => model_path = Some(val_str.ok_or_else(|| usage(prog, true))?),
                'p' => prompt = Some(val_str.ok_or_else(|| usage(prog, true))?),
                'P' => parity_text = Some(val_str.ok_or_else(|| usage(prog, true))?),
                'b' => {
                    let s = val_str.ok_or_else(|| usage(prog, true))?;
                    runs =
                        parse_i64_range(&s, 1, 10_000).ok_or_else(|| usage(prog, true))? as usize;
                }
                't' => {
                    let s = val_str.ok_or_else(|| usage(prog, true))?;
                    cfg.temperature =
                        parse_f64_range(&s, 0.0, 5.0).ok_or_else(|| usage(prog, true))? as f32;
                }
                'k' => {
                    let s = val_str.ok_or_else(|| usage(prog, true))?;
                    cfg.top_p =
                        parse_f64_range(&s, 0.01, 1.0).ok_or_else(|| usage(prog, true))? as f32;
                }
                'r' => {
                    let s = val_str.ok_or_else(|| usage(prog, true))?;
                    cfg.rep_penalty =
                        parse_f64_range(&s, 1.0, 2.0).ok_or_else(|| usage(prog, true))? as f32;
                }
                'n' => {
                    let s = val_str.ok_or_else(|| usage(prog, true))?;
                    cfg.max_new = parse_i64_range(&s, 1, QUIP_CHAT_MAX_NEW as i64)
                        .ok_or_else(|| usage(prog, true))? as i32;
                }
                's' => {
                    let s = val_str.ok_or_else(|| usage(prog, true))?;
                    cfg.seed = parse_i64_range(&s, 0, i64::from(u32::MAX))
                        .ok_or_else(|| usage(prog, true))? as u32;
                }
                'L' => {
                    let s = val_str.ok_or_else(|| usage(prog, true))?;
                    cfg.n_loops = parse_i64_range(&s, 1, i64::from(QUIP_MAX_LOOPS))
                        .ok_or_else(|| usage(prog, true))? as u32;
                }
                _ => {
                    usage(prog, true);
                    return Err(());
                }
            }
        }
        i += 1;
    }

    let Some(model_path) = model_path else {
        usage(prog, true);
        return Err(());
    };
    Ok(Some(CliArgs {
        model_path,
        prompt,
        parity_text,
        runs,
        cfg,
        quiet,
        json_mode,
    }))
}

fn run_parity(chat: &mut QuipChat, text: &str, steps: usize) -> ExitCode {
    let ids = bpe_encode(&chat.model, text, 512);
    let mut line = String::from("BPE:");
    for &id in &ids {
        line.push_str(&format!(" {id}"));
    }
    if !writeln_out(&line) {
        return ExitCode::SUCCESS;
    }

    chat.state.reset(1);
    for &id in &ids {
        step(&mut chat.state, &chat.model, id);
    }
    let dump_k = (chat.model.header.vocab_size as usize).min(16);
    line.clear();
    line.push_str("LOGITS:");
    for &v in &chat.state.logits[..dump_k] {
        line.push_str(&format!(" {v:.6}"));
    }
    if !writeln_out(&line) {
        return ExitCode::SUCCESS;
    }

    line.clear();
    line.push_str("GREEDY:");
    for _ in 0..steps {
        let tok = sample(&mut chat.state, &[], 0.0, 1.0, 1.0);
        line.push_str(&format!(" {tok}"));
        if tok == QUIP_TOK_END {
            break;
        }
        step(&mut chat.state, &chat.model, tok);
    }
    let _ = writeln_out(&line);
    ExitCode::SUCCESS
}

fn run_benchmark(chat: &mut QuipChat, runs: usize, json_mode: bool) -> ExitCode {
    chat.cfg.temperature = 0.0;
    chat.cfg.enable_tools = false;
    chat.session = QuipSessionStats::default();

    let mut rates = Vec::with_capacity(runs);
    for _ in 0..runs {
        if G_STOP.load(Ordering::Relaxed) {
            break;
        }
        chat.state.reset(1);
        let (st, stats) = chat.turn("what is 47 times 83?", None, Some(&G_STOP));
        if st != QuipChatStatus::Ok && st != QuipChatStatus::OkAfterReset {
            return ExitCode::FAILURE;
        }
        rates.push(rate(stats.decode_steps, stats.decode_ns));
    }

    if !writeln_out(&format_session_stats(
        &chat.session,
        simd_name(),
        chat.state.state_bytes(),
        json_mode,
    )) {
        return ExitCode::SUCCESS;
    }
    if !rates.is_empty() {
        let pmin = percentile(&mut rates, 0.0);
        let p50 = percentile(&mut rates, 50.0);
        let p95 = percentile(&mut rates, 95.0);
        let pmax = percentile(&mut rates, 100.0);
        let summary = if json_mode {
            format!(
                "{{\"decode_min_tps\":{pmin:.2},\"decode_p50_tps\":{p50:.2},\
\"decode_p95_tps\":{p95:.2},\"decode_max_tps\":{pmax:.2}}}"
            )
        } else {
            format!("[decode tk/s: min {pmin:.0} | p50 {p50:.0} | p95 {p95:.0} | max {pmax:.0}]")
        };
        let _ = writeln_out(&summary);
    }
    ExitCode::SUCCESS
}

fn cli_turn(chat: &mut QuipChat, ctx: &mut CliCtx, line: &str) -> ExitCode {
    if !write_out("Quip: ") {
        return ExitCode::SUCCESS;
    }

    let quiet = ctx.quiet;
    let mut on_tok = |piece: &str| {
        if !write_out(piece) {
            G_STOP.store(true, Ordering::Release);
        }
    };
    let mut on_tool = |kind: QuipToolKind, arg: &str, res: &str| {
        if !quiet && !write_out(&format!("[tool {}({arg}) -> {res}] ", kind.as_str())) {
            G_STOP.store(true, Ordering::Release);
        }
    };
    let mut on_timer = |secs: i64| ctx.schedule_timer(secs);
    let mut on_cancel_timer = |target: Option<i64>| ctx.cancel_timers(target);

    let mut cbs = ChatCallbacks {
        on_token: Some(&mut on_tok),
        on_tool: Some(&mut on_tool),
        on_timer: Some(&mut on_timer),
        on_cancel_timer: Some(&mut on_cancel_timer),
        fixed_now: None,
    };
    let (status, stats) = chat.turn(line, Some(&mut cbs), Some(&G_STOP));
    match status {
        QuipChatStatus::Empty => {
            let _ = writeln_out("(type something in ASCII)");
            return ExitCode::FAILURE;
        }
        QuipChatStatus::TooLong => {
            let _ = writeln_out("(message too long)");
            return ExitCode::FAILURE;
        }
        QuipChatStatus::Ok | QuipChatStatus::OkAfterReset => {}
    }
    if !writeln_out("") {
        return ExitCode::SUCCESS;
    }
    if status == QuipChatStatus::OkAfterReset && !writeln_out("(context was full, so it was reset)")
    {
        return ExitCode::SUCCESS;
    }
    if !ctx.quiet {
        let _ = writeln_out(&format_turn_stats(
            &stats,
            chat.state.pos,
            chat.state.max_seq,
            ctx.json_mode,
        ));
    }
    ExitCode::SUCCESS
}

/// Wait for interactive stdin readiness while firing active timers on schedule.
fn wait_for_stdin_or_timers(ctx: &CliCtx) -> bool {
    // SAFETY: `isatty` and `poll` operate on standard input FD 0 with a stack-allocated `pollfd`.
    let is_tty = unsafe { libc::isatty(libc::STDIN_FILENO) != 0 };
    if !is_tty {
        return true;
    }
    loop {
        let timeout_ms = ctx.next_timer_timeout_ms();
        if timeout_ms < 0 {
            return true;
        }
        let mut pfd = libc::pollfd {
            fd: libc::STDIN_FILENO,
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&raw mut pfd, 1, timeout_ms) };
        if rc == 0 {
            if ctx.check_timers(false, true) && !write_out("You: ") {
                return false;
            }
            continue;
        }
        if rc > 0 {
            return true;
        }
        if io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
            return true;
        }
    }
}

fn run_repl(chat: &mut QuipChat, ctx: &mut CliCtx) -> ExitCode {
    if !writeln_out(&format!(
        "Quip-1M native Rust engine [SIMD {} | {} params | state {:.1} KiB]",
        simd_name(),
        chat.model.header.total_params(),
        chat.state.state_bytes() as f64 / 1024.0
    )) || !writeln_out("Commands: /reset /stats /tools /timers /quit, Ctrl-C stops a reply.")
    {
        return ExitCode::SUCCESS;
    }

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();
    loop {
        G_STOP.store(false, Ordering::Relaxed);
        ctx.check_timers(false, false);
        if !write_out("\nYou: ") || !wait_for_stdin_or_timers(ctx) {
            return ExitCode::SUCCESS;
        }
        line.clear();
        let Ok(n) = reader.read_line(&mut line) else {
            break;
        };
        if n == 0 {
            break;
        }
        let raw_line = line.trim_end_matches(['\r', '\n']);
        if raw_line.len() > QUIP_CHAT_MAX_INPUT {
            if !writeln_out("(message too long)") {
                return ExitCode::SUCCESS;
            }
            continue;
        }
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "/quit" | "/exit" => break,
            "/reset" => {
                chat.reset();
                if !writeln_out("(cleared)") {
                    return ExitCode::SUCCESS;
                }
            }
            "/timers" => {
                ctx.check_timers(true, false);
            }
            "/stats" => {
                if !writeln_out(&format_session_stats(
                    &chat.session,
                    simd_name(),
                    chat.state.state_bytes(),
                    ctx.json_mode,
                )) {
                    return ExitCode::SUCCESS;
                }
            }
            "/tools" => {
                chat.cfg.enable_tools = !chat.cfg.enable_tools;
                if !writeln_out(&format!(
                    "(tools {})",
                    if chat.cfg.enable_tools { "on" } else { "off" }
                )) {
                    return ExitCode::SUCCESS;
                }
            }
            _ => {
                let _ = cli_turn(chat, ctx, trimmed);
            }
        }
    }

    let _ = writeln_out("");
    ctx.check_timers(false, false);
    let _ = writeln_out(&format_session_stats(
        &chat.session,
        simd_name(),
        chat.state.state_bytes(),
        ctx.json_mode,
    ));
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let argv: Vec<String> = env::args().collect();
    let args = match parse_cli(&argv) {
        Ok(Some(a)) => a,
        Ok(None) => return ExitCode::SUCCESS,
        Err(()) => return ExitCode::from(2),
    };

    install_sigint_handler();

    let mut chat = match QuipChat::open(&args.model_path, args.cfg) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("failed to load {} ({err})", args.model_path);
            return ExitCode::FAILURE;
        }
    };
    if chat.state.last_loop_kv && chat.state.n_loops_run > 1 {
        eprintln!("warning: -K (last-loop KV) is experimental and degrades quality when loops > 1");
    }
    let mut ctx = CliCtx::new(args.quiet, args.json_mode);

    if let Some(ref ptext) = args.parity_text {
        run_parity(&mut chat, ptext, args.cfg.max_new as usize)
    } else if args.runs > 0 {
        run_benchmark(&mut chat, args.runs, ctx.json_mode)
    } else if let Some(ref prompt) = args.prompt {
        cli_turn(&mut chat, &mut ctx, prompt)
    } else {
        run_repl(&mut chat, &mut ctx)
    }
}
