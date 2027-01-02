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

    fn check_timers(&self, show_all: bool) {
        let now = now_ns();
        let mut timers = self.timers.borrow_mut();
        let mut any = false;
        for (idx, slot) in timers.iter_mut().enumerate() {
            if !slot.active {
                continue;
            }
            any = true;
            if now >= slot.due_ns {
                println!("\x07[timer done: {}s]", slot.secs);
                slot.active = false;
            } else if show_all {
                let rem = (slot.due_ns - now) as f64 / 1e9;
                println!("[timer {}: {rem:.1}s left of {}s]", idx + 1, slot.secs);
            }
        }
        if show_all && !any {
            println!("(no active timers)");
        }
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
  -K            enable last-loop KV caching (1-loop GQA KV footprint)\n\
  -T            disable automatic tool execution\n\
  -j            output metrics as JSON\n\
  -q            hide per-turn metrics\n\
  -P TEXT       parity mode: dump BPE ids, first-token logits, and greedy rollout\n\
  -h            show help\n"
    );
    if to_stderr {
        eprint!("{text}");
    } else {
        print!("{text}");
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
    print!("BPE:");
    for &id in &ids {
        print!(" {id}");
    }
    println!();

    chat.state.reset(1);
    for &id in &ids {
        step(&mut chat.state, &chat.model, id);
    }
    let dump_k = (chat.model.header.vocab_size as usize).min(16);
    print!("LOGITS:");
    for &v in &chat.state.logits[..dump_k] {
        print!(" {v:.6}");
    }
    println!();

    print!("GREEDY:");
    for _ in 0..steps {
        let tok = sample(&mut chat.state, &[], 0.0, 1.0, 1.0);
        print!(" {tok}");
        if tok == QUIP_TOK_END {
            break;
        }
        step(&mut chat.state, &chat.model, tok);
    }
    println!();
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

    println!(
        "{}",
        format_session_stats(
            &chat.session,
            simd_name(),
            chat.state.state_bytes(),
            json_mode
        )
    );
    if !rates.is_empty() {
        let pmin = percentile(&mut rates, 0.0);
        let p50 = percentile(&mut rates, 50.0);
        let p95 = percentile(&mut rates, 95.0);
        let pmax = percentile(&mut rates, 100.0);
        if json_mode {
            println!(
                "{{\"decode_min_tps\":{pmin:.2},\"decode_p50_tps\":{p50:.2},\
\"decode_p95_tps\":{p95:.2},\"decode_max_tps\":{pmax:.2}}}"
            );
        } else {
            println!("[decode tk/s: min {pmin:.0} | p50 {p50:.0} | p95 {p95:.0} | max {pmax:.0}]");
        }
    }
    ExitCode::SUCCESS
}

fn cli_turn(chat: &mut QuipChat, ctx: &mut CliCtx, line: &str) -> ExitCode {
    print!("Quip: ");
    let _ = io::stdout().flush();

    let quiet = ctx.quiet;
    let mut on_tok = |piece: &str| {
        print!("{piece}");
        let _ = io::stdout().flush();
    };
    let mut on_tool = |kind: QuipToolKind, arg: &str, res: &str| {
        if !quiet {
            print!("[tool {}({arg}) -> {res}] ", kind.as_str());
            let _ = io::stdout().flush();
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
            println!("(type something in ASCII)");
            return ExitCode::FAILURE;
        }
        QuipChatStatus::TooLong => {
            println!("(message too long)");
            return ExitCode::FAILURE;
        }
        QuipChatStatus::Ok | QuipChatStatus::OkAfterReset => {}
    }
    println!();
    if status == QuipChatStatus::OkAfterReset {
        println!("(context was full, so it was reset)");
    }
    if !ctx.quiet {
        println!(
            "{}",
            format_turn_stats(&stats, chat.state.pos, chat.state.max_seq, ctx.json_mode)
        );
    }
    ExitCode::SUCCESS
}

fn run_repl(chat: &mut QuipChat, ctx: &mut CliCtx) -> ExitCode {
    println!(
        "Quip-1M native Rust engine [SIMD {} | {} params | state {:.1} KiB]",
        simd_name(),
        chat.model.header.total_params(),
        chat.state.state_bytes() as f64 / 1024.0
    );
    println!("Commands: /reset /stats /tools /timers /quit, Ctrl-C stops a reply.");

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();
    loop {
        G_STOP.store(false, Ordering::Relaxed);
        ctx.check_timers(false);
        print!("\nYou: ");
        let _ = io::stdout().flush();
        line.clear();
        let Ok(n) = reader.read_line(&mut line) else {
            break;
        };
        if n == 0 {
            break;
        }
        let raw_line = line.trim_end_matches(['\r', '\n']);
        if raw_line.len() > QUIP_CHAT_MAX_INPUT {
            println!("(message too long)");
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
                println!("(cleared)");
            }
            "/timers" => ctx.check_timers(true),
            "/stats" => println!(
                "{}",
                format_session_stats(
                    &chat.session,
                    simd_name(),
                    chat.state.state_bytes(),
                    ctx.json_mode
                )
            ),
            "/tools" => {
                chat.cfg.enable_tools = !chat.cfg.enable_tools;
                println!(
                    "(tools {})",
                    if chat.cfg.enable_tools { "on" } else { "off" }
                );
            }
            _ => {
                let _ = cli_turn(chat, ctx, trimmed);
            }
        }
    }

    println!();
    ctx.check_timers(false);
    println!(
        "{}",
        format_session_stats(
            &chat.session,
            simd_name(),
            chat.state.state_bytes(),
            ctx.json_mode
        )
    );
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
