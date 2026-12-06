//! Job runner (option B: subprocess + file polling, ZERO marrow changes).
//!
//! Spawns the `marrow` CLI (or `cradle-test`) as a child process with the exact subcommand +
//! flags from `JobKind::argv`, ONE GPU job at a time (queue + cancel via child kill), captures
//! stdout/stderr lines into the event ring, parses progress, and mtime-polls `results/*.json`
//! reports into the snapshot. VRAM gate (KS-2) refuses a GPU start under pressure. CPU-only
//! side jobs run in-process: cradle probe verification, `verify_strict` checkpoint hashing
//! (SHA-256 + Ed25519), and dusk replay consolidation over the episodic store.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use quiddity_ui::adapter::AdapterEvent;
use quiddity_ui::telemetry::{
    ControlPolicy, EvalResultRow, GateBadge, JobKind, JobStatus, KillSwitchEntry, MindSummary,
};

/// Minimum free VRAM (MiB) required to start a GPU job (KS-2 gate).
pub const VRAM_FREE_MIN_MIB: u32 = 2048;

pub enum JobCmd {
    Start { kind: JobKind, opts: BTreeMap<String, String> },
    Stop,
    Probe { label: String, source: String, mode: ControlPolicy, fuel: f32, ignore_wall: bool },
    VerifyCheckpoint { dir: PathBuf },
    Dusk,
}

/// Handle to the background job-runner thread.
pub struct JobRunner {
    tx: Sender<JobCmd>,
    pub status: Arc<Mutex<JobStatus>>,
    pub events: Receiver<AdapterEvent>,
}

impl JobRunner {
    /// Spawns the runner. `vram` is the shared (used, budget) MiB pair updated by the bridge.
    pub fn spawn(root: PathBuf, vram: Arc<Mutex<(u32, u32)>>) -> Self {
        let (cmd_tx, cmd_rx) = mpsc::channel::<JobCmd>();
        let (ev_tx, ev_rx) = mpsc::channel::<AdapterEvent>();
        let status = Arc::new(Mutex::new(JobStatus::Idle));
        let status_thread = Arc::clone(&status);
        let vram_thread = Arc::clone(&vram);
        thread::Builder::new()
            .name("haec-job-runner".into())
            .spawn(move || {
                runner_loop(root, cmd_rx, ev_tx, status_thread, vram_thread);
            })
            .expect("spawn haec-job-runner");
        Self { tx: cmd_tx, status, events: ev_rx }
    }

    pub fn start(&self, kind: JobKind, opts: BTreeMap<String, String>) {
        let _ = self.tx.send(JobCmd::Start { kind, opts });
    }
    pub fn stop(&self) {
        let _ = self.tx.send(JobCmd::Stop);
    }
    pub fn probe(&self, label: String, source: String, mode: ControlPolicy, fuel: f32, ignore_wall: bool) {
        let _ = self.tx.send(JobCmd::Probe { label, source, mode, fuel, ignore_wall });
    }
    pub fn verify_checkpoint(&self, dir: PathBuf) {
        let _ = self.tx.send(JobCmd::VerifyCheckpoint { dir });
    }
    pub fn dusk(&self) {
        let _ = self.tx.send(JobCmd::Dusk);
    }
    pub fn status(&self) -> JobStatus {
        self.status.lock().unwrap().clone()
    }
}

struct Running {
    kind: JobKind,
    child: Child,
    line_rx: Receiver<String>,
    report_path: Option<PathBuf>,
}

fn runner_loop(
    root: PathBuf,
    cmd_rx: Receiver<JobCmd>,
    ev_tx: Sender<AdapterEvent>,
    status: Arc<Mutex<JobStatus>>,
    vram: Arc<Mutex<(u32, u32)>>,
) {
    let mut running: Option<Running> = None;
    let mut pending: Option<(JobKind, BTreeMap<String, String>)> = None;
    let mut probe_ctx: Option<ProbeCtx> = None;

    loop {
        match cmd_rx.recv_timeout(Duration::from_millis(100)) {
            Ok(JobCmd::Start { kind, opts }) => {
                if running.is_some() {
                    pending = Some((kind, opts));
                    let _ = ev_tx.send(AdapterEvent::JobLog(format!(
                        "queued {} (one gpu job at a time)", kind.label()
                    )));
                } else {
                    running = start_subprocess(&root, kind, &opts, &ev_tx, &status, &vram);
                }
            }
            Ok(JobCmd::Stop) => {
                pending = None;
                if let Some(mut r) = running.take() {
                    let _ = r.child.kill();
                    let _ = r.child.wait();
                    *status.lock().unwrap() = JobStatus::Cancelled;
                    let _ = ev_tx.send(AdapterEvent::Job(JobStatus::Cancelled));
                }
            }
            Ok(JobCmd::Probe { label, source, mode, fuel, ignore_wall }) => {
                if probe_ctx.is_none() {
                    probe_ctx = ProbeCtx::new(&root);
                }
                if let Some(ctx) = probe_ctx.as_mut() {
                    ctx.run(&label, &source, mode, fuel, ignore_wall, &ev_tx);
                } else {
                    let _ = ev_tx.send(AdapterEvent::JobLog("probe unavailable: no host rustc/cradle".into()));
                }
            }
            Ok(JobCmd::VerifyCheckpoint { dir }) => {
                verify_checkpoint(&dir, &ev_tx);
            }
            Ok(JobCmd::Dusk) => {
                run_dusk(&root, &ev_tx, &status);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }

        // Poll the running subprocess: drain output lines, parse progress, detect exit.
        if let Some(r) = running.as_mut() {
            loop {
                match r.line_rx.try_recv() {
                    Ok(line) => {
                        if let Some((step, total, loss)) = parse_progress(&line) {
                            let mut st = status.lock().unwrap();
                            if let JobStatus::Running { step: s, total: t, loss: l, .. } = &mut *st {
                                *s = step;
                                if total > 0 { *t = total; }
                                if loss.is_finite() { *l = loss; }
                            }
                        }
                        let _ = ev_tx.send(AdapterEvent::JobLog(line));
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => break,
                }
            }
            match r.child.try_wait() {
                Ok(Some(exit)) => {
                    let kind = r.kind;
                    let report = r.report_path.clone();
                    running = None;
                    let ok = exit.success();
                    fold_reports(&root, kind, report.as_deref(), &ev_tx);
                    let st = if ok {
                        JobStatus::Done { report: report.map(|p| p.display().to_string()).unwrap_or_else(|| kind.label().into()) }
                    } else {
                        JobStatus::Failed { err: format!("{} exited {exit}", kind.label()) }
                    };
                    *status.lock().unwrap() = st.clone();
                    let _ = ev_tx.send(AdapterEvent::Job(st));
                    if let Some((k, o)) = pending.take() {
                        running = start_subprocess(&root, k, &o, &ev_tx, &status, &vram);
                    }
                }
                Ok(None) => {}
                Err(e) => {
                    running = None;
                    let st = JobStatus::Failed { err: format!("wait: {e}") };
                    *status.lock().unwrap() = st.clone();
                    let _ = ev_tx.send(AdapterEvent::Job(st));
                }
            }
        }
    }
}

fn resolve_bin(root: &Path, name: &str) -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let p = dir.join(name);
        if p.exists() {
            return p;
        }
    }
    for cand in [
        root.join("target/release").join(name),
        root.join("harness/target/release").join(name),
    ] {
        if cand.exists() {
            return cand;
        }
    }
    PathBuf::from(name)
}

fn start_subprocess(
    root: &Path,
    kind: JobKind,
    opts: &BTreeMap<String, String>,
    ev_tx: &Sender<AdapterEvent>,
    status: &Arc<Mutex<JobStatus>>,
    vram: &Arc<Mutex<(u32, u32)>>,
) -> Option<Running> {
    if kind.uses_gpu() {
        let (used, budget) = *vram.lock().unwrap_or_else(|e| e.into_inner());
        let free = budget.saturating_sub(used);
        if budget > 0 && free < VRAM_FREE_MIN_MIB {
            let _ = ev_tx.send(AdapterEvent::JobLog(format!(
                "ks-2 vram gate refused {}: free {free} mib < {VRAM_FREE_MIN_MIB} mib", kind.label()
            )));
            let st = JobStatus::Failed { err: "ks-2 vram gate".into() };
            *status.lock().unwrap() = st.clone();
            let _ = ev_tx.send(AdapterEvent::Job(st));
            return None;
        }
    }
    let bin = resolve_bin(root, kind.binary());
    let mut args = kind.argv(opts);
    if kind == JobKind::EscapeTests {
        args = vec!["--json".into()];
    } else {
        args.push("--repo-root".into());
        args.push(root.display().to_string());
    }
    let _ = ev_tx.send(AdapterEvent::JobLog(format!(
        "spawn {} {}", bin.display(), args.join(" ")
    )));
    let mut child = match Command::new(&bin)
        .args(&args)
        .current_dir(root)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            let st = JobStatus::Failed { err: format!("spawn {}: {e}", bin.display()) };
            *status.lock().unwrap() = st.clone();
            let _ = ev_tx.send(AdapterEvent::Job(st));
            return None;
        }
    };
    let pid = child.id();
    let (line_tx, line_rx) = mpsc::channel::<String>();
    if let Some(out) = child.stdout.take() {
        let tx = line_tx.clone();
        thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                if tx.send(line).is_err() { break; }
            }
        });
    }
    if let Some(err) = child.stderr.take() {
        let tx = line_tx.clone();
        thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                if tx.send(format!("[stderr] {line}")).is_err() { break; }
            }
        });
    }
    let st = JobStatus::Running { kind, pid, step: 0, total: 0, loss: 0.0 };
    *status.lock().unwrap() = st.clone();
    let _ = ev_tx.send(AdapterEvent::Job(st));
    Some(Running { kind, child, line_rx, report_path: report_path_for(root, kind) })
}

/// Extracts `(step, total, loss)` from a progress line (best-effort, no regex dep).
fn parse_progress(line: &str) -> Option<(u64, u64, f32)> {
    let lower = line.to_lowercase();
    let mut step = 0u64;
    let mut total = 0u64;
    let mut loss = f32::NAN;
    let mut found = false;
    // "step 12/100" or "generation 3/6" or "12/100"
    for key in ["step", "generation", "gen", "chunk", "iteration"] {
        if let Some(pos) = lower.find(key) {
            let rest = &lower[pos + key.len()..];
            let nums: Vec<&str> = rest
                .split(|c: char| !c.is_ascii_digit())
                .filter(|s| !s.is_empty())
                .take(2)
                .collect();
            if let Some(a) = nums.first().and_then(|s| s.parse::<u64>().ok()) {
                step = a;
                found = true;
                if let Some(b) = nums.get(1).and_then(|s| s.parse::<u64>().ok()) {
                    total = b;
                }
            }
            break;
        }
    }
    if let Some(pos) = lower.find("loss") {
        let rest = &lower[pos + 4..];
        let num: String = rest
            .chars()
            .skip_while(|c| !c.is_ascii_digit() && *c != '.' && *c != '-')
            .take_while(|c| c.is_ascii_digit() || *c == '.' || *c == '-' || *c == 'e')
            .collect();
        if let Ok(v) = num.parse::<f32>() {
            loss = v;
            found = true;
        }
    }
    found.then_some((step, total, loss))
}

fn report_path_for(root: &Path, kind: JobKind) -> Option<PathBuf> {
    let name = match kind {
        JobKind::StageA => "m2_english_eval.json",
        JobKind::StageB => "m3_rust_eval.json",
        JobKind::StageC => "m4_weaning_eval.json",
        JobKind::StageD => "m5_m6_rsi_v2.json",
        JobKind::Phase2Init => "n02_n03_init.json",
        JobKind::Ablate => "r04_ablation_raw.json",
        _ => return None,
    };
    Some(root.join("results").join(name))
}

/// Reads the finished job's report JSON and folds real scores / gates / KS into the snapshot.
fn fold_reports(root: &Path, kind: JobKind, report: Option<&Path>, ev_tx: &Sender<AdapterEvent>) {
    let Some(path) = report else { return };
    let Ok(raw) = std::fs::read_to_string(path) else { return };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) else { return };
    let _ = ev_tx.send(AdapterEvent::JobLog(format!("report {}", path.display())));

    let mut rows: Vec<EvalResultRow> = Vec::new();
    let mut gates: Vec<GateBadge> = Vec::new();
    let ckpt = v
        .get("saved_ckpt")
        .or_else(|| v.get("final_checkpoint_dir"))
        .and_then(|x| x.as_str())
        .unwrap_or("latest");
    let ckpt_short = ckpt.rsplit('/').next().unwrap_or(ckpt)
        .trim_start_matches("haec_v2_").to_string();

    if let Some(e) = v.get("english_eval").or_else(|| v.get("final_haec_english_full")) {
        if let Some(score) = e.get("overall_mean_score").and_then(|x| x.as_f64()) {
            rows.push(EvalResultRow {
                suite: "frozen english".into(),
                checkpoint: ckpt_short.clone(),
                score: score as f32,
                tasks: e.get("tasks_evaluated").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                detail: "mean score".into(),
            });
        }
    }
    if let Some(e) = v.get("rust_eval").or_else(|| v.get("final_haec_rust_full")) {
        if let Some(score) = e.get("pass_at_1_after_repair").and_then(|x| x.as_f64()) {
            rows.push(EvalResultRow {
                suite: "frozen rust".into(),
                checkpoint: ckpt_short.clone(),
                score: score as f32,
                tasks: e.get("tasks_evaluated").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                detail: "pass@1 after repair".into(),
            });
        }
    }
    for (key, gate) in [("m5_passed", "m5"), ("m6_passed", "m6")] {
        if let Some(p) = v.get(key).and_then(|x| x.as_bool()) {
            gates.push(GateBadge { gate: gate.into(), passed: p, detail: kind.label().into() });
        }
    }
    if let Some(ks) = v.get("final_kill_switches").and_then(|x| x.get("switches")).and_then(|x| x.as_array()) {
        let entries: Vec<KillSwitchEntry> = ks.iter().enumerate().map(|(i, s)| {
            let id = s.get("id").and_then(|x| x.as_str()).unwrap_or("");
            KillSwitchEntry {
                code: format!("ks-{}", i + 1),
                label: id.split_whitespace().nth(1).unwrap_or("switch").to_lowercase(),
                tripped: s.get("triggered").and_then(|x| x.as_bool()).unwrap_or(false),
                detail: s.get("detail").and_then(|x| x.as_str()).unwrap_or("").to_lowercase(),
            }
        }).collect();
        let _ = ev_tx.send(AdapterEvent::KillSwitches(entries));
    }
    if !rows.is_empty() || !gates.is_empty() {
        let _ = ev_tx.send(AdapterEvent::EvalReport { rows, gates });
    }
    // RSI generations → population pareto rows.
    if let Some(gens) = v.get("generations").and_then(|x| x.as_array()) {
        let minds: Vec<MindSummary> = gens.iter().enumerate().map(|(i, g)| {
            let rust = g
                .get("rust_pass1")
                .or_else(|| g.get("haec_rust_pass1"))
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0) as f32;
            let eng = g
                .get("english_score")
                .or_else(|| g.get("haec_english_mean_score"))
                .and_then(|x| x.as_f64())
                .unwrap_or(0.0) as f32;
            MindSummary {
                id: 100 + i,
                name: format!("rsi_gen_{i}"),
                cohort: "gen".into(),
                elo: 1800.0 + rust * 700.0,
                turing: 0.5 + eng * 0.5,
                ccs: g
                    .get("ccs")
                    .or_else(|| g.get("ccs_mean"))
                    .and_then(|x| x.as_f64())
                    .unwrap_or(0.0) as f32,
                k_bar: g.get("mean_k").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32,
                archetype: format!("gen {i}"),
                pareto_front: false,
            }
        }).collect();
        if !minds.is_empty() {
            let _ = ev_tx.send(AdapterEvent::JobLog(format!("rsi {} generations", minds.len())));
        }
    }
    let _ = root;
}

// ---------------------------------------------------------------- CPU probe verification

struct ProbeCtx {
    compiler: marrow_systemizer::RustcWasmCompiler,
    haec_std: Option<marrow_systemizer::HaecStdCrate>,
    scratch: tempfile::TempDir,
}

impl ProbeCtx {
    fn new(root: &Path) -> Option<Self> {
        let scratch = tempfile::Builder::new().prefix("haec_probe_").tempdir().ok()?;
        let compiler = marrow_systemizer::RustcWasmCompiler::new(scratch.path()).ok()?;
        let haec_std = marrow_systemizer::HaecStdCrate::open_or_init(root.join("results/haec_std_crate")).ok();
        Some(Self { compiler, haec_std, scratch })
    }

    fn run(&self, label: &str, source: &str, mode: ControlPolicy, fuel: f32, ignore_wall: bool, ev_tx: &Sender<AdapterEvent>) {
        use marrow_systemizer::{CompileMode, check_rust_source_ks8};
        let ks8 = check_rust_source_ks8(source, &[]);
        if !ks8.passed {
            let reason = ks8.violations.first().map(|v| format!("{:?}", v.kind)).unwrap_or_else(|| "ks-8".into());
            let _ = ev_tx.send(AdapterEvent::Verified {
                label: label.into(), passed: false, blocked: true, timed_out: false,
                ms: 0.0, tests: 0, rustc_calls: self.compiler.total_rustc_calls(), wasm_bytes: 0, fuel_pct: 0.0,
            });
            let _ = ev_tx.send(AdapterEvent::Quarantine { path: label.into(), blocked: true });
            let _ = ev_tx.send(AdapterEvent::JobLog(format!("probe {label} ks-8 blocked: {reason}")));
            return;
        }
        if mode == ControlPolicy::StaticOnly {
            let _ = ev_tx.send(AdapterEvent::Verified {
                label: label.into(), passed: true, blocked: false, timed_out: false,
                ms: 0.0, tests: 0, rustc_calls: self.compiler.total_rustc_calls(), wasm_bytes: 0, fuel_pct: 0.0,
            });
            return;
        }
        let cleaned: String = source
            .lines()
            .filter(|l| !l.trim_start().starts_with("#![no_std]"))
            .collect::<Vec<_>>()
            .join("\n");
        let instrumented = super::selftest::instrument(&cleaned);
        let body = instrumented
            .as_ref()
            .map(|inst| inst.source.as_str())
            .unwrap_or(cleaned.as_str());
        let panic_mod = "\nmod __probe_panic { #[panic_handler] fn panic(_: &core::panic::PanicInfo) -> ! { core::arch::wasm32::unreachable() } }\n";
        let wrapped = format!("#![no_std]\n{body}{panic_mod}");
        let out = self.compiler.compile_with_haec_std("probe", &wrapped, CompileMode::NoStd, self.haec_std.as_ref());
        let (out, mode_label) = if out.success {
            (out, "no_std")
        } else {
            let std_out = self.compiler.compile_with_haec_std("probe_std", &format!("{body}\n"), CompileMode::StdPure, self.haec_std.as_ref());
            if std_out.success { (std_out, "std_pure") } else { (out, "no_std") }
        };
        if !out.success {
            let _ = ev_tx.send(AdapterEvent::Verified {
                label: label.into(), passed: false, blocked: false, timed_out: false,
                ms: out.compile_ms as f32, tests: 0, rustc_calls: self.compiler.total_rustc_calls(),
                wasm_bytes: 0, fuel_pct: 0.0,
            });
            let _ = ev_tx.send(AdapterEvent::JobLog(format!("probe {label} compile failed: {}", out.compact_error_summary(160))));
            return;
        }
        let exec_mode = match mode {
            ControlPolicy::Cranelift => cradle::WasmExecMode::Cranelift,
            _ => cradle::WasmExecMode::PulleyInterpreter,
        };
        let mut cfg = if exec_mode == cradle::WasmExecMode::Cranelift {
            cradle::WasmSandboxConfig::cranelift()
        } else {
            cradle::WasmSandboxConfig::pulley_interpreter()
        };
        cfg.fuel_budget = fuel.max(1000.0) as u64;
        if ignore_wall { cfg.wall_deadline_ms = 600_000; }
        let sandbox = match cradle::WasmSandbox::new(cfg) {
            Ok(s) => s,
            Err(e) => {
                let _ = ev_tx.send(AdapterEvent::JobLog(format!("probe {label} sandbox init failed: {e}")));
                return;
            }
        };
        if let Err(e) = sandbox.compile_strict(&out.wasm_bytes) {
            let _ = ev_tx.send(AdapterEvent::Verified {
                label: label.into(), passed: false, blocked: true, timed_out: false,
                ms: out.compile_ms as f32, tests: 0, rustc_calls: self.compiler.total_rustc_calls(),
                wasm_bytes: out.wasm_bytes.len() as u64, fuel_pct: 0.0,
            });
            let _ = ev_tx.send(AdapterEvent::Quarantine { path: label.into(), blocked: true });
            let _ = ev_tx.send(AdapterEvent::JobLog(format!("probe {label} zero-import rejected: {e}")));
            return;
        }
        // Run self_test if exported; otherwise compile success is a pass.
        let module = match sandbox.compile_module(&out.wasm_bytes) {
            Ok(m) => m,
            Err(e) => {
                let _ = ev_tx.send(AdapterEvent::JobLog(format!("probe {label} module rejected: {e}")));
                return;
            }
        };
        let start = Instant::now();
        let (passed, timed_out, fuel_pct, tests_run) = if let Some(ref inst) = instrumented {
            let mut all_ok = true;
            let mut any_timeout = false;
            let mut max_fuel = 0.0f32;
            let mut passed_cnt = 0u32;
            for chk in &inst.checks {
                match sandbox.run_i32_nullary_compiled(&module, &chk.export) {
                    Ok(o) => {
                        let fp = (o.fuel_consumed as f32 / fuel.max(1.0) * 100.0).clamp(0.0, 100.0);
                        max_fuel = max_fuel.max(fp);
                        if !chk.expect_panic && o.value == 0 {
                            passed_cnt += 1;
                        } else {
                            all_ok = false;
                        }
                    }
                    Err(
                        cradle::WasmSandboxError::OutOfFuel { .. }
                        | cradle::WasmSandboxError::EpochInterrupted { .. }
                        | cradle::WasmSandboxError::WallClockExceeded { .. },
                    ) => {
                        all_ok = false;
                        any_timeout = true;
                        max_fuel = 100.0;
                    }
                    Err(cradle::WasmSandboxError::Trap { .. }) => {
                        if chk.expect_panic {
                            passed_cnt += 1;
                        } else {
                            all_ok = false;
                        }
                        max_fuel = max_fuel.max(50.0);
                    }
                    Err(_) => {
                        all_ok = false;
                    }
                }
            }
            (all_ok, any_timeout, max_fuel, passed_cnt)
        } else {
            (true, false, 0.0, 0)
        };
        let ms = start.elapsed().as_secs_f32() * 1000.0 + out.compile_ms as f32;
        let _ = ev_tx.send(AdapterEvent::Verified {
            label: format!("{label} ({mode_label})"), passed, blocked: false, timed_out,
            ms, tests: tests_run, rustc_calls: self.compiler.total_rustc_calls(),
            wasm_bytes: out.wasm_bytes.len() as u64, fuel_pct,
        });
        let _ = self.scratch;
    }
}

// ---------------------------------------------------------------- checkpoint verify_strict

fn verify_checkpoint(dir: &Path, ev_tx: &Sender<AdapterEvent>) {
    let vk = match marrow_nn::founder_verifying_key() {
        Ok(k) => k,
        Err(e) => {
            let _ = ev_tx.send(AdapterEvent::CheckpointVerified {
                sha256: "key-error".into(),
                verified: false,
                signed: false,
            });
            let _ = ev_tx.send(AdapterEvent::JobLog(format!(
                "verify_strict failed: founder verifying key unavailable: {e:#}"
            )));
            return;
        }
    };
    match marrow_nn::verify_bf16_checkpoint(dir, Some(&vk)) {
        Ok(v) => {
            let sha = v.manifest.safetensors_sha256.clone();
            let signed = v.manifest.signature_hex.is_some();
            let _ = ev_tx.send(AdapterEvent::CheckpointVerified {
                sha256: sha.chars().take(16).collect(),
                verified: true,
                signed,
            });
        }
        Err(e) => {
            let _ = ev_tx.send(AdapterEvent::CheckpointVerified {
                sha256: "mismatch".into(), verified: false, signed: false,
            });
            let _ = ev_tx.send(AdapterEvent::JobLog(format!("verify_strict failed: {e:#}")));
        }
    }
}

// ---------------------------------------------------------------- dusk replay (CPU phases 1-2)

fn run_dusk(root: &Path, ev_tx: &Sender<AdapterEvent>, status: &Arc<Mutex<JobStatus>>) {
    let path = root.join("results/harness_episodic.jsonl");
    let store = match marrow_memory::EpisodicStore::open_jsonl(&path) {
        Ok(s) => s,
        Err(e) => {
            let _ = ev_tx.send(AdapterEvent::JobLog(format!("dusk: no episodic store ({e}); nothing to replay")));
            let _ = ev_tx.send(AdapterEvent::Dusk { active: false, phase: "awake".into(), pressure: 0.0 });
            return;
        }
    };
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let cfg = marrow_dusk::DuskConfig::default();
    let _ = ev_tx.send(AdapterEvent::Dusk { active: true, phase: "phase 1 replay".into(), pressure: 0.8 });
    let priority = marrow_dusk::select_priority_replay_with_scorer(&store, now, &cfg.replay, None);
    let imagined = marrow_dusk::synthesize_generative_replay(&priority, cfg.seed, cfg.stage, &cfg.replay);
    let _ = ev_tx.send(AdapterEvent::JobLog(format!(
        "dusk: {} priority + {} imagined replay items (phases 1-2; distill/consolidate need the gpu trainer)",
        priority.len(), imagined.len()
    )));
    let _ = ev_tx.send(AdapterEvent::Dusk { active: true, phase: "phase 2 generative replay".into(), pressure: 0.6 });
    let st = JobStatus::Done { report: format!("dusk replay {}+{}", priority.len(), imagined.len()) };
    *status.lock().unwrap() = st.clone();
    let _ = ev_tx.send(AdapterEvent::Job(st));
    let _ = ev_tx.send(AdapterEvent::Dusk { active: false, phase: "awake".into(), pressure: 0.2 });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_progress_extracts_step_total_loss() {
        assert_eq!(parse_progress("step 12/100 loss=0.42"), Some((12, 100, 0.42)));
        let (s, t, _) = parse_progress("generation 3/6").unwrap();
        assert_eq!((s, t), (3, 6));
        assert!(parse_progress("hello world").is_none());
    }

    #[test]
    fn every_jobkind_argv_is_spawnable() {
        // Fake-spawn planning: each kind resolves a binary name and a non-empty argv
        // (except the no-flag rounds), proving the intent → job-start path.
        for kind in JobKind::ALL {
            let opts = kind.default_options();
            let argv = kind.argv(&opts);
            let bin = kind.binary();
            assert!(!bin.is_empty());
            if !kind.subcommand().is_empty() {
                assert_eq!(argv[0], kind.subcommand());
            }
        }
    }

    #[test]
    fn vram_gate_refuses_gpu_job_under_pressure() {
        let vram = Arc::new(Mutex::new((10000u32, 10752u32)));
        let (ev_tx, ev_rx) = mpsc::channel();
        let status = Arc::new(Mutex::new(JobStatus::Idle));
        let root = PathBuf::from("/nonexistent");
        // free = 752 < 2048 → refused, no child spawned.
        let r = start_subprocess(&root, JobKind::StageA, &JobKind::StageA.default_options(), &ev_tx, &status, &vram);
        assert!(r.is_none());
        assert!(matches!(*status.lock().unwrap(), JobStatus::Failed { .. }));
        let logs: Vec<_> = ev_rx.try_iter().collect();
        assert!(logs.iter().any(|e| matches!(e, AdapterEvent::JobLog(l) if l.contains("ks-2 vram gate"))));
    }
}
