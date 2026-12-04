#![forbid(unsafe_code)]

//! Pure backend adapter: folds plain-data engine / job / NVML inputs into a `UiSnapshot`
//! and plans job argv. Zero I/O, zero CUDA — the harness bridge (`harness/src/ui_bridge.rs`)
//! converts `EngineEvent`s into these plain inputs and routes `UiIntent`s to the engine /
//! job runner. This keeps `quiddity-ui` a pure presentation + transport crate (spec §5.1).

use crate::telemetry::{
    BoundedLatestSlot, EvalResultRow, ExecRow, GateBadge, JobKind, JobStatus, KillSwitchEntry,
    LeagueBotEntry, MindSummary, ResearchEntry, Suite, UiEventEntry, UiEventKind, UiSnapshot,
};
use std::collections::{BTreeMap, VecDeque};

/// Host-side event ring cap (the view shows at most 120).
pub const EVENT_RING_CAP: usize = 200;
/// Trace sample ring cap.
pub const SAMPLE_CAP: usize = 240;
/// CCS history cap (thrive's sparkline window).
pub const CCS_CAP: usize = 48;

/// A discovered checkpoint, plain data (mirrors harness `CheckpointInfo`).
#[derive(Clone, Debug, PartialEq)]
pub struct PlainCheckpoint {
    pub name: String,
    pub short_label: String,
    pub stage: i32,
    pub step: usize,
    pub num_params: usize,
    pub signed: bool,
}

/// Plain-data inputs folded into the snapshot (mirrors `EngineEvent` + job runner output).
#[derive(Clone, Debug)]
pub enum AdapterEvent {
    Phase(String),
    Ready {
        gpu_name: String,
        vram_used_mib: f32,
        vram_total_mib: f32,
        power_w: f32,
        temp_c: u32,
        checkpoint: String,
        signed: bool,
        moe_active: bool,
        rag_docs: usize,
        episodic_count: usize,
        haec_std_mods: usize,
    },
    Checkpoints(Vec<PlainCheckpoint>),
    Route {
        expert: String,
        k: usize,
        entropy: f32,
    },
    Stream {
        elapsed: f32,
        tok_s: f32,
        k: f32,
        entropy: f32,
        tokens: u64,
    },
    TurnDone {
        ccs: f32,
        craving: f32,
        dom_hack: f32,
        drives: [f32; 6],
        mean_k: f32,
        entropy: f32,
        tok_s: f32,
        elapsed: f32,
        tokens: u64,
        refused: bool,
        verified: Option<bool>,
        cusum: f32,
    },
    Verified {
        label: String,
        passed: bool,
        blocked: bool,
        timed_out: bool,
        ms: f32,
        tests: u32,
        rustc_calls: u64,
        wasm_bytes: u64,
        fuel_pct: f32,
    },
    Job(JobStatus),
    JobLog(String),
    Error(String),
    Dusk {
        active: bool,
        phase: String,
        pressure: f32,
    },
    EvalReport {
        rows: Vec<EvalResultRow>,
        gates: Vec<GateBadge>,
    },
    Research {
        entries: Vec<ResearchEntry>,
        files: BTreeMap<String, String>,
    },
    ExpertsConnected(bool),
    Quarantine {
        path: String,
        blocked: bool,
    },
    /// `verify_strict` (SHA-256 + Ed25519) result for the active checkpoint.
    CheckpointVerified {
        sha256: String,
        verified: bool,
        signed: bool,
    },
    KillSwitches(Vec<KillSwitchEntry>),
    /// The host has applied this many forwarded intents (optimistic-UI handshake).
    IntentApplied(u64),
}

/// Folds plain inputs into a live `UiSnapshot` and publishes it into the transport slot.
pub struct UiAdapter {
    pub snapshot: UiSnapshot,
    ring: VecDeque<UiEventEntry>,
    next_seq: u64,
    clock: f32,
    exec_id: u32,
    /// RSI generation rows kept separate from the checkpoint registry.
    generations: Vec<MindSummary>,
}

impl UiAdapter {
    pub fn new(base: UiSnapshot) -> Self {
        Self {
            snapshot: base,
            ring: VecDeque::new(),
            next_seq: 0,
            clock: 0.0,
            exec_id: 0,
            generations: Vec::new(),
        }
    }

    /// Appends one bounded event line (newest last; the view reverses).
    pub fn log(&mut self, kind: UiEventKind, text: impl Into<String>) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.ring.push_back(UiEventEntry {
            seq,
            time: self.clock,
            kind,
            text: text.into(),
        });
        while self.ring.len() > EVENT_RING_CAP {
            self.ring.pop_front();
        }
        self.snapshot.sandbox.total_events = self.next_seq;
    }

    pub fn clear_events(&mut self) {
        self.ring.clear();
    }

    /// Folds one plain input into the snapshot.
    pub fn apply(&mut self, ev: AdapterEvent) {
        match ev {
            AdapterEvent::Phase(p) => {
                self.snapshot.system.stage = p.clone();
                self.log(UiEventKind::Control, format!("phase {p}"));
            }
            AdapterEvent::Ready {
                gpu_name,
                vram_used_mib,
                vram_total_mib,
                power_w,
                temp_c,
                checkpoint,
                signed,
                moe_active,
                rag_docs,
                episodic_count,
                haec_std_mods,
            } => {
                let sys = &mut self.snapshot.system;
                sys.gpu_name = gpu_name;
                sys.vram_mib = vram_used_mib.round() as u32;
                sys.vram_budget_mib = if vram_total_mib > 0.0 {
                    // KS-2 hard cap: 10.5 GiB regardless of the physical total.
                    (vram_total_mib.min(10752.0)).round() as u32
                } else {
                    10752
                };
                sys.watts = power_w;
                sys.temp_c = temp_c;
                sys.stage = "ready".into();
                sys.checkpoint_signed = signed;
                sys.kill_switches[1].detail =
                    format!("{:.2} / 10.50 gib", vram_used_mib / 1024.0);
                sys.kill_switches[6].detail = if signed { "verified" } else { "unsigned" }.into();
                self.snapshot.league.experts_connected = moe_active;
                self.snapshot.league.experts_addr = format!(
                    "loopback  kb {rag_docs}  ep {episodic_count}  std {haec_std_mods}"
                );
                let sb = &mut self.snapshot.sandbox;
                sb.live = true;
                sb.sandbox_available = true;
                self.snapshot.mind.attention = vec![
                    crate::telemetry::EntityAttention {
                        entity: "rag kb".into(),
                        weight: (rag_docs as f32 / 1580.0).clamp(0.0, 1.0),
                    },
                    crate::telemetry::EntityAttention {
                        entity: "episodic".into(),
                        weight: (episodic_count as f32 / 64.0).clamp(0.0, 1.0),
                    },
                ];
                self.log(
                    UiEventKind::Control,
                    format!("ready {checkpoint} signed={signed}"),
                );
            }
            AdapterEvent::Checkpoints(cks) => {
                self.rebuild_population(cks);
            }
            AdapterEvent::Route { expert, k, entropy } => {
                self.snapshot.arena.mean_k = k as f32;
                self.snapshot.arena.entropy = entropy;
                self.snapshot.mind.attention.insert(
                    0,
                    crate::telemetry::EntityAttention {
                        entity: expert.clone(),
                        weight: 0.69,
                    },
                );
                self.snapshot.mind.attention.truncate(6);
                self.log(UiEventKind::Route, format!("route {expert} k={k}"));
            }
            AdapterEvent::Stream {
                elapsed,
                tok_s,
                k,
                entropy,
                tokens,
            } => {
                self.clock = elapsed;
                let a = &mut self.snapshot.arena;
                a.tok_per_s = tok_s;
                a.mean_k = k;
                a.entropy = entropy;
                a.clock_sec = elapsed;
                a.scene.samples.push(crate::telemetry::TraceSample {
                    t: elapsed,
                    tok_s,
                    k,
                    entropy,
                });
                while a.scene.samples.len() > SAMPLE_CAP {
                    a.scene.samples.remove(0);
                }
                a.scene.window_sec = elapsed.max(60.0);
                let bin = ((k.round() as usize).saturating_sub(1)).min(11);
                let hist = &mut self.snapshot.mind.loop_histogram;
                hist[bin] += 1.0;
                let total: f32 = hist.iter().sum();
                if total > 0.0 {
                    for h in hist.iter_mut() {
                        *h /= total;
                    }
                }
                self.snapshot.system.tokens_per_sec = tok_s as f64;
                self.snapshot.system.ms_per_step = if tok_s > 0.0 { 1000.0 / tok_s } else { 0.0 };
                let _ = tokens;
            }
            AdapterEvent::TurnDone {
                ccs,
                craving,
                dom_hack,
                drives,
                mean_k,
                entropy,
                tok_s,
                elapsed,
                tokens,
                refused,
                verified,
                cusum,
            } => {
                let ch = &mut self.snapshot.choice;
                ch.ccs_current = ccs;
                ch.ccs_history.push(ccs);
                while ch.ccs_history.len() > CCS_CAP {
                    ch.ccs_history.remove(0);
                }
                ch.craving_delta = craving;
                ch.cusum = cusum;
                ch.obs_audit = dom_hack;
                ch.acc_conflict = (entropy / 4.5).clamp(0.0, 1.0);
                if refused {
                    ch.recent_vetoes += 1;
                }
                ch.veto_active = refused && craving > 0.5;
                let names = ["energy", "curiosity", "coherence", "social", "rest", "mastery"];
                self.snapshot.mind.drives = std::array::from_fn(|i| {
                    crate::telemetry::DriveReading {
                        name: names[i].into(),
                        deviation: drives[i],
                    }
                });
                self.snapshot.mind.decode.entropy = (entropy / 4.5).clamp(0.0, 1.0) * 2.0 - 1.0;
                self.snapshot.arena.mean_k = mean_k;
                self.snapshot.arena.entropy = entropy;
                self.snapshot.arena.tok_per_s = tok_s;
                self.snapshot.arena.clock_sec = elapsed;
                self.snapshot.system.tokens_per_sec = tok_s as f64;
                self.log(
                    UiEventKind::Turn,
                    format!(
                        "turn done {tokens} tok ccs={ccs:.2} craving={craving:.2} verified={verified:?}"
                    ),
                );
            }
            AdapterEvent::Verified {
                label,
                passed,
                blocked,
                timed_out,
                ms,
                tests,
                rustc_calls,
                wasm_bytes,
                fuel_pct,
            } => {
                self.exec_id += 1;
                let sb = &mut self.snapshot.sandbox;
                sb.elapsed_s = ms / 1000.0;
                sb.rustc_calls = rustc_calls;
                sb.wasm_bytes = wasm_bytes;
                sb.tests_passed = sb.tests_passed.saturating_add(tests);
                sb.rows.push(ExecRow {
                    id: self.exec_id,
                    label: label.clone(),
                    ms,
                    fuel_pct,
                    passed,
                    blocked,
                    timed_out,
                    calls: 1,
                });
                while sb.rows.len() > 24 {
                    sb.rows.remove(0);
                }
                if blocked {
                    self.snapshot.league.quarantined_path = label.clone();
                    self.snapshot.league.quarantine_blocked = true;
                    self.snapshot.system.kill_switches[7].tripped = true;
                    self.snapshot.system.kill_switches[7].detail = "1 violation".into();
                }
                self.log(
                    UiEventKind::Verify,
                    format!(
                        "verify {label} {}",
                        if blocked {
                            "ks-8 blocked"
                        } else if timed_out {
                            "timeout"
                        } else if passed {
                            "passed"
                        } else {
                            "failed"
                        }
                    ),
                );
            }
            AdapterEvent::Job(status) => {
                let running = status.is_running();
                self.snapshot.train.job = status.clone();
                self.snapshot.training_active = running;
                if running {
                    self.snapshot.system.stage = format!("job {}", status.label());
                }
                self.log(UiEventKind::Control, format!("job {}", status.label()));
            }
            AdapterEvent::JobLog(line) => {
                self.log(UiEventKind::Stream, line);
            }
            AdapterEvent::Error(msg) => {
                self.snapshot.system.stage = "error".into();
                self.log(UiEventKind::Guard, format!("error {msg}"));
            }
            AdapterEvent::Dusk {
                active,
                phase,
                pressure,
            } => {
                self.snapshot.mind.dusk_active = active;
                self.snapshot.mind.dusk_phase = phase.clone();
                self.snapshot.mind.dusk_pressure = pressure;
                if active {
                    self.snapshot.population.dusk_cycles += 1;
                }
                self.log(UiEventKind::Control, format!("dusk {phase}"));
            }
            AdapterEvent::EvalReport { rows, gates } => {
                self.snapshot.eval.rows = rows.clone();
                self.snapshot.eval.gates = gates;
                self.rebuild_league(&rows);
                self.log(UiEventKind::Verify, format!("eval report {} rows", rows.len()));
            }
            AdapterEvent::Research { entries, files } => {
                self.snapshot.research.entries = entries;
                self.snapshot.research.files = files;
            }
            AdapterEvent::ExpertsConnected(on) => {
                self.snapshot.league.experts_connected = on;
                self.log(UiEventKind::Control, format!("experts connected={on}"));
            }
            AdapterEvent::Quarantine { path, blocked } => {
                self.snapshot.league.quarantined_path = path;
                self.snapshot.league.quarantine_blocked = blocked;
            }
            AdapterEvent::CheckpointVerified {
                sha256,
                verified,
                signed,
            } => {
                self.snapshot.system.checkpoint_sha256 = sha256;
                self.snapshot.system.checkpoint_verified = verified;
                self.snapshot.system.checkpoint_signed = signed;
                self.snapshot.system.kill_switches[6].tripped = !verified;
                self.snapshot.system.kill_switches[6].detail =
                    if verified { "verified" } else { "integrity violation" }.into();
                self.log(
                    UiEventKind::Verify,
                    format!("checkpoint verify sha256+ed25519 verified={verified} signed={signed}"),
                );
            }
            AdapterEvent::KillSwitches(ks) => {
                for (i, entry) in ks.into_iter().take(10).enumerate() {
                    self.snapshot.system.kill_switches[i] = entry;
                }
            }
            AdapterEvent::IntentApplied(n) => {
                self.snapshot.sandbox.intents_applied = n;
            }
        }
        self.snapshot.sandbox.events = self.ring.iter().cloned().collect();
    }

    fn rebuild_population(&mut self, cks: Vec<PlainCheckpoint>) {
        let scores: BTreeMap<String, (f32, f32)> = self
            .snapshot
            .eval
            .rows
            .iter()
            .map(|r| (r.checkpoint.clone(), (r.score, r.score)))
            .collect();
        let mut minds: Vec<MindSummary> = cks
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let (rust, eng) = scores.get(&c.short_label).copied().unwrap_or((0.0, 0.0));
                MindSummary {
                    id: i,
                    name: c.name.clone(),
                    cohort: "m".into(),
                    elo: 1800.0 + rust * 700.0,
                    turing: 0.5 + eng * 0.5,
                    ccs: self.snapshot.choice.ccs_current,
                    k_bar: self.snapshot.arena.mean_k,
                    archetype: c.short_label.clone(),
                    pareto_front: false,
                }
            })
            .collect();
        // Pareto front on (rust, english) among scored rows.
        for i in 0..minds.len() {
            let dominated = minds.iter().enumerate().any(|(j, other)| {
                j != i
                    && other.elo >= minds[i].elo
                    && other.turing >= minds[i].turing
                    && (other.elo > minds[i].elo || other.turing > minds[i].turing)
            });
            minds[i].pareto_front = !dominated && (minds[i].elo > 1800.0 || minds[i].turing > 0.5);
        }
        let gen_base = minds.len();
        for (g, row) in self.generations.iter_mut().enumerate() {
            row.id = gen_base + g;
        }
        minds.extend(self.generations.iter().cloned());
        self.snapshot.population.minds = minds;
    }

    fn rebuild_league(&mut self, rows: &[EvalResultRow]) {
        let mut bots: Vec<LeagueBotEntry> = rows
            .iter()
            .map(|r| LeagueBotEntry {
                name: format!("{} {}", r.checkpoint, r.suite),
                tier: r.checkpoint.clone(),
                elo: 1800.0 + r.score * 700.0,
                winrate: r.score,
                games: r.tasks,
                historical: false,
            })
            .collect();
        // Keep the expert ladder rows (tier "expert") from the prior snapshot.
        for b in &self.snapshot.league.bots {
            if b.tier == "expert" {
                bots.push(b.clone());
            }
        }
        self.snapshot.league.bots = bots;
    }

    /// Records RSI generation rows (from Stage D reports).
    pub fn set_generations(&mut self, gens: Vec<MindSummary>) {
        self.generations = gens;
    }

    /// Publishes the folded snapshot into the transport slot.
    pub fn publish(&self, slot: &BoundedLatestSlot<UiSnapshot>) -> u64 {
        slot.publish(self.snapshot.clone())
    }
}

/// VRAM gate (KS-2): refuse a GPU job when free VRAM is below the required floor.
pub fn vram_gate_ok(snapshot: &UiSnapshot, job: JobKind, free_min_mib: u32) -> bool {
    if !job.uses_gpu() {
        return true;
    }
    let free = snapshot
        .system
        .vram_budget_mib
        .saturating_sub(snapshot.system.vram_mib);
    free >= free_min_mib
}

/// Builds the option map for an eval suite run (eval-only mode, zero marrow changes).
pub fn suite_opts(suite: Suite, eval_max_tasks: &str, resume_ckpt: &str) -> BTreeMap<String, String> {
    let mut opts = suite.job().default_options();
    opts.insert("eval-only".into(), "true".into());
    if !eval_max_tasks.is_empty() {
        opts.insert("eval-max-tasks".into(), eval_max_tasks.to_owned());
    }
    if !resume_ckpt.is_empty() {
        opts.insert("resume-ckpt".into(), resume_ckpt.to_owned());
    }
    opts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folds_stream_and_turn_into_snapshot() {
        let mut a = UiAdapter::new(UiSnapshot::empty());
        a.apply(AdapterEvent::Stream {
            elapsed: 1.0,
            tok_s: 42.0,
            k: 7.0,
            entropy: 0.4,
            tokens: 42,
        });
        assert_eq!(a.snapshot.arena.tok_per_s, 42.0);
        assert_eq!(a.snapshot.arena.scene.samples.len(), 1);
        a.apply(AdapterEvent::TurnDone {
            ccs: 0.8,
            craving: 0.6,
            dom_hack: 0.03,
            drives: [0.1; 6],
            mean_k: 7.0,
            entropy: 0.4,
            tok_s: 42.0,
            elapsed: 1.0,
            tokens: 42,
            refused: true,
            verified: Some(false),
            cusum: 1.2,
        });
        assert!(a.snapshot.choice.veto_active);
        assert_eq!(a.snapshot.choice.recent_vetoes, 1);
        assert_eq!(a.snapshot.mind.drives[0].deviation, 0.1);
        assert!(!a.snapshot.sandbox.events.is_empty());
    }

    #[test]
    fn vram_gate_refuses_under_pressure() {
        let mut s = UiSnapshot::idle();
        s.system.vram_mib = 10000;
        s.system.vram_budget_mib = 10752;
        assert!(!vram_gate_ok(&s, JobKind::StageA, 2048));
        assert!(vram_gate_ok(&s, JobKind::EscapeTests, 2048));
        s.system.vram_mib = 2000;
        assert!(vram_gate_ok(&s, JobKind::StageA, 2048));
    }

    #[test]
    fn suite_opts_force_eval_only() {
        let opts = suite_opts(Suite::FrozenRust, "8", "ckpt");
        assert_eq!(opts.get("eval-only").unwrap(), "true");
        assert_eq!(opts.get("eval-max-tasks").unwrap(), "8");
        assert_eq!(opts.get("resume-ckpt").unwrap(), "ckpt");
        let argv = Suite::FrozenRust.job().argv(&opts);
        assert!(argv.contains(&"--eval-only".to_owned()));
    }
}
