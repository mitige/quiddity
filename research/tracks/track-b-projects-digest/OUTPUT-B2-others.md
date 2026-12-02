# OUTPUT-B2 — Digest of prior projects: magi, faith/lingshu "baby brain", despair/Nyx, tesseract

**Purpose:** extract what three prior projects actually built and what the new project ("What Makes Us Us": non-LLM language acquisition, looped-transformer core, pure-Rust CUDA, single RTX 3060) can reuse.
**Date:** 2026-12-01. **Mode:** read-only; every number below is quoted from a file that was opened.
**Files requested:** all present. Not read for budget: `faith/docs/FAITH40.md`, `FAITH2.md`, `POLAR.md`, `pvp-theory.md`, and `face/lingshu-backup-original/`. The `grep -ril babil faith/src` hits are false positives (`probability` in `humanize.rs`, `combat.rs`); the real stage logic lives in `face/src/*.cpp`.

---

## 1. magi — the 4D-memory concept and its value for episodic memory with a time axis

There are **two different things called magi** on this machine, and they must not be conflated.

**(a) The Rust desktop app** (`WindowsBackup/Projects/ai/magi/`, Rust/egui, docs in French). Purpose (`PRODUCT.md`): a single technical operator exploring his DSH memory and Obsidian vault without losing procedures and intentions across context compaction. "Success is finding the right information with its provenance, its observed relations and its temporal dimension."

The 4D idea, precisely:
- `Coordinate([f64;4])` is private, built by `from_shares` (finite, non-negative, normalised to sum 1). Canonical order: **moment, meaning, method, motive**. The point lives on an R⁴ simplex whose *intrinsic dimension is three* — `RESEARCH.md` says so explicitly and disclaims any "intrinsic fourth dimension".
- Distance: `weighted_distance` in `[0,1]`. `Rotation4` applies the six planar rotations in a fixed order. `Projector` does perspective 4D→3D on `w`, then 3D→2D on `z`, with clipping behind each camera (`projection.rs` has no egui dependency).
- **Time is not one of the four axes.** `PRODUCT.md`: "the r⁴→r³→screen projection stays real and explainable, *time stays independent*." Time lives in the symbolic world model instead.
- World model (`ARCHITECTURE.md`): `Observation{subject, predicate, target, weight, confidence, valid_from/to, recorded_at}`; `Event` = observation | retraction | rule, appended to `world/events.jsonl` with a monotonic sequence; `WorldModel::open` *replays* the journal and rebuilds the identical state; `apply_rule` is a recorded transition, `simulate_stale` runs a transition on a clone without mutating; `adamic_adar` produces `LinkHypothesis` objects kept separate from factual edges.
- Retrieval: BM25 (normalised by query max) + spatial proximity + `world::propagate` from lexical seeds (`parent × decay × observation.weight`, best path per node, bounded depth/budget). `score::combine` normalises only the *active* channels; "no hidden prior replaces an absent channel". **The camera and rotations never enter retrieval**, so geometry can be ablated without measuring projection artefacts.
- Evaluation (`EVALUATION.md`, `evaluation.json`): 13 synthetic memories, 7 queries, 50 repetitions, release, rayon 8 threads. Hybrid nDCG@10 **0.9927** vs lexical 0.9628; recall@10 1.000 vs 0.929; mean latency 24–37 µs. The doc itself lists what this does *not* prove: no general superiority, no statistical significance, no real-vault scale, coordinates not validated as a cognitive taxonomy.

**(b) The runtime store** `~/.magi/memory/` — a hook-driven agent memory, not the egui app. Contents (measured): `state.json` 148 nodes, `events.jsonl` 1 568 events, `hooks_state.json` per-conversation `injected_ids` (which memories were injected into which conversation, with `turn_count`).
- Node schema: `coord{x,y,z,t}` — here **t is a real timestamp**, not a share; `bitemporal{valid_from, valid_until, tx_ingested, tx_superseded, last_access, recheck_horizon_secs}`; `grid_phase` (12 floats, a grid-cell-like phase code); `layer` ∈ anchor/structural/knowledge/contextual/unresolved (3/19/61/56/9); `lifecycle` ∈ active/superseded/forgotten (94/53/1); `verification` ∈ observed/unverified/verified (77/44/27); `ccg{capability, preconditions, sub_capabilities, execution, verification, …}`; `surprise`, `importance`, `confidence`, `value_potential`, `access_count`, `edges`, `superseded_by`.
- Events: ingest 148, sleep 56, retrieve 208, observe 1 143, verify 10, predict 2, forget 1; consensus approve 1 513 / supersede 53 / defer 2. Every ingest runs the same four hops: `balthasar→firewall_screen`, `casper→project_4d_and_predict` (emits a surprise score and a 3-D projection), `balthasar→resolve_bitemporal_window` (decides `supersede=0/1`, finds `session_prev`), `balthasar→link_spatiotemporal_edges`. Retrieve runs `manifold_4d_expand → bitemporal_filter_and_decay → freshness_advisories → ppr_and_ucurve_pack`. Sleep runs `swr_spatial_induction → scrub_confusable_distractors → confirm_layer_promotions`. The first node's content names the tri-module protocol: melchior = 4D world model, balthasar = bi-temporal hippocampus + SWR consolidation, casper = anti-degradation retrieval + firewall; "modules invoke each other autonomously and vote on every mutation".

**Value for the new project.** The reusable idea is not "R⁴ is magic" — magi's own docs deny that. It is the *separation*:
1. **Bitemporal validity** (`valid_from/until` = when the belief was true in the world; `tx_ingested/superseded` = when the system learned/changed it). This is the correct episodic schema for an agent that must answer "what did I know when I did X" — exactly what an RSI-capable coder needs to audit its own past decisions.
2. **Supersede, never delete** (53 superseded vs 1 forgotten in 426 seq). Replayable JSONL events give provenance for free.
3. **Consolidation as an explicit event type** (`sleep`) with its own pipeline, distinct from ingestion and retrieval.
4. **Retrieval as a fixed pipeline** — expand candidates, filter by time and decay, attach freshness advisories, pack under a budget — rather than a single similarity search.
5. The moment/meaning/method/motive simplex is best reused as a *typing* device over memories (what kind of episode is this), orthogonal to time — not as a spatial embedding.

---

## 2. faith / lingshu — the "baby brain" developmental language stages

**What faith actually is:** a Rust Minecraft 1.8.9 PvP bot (`faith 5.0`) — ONNX Runtime CUDA inference of a 78-feature/96-tick transformer at 1.165 ms median / 2.410 ms p95 on the RTX 3060 with CUDA graphs (4.480 ms without, 7.673 ms CPU), a human-motor layer (log-normal 130 ms reaction, 8–12 Hz tremor, Ornstein–Uhlenbeck drift, minimum-jerk flicks), and "Polar" enforcement (Monitor/Smart/Setback). It contains **no language-acquisition code**.

**Where the baby brain lives:** the parent `face/` repo, in C++:
- `src/baby_language.cpp` → `BabyLanguageOrgan` (saves `stage`, `stage_name`). This produced `test_baby_brain.json`: stage 0, 2 turns, 6 words (`maman soleil bebe aime le brille`), one link `maman –aime→ bebe`.
- `src/language_mastery_engine.cpp` → `LanguageMasteryEngine` (saves `level`, `level_name`). This produced `test_language_mastery_brain.json` (203 turns, level 4, ≈780 words, ≈258 links) and `temp_brain.json` (223 turns, level 4).

**Every stage/level found (both ladders are pure functions of vocabulary size):**

| # | BabyLanguageOrgan (`update_developmental_stage`) | vocab | LanguageMasteryEngine (`update_level`) | vocab |
|---|---|---|---|---|
| 0 | `babbling` — "babil (imitation syllabique)" | <10 | `infant_babbling` — same label | <10 |
| 1 | `one_word_holophrase` — "holophrase (mot unique)" | 10–29 | `holophrase` | 10–39 |
| 2 | `two_word_telegraphic` — "télégraphique (paires conceptuelles)" | 30–79 | `telegraphic` | 40–99 |
| 3 | `emergent_grammar` — "grammaire émergente (composition causale)" | ≥80 | `syntactic_causality` — "syntaxe & causalité (composition de phrases)" | 100–249 |
| 4 | — | — | `conceptual_mastery` — "maîtrise conceptuelle & pragmatique (dialogue & raisonnement)" | ≥250 |

**How vocabulary grows.** `tokenize` lowercases and keeps alnum plus `'`/`-` (baby) or alnum plus `-` (mastery; apostrophes dropped, so French `l'eau` → `l`, `eau`). Every token is absorbed on first sight into `vocabulary_[token] = {frequency, co_occurring_words, learned_turn}`; frequency increments on repeat. Bigram transitions (`bigrams_[w1][w2]++`) and, in the mastery engine, trigrams are counted. Nothing is ever forgotten, merged, or weighted by usefulness.

**How semantic links grow.** A three-token window `[subj, rel, obj]` where `rel` must be one of a hard-coded anchor list (`est, c'est, a, fait, aime, is, has, likes` + `produit, contient, chauffe`). Match → `SemanticLink{subj, rel, obj, strength}` with `strength += 1` per repetition; no decay, no synonym merging. `train_curriculum` also *injects* links with strength 2.0 from lesson metadata plus eleven fixed pairs (`conscience est une propriete emergente de l autoreference causale`, …).

**Generation per stage.** Babbling: echo the first new word (`"nw... nw ?"`, or its first 3 letters if long) else a canned babble `"ba... da... X ?"`. Holophrase: `"X ?"` / `"X !"`. Telegraphic: `focal + find_knowledge(focal)`, else `tokens[0] tokens[1]`, else `"X ici"`. Emergent grammar: a matching triple, else a bigram-chain walk capped at 5 words, else `"moi apprendre X avec toi"`. Mastery levels 3–4 are **keyword pattern-matching**: "pas ma question" → fixed apology; "comment vas-tu" → fixed self-report; `synthetise|feistel|affine|somme|e0382|code` → one of five hard-coded Rust snippets attributed to "adam"; everything else falls through to a `FrenchLanguageEngine`.

**Signals.** `surprise = clamp(0.9·novel_ratio + 0.1, 0.05, 0.98)`; `curiosity = 1 − |vocab|/200` (baby) or `/1500` (mastery). A safety watchdog runs first: `SecurityGuard::validate_source_code` plus a black-list (`transmute, system32, override, rm -rf, format, dd if=, drop table…`) → refusal before any learning.

**What the saved brains show.** Articles dominate: `la` 121, `le` 69, `de` 59, `l` 66, `est` 40. The link extractor produced junk triples visible in the file: `papillon a de`, `arbre a des`, `un fait comme`, `c est a`, `ensemble a l`, `s a la`. Real links sit beside them (`chat is_a animal`, `eau boils_at 100_degres`, `borrow_checker proves aliasing_xor_mutabilite`) only because the curriculum injected them.

**What is naive**
- Stage gated on `|vocab|` only — counting words is not competence; the agent reaches "conceptual mastery" by hearing 250 distinct tokens.
- No grounding: words are strings with no referent in perception or action.
- Relation extraction = a 3-token window with ~11 anchors; produces the junk above.
- "Babbling" is a string template, not a learned phoneme/syllable model.
- Levels 3–4 are scripted responses with hard-coded code snippets, not generation from the graph.
- Fabricated metrics: `mean_surprise_reduction = 0.82`, `mean_latency_ms = 1.2` are literals in the source; the 20-item "benchmark" passes on substring match.
- Elision split by the tokenizer; no stop-word handling; linear strength with no decay.

**What to keep**
- **Imitation/babbling first**: echo what was heard before producing anything novel.
- **Stage-gated vocabulary growth** as a curriculum *scaffold* (phonological → lexical → telegraphic → syntactic → mastery lesson buckets), with the gating signal replaced by demonstrated comprehension/production success.
- **Semantic links as typed triples with strength** — the exact shape magi's `Observation` already has; the two projects never met, and they should.
- **Frequency + bigram transition tables** as the cheapest possible syntax signal.
- **Novelty-driven surprise/curiosity** as the attention gate (the runtime magi already computes `surprise` per ingest).
- **Safety check before any learning happens** (the watchdog pattern).
- **JSON save/load of the whole brain** for inspection and replay.

---

## 3. despair / Nyx — pure-Rust inference design and lessons

**Model.** `DiscreteFF` (`Nyx/discrete_policy.py`): `shared_head` = 4 × [Linear → LayerNorm → LeakyReLU] with widths 167→2048, 2048→2048 ×3; `policy` = 4 × [Linear → LayerNorm → LeakyReLU] at 2048 → Linear 2048→90 → Softmax. Parameters ≈ 12.95 M (shared) + 16.80 M (policy) + 0.18 M (out) ≈ **29.9 M ≈ 120 MB fp32** (`gpu_ai.rs` says "29M, ~115 MB").

**Weight loading (safe by construction).** `requv7.rs::load_from_lt_files` opens `SHARED_HEAD.lt` / `POLICY.lt` with a minimal ZIP reader (Stored + Deflate, ZIP64), reads **only** `/data/0..15` and `/data/0..17` as little-endian f32 blobs, never deserialises `data.pkl`, and statically scans any pickle for `urllib.request`, `subprocess.Popen`, `os.system`, `pythonanywhere`, `.exe`, `exec`. Each block is 4 tensors in order: weight, bias, ln_weight, ln_bias.

**Data layout and kernel.** `LinearLnReluBlock{weight: Vec<f32> [out_dim×in_dim] row-major, bias, ln_weight, ln_bias, leaky_slope}`. `compute_rows` is an 8-wide unrolled scalar dot product (`s0..s7` over `chunks_exact(8)`, pairwise reduction, autovectorised to AVX2/FMA), adds bias, and returns an f64 partial sum for the LayerNorm mean. `compute_rows_batch` reads each weight row **once** per 2/3/4-car micro-batch and chunks batches >4 by 4. LayerNorm (eps 1e-5) + ReLU/LeakyReLU applied per sample afterwards. All scratch (`buf_a`, `buf_b` = 2048×4, `flat_obs`, `out_flat`) is preallocated: zero heap allocation per inference.

**Parallelism — `PersistentGemvPool`.** Process-wide `OnceLock` pool shared by RequV7 and Nyx. `num_threads = available_parallelism/2` clamped `[2,6]`, helpers = n−1; rows split by `out_dim.div_ceil(n)`; **chunk 0 runs inline on the caller thread**, helpers park on a `parking_lot` Condvar keyed by a generation counter and signal `done_cv`. Engaged only when `out_dim ≥ 512 && in_dim ≥ 128` (so the 2048→90 head is serial). Stated effect: removes ~420–840 OS thread creations/s during 15–30 Hz inference, multi-car 2v2/3v3 latency "< 10 ms", batching "3–4× faster". `infer_serial` (test-only) proves numerical equivalence of the pool.

**GPU path** (`gpu_ai.rs`, wgpu 30.0.2 Vulkan WGSL, `forbid(unsafe_code)`): weights resident in VRAM, all 8 hidden layers + head in **one command submission**, 167 padded to 168 = 42 × `vec4<f32>` for coalesced loads, batch ≤8; **0.8–1.5 ms per 4-car batch on the RTX 3060** at ~0 % CPU; CPU fallback via `DESPAIR_FORCE_CPU_AI=1`.

**Cadence and timing.** Trained at 120 Hz with `tick_skip = 8` → 66.667 ms (15 Hz); `Fast30Hz` = 4 ticks (Nyx). `REQUV7_TICK_SKIP` rescales with the physics tick rate (16 at 240 Hz). Pipeline (`pipeline.rs`) is a bounded latest-slot (`BoundedLatestSlot`, drop-oldest, explicit drop counters) in a worker thread or an isolated child process; `wait_latest_for_tick` does a bounded micro-sync only when `avg_inference_us ≤ 4500`, removing the 1–2 tick (8–17 ms) action phase lag without ever stalling physics. Aerial smoothing `alpha = 0.56` (~10 ms); one pre-warm inference in the final 80 ms before kickoff.

**Latency lookahead.** `build_requv7_obs_with_lead(…, lead_secs)` clamps lead to `[0, 0.035]`, projects the ball as `p + v·lead + g·½lead²` (gravity only if airborne), clamps to arena bounds and `BALL_MAX_SPEED`, projects every car via `project_car_kinematics`, and subtracts lead from boost-pad cooldowns. Latency is compensated **in the observation**, not by running the net faster.

**Observation — 167 floats** (`build_requv7_obs_with_lead`; Python `obs.py::CoyoteObs`, `time_interval = tick_skip/120`, speeds /2300): 9 ball globals (pos·POS_COEF, vel·VEL_COEF, ang_vel·ANG_VEL_COEF) + 8 previous action + 34 boost pads (1.0 if up, else `1/(1+cd)`) + 29 self + 29 nearest teammate to ball (zero-padded) + 2 × 29 opponents sorted by distance to ball. Orange team inverted to blue frame; despair (left-handed) → RLBot (right-handed) conversion; `BOOST_PAD_X_MIRROR` table.

**Action discretisation — 90 rows** (`make_requv7_lookup_table` = `Nyx/your_act.py::LookupAction`): **24 ground** = throttle{−1,0,1} × steer{−1,0,1} × boost × handbrake, dropping `boost=1 ∧ throttle≠1`; **66 aerial** = pitch × yaw × roll ∈ 3³ × jump × boost, dropping `jump ∧ yaw≠0` and `pitch=roll=jump=0`; handbrake auto-set for wavedashes. Row = `[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]`; `pitch` is negated into `despair-physics`. Decode: `DiscreteArgmax` (default, 1:1 with training) or `ContinuousEqualized` — softmax at T=0.85, conditioned on the winning regime (ground/aerial, jump state), expectation over candidates with `p_j ≥ 0.08·p_best`, dodge deadzone magnitude ≥0.78.

**Parity flag.** Rust loads every block with `leaky_slope: 0.0` (plain ReLU) and documents "Linear+LayerNorm+ReLU"; the reference `DiscreteFF` uses `nn.LeakyReLU()` (default slope 0.01). Unless the exported checkpoint differs, negative pre-activations are zeroed rather than scaled. Verify with `infer_serial` vs Python on identical obs before copying the loader.

**Lessons**
1. Run a policy at its **trained dt**; scale tick-skip to the simulator, never the policy.
2. Compensate latency in the observation (bounded lead) and with a bounded micro-sync, not by re-planning faster.
3. Zero-alloc hot path; persistent pool over `rayon` to avoid thread churn under anti-cheat/OS scrutiny.
4. Batching = reading weights once; chunk to 4.
5. Latest-slot with drop-oldest: never queue stale observations.
6. Never unpickle; raw-f32 tensor blobs + a threat scanner.
7. Keep a serial reference forward in tests.
8. GPU is an optional accelerator with a CPU fallback, not the source of truth.
9. Nyx adds `VantaObs v3.5` (366 floats), `Nyx405Auto`, `Coyote399`, 30 Hz, continuous heads — the obs schema is where most engineering time went.

---

## 4. Cross-project lessons for "What Makes Us Us"

1. **Ground every word.** The baby brain failed because vocabulary was ungrounded strings; faith and despair succeed because every symbol (tick, hitbox, boost pad) denotes state. The new agent's lexicon should be a view over magi-style `Observation` triples whose subject/object are entities in the world model, not token strings.
2. **Adopt bitemporal time from day one** (`valid_from/until`, `tx_ingested/superseded`), supersede-not-delete, replayable JSONL. RSI without this cannot answer "which version of me decided this?".
3. **Gate stages on competence, not counts.** Keep the five-stage ladder as a curriculum, but promote on demonstrated comprehension (does the agent act correctly on the utterance?) and production success (does the listener recover the intent?).
4. **Imitation before composition** (babbling → holophrase → telegraphic → grammar) is the right order for a non-LLM learner; the looped transformer should first be trained to *echo*, then to *point*, then to *combine*.
5. **Reuse despair's inference skeleton** for the looped core: Linear+LayerNorm+ReLU blocks in row-major f32, 8-wide GEMV, persistent pool, latest-slot, serial reference. Budget: ~1 ms per forward for 30 M params on the 3060 via wgpu, so a 3–6 M-param core can loop 4–8 times inside a 15 Hz decision and >30 times inside a 1 s language turn.
6. **Tesseract's pedagogical order** (`plan_tesseract_4d_neural_network_rust.md` §35–36): Rust basics → Cargo → `Vec4` → tesseract (16 vertices/32 edges) → 4D rotations → projection 4D→3D→2D → Macroquad viewer → manual control → 4D physics → environment + target → NN from scratch (12→32→32→4) → forward → loss → backprop → supervised → reward → REINFORCE → continuous action → actor-critic → harder environments → save/log → optimise *last*. Seven checkpoint mini-projects; §34 forbids Bevy, PPO, Transformers, CUDA, big ML libs and 100-layer nets on day one: "your first goal is not performance — it is to be able to explain every important line." The new project's hard CUDA requirement inverts only one item: build the CPU reference first (despair's `infer_serial`) and treat the CUDA kernel as a parity-proven port.
7. **Measure what shaping costs.** faith 3.5 measured human-likeness as hitbox geometry (5.7 % at 1.5 blocks, 17.0 % at max reach) and kept `Profile::machine()` bit-exact for comparison. Any behavioural persona added to the agent must have the same "exact baseline" switch.
8. **Say what is not established.** magi's `EVALUATION.md` and faith's `FAITH35.md` both end with explicit non-claims; the baby brain's hard-coded `0.82` and `1.2` are the anti-pattern. Keep the former discipline.

---

## 5. Reusable assets

| Path | What | Reuse value |
|---|---|---|
| `WindowsBackup/Projects/ai/magi/docs/ARCHITECTURE.md` | 4-share simplex, six-plane rotation, w-then-z projection, symbolic world model, retrieval pipeline | Schema for memory types + projection; time-independent design note |
| `WindowsBackup/Projects/ai/magi/docs/EVALUATION.md` + `evaluation.json` | Reproducible 6-mode ablation protocol with explicit non-claims | Template for the new agent's honesty-first eval |
| `~/.magi/memory/state.json`, `events.jsonl` | Live bitemporal 4D store: 148 nodes, 1 568 events, tri-module consensus, sleep/retrieve hop pipelines | **Direct schema donor** for episodic memory with a time axis |
| `~/.magi/memory/hooks_state.json` | Per-conversation injected-memory ledger | Pattern for "what did the agent see this turn" |
| `face/src/baby_language.cpp` | 4-stage `BabyLanguageOrgan`, echo-babbling, bigram table, JSON save/load | Stage scaffold + imitation-first behaviour |
| `face/src/language_mastery_engine.cpp` | 5-level engine, curriculum buckets, watchdog-first, typed `SemanticLink` | Curriculum structure; safety-before-learning; link schema |
| `face/test_baby_brain.json`, `test_language_mastery_brain.json`, `temp_brain.json` | Saved brains at stage 0 and level 4 | Fixtures for stage-detection and junk-triple tests |
| `rlrust/crates/despair-ai/src/requv7.rs` | Safe ZIP/f32 loader, `LinearLnReluBlock`, 8-wide GEMV, `PersistentGemvPool`, 167-obs builder with latency lead, 90-action table, argmax/continuous decoders, `infer_serial` | **Copy-adapt** for the looped-transformer core (CPU reference + pool) |
| `rlrust/crates/despair-ai/src/gpu_ai.rs` | wgpu/Vulkan WGSL batched inference, 168-padded vec4 loads, single submission, CPU fallback | Template for the CUDA/wgpu fast path and parity harness |
| `rlrust/crates/despair-ai/src/pipeline.rs` | Latest-slot async pipeline, cadence constants, bounded micro-sync, kickoff pre-warm | Decision-loop plumbing |
| `rlrust/crates/despair-ai/src/nyx.rs` | VantaObs 366 / Nyx405 / Coyote399 ports, continuous heads | Obs-schema versioning example |
| `Nyx/discrete_policy.py`, `your_act.py`, `obs.py` | Reference `DiscreteFF`, 90-action `LookupAction`, `CoyoteObs` | Ground truth for Rust parity (incl. the LeakyReLU flag) |
| `face/faith/docs/FAITH35.md`, `src/aim/human.rs` | Human motor with exact `machine` baseline, cost measured as geometry | "Exact baseline switch" discipline for any persona shaping |
| `face/faith/README.md` (Inference path) | ONNX CUDA EP, TF32, static shapes, CUDA graphs, 8 warm-ups, 1.165 ms median on 3060 | Latency budget reference for a single-GPU agent |
| `code/tesseract-ai/plan_tesseract_4d_neural_network_rust.md` §34–36 | Pedagogical order, forbidden-on-day-one list, 7 checkpoint projects | Build-order template; CPU-first-then-CUDA rule |
