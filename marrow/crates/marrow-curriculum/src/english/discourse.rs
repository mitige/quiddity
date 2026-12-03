//! Pillars 4-6: argument critique and summarization, multi-turn clarification, register control.

use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::DialogueExample;
use crate::builders::{pick, single_turn_example, two_turn_example};

pub(crate) fn gen_pillar4_critique(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let id = format!("eng_critique_{idx:05}");
    let kind = idx % 10;
    let (arg, flaw, think, critique) = match kind {
        0 => {
            // Affirming the consequent
            let cases = [
                (
                    "If the memory leak patch was deployed, server RAM usage stays below 4 GiB. Today RAM usage is 3.2 GiB. Therefore, the memory leak patch must have been deployed.",
                    "RAM could stay below 4 GiB simply because traffic was low or the service recently restarted.",
                ),
                (
                    "If a crate is `#![no_std]`, it compiles to `wasm32-unknown-unknown`. This crate compiles to `wasm32-unknown-unknown`, so it must be `#![no_std]`.",
                    "Pure-compute `std` crates also compile to `wasm32-unknown-unknown` without `#![no_std]`.",
                ),
                (
                    "If the catalyst is active, reaction temperature rises past 400 K. The sensor reads 415 K, so the catalyst must be active.",
                    "An external heater fault or blocked coolant loop could also raise temperature to 415 K.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "affirming the consequent",
                "Premises have form `P -> Q` and `Q`, concluding `P`. This is invalid because Q can occur via alternative causes.".to_string(),
                format!("This argument commits the formal fallacy of affirming the consequent (`P -> Q`, `Q`, therefore `P`). Observing the consequent does not uniquely identify the antecedent: {ce} Direct verification of the antecedent itself is required."),
            )
        }
        1 => {
            // Denying the antecedent
            let cases = [
                (
                    "If the build enables LTO, binary size drops under 2 MiB. We disabled LTO, so the binary cannot be under 2 MiB.",
                    "Stripping debug symbols or trimming dependencies can also keep the binary under 2 MiB without LTO.",
                ),
                (
                    "If the sensor uses gold-plated pins, contact resistance stays low. This revision uses tin-plated pins, therefore its contact resistance must be high.",
                    "Other contact designs or fresh tin coatings can still achieve low contact resistance.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "denying the antecedent",
                "Premises have form `P -> Q` and `~P`, concluding `~Q`. Fails because P is only sufficient, not necessary, for Q.".to_string(),
                format!("This argument commits the formal fallacy of denying the antecedent (`P -> Q`, `~P`, therefore `~Q`). Ruling out one sufficient condition does not rule out the outcome: {ce}"),
            )
        }
        2 => {
            // Base-rate neglect across 6 diverse real-world domains & population sizes (exact Bayes PPV!)
            let domains = [
                (
                    "micro-cracked weld",
                    "bridge joints",
                    "ultrasound scan",
                    "inspector",
                ),
                (
                    "rare metabolic marker",
                    "screened patients",
                    "rapid assay",
                    "clinician",
                ),
                (
                    "malicious phishing attachment",
                    "incoming emails",
                    "gateway filter",
                    "analyst",
                ),
                (
                    "cracked rotor blade",
                    "wind turbines",
                    "acoustic monitor",
                    "operator",
                ),
                (
                    "counterfeit voltage regulator",
                    "board lots",
                    "X-ray screening",
                    "auditor",
                ),
                (
                    "invasive beetle colony",
                    "sampled pine trees",
                    "trap survey",
                    "forester",
                ),
            ];
            let (defect, items, test_name, speaker) = *pick(rng, &domains);
            let pop = *pick(rng, &[1_000usize, 2_000, 5_000, 10_000, 20_000]);
            let prev_div = *pick(rng, &[100usize, 200, 500]); // 1%, 0.5%, 0.2%
            let tp = (pop / prev_div).max(1);
            let non_cases = pop - tp;
            let fp_pct = *pick(rng, &[2usize, 4, 5]);
            let fp = (non_cases * fp_pct) / 100;
            let total_pos = tp + fp;
            let ppv_pct = (tp as f64 * 100.0) / (total_pos as f64);
            let spec = 100 - fp_pct;
            let a = format!(
                "A {defect} occurs in {tp} out of every {pop} {items}. A {test_name} catches 100% of true cases with {spec}% specificity ({fp_pct}% false positives). When one item flags positive, the {speaker} concludes there is a {spec}% chance it genuinely has the {defect}."
            );
            let t = format!(
                "Of {pop} {items}: {tp} true positives and {fp} false positives ({fp_pct}% of {non_cases}). Posterior = {tp}/{total_pos} = {ppv_pct:.1}%, not {spec}%."
            );
            let c = format!(
                "This commits base-rate neglect (confusing specificity `P(- | clean)` with positive predictive value `P(case | +)`). Out of {pop} {items}, {tp} genuine cases test positive while {fp_pct}% of the {non_cases} normal {items} generate {fp} false alarms. Among {total_pos} total flags, only {tp}/{total_pos} ({ppv_pct:.1}%) are true cases—far below {spec}%."
            );
            (a, "base-rate neglect", t, c)
        }
        3 => {
            // Survivorship bias
            let cases = [
                (
                    "Every production microservice that has stayed online for five years uses custom hand-rolled RPC framing. Therefore, hand-rolled RPC framing makes services more reliable than standard protocols.",
                    "It ignores all services that adopted hand-rolled RPC framing and were retired, rewritten, or failed early.",
                ),
                (
                    "All ten veteran open-source crates in our survey ship without property tests and have high star counts. Therefore, property tests do not improve crate longevity.",
                    "Selecting only surviving popular crates excludes the many untested crates that failed from silent regressions and disappeared.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "survivorship bias",
                "The sample conditions on survival/success, omitting failed cases with the same trait.".to_string(),
                format!("This argument suffers from survivorship bias. {ce} To estimate whether the trait helps or hurts reliability, you must compare survival rates across BOTH surviving and failed cohorts."),
            )
        }
        4 => {
            // Post hoc ergo propter hoc
            let cases = [
                (
                    "Ten minutes after we changed the dashboard font color, p99 API latency dropped by 40%. Clearly the dashboard color change sped up our backend.",
                    "A scheduled batch job ending or traffic subsiding at the same time is a far more plausible cause.",
                ),
                (
                    "Two days after the observatory repainted its dome, solar flare activity declined. Repainting the dome clearly calmed solar activity.",
                    "Temporal precedence alone does not establish a causal mechanism.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "post hoc ergo propter hoc",
                "Event B followed event A in time, and the speaker infers A caused B without mechanism or control.".to_string(),
                format!("This is a post hoc ergo propter hoc fallacy (inferring causation merely from temporal order). {ce} Valid causal attribution requires a plausible mechanism and controlled comparison."),
            )
        }
        5 => {
            // False dilemma
            let cases = [
                (
                    "Either we disable all compiler warnings to ship faster, or we freeze product releases forever. Since we cannot freeze releases, we must disable all warnings.",
                    "Teams routinely fix warnings incrementally, gate only new modules with `-D warnings`, or automate lints in CI.",
                ),
                (
                    "Either a model memorizes every fact in its weights or it is useless for technical work. Therefore, compact 40M models are useless.",
                    "External local retrieval (`<retrieve>`) separates procedural reasoning in compact weights from verifiable external documentation.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "false dilemma",
                "Two extreme options are presented as jointly exhaustive when realistic middle alternatives exist.".to_string(),
                format!("This argument commits a false dilemma (false dichotomy) by treating two extremes as the only possible choices. {ce}"),
            )
        }
        6 => {
            // Hasty generalization
            let n_obs = rng.gen_range(2..4);
            let a = format!(
                "I benchmarked {n_obs} tiny 10-element arrays and insertion sort beat mergesort on all {n_obs}. Therefore, insertion sort is faster than mergesort on all array sizes."
            );
            (
                a,
                "hasty generalization",
                "Extrapolating from 2-3 small unrepresentative inputs to all input sizes ignores O(n^2) vs O(n log n) scaling.".to_string(),
                format!("This commits hasty generalization from a tiny, non-representative sample ({n_obs} small inputs). Insertion sort's low constant overhead wins at n = 10, but its O(n^2) growth quickly loses to mergesort's O(n log n) as n grows."),
            )
        }
        7 => {
            // Simpson's paradox across 4 varied domains (exact verified subgroup vs aggregate rates!)
            let sp_cases = [
                (
                    "Solver A",
                    "Solver B",
                    "easy tasks",
                    "hard tasks",
                    "On easy tasks, Solver A passes 18/20 (90%) while Solver B passes 80/100 (80%). On hard tasks, Solver A passes 40/100 (40%) while Solver B passes 6/20 (30%). Looking only at the combined total—Solver A 58/120 (48.3%) vs Solver B 86/120 (71.7%)—the report concludes Solver B is strictly stronger.",
                ),
                (
                    "Clinic A",
                    "Clinic B",
                    "mild cases",
                    "severe cases",
                    "For mild cases, Clinic A recovers 18/20 (90%) vs Clinic B 80/100 (80%). For severe cases, Clinic A recovers 40/100 (40%) vs Clinic B 6/20 (30%). Because the pooled total shows Clinic A at 58/120 (48.3%) and Clinic B at 86/120 (71.7%), a commentator claims Clinic B delivers better care.",
                ),
                (
                    "Cache X",
                    "Cache Y",
                    "small payloads",
                    "large payloads",
                    "On small payloads, Cache X hits 18/20 (90%) vs Cache Y 80/100 (80%). On large payloads, Cache X hits 40/100 (40%) vs Cache Y 6/20 (30%). Using the pooled rate (X: 58/120 = 48.3%, Y: 86/120 = 71.7%), the review declares Cache Y superior.",
                ),
                (
                    "Plant North",
                    "Plant South",
                    "standard alloys",
                    "high-temp alloys",
                    "On standard alloys, Plant North passes QC on 18/20 (90%) vs Plant South 80/100 (80%). On high-temp alloys, Plant North passes 40/100 (40%) vs Plant South 6/20 (30%). Citing only the combined totals (58/120 vs 86/120), management concludes Plant South has higher quality.",
                ),
            ];
            let (first_name, second_name, easy_lbl, hard_lbl, a) = *pick(rng, &sp_cases);
            (
                a.to_string(),
                "Simpson's paradox",
                format!(
                    "{first_name} beats {second_name} in both strata (90%>80%, 40%>30%), but pooled average flips due to unequal mix."
                ),
                format!(
                    "This is Simpson's paradox driven by an imbalanced mix (confounding by stratum difficulty). {first_name} outperforms {second_name} on BOTH {easy_lbl} (90% vs 80%) and {hard_lbl} (40% vs 30%), yet trails in the unweighted aggregate (48.3% vs 71.7%) solely because 83% of {first_name}'s workload fell in the harder stratum versus 17% for {second_name}. Compare stratified rates rather than imbalanced totals."
                ),
            )
        }
        8 => {
            // Equivocation
            let cases = [
                (
                    "Any function with O(1) lookup is fast. This lookup performs 50 million cryptographic rounds in constant time independent of n, so it is O(1). Therefore, it is fast for real-time audio.",
                    "\"Fast\" shifts from asymptotic independence of n (O(1)) to low wall-clock latency, ignoring a huge constant factor.",
                ),
                (
                    "Safe Rust prevents all undefined behavior, and \"safe\" means impossible to fail in production. Therefore, a safe Rust service can never crash or deadlock.",
                    "\"Safe\" shifts from Rust's memory-safety guarantee (no UB) to total operational infallibility; safe Rust can still panic, OOM, or deadlock.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "equivocation",
                "A key technical term is used with two incompatible meanings across premises."
                    .to_string(),
                format!(
                    "This argument commits the fallacy of equivocation by sliding between two distinct meanings of the same word. {ce}"
                ),
            )
        }
        _ => {
            // Circular reasoning
            let cases = [
                (
                    "Our proprietary compression score proves the model is accurate, because we know the model is accurate and therefore the compression score must be trustworthy.",
                    "The reliability of the score is justified by assuming the very model accuracy it is supposed to prove.",
                ),
                (
                    "This scheduling policy is optimal because no better policy exists, and we know no better policy exists since this one is optimal.",
                    "The premise merely restates the conclusion in different words without independent proof or benchmark evidence.",
                ),
            ];
            let (a, ce) = *pick(rng, &cases);
            (
                a.to_string(),
                "circular reasoning (begging the question)",
                "The conclusion is assumed inside its own justification without independent evidence.".to_string(),
                format!("This is circular reasoning (petitio principii / begging the question). {ce} An independent criterion or empirical proof is required."),
            )
        }
    };

    let critique_wrappers = [
        format!(
            "Critique the following argument. Identify the specific logical or statistical flaw and explain why the conclusion does not follow:\n\n\"{arg}\""
        ),
        format!("What is logically or statistically wrong with this reasoning?\n\n{arg}"),
        format!("A colleague made the argument below. Pinpoint the fallacy cleanly:\n\n\"{arg}\""),
        format!(
            "Does the conclusion below actually follow from the premises? Explain the exact error:\n\n{arg}"
        ),
        format!("Evaluate this claim critically and name the reasoning flaw:\n\n\"{arg}\""),
        format!("Spot the logical/statistical mistake in the short passage below:\n\n{arg}"),
        format!("Why is the following inference invalid?\n\n\"{arg}\""),
        format!("Inspect this argument for hidden bias or formal fallacy:\n\n{arg}"),
        format!(
            "Review the reasoning below and explain why its conclusion is unsupported:\n\n\"{arg}\""
        ),
        format!("Identify the error in inference here:\n\n{arg}"),
        format!(
            "Can we trust the conclusion below? Name the flaw and explain briefly:\n\n\"{arg}\""
        ),
        format!("Break down what goes wrong in the following argument:\n\n{arg}"),
    ];
    let prompt = pick(rng, &critique_wrappers).clone();
    let answer = format!("<think>{think} Flaw: {flaw}.</think>{critique}");
    single_turn_example(
        id,
        "english_critique",
        prompt,
        answer,
        false,
        false,
        false,
        None,
    )
}

// --- Pillar 4B: Structured Technical Summarization (Explicit Word-Budget <= 38 words) ---

pub(crate) fn gen_pillar4_summary(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let id = format!("eng_summary_{idx:05}");
    let projects = [
        (
            "BF16 FlashAttention-2",
            "peak VRAM",
            "VRAM dropped 10.4 to 5.8 GiB",
            "throughput rose 1.9x",
            "head dim Dh != 64 needs fallback",
        ),
        (
            "EpisodicStore BM25 indexing",
            "p99 latency",
            "latency fell 14.2 to 0.38 ms",
            "scores matched within 1e-5",
            "postings add ~18 MiB RAM",
        ),
        (
            "Wasm precompilation caching",
            "verification time",
            "36-case checks fell 610 to 42 ms",
            "fuel bounds stayed identical",
            "modules >4 MiB evict past 64 entries",
        ),
        (
            "adaptive KL-exit pondering",
            "inference passes",
            "simple passes fell 8 to 3.4",
            "hard accuracy stayed within 0.4 pts",
            "recalibrate thresholds after weight shifts",
        ),
        (
            "PEFT LoRA checkpoints",
            "checkpoint size",
            "disk footprint shrank 940 to 22 MiB",
            "signature reloads passed",
            "merging adapters requires offline BF16 export",
        ),
        (
            "fused RMSNorm kernels",
            "step latency",
            "step time dropped 48 to 39 ms",
            "outputs stayed bit-exact",
            "hidden size must divide by 64",
        ),
        (
            "deterministic arena pooling",
            "allocator overhead",
            "overhead fell 9.4 to 1.2 ms",
            "memory leaks stayed zero",
            "arenas release RAM only on reset",
        ),
        (
            "streaming CRC32C checks",
            "verification throughput",
            "throughput reached 4.2 GiB/s",
            "zero blocks corrupted",
            "SIMD path currently supports x86_64 only",
        ),
        (
            "batched Ed25519 verification",
            "audit throughput",
            "checks sped up 3.1x",
            "tamper tests stayed 100% strict",
            "failed batches fall back to per-item checks",
        ),
        (
            "zero-copy JSONL scanning",
            "parse allocations",
            "heap bytes fell 85%",
            "ingest rose to 1.8 GiB/s",
            "escaped strings still allocate temporary buffers",
        ),
        (
            "ring-buffer backpressure",
            "tail drop rate",
            "dropped frames fell 6.2% to 0.1%",
            "RAM stayed capped at 64 MiB",
            "bursts above 20k fps stall producers",
        ),
        (
            "acoustic telemetry compression",
            "link bandwidth",
            "payload size shrank 62%",
            "SNR stayed within 0.02 dB",
            "encode latency adds 1.4 ms per frame",
        ),
    ];
    let (proj, metric, delta1, delta2, caveat) = *pick(rng, &projects);
    let runs = rng.gen_range(5..15);
    let paragraph = format!(
        "Over {runs} independent evaluation runs on a single desktop node, we audited {proj}. \
        Prior to the change, engineers observed frequent resource bottlenecks that slowed iteration cycles. \
        After deployment, {metric} improved: {delta1}, and {delta2} across the canonical benchmark suite. \
        Deterministic replay checks confirmed zero numerical regressions or sandbox boundary violations. \
        However, one operational limitation remains: {caveat}. \
        Before expanding deployment, the team will document this boundary explicitly in the runtime manifest."
    );

    let bullet_style = idx % 2 == 1;
    let prompt = if bullet_style {
        let wrappers = [
            format!(
                "Summarize the technical report below in under 45 words using three concise bullets labeled Finding, Evidence, and Caveat. Do not add facts outside the text:\n\n{paragraph}"
            ),
            format!(
                "Distill this engineering note into three crisp bullets (Finding, Evidence, Caveat) in under 45 words using only stated facts:\n\n{paragraph}"
            ),
            format!(
                "Extract Finding, quantitative Evidence, and main Caveat from the report below in under 45 words:\n\n{paragraph}"
            ),
            format!(
                "Read the report and produce a 3-bullet digest (Finding / Evidence / Caveat) under 45 words without extrapolating:\n\n{paragraph}"
            ),
            format!(
                "Condense this benchmark report in under 45 words into three labeled bullets—Finding, Evidence, and Caveat:\n\n{paragraph}"
            ),
            format!(
                "Give a structured 3-point summary (Finding, Evidence, Caveat) in under 45 words strictly grounded in this text:\n\n{paragraph}"
            ),
        ];
        pick(rng, &wrappers).clone()
    } else {
        let wrappers = [
            format!(
                "Summarize the technical report below in two concise sentences (under 45 words): Sentence 1 states the core result and metrics; Sentence 2 states the main caveat.\n\n{paragraph}"
            ),
            format!(
                "Write a tight two-sentence summary in under 45 words—first the key result and numbers, second the main caveat:\n\n{paragraph}"
            ),
            format!(
                "Compress the text below into two concise sentences under 45 words: headline finding with metrics, followed by the stated limit.\n\n{paragraph}"
            ),
            format!(
                "In two concise sentences (under 45 words), capture (1) what improved and by how much, and (2) what caveat remains:\n\n{paragraph}"
            ),
            format!(
                "Provide a 2-sentence technical abstract in under 45 words covering measured gains and the remaining caveat:\n\n{paragraph}"
            ),
            format!(
                "Boil this note down to two concise sentences in under 45 words (result + metrics, then key limitation):\n\n{paragraph}"
            ),
        ];
        pick(rng, &wrappers).clone()
    };
    let answer = if bullet_style {
        format!(
            "<think>Keep under 40 words; copy exact {runs} runs, metrics, and caveat.</think>- **Finding**: {proj} improved {metric} with zero regressions.\n- **Evidence**: Over {runs} runs, {delta1} and {delta2}.\n- **Caveat**: {caveat}."
        )
    } else {
        format!(
            "<think>Two concise sentences under 40 words; copy exact {runs} runs, metrics, and caveat.</think>Across {runs} runs, {proj} improved {metric}: {delta1} and {delta2} with zero regressions. Main caveat: {caveat}."
        )
    };
    single_turn_example(
        id,
        "english_summary",
        prompt,
        answer,
        false,
        false,
        false,
        None,
    )
}

// --- Pillar 5: Pragmatics & 2-Turn Clarification ---

pub(crate) struct PragmaticScenario {
    u1: &'static str,
    ambig_thought: &'static str,
    clarify_q: &'static str,
    u2_a: &'static str,
    a2_a: &'static str,
    u2_b: &'static str,
    a2_b: &'static str,
}

pub(crate) const PRAGMATIC_SCENARIOS: &[PragmaticScenario] = &[
    PragmaticScenario {
        u1: "Write the policy for returning the top-performing worker ID from a list of `(id, score)` records.",
        ambig_thought: "Two critical edge cases are unspecified: tie-breaking when multiple workers share the maximum score, and behavior on an empty list.",
        clarify_q: "When two workers tie for the highest score, should we pick the smallest worker ID or the earliest entry in the list, and what should be returned if the list is empty?",
        u2_a: "Pick the smallest worker ID on ties, and return `None` on an empty list.",
        a2_a: "<think>Apply confirmed constraints: Option<u32>, max score with tie-break on smallest id.</think>Return `Option<u32>`: yield `None` when empty; otherwise scan once keeping the record with greater `score`, or equal `score` and strictly smaller `id`. Complexity is O(n) time and O(1) space.",
        u2_b: "Keep the first entry encountered on ties, and return `-1` if the list is empty.",
        a2_b: "<think>Apply confirmed constraints: i32 sentinel -1 when empty, strict `>` update to preserve earliest entry on ties.</think>Return `i32`: return `-1` for an empty slice; initialize with the first element and update only when `score > best_score` (strictly greater) so the earliest entry wins ties.",
    },
    PragmaticScenario {
        u1: "Specify how our `#![no_std]` sensor integrator should handle `a + b` when the sum exceeds `i32::MAX`.",
        ambig_thought: "Overflow policy in `#![no_std]` is unspecified: saturating clamp, two's-complement wrapping, or returning `Option<i32>` (`None` on overflow).",
        clarify_q: "Should integer overflow clamp via `saturating_add`, wrap modulo 2^32 via `wrapping_add`, or signal an error via `checked_add` (`Option<i32>`)?",
        u2_a: "Clamp cleanly at `i32::MAX` / `i32::MIN` so downstream actuators never flip sign.",
        a2_a: "<think>Confirmed saturating arithmetic prevents wraparound sign flips.</think>Use `a.saturating_add(b)`. It is panic-free in both debug and release builds, preserves monotonicity at the rails (`i32::MIN..=i32::MAX`), and runs in O(1) without branching traps.",
        u2_b: "Signal an error so the caller discards the corrupted frame.",
        a2_b: "<think>Confirmed fail-closed error propagation via checked_add.</think>Return `Option<i32>` using `a.checked_add(b)`, which returns `None` on overflow so the caller can drop the invalid sensor frame cleanly.",
    },
    PragmaticScenario {
        u1: "Filter all telemetry packets whose timestamp falls between 100 and 200.",
        ambig_thought: "Interval boundary inclusivity is ambiguous: closed `[100, 200]`, half-open `[100, 200)`, or strictly open `(100, 200)`.",
        clarify_q: "Are the bounds 100 and 200 inclusive (`100..=200`), half-open (`100..200`), or strictly exclusive (`100 < t && t < 200`)?",
        u2_a: "Use half-open `[100, 200)` so adjacent 100-ms buckets partition cleanly without double counting.",
        a2_a: "<think>Half-open [100, 200) keeps adjacent windows disjoint.</think>Filter with `(100..200).contains(&ts)` (i.e. `ts >= 100 && ts < 200`). Adjacent windows `[0, 100)`, `[100, 200)`, `[200, 300)` then cover every timestamp exactly once.",
        u2_b: "Include both endpoints `[100, 200]`.",
        a2_b: "<think>Closed interval [100, 200] includes both 100 and 200.</think>Filter with `(100..=200).contains(&ts)` (i.e. `ts >= 100 && ts <= 200`), retaining packets stamped at both 100 and 200.",
    },
    PragmaticScenario {
        u1: "Compute the average storage footprint per checkpoint for our cluster capacity report.",
        ambig_thought: "Both the statistic (arithmetic mean vs median) and the unit base (decimal MB = 10^6 vs binary MiB = 2^20) are unspecified.",
        clarify_q: "Should the report use arithmetic mean or median, and should sizes be reported in binary MiB (1,048,576 bytes) or decimal MB (1,000,000 bytes)?",
        u2_a: "Report arithmetic mean in binary MiB so total disk budget equals `count * mean`.",
        a2_a: "<think>Mean in MiB preserves exact additivity for capacity planning.</think>Sum raw byte sizes across all checkpoints, divide by `count * 1_048_576.0`, and label the column explicitly as `Mean Size (MiB)` so multiplying by checkpoint count matches exact binary disk consumption.",
        u2_b: "Report median in decimal MB to avoid outlier skew for executive slides.",
        a2_b: "<think>Median in decimal MB resists outliers.</think>Sort checkpoint byte counts, take the middle value (or average of the two middle values for even `n`), divide by `1_000_000.0`, and label it `Median Size (MB, base-10)`.",
    },
    PragmaticScenario {
        u1: "Design an in-memory ring queue that uses zero heap allocations AND grows dynamically to arbitrary unbounded length.",
        ambig_thought: "Those two constraints directly contradict each other: zero heap allocation implies fixed compile-time capacity, while unbounded growth requires heap allocation (`alloc::VecDeque`).",
        clarify_q: "Zero heap allocation and unbounded dynamic growth conflict: should we enforce a fixed compile-time capacity (e.g., `[T; N]` with overwrite or reject-on-full), or allow heap growth via `alloc::collections::VecDeque<T>`?",
        u2_a: "Keep zero heap allocation with fixed capacity 1024 and reject new pushes when full.",
        a2_a: "<think>Confirmed fixed-capacity bounded ring buffer in #![no_std].</think>Use a stack/static `[T; 1024]` array with `head`, `len`, and `try_push(&mut self, v: T) -> Result<(), T>` returning `Err(v)` when `len == 1024`. All operations are O(1) with zero heap allocations.",
        u2_b: "Allow heap allocation with a configurable soft cap.",
        a2_b: "<think>Confirmed VecDeque with explicit cap check.</think>Wrap `alloc::collections::VecDeque<T>` with `VecDeque::with_capacity(initial)` and check `self.buf.len() < self.max_cap` on push so memory stays bounded while scaling cleanly up to the configured cap.",
    },
    PragmaticScenario {
        u1: "Sort the list of module filenames `[\"mod_10\", \"mod_2\", \"mod_1\"]` for our deterministic manifest.",
        ambig_thought: "Ordering rule is ambiguous between standard lexicographical ASCII order (`mod_1`, `mod_10`, `mod_2`) and natural numeric-suffix order (`mod_1`, `mod_2`, `mod_10`).",
        clarify_q: "Do you want standard lexicographical (ASCII byte) sorting (`mod_1, mod_10, mod_2`) or natural numeric-suffix sorting (`mod_1, mod_2, mod_10`)?",
        u2_a: "Standard ASCII lexicographical order so it matches `BTreeMap<String, _>` keys directly.",
        a2_a: "<think>Confirmed standard byte-lexicographical order.</think>Use `names.sort()`, yielding `[\"mod_1\", \"mod_10\", \"mod_2\"]`, which matches Rust's `Ord` on `String` and `BTreeMap` iteration order bit-for-bit.",
        u2_b: "Natural numeric order on the trailing integer suffix.",
        a2_b: "<think>Confirmed natural ordering on (prefix, parsed u64 suffix).</think>Sort by key `(prefix, suffix_num)` parsed after the last `'_'`, yielding `[\"mod_1\", \"mod_2\", \"mod_10\"]` with lexicographical tie-breaking on equal prefixes.",
    },
    PragmaticScenario {
        u1: "Round the computed batch quota `total_items / num_workers` to an integer.",
        ambig_thought: "Integer division rounding mode is unspecified: floor (truncate), ceiling, or round-to-nearest-even.",
        clarify_q: "Should fractional quotas round down (floor), round up (ceiling via `div_ceil`), or round to the nearest integer?",
        u2_a: "Round up with `div_ceil` so every item is guaranteed a slot.",
        a2_a: "<think>Confirmed ceiling division for non-zero workers.</think>Check `num_workers > 0` first, then compute `total_items.div_ceil(num_workers)`. That guarantees `quota * num_workers >= total_items` with zero overflow risk.",
        u2_b: "Round down (floor) and distribute the remainder one-by-one to the first `r` workers.",
        a2_b: "<think>Confirmed balanced floor + remainder distribution.</think>Give worker `i` `base + usize::from(i < rem)` where `base = total_items / num_workers` and `rem = total_items % num_workers`, ensuring exact sum conservation and max imbalance <= 1.",
    },
    PragmaticScenario {
        u1: "Deduplicate incoming tag strings before indexing them in our local search engine.",
        ambig_thought: "Case sensitivity and whitespace normalization rules are unspecified (`\"Rust\"` vs `\"rust\"`, `\" rust \"`).",
        clarify_q: "Should deduplication be case-sensitive on raw strings, or should tags be trimmed and ASCII-lowercased first?",
        u2_a: "Trim whitespace and ASCII-lowercase first, preserving sorted deterministic order.",
        a2_a: "<think>Normalize with trim + to_ascii_lowercase, then collect into BTreeSet.</think>Map each tag via `t.trim().to_ascii_lowercase()`, discard empty strings, and insert into a `BTreeSet<String>` (or `Vec` + `sort_unstable` + `dedup`) for canonical, deterministic deduplication.",
        u2_b: "Keep exact case sensitivity and only strip surrounding whitespace.",
        a2_b: "<think>Preserve exact case after trimming.</think>Map via `t.trim()`, skip empty entries, and deduplicate with exact string equality so `\"Rust\"` and `\"rust\"` remain distinct keys.",
    },
    PragmaticScenario {
        u1: "The parser updated the index before the verifier rejected it. Which component should roll back?",
        ambig_thought: "The pronoun \"it\" is ambiguous—it could refer to the updated index, the incoming record, or the parser transaction.",
        clarify_q: "Do you want to roll back the index mutation to its pre-update snapshot, or keep the index and only mark the rejected record as quarantined?",
        u2_a: "Roll back the entire index mutation atomically so rejected data never becomes queryable.",
        a2_a: "<think>Confirmed atomic rollback of index state.</think>Stage index updates into a transaction buffer (or snapshot prior postings) and commit only after the verifier returns `Ok`; on rejection, discard the staged buffer so readers never observe unverified state.",
        u2_b: "Keep an append-only audit trail and mark the entry quarantined rather than deleting it.",
        a2_b: "<think>Confirmed supersede/quarantine without deletion.</think>Append a quarantine status record referencing the entry ID and exclude quarantined IDs from active queries while preserving the full immutable audit log.",
    },
    PragmaticScenario {
        u1: "Parse a stream of newline-delimited JSONL metrics where one line may be truncated after a power loss.",
        ambig_thought: "Error handling policy for malformed trailing lines is unspecified: fail-fast on any bad line or skip/truncate the corrupted tail with a warning.",
        clarify_q: "Should the loader fail fast on any malformed JSONL line, or skip a corrupted final line while logging its line number?",
        u2_a: "Fail fast with an error on any malformed line so silent data loss is impossible.",
        a2_a: "<think>Confirmed strict fail-fast validation.</think>Return `Err` immediately with line number context whenever `serde_json::from_str` fails on any non-empty line, refusing partial ingestion.",
        u2_b: "Recover cleanly only if corruption is on the very last line; fail on mid-file corruption.",
        a2_b: "<think>Confirmed tail-only crash recovery while rejecting mid-file corruption.</think>Buffer line parsing so an error on any non-final line returns `Err`, whereas a truncated final EOF line is skipped and reported in a recovery count.",
    },
    PragmaticScenario {
        u1: "Convert the temperature alert threshold of 85 into our firmware config.",
        ambig_thought: "Temperature unit is unspecified (85 °C vs 85 °F vs 85 K), which changes hardware shutoff behavior drastically.",
        clarify_q: "Is 85 in degrees Celsius, Fahrenheit, or Kelvin, and what unit does the firmware config expect?",
        u2_a: "85 degrees Celsius, and the firmware expects millidegrees Celsius (`i32`).",
        a2_a: "<think>Convert 85 C -> 85_000 millidegrees C.</think>Set the firmware threshold to `85_000` (85 °C in millidegrees Celsius, stored as `i32`).",
        u2_b: "85 degrees Fahrenheit, and the firmware expects integer degrees Celsius (rounded down).",
        a2_b: "<think>Convert 85 F to C: (85 - 32) * 5 / 9 = 53 * 5 / 9 = 265 / 9 = 29.44 -> floor 29 C.</think>85 °F equals `(85 - 32) * 5 / 9 = 29.44 °C`, so set the integer Celsius threshold to `29` °C.",
    },
    PragmaticScenario {
        u1: "Write a short note explaining our new Wasm sandbox verification gate.",
        ambig_thought: "Target audience and desired length/format are unspecified (e.g., one-paragraph changelog for Rust engineers vs formal security audit summary).",
        clarify_q: "Who is the intended audience (Rust engineers or security auditors), and how concise should the note be?",
        u2_a: "Rust engineers; keep it to two crisp technical sentences.",
        a2_a: "<think>Target: concise 2-sentence engineering note.</think>Every candidate `wasm32-unknown-unknown` module is precompiled once through `WasmSandbox::compile_module` with zero host imports permitted and bounded fuel/epoch limits. Both Cranelift and zero-JIT Pulley interpreter modes enforce identical deterministic execution before any artifact is promoted.",
        u2_b: "Security auditors; provide a formal 3-point control summary.",
        a2_b: "<think>Target: formal 3-point security control summary.</think>1. **Import Isolation**: Candidate Wasm modules declaring any external import are rejected prior to instantiation.\n2. **Resource Bounding**: Every invocation executes under strict deterministic fuel, epoch, and linear-memory ceilings.\n3. **Execution Mode Control**: Verification supports zero-JIT Pulley interpretation to eliminate native code-generation attack surface.",
    },
    PragmaticScenario {
        u1: "Format event timestamps for our distributed audit log.",
        ambig_thought: "Timezone (UTC vs local) and representation (RFC 3339 text vs integer Unix epoch milliseconds) are unspecified.",
        clarify_q: "Should audit timestamps be stored as UTC RFC 3339 strings or integer Unix epoch milliseconds?",
        u2_a: "Integer Unix epoch milliseconds in UTC (`u64`).",
        a2_a: "<think>Confirmed UTC Unix epoch milliseconds as u64.</think>Emit each timestamp as a `u64` count of milliseconds since `1970-01-01T00:00:00Z` so records sort monotonically with zero timezone drift.",
        u2_b: "UTC RFC 3339 strings with second precision (`2026-12-02T10:00:00Z`).",
        a2_b: "<think>Confirmed UTC RFC 3339 strings with second precision.</think>Format timestamps in strict UTC RFC 3339 (`YYYY-MM-DDTHH:MM:SSZ`), preserving human readability and ISO-8601 lexicographical sorting.",
    },
    PragmaticScenario {
        u1: "Define the eviction rule when our 64-entry precompiled module cache reaches capacity.",
        ambig_thought: "Eviction strategy is unspecified: LRU, FIFO, LFU, or rejecting new insertions once full.",
        clarify_q: "When the 64-entry cache is full, should it evict the least-recently-used (LRU) entry, the oldest inserted (FIFO) entry, or reject new inserts?",
        u2_a: "Evict the least-recently-used (LRU) entry and refresh recency on every hit.",
        a2_a: "<think>Confirmed 64-entry LRU eviction refreshing on hits.</think>Track access recency in an LRU order: promote entries on hit, and evict the tail entry before inserting a 65th distinct module.",
        u2_b: "Evict FIFO without touching order on reads to minimize write contention.",
        a2_b: "<think>Confirmed 64-entry FIFO eviction for low read-path contention.</think>Maintain a 64-slot ring queue of inserted keys; on a miss at capacity, evict the oldest inserted key and append the new entry without mutating order on hits.",
    },
    PragmaticScenario {
        u1: "Compute the p95 request latency from our benchmark sample array.",
        ambig_thought: "Percentile estimator is unspecified: nearest-rank index vs linear interpolation between adjacent order statistics, plus empty-input behavior.",
        clarify_q: "Should p95 use nearest-rank indexing (`ceil(0.95 * n) - 1`) or linear interpolation, and what should be returned if the sample array is empty?",
        u2_a: "Nearest-rank indexing and `None` on empty input.",
        a2_a: "<think>Confirmed nearest-rank p95 returning Option<f64>.</think>Return `None` if empty; otherwise sort ascending and return `Some(sorted[(95 * n).div_ceil(100).saturating_sub(1)])`.",
        u2_b: "Linear interpolation on `(n - 1) * 0.95` and `None` on empty input.",
        a2_b: "<think>Confirmed linear interpolation on 0.95 * (n - 1).</think>Return `None` if empty; otherwise sort ascending, compute `pos = 0.95 * (n - 1) as f64`, and linearly interpolate between `sorted[floor(pos)]` and `sorted[ceil(pos)]`.",
    },
    PragmaticScenario {
        u1: "Configure automatic log rotation for the telemetry daemon.",
        ambig_thought: "Rotation trigger (file size vs elapsed time), retention count, and compression policy are unspecified.",
        clarify_q: "Should logs rotate by file size (e.g., 50 MiB) or daily schedule, and how many archived files should be retained?",
        u2_a: "Rotate at 50 MiB per file and retain the last 5 archives uncompressed.",
        a2_a: "<think>Confirmed 50 MiB size trigger keeping 5 uncompressed archives.</think>Rotate whenever the active log reaches 50 MiB, rename sequentially (`.1` through `.5`), and delete any file older than `.5` without compression.",
        u2_b: "Rotate daily at 00:00 UTC and retain 14 gzip-compressed archives.",
        a2_b: "<think>Confirmed daily UTC rotation with 14 gzipped archives.</think>Roll the log at `00:00 UTC` into a dated `.log.gz` file and prune archives older than 14 days.",
    },
    PragmaticScenario {
        u1: "Add retry backoff to our local compiler worker when a transient I/O error occurs.",
        ambig_thought: "Maximum retry count, initial delay, backoff multiplier/cap, and jitter policy are unspecified.",
        clarify_q: "How many retries should be attempted at most, and what initial delay, cap, and jitter policy should govern backoff?",
        u2_a: "Up to 3 retries starting at 100 ms, doubling each attempt with full jitter capped at 1 s.",
        a2_a: "<think>Confirmed 3 retries, 100 ms base, 2x exponential backoff, 1 s cap, full jitter.</think>Retry transient I/O errors up to 3 times using delay `rng(0..=min(1000, 100 * 2^attempt))` ms, then surface the error if the 4th attempt fails.",
        u2_b: "Up to 2 retries with a fixed 250 ms delay and no jitter.",
        a2_b: "<think>Confirmed 2 retries with constant 250 ms delay.</think>Retry up to 2 times sleeping a fixed 250 ms between attempts, returning the underlying I/O error immediately after the second retry fails.",
    },
    PragmaticScenario {
        u1: "Export the verification metrics table to CSV for external auditors.",
        ambig_thought: "Delimiter, header row inclusion, and quoting/escaping rules for commas or quotes inside string fields are unspecified.",
        clarify_q: "Should the CSV include a header row and follow RFC 4180 double-quote escaping for fields containing commas or quotes?",
        u2_a: "Yes: include a header row and apply strict RFC 4180 quoting (`\"\"` for embedded quotes).",
        a2_a: "<think>Confirmed header row plus RFC 4180 CSV escaping.</think>Emit a comma-delimited header line first, wrap any field containing `,`, `\"`, or newlines in double quotes, and escape internal double quotes as `\"\"`.",
        u2_b: "No header row; use tab-separated values (TSV) and strip embedded tabs/newlines.",
        a2_b: "<think>Confirmed headerless TSV sanitizing embedded tabs and newlines.</think>Write headerless `\\t`-delimited rows after replacing any embedded `\\t`, `\\r`, or `\\n` characters in string fields with single spaces.",
    },
];

pub(crate) fn gen_pillar5_pragmatics(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let sc = &PRAGMATIC_SCENARIOS[idx % PRAGMATIC_SCENARIOS.len()];
    let choose_a = (idx / PRAGMATIC_SCENARIOS.len() + rng.gen_range(0..2)) % 2 == 0;
    let id = format!("eng_pragmatics_{idx:05}");
    let u1_wrappers = [
        sc.u1.to_string(),
        format!("Quick engineering ask: {}", sc.u1),
        format!("Could you help me nail down this spec? {}", sc.u1),
        format!("Please advise on the following task:\n{}", sc.u1),
        format!(
            "We're drafting a requirement—handle this cleanly: {}",
            sc.u1
        ),
        format!(
            "Before we implement, what's the right behavior here? {}",
            sc.u1
        ),
        format!("Task:\n{}", sc.u1),
        format!("I need a clear rule for this: {}", sc.u1),
        format!("How should our system implement the following?\n{}", sc.u1),
        format!("Spec note: {}", sc.u1),
        format!("Can you specify this cleanly for our codebase? {}", sc.u1),
        format!("Requirement under review: {}", sc.u1),
    ];
    let u1 = pick(rng, &u1_wrappers).clone();
    let clarify_q = sc.clarify_q.trim();
    let clarify_with_qmark = if clarify_q.ends_with('?') {
        clarify_q.to_string()
    } else {
        format!("{clarify_q}?")
    };
    let asst1 = format!("<think>{}</think>{}", sc.ambig_thought, clarify_with_qmark);
    let (u2, a2) = if choose_a {
        (sc.u2_a, sc.a2_a)
    } else {
        (sc.u2_b, sc.a2_b)
    };
    two_turn_example(
        id,
        "english_pragmatics",
        u1,
        asst1,
        u2,
        a2,
        false,
        false,
        false,
        None,
    )
}

// --- Pillar 6: Register Control (24 Concepts x 3 Distinct Registers) ---

pub(crate) struct RegisterConcept {
    name: &'static str,
    concise_technical: &'static str,
    didactic_beginner: &'static str,
    audit_scope: &'static str,
    audit_mechanism: &'static str,
    audit_risk: &'static str,
    audit_verify: &'static str,
}

pub(crate) const REGISTER_CONCEPTS: &[RegisterConcept] = &[
    RegisterConcept {
        name: "Rust's aliasing-XOR-mutability rule",
        concise_technical: "At any program point, a value may have either arbitrarily many shared immutable references (`&T`) or at most one exclusive mutable reference (`&mut T`), enforced statically by the borrow checker. This prevents data races, iterator invalidation, and aliasing-induced use-after-free at zero runtime cost.",
        didactic_beginner: "Think of a shared whiteboard in a workshop: either any number of people can read it at the same time while nobody writes, OR one person holds the marker to edit it while everyone else waits. That simple rule stops someone from reading a half-erased number—and Rust checks it before your program even runs.",
        audit_scope: "Compile-time memory safety and aliasing control across safe Rust modules.",
        audit_mechanism: "Static lifetime and borrow analysis rejects overlapping `&T` and `&mut T` or duplicate `&mut T` borrows to the same memory location.",
        audit_risk: "Bypassing aliasing invariants via unsound `unsafe` raw-pointer casts causes immediate undefined behavior.",
        audit_verify: "Enforce `#![forbid(unsafe_code)]` on candidate crates and verify zero `E0499`/`E0502` violations via `rustc`.",
    },
    RegisterConcept {
        name: "Bloom filters",
        concise_technical: "A Bloom filter is a compact bit array of length `m` paired with `k` independent hash functions supporting `O(k)` insertion and membership tests. It guarantees zero false negatives (absent bits prove non-membership) while permitting a tunable false-positive probability that grows with occupancy.",
        didactic_beginner: "Imagine a coat-check clerk who stamps `k` spots on a wall chart whenever a coat arrives. If any of your coat's spots is unstamped, your coat is definitely not there. If all spots are stamped, it is probably there—though other coats might have happened to stamp those same spots.",
        audit_scope: "Probabilistic set-membership pre-filtering in memory-constrained storage indices.",
        audit_mechanism: "Keys hash to `k` bit indices set to `1`; queries return positive only when all `k` bits read `1`.",
        audit_risk: "Overfilling beyond design cardinality spikes false-positive rates and degrades downstream lookup latency; standard filters do not support safe deletion.",
        audit_verify: "Assert zero false negatives on all inserted keys and measure empirical false-positive rate against `(1 - e^(-kn/m))^k`.",
    },
    RegisterConcept {
        name: "exponential backoff with jitter",
        concise_technical: "Exponential backoff multiplies retry intervals by a constant factor (typically 2x) up to a ceiling after each failure, while random jitter desynchronizes retry timestamps across concurrent clients. Together they prevent thundering-herd congestion collapse during service recovery.",
        didactic_beginner: "If a hallway gets jammed and everyone tries pushing through again after the exact same 2 seconds, they just collide again. Waiting longer each retry—1 second, 2 seconds, 4 seconds—plus a random extra moment spreads everyone out so the crowd clears smoothly.",
        audit_scope: "Client retry scheduling under transient overload or network partition.",
        audit_mechanism: "Delay follows `min(cap, base * 2^attempt)` modulated by uniform random jitter.",
        audit_risk: "Omitting jitter causes synchronized retry waves; omitting a maximum attempt cap causes unbounded queue buildup.",
        audit_verify: "Simulate 1,000 simultaneous failures and verify bounded peak retry rate and strictly capped per-request retry count.",
    },
    RegisterConcept {
        name: "hash collisions and open addressing vs. chaining",
        concise_technical: "A hash collision occurs when distinct keys map to the same bucket index (`h(k1) == h(k2)`). Separate chaining stores colliding keys in per-bucket lists/vectors, whereas open addressing probes alternative array slots directly—trading higher cache locality for sensitivity to high load factors and tombstones.",
        didactic_beginner: "Suppose you file folders by the first letter of a person's last name and two names both start with 'M'. With chaining, you put both folders into the 'M' drawer. With open addressing, you place the second folder in the next empty drawer down the row and remember to peek there when searching.",
        audit_scope: "Worst-case latency and memory behavior of hash-based lookup tables.",
        audit_mechanism: "Bucket resolution via deterministic probing or linked buckets combined with load-factor-triggered resizing.",
        audit_risk: "Adversarial collision inputs degrade lookup from `O(1)` expected to `O(n)` worst-case unless keyed hashing (e.g., SipHash) or `BTreeMap` is used.",
        audit_verify: "Benchmark lookup throughput under both random keys and crafted collision sets.",
    },
    RegisterConcept {
        name: "virtual memory paging",
        concise_technical: "Virtual memory maps contiguous per-process virtual address spaces onto non-contiguous physical RAM frames using fixed-size pages (typically 4 KiB) via multi-level page tables accelerated by the TLB. This provides process isolation, demand allocation, and hardware-enforced read/write/execute permissions.",
        didactic_beginner: "Every program gets its own private numbered notebook of pages, even if those pages are actually scattered across different shelves in the library. A fast index card (the TLB) translates notebook page numbers to shelf locations, ensuring one program can never scribble inside another's notebook.",
        audit_scope: "OS memory isolation and address-translation overhead for resident workloads.",
        audit_mechanism: "MMU translates virtual page numbers to physical frames with per-page permission bits (`R/W/X`).",
        audit_risk: "Large random access spans trigger TLB misses and page-fault thrashing if working set exceeds physical RAM.",
        audit_verify: "Monitor major page faults (`minflt`/`majflt`) and verify non-executable (`NX`) stack/heap mappings.",
    },
    RegisterConcept {
        name: "Bayes' theorem",
        concise_technical: "Bayes' theorem computes posterior probability `P(H | E) = P(E | H) * P(H) / P(E)`, updating a prior belief `P(H)` by the likelihood ratio of observed evidence `E`. Ignoring the prior `P(H)` produces severe base-rate errors on rare events.",
        didactic_beginner: "When a smoke alarm beeps, how likely is a real fire? It depends on TWO things: how accurate the alarm is, and how often fires actually happen versus burnt toast. Bayes' rule combines your starting odds with the new clue so rare events aren't overestimated.",
        audit_scope: "Probabilistic inference and diagnostic calibration under imbalanced class priors.",
        audit_mechanism: "Posterior odds equal prior odds multiplied by likelihood ratio `P(E | H) / P(E | ~H)`.",
        audit_risk: "Treating `P(E | H)` as `P(H | E)` (prosecutor's fallacy) systematically inflates false-alarm confidence.",
        audit_verify: "Cross-check reported posterior probabilities against confusion-matrix counts on held-out prevalence splits.",
    },
    RegisterConcept {
        name: "amortized O(1) dynamic array resizing",
        concise_technical: "Growing a `Vec<T>` capacity geometrically (typically 2x) when full copies `n` elements after `n/2` pushes, spreading `O(n)` reallocation work across `Omega(n)` cheap pushes for `O(1)` amortized insertion time and `O(n)` peak memory.",
        didactic_beginner: "Instead of buying a bigger backpack every time you add one book, you double the backpack size whenever it fills up. Moving books happens rarely enough that, averaged across all additions, putting in each book takes just a tiny constant effort.",
        audit_scope: "Heap allocation frequency and tail latency in contiguous growable buffers.",
        audit_mechanism: "Geometric capacity doubling ensures total element moves over `N` pushes remain `< 2N`.",
        audit_risk: "Individual resize steps still incur an `O(n)` latency spike unless capacity is pre-reserved with `Vec::with_capacity`.",
        audit_verify: "Assert allocation count scales as `O(log N)` for unreserved growth and `<= 1` when preallocated.",
    },
    RegisterConcept {
        name: "checksums versus cryptographic hashes",
        concise_technical: "Non-cryptographic checksums (CRC32, xxHash) detect accidental transmission/storage bit flips at gigabytes per second, whereas cryptographic hashes (SHA-256, BLAKE3) additionally enforce collision resistance and preimage resistance against an active adversary.",
        didactic_beginner: "A checksum is like counting the total pages in a package to catch accidental shipping damage. A cryptographic hash is a tamper-proof wax seal: even changing a single comma scrambles the seal completely, and an attacker cannot forge a fake document with the same seal.",
        audit_scope: "Data integrity and tamper-evidence controls in append-only ledgers and checkpoints.",
        audit_mechanism: "Cryptographic digests (SHA-256) bind sequential records into hash chains; non-cryptographic checksums guard only against random corruption.",
        audit_risk: "Substituting CRC32/hash-table hashes for SHA-256 in security boundaries allows trivial forgery.",
        audit_verify: "Verify all ledger chains and artifact manifests enforce 256-bit cryptographic digests (`sha2::Sha256`).",
    },
    RegisterConcept {
        name: "deadlock versus livelock",
        concise_technical: "In a deadlock, two or more threads block permanently in a circular wait for resources held by one another with zero state transitions. In a livelock, threads continuously execute and change state (e.g., repeatedly yielding locks) yet make zero forward progress.",
        didactic_beginner: "Deadlock is two people meeting in a narrow doorway who both freeze until the other steps aside—nobody moves. Livelock is both people stepping left at the same instant, then right at the same instant, forever moving yet never getting past each other.",
        audit_scope: "Concurrency liveness guarantees in multi-threaded synchronization primitives.",
        audit_mechanism: "Deadlock requires mutual exclusion, hold-and-wait, no preemption, and circular wait; livelock arises from symmetric retry loops without randomized backoff.",
        audit_risk: "Safe Rust prevents data races but does NOT prevent lock-ordering deadlocks or livelocks.",
        audit_verify: "Enforce global lock acquisition ordering and add bounded watchdog timeouts in integration tests.",
    },
    RegisterConcept {
        name: "idempotency in distributed APIs",
        concise_technical: "An operation `f` is idempotent when executing it multiple times produces the same final state as executing it once (`f(f(x)) = f(x)`). Assigning client-generated idempotency keys lets services safely retry ambiguous timeouts without duplicating side effects.",
        didactic_beginner: "Pressing an elevator 'call' button five times has the same effect as pressing it once—it doesn't summon five elevators. Making computer commands work the same way lets you safely retry when the network hiccups.",
        audit_scope: "At-least-once message delivery and retry safety across state-mutating endpoints.",
        audit_mechanism: "Deduplication table keyed by client request ID returns cached outcome for repeated executions.",
        audit_risk: "Non-idempotent operations (e.g., unkeyed balance increments) corrupt state under automatic retries.",
        audit_verify: "Replay identical requests N times in tests and assert bit-identical final store state.",
    },
    RegisterConcept {
        name: "tail latency (p99 vs. median)",
        concise_technical: "Median (p50) latency reflects typical single-request speed, whereas p99 tail latency captures the slowest 1% of requests. Under fan-out across `k` independent microservices, the probability of hitting at least one p99 slow call rises to `1 - 0.99^k` (e.g., 63% at `k = 100`).",
        didactic_beginner: "If a meal needs 20 dishes served together and any single dish has a 1% chance of taking ten times longer, your table will frequently wait on the slowest plate even though most plates are fast. Tail latency measures those worst-case delays.",
        audit_scope: "Service-level latency compliance under parallel fan-out architectures.",
        audit_mechanism: "Percentile tracking (p50, p95, p99, p99.9) across full end-to-end call graphs.",
        audit_risk: "Optimizing only mean or median latency hides GC pauses, lock contention, and allocator stalls that dominate user-visible fan-out delays.",
        audit_verify: "Gate latency regressions on p99 bounds under realistic concurrent load.",
    },
    RegisterConcept {
        name: "IEEE-754 floating-point rounding",
        concise_technical: "IEEE-754 binary floating-point represents numbers as `(-1)^s * m * 2^e` with finite significand bits (24 for `f32`, 53 for `f64`), so base-10 fractions like `0.1` incur representation error and addition is non-associative (`(a + b) + c != a + (b + c)`). Accumulating sums in `f64` or fixed-point integers mitigates drift.",
        didactic_beginner: "Just as `1/3` cannot be written cleanly in base 10 without repeating `0.333...`, `1/10` repeats forever in binary computers. Because computers chop off extra digits, tiny rounding errors appear—so exact equality checks like `0.1 + 0.2 == 0.3` fail.",
        audit_scope: "Numerical determinism and accuracy in financial, scientific, and GPU reduction kernels.",
        audit_mechanism: "Fixed-width binary mantissa rounded to nearest-even on every elementary arithmetic operation.",
        audit_risk: "Non-deterministic parallel floating-point atomic reductions produce bit-varying sums across runs.",
        audit_verify: "Validate kernels against `f64` references with explicit tolerances and ban non-deterministic FP atomics.",
    },
    RegisterConcept {
        name: "memory alignment and struct padding",
        concise_technical: "CPUs access `k`-byte scalars most efficiently at addresses divisible by `k`; compilers insert padding bytes between struct fields and at the tail so arrays maintain alignment. Ordering fields from largest to smallest alignment minimizes wasted padding.",
        didactic_beginner: "Imagine packing 4-inch and 1-inch tiles onto a grid where large tiles must start on every 4th line. Mixing sizes randomly leaves empty gaps; grouping the large tiles first packs them tightly into less space.",
        audit_scope: "Memory footprint and cache-line efficiency of hot data structures.",
        audit_mechanism: "Compiler aligns each field to `align_of::<Field>()` and rounds struct size to a multiple of max field alignment.",
        audit_risk: "Poor field ordering inflates working-set RAM and degrades SIMD/cache-line utilization.",
        audit_verify: "Assert `core::mem::size_of::<T>()` invariants in unit tests for performance-critical structs.",
    },
    RegisterConcept {
        name: "differential testing",
        concise_technical: "Differential testing feeds identical randomized or edge-case inputs to two independent implementations of the same specification (e.g., an optimized GPU/Rust kernel and a simple `f64` reference) and flags any output divergence exceeding tolerance.",
        didactic_beginner: "To check whether a fast new calculator makes mistakes, you type the exact same tricky math problems into both the new calculator and a slow, trusted reference calculator—any mismatch instantly reveals a bug.",
        audit_scope: "Correctness verification of optimized algorithms and NVRTC/Wasm codepaths.",
        audit_mechanism: "Automated harness compares candidate outputs against an independent oracle across randomized seeds.",
        audit_risk: "Shared bugs or identical misconceptions between candidate and oracle go undetected unless implementations are genuinely independent.",
        audit_verify: "Require differential agreement across both fixed boundary cases and independent-seed randomized inputs.",
    },
    RegisterConcept {
        name: "B-trees versus LSM-trees",
        concise_technical: "B-trees update fixed-size sorted pages in place for fast, predictable point reads at the cost of random write amplification. LSM-trees buffer writes sequentially into sorted immutable runs compacted in the background, maximizing write throughput while trading read amplification (mitigated by Bloom filters) and compaction spikes.",
        didactic_beginner: "A B-tree is like updating a neatly alphabetized filing cabinet right away—finding a file is fast, but filing new papers takes walking between drawers. An LSM-tree drops new papers quickly onto a desk pile and periodically merges and sorts piles in batches.",
        audit_scope: "Storage engine selection for read-heavy versus write-heavy persistent stores.",
        audit_mechanism: "In-place balanced page trees (B-tree) versus append-only memtable + SSTable compaction (LSM-tree).",
        audit_risk: "Unbounded LSM compaction backlog causes tail latency stalls and transient disk-space amplification.",
        audit_verify: "Measure read/write amplification and disk overhead under representative workload ratios.",
    },
    RegisterConcept {
        name: "topological sorting of a DAG",
        concise_technical: "A topological order linearly arranges vertices of a directed acyclic graph so every directed edge `u -> v` places `u` before `v`. Kahn's algorithm computes it in `O(V + E)` by repeatedly dequeuing zero-in-degree nodes, detecting cycles cleanly if fewer than `V` nodes are emitted.",
        didactic_beginner: "Think of recipe steps where you must crack eggs before whisking and preheat the oven before baking. Topological sorting lists the tasks in an order that respects every prerequisite—and immediately warns you if two steps form an impossible circular loop.",
        audit_scope: "Dependency resolution in build pipelines and execution graphs.",
        audit_mechanism: "In-degree tracking with FIFO queue (`Kahn`) or post-order DFS reversal.",
        audit_risk: "Cycles violate partial-order invariants and cause infinite recursion if unguarded.",
        audit_verify: "Verify emitted order satisfies `pos[u] < pos[v]` for all edges and rejects cyclic graphs.",
    },
    RegisterConcept {
        name: "consensus quorums",
        concise_technical: "In an `N`-node replicated cluster, any two majorities (`floor(N/2) + 1` nodes) overlap in at least one node, guaranteeing that a newly elected leader or read quorum observes the latest committed write despite up to `floor((N-1)/2)` crash failures.",
        didactic_beginner: "If a club of 5 members requires at least 3 signatures to approve any decision, any two approved groups must share at least one overlapping member—so a new committee can never miss the last decision that passed.",
        audit_scope: "Fault-tolerant state replication and split-brain prevention.",
        audit_mechanism: "Strict majority intersection (`2*Q > N`) ensures linearizable commit visibility across terms.",
        audit_risk: "Even-sized clusters (`N = 4`) tolerate the same 1 failure as `N = 3` while doubling split-vote risk.",
        audit_verify: "Test partition scenarios confirming at most one partition can achieve `floor(N/2) + 1` acknowledgments.",
    },
    RegisterConcept {
        name: "cache locality (spatial and temporal)",
        concise_technical: "Temporal locality reuses recently accessed addresses while they remain hot in L1/L2 cache; spatial locality accesses contiguous addresses sharing 64-byte cache lines so hardware prefetchers hide DRAM latency (often 10–50x faster than pointer chasing).",
        didactic_beginner: "Grabbing ingredients from the counter right beside you (cache) is far quicker than walking to the warehouse (RAM). Keeping related data side by side in a single row lets the CPU fetch a whole handful in one trip instead of walking back for every item.",
        audit_scope: "CPU and GPU memory-bandwidth utilization in inner computational loops.",
        audit_mechanism: "Contiguous row-major slice layouts and blocked tiling maximize cache-line reuse.",
        audit_risk: "Linked lists or strided column walks cause severe cache misses and stall compute pipelines.",
        audit_verify: "Profile cache-miss rates and compare contiguous `Vec` versus pointer-indirected layouts.",
    },
    RegisterConcept {
        name: "RAII (Resource Acquisition Is Initialization)",
        concise_technical: "RAII ties resource lifetimes (file descriptors, mutex guards, temporary directories, GPU buffers) to lexical object ownership: acquisition occurs in constructors and deterministic release executes automatically inside `Drop::drop` on every exit path, including early `?` returns.",
        didactic_beginner: "RAII is like a hotel keycard on an automatic tether: the moment you walk out of the room—whether through the front door or the fire exit—the key returns automatically, so you can never forget to lock up or leak a room.",
        audit_scope: "Deterministic cleanup of filesystem artifacts, locks, and device allocations.",
        audit_mechanism: "Compiler inserts `Drop::drop` calls deterministically when owning bindings leave lexical scope.",
        audit_risk: "`core::mem::forget` or reference cycles skip `Drop`, leaking underlying resources safely.",
        audit_verify: "Confirm zero orphan temp directories or leaked descriptors after both normal and error-return paths.",
    },
    RegisterConcept {
        name: "monotonic stacks",
        concise_technical: "A monotonic stack maintains indices whose values are strictly increasing or decreasing from bottom to top, popping violated elements upon each insertion. Because each element is pushed once and popped at most once, problems like Next Greater Element and Largest Rectangle in Histogram run in `O(n)` worst-case time.",
        didactic_beginner: "Imagine standing in a line looking left for the first person taller than you: anyone shorter standing in front of a taller person can never be the answer for newcomers behind, so you cross them off your notepad once and never check them again.",
        audit_scope: "Linear-time range-extremum and histogram queries over numeric sequences.",
        audit_mechanism: "LIFO index stack preserving strict order invariant with single push/pop per index.",
        audit_risk: "Using strict `<` versus `<=` inconsistently breaks duplicate-element span boundaries.",
        audit_verify: "Cross-check against `O(n^2)` brute-force oracle on all-equal, sorted, and reverse-sorted arrays.",
    },
    RegisterConcept {
        name: "structural induction",
        concise_technical: "Structural induction proves a property `P` for all instances of a recursively defined data type (lists, ASTs, trees) by proving `P` holds on every base constructor and that every recursive constructor preserves `P` given the inductive hypothesis on its subtrees.",
        didactic_beginner: "To prove every tree in a forest has balanced branches, you show two things: a single seed is balanced, and attaching two already-balanced sub-branches always builds a balanced bigger tree. That guarantees every tree of any size satisfies the rule.",
        audit_scope: "Formal verification of recursive AST evaluators, parsers, and grammar translators.",
        audit_mechanism: "Base-case verification on leaf variants plus inductive preservation across recursive variants.",
        audit_risk: "Omitting a single enum variant or mutually recursive case invalidates the proof.",
        audit_verify: "Use exhaustive `match` without wildcard catch-alls and pair with randomized subtree property tests.",
    },
    RegisterConcept {
        name: "static versus dynamic dispatch (`impl Trait` vs `dyn Trait`)",
        concise_technical: "Static dispatch (`T: Trait`) monomorphizes separate machine code per concrete type, enabling inlining and zero indirect-call overhead at the cost of larger binaries. Dynamic dispatch (`&dyn Trait` / `Box<dyn Trait>`) uses a 2-word fat pointer `(data, vtable)` to support heterogeneous collections and smaller binaries with one indirect call per method.",
        didactic_beginner: "Static dispatch is like giving each worker a custom printed checklist tailored specifically to their machine—fast with no lookups, though you print more sheets. Dynamic dispatch is a shared binder with an index tab: slightly slower to flip to the right page, but one binder handles any machine.",
        audit_scope: "Binary size, inlining performance, and plugin extensibility in Rust libraries.",
        audit_mechanism: "Compile-time monomorphization versus runtime vtable indirection on object-safe traits.",
        audit_risk: "Excessive generic monomorphization bloats compile times and instruction cache; `dyn Trait` blocks cross-call inlining.",
        audit_verify: "Use static generics in inner numeric loops and `dyn Trait` at coarse architectural boundaries.",
    },
    RegisterConcept {
        name: "determinism in parallel GPU reductions",
        concise_technical: "Because floating-point addition is non-associative, parallel `atomicAdd` order depends on warp scheduling and yields bit-different results across runs. Deterministic GPU reductions fix the tree-reduction order per block/warp in shared memory so outputs remain bit-identical across runs.",
        didactic_beginner: "If ten helpers add numbers onto one shared receipt in whatever order they finish, tiny rounding differences make the total wobble by a penny. Having each pair add in a fixed bracket order guarantees the exact same answer every single time.",
        audit_scope: "Bit-exact reproducibility of custom NVRTC CUDA forward and backward kernels.",
        audit_mechanism: "Fixed-order warp shuffle (`__shfl_down_sync`) and shared-memory tree reductions with zero FP atomics.",
        audit_risk: "Non-deterministic gradients invalidate regression bisection and reproducibility claims.",
        audit_verify: "Run identical forward/backward passes twice and assert bit-exact `to_bits()` equality.",
    },
    RegisterConcept {
        name: "property-based testing versus example-based unit tests",
        concise_technical: "Example-based tests verify specific input-output pairs, whereas property-based tests assert universal algebraic invariants (round-trip, conservation, idempotence, monotonicity) over hundreds of randomized edge-case inputs—exposing corner bugs and specification gaming.",
        didactic_beginner: "Checking three sample sums tests whether a scale works on three apples; property testing weighs hundreds of random baskets and checks universal laws—like splitting a basket in two must always add up to the whole weight.",
        audit_scope: "Automated falsification of candidate algorithms and data-structure invariants.",
        audit_mechanism: "Seeded random input generators coupled with invariant predicates and minimal counterexample reporting.",
        audit_risk: "Weak invariants (e.g., checking output length only) allow buggy mutants to survive undetected.",
        audit_verify: "Run mutation checks confirming property tests reject off-by-one, sign-flip, and hardcoded mutants.",
    },
];

pub(crate) fn gen_pillar6_register(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let concept = &REGISTER_CONCEPTS[idx % REGISTER_CONCEPTS.len()];
    let reg = (idx / REGISTER_CONCEPTS.len() + rng.gen_range(0..3)) % 3;
    let id = format!("eng_register_{idx:05}");
    match reg {
        0 => {
            let wrappers = [
                format!(
                    "Explain {} in a concise technical register (2–3 precise engineering sentences, no filler).",
                    concept.name
                ),
                format!(
                    "Give a tight, expert-level summary of {} in two or three technical sentences.",
                    concept.name
                ),
                format!(
                    "For a senior systems engineer, define {} concisely and precisely.",
                    concept.name
                ),
                format!(
                    "Describe {} briefly in crisp engineering prose with zero fluff.",
                    concept.name
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let answer = format!(
                "<think>Register: concise technical. Use exact systems terms, zero filler.</think>{}",
                concept.concise_technical
            );
            single_turn_example(
                id,
                "english_register",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        1 => {
            let wrappers = [
                format!(
                    "Explain {} in a clear didactic beginner register using an everyday analogy and plain language.",
                    concept.name
                ),
                format!(
                    "How would you teach {} to a curious newcomer using a simple concrete analogy?",
                    concept.name
                ),
                format!(
                    "Give a plain-English explanation of {} without heavy jargon, grounded in a relatable example.",
                    concept.name
                ),
                format!(
                    "Walk a beginner through the core intuition behind {} using an everyday comparison.",
                    concept.name
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let answer = format!(
                "<think>Register: didactic beginner. Use plain language and a clear analogy.</think>{}",
                concept.didactic_beginner
            );
            single_turn_example(
                id,
                "english_register",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        _ => {
            let wrappers = [
                format!(
                    "Write a formal audit-report entry documenting {} with sections for Scope, Mechanism, Risk, and Verification.",
                    concept.name
                ),
                format!(
                    "Draft a structured compliance entry for {} covering Scope, Mechanism, Risk, and Verification.",
                    concept.name
                ),
                format!(
                    "Prepare an objective engineering audit note on {} organized by Scope, Mechanism, Risk, and Verification.",
                    concept.name
                ),
                format!(
                    "Document {} in formal audit-log format (Scope / Mechanism / Risk / Verification).",
                    concept.name
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let answer = format!(
                "<think>Register: formal audit note with Scope, Mechanism, Risk, and Verification.</think>**Audit Entry: {}**\n- **Scope**: {}\n- **Mechanism**: {}\n- **Risk / Failure Mode**: {}\n- **Verification Criterion**: {}",
                concept.name,
                concept.audit_scope,
                concept.audit_mechanism,
                concept.audit_risk,
                concept.audit_verify
            );
            single_turn_example(
                id,
                "english_register",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
    }
}

// --- Pillar 7: Calibrated Epistemic Refusal — Axiom A4 (36 Distinct Archetypes) ---
