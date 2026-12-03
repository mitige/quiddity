//! Pillars 1-2: causal/counterfactual chains and formal logic with quantifiers.

use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::DialogueExample;
use crate::builders::{pick, single_turn_example};

pub(crate) struct CausalChainSpec {
    domain: &'static str,
    context: &'static str,
    nodes: &'static [&'static str],
    safeguard: &'static str,
    alt_trigger: &'static str,
}

pub(crate) const CAUSAL_CHAINS: &[CausalChainSpec] = &[
    CausalChainSpec {
        domain: "distributed systems",
        context: "edge API gateway cluster",
        nodes: &[
            "a bad config rollout flushed the read cache",
            "cache miss rates jumped above 95%",
            "the primary SQL database saturated its I/O queue",
            "upstream worker threads exhausted their connection pool",
            "external clients observed cascading 504 timeouts",
        ],
        safeguard: "request coalescing with stale-while-revalidate fallback",
        alt_trigger: "an unrelated storage controller firmware stall on the primary disk",
    },
    CausalChainSpec {
        domain: "distributed systems",
        context: "replicated Raft metadata service",
        nodes: &[
            "a full stop-the-world GC pause froze the leader node for 9 seconds",
            "heartbeat RPCs missed the follower election timeout",
            "followers triggered a new term election",
            "in-flight metadata writes had to retry against the new leader",
        ],
        safeguard: "incremental low-pause memory reclamation",
        alt_trigger: "a top-of-rack switch fiber flap isolating the leader",
    },
    CausalChainSpec {
        domain: "distributed systems",
        context: "high-throughput ingestion pipeline",
        nodes: &[
            "downstream compaction stalled on a full NVMe partition",
            "write-ahead log backpressure propagated to intake brokers",
            "producer retry queues expanded past their memory watermark",
            "the intake daemon aborted new batch admissions",
        ],
        safeguard: "automatic tiered cold-storage spillover at 80% disk usage",
        alt_trigger: "a strict upstream rate-limit bug rejecting valid client tokens",
    },
    CausalChainSpec {
        domain: "mechanical engineering",
        context: "industrial centrifugal turbine",
        nodes: &[
            "an oil line blockage starved the main journal bearing of lubricant",
            "metal-on-metal friction spiked sharply",
            "shaft temperatures climbed past the thermal expansion threshold",
            "radial clearance vanished and the rotor seized",
        ],
        safeguard: "a redundant pressurized bypass lubrication loop",
        alt_trigger: "foreign metallic debris lodging directly in the stator gap",
    },
    CausalChainSpec {
        domain: "thermal engineering",
        context: "closed-loop liquid cooling rig",
        nodes: &[
            "cavitation degraded the circulation pump impeller",
            "coolant flow rate fell below minimum laminar exchange specs",
            "heat accumulated inside the manifold block",
            "internal vapor pressure tripped the mechanical relief valve",
            "the control board forced an emergency power derate",
        ],
        safeguard: "a secondary parallel circulation pump with auto-failover",
        alt_trigger: "an ambient heat-exchanger fan motor burnout",
    },
    CausalChainSpec {
        domain: "power engineering",
        context: "regional microgrid substation",
        nodes: &[
            "a transmission line lightning strike tripped feeder B",
            "grid frequency sagged below 49.4 Hz",
            "solar inverters disconnected under anti-islanding rules",
            "spinning reserves fell below demand",
            "automatic under-frequency load shedding disconnected non-critical feeders",
        ],
        safeguard: "fast-response grid-forming battery storage injection",
        alt_trigger: "a simultaneous generator governor trip at the thermal plant",
    },
    CausalChainSpec {
        domain: "ecology",
        context: "freshwater coastal estuary",
        nodes: &[
            "heavy spring fertilizer runoff entered the upper tributary",
            "surface phytoplankton bloomed into a dense algal mat",
            "microbial decomposition of dying algae depleted dissolved oxygen",
            "benthic fish populations declined across the lower basin",
            "nesting ospreys shifted their foraging routes inland",
        ],
        safeguard: "riparian wetland buffer strips filtering nitrogen before the tributary",
        alt_trigger: "prolonged thermal stratification trapping warm anoxic bottom water",
    },
    CausalChainSpec {
        domain: "ecology",
        context: "montane conifer watershed",
        nodes: &[
            "a severe crown fire removed the upper forest canopy",
            "direct solar radiation warmed the exposed snowpack",
            "spring snowmelt accelerated three weeks ahead of schedule",
            "late-summer baseflow dropped below spawning depth",
        ],
        safeguard: "selective fuel thinning that prevented crown ignition",
        alt_trigger: "a multi-year winter precipitation deficit across the range",
    },
    CausalChainSpec {
        domain: "physiology",
        context: "endurance athlete monitoring study",
        nodes: &[
            "prolonged heat exposure without electrolyte replacement caused dehydration",
            "circulating blood plasma volume decreased measurably",
            "cardiac stroke volume dropped during upright posture",
            "baroreceptors triggered compensatory tachycardia",
            "the runner experienced lightheadedness and reduced output",
        ],
        safeguard: "scheduled isotonic fluid intake matched to sweat rate",
        alt_trigger: "acute hypoglycemia from depleted glycogen stores",
    },
    CausalChainSpec {
        domain: "medicine",
        context: "clinical pulmonary case review",
        nodes: &[
            "inhaled particulate irritants triggered mast-cell histamine release",
            "bronchial smooth muscle constricted around small airways",
            "airway resistance increased steeply during expiration",
            "alveolar gas exchange slowed and arterial oxygen saturation dipped",
        ],
        safeguard: "early inhaled bronchodilator administration before constriction peaked",
        alt_trigger: "mucus plugging secondary to a viral lower-respiratory infection",
    },
    CausalChainSpec {
        domain: "supply chain",
        context: "precision electronics manufacturing network",
        nodes: &[
            "a port crane outage delayed container unloading by six days",
            "inbound safety stock of power-management ICs fell to zero",
            "final circuit-board assembly lines halted mid-shift",
            "regional distributors missed quarterly fulfillment commitments",
        ],
        safeguard: "dual-sourced regional air-freight buffer inventory",
        alt_trigger: "a solder-paste contamination hold inside the assembly plant",
    },
    CausalChainSpec {
        domain: "systems security",
        context: "automated certificate rotation daemon",
        nodes: &[
            "NTP drift skewed node wall clocks ahead by 14 hours",
            "newly minted short-lived TLS certificates appeared not-yet-valid",
            "mutual-TLS handshakes failed across internal RPC edges",
            "worker heartbeats stopped reaching the scheduler",
        ],
        safeguard: "monotonic lease clocks plus multi-stratum NTP quorum checks",
        alt_trigger: "an expired intermediate CA bundle in the service trust store",
    },
];

pub(crate) struct ConfounderSpec {
    confounder: &'static str,
    var_x: &'static str,
    var_y: &'static str,
    naive_proposal: &'static str,
    domain: &'static str,
}

pub(crate) const CONFOUNDERS: &[ConfounderSpec] = &[
    ConfounderSpec {
        confounder: "a regional heatwave",
        var_x: "residential air-conditioning power draw",
        var_y: "asphalt rutting on municipal highways",
        naive_proposal: "rationing residential air-conditioning to prevent highway asphalt rutting",
        domain: "civil infrastructure",
    },
    ConfounderSpec {
        confounder: "a sudden surge in concurrent user traffic",
        var_x: "application log ingestion volume",
        var_y: "database CPU temperature",
        naive_proposal: "deleting application log statements to cool down the database CPU",
        domain: "systems operations",
    },
    ConfounderSpec {
        confounder: "winter cold snaps",
        var_x: "natural gas heating consumption",
        var_y: "seasonal influenza clinic visits",
        naive_proposal: "lowering indoor thermostat settings to reduce influenza transmission",
        domain: "public health",
    },
    ConfounderSpec {
        confounder: "sustained heavy rainfall",
        var_x: "retail umbrella sales",
        var_y: "turbidity levels in municipal drinking reservoirs",
        naive_proposal: "restricting umbrella sales to keep reservoir water clear",
        domain: "hydrology",
    },
    ConfounderSpec {
        confounder: "complex architectural changes touching core invariants",
        var_x: "longer code-review turnaround time",
        var_y: "higher post-merge incident rates",
        naive_proposal: "banning thorough code reviews so pull requests merge faster and cause fewer incidents",
        domain: "software engineering",
    },
    ConfounderSpec {
        confounder: "underlying structural wear in aging transformers",
        var_x: "more frequent preventive maintenance inspections",
        var_y: "higher unscheduled transformer failure counts",
        naive_proposal: "canceling inspections so transformers fail less often",
        domain: "reliability engineering",
    },
    ConfounderSpec {
        confounder: "coastal upwelling of cold nutrient-rich deep water",
        var_x: "sardine catch tonnage",
        var_y: "morning coastal fog density",
        naive_proposal: "reducing fishing quotas in order to clear morning fog at coastal airports",
        domain: "marine science",
    },
    ConfounderSpec {
        confounder: "rapidly expanding city population density",
        var_x: "the number of neighborhood fire hydrants",
        var_y: "annual emergency ambulance dispatches",
        naive_proposal: "removing fire hydrants to lower medical emergency dispatches",
        domain: "urban analytics",
    },
];

pub(crate) fn gen_pillar1_causal(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let mode = idx % 5;
    let id = format!("eng_causal_{idx:05}");
    match mode {
        0 => {
            // Direct & mediated causal chain tracing (varied natural-English wrappers)
            let spec = pick(rng, CAUSAL_CHAINS);
            let n = spec.nodes.len();
            let unit_num = rng.gen_range(10..99);
            let connectors = [
                "As a direct result,",
                "Consequently,",
                "This caused a downstream shift in which",
                "Shortly afterward,",
                "That in turn led to a state where",
            ];
            let mut chain_desc = String::new();
            for (k, node) in spec.nodes.iter().enumerate() {
                if k == 0 {
                    let intros = [
                        format!("In {} unit #{unit_num}, {node}.", spec.context),
                        format!(
                            "During operations at {} (#{unit_num}), {node}.",
                            spec.context
                        ),
                        format!(
                            "A field report from {} #{unit_num} notes that {node}.",
                            spec.context
                        ),
                    ];
                    chain_desc.push_str(pick(rng, &intros));
                } else {
                    let conn = *pick(rng, &connectors);
                    chain_desc.push_str(&format!(" {conn} {node}."));
                }
            }
            let wrappers = [
                format!(
                    "{chain_desc}\n\nIdentify the initiating cause, every intermediate mediator in order, and the final observed effect."
                ),
                format!(
                    "Read this event sequence:\n{chain_desc}\n\nWhat triggered the sequence, what intermediate steps connected it, and what was the ultimate outcome?"
                ),
                format!(
                    "Incident summary:\n{chain_desc}\n\nBreak this down into root trigger, mediating chain, and final effect."
                ),
                format!(
                    "{chain_desc}\n\nWalking strictly in causal order, separate the initial fault from the intermediate links and terminal symptom."
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let mediators = spec.nodes[1..n - 1].join(" -> ");
            let thinks = [
                format!(
                    "Order the {n}-step chain from first trigger to terminal outcome; isolate the middle mediators cleanly."
                ),
                format!(
                    "Trace mechanism links step 1 through step {n}: step 1 initiates, middle nodes mediate, final node is outcome."
                ),
            ];
            let th = pick(rng, &thinks);
            let answer = format!(
                "<think>{th}</think>Initiating cause: {}.\nMediating chain: {}.\nFinal effect: {}.",
                spec.nodes[0],
                mediators,
                spec.nodes[n - 1]
            );
            single_turn_example(
                id,
                "english_causal",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        1 => {
            // Counterfactual intervention (do-calculus block of a mediator, with/without alt trigger)
            let spec = pick(rng, CAUSAL_CHAINS);
            let n = spec.nodes.len();
            let cut_idx = rng.gen_range(1..n - 1);
            let has_alt = rng.gen_bool(0.45);
            let headers = [
                format!("Causal sequence in a {} ({}):\n", spec.context, spec.domain),
                format!("Event trace from a {} ({}):\n", spec.context, spec.domain),
                format!("Observed failure mechanism in a {}:\n", spec.context),
            ];
            let mut premise = pick(rng, &headers).clone();
            for (k, node) in spec.nodes.iter().enumerate() {
                premise.push_str(&format!("{}. {}.\n", k + 1, node));
            }
            let prompt = if has_alt {
                let variants = [
                    format!(
                        "{premise}\nSuppose {} blocked step {} ({}) even though step 1 still happened, AND {} also occurred independently and directly triggered step {}. Would step {} ({}) still have happened?",
                        spec.safeguard,
                        cut_idx + 1,
                        spec.nodes[cut_idx],
                        spec.alt_trigger,
                        n,
                        n,
                        spec.nodes[n - 1]
                    ),
                    format!(
                        "{premise}\nWhat if {} had prevented step {} ({}), while an independent fault—{}—directly caused step {} anyway? Would step {} still occur? Explain briefly.",
                        spec.safeguard,
                        cut_idx + 1,
                        spec.nodes[cut_idx],
                        spec.alt_trigger,
                        n,
                        n
                    ),
                ];
                pick(rng, &variants).clone()
            } else {
                let variants = [
                    format!(
                        "{premise}\nAssume no other independent fault occurred. If {} had prevented step {} ({}) while step 1 still took place, would step {} ({}) still have occurred?",
                        spec.safeguard,
                        cut_idx + 1,
                        spec.nodes[cut_idx],
                        n,
                        spec.nodes[n - 1]
                    ),
                    format!(
                        "{premise}\nWith no backup failure present, suppose {} stopped step {} ({}) before it propagated. Would the final step ({}) still happen? Why?",
                        spec.safeguard,
                        cut_idx + 1,
                        spec.nodes[cut_idx],
                        spec.nodes[n - 1]
                    ),
                ];
                pick(rng, &variants).clone()
            };
            let answer = if has_alt {
                format!(
                    "<think>Blocking step {} cuts the first path, but an independent cause still triggers step {} directly (overdetermination).</think>Yes, step {} ({}) would still have occurred. Even though {} breaks the original path at step {}, {} provides an independent sufficient pathway that still produces the outcome.",
                    cut_idx + 1,
                    n,
                    n,
                    spec.nodes[n - 1],
                    spec.safeguard,
                    cut_idx + 1,
                    spec.alt_trigger
                )
            } else {
                format!(
                    "<think>Step {n} depends solely on step {0} with no alternate pathway. Blocking step {0} halts the cascade.</think>No, step {n} ({1}) would not have occurred. With no independent backup cause, preventing step {0} ({2}) via {3} cuts the causal chain before downstream steps trigger.",
                    cut_idx + 1,
                    spec.nodes[n - 1],
                    spec.nodes[cut_idx],
                    spec.safeguard
                )
            };
            single_turn_example(
                id,
                "english_causal",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        2 => {
            // Common-cause confounder (X <- U -> Y)
            let c = pick(rng, CONFOUNDERS);
            let r_val = rng.gen_range(76..95);
            let wrappers = [
                format!(
                    "In {}, {} and {} correlate tightly (r = 0.{r_val}) because both are driven by {}. Would {} solve the problem? Explain causally.",
                    c.domain, c.var_x, c.var_y, c.confounder, c.naive_proposal
                ),
                format!(
                    "Analysts in {} noticed {} moves in lockstep with {} (r = 0.{r_val}), with {} driving both. Someone suggests {}. Will that work?",
                    c.domain, c.var_x, c.var_y, c.confounder, c.naive_proposal
                ),
                format!(
                    "Given that {} drives both {} and {} (correlation r = 0.{r_val}), evaluate the proposal of {}.",
                    c.confounder, c.var_x, c.var_y, c.naive_proposal
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let answer = format!(
                "<think>Common-cause fork: {u} drives both variables. Intervening on X leaves the confounder unchanged, so Y stays unaffected.</think>No, that intervention will not achieve its goal. The correlation (r = 0.{r_val}) between {x} and {y} comes from their shared confounder, {u}. Because {x} does not cause {y}, {prop} leaves {u} untouched and will not reduce {y}.",
                x = c.var_x,
                u = c.confounder,
                y = c.var_y,
                prop = c.naive_proposal
            );
            single_turn_example(
                id,
                "english_causal",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        3 => {
            // Necessary vs sufficient (conjunctive AND vs disjunctive OR)
            let conjunctive = rng.gen_bool(0.5);
            let pairs = [
                (
                    "a valid Ed25519 signature",
                    "a monotonic sequence number",
                    "ledger commit acceptance",
                ),
                (
                    "sufficient dissolved fuel vapor",
                    "an ignition spark above threshold energy",
                    "chamber combustion",
                ),
                (
                    "quorum agreement across at least 3 replicas",
                    "matching schema epoch IDs",
                    "state machine commit",
                ),
                (
                    "an intact thermal fuse",
                    "supply voltage within 10% of nominal",
                    "controller startup",
                ),
                (
                    "zero compilation errors",
                    "passing all randomized Falsifier property checks",
                    "module promotion into haec_std",
                ),
            ];
            let (p, q, r) = *pick(rng, &pairs);
            let p_holds = rng.gen_bool(0.5);
            let q_holds = !p_holds;
            let p_state = if p_holds { "present" } else { "absent" };
            let q_state = if q_holds { "present" } else { "absent" };
            if conjunctive {
                let wrappers = [
                    format!(
                        "For {r} to happen, BOTH {p} and {q} must hold. Right now {p} is {p_state} and {q} is {q_state}. Does {r} happen, and are these conditions necessary or sufficient?"
                    ),
                    format!(
                        "Policy: {r} triggers iff {p} AND {q} are both satisfied. Observed: {p} ({p_state}), {q} ({q_state}). Will {r} occur? Classify necessity vs sufficiency."
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Conjunctive requirement (AND): each item is individually necessary, jointly sufficient. One is absent, so {r} fails.</think>No, {r} does not occur. Under an AND requirement, {p} and {q} are each individually necessary and only jointly sufficient. Since one prerequisite is missing ({p}: {p_state}; {q}: {q_state}), {r} cannot happen."
                );
                single_turn_example(
                    id,
                    "english_causal",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            } else {
                let wrappers = [
                    format!(
                        "{r} triggers whenever AT LEAST ONE of {p} or {q} holds. Right now {p} is {p_state} and {q} is {q_state}. Does {r} occur, and is either condition necessary or sufficient?"
                    ),
                    format!(
                        "Specification: either {p} OR {q} alone triggers {r}. In a test run, {p} is {p_state} while {q} is {q_state}. Does {r} happen? Explain necessity vs sufficiency."
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Disjunctive trigger (OR): either condition alone is sufficient, neither is individually necessary. One holds, so {r} occurs.</think>Yes, {r} occurs. Under an OR trigger, either {p} or {q} alone is sufficient for {r}, while neither is strictly necessary. Since one holds ({p}: {p_state}; {q}: {q_state}), {r} takes place."
                );
                single_turn_example(
                    id,
                    "english_causal",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            }
        }
        _ => {
            // Timestamped root-cause diagnosis vs downstream symptom
            let spec = pick(rng, CAUSAL_CHAINS);
            let t0 = rng.gen_range(10..40);
            let dt1 = rng.gen_range(2..6);
            let dt2 = rng.gen_range(2..6);
            let dt3 = rng.gen_range(2..6);
            let times = [t0, t0 + dt1, t0 + dt1 + dt2, t0 + dt1 + dt2 + dt3];
            let k_len = spec.nodes.len().min(4);
            let mut log_lines = Vec::new();
            for j in 0..k_len {
                log_lines.push(format!("T+{:02}m: {}", times[j], spec.nodes[j]));
            }
            let log_block = log_lines.join("\n");
            let wrappers = [
                format!(
                    "Incident log from a {}:\n{log_block}\n\nDistinguish the upstream root cause from the downstream symptoms, and identify the earliest intervention point.",
                    spec.context
                ),
                format!(
                    "Timeline ({}):\n{log_block}\n\nWhich entry is the root cause, which are downstream consequences, and where could the cascade first be stopped?",
                    spec.context
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let symptoms = spec.nodes[1..k_len].join("; ");
            let answer = format!(
                "<think>T+{:02}m initiates the mechanism; later timestamps are cascading effects. Intervening ahead of T+{:02}m halts the failure.</think>Root cause (T+{:02}m): {}.\nDownstream symptoms: {}.\nEarliest intervention: deploy {} immediately after or ahead of the initial fault to stop the cascade before T+{:02}m.",
                times[0], times[1], times[0], spec.nodes[0], symptoms, spec.safeguard, times[1]
            );
            single_turn_example(
                id,
                "english_causal",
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

// --- Pillar 2: Formal Logic & Quantifiers ---

pub(crate) fn gen_pillar2_logic(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let mode = idx % 6;
    let id = format!("eng_logic_{idx:05}");
    let props = [
        (
            "the module compiles with zero warnings",
            "the static audit passes",
            "the release pipeline promotes the artifact",
        ),
        (
            "the sensor checksum matches",
            "the frame enters the fusion buffer",
            "the state estimator updates its pose",
        ),
        (
            "a batch satisfies the memory cap",
            "the allocator accepts the job",
            "the scheduler dispatches it to GPU 0",
        ),
        (
            "a function is marked `#![no_std]` and pure",
            "the Wasm module emits zero host imports",
            "the sandbox accepts it for execution",
        ),
        (
            "every replica acknowledges epoch N",
            "the coordinator advances the commit watermark",
            "clients can read committed epoch N state",
        ),
        (
            "the pressure exceeds the safety rating",
            "the relief solenoid opens",
            "the status lamp switches to amber",
        ),
    ];

    match mode {
        0 => {
            // Chained Modus Ponens or Modus Tollens (varied wrappers)
            let (p, q, r) = *pick(rng, &props);
            let is_mt = rng.gen_bool(0.5);
            if is_mt {
                let wrappers = [
                    format!(
                        "Premises:\n1. If {p}, then {q}.\n2. If {q}, then {r}.\n3. Observation: It is NOT the case that {r}.\n\nWhat can be validly deduced about whether {p}?"
                    ),
                    format!(
                        "Suppose whenever {p}, it follows that {q}; and whenever {q}, we know {r}. Today we verify that {r} is false. What does that imply about whether {p}?"
                    ),
                    format!(
                        "Given two policy rules—({p} -> {q}) and ({q} -> {r})—if {r} did NOT happen, what must be true regarding whether {p}?"
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Chain P -> Q -> R with ~R. Modus tollens yields ~Q, then ~P.</think>We can validly deduce that it is NOT the case that {p}. By modus tollens from ~R, {q} cannot hold; applying modus tollens again proves {p} does not hold."
                );
                single_turn_example(
                    id,
                    "english_logic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            } else {
                let wrappers = [
                    format!(
                        "Premises:\n1. If {p}, then {q}.\n2. If {q}, then {r}.\n3. Observation: {p}.\n\nWhat follows validly about whether {r}?"
                    ),
                    format!(
                        "Assume that if {p}, then {q}, and if {q}, then {r}. Knowing that {p} holds right now, what can we conclude about whether {r}?"
                    ),
                    format!(
                        "Rules: ({p} implies {q}) and ({q} implies {r}). Fact: {p}. State what strictly follows."
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Chain P -> Q -> R with P true. Two modus ponens steps give Q then R.</think>It validly follows that {r}. By modus ponens, {p} entails {q}, and {q} in turn entails {r}."
                );
                single_turn_example(
                    id,
                    "english_logic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            }
        }
        1 => {
            // Contrapositive vs Converse/Inverse identification
            let (p, q, _) = *pick(rng, &props);
            let wrappers = [
                format!(
                    "Given the conditional rule: \"If {p}, then {q}.\"\n\nWhich of these statements is logically equivalent to the rule and which are invalid?\n(A) If it is not the case that {q}, then it is not the case that {p}.\n(B) If {q}, then {p}.\n(C) If it is not the case that {p}, then it is not the case that {q}."
                ),
                format!(
                    "Suppose \"{p}\" guarantees \"{q}\". Classify (A), (B), and (C) as equivalent or non-equivalent:\n(A) Not ({q}) implies not ({p}).\n(B) ({q}) implies ({p}).\n(C) Not ({p}) implies not ({q})."
                ),
            ];
            let prompt = pick(rng, &wrappers).clone();
            let answer = format!(
                "<think>Conditional P -> Q equals its contrapositive ~Q -> ~P (A), not its converse (B) or inverse (C).</think>Only (A) is logically equivalent to the original rule, because it is the contrapositive (~Q -> ~P).\n- (B) is the converse (Q -> P) and does not follow: {q} could hold for an unrelated reason even when {p} is false.\n- (C) is the inverse (~P -> ~Q) and fails for the same reason."
            );
            single_turn_example(
                id,
                "english_logic",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        2 => {
            // De Morgan's Laws & Negation of Universal Quantifier
            let variant = rng.gen_range(0..3);
            match variant {
                0 => {
                    let threshold = rng.gen_range(20..200);
                    let wrappers = [
                        format!(
                            "State the exact logical negation (using De Morgan's law) of:\n\"The cache is warm AND the median latency is below {threshold} ms.\""
                        ),
                        format!(
                            "What must be true if the statement \"The cache is warm and median latency is under {threshold} ms\" turns out to be false?"
                        ),
                    ];
                    let prompt = pick(rng, &wrappers).clone();
                    let answer = format!(
                        "<think>By De Morgan, ~(A AND B) is (~A OR ~B). Negating below {threshold} ms gives at least {threshold} ms.</think>The exact logical negation is:\n\"The cache is not warm OR the median latency is at least {threshold} ms.\""
                    );
                    single_turn_example(
                        id,
                        "english_logic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
                1 => {
                    let count = rng.gen_range(4..32);
                    let wrappers = [
                        format!(
                            "What is the exact logical negation of:\n\"Every one of the {count} worker nodes passed the integrity check.\"\nWhy is \"None of the {count} worker nodes passed\" NOT the negation?"
                        ),
                        format!(
                            "How do you logically contradict \"All {count} worker nodes passed the check\" without overstating it as \"none passed\"?"
                        ),
                    ];
                    let prompt = pick(rng, &wrappers).clone();
                    let answer = format!(
                        "<think>Negating `forall x, P(x)` yields `exists x, ~P(x)`. Claiming none passed is a stronger contrary.</think>The exact logical negation is:\n\"At least one of the {count} worker nodes failed the integrity check.\"\n\"None of the {count} nodes passed\" is a stronger contrary, not the negation: if 1 node fails and {} pass, the original universal claim is already false even though \"none passed\" is also false.",
                        count - 1
                    );
                    single_turn_example(
                        id,
                        "english_logic",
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
                        "State the exact logical negation of:\n\"Either the checksum fails OR the signature is revoked.\"",
                        "Using De Morgan's law, negate: \"The checksum fails or the signature is revoked.\"",
                    ];
                    let prompt = (*pick(rng, &wrappers)).to_string();
                    let answer = "<think>De Morgan turns ~(A OR B) into (~A AND ~B).</think>The exact logical negation is:\n\"The checksum succeeds AND the signature is not revoked.\"";
                    single_turn_example(
                        id,
                        "english_logic",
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
        3 => {
            // Mathematically verified transitive ordering (both determined and undetermined cases!)
            let pools: &[&[&str]] = &[
                &["Alpha", "Beta", "Gamma", "Delta", "Epsilon"],
                &["Kestrel", "Osprey", "Merlin", "Falcon", "Harrier"],
                &["Node-1", "Node-2", "Node-3", "Node-4", "Node-5"],
                &["Alloy-A", "Alloy-B", "Alloy-C", "Alloy-D", "Alloy-E"],
            ];
            let names = *pick(rng, pools);
            let mut perm = [0usize, 1, 2, 3, 4];
            for j in (1..5).rev() {
                let k = rng.gen_range(0..=j);
                perm.swap(j, k);
            }
            let metric = *pick(
                rng,
                &[
                    "heavier than",
                    "faster than",
                    "older than",
                    "higher priority than",
                ],
            );
            let determined = rng.gen_bool(0.65);
            if determined {
                let mut edges = vec![
                    (perm[0], perm[1]),
                    (perm[1], perm[2]),
                    (perm[2], perm[3]),
                    (perm[3], perm[4]),
                ];
                for j in (1..edges.len()).rev() {
                    let k = rng.gen_range(0..=j);
                    edges.swap(j, k);
                }
                let prem_str: Vec<String> = edges
                    .iter()
                    .map(|&(a, b)| format!("- {} is {metric} {}.", names[a], names[b]))
                    .collect();
                let i_hi = rng.gen_range(0..3);
                let i_lo = rng.gen_range((i_hi + 2)..5);
                let ask_swapped = rng.gen_bool(0.5);
                let (q_left, q_right) = if ask_swapped {
                    (names[perm[i_lo]], names[perm[i_hi]])
                } else {
                    (names[perm[i_hi]], names[perm[i_lo]])
                };
                let full_chain: String = perm
                    .iter()
                    .map(|&p| names[p])
                    .collect::<Vec<_>>()
                    .join(" > ");
                let list_text = prem_str.join("\n");
                let wrappers = [
                    format!(
                        "Assume \"{metric}\" is a strict transitive ordering. Given:\n{list_text}\n\nIs {q_left} {metric} {q_right}, or is {q_right} {metric} {q_left}, or can it not be determined?"
                    ),
                    format!(
                        "Rank these items under the transitive relation \"{metric}\":\n{list_text}\n\nCompare {q_left} and {q_right}."
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Chain order: {full_chain}. {hi} ranks ahead of {lo}, so {hi} is {metric} {lo}.</think>{hi} is {metric} {lo}. Combining the transitive premises yields the unique total order {full_chain}.",
                    hi = names[perm[i_hi]],
                    lo = names[perm[i_lo]]
                );
                single_turn_example(
                    id,
                    "english_logic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            } else {
                let facts = format!(
                    "- {} is {metric} {}.\n- {} is {metric} {}.\n- {} is {metric} {}.\n- {} is {metric} {}.",
                    names[perm[0]],
                    names[perm[1]],
                    names[perm[0]],
                    names[perm[2]],
                    names[perm[1]],
                    names[perm[3]],
                    names[perm[2]],
                    names[perm[4]],
                );
                let wrappers = [
                    format!(
                        "Assume \"{metric}\" is a strict transitive ordering. Given ONLY:\n{facts}\n\nCan we determine whether {} is {metric} {}?",
                        names[perm[1]], names[perm[2]]
                    ),
                    format!(
                        "From these four pairwise facts alone:\n{facts}\n\nIs it possible to tell whether {} or {} ranks higher?",
                        names[perm[1]], names[perm[2]]
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Tree rooted at {root} splits into independent branches ({b1} > {l1}) and ({b2} > {l2}); {b1} and {b2} are incomparable.</think>No, it cannot be determined from the given premises. Both {b1} and {b2} sit below {root} on independent branches, so the premises impose no ordering between {b1} and {b2}.",
                    root = names[perm[0]],
                    b1 = names[perm[1]],
                    b2 = names[perm[2]],
                    l1 = names[perm[3]],
                    l2 = names[perm[4]],
                );
                single_turn_example(
                    id,
                    "english_logic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            }
        }
        4 => {
            // Syllogisms & Quantifier Scope
            let triples = [
                (
                    "verified Rust skills",
                    "zero-import Wasm modules",
                    "sandbox-safe artifacts",
                ),
                (
                    "cryogenic valves",
                    "pressure-rated fittings",
                    "serialized flight parts",
                ),
                (
                    "deterministic reducers",
                    "reproducible kernels",
                    "audit-approved routines",
                ),
                (
                    "strict DAGs",
                    "topologically sortable graphs",
                    "acyclic dependency plans",
                ),
            ];
            let (a, b, c) = *pick(rng, &triples);
            let sub = rng.gen_range(0..4);
            match sub {
                0 => {
                    let wrappers = [
                        format!(
                            "Premises:\n1. All {a} are {b}.\n2. All {b} are {c}.\nDoes it follow that all {a} are {c}?"
                        ),
                        format!(
                            "If every member of {a} belongs to {b}, and all {b} belong to {c}, must all {a} be {c}?"
                        ),
                    ];
                    let prompt = pick(rng, &wrappers).clone();
                    let answer = format!(
                        "<think>Set inclusion is transitive: A subset B subset C implies A subset C.</think>Yes. By universal transitivity (set inclusion), since every member of {a} belongs to {b} and every member of {b} belongs to {c}, all {a} are necessarily {c}."
                    );
                    single_turn_example(
                        id,
                        "english_logic",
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
                            "Premises:\n1. No {b} are {c}.\n2. All {a} are {b}.\nDoes it follow that no {a} are {c}?"
                        ),
                        format!(
                            "Given that {b} and {c} have zero overlap and all {a} are {b}, can any {a} be {c}?"
                        ),
                    ];
                    let prompt = pick(rng, &wrappers).clone();
                    let answer = format!(
                        "<think>B and C are disjoint and A subset B, so A and C are disjoint.</think>Yes. Because {a} is a subset of {b}, and {b} shares zero elements with {c}, no {a} can be {c}."
                    );
                    single_turn_example(
                        id,
                        "english_logic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
                2 => {
                    let wrappers = [
                        format!(
                            "Premises:\n1. All {a} are {b}.\n2. All {c} are {b}.\nDoes it validly follow that some {a} are {c}?"
                        ),
                        format!(
                            "Suppose every {a} is in {b}, and every {c} is also in {b}. Does that prove some {a} are {c}?"
                        ),
                    ];
                    let prompt = pick(rng, &wrappers).clone();
                    let answer = format!(
                        "<think>Undistributed middle: A subset B and C subset B still permits A and C to be disjoint.</think>No, that is invalid (fallacy of the undistributed middle). Two sets can both be subsets of {b} while remaining completely disjoint—for example, all squares are polygons and all triangles are polygons, yet no square is a triangle."
                    );
                    single_turn_example(
                        id,
                        "english_logic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
                _ => {
                    let prompt = "Compare the logical strength of these two statements over a finite set of servers S and backup drives B:\n(1) For every server s in S, there exists a backup drive b in B assigned to s.\n(2) There exists a backup drive b in B that is assigned to every server s in S.\nWhich implies which, and why are they not equivalent?";
                    let answer = "<think>Quantifier order: (2) `exists b forall s` is strictly stronger than (1) `forall s exists b`, because (1) allows separate drives per server.</think>Statement (2) strictly implies statement (1), but (1) does NOT imply (2).\n- Under (2), a single shared backup drive serves every server, which immediately guarantees each server has at least one drive (1).\n- Under (1), different servers may each use a separate dedicated drive, so no single drive need be assigned to all servers.";
                    single_turn_example(
                        id,
                        "english_logic",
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
        _ => {
            // Necessary vs sufficient directional logic
            let (p, q, _) = *pick(rng, &props);
            let is_nec = rng.gen_bool(0.5);
            if is_nec {
                let wrappers = [
                    format!(
                        "Specification: \"{p}\" is a NECESSARY (but not sufficient) condition for \"{q}\".\nIf {p} holds, does {q} follow? What if {p} fails?"
                    ),
                    format!(
                        "Suppose {q} requires {p} (necessary, not sufficient). What can we conclude when {p} is true versus when {p} is false?"
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Necessary means Q -> P. Observing P does not prove Q; observing ~P proves ~Q by modus tollens.</think>- Observing that {p} holds does NOT prove {q}, because a necessary condition alone is not sufficient (other prerequisites may still fail).\n- Observing that {p} fails DOES prove that {q} cannot hold, because Q requires P (Q -> P, so ~P -> ~Q)."
                );
                single_turn_example(
                    id,
                    "english_logic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            } else {
                let wrappers = [
                    format!(
                        "Specification: \"{p}\" is a SUFFICIENT (but not necessary) condition for \"{q}\".\nIf {p} fails, does {q} fail? What if {p} holds?"
                    ),
                    format!(
                        "Knowing that {p} is sufficient (though not required) for {q}, what follows if {p} is false versus true?"
                    ),
                ];
                let prompt = pick(rng, &wrappers).clone();
                let answer = format!(
                    "<think>Sufficient means P -> Q. Observing ~P does not imply ~Q; observing P guarantees Q by modus ponens.</think>- Observing that {p} fails does NOT prove {q} fails, because another sufficient condition could still establish {q}.\n- Observing that {p} holds DOES guarantee {q} holds (P -> Q)."
                );
                single_turn_example(
                    id,
                    "english_logic",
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
}

// --- Pillar 3A: Grounded Reading Comprehension (14 Diverse Natural-English Wrappers) ---
