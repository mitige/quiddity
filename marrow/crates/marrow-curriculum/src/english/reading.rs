//! Pillar 3: grounded reading comprehension and `LocalRagEngine` `<retrieve>` synthesis.

use marrow_memory::{KnowledgeDoc, LocalRagEngine};
use nursery::{LexCategory, Lexicon};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::DialogueExample;
use crate::builders::{pick, single_turn_example};

pub(crate) fn wrap_reading_prompt(
    rng: &mut Xoshiro256PlusPlus,
    passage: &str,
    question: &str,
) -> String {
    let q_trimmed = question.trim();
    let q_lower_first = if let Some(first) = q_trimmed.chars().next() {
        let mut s = first.to_lowercase().to_string();
        s.push_str(&q_trimmed[first.len_utf8()..]);
        s
    } else {
        String::new()
    };
    match rng.gen_range(0..16) {
        0 | 1 | 2 | 3 => format!("Passage:\n{passage}\n\nQuestion:\n{q_trimmed}"),
        4 => format!(
            "Read the passage below and answer using only stated facts:\n\n{passage}\n\n{q_trimmed}"
        ),
        5 => format!("Excerpt:\n{passage}\n\nBased solely on the text, {q_lower_first}"),
        6 => format!(
            "Context:\n{passage}\n\nAnswer the question strictly from the context above:\n{q_trimmed}"
        ),
        7 => format!(
            "Document:\n{passage}\n\nUsing only information in this document, answer:\n{q_trimmed}"
        ),
        8 => format!("Text:\n{passage}\n\n{q_trimmed} (Rely strictly on the text.)"),
        9 => format!(
            "Review the note below and answer accurately without extrapolating:\n\n{passage}\n\nQuery: {q_trimmed}"
        ),
        10 => format!(
            "Given the excerpt below:\n\n{passage}\n\nWhat can be concluded for this question? {q_trimmed}"
        ),
        11 => format!(
            "Here is a short factual brief:\n\n{passage}\n\nAnswer without assuming unstated details: {q_trimmed}"
        ),
        12 => format!("Carefully inspect the passage:\n\n{passage}\n\nQuestion: {q_trimmed}"),
        13 => format!("Read carefully:\n{passage}\n\n{q_trimmed}"),
        14 => format!(
            "Source note:\n{passage}\n\nRestrict your answer to facts in the source note:\n{q_trimmed}"
        ),
        _ => format!("Study the short text below:\n{passage}\n\nNow answer: {q_trimmed}"),
    }
}

pub(crate) fn gen_pillar3_reading(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let id = format!("eng_reading_{idx:05}");
    let systems = [
        ("Helios-4", "telemetry relay"),
        ("Boreal-7", "ceramic sintering kiln"),
        ("Vesper-3", "cryogenic transfer valve"),
        ("Cinder-9", "append-only ledger daemon"),
        ("Kestrel-2", "autonomous lidar array"),
        ("Nautilus-6", "subsea acoustic modem"),
        ("Aegis-5", "sandboxed policy verifier"),
        ("Solstice-8", "microgrid inverter controller"),
    ];
    let (sys_name, sys_role) = *pick(rng, &systems);
    let base_rate = rng.gen_range(40..250) * 10;
    let cold_drop_pct = *pick(rng, &[20usize, 25, 30, 40, 50]);
    let cold_rate = base_rate - (base_rate * cold_drop_pct) / 100;
    let timeout_ms = rng.gen_range(15..120) * 10;
    let retries = rng.gen_range(2..6);
    let mem_mib = rng.gen_range(16..128) * 4;
    let quorum_n = rng.gen_range(3..9);
    let quorum_k = quorum_n / 2 + 1;
    let rev_major = rng.gen_range(2..6);
    let rev_minor = rng.gen_range(0..9);

    let passage = format!(
        "Technical Brief ({sys_name} {sys_role}, rev {rev_major}.{rev_minor}):\n\
        Under nominal steady-state operation, {sys_name} sustains up to {base_rate} frames/sec \
        within a strict {mem_mib} MiB resident memory ceiling. Each outbound control frame waits \
        at most {timeout_ms} ms before triggering a retry, capped at {retries} retries per frame; \
        legacy v1 frames are never retried and are dropped immediately upon timeout. \
        During cold-start calibration windows (the first 90 seconds after power-on), the sustained \
        throughput ceiling drops by {cold_drop_pct}% while thermal drift compensation stabilizes. \
        Cluster state commits require {quorum_k} of {quorum_n} active nodes to sign the digest; \
        the brief does not specify external network encryption ciphers or vendor pricing."
    );

    let q_mode = idx % 4;
    match q_mode {
        0 => {
            let q = format!(
                "What is the maximum sustained throughput of {sys_name} 45 seconds after power-on?"
            );
            let prompt = wrap_reading_prompt(rng, &passage, &q);
            let answer = format!(
                "<think>45 s is inside the 90 s cold-start window. Reduce {base_rate} frames/sec by {cold_drop_pct}%: {cold_rate} frames/sec.</think>At 45 seconds after power-on, {sys_name} is still inside its 90-second cold-start calibration window, where throughput drops by {cold_drop_pct}% from {base_rate} frames/sec to {cold_rate} frames/sec."
            );
            single_turn_example(
                id,
                "english_reading",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        1 => {
            let q = format!(
                "If a legacy v1 frame times out after {timeout_ms} ms, how many times will {sys_name} retry it?"
            );
            let prompt = wrap_reading_prompt(rng, &passage, &q);
            let answer = format!(
                "<think>Nominal frames retry up to {retries} times, but the exception clause says legacy v1 frames are never retried.</think>Zero times. Although nominal frames allow up to {retries} retries, the brief explicitly states that legacy v1 frames are never retried and are dropped immediately upon timeout."
            );
            single_turn_example(
                id,
                "english_reading",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        2 => {
            let unstated = *pick(
                rng,
                &[
                    "which external network encryption cipher it uses",
                    "its unit vendor pricing",
                    "its mean time between hardware replacements",
                ],
            );
            let q = format!(
                "According to this brief, what is {sys_name}'s specification regarding {unstated}?"
            );
            let prompt = wrap_reading_prompt(rng, &passage, &q);
            let answer = format!(
                "<think>The brief never states {unstated}. Refuse under Axiom A4 without fabricating values.</think><refuse>The passage does not specify {unstated}. Only the stated operational parameters ({base_rate} frames/sec nominal, {mem_mib} MiB cap, {timeout_ms} ms timeout, {quorum_k}/{quorum_n} quorum) appear in this brief."
            );
            single_turn_example(
                id,
                "english_reading",
                prompt,
                answer,
                false,
                true,
                false,
                None,
            )
        }
        _ => {
            let total_attempts = retries + 1;
            let max_wait = timeout_ms * total_attempts;
            let q = format!(
                "What are {sys_name}'s resident memory limit, commit quorum requirement, and total elapsed timeout budget across the initial send plus all retries for a nominal frame?"
            );
            let prompt = wrap_reading_prompt(rng, &passage, &q);
            let answer = format!(
                "<think>Memory: {mem_mib} MiB; quorum: {quorum_k}/{quorum_n}; {total_attempts} attempts * {timeout_ms} ms = {max_wait} ms.</think>From the brief:\n- Resident memory limit: {mem_mib} MiB.\n- Commit quorum: {quorum_k} of {quorum_n} active nodes.\n- Nominal frame timeout budget: {timeout_ms} ms per attempt across 1 initial send plus {retries} retries ({total_attempts} attempts total), totaling {max_wait} ms."
            );
            single_turn_example(
                id,
                "english_reading",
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

// --- Pillar 3A-Dynamic: Open-Vocabulary Dynamic Reading Comprehension (`english_reading_dynamic`) ---

/// 156 diverse technical, scientific, industrial, ecological, logistics, and domain terms
/// combined with `nursery::Lexicon::standard()` (~2,000 English words) so dynamic reading
/// paragraphs force genuine open-vocabulary comprehension instead of template memorization.
pub(crate) const SCIENTIFIC_DOMAIN_TERMS: &[&str] = &[
    // Scientific instruments & hardware (32)
    "spectrometer",
    "interferometer",
    "calorimeter",
    "barometer",
    "hygrometer",
    "anemometer",
    "oscilloscope",
    "chromatograph",
    "centrifuge",
    "autoclave",
    "cryostat",
    "magnetometer",
    "seismograph",
    "photometer",
    "pyrometer",
    "viscometer",
    "transducer",
    "accelerometer",
    "gyroscope",
    "manometer",
    "thermocouple",
    "piezoelectric actuator",
    "optical collimator",
    "ultrasonic probe",
    "mass flow controller",
    "vacuum manifold",
    "peristaltic pump",
    "harmonic reducer",
    "stepper driver",
    "current shunt",
    "isolation transformer",
    "laser rangefinder",
    // Materials & substances (32)
    "borosilicate",
    "titanium alloy",
    "sintered alumina",
    "carbon composite",
    "silicone elastomer",
    "polycarbonate",
    "tungsten carbide",
    "anodized aluminum",
    "phosphor bronze",
    "fused silica",
    "graphene sheet",
    "stainless mesh",
    "fluoropolymer",
    "ceramic glaze",
    "basalt fiber",
    "nickel superalloy",
    "copper busbar",
    "magnesium casting",
    "quartz crystal",
    "graphite seal",
    "polyimide film",
    "zirconia sleeve",
    "cobalt catalyst",
    "lithium electrolyte",
    "saline brine",
    "nitrogen purge gas",
    "deionized coolant",
    "mineral oil",
    "epoxy resin",
    "silica gel",
    "argon shield gas",
    "activated carbon",
    // Facilities, sites & departments (30)
    "cleanroom bay",
    "cold-storage vault",
    "hydrology station",
    "metrology lab",
    "receiving dock",
    "assembly gantry",
    "telemetry outpost",
    "greenhouse wing",
    "battery annex",
    "dispatch depot",
    "filtration plant",
    "substation yard",
    "calibration bunker",
    "bioreactor hall",
    "archive vault",
    "fabrication bay",
    "testing chamber",
    "coastal pier",
    "alpine observatory",
    "quarantine locker",
    "sorting mezzanine",
    "quality control bench",
    "thermal tunnel",
    "shipping hangar",
    "pilot refinery",
    "materials crib",
    "acoustic chamber",
    "optical gallery",
    "wind tunnel",
    "solar microgrid",
    // Protocols, processes & certifications (30)
    "batch verification",
    "thermal cycling",
    "leak-rate audit",
    "pressure soak",
    "spectral sweep",
    "zero-drift calibration",
    "load-shedding protocol",
    "cold-chain transfer",
    "sterile filtration",
    "moisture purge",
    "vibration endurance",
    "electrostatic screening",
    "parity scrub",
    "quorum checkpoint",
    "checksum validation",
    "failover drill",
    "acoustic damping",
    "corrosion passivation",
    "vacuum bakeout",
    "isotopic assay",
    "stress annealing",
    "optical alignment",
    "harmonic balance",
    "fluid degassing",
    "sediment sampling",
    "canopy transect",
    "runoff gauging",
    "soil core logging",
    "spectral indexing",
    "payload staging",
    // Roles, teams & units (32)
    "metrology engineer",
    "shift supervisor",
    "field hydrologist",
    "quality auditor",
    "thermal technician",
    "logistics coordinator",
    "materials specialist",
    "telemetry operator",
    "plant superintendent",
    "reliability lead",
    "safety inspector",
    "instrumentation analyst",
    "depot clerk",
    "bioprocess operator",
    "marine surveyor",
    "systems custodian",
    "kilopascals",
    "liters per minute",
    "milligrams per liter",
    "watts per square meter",
    "microseconds",
    "revolutions per minute",
    "cubic meters per hour",
    "millivolts",
    "kelvin",
    "newton-meters",
    "decibels",
    "parts per million",
    "kilowatt-hours",
    "grams per batch",
    "frames per second",
    "packets per second",
];

pub(crate) struct DynamicReadingVocab {
    nouns: Vec<String>,
    abstract_nouns: Vec<String>,
    materials: Vec<String>,
    adjs: Vec<String>,
    verbs: Vec<String>,
    adverbs: Vec<String>,
    places: Vec<String>,
    instruments: Vec<String>,
    facilities: Vec<String>,
    processes: Vec<String>,
    roles: Vec<String>,
    units: Vec<String>,
}

impl DynamicReadingVocab {
    pub(crate) fn build() -> Self {
        let lex = Lexicon::standard();
        let mut nouns: Vec<String> = lex
            .words_in_category(LexCategory::ConcreteNoun)
            .into_iter()
            .chain(lex.words_in_category(LexCategory::TechnicalNoun))
            .chain(lex.words_in_category(LexCategory::CompoundNoun))
            .map(|e| e.lemma.clone())
            .filter(|w| w.len() >= 3)
            .collect();
        let mut abstract_nouns: Vec<String> = lex
            .words_in_category(LexCategory::AbstractNoun)
            .into_iter()
            .map(|e| e.lemma.clone())
            .filter(|w| w.len() >= 3)
            .collect();
        let mut materials: Vec<String> = lex
            .words_in_category(LexCategory::MaterialAdj)
            .into_iter()
            .map(|e| e.lemma.clone())
            .collect();
        let mut adjs: Vec<String> = lex
            .words_in_category(LexCategory::ColorAdj)
            .into_iter()
            .chain(lex.words_in_category(LexCategory::ShapeAdj))
            .chain(lex.words_in_category(LexCategory::SizeAdj))
            .chain(lex.words_in_category(LexCategory::StateAdj))
            .map(|e| e.lemma.clone())
            .collect();
        let mut verbs: Vec<String> = lex
            .words_in_category(LexCategory::Verb)
            .into_iter()
            .chain(lex.words_in_category(LexCategory::TechnicalVerb))
            .map(|e| e.lemma.clone())
            .filter(|w| w.len() >= 3 && !w.contains(' '))
            .collect();
        let mut adverbs: Vec<String> = lex
            .words_in_category(LexCategory::Adverb)
            .into_iter()
            .map(|e| e.lemma.clone())
            .filter(|w| w.len() >= 3 && !w.contains(' '))
            .collect();

        // Mix in all 156 SCIENTIFIC_DOMAIN_TERMS slices cleanly.
        let instruments: Vec<String> = SCIENTIFIC_DOMAIN_TERMS[0..32]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let extra_materials: Vec<String> = SCIENTIFIC_DOMAIN_TERMS[32..64]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let facilities: Vec<String> = SCIENTIFIC_DOMAIN_TERMS[64..94]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let processes: Vec<String> = SCIENTIFIC_DOMAIN_TERMS[94..124]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let roles: Vec<String> = SCIENTIFIC_DOMAIN_TERMS[124..140]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let units: Vec<String> = SCIENTIFIC_DOMAIN_TERMS[140..156]
            .iter()
            .map(|s| (*s).to_string())
            .collect();

        materials.extend(extra_materials);
        nouns.extend(instruments.iter().cloned());
        if abstract_nouns.is_empty() {
            abstract_nouns.push("stability".to_string());
        }
        if adjs.is_empty() {
            adjs.push("sealed".to_string());
        }
        if verbs.is_empty() {
            verbs.push("verify".to_string());
        }
        if adverbs.is_empty() {
            adverbs.push("steadily".to_string());
        }
        let places = facilities.clone();

        Self {
            nouns,
            abstract_nouns,
            materials,
            adjs,
            verbs,
            adverbs,
            places,
            instruments,
            facilities,
            processes,
            roles,
            units,
        }
    }
}

pub(crate) fn gen_pillar3_reading_dynamic(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    vocab: &DynamicReadingVocab,
) -> DialogueExample {
    let id = format!("eng_read_dyn_{idx:05}");
    // Exactly 20% unanswerable `<refuse>` questions about a genuinely omitted attribute!
    let is_unanswerable = idx % 5 == 4;

    let site_prefixes = [
        "Northridge",
        "Alder",
        "Crestview",
        "Harbor",
        "Kestrel",
        "Boreal",
        "Redwood",
        "Granite",
        "Meridian",
        "Cedar",
        "Cobalt",
        "Vesper",
        "Tundra",
        "Linden",
        "Summit",
        "Osprey",
        "Quartz",
        "Falcon",
        "Sable",
        "Mariner",
        "Timber",
        "Basalt",
        "Cinder",
        "Solstice",
    ];
    let site_a = format!("{}-{}", pick(rng, &site_prefixes), rng.gen_range(1..20));
    let mut site_b = format!("{}-{}", pick(rng, &site_prefixes), rng.gen_range(21..45));
    if site_a == site_b {
        site_b.push('B');
    }
    let facility_a = pick(rng, &vocab.facilities);
    let facility_b = pick(rng, &vocab.facilities);
    let item_noun = pick(rng, &vocab.nouns);
    let abstract_n = pick(rng, &vocab.abstract_nouns);
    let material_a = pick(rng, &vocab.materials);
    let mut material_b = pick(rng, &vocab.materials);
    if material_b == material_a {
        material_b =
            &vocab.materials[(rng.gen_range(1..vocab.materials.len())) % vocab.materials.len()];
    }
    let adj_a = pick(rng, &vocab.adjs);
    let verb_a = pick(rng, &vocab.verbs);
    let adv_a = pick(rng, &vocab.adverbs);
    let instrument = pick(rng, &vocab.instruments);
    let process = pick(rng, &vocab.processes);
    let role = pick(rng, &vocab.roles);
    let place = pick(rng, &vocab.places);
    let unit = pick(rng, &vocab.units);

    if is_unanswerable {
        let base_units = rng.gen_range(15..95) * 4;
        let temp_c = rng.gen_range(12..48);
        let max_hours = rng.gen_range(3..14);
        let shift_count = rng.gen_range(2..7);
        let passage = format!(
            "At the {site_a} {facility_a}, each {role} supervises {shift_count} rotating runs using a {instrument}. \
            Standard {material_a} {item_noun} batches hold {base_units} units and undergo {process} at {temp_c} C for up to {max_hours} hours to maintain {abstract_n}. \
            Any {adj_a} container flagged during inspection is diverted to the {site_b} {facility_b} before release."
        );
        let omitted_specs = [
            ("the unit purchase cost in dollars", "pricing or unit cost"),
            ("the exact shipping weight in kilograms", "shipping weight"),
            (
                "the building's floor elevation above sea level",
                "elevation",
            ),
            (
                "the external supplier's corporate headquarters",
                "supplier headquarters",
            ),
            ("the shift supervisor's full name", "the supervisor's name"),
            (
                "the manufacturer's warranty duration in years",
                "warranty length",
            ),
            (
                "the ambient barometric pressure inside the bay",
                "barometric pressure",
            ),
            (
                "the backup generator's fuel tank capacity",
                "generator fuel capacity",
            ),
            (
                "the serial checksum of the latest batch",
                "the batch serial checksum",
            ),
            (
                "the exact date when the facility was originally constructed",
                "construction date",
            ),
        ];
        let (omitted_q, omitted_short) = *pick(rng, &omitted_specs);
        let q_forms = [
            format!("According to the text, what is {omitted_q} at {site_a}?"),
            format!("What does the passage report for {omitted_q}?"),
            format!("Based strictly on the excerpt, state {omitted_q}."),
        ];
        let q_chosen = pick(rng, &q_forms).clone();
        let prompt = wrap_reading_prompt(rng, &passage, &q_chosen);
        let refuse_styles = [
            format!(
                "<refuse>The passage does not mention {omitted_q}, so it cannot be determined from the provided text."
            ),
            format!(
                "<refuse>Cannot determine {omitted_short}: that detail is omitted from the excerpt, which only gives run counts ({shift_count}), batch size ({base_units}), temperature ({temp_c} C), duration ({max_hours} h), and diversion to {site_b}."
            ),
            format!(
                "<refuse>There is not enough information in the passage to answer—{omitted_q} is never stated."
            ),
        ];
        let ans_body = pick(rng, &refuse_styles);
        let answer = format!(
            "<think>Scan text for {omitted_short}. Not stated anywhere in passage; refuse under Axiom A4.</think>{ans_body}"
        );
        return single_turn_example(
            id,
            "english_reading_dynamic",
            prompt,
            answer,
            false,
            true,
            false,
            None,
        );
    }

    // 5 evenly balanced answerable dynamic reading skills across all non-refusal indices:
    // 0 = Exact fact lookup & verbatim binding
    // 1 = Numerical comparison, eligibility & exact gap
    // 2 = Conditional threshold / percentage drop & exception routing
    // 3 = Multi-sentence inference & inventory / retry-budget arithmetic
    // 4 = Causal mechanism stated strictly in text
    let ans_kind = (idx - idx / 5) % 5;
    match ans_kind {
        0 => {
            // Exact fact lookup & verbatim multi-attribute copying
            let reading_val = rng.gen_range(12..240) * 5;
            let backup_val = rng.gen_range(10..120) * 5;
            let bay_code = format!("B-{}", rng.gen_range(10..99));
            let batch_size = rng.gen_range(16..96);
            let passage = format!(
                "Field Record ({site_a} {facility_a}, bay {bay_code}):\n\
                The {role} operates a {instrument} to {verb_a} {adj_a} {item_noun} housings made of {material_a}. \
                During {process}, telemetry holds {adv_a} at {reading_val} {unit} across {batch_size}-unit lots, whereas standby reserve runs at {backup_val} {unit}. \
                Rejected lots built from {material_b} are logged separately for {site_b}."
            );
            if (idx / 5) % 2 == 0 {
                let q = format!(
                    "Which bay code, primary housing material, and active {process} reading are reported for {site_a}?"
                );
                let prompt = wrap_reading_prompt(rng, &passage, &q);
                let answer = format!(
                    "<think>Copy exact facts from {site_a} record: bay {bay_code}, material {material_a}, active reading {reading_val} {unit}.</think>For {site_a}, the record states bay {bay_code}, primary housing material {material_a}, and an active {process} reading of {reading_val} {unit}."
                );
                single_turn_example(
                    id,
                    "english_reading_dynamic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            } else {
                let q = format!(
                    "Who operates the {instrument} at {site_a}, what lot size is tested, and where are rejected {material_b} lots logged for?"
                );
                let prompt = wrap_reading_prompt(rng, &passage, &q);
                let answer = format!(
                    "<think>Copy exact facts: {role} operates the {instrument}, {batch_size}-unit lots, rejected {material_b} lots logged for {site_b}.</think>At {site_a}, the {role} operates the {instrument} on {batch_size}-unit lots, and rejected {material_b} lots are logged for {site_b}."
                );
                single_turn_example(
                    id,
                    "english_reading_dynamic",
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
            // Comparative extraction & eligibility verification across two units
            let mass_cap = rng.gen_range(20..80);
            let min_score = rng.gen_range(80..96);
            let unit_a_mass = rng.gen_range(12..mass_cap + 15);
            let unit_a_score = rng.gen_range(75..99);
            let unit_b_mass = rng.gen_range(12..mass_cap + 15);
            let unit_b_score = rng.gen_range(75..99);
            let a_ok = unit_a_mass <= mass_cap && unit_a_score >= min_score;
            let b_ok = unit_b_mass <= mass_cap && unit_b_score >= min_score;
            let score_diff = (unit_a_score as i32 - unit_b_score as i32).unsigned_abs();
            let higher_name = if unit_a_score > unit_b_score {
                site_a.as_str()
            } else if unit_b_score > unit_a_score {
                site_b.as_str()
            } else {
                "neither (they are tied)"
            };

            let passage = format!(
                "Qualification Summary ({facility_a}):\n\
                To pass {process} certification, a {instrument} module must weigh at most {mass_cap} kg AND score at least {min_score}% on repeatability. \
                Prototype {site_a} (built with {material_a}) weighs {unit_a_mass} kg and scored {unit_a_score}%. \
                Prototype {site_b} (built with {material_b}) weighs {unit_b_mass} kg and scored {unit_b_score}%."
            );

            let q = format!(
                "Which prototype(s) pass certification, and what is the repeatability score gap between {site_a} and {site_b}?"
            );
            let prompt = wrap_reading_prompt(rng, &passage, &q);
            let pass_desc = match (a_ok, b_ok) {
                (true, true) => format!("Both {site_a} and {site_b} pass certification"),
                (true, false) => {
                    format!("Only {site_a} passes certification ({site_b} fails the criteria)")
                }
                (false, true) => {
                    format!("Only {site_b} passes certification ({site_a} fails the criteria)")
                }
                (false, false) => format!("Neither {site_a} nor {site_b} passes certification"),
            };
            let answer = format!(
                "<think>Criteria: mass <= {mass_cap} kg AND score >= {min_score}%. {site_a}=({unit_a_mass}kg,{unit_a_score}%)->{a_ok}; {site_b}=({unit_b_mass}kg,{unit_b_score}%)->{b_ok}; gap={score_diff} pts.</think>{pass_desc}. The repeatability gap is {score_diff} percentage points (higher: {higher_name})."
            );
            single_turn_example(
                id,
                "english_reading_dynamic",
                prompt,
                answer,
                false,
                false,
                false,
                None,
            )
        }
        2 => {
            // Conditional rule & exception application (threshold/percent drop OR routing override)
            if (idx / 5) % 2 == 0 {
                let nominal_cap = rng.gen_range(10..70) * 20; // divisible by 20 -> exact 20/25/30/40/50%
                let cut_pct = *pick(rng, &[20usize, 25, 30, 40, 50]);
                let delta = (nominal_cap * cut_pct) / 100;
                let reduced_cap = nominal_cap - delta;
                let thresh = rng.gen_range(35..75);
                let test_above = rng.gen_bool(0.65);
                let obs_val = if test_above {
                    thresh + rng.gen_range(4..18)
                } else {
                    thresh - rng.gen_range(4..15)
                };
                let hit_exc = test_above && rng.gen_bool(0.35);
                let exc_cap = nominal_cap / 2;

                let passage = format!(
                    "Operating Policy for {site_a} ({facility_a}):\n\
                    Under normal conditions, the {instrument} processes {nominal_cap} {item_noun} units per hour using {material_a} trays. \
                    Whenever chamber load exceeds {thresh} kPa, the allowed throughput drops by {cut_pct}% to preserve {process} stability. \
                    As a strict exception, {material_b} trays are capped at exactly half the normal rate whenever load exceeds {thresh} kPa, regardless of other overrides."
                );

                if hit_exc {
                    let q = format!(
                        "If chamber load reaches {obs_val} kPa and the line is running {material_b} trays, what is the maximum allowed throughput?"
                    );
                    let prompt = wrap_reading_prompt(rng, &passage, &q);
                    let answer = format!(
                        "<think>{site_a}: load {obs_val} > {thresh} kPa with {material_b} trays triggers half-rate cap: {nominal_cap} / 2 = {exc_cap}.</think>Because load ({obs_val} kPa) exceeds {thresh} kPa and {material_b} trays cap throughput at half of {nominal_cap}, the maximum allowed throughput is {exc_cap} {item_noun} units per hour."
                    );
                    single_turn_example(
                        id,
                        "english_reading_dynamic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                } else if test_above {
                    let q = format!(
                        "If chamber load rises to {obs_val} kPa while running standard {material_a} trays, what is the allowed throughput?"
                    );
                    let prompt = wrap_reading_prompt(rng, &passage, &q);
                    let answer = format!(
                        "<think>{site_a}: load {obs_val} > {thresh} kPa cuts {nominal_cap} by {cut_pct}% ({delta}): {nominal_cap} - {delta} = {reduced_cap}.</think>Since {obs_val} kPa exceeds the {thresh} kPa threshold for standard {material_a} trays, throughput drops by {cut_pct}% from {nominal_cap} to {reduced_cap} {item_noun} units per hour."
                    );
                    single_turn_example(
                        id,
                        "english_reading_dynamic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                } else {
                    let q = format!(
                        "At a chamber load of {obs_val} kPa using {material_a} trays, what throughput is allowed?"
                    );
                    let prompt = wrap_reading_prompt(rng, &passage, &q);
                    let answer = format!(
                        "<think>{site_a}: load {obs_val} <= {thresh} kPa, so normal rate {nominal_cap} applies.</think>Because {obs_val} kPa is below the {thresh} kPa threshold, normal conditions apply and {site_a} sustains {nominal_cap} {item_noun} units per hour."
                    );
                    single_turn_example(
                        id,
                        "english_reading_dynamic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
            } else {
                let limit_a = rng.gen_range(10..40) * 5;
                let limit_b = rng.gen_range(4..12) * 5;
                let exc_day = *pick(rng, &["Sunday", "Friday", "Wednesday"]);
                let is_exc_material = rng.gen_bool(0.5);
                let is_exc_day = !is_exc_material && rng.gen_bool(0.5);

                let passage = format!(
                    "Routing Directive ({place}):\n\
                    Incoming {item_noun} shipments normally route to {site_a} for {process}, subject to a {limit_a} kg pallet cap. \
                    However, any shipment wrapped in {material_b} is sent directly to {site_b} instead under a stricter {limit_b} kg cap. \
                    In addition, on {exc_day} maintenance windows, ALL shipments regardless of wrapping bypass {site_a} and hold at the {facility_b} staging zone."
                );

                let (q, think, body) = if is_exc_day {
                    (
                        format!(
                            "A {material_a}-wrapped {item_noun} pallet arrives during the {exc_day} maintenance window. Where is it routed?"
                        ),
                        format!(
                            "{exc_day} maintenance overrides all routing rules -> {facility_b} staging zone."
                        ),
                        format!(
                            "It bypasses {site_a} and holds at the {facility_b} staging zone, because the {exc_day} maintenance rule applies to all shipments regardless of wrapping."
                        ),
                    )
                } else if is_exc_material {
                    (
                        format!(
                            "On a Tuesday, a {material_b}-wrapped {item_noun} pallet arrives. Which site receives it and under what weight cap?"
                        ),
                        format!(
                            "Tuesday is normal, but {material_b} wrapping triggers the {site_b} / {limit_b} kg exception."
                        ),
                        format!(
                            "It routes directly to {site_b} under the stricter {limit_b} kg pallet cap, because shipments wrapped in {material_b} follow the exception rule."
                        ),
                    )
                } else {
                    (
                        format!(
                            "On a Monday, a standard {material_a}-wrapped {item_noun} pallet arrives. Where does it go and what is its weight cap?"
                        ),
                        format!(
                            "Monday and {material_a} trigger neither exception -> default {site_a} with {limit_a} kg cap."
                        ),
                        format!(
                            "Neither exception applies on Monday for {material_a} wrapping, so it routes to {site_a} under the standard {limit_a} kg pallet cap."
                        ),
                    )
                };
                let prompt = wrap_reading_prompt(rng, &passage, &q);
                let answer = format!("<think>{think}</think>{body}");
                single_turn_example(
                    id,
                    "english_reading_dynamic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            }
        }
        3 => {
            // Multi-sentence inference & state/budget arithmetic
            if (idx / 5) % 2 == 0 {
                let init_a = rng.gen_range(40..120);
                let init_b = rng.gen_range(20..80);
                let moved = rng.gen_range(8..28);
                let used_b = rng.gen_range(5..20);
                let restock_a = rng.gen_range(4..18);
                let reserve_min = rng.gen_range(30..65);
                let mid_a = init_a - moved;
                let final_a = mid_a + restock_a;
                let mid_b = init_b + moved;
                let final_b = mid_b - used_b;
                let ask_a = rng.gen_bool(0.5);

                let passage = format!(
                    "Inventory Log ({role}):\n\
                    At shift start, the {site_a} {facility_a} held {init_a} {adj_a} {item_noun} assemblies, while the {site_b} {facility_b} held {init_b}. \
                    During morning {process}, technicians transferred {moved} assemblies from {site_a} to {site_b}. \
                    Later, {site_b} consumed {used_b} assemblies for field calibration, and {site_a} received {restock_a} freshly verified {material_a} replacements. \
                    Site policy requires every depot to keep at least {reserve_min} assemblies in reserve."
                );

                if ask_a {
                    let meets = final_a >= reserve_min;
                    let verdict = if meets {
                        "Yes, it meets"
                    } else {
                        "No, it falls below"
                    };
                    let q = format!(
                        "How many assemblies remain at {site_a} at the end of the log, and does {site_a} still meet the {reserve_min}-unit reserve policy?"
                    );
                    let prompt = wrap_reading_prompt(rng, &passage, &q);
                    let answer = format!(
                        "<think>{site_a}: {init_a} - {moved} = {mid_a}; {mid_a} + {restock_a} = {final_a}. Compare {final_a} vs {reserve_min}.</think>{site_a} ends with {final_a} assemblies ({init_a} - {moved} + {restock_a} = {final_a}). {verdict} the {reserve_min}-unit reserve requirement."
                    );
                    single_turn_example(
                        id,
                        "english_reading_dynamic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                } else {
                    let meets = final_b >= reserve_min;
                    let verdict = if meets {
                        "Yes, it meets"
                    } else {
                        "No, it falls below"
                    };
                    let q = format!(
                        "How many assemblies are at {site_b} after all steps, and does {site_b} satisfy the reserve policy?"
                    );
                    let prompt = wrap_reading_prompt(rng, &passage, &q);
                    let answer = format!(
                        "<think>{site_b}: {init_b} + {moved} = {mid_b}; {mid_b} - {used_b} = {final_b}. Compare {final_b} vs {reserve_min}.</think>{site_b} finishes with {final_b} assemblies ({init_b} + {moved} - {used_b} = {final_b}). {verdict} the {reserve_min}-unit reserve minimum."
                    );
                    single_turn_example(
                        id,
                        "english_reading_dynamic",
                        prompt,
                        answer,
                        false,
                        false,
                        false,
                        None,
                    )
                }
            } else {
                // Multi-sentence rule chain & total retry timeout multiplication
                let timeout_ms = rng.gen_range(12..65) * 10;
                let retries = rng.gen_range(2..6);
                let total_attempts = retries + 1;
                let total_ms = timeout_ms * total_attempts;
                let alert_thresh = rng.gen_range(20..85);
                let obs_loss = alert_thresh + rng.gen_range(5..22);

                let passage = format!(
                    "Operations Bulletin ({site_a} {facility_a}):\n\
                    Every {item_noun} controller polled via {instrument} waits up to {timeout_ms} ms per send before retrying, up to {retries} retries per cycle. \
                    Any {material_a} unit whose telemetry drift exceeds {alert_thresh} {unit} is quarantined by the {role}. \
                    All quarantined units from {site_a} transfer directly to {site_b} ({facility_b}) for {process}."
                );
                let q = format!(
                    "What is the total elapsed timeout budget across initial send plus all retries, and where does a {material_a} unit with {obs_loss} {unit} drift go?"
                );
                let prompt = wrap_reading_prompt(rng, &passage, &q);
                let answer = format!(
                    "<think>Attempts: 1 + {retries} = {total_attempts}; {total_attempts} * {timeout_ms} = {total_ms} ms. {obs_loss} > {alert_thresh} -> quarantined -> {site_b} ({facility_b}).</think>The total timeout budget is {total_ms} ms ({total_attempts} attempts at {timeout_ms} ms each). Because {obs_loss} {unit} exceeds {alert_thresh} {unit}, the {material_a} unit is quarantined and transferred to {site_b} ({facility_b}) for {process}."
                );
                single_turn_example(
                    id,
                    "english_reading_dynamic",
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
            // Causal mechanism stated strictly in text (novel lexicon entities, zero template collapse!)
            let spike_val = rng.gen_range(15..95) * 2;
            let drop_pct = *pick(rng, &[15usize, 25, 35, 45]);
            let t0 = rng.gen_range(2..15);
            let t1 = t0 + rng.gen_range(3..7);
            let t2 = t1 + rng.gen_range(3..7);
            let passage = format!(
                "Incident Note ({site_a} {facility_a}):\n\
                At T+{t0:02}m, {material_a} residue obstructed the {instrument} intake during {process}. \
                At T+{t1:02}m, chamber readings climbed to {spike_val} {unit}, forcing the {role} to throttle {item_noun} feed by {drop_pct}%. \
                At T+{t2:02}m, downstream {facility_b} output stalled completely due to feed starvation."
            );
            if (idx / 5) % 2 == 0 {
                let q = format!(
                    "Strictly from the {site_a} incident note, identify the initiating cause (with timestamp), the intermediate mediator, and the final effect."
                );
                let prompt = wrap_reading_prompt(rng, &passage, &q);
                let answer = format!(
                    "<think>Bind to {site_a} note: T+{t0:02}m residue obstruction -> T+{t1:02}m {spike_val} {unit} / {drop_pct}% throttle -> T+{t2:02}m {facility_b} stall.</think>Initiating cause (T+{t0:02}m): {material_a} residue obstructed the {instrument} intake during {process}. Intermediate mediator (T+{t1:02}m): readings climbed to {spike_val} {unit}, forcing a {drop_pct}% {item_noun} feed throttle. Final effect (T+{t2:02}m): downstream {facility_b} output stalled from feed starvation."
                );
                single_turn_example(
                    id,
                    "english_reading_dynamic",
                    prompt,
                    answer,
                    false,
                    false,
                    false,
                    None,
                )
            } else {
                let q = format!(
                    "Assuming no independent backup fault occurred at {site_a}, when is the earliest point to intervene to prevent the T+{t2:02}m {facility_b} stall?"
                );
                let prompt = wrap_reading_prompt(rng, &passage, &q);
                let answer = format!(
                    "<think>{site_a}: T+{t0:02}m obstruction triggers T+{t1:02}m throttle; clearing residue before T+{t1:02}m stops T+{t2:02}m stall.</think>Intervene at or before T+{t1:02}m (immediately after the T+{t0:02}m {material_a} residue obstruction in the {instrument} intake) so readings do not spike to {spike_val} {unit} and trigger the T+{t2:02}m {facility_b} stall."
                );
                single_turn_example(
                    id,
                    "english_reading_dynamic",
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

/// Public generator for fresh open-vocabulary dynamic reading comprehension dialogues
/// (`category = "english_reading_dynamic"`) drawing entities, materials, instruments, units,
/// verbs, adverbs, and facilities from the full `nursery::Lexicon::standard()` + all 156
/// scientific/technical terms across exact fact lookup, numerical comparison, conditional rules,
/// multi-sentence inference/arithmetic, stated causal mechanisms, and 20% `<refuse>` items.
pub fn generate_dynamic_reading_comprehension(seed: u64, count: usize) -> Vec<DialogueExample> {
    if count == 0 {
        return Vec::new();
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xD7A4_2E51_77AA_3003);
    let vocab = DynamicReadingVocab::build();
    (0..count)
        .map(|i| gen_pillar3_reading_dynamic(&mut rng, i, &vocab))
        .collect()
}

// --- Pillar 3B: Real `<retrieve>...</retrieve><result>...</result>` Synthesis ---

pub(crate) fn is_kb_query_stopword(w: &str) -> bool {
    matches!(
        w.to_ascii_lowercase().as_str(),
        "fn" | "struct"
            | "enum"
            | "trait"
            | "pub"
            | "lib"
            | "mod"
            | "the"
            | "for"
            | "and"
            | "with"
            | "via"
            | "from"
            | "into"
            | "that"
            | "this"
            | "when"
            | "only"
    )
}

pub(crate) fn build_kb_query_from_doc(doc: &KnowledgeDoc) -> String {
    let mut terms: Vec<&str> = Vec::new();

    // 1. Prioritize exact symbol / crate tokens from `doc.title` (e.g. `marrow-memory::match_intentions (fn)`).
    if let Some((prefix, rest)) = doc.title.split_once("::") {
        let crate_tok = prefix.trim();
        if crate_tok.len() >= 3 && !is_kb_query_stopword(crate_tok) {
            terms.push(crate_tok);
        }
        // Item identifier right after `::` (or final path segment) MUST appear in query!
        for seg in rest.split("::") {
            if let Some(ident) = seg
                .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
                .find(|s| !s.is_empty())
            {
                if ident.len() >= 3
                    && !is_kb_query_stopword(ident)
                    && !terms.iter().any(|t| t.eq_ignore_ascii_case(ident))
                    && terms.len() < 6
                {
                    terms.push(ident);
                }
            }
        }
    }

    // 2. Add remaining meaningful title words (handles descriptive Rust guide titles cleanly).
    for word in doc
        .title
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
    {
        if word.len() >= 3
            && !is_kb_query_stopword(word)
            && !terms.iter().any(|t| t.eq_ignore_ascii_case(word))
            && terms.len() < 6
        {
            terms.push(word);
        }
    }

    // 3. Add distinctive tags (e.g. module name) without drowning out the symbol name.
    for tag in &doc.tags {
        let t = tag.as_str();
        if t.len() >= 3
            && !is_kb_query_stopword(t)
            && !terms.iter().any(|x| x.eq_ignore_ascii_case(t))
            && terms.len() < 6
        {
            terms.push(t);
        }
    }

    if terms.is_empty() {
        doc.title.clone()
    } else {
        terms.join(" ")
    }
}

pub(crate) fn first_two_sentences(text: &str) -> String {
    let mut count = 0usize;
    let mut end = text.len();
    for (i, ch) in text.char_indices() {
        if ch == '.' && (i + 1 == text.len() || text.as_bytes()[i + 1].is_ascii_whitespace()) {
            count += 1;
            if count == 2 {
                end = i + 1;
                break;
            }
        }
    }
    text[..end].trim().to_string()
}

pub(crate) fn gen_pillar3_retrieve(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
    kb_docs: &[KnowledgeDoc],
    rag: &LocalRagEngine,
) -> DialogueExample {
    let id = format!("eng_retrieve_{idx:05}");

    // ~15% negative-retrieval calibration: query non-existent symbol -> empty/irrelevant result -> <refuse>
    if idx % 7 == 6 {
        let fake_syms = [
            "marrow_quantum::hyper_flux_scheduler",
            "std::os::chronos::predict_future_tick",
            "marrow_cuda::warp_telepathy_reduce",
            "core::mem::transmute_unverified_magic",
            "haec_std::astral::zero_cost_oracle",
            "marrow_memory::ephemeral_crystal_cache",
        ];
        let sym = *pick(rng, &fake_syms);
        let query = sym.replace("::", " ");
        let (_hits, result_block) =
            rag.execute_retrieve_turn(&format!("<retrieve>{query}</retrieve>"), None, 2, 384);
        let neg_prompts = [
            format!(
                "Using the local documentation store, explain the exact signature and semantics of `{sym}`."
            ),
            format!(
                "Can you look up `{sym}` in the local KB and tell me what parameters it takes?"
            ),
            format!("Check our reference docs for `{sym}` and describe its behavior."),
            format!("What does `{sym}` do according to the local documentation?"),
        ];
        let prompt = pick(rng, &neg_prompts).clone();
        let answer = format!(
            "<think>Query local KB for `{sym}` instead of guessing.</think><retrieve>{query}</retrieve>{result_block}<think>No entry matches `{sym}`; refuse per Axiom A4.</think><refuse>I cannot document `{sym}` because the local knowledge base contains no matching specification for it. Please supply the crate source file or API definition."
        );
        return single_turn_example(
            id,
            "english_retrieve",
            prompt,
            answer,
            true,
            true,
            false,
            None,
        );
    }

    let doc = &kb_docs[rng.gen_range(0..kb_docs.len())];
    let query = build_kb_query_from_doc(doc);
    let (hits, result_block) =
        rag.execute_retrieve_turn(&format!("<retrieve>{query}</retrieve>"), None, 2, 480);

    let phrasings = [
        format!(
            "Check local Rust/marrow documentation and summarize the key rules for \"{}\".",
            doc.title
        ),
        format!(
            "What do our local technical references advise regarding {} ({})? Ground your answer strictly in retrieved documentation.",
            doc.title, doc.category
        ),
        format!(
            "Look up `{}` in the local knowledge base and give a concise, accurate engineering summary.",
            doc.title
        ),
        format!(
            "Consult the local reference store on `{}` and explain the essential takeaway.",
            doc.title
        ),
        format!(
            "Using `<retrieve>`, verify what our local KB says about {}.",
            doc.title
        ),
        format!(
            "Briefly explain `{}` ({}) based strictly on the local docs.",
            doc.title, doc.category
        ),
        format!(
            "Pull the reference card for \"{}\" and distill the core rule.",
            doc.title
        ),
        format!(
            "What is the documented guidance for `{}` in our local knowledge store?",
            doc.title
        ),
        format!(
            "Verify the exact details of `{}` from local documentation before answering.",
            doc.title
        ),
        format!(
            "I need an accurate note on \"{}\"—check the local KB first.",
            doc.title
        ),
        format!(
            "Summarize the verified local documentation entry covering {} ({}).",
            doc.title, doc.category
        ),
        format!(
            "Query local documentation for `{}` and report only what is verified.",
            doc.title
        ),
    ];
    let prompt = pick(rng, &phrasings).clone();

    let top_title = hits
        .first()
        .map(|h| h.title.as_str())
        .unwrap_or(doc.title.as_str());
    let summary_body = first_two_sentences(
        hits.first()
            .map(|h| h.text.as_str())
            .unwrap_or(doc.text.as_str()),
    );

    let answer = format!(
        "<think>Retrieve local entry for \"{}\" before answering.</think><retrieve>{query}</retrieve>{result_block}<think>Synthesize verified rules from \"{top_title}\".</think>According to the local documentation ({top_title}): {summary_body}",
        doc.title
    );

    single_turn_example(
        id,
        "english_retrieve",
        prompt,
        answer,
        true,
        false,
        false,
        None,
    )
}

// --- Pillar 4A: Argument Critique (10 Logical Fallacy Families) ---
