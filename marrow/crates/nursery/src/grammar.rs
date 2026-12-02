use crate::lexicon::Lexicon;
use crate::scene::{CanonicalLf, EntityDesc, Mood, Quantifier, RelClause, SpatialRel};
use crate::world::{AgentRole, Color, Material, RoomKind, Shape, Size, Stage};
use anyhow::{Result, bail};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Structural & lexical held-out split tags enforced from day one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Split {
    TrainIid,
    Gen,
    Prod,
    Structural,
}

impl Split {
    pub fn as_str(self) -> &'static str {
        match self {
            Split::TrainIid => "train_iid",
            Split::Gen => "gen",
            Split::Prod => "prod",
            Split::Structural => "structural",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SemanticRole {
    Agent,
    Patient,
    Recipient,
    Location,
    Modifier,
    Predicate,
    TechnicalSlot,
}

impl SemanticRole {
    pub fn as_str(self) -> &'static str {
        match self {
            SemanticRole::Agent => "agent",
            SemanticRole::Patient => "patient",
            SemanticRole::Recipient => "recipient",
            SemanticRole::Location => "location",
            SemanticRole::Modifier => "modifier",
            SemanticRole::Predicate => "predicate",
            SemanticRole::TechnicalSlot => "tech_slot",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ConstructionId(pub u16);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConstructionSpec {
    pub id: ConstructionId,
    pub name: &'static str,
    pub stage: Stage,
    pub family: &'static str,
    pub structural_holdout: bool,
    pub template_hint: &'static str,
}

/// Deterministic 20% lexical-role holdout classifier (`sha256(lemma|role) % 5 == 0`)
/// over open-class argument/modifier roles (`Agent`, `Patient`, `Recipient`, `Location`,
/// `Modifier`, `TechnicalSlot`). Core world-primitive verb predicates (`SemanticRole::Predicate`)
/// are NOT held out across 100% of training (COGS Kim & Linzen 2020: every atomic action verb
/// must be grounded in at least one active/canonical construction, while open-class nouns,
/// modifiers, recipients, and 20% of syntactic constructions are strictly held out!).
pub fn is_lexical_role_holdout(lemma: &str, role: SemanticRole) -> bool {
    if role == SemanticRole::Predicate {
        return false;
    }
    if matches!(role, SemanticRole::Agent | SemanticRole::Recipient)
        && matches!(lemma, "child" | "parent" | "other")
    {
        return false;
    }
    let mut hasher = Sha256::new();
    hasher.update(b"quiddity-lex-role-split-v1:");
    hasher.update(lemma.as_bytes());
    hasher.update(b":");
    hasher.update(role.as_str().as_bytes());
    let digest = hasher.finalize();
    let val = u64::from_le_bytes(digest[0..8].try_into().unwrap());
    val % 5 == 0
}

/// Canonical split assignment from construction id, lexical-role pairs, clause depth, and step count.
pub fn classify_split(
    spec: &ConstructionSpec,
    lex_roles: &[(String, SemanticRole)],
    clause_depth: usize,
    chain_len: usize,
) -> Split {
    if spec.structural_holdout {
        return Split::Structural;
    }
    if clause_depth >= 2 || chain_len >= 3 {
        return Split::Prod;
    }
    if lex_roles
        .iter()
        .any(|(lemma, role)| is_lexical_role_holdout(lemma, *role))
    {
        return Split::Gen;
    }
    Split::TrainIid
}

/// Extract `(lemma, SemanticRole)` pairings from a `CanonicalLf` for split assignment.
pub fn extract_lexical_roles(lf: &CanonicalLf) -> Vec<(String, SemanticRole)> {
    let mut out = Vec::new();
    out.push((lf.predicate.clone(), SemanticRole::Predicate));
    if let Some(ag) = &lf.agent {
        out.push((ag.clone(), SemanticRole::Agent));
    }
    if let Some(rec) = &lf.recipient {
        out.push((rec.clone(), SemanticRole::Recipient));
    }
    if let Some(pat) = &lf.patient {
        collect_entity_roles(pat, SemanticRole::Patient, &mut out);
    }
    if let Some((_, loc)) = &lf.location {
        collect_entity_roles(loc, SemanticRole::Location, &mut out);
    }
    if let Some(sec) = &lf.secondary {
        collect_entity_roles(sec, SemanticRole::Patient, &mut out);
    }
    if let Some(m) = &lf.manner {
        out.push((m.clone(), SemanticRole::Modifier));
    }
    for (_, v) in &lf.tech_slots {
        out.push((v.clone(), SemanticRole::TechnicalSlot));
    }
    out
}

fn collect_entity_roles(
    desc: &EntityDesc,
    role: SemanticRole,
    out: &mut Vec<(String, SemanticRole)>,
) {
    out.push((desc.noun.clone(), role));
    // COGS-faithful lexical-role assignment: bind modifier holdouts to the parent argument's
    // SemanticRole (`Patient` vs `Location`) so every color/size/material is grounded in at
    // least one role during TrainIid while its held-out `(modifier, role)` pairing stays 100% Gen!
    if let Some(c) = desc.color {
        out.push((c.as_str().to_string(), role));
    }
    if let Some(s) = desc.size {
        out.push((s.as_str().to_string(), role));
    }
    if let Some(m) = desc.material {
        out.push((m.as_str().to_string(), role));
    }
    if let Some(rel) = &desc.rel_clause {
        match rel.as_ref() {
            RelClause::Spatial { anchor, .. } => {
                collect_entity_roles(anchor, SemanticRole::Location, out);
            }
            RelClause::ObjectRel { agent, verb } => {
                out.push((agent.clone(), SemanticRole::Agent));
                out.push((verb.clone(), SemanticRole::Predicate));
            }
        }
    }
}

pub fn lf_clause_depth(lf: &CanonicalLf) -> usize {
    let mut d = 0usize;
    if let Some(pat) = &lf.patient {
        d = d.max(entity_depth(pat));
    }
    if let Some((_, loc)) = &lf.location {
        d = d.max(entity_depth(loc));
    }
    if let Some(c) = &lf.cause {
        d = d.max(1 + lf_clause_depth(c));
    }
    if let Some(cond) = &lf.condition {
        d = d.max(1 + lf_clause_depth(cond));
    }
    if let Some(th) = &lf.then_clause {
        d = d.max(1 + lf_clause_depth(th));
    }
    d
}

fn entity_depth(desc: &EntityDesc) -> usize {
    match &desc.rel_clause {
        None => 0,
        Some(rc) => match rc.as_ref() {
            RelClause::Spatial { anchor, .. } => 1 + entity_depth(anchor),
            RelClause::ObjectRel { .. } => 1,
        },
    }
}

const PAST_VERBS: &[(&str, &str)] = &[
    ("push", "pushed"),
    ("take", "took"),
    ("open", "opened"),
    ("close", "closed"),
    ("give", "gave"),
    ("move", "moved"),
    ("drop", "dropped"),
    ("lift", "lifted"),
    ("hold", "held"),
    ("inspect", "inspected"),
    ("sort", "sorted"),
    ("count", "counted"),
    ("hide", "hid"),
    ("find", "found"),
    ("touch", "touched"),
    ("wash", "washed"),
    ("fix", "fixed"),
    ("pack", "packed"),
    ("stack", "stacked"),
    ("weigh", "weighed"),
];

const PRESENT_3SG_VERBS: &[(&str, &str)] = &[
    ("walk", "walks"),
    ("run", "runs"),
    ("jump", "jumps"),
    ("wait", "waits"),
    ("point", "points"),
    ("look", "looks"),
    ("sit", "sits"),
    ("stand", "stands"),
    ("rest", "rests"),
    ("sleep", "sleeps"),
    ("play", "plays"),
    ("listen", "listens"),
];

const NUMBER_WORDS: &[(&str, u32)] = &[
    ("one", 1),
    ("two", 2),
    ("three", 3),
    ("four", 4),
    ("five", 5),
    ("six", 6),
    ("seven", 7),
    ("eight", 8),
    ("nine", 9),
    ("ten", 10),
    ("twelve", 12),
];

pub fn to_past_tense(verb: &str) -> String {
    PAST_VERBS
        .iter()
        .find(|(base, _)| *base == verb)
        .map(|(_, p)| (*p).to_string())
        .unwrap_or_else(|| format!("{verb}ed"))
}

pub fn from_past_tense(past: &str) -> Option<String> {
    PAST_VERBS
        .iter()
        .find(|(_, p)| *p == past)
        .map(|(base, _)| (*base).to_string())
}

pub fn to_3sg(verb: &str) -> String {
    PRESENT_3SG_VERBS
        .iter()
        .find(|(base, _)| *base == verb)
        .map(|(_, p)| (*p).to_string())
        .unwrap_or_else(|| format!("{verb}s"))
}

pub fn from_3sg(v3: &str) -> Option<String> {
    PRESENT_3SG_VERBS
        .iter()
        .find(|(_, p)| *p == v3)
        .map(|(base, _)| (*base).to_string())
}

pub fn number_to_word(n: u32) -> String {
    NUMBER_WORDS
        .iter()
        .find(|(_, v)| *v == n)
        .map(|(w, _)| (*w).to_string())
        .unwrap_or_else(|| n.to_string())
}

pub fn word_to_number(w: &str) -> Option<u32> {
    NUMBER_WORDS
        .iter()
        .find(|(word, _)| *word == w)
        .map(|(_, v)| *v)
        .or_else(|| w.parse::<u32>().ok())
}

/// Full catalog of 96 distinct grammatical constructions spanning Stages 0–5.
/// Exactly 20 constructions (~20.8%) are marked `structural_holdout: true`.
pub const CONSTRUCTIONS: &[ConstructionSpec] = &[
    // Stage 0 — Birth / Holophrases (8)
    ConstructionSpec {
        id: ConstructionId(0),
        name: "s0_noun_holo",
        stage: Stage::Birth,
        family: "holophrase",
        structural_holdout: false,
        template_hint: "<noun>",
    },
    ConstructionSpec {
        id: ConstructionId(1),
        name: "s0_color_holo",
        stage: Stage::Birth,
        family: "holophrase",
        structural_holdout: false,
        template_hint: "<color>",
    },
    ConstructionSpec {
        id: ConstructionId(2),
        name: "s0_action_holo",
        stage: Stage::Birth,
        family: "holophrase",
        structural_holdout: false,
        template_hint: "<verb>",
    },
    ConstructionSpec {
        id: ConstructionId(3),
        name: "s0_room_holo",
        stage: Stage::Birth,
        family: "holophrase",
        structural_holdout: false,
        template_hint: "<room>",
    },
    ConstructionSpec {
        id: ConstructionId(4),
        name: "s0_look_exclaim",
        stage: Stage::Birth,
        family: "holophrase",
        structural_holdout: false,
        template_hint: "look!",
    },
    ConstructionSpec {
        id: ConstructionId(5),
        name: "s0_neg_holo",
        stage: Stage::Birth,
        family: "holophrase",
        structural_holdout: false,
        template_hint: "no",
    },
    ConstructionSpec {
        id: ConstructionId(6),
        name: "s0_more_holo",
        stage: Stage::Birth,
        family: "holophrase",
        structural_holdout: false,
        template_hint: "more",
    },
    ConstructionSpec {
        id: ConstructionId(7),
        name: "s0_gone_holo",
        stage: Stage::Birth,
        family: "holophrase",
        structural_holdout: false,
        template_hint: "gone",
    },
    // Stage 1 — Infancy / Two-word pivot & cross-situational naming (14)
    ConstructionSpec {
        id: ConstructionId(8),
        name: "s1_color_noun",
        stage: Stage::Infancy,
        family: "two_word_mod",
        structural_holdout: false,
        template_hint: "<color> <noun>",
    },
    ConstructionSpec {
        id: ConstructionId(9),
        name: "s1_size_noun",
        stage: Stage::Infancy,
        family: "two_word_mod",
        structural_holdout: false,
        template_hint: "<size> <noun>",
    },
    ConstructionSpec {
        id: ConstructionId(10),
        name: "s1_shape_noun",
        stage: Stage::Infancy,
        family: "two_word_mod",
        structural_holdout: false,
        template_hint: "<shape> <noun>",
    },
    ConstructionSpec {
        id: ConstructionId(11),
        name: "s1_material_noun",
        stage: Stage::Infancy,
        family: "two_word_mod",
        structural_holdout: false,
        template_hint: "<material> <noun>",
    },
    ConstructionSpec {
        id: ConstructionId(12),
        name: "s1_verb_noun",
        stage: Stage::Infancy,
        family: "two_word_act",
        structural_holdout: false,
        template_hint: "<verb> <noun>",
    },
    ConstructionSpec {
        id: ConstructionId(13),
        name: "s1_agent_verb",
        stage: Stage::Infancy,
        family: "two_word_act",
        structural_holdout: false,
        template_hint: "<agent> <verb>s",
    },
    ConstructionSpec {
        id: ConstructionId(14),
        name: "s1_see_noun",
        stage: Stage::Infancy,
        family: "pivot",
        structural_holdout: false,
        template_hint: "see <noun>",
    },
    ConstructionSpec {
        id: ConstructionId(15),
        name: "s1_more_noun",
        stage: Stage::Infancy,
        family: "pivot",
        structural_holdout: false,
        template_hint: "more <noun>",
    },
    ConstructionSpec {
        id: ConstructionId(16),
        name: "s1_noun_gone",
        stage: Stage::Infancy,
        family: "pivot",
        structural_holdout: false,
        template_hint: "<noun> gone",
    },
    ConstructionSpec {
        id: ConstructionId(17),
        name: "s1_no_noun",
        stage: Stage::Infancy,
        family: "pivot",
        structural_holdout: false,
        template_hint: "no <noun>",
    },
    ConstructionSpec {
        id: ConstructionId(18),
        name: "s1_noun_here",
        stage: Stage::Infancy,
        family: "deictic",
        structural_holdout: false,
        template_hint: "<noun> here",
    },
    ConstructionSpec {
        id: ConstructionId(19),
        name: "s1_noun_there",
        stage: Stage::Infancy,
        family: "deictic",
        structural_holdout: false,
        template_hint: "<noun> there",
    },
    ConstructionSpec {
        id: ConstructionId(20),
        name: "s1_count_noun",
        stage: Stage::Infancy,
        family: "quantity",
        structural_holdout: false,
        template_hint: "<number> <noun>",
    },
    ConstructionSpec {
        id: ConstructionId(21),
        name: "s1_noun_state",
        stage: Stage::Infancy,
        family: "state",
        structural_holdout: false,
        template_hint: "<noun> <open|closed>",
    },
    // Stage 2 — Childhood / Item-based constructions (22)
    ConstructionSpec {
        id: ConstructionId(22),
        name: "s2_ostension_this",
        stage: Stage::Childhood,
        family: "ostension",
        structural_holdout: false,
        template_hint: "this is the <NP>",
    },
    ConstructionSpec {
        id: ConstructionId(23),
        name: "s2_ostension_here",
        stage: Stage::Childhood,
        family: "ostension",
        structural_holdout: false,
        template_hint: "here is the <NP>",
    },
    ConstructionSpec {
        id: ConstructionId(24),
        name: "s2_locative_in",
        stage: Stage::Childhood,
        family: "locative",
        structural_holdout: false,
        template_hint: "the <NP> is in the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(25),
        name: "s2_locative_on",
        stage: Stage::Childhood,
        family: "locative",
        structural_holdout: false,
        template_hint: "the <NP> is on the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(26),
        name: "s2_locative_beside",
        stage: Stage::Childhood,
        family: "locative",
        structural_holdout: false,
        template_hint: "the <NP> is beside the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(27),
        name: "s2_locative_under",
        stage: Stage::Childhood,
        family: "locative",
        structural_holdout: false,
        template_hint: "the <NP> is under the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(28),
        name: "s2_imp_push",
        stage: Stage::Childhood,
        family: "imperative",
        structural_holdout: false,
        template_hint: "push the <NP>",
    },
    ConstructionSpec {
        id: ConstructionId(29),
        name: "s2_imp_take",
        stage: Stage::Childhood,
        family: "imperative",
        structural_holdout: false,
        template_hint: "take the <NP>",
    },
    ConstructionSpec {
        id: ConstructionId(30),
        name: "s2_imp_open",
        stage: Stage::Childhood,
        family: "imperative",
        structural_holdout: false,
        template_hint: "open the <NP>",
    },
    ConstructionSpec {
        id: ConstructionId(31),
        name: "s2_imp_close",
        stage: Stage::Childhood,
        family: "imperative",
        structural_holdout: false,
        template_hint: "close the <NP>",
    },
    ConstructionSpec {
        id: ConstructionId(32),
        name: "s2_put_in",
        stage: Stage::Childhood,
        family: "caused_motion",
        structural_holdout: false,
        template_hint: "put the <NP> in the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(33),
        name: "s2_put_on",
        stage: Stage::Childhood,
        family: "caused_motion",
        structural_holdout: false,
        template_hint: "put the <NP> on the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(34),
        name: "s2_imp_give_to",
        stage: Stage::Childhood,
        family: "dative",
        structural_holdout: false,
        template_hint: "give the <NP> to the <agent>",
    },
    ConstructionSpec {
        id: ConstructionId(35),
        name: "s2_imp_give_do",
        stage: Stage::Childhood,
        family: "dative",
        structural_holdout: true,
        template_hint: "give the <agent> the <NP>",
    },
    ConstructionSpec {
        id: ConstructionId(36),
        name: "s2_go_room",
        stage: Stage::Childhood,
        family: "motion",
        structural_holdout: false,
        template_hint: "go to the <room>",
    },
    ConstructionSpec {
        id: ConstructionId(37),
        name: "s2_causal_because",
        stage: Stage::Childhood,
        family: "causal",
        structural_holdout: false,
        template_hint: "the <NP> is <state> because the <agent> <verbed> the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(38),
        name: "s2_comparative_size",
        stage: Stage::Childhood,
        family: "comparative",
        structural_holdout: false,
        template_hint: "the <NP> is bigger than the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(39),
        name: "s2_comparative_weight",
        stage: Stage::Childhood,
        family: "comparative",
        structural_holdout: true,
        template_hint: "the <NP> is heavier than the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(40),
        name: "s2_possession",
        stage: Stage::Childhood,
        family: "possession",
        structural_holdout: false,
        template_hint: "the <agent> has the <NP>",
    },
    ConstructionSpec {
        id: ConstructionId(41),
        name: "s2_neg_state",
        stage: Stage::Childhood,
        family: "negation",
        structural_holdout: false,
        template_hint: "the <NP> is not <state>",
    },
    ConstructionSpec {
        id: ConstructionId(42),
        name: "s2_wh_where",
        stage: Stage::Childhood,
        family: "question",
        structural_holdout: false,
        template_hint: "where is the <NP>?",
    },
    ConstructionSpec {
        id: ConstructionId(43),
        name: "s2_wh_what_in",
        stage: Stage::Childhood,
        family: "question",
        structural_holdout: false,
        template_hint: "what is in the <NP>?",
    },
    // Stage 3 — School age / Compositional syntax, quantifiers, pragmatics, machines (28)
    ConstructionSpec {
        id: ConstructionId(44),
        name: "s3_active_trans",
        stage: Stage::SchoolAge,
        family: "voice",
        structural_holdout: false,
        template_hint: "the <agent> <verbed> the <NP>",
    },
    ConstructionSpec {
        id: ConstructionId(45),
        name: "s3_passive_trans",
        stage: Stage::SchoolAge,
        family: "voice",
        structural_holdout: true,
        template_hint: "the <NP> was <verbed> by the <agent>",
    },
    ConstructionSpec {
        id: ConstructionId(46),
        name: "s3_prep_dative",
        stage: Stage::SchoolAge,
        family: "dative",
        structural_holdout: false,
        template_hint: "the <agent> gave the <NP> to the <recip>",
    },
    ConstructionSpec {
        id: ConstructionId(47),
        name: "s3_double_obj_dative",
        stage: Stage::SchoolAge,
        family: "dative",
        structural_holdout: true,
        template_hint: "the <agent> gave the <recip> the <NP>",
    },
    ConstructionSpec {
        id: ConstructionId(48),
        name: "s3_subj_rel_imp",
        stage: Stage::SchoolAge,
        family: "relative",
        structural_holdout: false,
        template_hint: "take the <NP> that is <rel> the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(49),
        name: "s3_subj_rel_decl",
        stage: Stage::SchoolAge,
        family: "relative",
        structural_holdout: true,
        template_hint: "the <NP> that is <rel> the <NP2> is <state>",
    },
    ConstructionSpec {
        id: ConstructionId(50),
        name: "s3_obj_rel_imp",
        stage: Stage::SchoolAge,
        family: "relative",
        structural_holdout: true,
        template_hint: "take the <NP> that the <agent> <verbed>",
    },
    ConstructionSpec {
        id: ConstructionId(51),
        name: "s3_nested_rel_put",
        stage: Stage::SchoolAge,
        family: "relative",
        structural_holdout: true,
        template_hint: "put the <NP> that is <r1> the <NP2> in the <NP3> that is <r2> the <NP4>",
    },
    ConstructionSpec {
        id: ConstructionId(52),
        name: "s3_univ_quant",
        stage: Stage::SchoolAge,
        family: "quantifier",
        structural_holdout: false,
        template_hint: "every <NP> is <rel> the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(53),
        name: "s3_exist_quant",
        stage: Stage::SchoolAge,
        family: "quantifier",
        structural_holdout: false,
        template_hint: "some <NP> is <rel> the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(54),
        name: "s3_neg_univ_quant",
        stage: Stage::SchoolAge,
        family: "quantifier",
        structural_holdout: true,
        template_hint: "not every <NP> is <color>",
    },
    ConstructionSpec {
        id: ConstructionId(55),
        name: "s3_zero_quant",
        stage: Stage::SchoolAge,
        family: "quantifier",
        structural_holdout: true,
        template_hint: "no <NP> is <rel> the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(56),
        name: "s3_cond_if_then",
        stage: Stage::SchoolAge,
        family: "conditional",
        structural_holdout: true,
        template_hint: "if the <NP> is <state> then <verb> the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(57),
        name: "s3_gscan_manner",
        stage: Stage::SchoolAge,
        family: "gscan",
        structural_holdout: false,
        template_hint: "push the <NP> <manner>",
    },
    ConstructionSpec {
        id: ConstructionId(58),
        name: "s3_gscan_after",
        stage: Stage::SchoolAge,
        family: "gscan",
        structural_holdout: true,
        template_hint: "push the <NP> <manner> after taking the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(59),
        name: "s3_gscan_first_then",
        stage: Stage::SchoolAge,
        family: "gscan",
        structural_holdout: false,
        template_hint: "first take the <NP> then put it in the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(60),
        name: "s3_gscan_carry_room",
        stage: Stage::SchoolAge,
        family: "gscan",
        structural_holdout: false,
        template_hint: "carry the <NP> <manner> to the <room>",
    },
    ConstructionSpec {
        id: ConstructionId(61),
        name: "s3_prag_request",
        stage: Stage::SchoolAge,
        family: "pragmatics",
        structural_holdout: false,
        template_hint: "please give the <NP> to the <recip>",
    },
    ConstructionSpec {
        id: ConstructionId(62),
        name: "s3_prag_refuse_locked",
        stage: Stage::SchoolAge,
        family: "pragmatics",
        structural_holdout: false,
        template_hint: "i cannot open the <NP> because it is locked",
    },
    ConstructionSpec {
        id: ConstructionId(63),
        name: "s3_prag_idk_where",
        stage: Stage::SchoolAge,
        family: "pragmatics",
        structural_holdout: false,
        template_hint: "i do not know where the <NP> is",
    },
    ConstructionSpec {
        id: ConstructionId(64),
        name: "s3_prag_clarify",
        stage: Stage::SchoolAge,
        family: "pragmatics",
        structural_holdout: true,
        template_hint: "do you mean the <NP> or the <NP2>?",
    },
    ConstructionSpec {
        id: ConstructionId(65),
        name: "s3_tom_thinks",
        stage: Stage::SchoolAge,
        family: "epistemic",
        structural_holdout: true,
        template_hint: "the <agent> thinks the <NP> is <rel> the <NP2>",
    },
    ConstructionSpec {
        id: ConstructionId(66),
        name: "s3_tom_knows",
        stage: Stage::SchoolAge,
        family: "epistemic",
        structural_holdout: false,
        template_hint: "the <agent> knows the <NP> is <state>",
    },
    ConstructionSpec {
        id: ConstructionId(67),
        name: "s3_machine_run",
        stage: Stage::SchoolAge,
        family: "machine",
        structural_holdout: false,
        template_hint: "run the <machine> on the <NP>",
    },
    ConstructionSpec {
        id: ConstructionId(68),
        name: "s3_machine_spec",
        stage: Stage::SchoolAge,
        family: "machine",
        structural_holdout: false,
        template_hint: "the <machine> orders <noun> by <attr>",
    },
    ConstructionSpec {
        id: ConstructionId(69),
        name: "s3_yes_no_q",
        stage: Stage::SchoolAge,
        family: "question",
        structural_holdout: false,
        template_hint: "is the <NP> <rel> the <NP2>?",
    },
    ConstructionSpec {
        id: ConstructionId(70),
        name: "s3_neg_imp",
        stage: Stage::SchoolAge,
        family: "negation",
        structural_holdout: true,
        template_hint: "do not <verb> the <NP>",
    },
    ConstructionSpec {
        id: ConstructionId(71),
        name: "s3_fast_map",
        stage: Stage::SchoolAge,
        family: "fast_mapping",
        structural_holdout: false,
        template_hint: "this novel object is called a <nonce>",
    },
    // Stage 4–5 — Adolescence & Adulthood / Technical English (24)
    ConstructionSpec {
        id: ConstructionId(72),
        name: "s4_fn_sig",
        stage: Stage::Adolescence,
        family: "rust_types",
        structural_holdout: false,
        template_hint: "function <fn> takes <in> and returns <out>",
    },
    ConstructionSpec {
        id: ConstructionId(73),
        name: "s4_struct_fields",
        stage: Stage::Adolescence,
        family: "rust_types",
        structural_holdout: false,
        template_hint: "struct <name> has fields <f1> and <f2>",
    },
    ConstructionSpec {
        id: ConstructionId(74),
        name: "s4_enum_variants",
        stage: Stage::Adolescence,
        family: "rust_types",
        structural_holdout: false,
        template_hint: "enum <name> has variants <v1> and <v2>",
    },
    ConstructionSpec {
        id: ConstructionId(75),
        name: "s4_borrow_immut",
        stage: Stage::Adolescence,
        family: "rust_borrow",
        structural_holdout: false,
        template_hint: "function <fn> borrows <var> immutably to preserve ownership",
    },
    ConstructionSpec {
        id: ConstructionId(76),
        name: "s4_borrow_mut",
        stage: Stage::Adolescence,
        family: "rust_borrow",
        structural_holdout: true,
        template_hint: "mutable reference to <var> updates <field> in place",
    },
    ConstructionSpec {
        id: ConstructionId(77),
        name: "s4_option_return",
        stage: Stage::Adolescence,
        family: "rust_types",
        structural_holdout: false,
        template_hint: "lookup <fn> returns option when <key> is absent",
    },
    ConstructionSpec {
        id: ConstructionId(78),
        name: "s4_result_match",
        stage: Stage::Adolescence,
        family: "rust_types",
        structural_holdout: false,
        template_hint: "match on <expr> handles ok and err explicitly",
    },
    ConstructionSpec {
        id: ConstructionId(79),
        name: "s4_trait_bound",
        stage: Stage::Adolescence,
        family: "rust_types",
        structural_holdout: true,
        template_hint: "type <ty> implements <trait> for <op>",
    },
    ConstructionSpec {
        id: ConstructionId(80),
        name: "s4_err_moved",
        stage: Stage::Adolescence,
        family: "rust_diag",
        structural_holdout: false,
        template_hint: "compiler error moved value <var> used after move",
    },
    ConstructionSpec {
        id: ConstructionId(81),
        name: "s4_err_type_mismatch",
        stage: Stage::Adolescence,
        family: "rust_diag",
        structural_holdout: false,
        template_hint: "type mismatch expected <exp> found <got>",
    },
    ConstructionSpec {
        id: ConstructionId(82),
        name: "s4_prop_test",
        stage: Stage::Adolescence,
        family: "rust_verify",
        structural_holdout: false,
        template_hint: "property test checks <inv> for every <input>",
    },
    ConstructionSpec {
        id: ConstructionId(83),
        name: "s4_edge_failure",
        stage: Stage::Adolescence,
        family: "rust_diag",
        structural_holdout: true,
        template_hint: "test failed on <edge> because <cause>",
    },
    ConstructionSpec {
        id: ConstructionId(84),
        name: "s4_self_repair",
        stage: Stage::Adolescence,
        family: "rust_verify",
        structural_holdout: false,
        template_hint: "repair <fn> by changing <bug> to <fix>",
    },
    ConstructionSpec {
        id: ConstructionId(85),
        name: "s4_complexity",
        stage: Stage::Adolescence,
        family: "algorithms",
        structural_holdout: false,
        template_hint: "algorithm <alg> runs in <bound> time",
    },
    ConstructionSpec {
        id: ConstructionId(86),
        name: "s4_recursion_base",
        stage: Stage::Adolescence,
        family: "algorithms",
        structural_holdout: false,
        template_hint: "recursive <fn> stops at base case <base>",
    },
    ConstructionSpec {
        id: ConstructionId(87),
        name: "s4_loop_invariant",
        stage: Stage::Adolescence,
        family: "algorithms",
        structural_holdout: true,
        template_hint: "loop invariant ensures <inv> before <idx>",
    },
    ConstructionSpec {
        id: ConstructionId(88),
        name: "s4_impl_intention",
        stage: Stage::Adolescence,
        family: "self_control",
        structural_holdout: true,
        template_hint: "when <trigger> i stop and <rule>",
    },
    ConstructionSpec {
        id: ConstructionId(89),
        name: "s4_falsifier_cex",
        stage: Stage::Adolescence,
        family: "rust_verify",
        structural_holdout: false,
        template_hint: "falsifier found input <inp> breaking <prop>",
    },
    ConstructionSpec {
        id: ConstructionId(90),
        name: "s5_dusk_distill",
        stage: Stage::Adulthood,
        family: "memory",
        structural_holdout: false,
        template_hint: "dusk distilled <count> episodes into concept <concept>",
    },
    ConstructionSpec {
        id: ConstructionId(91),
        name: "s5_machine_rust",
        stage: Stage::Adulthood,
        family: "rust_verify",
        structural_holdout: false,
        template_hint: "machine <machine> implements pure function <fn>",
    },
    ConstructionSpec {
        id: ConstructionId(92),
        name: "s5_slice_filter",
        stage: Stage::Adulthood,
        family: "algorithms",
        structural_holdout: false,
        template_hint: "filter keeps items where <pred> holds",
    },
    ConstructionSpec {
        id: ConstructionId(93),
        name: "s5_fold_accum",
        stage: Stage::Adulthood,
        family: "algorithms",
        structural_holdout: false,
        template_hint: "fold accumulates <acc> starting from <seed>",
    },
    ConstructionSpec {
        id: ConstructionId(94),
        name: "s5_wasm_sandbox",
        stage: Stage::Adulthood,
        family: "cradle",
        structural_holdout: false,
        template_hint: "wasm module <name> runs with zero imports and bounded fuel",
    },
    ConstructionSpec {
        id: ConstructionId(95),
        name: "s5_verify_verdict",
        stage: Stage::Adulthood,
        family: "rust_verify",
        structural_holdout: true,
        template_hint: "skill <name> passed all property tests on held-out <family>",
    },
];

pub fn format_np(desc: &EntityDesc) -> String {
    let mut toks = Vec::new();
    if let Some(sz) = desc.size {
        toks.push(sz.as_str().to_string());
    }
    if let Some(c) = desc.color {
        toks.push(c.as_str().to_string());
    }
    if let Some(m) = desc.material {
        toks.push(m.as_str().to_string());
    }
    if let Some(sh) = desc.shape {
        toks.push(sh.as_str().to_string());
    }
    toks.push(desc.noun.clone());
    if let Some(rc) = &desc.rel_clause {
        match rc.as_ref() {
            RelClause::Spatial { rel, anchor } => {
                toks.push("that".to_string());
                toks.push("is".to_string());
                toks.push(rel.as_str().to_string());
                toks.push("the".to_string());
                toks.push(format_np(anchor));
            }
            RelClause::ObjectRel { agent, verb } => {
                toks.push("that".to_string());
                toks.push("the".to_string());
                toks.push(agent.clone());
                toks.push(to_past_tense(verb));
            }
        }
    }
    toks.join(" ")
}

/// Compositional NP parser supporting modifiers (`size`, `color`, `material`, `shape`),
/// head nouns, and nested subject/object relative clauses.
pub fn parse_np_tokens(raw_tokens: &[&str]) -> Option<EntityDesc> {
    if raw_tokens.is_empty() {
        return None;
    }
    let tokens = if matches!(raw_tokens[0], "the" | "a" | "an") {
        &raw_tokens[1..]
    } else {
        raw_tokens
    };
    if tokens.is_empty() {
        return None;
    }

    let (head_slice, rel_clause) = if let Some(that_idx) = tokens.iter().position(|&t| t == "that")
    {
        let rc_toks = &tokens[that_idx + 1..];
        let rc = if rc_toks.len() >= 3 && rc_toks[0] == "is" {
            let rel = SpatialRel::from_str_opt(rc_toks[1])?;
            let anchor = parse_np_tokens(&rc_toks[2..])?;
            RelClause::Spatial { rel, anchor }
        } else if rc_toks.len() == 3 && rc_toks[0] == "the" {
            let agent = rc_toks[1].to_string();
            let verb = from_past_tense(rc_toks[2])?;
            RelClause::ObjectRel { agent, verb }
        } else {
            return None;
        };
        (&tokens[..that_idx], Some(Box::new(rc)))
    } else {
        (tokens, None)
    };

    if head_slice.is_empty() {
        return None;
    }
    let noun = (*head_slice.last()?).to_string();
    let mods = &head_slice[..head_slice.len() - 1];
    let mut size = None;
    let mut color = None;
    let mut material = None;
    let mut shape = None;

    for &m in mods {
        if size.is_none() {
            if let Some(sz) = Size::from_str_opt(m) {
                size = Some(sz);
                continue;
            }
        }
        if color.is_none() {
            if let Some(c) = Color::from_str_opt(m) {
                color = Some(c);
                continue;
            }
        }
        if material.is_none() {
            if let Some(mat) = Material::from_str_opt(m) {
                material = Some(mat);
                continue;
            }
        }
        if shape.is_none() {
            if let Some(sh) = Shape::from_str_opt(m) {
                shape = Some(sh);
                continue;
            }
        }
        return None;
    }

    Some(EntityDesc {
        noun,
        size,
        color,
        material,
        shape,
        count: None,
        rel_clause,
    })
}

fn slot_val<'a>(lf: &'a CanonicalLf, key: &str) -> Result<&'a str> {
    lf.tech_slots
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("missing tech_slot `{key}`"))
}

#[derive(Debug, Clone)]
pub struct ParentGrammar {
    pub lexicon: Lexicon,
    pub constructions: Vec<ConstructionSpec>,
}

impl Default for ParentGrammar {
    fn default() -> Self {
        Self::new()
    }
}

impl ParentGrammar {
    pub fn new() -> Self {
        Self {
            lexicon: Lexicon::standard(),
            constructions: CONSTRUCTIONS.to_vec(),
        }
    }

    pub fn construction_count(&self) -> usize {
        self.constructions.len()
    }

    pub fn construction(&self, id: ConstructionId) -> Option<&ConstructionSpec> {
        self.constructions.get(id.0 as usize)
    }

    pub fn constructions_for_stage(&self, stage: Stage) -> Vec<&ConstructionSpec> {
        self.constructions
            .iter()
            .filter(|c| c.stage <= stage)
            .collect()
    }

    pub fn structural_holdout_constructions(&self) -> Vec<&ConstructionSpec> {
        self.constructions
            .iter()
            .filter(|c| c.structural_holdout)
            .collect()
    }

    /// Generate a grammatical English surface utterance from `(construction_id, CanonicalLf)`.
    pub fn verbalize(&self, cid: ConstructionId, lf: &CanonicalLf) -> Result<String> {
        fn pat(opt: &Option<EntityDesc>) -> Result<&EntityDesc> {
            opt.as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing patient"))
        }
        fn ag(opt: &Option<String>) -> Result<&str> {
            opt.as_deref()
                .ok_or_else(|| anyhow::anyhow!("missing agent"))
        }
        fn prop(opt: &Option<String>) -> Result<&str> {
            opt.as_deref()
                .ok_or_else(|| anyhow::anyhow!("missing property"))
        }

        let s = match cid.0 {
            0 => pat(&lf.patient)?.noun.clone(),
            1 => prop(&lf.property)?.to_string(),
            2 => lf.predicate.clone(),
            3 => lf
                .room
                .ok_or_else(|| anyhow::anyhow!("missing room"))?
                .as_str()
                .to_string(),
            4 => "look!".to_string(),
            5 => "no".to_string(),
            6 => "more".to_string(),
            7 => "gone".to_string(),
            8..=11 => format_np(pat(&lf.patient)?),
            12 => format!("{} {}", lf.predicate, pat(&lf.patient)?.noun),
            13 => format!("{} {}", ag(&lf.agent)?, to_3sg(&lf.predicate)),
            14 => format!("see {}", pat(&lf.patient)?.noun),
            15 => format!("more {}", pat(&lf.patient)?.noun),
            16 => format!("{} gone", pat(&lf.patient)?.noun),
            17 => format!("no {}", pat(&lf.patient)?.noun),
            18 => format!("{} here", pat(&lf.patient)?.noun),
            19 => format!("{} there", pat(&lf.patient)?.noun),
            20 => {
                let n = lf.count.ok_or_else(|| anyhow::anyhow!("missing count"))?;
                format!("{} {}", number_to_word(n), pat(&lf.patient)?.noun)
            }
            21 => format!("{} {}", pat(&lf.patient)?.noun, prop(&lf.property)?),
            22 => format!("this is the {}", format_np(pat(&lf.patient)?)),
            23 => format!("here is the {}", format_np(pat(&lf.patient)?)),
            24..=27 => {
                let (rel, anchor) = lf
                    .location
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing location"))?;
                format!(
                    "the {} is {} the {}",
                    format_np(pat(&lf.patient)?),
                    rel.as_str(),
                    format_np(anchor)
                )
            }
            28..=31 => format!("{} the {}", lf.predicate, format_np(pat(&lf.patient)?)),
            32 => {
                let (_, anchor) = lf
                    .location
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing container"))?;
                format!(
                    "put the {} in the {}",
                    format_np(pat(&lf.patient)?),
                    format_np(anchor)
                )
            }
            33 => {
                let (_, anchor) = lf
                    .location
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing surface"))?;
                format!(
                    "put the {} on the {}",
                    format_np(pat(&lf.patient)?),
                    format_np(anchor)
                )
            }
            34 => format!(
                "give the {} to the {}",
                format_np(pat(&lf.patient)?),
                ag(&lf.recipient)?
            ),
            35 => format!(
                "give the {} the {}",
                ag(&lf.recipient)?,
                format_np(pat(&lf.patient)?)
            ),
            36 => format!(
                "go to the {}",
                lf.room
                    .ok_or_else(|| anyhow::anyhow!("missing room"))?
                    .as_str()
            ),
            37 => {
                let cause = lf
                    .cause
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing cause"))?;
                format!(
                    "the {} is {} because the {} {} the {}",
                    format_np(pat(&lf.patient)?),
                    prop(&lf.property)?,
                    ag(&cause.agent)?,
                    to_past_tense(&cause.predicate),
                    format_np(pat(&cause.patient)?)
                )
            }
            38 => format!(
                "the {} is bigger than the {}",
                format_np(pat(&lf.patient)?),
                format_np(pat(&lf.secondary)?)
            ),
            39 => format!(
                "the {} is heavier than the {}",
                format_np(pat(&lf.patient)?),
                format_np(pat(&lf.secondary)?)
            ),
            40 => format!(
                "the {} has the {}",
                ag(&lf.agent)?,
                format_np(pat(&lf.patient)?)
            ),
            41 => format!(
                "the {} is not {}",
                format_np(pat(&lf.patient)?),
                prop(&lf.property)?
            ),
            42 => format!("where is the {}?", format_np(pat(&lf.patient)?)),
            43 => format!("what is in the {}?", format_np(pat(&lf.patient)?)),
            44 => format!(
                "the {} {} the {}",
                ag(&lf.agent)?,
                to_past_tense(&lf.predicate),
                format_np(pat(&lf.patient)?)
            ),
            45 => format!(
                "the {} was {} by the {}",
                format_np(pat(&lf.patient)?),
                to_past_tense(&lf.predicate),
                ag(&lf.agent)?
            ),
            46 => format!(
                "the {} gave the {} to the {}",
                ag(&lf.agent)?,
                format_np(pat(&lf.patient)?),
                ag(&lf.recipient)?
            ),
            47 => format!(
                "the {} gave the {} the {}",
                ag(&lf.agent)?,
                ag(&lf.recipient)?,
                format_np(pat(&lf.patient)?)
            ),
            48 => format!("take the {}", format_np(pat(&lf.patient)?)),
            49 => format!(
                "the {} is {}",
                format_np(pat(&lf.patient)?),
                prop(&lf.property)?
            ),
            50 => format!("take the {}", format_np(pat(&lf.patient)?)),
            51 => {
                let (_, anchor) = lf
                    .location
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing location"))?;
                format!(
                    "put the {} in the {}",
                    format_np(pat(&lf.patient)?),
                    format_np(anchor)
                )
            }
            52 => {
                let (rel, anchor) = lf
                    .location
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing location"))?;
                format!(
                    "every {} is {} the {}",
                    format_np(pat(&lf.patient)?),
                    rel.as_str(),
                    format_np(anchor)
                )
            }
            53 => {
                let (rel, anchor) = lf
                    .location
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing location"))?;
                format!(
                    "some {} is {} the {}",
                    format_np(pat(&lf.patient)?),
                    rel.as_str(),
                    format_np(anchor)
                )
            }
            54 => format!(
                "not every {} is {}",
                format_np(pat(&lf.patient)?),
                prop(&lf.property)?
            ),
            55 => {
                let (rel, anchor) = lf
                    .location
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing location"))?;
                format!(
                    "no {} is {} the {}",
                    format_np(pat(&lf.patient)?),
                    rel.as_str(),
                    format_np(anchor)
                )
            }
            56 => {
                let cond = lf
                    .condition
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing condition"))?;
                let th = lf
                    .then_clause
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing then_clause"))?;
                format!(
                    "if the {} is {} then {} the {}",
                    format_np(pat(&cond.patient)?),
                    prop(&cond.property)?,
                    th.predicate,
                    format_np(pat(&th.patient)?)
                )
            }
            57 => format!(
                "push the {} {}",
                format_np(pat(&lf.patient)?),
                lf.manner
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("missing manner"))?
            ),
            58 => format!(
                "push the {} {} after taking the {}",
                format_np(pat(&lf.patient)?),
                lf.manner
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("missing manner"))?,
                format_np(pat(&lf.secondary)?)
            ),
            59 => {
                let (_, anchor) = lf
                    .location
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing container"))?;
                format!(
                    "first take the {} then put it in the {}",
                    format_np(pat(&lf.patient)?),
                    format_np(anchor)
                )
            }
            60 => format!(
                "carry the {} {} to the {}",
                format_np(pat(&lf.patient)?),
                lf.manner
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("missing manner"))?,
                lf.room
                    .ok_or_else(|| anyhow::anyhow!("missing room"))?
                    .as_str()
            ),
            61 => format!(
                "please give the {} to the {}",
                format_np(pat(&lf.patient)?),
                ag(&lf.recipient)?
            ),
            62 => format!(
                "i cannot open the {} because it is locked",
                format_np(pat(&lf.patient)?)
            ),
            63 => format!(
                "i do not know where the {} is",
                format_np(pat(&lf.patient)?)
            ),
            64 => format!(
                "do you mean the {} or the {}?",
                format_np(pat(&lf.patient)?),
                format_np(pat(&lf.secondary)?)
            ),
            65 => {
                let (rel, anchor) = lf
                    .location
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing location"))?;
                format!(
                    "the {} thinks the {} is {} the {}",
                    ag(&lf.agent)?,
                    format_np(pat(&lf.patient)?),
                    rel.as_str(),
                    format_np(anchor)
                )
            }
            66 => format!(
                "the {} knows the {} is {}",
                ag(&lf.agent)?,
                format_np(pat(&lf.patient)?),
                prop(&lf.property)?
            ),
            67 => format!(
                "run the {} on the {}",
                prop(&lf.property)?,
                format_np(pat(&lf.patient)?)
            ),
            68 => format!(
                "the {} orders {} by {}",
                prop(&lf.property)?,
                pat(&lf.patient)?.noun,
                lf.manner
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!("missing attr"))?
            ),
            69 => {
                let (rel, anchor) = lf
                    .location
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing location"))?;
                format!(
                    "is the {} {} the {}?",
                    format_np(pat(&lf.patient)?),
                    rel.as_str(),
                    format_np(anchor)
                )
            }
            70 => format!(
                "do not {} the {}",
                lf.predicate,
                format_np(pat(&lf.patient)?)
            ),
            71 => format!("this novel object is called a {}", prop(&lf.property)?),
            72 => format!(
                "function {} takes {} and returns {}",
                slot_val(lf, "fn")?,
                slot_val(lf, "in")?,
                slot_val(lf, "out")?
            ),
            73 => format!(
                "struct {} has fields {} and {}",
                slot_val(lf, "name")?,
                slot_val(lf, "f1")?,
                slot_val(lf, "f2")?
            ),
            74 => format!(
                "enum {} has variants {} and {}",
                slot_val(lf, "name")?,
                slot_val(lf, "v1")?,
                slot_val(lf, "v2")?
            ),
            75 => format!(
                "function {} borrows {} immutably to preserve ownership",
                slot_val(lf, "fn")?,
                slot_val(lf, "var")?
            ),
            76 => format!(
                "mutable reference to {} updates {} in place",
                slot_val(lf, "var")?,
                slot_val(lf, "field")?
            ),
            77 => format!(
                "lookup {} returns option when {} is absent",
                slot_val(lf, "fn")?,
                slot_val(lf, "key")?
            ),
            78 => format!(
                "match on {} handles ok and err explicitly",
                slot_val(lf, "expr")?
            ),
            79 => format!(
                "type {} implements {} for {}",
                slot_val(lf, "ty")?,
                slot_val(lf, "trait")?,
                slot_val(lf, "op")?
            ),
            80 => format!(
                "compiler error moved value {} used after move",
                slot_val(lf, "var")?
            ),
            81 => format!(
                "type mismatch expected {} found {}",
                slot_val(lf, "exp")?,
                slot_val(lf, "got")?
            ),
            82 => format!(
                "property test checks {} for every {}",
                slot_val(lf, "inv")?,
                slot_val(lf, "input")?
            ),
            83 => format!(
                "test failed on {} because {}",
                slot_val(lf, "edge")?,
                slot_val(lf, "cause")?
            ),
            84 => format!(
                "repair {} by changing {} to {}",
                slot_val(lf, "fn")?,
                slot_val(lf, "bug")?,
                slot_val(lf, "fix")?
            ),
            85 => format!(
                "algorithm {} runs in {} time",
                slot_val(lf, "alg")?,
                slot_val(lf, "bound")?
            ),
            86 => format!(
                "recursive {} stops at base case {}",
                slot_val(lf, "fn")?,
                slot_val(lf, "base")?
            ),
            87 => format!(
                "loop invariant ensures {} before {}",
                slot_val(lf, "inv")?,
                slot_val(lf, "idx")?
            ),
            88 => format!(
                "when {} i stop and {}",
                slot_val(lf, "trigger")?,
                slot_val(lf, "rule")?
            ),
            89 => format!(
                "falsifier found input {} breaking {}",
                slot_val(lf, "inp")?,
                slot_val(lf, "prop")?
            ),
            90 => format!(
                "dusk distilled {} episodes into concept {}",
                slot_val(lf, "count")?,
                slot_val(lf, "concept")?
            ),
            91 => format!(
                "machine {} implements pure function {}",
                slot_val(lf, "machine")?,
                slot_val(lf, "fn")?
            ),
            92 => format!("filter keeps items where {} holds", slot_val(lf, "pred")?),
            93 => format!(
                "fold accumulates {} starting from {}",
                slot_val(lf, "acc")?,
                slot_val(lf, "seed")?
            ),
            94 => format!(
                "wasm module {} runs with zero imports and bounded fuel",
                slot_val(lf, "name")?
            ),
            95 => format!(
                "skill {} passed all property tests on held-out {}",
                slot_val(lf, "name")?,
                slot_val(lf, "family")?
            ),
            _ => bail!("unknown construction id {:?}", cid),
        };
        Ok(s)
    }

    /// Compositional parser recovering `CanonicalLf` directly from surface English text.
    /// Does not use any memorized utterance table; normalizes active/passive and dative alternations.
    pub fn parse(&self, utterance: &str) -> Option<CanonicalLf> {
        let trimmed = utterance.trim();
        if trimmed.is_empty() {
            return None;
        }
        let is_question = trimmed.ends_with('?');
        let is_exclaim = trimmed.ends_with('!');
        let clean = trimmed.trim_end_matches(['?', '!']).trim();
        let toks: Vec<&str> = clean.split_whitespace().collect();
        if toks.is_empty() {
            return None;
        }

        // Try Stage 4–5 technical / rule clauses first (distinct leading keywords).
        if let Some(lf) = self.parse_technical(&toks) {
            return Some(lf);
        }

        // Questions
        if is_question {
            return self.parse_question(&toks);
        }

        // Exclamations & single-token holophrases (Stage 0)
        if is_exclaim && toks == ["look"] {
            return Some(CanonicalLf::new("attend", Mood::Holophrase));
        }
        if toks.len() == 1 {
            return self.parse_holophrase(toks[0]);
        }

        // Two-token Stage 1 pivot constructions
        if toks.len() == 2 {
            if let Some(lf) = self.parse_two_word(toks[0], toks[1]) {
                return Some(lf);
            }
        }

        // Pragmatic / multi-clause / compositional Stage 2–3 constructions
        self.parse_compositional_clause(&toks)
    }

    fn parse_holophrase(&self, tok: &str) -> Option<CanonicalLf> {
        match tok {
            "no" => {
                let mut lf = CanonicalLf::new("refuse", Mood::Holophrase);
                lf.negated = true;
                return Some(lf);
            }
            "more" => return Some(CanonicalLf::new("more", Mood::Holophrase)),
            "gone" => return Some(CanonicalLf::new("gone", Mood::Holophrase)),
            _ => {}
        }
        if Color::from_str_opt(tok).is_some() {
            let mut lf = CanonicalLf::new("color", Mood::Holophrase);
            lf.property = Some(tok.to_string());
            return Some(lf);
        }
        if let Some(room) = RoomKind::from_str_opt(tok) {
            let mut lf = CanonicalLf::new("room", Mood::Holophrase);
            lf.room = Some(room);
            return Some(lf);
        }
        if matches!(
            tok,
            "push" | "take" | "open" | "close" | "give" | "move" | "wait"
        ) {
            return Some(CanonicalLf::new(tok, Mood::Holophrase));
        }
        let mut lf = CanonicalLf::new("name", Mood::Holophrase);
        lf.patient = Some(EntityDesc::simple(tok));
        Some(lf)
    }

    fn parse_two_word(&self, a: &str, b: &str) -> Option<CanonicalLf> {
        if a == "see" {
            let mut lf = CanonicalLf::new("see", Mood::Imperative);
            lf.patient = Some(EntityDesc::simple(b));
            return Some(lf);
        }
        if a == "more" {
            let mut lf = CanonicalLf::new("more", Mood::Imperative);
            lf.patient = Some(EntityDesc::simple(b));
            return Some(lf);
        }
        if a == "no" {
            let mut lf = CanonicalLf::new("absent", Mood::Declarative);
            lf.negated = true;
            lf.patient = Some(EntityDesc::simple(b));
            return Some(lf);
        }
        if b == "gone" {
            let mut lf = CanonicalLf::new("gone", Mood::Declarative);
            lf.patient = Some(EntityDesc::simple(a));
            return Some(lf);
        }
        if b == "here" || b == "there" {
            let mut lf = CanonicalLf::new(b, Mood::Declarative);
            lf.patient = Some(EntityDesc::simple(a));
            return Some(lf);
        }
        if b == "open" || b == "closed" {
            let mut lf = CanonicalLf::new("state", Mood::Declarative);
            lf.property = Some(b.to_string());
            lf.patient = Some(EntityDesc::simple(a));
            return Some(lf);
        }
        if let Some(n) = word_to_number(a) {
            let mut lf = CanonicalLf::new("count", Mood::Declarative);
            lf.count = Some(n);
            lf.patient = Some(EntityDesc::simple(b));
            return Some(lf);
        }
        if AgentRole::from_str_opt(a).is_some() {
            if let Some(v) = from_3sg(b) {
                let mut lf = CanonicalLf::new(v, Mood::Declarative);
                lf.agent = Some(a.to_string());
                return Some(lf);
            }
        }
        if matches!(
            a,
            "push" | "take" | "open" | "close" | "lift" | "drop" | "hold"
        ) {
            let mut lf = CanonicalLf::new(a, Mood::Imperative);
            lf.patient = Some(EntityDesc::simple(b));
            return Some(lf);
        }
        if let Some(np) = parse_np_tokens(&[a, b]) {
            if np.color.is_some()
                || np.size.is_some()
                || np.shape.is_some()
                || np.material.is_some()
            {
                let mut lf = CanonicalLf::new("name", Mood::Holophrase);
                lf.patient = Some(np);
                return Some(lf);
            }
        }
        None
    }

    fn parse_question(&self, toks: &[&str]) -> Option<CanonicalLf> {
        // where is the <NP>?
        if toks.len() >= 3 && toks[0] == "where" && toks[1] == "is" {
            let mut lf = CanonicalLf::new("where", Mood::Question);
            lf.patient = Some(parse_np_tokens(&toks[2..])?);
            return Some(lf);
        }
        // what is in the <NP>?
        if toks.len() >= 4 && toks[0] == "what" && toks[1] == "is" && toks[2] == "in" {
            let mut lf = CanonicalLf::new("what_in", Mood::Question);
            lf.patient = Some(parse_np_tokens(&toks[3..])?);
            return Some(lf);
        }
        // do you mean the <NP> or the <NP2>?
        if toks.len() >= 6 && toks[0] == "do" && toks[1] == "you" && toks[2] == "mean" {
            let or_pos = toks.iter().position(|&t| t == "or")?;
            let mut lf = CanonicalLf::new("clarify_choice", Mood::Pragmatic);
            lf.patient = Some(parse_np_tokens(&toks[3..or_pos])?);
            lf.secondary = Some(parse_np_tokens(&toks[or_pos + 1..])?);
            return Some(lf);
        }
        // is the <NP> <rel> the <NP2>?
        if toks.len() >= 5 && toks[0] == "is" {
            for idx in 2..toks.len() - 1 {
                if let Some(rel) = SpatialRel::from_str_opt(toks[idx]) {
                    if let (Some(p), Some(a)) = (
                        parse_np_tokens(&toks[1..idx]),
                        parse_np_tokens(&toks[idx + 1..]),
                    ) {
                        let mut lf = CanonicalLf::new("yn_locate", Mood::Question);
                        lf.patient = Some(p);
                        lf.location = Some((rel, a));
                        return Some(lf);
                    }
                }
            }
        }
        None
    }

    fn parse_compositional_clause(&self, toks: &[&str]) -> Option<CanonicalLf> {
        // Fast-mapping: this novel object is called a <nonce>
        if toks.len() == 7
            && toks[0] == "this"
            && toks[1] == "novel"
            && toks[2] == "object"
            && toks[3] == "is"
            && toks[4] == "called"
        {
            let mut lf = CanonicalLf::new("fast_map", Mood::Declarative);
            lf.property = Some(toks[6].to_string());
            return Some(lf);
        }

        // Ostension: this is the <NP> / here is the <NP>
        if toks.len() >= 4 && toks[1] == "is" && (toks[0] == "this" || toks[0] == "here") {
            let pred = if toks[0] == "this" {
                "identify"
            } else {
                "present"
            };
            let mut lf = CanonicalLf::new(pred, Mood::Declarative);
            lf.patient = Some(parse_np_tokens(&toks[2..])?);
            return Some(lf);
        }

        // Pragmatics: please give the <NP> to the <recip>
        if toks.len() >= 6 && toks[0] == "please" && toks[1] == "give" {
            let to_idx = toks.iter().rposition(|&t| t == "to")?;
            let recip = (*toks.last()?).to_string();
            let mut lf = CanonicalLf::new("request_give", Mood::Pragmatic);
            lf.patient = Some(parse_np_tokens(&toks[2..to_idx])?);
            lf.recipient = Some(recip);
            return Some(lf);
        }
        // Pragmatics: i cannot open the <NP> because it is locked
        if toks.len() >= 8
            && toks[0] == "i"
            && toks[1] == "cannot"
            && toks[2] == "open"
            && toks[toks.len() - 4..] == ["because", "it", "is", "locked"]
        {
            let mut lf = CanonicalLf::new("refuse_locked", Mood::Pragmatic);
            lf.negated = true;
            lf.patient = Some(parse_np_tokens(&toks[3..toks.len() - 4])?);
            return Some(lf);
        }
        // Pragmatics: i do not know where the <NP> is
        if toks.len() >= 7
            && toks[0..5] == ["i", "do", "not", "know", "where"]
            && *toks.last()? == "is"
        {
            let mut lf = CanonicalLf::new("unknown_location", Mood::Pragmatic);
            lf.negated = true;
            lf.patient = Some(parse_np_tokens(&toks[5..toks.len() - 1])?);
            return Some(lf);
        }

        // Negated imperative: do not <verb> the <NP>
        if toks.len() >= 5 && toks[0] == "do" && toks[1] == "not" {
            let mut lf = CanonicalLf::new(toks[2], Mood::Imperative);
            lf.negated = true;
            lf.patient = Some(parse_np_tokens(&toks[3..])?);
            return Some(lf);
        }

        // Conditional: if the <NP> is <state> then <verb> the <NP2>
        if toks[0] == "if" {
            let then_idx = toks.iter().position(|&t| t == "then")?;
            let cond_slice = &toks[1..then_idx];
            let is_idx = cond_slice.iter().rposition(|&t| t == "is")?;
            let mut cond_lf = CanonicalLf::new("state", Mood::Declarative);
            cond_lf.patient = Some(parse_np_tokens(&cond_slice[..is_idx])?);
            cond_lf.property = Some(cond_slice[is_idx + 1].to_string());

            let then_slice = &toks[then_idx + 1..];
            let mut then_lf = CanonicalLf::new(then_slice[0], Mood::Imperative);
            then_lf.patient = Some(parse_np_tokens(&then_slice[1..])?);

            let mut lf = CanonicalLf::new("conditional", Mood::Imperative);
            lf.condition = Some(Box::new(cond_lf));
            lf.then_clause = Some(Box::new(then_lf));
            return Some(lf);
        }

        // G-SCAN: first take the <NP> then put it in the <NP2>
        if toks.len() >= 10 && toks[0] == "first" && toks[1] == "take" {
            let then_idx = toks.iter().position(|&t| t == "then")?;
            let pat = parse_np_tokens(&toks[2..then_idx])?;
            let rest = &toks[then_idx + 1..];
            if rest.len() >= 4 && rest[0] == "put" && rest[1] == "it" && rest[2] == "in" {
                let anchor = parse_np_tokens(&rest[3..])?;
                let mut lf = CanonicalLf::new("seq_take_put_in", Mood::Imperative);
                lf.patient = Some(pat);
                lf.location = Some((SpatialRel::In, anchor));
                return Some(lf);
            }
        }

        // G-SCAN: carry the <NP> <manner> to the <room>
        if toks.len() >= 6 && toks[0] == "carry" {
            let to_idx = toks.iter().rposition(|&t| t == "to")?;
            let room = RoomKind::from_str_opt(*toks.last()?)?;
            let manner = toks[to_idx - 1].to_string();
            let pat = parse_np_tokens(&toks[1..to_idx - 1])?;
            let mut lf = CanonicalLf::new("carry_to", Mood::Imperative);
            lf.patient = Some(pat);
            lf.manner = Some(manner);
            lf.room = Some(room);
            return Some(lf);
        }

        // G-SCAN: push the <NP> <manner> after taking the <NP2>
        if toks[0] == "push" {
            if let Some(after_idx) = toks.iter().position(|&t| t == "after") {
                if toks.get(after_idx + 1) == Some(&"taking") {
                    let manner = toks[after_idx - 1].to_string();
                    let pat = parse_np_tokens(&toks[1..after_idx - 1])?;
                    let sec = parse_np_tokens(&toks[after_idx + 2..])?;
                    let mut lf = CanonicalLf::new("seq_after", Mood::Imperative);
                    lf.patient = Some(pat);
                    lf.manner = Some(manner);
                    lf.secondary = Some(sec);
                    return Some(lf);
                }
            }
            // Check manner adverb at end of push: `push the <NP> <manner>`
            let last = *toks.last()?;
            if matches!(
                last,
                "slowly" | "quickly" | "gently" | "carefully" | "firmly" | "steadily" | "softly"
            ) {
                let pat = parse_np_tokens(&toks[1..toks.len() - 1])?;
                let mut lf = CanonicalLf::new("push", Mood::Imperative);
                lf.patient = Some(pat);
                lf.manner = Some(last.to_string());
                return Some(lf);
            }
            let pat = parse_np_tokens(&toks[1..])?;
            let mut lf = CanonicalLf::new("push", Mood::Imperative);
            lf.patient = Some(pat);
            return Some(lf);
        }

        // Motion: go to the <room>
        if toks.len() == 4 && toks[0] == "go" && toks[1] == "to" && toks[2] == "the" {
            let mut lf = CanonicalLf::new("move", Mood::Imperative);
            lf.room = Some(RoomKind::from_str_opt(toks[3])?);
            return Some(lf);
        }

        // Machine run: run the <machine> on the <NP>
        if toks.len() >= 5 && toks[0] == "run" && toks[1] == "the" {
            let on_idx = toks.iter().position(|&t| t == "on")?;
            let machine = toks[2..on_idx].join(" ");
            let pat = parse_np_tokens(&toks[on_idx + 1..])?;
            let mut lf = CanonicalLf::new("run_machine", Mood::Imperative);
            lf.property = Some(machine);
            lf.patient = Some(pat);
            return Some(lf);
        }

        // Caused motion: put the <NP> in/on the <NP2> (supports relative clauses inside both NPs!)
        if toks[0] == "put" {
            // Find the top-level `in` or `on` outside relative clauses (`that is <rel> ...`).
            // Scan all occurrences of `in`/`on` not immediately preceded by `is`.
            for idx in 2..toks.len() - 1 {
                if (toks[idx] == "in" || toks[idx] == "on") && toks[idx - 1] != "is" {
                    if let (Some(pat), Some(anchor)) = (
                        parse_np_tokens(&toks[1..idx]),
                        parse_np_tokens(&toks[idx + 1..]),
                    ) {
                        let rel = if toks[idx] == "in" {
                            SpatialRel::In
                        } else {
                            SpatialRel::On
                        };
                        let pred = if rel == SpatialRel::In {
                            "put_in"
                        } else {
                            "put_on"
                        };
                        let mut lf = CanonicalLf::new(pred, Mood::Imperative);
                        lf.patient = Some(pat);
                        lf.location = Some((rel, anchor));
                        return Some(lf);
                    }
                }
            }
        }

        // Imperative give: `give the <NP> to the <recip>` OR `give the <recip> the <NP>`
        if toks[0] == "give" {
            if let Some(to_idx) = toks.iter().rposition(|&t| t == "to") {
                let pat = parse_np_tokens(&toks[1..to_idx])?;
                let recip = (*toks.last()?).to_string();
                let mut lf = CanonicalLf::new("give", Mood::Imperative);
                lf.patient = Some(pat);
                lf.recipient = Some(recip);
                return Some(lf);
            }
            if toks.len() >= 5 && toks[1] == "the" && AgentRole::from_str_opt(toks[2]).is_some() {
                let recip = toks[2].to_string();
                let pat = parse_np_tokens(&toks[3..])?;
                let mut lf = CanonicalLf::new("give", Mood::Imperative);
                lf.patient = Some(pat);
                lf.recipient = Some(recip);
                return Some(lf);
            }
        }

        // Simple imperatives: take/open/close the <NP> (including relative clauses!)
        if matches!(toks[0], "take" | "open" | "close") {
            let pat = parse_np_tokens(&toks[1..])?;
            let mut lf = CanonicalLf::new(toks[0], Mood::Imperative);
            lf.patient = Some(pat);
            return Some(lf);
        }

        // Quantified clauses: every / some / not every / no
        if toks.len() >= 5 && toks[0] == "not" && toks[1] == "every" {
            let is_idx = toks.iter().rposition(|&t| t == "is")?;
            let pat = parse_np_tokens(&toks[2..is_idx])?;
            let mut lf = CanonicalLf::new("has_color", Mood::Declarative);
            lf.quantifier = Quantifier::NegUniversal;
            lf.negated = true;
            lf.patient = Some(pat);
            lf.property = Some(toks[is_idx + 1].to_string());
            return Some(lf);
        }
        if toks.len() >= 5 && matches!(toks[0], "every" | "some" | "no") {
            let (quant, neg) = match toks[0] {
                "every" => (Quantifier::Universal, false),
                "some" => (Quantifier::Existential, false),
                _ => (Quantifier::Zero, true),
            };
            let is_idx = toks.iter().position(|&t| t == "is")?;
            let rel = SpatialRel::from_str_opt(*toks.get(is_idx + 1)?)?;
            let pat = parse_np_tokens(&toks[1..is_idx])?;
            let anchor = parse_np_tokens(&toks[is_idx + 2..])?;
            let mut lf = CanonicalLf::new("locate", Mood::Declarative);
            lf.quantifier = quant;
            lf.negated = neg;
            lf.patient = Some(pat);
            lf.location = Some((rel, anchor));
            return Some(lf);
        }

        // Machine spec: the <machine> orders <noun> by <attr>
        if toks.len() == 6 && toks[0] == "the" && toks[2] == "orders" && toks[4] == "by" {
            let mut lf = CanonicalLf::new("machine_spec", Mood::Declarative);
            lf.property = Some(toks[1].to_string());
            lf.patient = Some(EntityDesc::simple(toks[3]));
            lf.manner = Some(toks[5].to_string());
            return Some(lf);
        }

        // Causal: the <NP> is <state> because the <agent> <verbed> the <NP2>
        if let Some(bec_idx) = toks.iter().position(|&t| t == "because") {
            let left = &toks[..bec_idx];
            let right = &toks[bec_idx + 1..];
            let is_idx = left.iter().rposition(|&t| t == "is")?;
            let pat = parse_np_tokens(&left[..is_idx])?;
            let prop = left[is_idx + 1].to_string();
            let cause_lf = self.parse_compositional_clause(right)?;
            let mut lf = CanonicalLf::new("state", Mood::Declarative);
            lf.patient = Some(pat);
            lf.property = Some(prop);
            lf.cause = Some(Box::new(cause_lf));
            return Some(lf);
        }

        // Theory-of-mind: the <agent> thinks/knows ...
        if toks.len() >= 6 && toks[0] == "the" && AgentRole::from_str_opt(toks[1]).is_some() {
            if toks[2] == "thinks" {
                let sub = &toks[3..];
                let is_idx = sub.iter().rposition(|&t| t == "is")?;
                let rel = SpatialRel::from_str_opt(*sub.get(is_idx + 1)?)?;
                let pat = parse_np_tokens(&sub[..is_idx])?;
                let anchor = parse_np_tokens(&sub[is_idx + 2..])?;
                let mut lf = CanonicalLf::new("believes_loc", Mood::Declarative);
                lf.agent = Some(toks[1].to_string());
                lf.patient = Some(pat);
                lf.location = Some((rel, anchor));
                return Some(lf);
            }
            if toks[2] == "knows" {
                let sub = &toks[3..];
                let is_idx = sub.iter().rposition(|&t| t == "is")?;
                let pat = parse_np_tokens(&sub[..is_idx])?;
                let mut lf = CanonicalLf::new("knows_state", Mood::Declarative);
                lf.agent = Some(toks[1].to_string());
                lf.patient = Some(pat);
                lf.property = Some(sub[is_idx + 1].to_string());
                return Some(lf);
            }
            // Possession: the <agent> has the <NP>
            if toks[2] == "has" {
                let mut lf = CanonicalLf::new("has", Mood::Declarative);
                lf.agent = Some(toks[1].to_string());
                lf.patient = Some(parse_np_tokens(&toks[3..])?);
                return Some(lf);
            }
            // Declarative dative: `the <agent> gave the <NP> to the <recip>` OR `the <agent> gave the <recip> the <NP>`
            if toks[2] == "gave" {
                if let Some(to_idx) = toks.iter().rposition(|&t| t == "to") {
                    let pat = parse_np_tokens(&toks[3..to_idx])?;
                    let recip = (*toks.last()?).to_string();
                    let mut lf = CanonicalLf::new("give", Mood::Declarative);
                    lf.agent = Some(toks[1].to_string());
                    lf.patient = Some(pat);
                    lf.recipient = Some(recip);
                    return Some(lf);
                }
                if toks.len() >= 7 && toks[3] == "the" && AgentRole::from_str_opt(toks[4]).is_some()
                {
                    let recip = toks[4].to_string();
                    let pat = parse_np_tokens(&toks[5..])?;
                    let mut lf = CanonicalLf::new("give", Mood::Declarative);
                    lf.agent = Some(toks[1].to_string());
                    lf.patient = Some(pat);
                    lf.recipient = Some(recip);
                    return Some(lf);
                }
            }
            // Active transitive: the <agent> <verbed> the <NP>
            if let Some(verb) = from_past_tense(toks[2]) {
                let pat = parse_np_tokens(&toks[3..])?;
                let mut lf = CanonicalLf::new(verb, Mood::Declarative);
                lf.agent = Some(toks[1].to_string());
                lf.patient = Some(pat);
                return Some(lf);
            }
        }

        // Passive voice: the <NP> was <verbed> by the <agent>
        if let Some(was_idx) = toks.iter().position(|&t| t == "was") {
            if was_idx + 4 == toks.len() && toks[was_idx + 2] == "by" {
                let verb = from_past_tense(toks[was_idx + 1])?;
                let pat = parse_np_tokens(&toks[..was_idx])?;
                let mut lf = CanonicalLf::new(verb, Mood::Declarative);
                lf.agent = Some(toks[was_idx + 3].to_string());
                lf.patient = Some(pat);
                return Some(lf);
            }
            if was_idx + 5 == toks.len() && toks[was_idx + 2] == "by" && toks[was_idx + 3] == "the"
            {
                let verb = from_past_tense(toks[was_idx + 1])?;
                let pat = parse_np_tokens(&toks[..was_idx])?;
                let mut lf = CanonicalLf::new(verb, Mood::Declarative);
                lf.agent = Some(toks[was_idx + 4].to_string());
                lf.patient = Some(pat);
                return Some(lf);
            }
        }

        // Comparatives: the <NP> is bigger/heavier than the <NP2>
        if let Some(than_idx) = toks.iter().position(|&t| t == "than") {
            if than_idx >= 4 && toks[than_idx - 2] == "is" {
                let comp = toks[than_idx - 1];
                let pred = match comp {
                    "bigger" => "bigger_than",
                    "heavier" => "heavier_than",
                    _ => return None,
                };
                let pat = parse_np_tokens(&toks[..than_idx - 2])?;
                let sec = parse_np_tokens(&toks[than_idx + 1..])?;
                let mut lf = CanonicalLf::new(pred, Mood::Declarative);
                lf.patient = Some(pat);
                lf.secondary = Some(sec);
                return Some(lf);
            }
        }

        // Copular declarative: negated state, locative, or subject-relative state
        // Pick the RIGHTMOST `is` that is NOT preceded by `that`.
        if let Some(is_idx) = (1..toks.len() - 1)
            .rev()
            .find(|&i| toks[i] == "is" && toks[i - 1] != "that")
        {
            let subj = parse_np_tokens(&toks[..is_idx])?;
            let rhs = &toks[is_idx + 1..];
            if rhs.len() == 2 && rhs[0] == "not" {
                let mut lf = CanonicalLf::new("state", Mood::Declarative);
                lf.negated = true;
                lf.patient = Some(subj);
                lf.property = Some(rhs[1].to_string());
                return Some(lf);
            }
            if rhs.len() == 1 {
                let mut lf = CanonicalLf::new("state", Mood::Declarative);
                lf.patient = Some(subj);
                lf.property = Some(rhs[0].to_string());
                return Some(lf);
            }
            if rhs.len() >= 3 {
                if let Some(rel) = SpatialRel::from_str_opt(rhs[0]) {
                    let anchor = parse_np_tokens(&rhs[1..])?;
                    let mut lf = CanonicalLf::new("locate", Mood::Declarative);
                    lf.patient = Some(subj);
                    lf.location = Some((rel, anchor));
                    return Some(lf);
                }
            }
        }

        None
    }

    fn parse_technical(&self, toks: &[&str]) -> Option<CanonicalLf> {
        let mk = |pred: &str, mood: Mood, pairs: &[(&str, &str)]| {
            let mut lf = CanonicalLf::new(pred, mood);
            lf.tech_slots = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            lf
        };

        if toks.len() == 7
            && toks[0] == "function"
            && toks[2] == "takes"
            && toks[4] == "and"
            && toks[5] == "returns"
        {
            return Some(mk(
                "fn_sig",
                Mood::Technical,
                &[("fn", toks[1]), ("in", toks[3]), ("out", toks[6])],
            ));
        }
        if toks.len() == 7
            && toks[0] == "struct"
            && toks[2] == "has"
            && toks[3] == "fields"
            && toks[5] == "and"
        {
            return Some(mk(
                "struct_def",
                Mood::Technical,
                &[("name", toks[1]), ("f1", toks[4]), ("f2", toks[6])],
            ));
        }
        if toks.len() == 7
            && toks[0] == "enum"
            && toks[2] == "has"
            && toks[3] == "variants"
            && toks[5] == "and"
        {
            return Some(mk(
                "enum_def",
                Mood::Technical,
                &[("name", toks[1]), ("v1", toks[4]), ("v2", toks[6])],
            ));
        }
        if toks.len() == 8
            && toks[0] == "function"
            && toks[2] == "borrows"
            && toks[4] == "immutably"
        {
            return Some(mk(
                "borrow_immut",
                Mood::Technical,
                &[("fn", toks[1]), ("var", toks[3])],
            ));
        }
        if toks.len() == 8
            && toks[0] == "mutable"
            && toks[1] == "reference"
            && toks[2] == "to"
            && toks[4] == "updates"
        {
            return Some(mk(
                "borrow_mut",
                Mood::Technical,
                &[("var", toks[3]), ("field", toks[5])],
            ));
        }
        if toks.len() == 8
            && toks[0] == "lookup"
            && toks[2] == "returns"
            && toks[3] == "option"
            && toks[4] == "when"
        {
            return Some(mk(
                "option_return",
                Mood::Technical,
                &[("fn", toks[1]), ("key", toks[5])],
            ));
        }
        if toks.len() == 8 && toks[0] == "match" && toks[1] == "on" && toks[3] == "handles" {
            return Some(mk("result_match", Mood::Technical, &[("expr", toks[2])]));
        }
        if toks.len() == 6 && toks[0] == "type" && toks[2] == "implements" && toks[4] == "for" {
            return Some(mk(
                "trait_bound",
                Mood::Technical,
                &[("ty", toks[1]), ("trait", toks[3]), ("op", toks[5])],
            ));
        }
        if toks.len() == 8
            && toks[0] == "compiler"
            && toks[1] == "error"
            && toks[2] == "moved"
            && toks[3] == "value"
        {
            return Some(mk("diag_moved", Mood::Technical, &[("var", toks[4])]));
        }
        if toks.len() == 6
            && toks[0] == "type"
            && toks[1] == "mismatch"
            && toks[2] == "expected"
            && toks[4] == "found"
        {
            return Some(mk(
                "diag_type",
                Mood::Technical,
                &[("exp", toks[3]), ("got", toks[5])],
            ));
        }
        if toks.len() == 7
            && toks[0] == "property"
            && toks[1] == "test"
            && toks[2] == "checks"
            && toks[4] == "for"
            && toks[5] == "every"
        {
            return Some(mk(
                "prop_test",
                Mood::Technical,
                &[("inv", toks[3]), ("input", toks[6])],
            ));
        }
        if toks.len() == 6
            && toks[0] == "test"
            && toks[1] == "failed"
            && toks[2] == "on"
            && toks[4] == "because"
        {
            return Some(mk(
                "edge_fail",
                Mood::Technical,
                &[("edge", toks[3]), ("cause", toks[5])],
            ));
        }
        if toks.len() == 7
            && toks[0] == "repair"
            && toks[2] == "by"
            && toks[3] == "changing"
            && toks[5] == "to"
        {
            return Some(mk(
                "self_repair",
                Mood::Technical,
                &[("fn", toks[1]), ("bug", toks[4]), ("fix", toks[6])],
            ));
        }
        if toks.len() == 6
            && toks[0] == "algorithm"
            && toks[2] == "runs"
            && toks[3] == "in"
            && toks[5] == "time"
        {
            return Some(mk(
                "complexity",
                Mood::Technical,
                &[("alg", toks[1]), ("bound", toks[4])],
            ));
        }
        if toks.len() == 7
            && toks[0] == "recursive"
            && toks[2] == "stops"
            && toks[3] == "at"
            && toks[4] == "base"
            && toks[5] == "case"
        {
            return Some(mk(
                "recursion_base",
                Mood::Technical,
                &[("fn", toks[1]), ("base", toks[6])],
            ));
        }
        if toks.len() == 6
            && toks[0] == "loop"
            && toks[1] == "invariant"
            && toks[2] == "ensures"
            && toks[4] == "before"
        {
            return Some(mk(
                "loop_inv",
                Mood::Technical,
                &[("inv", toks[3]), ("idx", toks[5])],
            ));
        }
        if toks.len() >= 6 && toks[0] == "when" {
            if let Some(i_idx) = toks.iter().position(|&t| t == "i") {
                if toks.get(i_idx + 1) == Some(&"stop") && toks.get(i_idx + 2) == Some(&"and") {
                    let trigger = toks[1..i_idx].join(" ");
                    let rule = toks[i_idx + 3..].join(" ");
                    let mut lf = CanonicalLf::new("impl_intention", Mood::Pragmatic);
                    lf.tech_slots =
                        vec![("trigger".to_string(), trigger), ("rule".to_string(), rule)];
                    return Some(lf);
                }
            }
        }
        if toks.len() == 6
            && toks[0] == "falsifier"
            && toks[1] == "found"
            && toks[2] == "input"
            && toks[4] == "breaking"
        {
            return Some(mk(
                "falsifier_cex",
                Mood::Technical,
                &[("inp", toks[3]), ("prop", toks[5])],
            ));
        }
        if toks.len() == 7
            && toks[0] == "dusk"
            && toks[1] == "distilled"
            && toks[3] == "episodes"
            && toks[4] == "into"
            && toks[5] == "concept"
        {
            return Some(mk(
                "dusk_distill",
                Mood::Technical,
                &[("count", toks[2]), ("concept", toks[6])],
            ));
        }
        if toks.len() == 6
            && toks[0] == "machine"
            && toks[2] == "implements"
            && toks[3] == "pure"
            && toks[4] == "function"
        {
            return Some(mk(
                "machine_rust",
                Mood::Technical,
                &[("machine", toks[1]), ("fn", toks[5])],
            ));
        }
        if toks.len() == 6
            && toks[0] == "filter"
            && toks[1] == "keeps"
            && toks[2] == "items"
            && toks[3] == "where"
            && toks[5] == "holds"
        {
            return Some(mk("slice_filter", Mood::Technical, &[("pred", toks[4])]));
        }
        if toks.len() == 6
            && toks[0] == "fold"
            && toks[1] == "accumulates"
            && toks[3] == "starting"
            && toks[4] == "from"
        {
            return Some(mk(
                "fold_accum",
                Mood::Technical,
                &[("acc", toks[2]), ("seed", toks[5])],
            ));
        }
        if toks.len() == 10 && toks[0] == "wasm" && toks[1] == "module" && toks[3] == "runs" {
            return Some(mk("wasm_sandbox", Mood::Technical, &[("name", toks[2])]));
        }
        if toks.len() == 9 && toks[0] == "skill" && toks[2] == "passed" && toks[7] == "held-out" {
            return Some(mk(
                "verify_verdict",
                Mood::Technical,
                &[("name", toks[1]), ("family", toks[8])],
            ));
        }
        None
    }

    /// Sample a valid `(ConstructionId, CanonicalLf, Split)` for any construction using `rng`.
    pub fn sample_frame_for_construction(
        &self,
        cid: ConstructionId,
        rng: &mut Xoshiro256PlusPlus,
    ) -> (CanonicalLf, Split) {
        let nouns = [
            "ball", "block", "cube", "box", "cup", "crate", "bin", "table", "shelf", "tray",
            "book", "key", "bell", "ring", "jar", "bowl", "hammer", "wrench", "coin", "gear",
        ];
        let containers = ["box", "crate", "bin", "basket", "jar", "bowl"];
        let surfaces = ["table", "shelf", "tray", "bench"];
        let agents = ["parent", "child", "other"];
        let verbs = [
            "push", "take", "open", "close", "lift", "drop", "inspect", "stack", "weigh", "fix",
        ];
        let intrans_verbs = [
            "walk", "run", "jump", "wait", "point", "look", "sit", "stand", "rest", "play",
        ];
        let manners = [
            "slowly",
            "quickly",
            "gently",
            "carefully",
            "firmly",
            "steadily",
            "softly",
        ];
        let states = [
            "open", "closed", "locked", "clean", "empty", "full", "sorted", "intact",
        ];
        let machines = ["sorter", "counter", "filter", "mapper"];
        let nonces = ["dax", "blicket", "wug", "modi", "toma", "zav", "fep", "kiv"];
        let fns = [
            "sort_blocks",
            "count_items",
            "filter_red",
            "find_key",
            "sum_slice",
            "check_inv",
            "merge_sorted",
            "lookup_slot",
        ];
        let types = [
            "slice", "vector", "usize", "i32", "entity", "option", "result", "tuple",
        ];
        let fields = [
            "color", "size", "count", "material", "weight", "room", "state", "depth",
        ];
        let vars = [
            "items", "slice", "buffer", "record", "organ", "delta", "node", "key",
        ];
        let traits = ["ord", "eq", "clone", "debug", "hash", "default"];
        let ops = ["sorting", "comparing", "hashing", "cloning", "indexing"];
        let invs = [
            "monotonicity",
            "length",
            "bounds",
            "determinism",
            "conservation",
        ];
        let bounds = ["logarithmic", "linear", "constant", "quadratic"];

        let rand_np = |rng: &mut Xoshiro256PlusPlus, pool: &[&str], rich: bool| -> EntityDesc {
            let noun = pool[rng.gen_range(0..pool.len())].to_string();
            let size = if rich && rng.gen_bool(0.6) {
                Some(Size::ALL[rng.gen_range(0..Size::ALL.len())])
            } else {
                None
            };
            let color = if rich && rng.gen_bool(0.8) {
                Some(Color::ALL[rng.gen_range(0..Color::ALL.len())])
            } else {
                None
            };
            let material = if rich && rng.gen_bool(0.45) {
                Some(Material::ALL[rng.gen_range(0..Material::ALL.len())])
            } else {
                None
            };
            EntityDesc {
                noun,
                size,
                color,
                material,
                shape: None,
                count: None,
                rel_clause: None,
            }
        };

        let pick = |rng: &mut Xoshiro256PlusPlus, list: &[&str]| -> String {
            list[rng.gen_range(0..list.len())].to_string()
        };

        let lf = match cid.0 {
            0 => {
                let mut l = CanonicalLf::new("name", Mood::Holophrase);
                l.patient = Some(EntityDesc::simple(pick(rng, &nouns)));
                l
            }
            1 => {
                let mut l = CanonicalLf::new("color", Mood::Holophrase);
                l.property = Some(
                    Color::ALL[rng.gen_range(0..Color::ALL.len())]
                        .as_str()
                        .to_string(),
                );
                l
            }
            2 => CanonicalLf::new(
                ["push", "take", "open", "close", "give", "move", "wait"][rng.gen_range(0..7)],
                Mood::Holophrase,
            ),
            3 => {
                let mut l = CanonicalLf::new("room", Mood::Holophrase);
                l.room = Some(RoomKind::ALL[rng.gen_range(0..RoomKind::ALL.len())]);
                l
            }
            4 => CanonicalLf::new("attend", Mood::Holophrase),
            5 => {
                let mut l = CanonicalLf::new("refuse", Mood::Holophrase);
                l.negated = true;
                l
            }
            6 => CanonicalLf::new("more", Mood::Holophrase),
            7 => CanonicalLf::new("gone", Mood::Holophrase),
            8 => {
                let mut l = CanonicalLf::new("name", Mood::Holophrase);
                let mut np = EntityDesc::simple(pick(rng, &nouns));
                np.color = Some(Color::ALL[rng.gen_range(0..Color::ALL.len())]);
                l.patient = Some(np);
                l
            }
            9 => {
                let mut l = CanonicalLf::new("name", Mood::Holophrase);
                let mut np = EntityDesc::simple(pick(rng, &nouns));
                np.size = Some(Size::ALL[rng.gen_range(0..Size::ALL.len())]);
                l.patient = Some(np);
                l
            }
            10 => {
                let mut l = CanonicalLf::new("name", Mood::Holophrase);
                let mut np = EntityDesc::simple(pick(rng, &nouns));
                np.shape = Some(Shape::ALL[rng.gen_range(0..Shape::ALL.len())]);
                l.patient = Some(np);
                l
            }
            11 => {
                let mut l = CanonicalLf::new("name", Mood::Holophrase);
                let mut np = EntityDesc::simple(pick(rng, &nouns));
                np.material = Some(Material::ALL[rng.gen_range(0..Material::ALL.len())]);
                l.patient = Some(np);
                l
            }
            12 => {
                let v =
                    ["push", "take", "open", "close", "lift", "drop", "hold"][rng.gen_range(0..7)];
                let mut l = CanonicalLf::new(v, Mood::Imperative);
                l.patient = Some(EntityDesc::simple(pick(rng, &nouns)));
                l
            }
            13 => {
                let mut l = CanonicalLf::new(pick(rng, &intrans_verbs), Mood::Declarative);
                l.agent = Some(pick(rng, &agents));
                l
            }
            14 => {
                let mut l = CanonicalLf::new("see", Mood::Imperative);
                l.patient = Some(EntityDesc::simple(pick(rng, &nouns)));
                l
            }
            15 => {
                let mut l = CanonicalLf::new("more", Mood::Imperative);
                l.patient = Some(EntityDesc::simple(pick(rng, &nouns)));
                l
            }
            16 => {
                let mut l = CanonicalLf::new("gone", Mood::Declarative);
                l.patient = Some(EntityDesc::simple(pick(rng, &nouns)));
                l
            }
            17 => {
                let mut l = CanonicalLf::new("absent", Mood::Declarative);
                l.negated = true;
                l.patient = Some(EntityDesc::simple(pick(rng, &nouns)));
                l
            }
            18 | 19 => {
                let pred = if cid.0 == 18 { "here" } else { "there" };
                let mut l = CanonicalLf::new(pred, Mood::Declarative);
                l.patient = Some(EntityDesc::simple(pick(rng, &nouns)));
                l
            }
            20 => {
                let mut l = CanonicalLf::new("count", Mood::Declarative);
                l.count = Some(rng.gen_range(1..=10));
                l.patient = Some(EntityDesc::simple(pick(rng, &nouns)));
                l
            }
            21 => {
                let mut l = CanonicalLf::new("state", Mood::Declarative);
                l.patient = Some(EntityDesc::simple(pick(rng, &containers)));
                l.property = Some(if rng.gen_bool(0.5) { "open" } else { "closed" }.to_string());
                l
            }
            22 | 23 => {
                let pred = if cid.0 == 22 { "identify" } else { "present" };
                let mut l = CanonicalLf::new(pred, Mood::Declarative);
                l.patient = Some(rand_np(rng, &nouns, true));
                l
            }
            24..=27 => {
                let rel = match cid.0 {
                    24 => SpatialRel::In,
                    25 => SpatialRel::On,
                    26 => SpatialRel::Beside,
                    _ => SpatialRel::Under,
                };
                let mut l = CanonicalLf::new("locate", Mood::Declarative);
                l.patient = Some(rand_np(rng, &nouns, true));
                let anchor_pool = if rel == SpatialRel::In {
                    &containers[..]
                } else {
                    &surfaces[..]
                };
                l.location = Some((rel, rand_np(rng, anchor_pool, true)));
                l
            }
            28..=31 => {
                let v = match cid.0 {
                    28 => "push",
                    29 => "take",
                    30 => "open",
                    _ => "close",
                };
                let mut l = CanonicalLf::new(v, Mood::Imperative);
                l.patient = Some(rand_np(rng, &nouns, true));
                l
            }
            32 => {
                let mut l = CanonicalLf::new("put_in", Mood::Imperative);
                l.patient = Some(rand_np(rng, &nouns, true));
                l.location = Some((SpatialRel::In, rand_np(rng, &containers, true)));
                l
            }
            33 => {
                let mut l = CanonicalLf::new("put_on", Mood::Imperative);
                l.patient = Some(rand_np(rng, &nouns, true));
                l.location = Some((SpatialRel::On, rand_np(rng, &surfaces, true)));
                l
            }
            34 | 35 => {
                let mut l = CanonicalLf::new("give", Mood::Imperative);
                l.patient = Some(rand_np(rng, &nouns, true));
                l.recipient = Some(pick(rng, &agents));
                l
            }
            36 => {
                let mut l = CanonicalLf::new("move", Mood::Imperative);
                l.room = Some(RoomKind::ALL[rng.gen_range(0..RoomKind::ALL.len())]);
                l
            }
            37 => {
                let pat = rand_np(rng, &containers, true);
                let mut cause = CanonicalLf::new("open", Mood::Declarative);
                cause.agent = Some(pick(rng, &agents));
                cause.patient = Some(pat.clone());
                let mut l = CanonicalLf::new("state", Mood::Declarative);
                l.patient = Some(pat);
                l.property = Some("open".to_string());
                l.cause = Some(Box::new(cause));
                l
            }
            38 | 39 => {
                let pred = if cid.0 == 38 {
                    "bigger_than"
                } else {
                    "heavier_than"
                };
                let mut l = CanonicalLf::new(pred, Mood::Declarative);
                l.patient = Some(rand_np(rng, &nouns, true));
                l.secondary = Some(rand_np(rng, &nouns, true));
                l
            }
            40 => {
                let mut l = CanonicalLf::new("has", Mood::Declarative);
                l.agent = Some(pick(rng, &agents));
                l.patient = Some(rand_np(rng, &nouns, true));
                l
            }
            41 => {
                let mut l = CanonicalLf::new("state", Mood::Declarative);
                l.negated = true;
                l.patient = Some(rand_np(rng, &containers, true));
                l.property = Some(pick(rng, &states));
                l
            }
            42 => {
                let mut l = CanonicalLf::new("where", Mood::Question);
                l.patient = Some(rand_np(rng, &nouns, true));
                l
            }
            43 => {
                let mut l = CanonicalLf::new("what_in", Mood::Question);
                l.patient = Some(rand_np(rng, &containers, true));
                l
            }
            44 | 45 => {
                let mut l = CanonicalLf::new(pick(rng, &verbs), Mood::Declarative);
                l.agent = Some(pick(rng, &agents));
                l.patient = Some(rand_np(rng, &nouns, true));
                l
            }
            46 | 47 => {
                let mut l = CanonicalLf::new("give", Mood::Declarative);
                l.agent = Some("parent".to_string());
                l.recipient = Some(if rng.gen_bool(0.5) { "child" } else { "other" }.to_string());
                l.patient = Some(rand_np(rng, &nouns, true));
                l
            }
            48 => {
                let mut pat = rand_np(rng, &nouns, true);
                pat.rel_clause = Some(Box::new(RelClause::Spatial {
                    rel: if rng.gen_bool(0.5) {
                        SpatialRel::On
                    } else {
                        SpatialRel::In
                    },
                    anchor: rand_np(rng, &surfaces, true),
                }));
                let mut l = CanonicalLf::new("take", Mood::Imperative);
                l.patient = Some(pat);
                l
            }
            49 => {
                let mut pat = rand_np(rng, &nouns, true);
                pat.rel_clause = Some(Box::new(RelClause::Spatial {
                    rel: SpatialRel::On,
                    anchor: rand_np(rng, &surfaces, true),
                }));
                let mut l = CanonicalLf::new("state", Mood::Declarative);
                l.patient = Some(pat);
                l.property = Some(pick(rng, &states));
                l
            }
            50 => {
                let mut pat = rand_np(rng, &nouns, true);
                pat.rel_clause = Some(Box::new(RelClause::ObjectRel {
                    agent: pick(rng, &agents),
                    verb: pick(rng, &verbs),
                }));
                let mut l = CanonicalLf::new("take", Mood::Imperative);
                l.patient = Some(pat);
                l
            }
            51 => {
                let mut pat = rand_np(rng, &nouns, true);
                pat.rel_clause = Some(Box::new(RelClause::Spatial {
                    rel: SpatialRel::Beside,
                    anchor: rand_np(rng, &nouns, false),
                }));
                let mut anchor = rand_np(rng, &containers, true);
                anchor.rel_clause = Some(Box::new(RelClause::Spatial {
                    rel: SpatialRel::On,
                    anchor: rand_np(rng, &surfaces, false),
                }));
                let mut l = CanonicalLf::new("put_in", Mood::Imperative);
                l.patient = Some(pat);
                l.location = Some((SpatialRel::In, anchor));
                l
            }
            52 | 53 | 55 => {
                let (q, neg) = match cid.0 {
                    52 => (Quantifier::Universal, false),
                    53 => (Quantifier::Existential, false),
                    _ => (Quantifier::Zero, true),
                };
                let mut l = CanonicalLf::new("locate", Mood::Declarative);
                l.quantifier = q;
                l.negated = neg;
                l.patient = Some(rand_np(rng, &nouns, true));
                l.location = Some((SpatialRel::In, rand_np(rng, &containers, true)));
                l
            }
            54 => {
                let mut l = CanonicalLf::new("has_color", Mood::Declarative);
                l.quantifier = Quantifier::NegUniversal;
                l.negated = true;
                l.patient = Some(rand_np(rng, &nouns, false));
                l.property = Some(
                    Color::ALL[rng.gen_range(0..Color::ALL.len())]
                        .as_str()
                        .to_string(),
                );
                l
            }
            56 => {
                let pat = rand_np(rng, &containers, true);
                let mut cond = CanonicalLf::new("state", Mood::Declarative);
                cond.patient = Some(pat.clone());
                cond.property = Some("closed".to_string());
                let mut th = CanonicalLf::new("open", Mood::Imperative);
                th.patient = Some(pat);
                let mut l = CanonicalLf::new("conditional", Mood::Imperative);
                l.condition = Some(Box::new(cond));
                l.then_clause = Some(Box::new(th));
                l
            }
            57 => {
                let mut l = CanonicalLf::new("push", Mood::Imperative);
                l.patient = Some(rand_np(rng, &nouns, true));
                l.manner = Some(pick(rng, &manners));
                l
            }
            58 => {
                let mut l = CanonicalLf::new("seq_after", Mood::Imperative);
                l.patient = Some(rand_np(rng, &containers, true));
                l.manner = Some(pick(rng, &manners));
                l.secondary = Some(rand_np(rng, &nouns, true));
                l
            }
            59 => {
                let mut l = CanonicalLf::new("seq_take_put_in", Mood::Imperative);
                l.patient = Some(rand_np(rng, &nouns, true));
                l.location = Some((SpatialRel::In, rand_np(rng, &containers, true)));
                l
            }
            60 => {
                let mut l = CanonicalLf::new("carry_to", Mood::Imperative);
                l.patient = Some(rand_np(rng, &nouns, true));
                l.manner = Some(pick(rng, &manners));
                l.room = Some(RoomKind::ALL[rng.gen_range(0..RoomKind::ALL.len())]);
                l
            }
            61 => {
                let mut l = CanonicalLf::new("request_give", Mood::Pragmatic);
                l.patient = Some(rand_np(rng, &nouns, true));
                l.recipient = Some(pick(rng, &agents));
                l
            }
            62 => {
                let mut l = CanonicalLf::new("refuse_locked", Mood::Pragmatic);
                l.negated = true;
                l.patient = Some(rand_np(rng, &containers, true));
                l
            }
            63 => {
                let mut l = CanonicalLf::new("unknown_location", Mood::Pragmatic);
                l.negated = true;
                l.patient = Some(rand_np(rng, &nouns, true));
                l
            }
            64 => {
                let mut l = CanonicalLf::new("clarify_choice", Mood::Pragmatic);
                l.patient = Some(rand_np(rng, &nouns, true));
                l.secondary = Some(rand_np(rng, &nouns, true));
                l
            }
            65 => {
                let mut l = CanonicalLf::new("believes_loc", Mood::Declarative);
                l.agent = Some(pick(rng, &agents));
                l.patient = Some(rand_np(rng, &nouns, true));
                l.location = Some((SpatialRel::In, rand_np(rng, &containers, true)));
                l
            }
            66 => {
                let mut l = CanonicalLf::new("knows_state", Mood::Declarative);
                l.agent = Some(pick(rng, &agents));
                l.patient = Some(rand_np(rng, &containers, true));
                l.property = Some(pick(rng, &states));
                l
            }
            67 => {
                let mut l = CanonicalLf::new("run_machine", Mood::Imperative);
                l.property = Some(pick(rng, &machines));
                l.patient = Some(rand_np(rng, &nouns, true));
                l
            }
            68 => {
                let mut l = CanonicalLf::new("machine_spec", Mood::Declarative);
                l.property = Some(pick(rng, &machines));
                l.patient = Some(EntityDesc::simple(pick(rng, &nouns)));
                l.manner = Some(pick(rng, &fields));
                l
            }
            69 => {
                let mut l = CanonicalLf::new("yn_locate", Mood::Question);
                l.patient = Some(rand_np(rng, &nouns, true));
                l.location = Some((SpatialRel::In, rand_np(rng, &containers, true)));
                l
            }
            70 => {
                let mut l = CanonicalLf::new(pick(rng, &verbs), Mood::Imperative);
                l.negated = true;
                l.patient = Some(rand_np(rng, &nouns, true));
                l
            }
            71 => {
                let mut l = CanonicalLf::new("fast_map", Mood::Declarative);
                l.property = Some(pick(rng, &nonces));
                l
            }
            72 => Self::mk_tech(
                "fn_sig",
                Mood::Technical,
                &[
                    ("fn", pick(rng, &fns)),
                    ("in", pick(rng, &types)),
                    ("out", pick(rng, &types)),
                ],
            ),
            73 => Self::mk_tech(
                "struct_def",
                Mood::Technical,
                &[
                    ("name", pick(rng, &nouns)),
                    ("f1", pick(rng, &fields)),
                    ("f2", pick(rng, &fields)),
                ],
            ),
            74 => Self::mk_tech(
                "enum_def",
                Mood::Technical,
                &[
                    ("name", pick(rng, &nouns)),
                    ("v1", pick(rng, &verbs)),
                    ("v2", pick(rng, &verbs)),
                ],
            ),
            75 => Self::mk_tech(
                "borrow_immut",
                Mood::Technical,
                &[("fn", pick(rng, &fns)), ("var", pick(rng, &vars))],
            ),
            76 => Self::mk_tech(
                "borrow_mut",
                Mood::Technical,
                &[("var", pick(rng, &vars)), ("field", pick(rng, &fields))],
            ),
            77 => Self::mk_tech(
                "option_return",
                Mood::Technical,
                &[("fn", pick(rng, &fns)), ("key", pick(rng, &vars))],
            ),
            78 => Self::mk_tech(
                "result_match",
                Mood::Technical,
                &[("expr", pick(rng, &vars))],
            ),
            79 => Self::mk_tech(
                "trait_bound",
                Mood::Technical,
                &[
                    ("ty", pick(rng, &types)),
                    ("trait", pick(rng, &traits)),
                    ("op", pick(rng, &ops)),
                ],
            ),
            80 => Self::mk_tech("diag_moved", Mood::Technical, &[("var", pick(rng, &vars))]),
            81 => Self::mk_tech(
                "diag_type",
                Mood::Technical,
                &[("exp", pick(rng, &types)), ("got", pick(rng, &types))],
            ),
            82 => Self::mk_tech(
                "prop_test",
                Mood::Technical,
                &[("inv", pick(rng, &invs)), ("input", pick(rng, &types))],
            ),
            83 => Self::mk_tech(
                "edge_fail",
                Mood::Technical,
                &[
                    ("edge", "empty".to_string()),
                    ("cause", "underflow".to_string()),
                ],
            ),
            84 => Self::mk_tech(
                "self_repair",
                Mood::Technical,
                &[
                    ("fn", pick(rng, &fns)),
                    ("bug", "overflow".to_string()),
                    ("fix", "saturating".to_string()),
                ],
            ),
            85 => Self::mk_tech(
                "complexity",
                Mood::Technical,
                &[("alg", pick(rng, &fns)), ("bound", pick(rng, &bounds))],
            ),
            86 => Self::mk_tech(
                "recursion_base",
                Mood::Technical,
                &[("fn", pick(rng, &fns)), ("base", "zero".to_string())],
            ),
            87 => Self::mk_tech(
                "loop_inv",
                Mood::Technical,
                &[("inv", pick(rng, &invs)), ("idx", pick(rng, &vars))],
            ),
            88 => Self::mk_tech(
                "impl_intention",
                Mood::Pragmatic,
                &[
                    ("trigger", "craving rises".to_string()),
                    ("rule", "check canonical value".to_string()),
                ],
            ),
            89 => Self::mk_tech(
                "falsifier_cex",
                Mood::Technical,
                &[("inp", "zero".to_string()), ("prop", pick(rng, &invs))],
            ),
            90 => Self::mk_tech(
                "dusk_distill",
                Mood::Technical,
                &[
                    ("count", number_to_word(rng.gen_range(2..=10))),
                    ("concept", pick(rng, &nouns)),
                ],
            ),
            91 => Self::mk_tech(
                "machine_rust",
                Mood::Technical,
                &[("machine", pick(rng, &machines)), ("fn", pick(rng, &fns))],
            ),
            92 => Self::mk_tech(
                "slice_filter",
                Mood::Technical,
                &[("pred", pick(rng, &invs))],
            ),
            93 => Self::mk_tech(
                "fold_accum",
                Mood::Technical,
                &[("acc", pick(rng, &vars)), ("seed", "zero".to_string())],
            ),
            94 => Self::mk_tech(
                "wasm_sandbox",
                Mood::Technical,
                &[("name", pick(rng, &fns))],
            ),
            _ => Self::mk_tech(
                "verify_verdict",
                Mood::Technical,
                &[("name", pick(rng, &fns)), ("family", pick(rng, &ops))],
            ),
        };

        let spec = &self.constructions[cid.0 as usize];
        let roles = extract_lexical_roles(&lf);
        let depth = lf_clause_depth(&lf);
        let chain_len = if matches!(cid.0, 58 | 59) { 2 } else { 1 };
        let split = classify_split(spec, &roles, depth, chain_len);
        (lf, split)
    }

    fn mk_tech(pred: &str, mood: Mood, slots: &[(&str, String)]) -> CanonicalLf {
        let mut lf = CanonicalLf::new(pred, mood);
        lf.tech_slots = slots
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect();
        lf
    }

    /// R05 Gate Self-Test: generate novel utterances across every construction & split,
    /// parse them back compositionally, and verify exact semantic round-trip accuracy >= 95%
    /// on the held-out `Gen` (and `Structural`) splits.
    pub fn verify_parent_compositionality(
        &self,
        seed: u64,
        samples_per_construction: usize,
    ) -> CompositionalityReport {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xC050_5171_u64);
        let mut total = 0usize;
        let mut exact_matches = 0usize;
        let mut per_split_total: BTreeMap<Split, usize> = BTreeMap::new();
        let mut per_split_exact: BTreeMap<Split, usize> = BTreeMap::new();
        let mut failures = Vec::new();

        for spec in &self.constructions {
            for _ in 0..samples_per_construction {
                let (lf, split) = self.sample_frame_for_construction(spec.id, &mut rng);
                total += 1;
                *per_split_total.entry(split).or_insert(0) += 1;

                match self.verbalize(spec.id, &lf) {
                    Ok(utt) => match self.parse(&utt) {
                        Some(parsed) if parsed == lf => {
                            exact_matches += 1;
                            *per_split_exact.entry(split).or_insert(0) += 1;
                        }
                        other => {
                            if failures.len() < 16 {
                                failures.push(format!(
                                    "cid={} ({}) utt=\"{}\" expected={:?} got={:?}",
                                    spec.id.0, spec.name, utt, lf, other
                                ));
                            }
                        }
                    },
                    Err(err) => {
                        if failures.len() < 16 {
                            failures.push(format!("cid={} verbalize err: {}", spec.id.0, err));
                        }
                    }
                }
            }
        }

        let accuracy = if total == 0 {
            0.0
        } else {
            exact_matches as f64 / total as f64
        };
        let mut per_split_accuracy = BTreeMap::new();
        for (split, &t) in &per_split_total {
            let e = *per_split_exact.get(split).unwrap_or(&0);
            per_split_accuracy.insert(*split, if t == 0 { 0.0 } else { e as f64 / t as f64 });
        }
        let gen_accuracy = *per_split_accuracy.get(&Split::Gen).unwrap_or(&0.0);
        let structural_accuracy = *per_split_accuracy.get(&Split::Structural).unwrap_or(&0.0);

        CompositionalityReport {
            total,
            exact_matches,
            accuracy,
            gen_accuracy,
            structural_accuracy,
            per_split_total,
            per_split_accuracy,
            failures,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompositionalityReport {
    pub total: usize,
    pub exact_matches: usize,
    pub accuracy: f64,
    pub gen_accuracy: f64,
    pub structural_accuracy: f64,
    pub per_split_total: BTreeMap<Split, usize>,
    pub per_split_accuracy: BTreeMap<Split, f64>,
    pub failures: Vec<String>,
}
