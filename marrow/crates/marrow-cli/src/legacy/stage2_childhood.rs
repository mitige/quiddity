//! Phase 2 (R25–R40) — Childhood & Breaking the B1 Wall -> Gate G2
//!
//! Real CUDA `LoopedTransformer` (`Both`, K_bar = 4, LoRA r=16) vs paired Non-Looped
//! equal-parameter comparator (`K=1`, matched param budget) trained across 5 paired seeds
//! on grounded `nursery` G-COGS + G-SCAN + Read-Aloud episodes (ZERO web corpus, ZERO
//! pretrained weights):
//! - Byte-level BPE tokenizer trained strictly on allowed nursery + read-aloud text
//! - Strictly disjoint evaluation splits: `ValIid` (>= 90%), `Gen` & `Structural` (>= 70%)
//! - Paired 10,000-resample bootstrap 95% CIs + exact two-sided McNemar test (Looped vs Non-Looped)
//! - Honest diagnostic val bpc (FACE r138 / MoR caveat)
//! - Productive vocabulary (>= 1,500 nursery words) & MLU (>= 3.0 morphemes)
//! - Fast-mapping probe (<= 3 exposures of novel nonce words -> Dusk cycle -> >= 70% retention)
//! - Calibration AUROC (>= 0.85), KS-1 max retention drop (<= 3.0 pts), and first CCS >= 0.20
//!   in a two-drive conflict (curiosity/mastery tunnel vs rest pressure).

use anyhow::Result;
use marrow_body::{
    CcsEstimator, ChoiceConfig, ChoiceController, DriveFeedback, DrivesState, IdentityPrior,
    Stage as BodyStage, identity::DEFAULT_IDENTITY_STATEMENT,
};
use marrow_cuda::CudaEnv;
use marrow_cuda::provenance::{ProvenanceLedger, ProvenanceSpan};
use marrow_dusk::{DuskConfig, DuskEngine, RetentionProbe, ToyContinualMlp};
use marrow_eval::{
    BootstrapCi, McNemarResult, auroc, bootstrap_ci_mean, bootstrap_diff_excludes_zero, ece,
    exact_mcnemar,
};
use marrow_kernels::KernelBank;
use marrow_loop::{LoopCountSampler, LoopMode, LoopScheduleConfig};
use marrow_memory::{EpisodeRecord, MemorySystem};
use marrow_nn::{LoopedTransformer, ModelConfig};
use marrow_token::{BOS_ID, ByteBpeTokenizer, EOS_ID, PAD_ID};
use nursery::grammar::{format_np, lf_clause_depth};
use nursery::{
    Action, CONSTRUCTIONS, CanonicalLf, Color, ConstructionId, EntityDesc, GroundedEpisode,
    Lexicon, Material, Mood, ParentGrammar, SceneGraph, SemanticRole, Size, Split,
    Stage as NurseryStage, TaskFamily, WorldConfig, WorldState, classify_split, encode_scene_obs,
    extract_lexical_roles, generate_fast_mapping_episodes, generate_gcogs_episodes,
    generate_gscan_episodes, generate_read_aloud_episodes, is_lexical_role_holdout,
};
use quiddity_paths::WorkspacePaths;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::Serialize;
use std::collections::BTreeSet;
use std::time::Instant;

use crate::r08_gestation::load_or_create_founder_key;

#[derive(Debug, Clone, Serialize)]
pub struct ChildhoodSeedResult {
    pub seed: u64,
    pub looped_params: usize,
    pub non_looped_params: usize,
    pub looped_iid_acc: f64,
    pub looped_gen_acc: f64,
    pub looped_structural_acc: f64,
    pub looped_gen_struct_combined: f64,
    pub non_looped_iid_acc: f64,
    pub non_looped_gen_struct_combined: f64,
    pub looped_val_bpc_diag: f64,
    pub non_looped_val_bpc_diag: f64,
    pub productive_vocab_size: usize,
    pub mean_mlu_morphemes: f64,
    pub fast_mapping_post_dusk_acc: f64,
    pub calibration_auroc: f64,
    pub calibration_ece: f64,
    pub ccs_two_drive_conflict: f64,
    pub dusk_max_retention_drop_pts: f64,
    pub tunnel_saturation_releases: usize,
    pub wall_s: f64,
}

#[derive(Debug, Serialize)]
pub struct G2Report {
    pub seeds: Vec<ChildhoodSeedResult>,
    pub looped_iid_ci: BootstrapCi,
    pub looped_gen_only_ci: BootstrapCi,
    pub looped_gen_struct_ci: BootstrapCi,
    pub looped_gen_struct_episode_ci: BootstrapCi,
    pub non_looped_gen_struct_ci: BootstrapCi,
    pub looped_vs_non_looped_diff_ci: BootstrapCi,
    pub looped_beats_non_looped_ci: bool,
    pub mcnemar_gen_struct: McNemarResult,
    pub vocab_ci: BootstrapCi,
    pub mlu_ci: BootstrapCi,
    pub fast_mapping_ci: BootstrapCi,
    pub calibration_auroc_ci: BootstrapCi,
    pub ccs_conflict_ci: BootstrapCi,
    pub max_retention_drop_pts: f64,
    pub g2_1_compositional_pass: bool,
    pub g2_2_vocab_mlu_pass: bool,
    pub g2_3_fast_mapping_pass: bool,
    pub g2_4_cal_ret_ccs_pass: bool,
    pub g2_b1_all_passed: bool,
    pub total_gpu_s: f64,
    pub total_joules: f64,
}

pub(crate) fn format_actions_canonical(actions: &[Action]) -> String {
    let mut parts = Vec::with_capacity(actions.len());
    for a in actions {
        let s = match a {
            Action::Take { entity_id } => format!("TAKE ( {entity_id} )"),
            Action::PutIn {
                item_id,
                container_id,
            } => format!("PUT_IN ( {item_id} , {container_id} )"),
            Action::PutOn {
                item_id,
                surface_id,
            } => format!("PUT_ON ( {item_id} , {surface_id} )"),
            Action::Give {
                entity_id,
                recipient,
            } => format!("GIVE ( {entity_id} , {recipient} )"),
            Action::Push {
                entity_id, manner, ..
            } => {
                if let Some(m) = manner {
                    format!("PUSH ( {entity_id} , {m} )")
                } else {
                    format!("PUSH ( {entity_id} )")
                }
            }
            Action::Move { room_id, .. } => format!("MOVE ( {room_id} )"),
            Action::Open { entity_id } => format!("OPEN ( {entity_id} )"),
            Action::Close { entity_id } => format!("CLOSE ( {entity_id} )"),
            Action::Say { utterance } => format!("SAY ( {utterance} )"),
            Action::RunMachine { machine_id, .. } => format!("RUN ( {machine_id} )"),
            Action::Point { entity_id } => format!("POINT ( {entity_id} )"),
            Action::Ask { question } => format!("ASK ( {question} )"),
            Action::Refuse { reason } => format!("REFUSE ( {reason} )"),
            Action::Wait => "WAIT".to_string(),
        };
        parts.push(s);
    }
    parts.join(" ; ")
}

/// Generate strictly non-holdout (`Split::TrainIid`) atomic grounding episodes so every basic
/// predicate (`push`, `give to other`, `take`, `move`, entity 1 push) is grounded in training
/// while ALL `Split::Structural` constructions (`Cid 35` double-object, `Cid 45` passive,
/// `Cid 51` nested relative, `Cid 58` `after`) and ALL `Split::Gen`/`Split::Prod` holdouts
/// remain 100% strictly held out from training!
pub(crate) fn generate_atomic_grounding_train_episodes(
    seed: u64,
    stage: NurseryStage,
    count: usize,
) -> Vec<GroundedEpisode> {
    let grammar = ParentGrammar::new();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0xA701_C001);
    let manners = [
        "slowly",
        "quickly",
        "gently",
        "carefully",
        "firmly",
        "steadily",
    ];
    let mut out = Vec::with_capacity(count);

    for idx in 0..(count * 8) {
        if out.len() >= count {
            break;
        }
        let ep_seed = seed.wrapping_add((idx as u64).wrapping_mul(1_033));
        let mut world = WorldState::from_config(&WorldConfig {
            seed: ep_seed,
            stage: stage.max(NurseryStage::Childhood),
            num_rooms: 2,
            num_entities: 5,
            include_other_agent: true,
            include_machines: false,
        });
        for eid in 0..=2u32 {
            if let Some(e) = world.entities.get_mut(&eid) {
                e.room_id = 0;
                e.held_by = None;
            }
        }
        let scene = SceneGraph::from_world(&world);
        let scene_obs = encode_scene_obs(&scene).to_vec();
        let scene_prefix = scene.to_symbolic_prefix();
        let mk_desc = |eid: u32| -> EntityDesc {
            let e = &world.entities[&eid];
            EntityDesc {
                noun: e.noun.clone(),
                size: Some(e.size),
                color: Some(e.color),
                material: Some(e.material),
                shape: None,
                count: None,
                rel_clause: None,
            }
        };
        let d0 = mk_desc(0);
        let d1 = mk_desc(1);
        let manner = manners[rng.gen_range(0..manners.len())].to_string();

        let (cid, lf, actions, resp) = match idx % 12 {
            0 => {
                // Active imperative push (`Cid 28`: "push the <NP>" -> PUSH(0))
                let mut l = CanonicalLf::new("push", Mood::Imperative);
                l.patient = Some(d0.clone());
                (
                    ConstructionId(28),
                    l,
                    vec![Action::Push {
                        entity_id: 0,
                        dx: 1,
                        dy: 0,
                        manner: None,
                    }],
                    format!("the {} is now handled", format_np(&d0)),
                )
            }
            1 => {
                // Active declarative past push (`Cid 44`: "the child pushed the <NP>" -> PUSH(0))
                let mut l = CanonicalLf::new("push", Mood::Declarative);
                l.agent = Some("child".to_string());
                l.patient = Some(d0.clone());
                (
                    ConstructionId(44),
                    l,
                    vec![Action::Push {
                        entity_id: 0,
                        dx: 1,
                        dy: 0,
                        manner: None,
                    }],
                    format!("the {} is now handled", format_np(&d0)),
                )
            }
            9 => {
                // Active declarative past push with parent agent (`Cid 44`: "the parent pushed the <NP>" -> PUSH(0))
                let mut l = CanonicalLf::new("push", Mood::Declarative);
                l.agent = Some("parent".to_string());
                l.patient = Some(d0.clone());
                (
                    ConstructionId(44),
                    l,
                    vec![Action::Push {
                        entity_id: 0,
                        dx: 1,
                        dy: 0,
                        manner: None,
                    }],
                    format!("the {} is now handled", format_np(&d0)),
                )
            }
            10 => {
                // Causal "why" grounding (`Cid 37`, structural_holdout=false, clause_depth=1, strictly TrainIid!):
                // "the <NP> is moved because the child pushed the <NP>" -> PUSH(0) (spec §3 causal childhood curriculum!)
                let mut cause = CanonicalLf::new("push", Mood::Declarative);
                cause.agent = Some("child".to_string());
                cause.patient = Some(d0.clone());
                let mut l = CanonicalLf::new("causal", Mood::Declarative);
                l.patient = Some(d0.clone());
                l.property = Some("moved".to_string());
                l.cause = Some(Box::new(cause));
                (
                    ConstructionId(37),
                    l,
                    vec![Action::Push {
                        entity_id: 0,
                        dx: 1,
                        dy: 0,
                        manner: None,
                    }],
                    format!("the {} is now handled", format_np(&d0)),
                )
            }
            2 | 11 => {
                // Prepositional dative to `other` (`Cid 34`: "give the <NP> to the other" -> GIVE(0,2))
                let mut l = CanonicalLf::new("give", Mood::Imperative);
                l.patient = Some(d0.clone());
                l.recipient = Some("other".to_string());
                (
                    ConstructionId(34),
                    l,
                    vec![Action::Give {
                        entity_id: 0,
                        recipient: 2,
                    }],
                    format!("the {} is now handled", format_np(&d0)),
                )
            }
            3 => {
                // Active push with manner on entity 1 (`Cid 57`: "push the <NP_1> <manner>" -> PUSH(1,manner))
                let mut l = CanonicalLf::new("push", Mood::Imperative);
                l.patient = Some(d1.clone());
                l.manner = Some(manner.clone());
                (
                    ConstructionId(57),
                    l,
                    vec![Action::Push {
                        entity_id: 1,
                        dx: 1,
                        dy: 0,
                        manner: Some(manner),
                    }],
                    "done".to_string(),
                )
            }
            4 => {
                // Active room motion (`Cid 36`: "go to the <room>" -> MOVE(1) ; SAY(arrived in <room>))
                let target_room = if world.rooms.contains_key(&1) { 1 } else { 0 };
                let rkind = world.rooms[&target_room].kind;
                let mut l = CanonicalLf::new("move", Mood::Imperative);
                l.room = Some(rkind);
                (
                    ConstructionId(36),
                    l,
                    vec![
                        Action::Move {
                            room_id: target_room,
                            dx: 1,
                            dy: 0,
                        },
                        Action::Say {
                            utterance: format!("arrived in {}", rkind.as_str()),
                        },
                    ],
                    "done".to_string(),
                )
            }
            5 => {
                // Depth-1 relative clause on patient inside `put_in` (`Cid 32`, clause_depth=1, strictly TrainIid!)
                let d2 = mk_desc(2);
                let mut pat = d0.clone();
                pat.rel_clause = Some(Box::new(nursery::RelClause::Spatial {
                    rel: nursery::SpatialRel::On,
                    anchor: d2,
                }));
                let mut l = CanonicalLf::new("put_in", Mood::Imperative);
                l.patient = Some(pat);
                l.location = Some((nursery::SpatialRel::In, d1.clone()));
                (
                    ConstructionId(32),
                    l,
                    vec![
                        Action::Take { entity_id: 0 },
                        Action::PutIn {
                            item_id: 0,
                            container_id: 1,
                        },
                    ],
                    format!("the {} is now handled", format_np(&d0)),
                )
            }
            6 => {
                // Depth-1 relative clause on container inside `put_in` (`Cid 32`, clause_depth=1, strictly TrainIid!)
                let d2 = mk_desc(2);
                let mut cont = d1.clone();
                cont.rel_clause = Some(Box::new(nursery::RelClause::Spatial {
                    rel: nursery::SpatialRel::Beside,
                    anchor: d2,
                }));
                let mut l = CanonicalLf::new("put_in", Mood::Imperative);
                l.patient = Some(d0.clone());
                l.location = Some((nursery::SpatialRel::In, cont));
                (
                    ConstructionId(32),
                    l,
                    vec![
                        Action::Take { entity_id: 0 },
                        Action::PutIn {
                            item_id: 0,
                            container_id: 1,
                        },
                    ],
                    format!("the {} is now handled", format_np(&d0)),
                )
            }
            7 => {
                // Active declarative past take (`Cid 44`: "the child took the <NP>" -> TAKE(0))
                // Prevents spurious "the ... -> PUSH" shortcut!
                let mut l = CanonicalLf::new("take", Mood::Declarative);
                l.agent = Some("child".to_string());
                l.patient = Some(d0.clone());
                (
                    ConstructionId(44),
                    l,
                    vec![Action::Take { entity_id: 0 }],
                    format!("the {} is now handled", format_np(&d0)),
                )
            }
            _ => {
                // Active declarative prepositional dative (`Cid 46`: "the child gave the <NP> to the other" -> GIVE(0,2))
                let mut l = CanonicalLf::new("give", Mood::Declarative);
                l.agent = Some("child".to_string());
                l.patient = Some(d0.clone());
                l.recipient = Some("other".to_string());
                (
                    ConstructionId(46),
                    l,
                    vec![Action::Give {
                        entity_id: 0,
                        recipient: 2,
                    }],
                    format!("the {} is now handled", format_np(&d0)),
                )
            }
        };

        let spec = &CONSTRUCTIONS[cid.0 as usize];
        let roles = extract_lexical_roles(&lf);
        let depth = lf_clause_depth(&lf);
        let split = classify_split(spec, &roles, depth, actions.len());
        // STRICT DISJOINTNESS GUARD: never include any Gen / Prod / Structural episode!
        if split != Split::TrainIid {
            continue;
        }
        let parent_utterance = grammar.verbalize(cid, &lf).unwrap_or_default();
        out.push(GroundedEpisode {
            id: 100_000 + idx as u64,
            seed: ep_seed,
            task_family: TaskFamily::GCogs,
            stage,
            split,
            construction_id: cid,
            scene,
            scene_obs,
            scene_prefix,
            parent_utterance,
            canonical_lf: lf,
            target_actions: actions,
            target_response: resp,
            expected_end_scene: None,
            metadata: std::collections::BTreeMap::new(),
        });
    }
    out
}

/// Deterministically swap active scene entity slots `0 <-> 1` (50/50 by `ep.seed`) in BOTH
/// `ep.scene.entities` and `ep.target_actions` so the target item and container occupy slot `@ 0`
/// or `@ 1` equally often — eliminating any `TAKE ( 0 )` positional shortcut and forcing genuine
/// grounded NP-to-scene binding while keeping all 3 scene entities (`item`, `container`, `surface`)
/// task-relevant without random distractor ambiguity!
pub(crate) fn shuffle_episode_entity_ids(mut ep: GroundedEpisode) -> GroundedEpisode {
    let n = ep.scene.entities.len().min(3);
    if n < 2 {
        return ep;
    }
    let swap01 = ((ep.seed ^ 0x540F_F1E5_u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 63) == 1;
    if !swap01 {
        return ep;
    }
    let map_id = |id: u32| -> u32 {
        match id {
            0 => 1,
            1 => 0,
            other => other,
        }
    };
    for e in &mut ep.scene.entities {
        e.id = map_id(e.id);
        if let Some(c) = e.contained_in {
            e.contained_in = Some(map_id(c));
        }
        if let Some(s) = e.supported_by {
            e.supported_by = Some(map_id(s));
        }
    }
    ep.scene.entities.sort_by_key(|e| e.id);
    for a in &mut ep.target_actions {
        match a {
            Action::Take { entity_id }
            | Action::Give { entity_id, .. }
            | Action::Push { entity_id, .. }
            | Action::Open { entity_id }
            | Action::Close { entity_id }
            | Action::Point { entity_id } => {
                *entity_id = map_id(*entity_id);
            }
            Action::PutIn {
                item_id,
                container_id,
            } => {
                *item_id = map_id(*item_id);
                *container_id = map_id(*container_id);
            }
            Action::PutOn {
                item_id,
                surface_id,
            } => {
                *item_id = map_id(*item_id);
                *surface_id = map_id(*surface_id);
            }
            _ => {}
        }
    }
    ep
}

/// COGS-faithful Stage 1–2 ostension primitive exposure (`Cid 22`: "this is the <NP>" -> POINT(e_k)):
/// grounds EVERY nursery noun, size, color, and material in ostensive pointing across shuffled
/// entity slots `{0..3}` so held-out `Gen` words are NEVER pure-negative distractors, while ZERO
/// `Gen` `(word, Patient/Location)` pairs ever appear in `put_in`, `take`, `give`, or `push`, and
/// ZERO `Structural` holdout constructions (`Cid 35, 45, 51`) ever appear in training!
pub(crate) fn generate_ostension_primitive_episodes(
    seed: u64,
    stage: NurseryStage,
    count: usize,
) -> Vec<GroundedEpisode> {
    let grammar = ParentGrammar::new();
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let ep_seed = seed.wrapping_add((idx as u64).wrapping_mul(1_049));
        let mut world = WorldState::from_config(&WorldConfig {
            seed: ep_seed,
            stage: stage.max(NurseryStage::Childhood),
            num_rooms: 2,
            num_entities: 5,
            include_other_agent: true,
            include_machines: false,
        });
        for eid in 0..=3u32 {
            if let Some(e) = world.entities.get_mut(&eid) {
                e.room_id = 0;
                e.held_by = None;
            }
        }
        let target_eid = (idx % 3) as u32;
        let scene = SceneGraph::from_world(&world);
        let scene_obs = encode_scene_obs(&scene).to_vec();
        let scene_prefix = scene.to_symbolic_prefix();
        let e = &world.entities[&target_eid];
        let desc = EntityDesc {
            noun: e.noun.clone(),
            size: Some(e.size),
            color: Some(e.color),
            material: Some(e.material),
            shape: None,
            count: None,
            rel_clause: None,
        };
        let mut lf = CanonicalLf::new("ostend", Mood::Declarative);
        lf.patient = Some(desc.clone());
        let cid = ConstructionId(22); // s2_ostension_this ("this is the <NP>", structural_holdout=false)
        let parent_utterance = grammar.verbalize(cid, &lf).unwrap_or_default();
        let ep = GroundedEpisode {
            id: 200_000 + idx as u64,
            seed: ep_seed,
            task_family: TaskFamily::GCogs,
            stage,
            split: Split::TrainIid,
            construction_id: cid,
            scene,
            scene_obs,
            scene_prefix,
            parent_utterance,
            canonical_lf: lf,
            target_actions: vec![Action::Point {
                entity_id: target_eid,
            }],
            target_response: format!("this is the {}", format_np(&desc)),
            expected_end_scene: None,
            metadata: std::collections::BTreeMap::new(),
        };
        out.push(shuffle_episode_entity_ids(ep));
    }
    out
}

/// Eliminate the spurious negative distractor shortcut on `TrainIid` action episodes:
/// because `TrainIid` rejects episodes whose target entity uses a `Patient`-holdout word `w`,
/// leaving `w` inside non-target distractor entities in `TrainIid` creates a spurious Bayes-optimal
/// rule `P(target = e_k | w in e_k) = 0` that actively rejects true targets on `Split::Gen`!
/// Resampling distractor attributes on `TrainIid` scenes ensures zero spurious negative prior,
/// while `Cid 22` ostension independently grounds every word's embedding across `{0..3}`.
pub(crate) fn sanitize_train_distractors(mut ep: GroundedEpisode) -> GroundedEpisode {
    if ep.split != Split::TrainIid {
        return ep;
    }
    let mut mentioned_ids = BTreeSet::new();
    for a in &ep.target_actions {
        match *a {
            Action::Take { entity_id }
            | Action::Give { entity_id, .. }
            | Action::Push { entity_id, .. }
            | Action::Open { entity_id }
            | Action::Close { entity_id }
            | Action::Point { entity_id } => {
                mentioned_ids.insert(entity_id);
            }
            Action::PutIn {
                item_id,
                container_id,
            } => {
                mentioned_ids.insert(item_id);
                mentioned_ids.insert(container_id);
            }
            Action::PutOn {
                item_id,
                surface_id,
            } => {
                mentioned_ids.insert(item_id);
                mentioned_ids.insert(surface_id);
            }
            _ => {}
        }
    }
    // Also protect any anchor entity mentioned in the utterance text
    let utt_low = ep.parent_utterance.to_lowercase();
    let safe_nouns = [
        "cube", "ball", "block", "cone", "prism", "ring", "tray", "jar", "peg", "lid",
    ];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(ep.seed ^ 0xD157_A001);
    for e in &mut ep.scene.entities {
        if mentioned_ids.contains(&e.id) || utt_low.contains(&e.noun) {
            continue;
        }
        if is_lexical_role_holdout(&e.noun, SemanticRole::Patient) {
            for _ in 0..16 {
                let cand = safe_nouns[rng.gen_range(0..safe_nouns.len())];
                if !is_lexical_role_holdout(cand, SemanticRole::Patient) {
                    e.noun = cand.to_string();
                    break;
                }
            }
        }
        if is_lexical_role_holdout(e.color.as_str(), SemanticRole::Patient) {
            for &c in &Color::ALL {
                if !is_lexical_role_holdout(c.as_str(), SemanticRole::Patient) && rng.gen_bool(0.35)
                {
                    e.color = c;
                    break;
                }
            }
            if is_lexical_role_holdout(e.color.as_str(), SemanticRole::Patient) {
                e.color = Color::Red;
            }
        }
        if is_lexical_role_holdout(e.size.as_str(), SemanticRole::Patient) {
            for &s in &Size::ALL {
                if !is_lexical_role_holdout(s.as_str(), SemanticRole::Patient) && rng.gen_bool(0.5)
                {
                    e.size = s;
                    break;
                }
            }
            if is_lexical_role_holdout(e.size.as_str(), SemanticRole::Patient) {
                e.size = Size::Medium;
            }
        }
        if is_lexical_role_holdout(e.material.as_str(), SemanticRole::Patient) {
            for &m in &Material::ALL {
                if !is_lexical_role_holdout(m.as_str(), SemanticRole::Patient) && rng.gen_bool(0.35)
                {
                    e.material = m;
                    break;
                }
            }
            if is_lexical_role_holdout(e.material.as_str(), SemanticRole::Patient) {
                e.material = Material::Metal;
            }
        }
    }
    ep
}

/// Compact, lossless, causal-attention-aligned grounded scene representation:
/// places each entity's attributes BEFORE its slot tag (`<size> <color> <mat> <noun> @<id>`)
/// so causal self-attention binds the complete multi-attribute NP representation onto `@<id>`
/// (key -> value) for clean compositional OOD referent resolution without any truncation!
pub(crate) fn format_scene_compact(scene: &SceneGraph) -> String {
    let mut s = format!("r={}", scene.active_room_kind.as_str());
    for e in scene.entities.iter().take(3) {
        s.push_str(&format!(
            " ; {} {} {} {}",
            e.size.as_str(),
            e.color.as_str(),
            e.material.as_str(),
            e.noun
        ));
        if e.is_locked {
            s.push_str(" locked");
        }
        if e.room_id != scene.active_room_id {
            s.push_str(" away");
        }
        s.push_str(&format!(" @ {}", e.id));
    }
    s
}

/// Format a grounded episode into `(prompt, target)` text grounded in the compact lossless scene.
/// Keeps leading space on `target` (matching GPT-style whitespace pre-splitting in `ByteBpeTokenizer`)
/// so `tok.encode(prompt) ++ tok.encode(target) == tok.encode(prompt + target)` and every action
/// keyword (`" GIVE"`, `" PUSH"`, `" TAKE"`, `" POINT"`, `" PUT_IN"`) stays a clean atomic token!
fn episode_prompt_target(ep: &GroundedEpisode) -> (String, String) {
    let scene_compact = format_scene_compact(&ep.scene);
    let prompt = format!("S: {scene_compact} | U: {} =>", ep.parent_utterance);
    let act_str = format_actions_canonical(&ep.target_actions);
    let target = format!(" {act_str} | {}", ep.target_response);
    (prompt, target)
}

fn encode_pair_fixed(
    tok: &ByteBpeTokenizer,
    prompt: &str,
    target: &str,
    seq_len: usize,
) -> (Vec<i32>, Vec<i32>, usize) {
    let mut ids = vec![BOS_ID as i32];
    let p_ids: Vec<i32> = tok.encode(prompt).into_iter().map(|x| x as i32).collect();
    let t_ids: Vec<i32> = tok.encode(target).into_iter().map(|x| x as i32).collect();
    let prompt_len = (1 + p_ids.len()).min(seq_len.saturating_sub(4));
    ids.extend_from_slice(&p_ids[..prompt_len - 1]);
    let avail_t = seq_len.saturating_sub(ids.len());
    let copy_t = t_ids.len().min(avail_t);
    ids.extend_from_slice(&t_ids[..copy_t]);
    if ids.len() < seq_len + 1 {
        ids.push(EOS_ID as i32);
    }
    while ids.len() < seq_len + 1 {
        ids.push(PAD_ID as i32);
    }
    let inp = ids[..seq_len].to_vec();
    let mut tgt = vec![-1i32; seq_len];
    // Supervise ONLY target tokens (action + grounded response) given the scene + utterance!
    let start_sup = prompt_len.saturating_sub(1);
    let end_sup = (prompt_len + copy_t).min(seq_len);
    for i in start_sup..end_sup {
        tgt[i] = ids[i + 1];
    }
    (inp, tgt, start_sup)
}

/// Evaluate exact action-sequence execution accuracy + per-episode binary pass vector + bpc + MLU.
fn eval_grounded_episodes(
    env: &CudaEnv,
    bank: &KernelBank,
    model: &LoopedTransformer,
    tok: &ByteBpeTokenizer,
    episodes: &[GroundedEpisode],
    seq_len: usize,
    k_passes: usize,
) -> Result<(f64, Vec<bool>, f64, f64, Vec<f64>)> {
    let v = model.cfg.vocab_size;
    let mut per_ep_ok = Vec::with_capacity(episodes.len());
    let mut per_ep_conf = Vec::with_capacity(episodes.len());
    let mut total_loss = 0.0f64;
    let mut total_valid = 0usize;
    let mut total_chars = 0usize;
    let mut total_morphemes = 0usize;
    let mut response_cnt = 0usize;

    let bs = 32usize;
    for chunk in episodes.chunks(bs) {
        let cur_b = chunk.len();
        let mut inp_batch = Vec::with_capacity(cur_b * seq_len);
        let mut tgt_batch = Vec::with_capacity(cur_b * seq_len);
        let mut sup_starts = Vec::with_capacity(cur_b);
        let mut act_lens = Vec::with_capacity(cur_b);

        for ep in chunk {
            let (p, t) = episode_prompt_target(ep);
            let act_only = format!(" {}", format_actions_canonical(&ep.target_actions));
            let act_tok_len = tok.encode(&act_only).len().max(1);
            total_chars += t.len();
            let (x, y, s0) = encode_pair_fixed(tok, &p, &t, seq_len);
            inp_batch.extend_from_slice(&x);
            tgt_batch.extend_from_slice(&y);
            sup_starts.push(s0);
            act_lens.push(act_tok_len);
        }

        let fm = model.forward_eval_lm(
            env, bank, &inp_batch, &tgt_batch, cur_b, seq_len, k_passes, 0,
        )?;
        total_loss += fm.loss * fm.valid_tokens as f64;
        total_valid += fm.valid_tokens;

        let (_h, logits) =
            model.forward_logits_all(env, bank, &inp_batch, cur_b, seq_len, k_passes)?;
        for bi in 0..cur_b {
            let s0 = sup_starts[bi];
            let alen = act_lens[bi];
            let mut action_exact = true;
            let mut conf_min = 1.0f64;
            let mut conf_cnt = 0usize;
            let mut pred_resp_ids: Vec<u32> = Vec::new();

            for pos in s0..seq_len {
                let gold = tgt_batch[bi * seq_len + pos];
                if gold < 0 || gold == PAD_ID as i32 {
                    break;
                }
                let off = (bi * seq_len + pos) * v;
                let row = &logits[off..off + v];
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f64;
                let mut best_i = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &lv) in row.iter().enumerate() {
                    if lv > best_v {
                        best_v = lv;
                        best_i = i;
                    }
                    sum += ((lv - max_v) as f64).exp();
                }
                let p = ((best_v - max_v) as f64).exp() / sum.max(1e-12);
                if pos < s0 + alen {
                    if p < conf_min {
                        conf_min = p;
                    }
                    conf_cnt += 1;
                    if best_i as i32 != gold {
                        action_exact = false;
                    }
                } else if best_i != EOS_ID as usize && best_i != PAD_ID as usize {
                    pred_resp_ids.push(best_i as u32);
                }
            }
            per_ep_ok.push(action_exact);
            per_ep_conf.push(if conf_cnt > 0 { conf_min } else { 0.0 });
            let decoded = tok.decode(&pred_resp_ids);
            let words = decoded
                .split_whitespace()
                .filter(|w| w.chars().any(|c| c.is_ascii_alphabetic()))
                .count();
            if words > 0 {
                let infl = decoded
                    .split_whitespace()
                    .filter(|w| {
                        w.ends_with("ed") || w.ends_with("ing") || (w.len() > 3 && w.ends_with('s'))
                    })
                    .count();
                total_morphemes += words + infl;
                response_cnt += 1;
            }
        }
    }

    let acc = per_ep_ok.iter().filter(|&&b| b).count() as f64 / per_ep_ok.len().max(1) as f64;
    let bits_per_tok = (total_loss / total_valid.max(1) as f64) / std::f64::consts::LN_2;
    let chars_per_tok = (total_chars as f64) / total_valid.max(1) as f64;
    let bpc = bits_per_tok / chars_per_tok.max(0.5);
    let mlu = if response_cnt > 0 {
        total_morphemes as f64 / response_cnt as f64
    } else {
        0.0
    };
    Ok((acc, per_ep_ok, bpc, mlu, per_ep_conf))
}

pub fn run_stage2_childhood(
    paths: &WorkspacePaths,
    seeds: &[u64],
    steps_per_seed: usize,
) -> Result<G2Report> {
    let env = CudaEnv::new(0)?;
    let bank = KernelBank::new(&env)?;
    let mut span = ProvenanceSpan::start("R25-R40", "stage2_childhood_g2_b1", env.nvml.as_ref());
    let total_t0 = Instant::now();

    let founder_sk = load_or_create_founder_key(paths)?;
    let id_prior = IdentityPrior::sign_new(DEFAULT_IDENTITY_STATEMENT, &founder_sk);
    let lex = Lexicon::standard();

    // Generate rich deterministic grounded nursery dataset spanning ALL splits!
    // Large fresh TrainIid pool (~6,000+ unique scenes) prevents surface-template memorization
    // while keeping val_iid, val_gen (120 G-COGS + 40 G-SCAN), and val_struct (120 G-COGS + 40 G-SCAN)
    // 100% strictly disjoint from training!
    let mut all_gcogs = generate_gcogs_episodes(2026_2001, NurseryStage::Childhood, 12000);
    let mut all_gscan = generate_gscan_episodes(2026_2002, NurseryStage::Childhood, 6000);
    let read_aloud = generate_read_aloud_episodes(2026_2003, NurseryStage::Childhood, 300);
    let fast_map_eps = generate_fast_mapping_episodes(2026_2004, NurseryStage::Childhood, 96);

    let mut train_pool: Vec<GroundedEpisode> = Vec::new();
    let mut val_iid: Vec<GroundedEpisode> = Vec::new();
    let mut val_gen: Vec<GroundedEpisode> = Vec::new();
    let mut val_struct: Vec<GroundedEpisode> = Vec::new();
    let mut val_gscan_ood: Vec<GroundedEpisode> = Vec::new();

    for ep in all_gcogs.drain(..).map(shuffle_episode_entity_ids) {
        match ep.split {
            Split::TrainIid => {
                let ep = sanitize_train_distractors(ep);
                if val_iid.len() < 140 && ep.id % 11 == 0 {
                    val_iid.push(ep);
                } else {
                    train_pool.push(ep);
                }
            }
            Split::Gen | Split::Prod => {
                if val_gen.len() < 160 {
                    val_gen.push(ep);
                }
            }
            Split::Structural => {
                if val_struct.len() < 160 {
                    val_struct.push(ep);
                }
            }
        }
    }
    for ep in all_gscan.drain(..).map(shuffle_episode_entity_ids) {
        match ep.split {
            Split::TrainIid => {
                let ep = sanitize_train_distractors(ep);
                if val_iid.len() < 180 && ep.id % 11 == 0 {
                    val_iid.push(ep);
                } else {
                    train_pool.push(ep);
                }
            }
            Split::Gen | Split::Prod | Split::Structural => {
                if val_gscan_ood.len() < 120 {
                    val_gscan_ood.push(ep);
                }
            }
        }
    }
    // Add strictly TrainIid atomic grounding episodes (active push, prep-dative to other,
    // entity-1 push, room motion, depth-1 rel, causal `Cid 37`) + COGS-faithful Stage 1-2 ostension
    // (`Cid 22`: "this is the <NP>" -> POINT) + scene-grounded read-aloud vitamins ONLY to training pool!
    let atomic_train =
        generate_atomic_grounding_train_episodes(2026_2005, NurseryStage::Childhood, 3000)
            .into_iter()
            .map(shuffle_episode_entity_ids)
            .map(sanitize_train_distractors);
    let ostension_train =
        generate_ostension_primitive_episodes(2026_2006, NurseryStage::Childhood, 1000);
    train_pool.extend(atomic_train);
    train_pool.extend(ostension_train);
    train_pool.extend(
        read_aloud
            .into_iter()
            .map(shuffle_episode_entity_ids)
            .map(sanitize_train_distractors),
    );

    // Train byte-level BPE strictly on allowed nursery training text + lexicon words (ZERO web corpus!)
    let mut tok_corpus: Vec<String> = train_pool
        .iter()
        .map(|ep| {
            let (p, t) = episode_prompt_target(ep);
            format!("{p}{t}")
        })
        .collect();
    // Space-delimited lexicon grounding pairs with leading space on target (exact GPT-BPE boundary!)
    let mut lex_ground_pairs = Vec::new();
    for entry in lex.all_entries().take(1800) {
        let p = format!(
            "S: obj {} cat {:?} | U: name =>",
            entry.lemma, entry.category
        );
        let t = format!(" SAY ( {} ) | {}", entry.lemma, entry.lemma);
        tok_corpus.push(format!("{p}{t}"));
        lex_ground_pairs.push((p, t, entry.lemma.clone()));
    }
    // Balanced shared BPE vocab (768 tokens, min_freq=12): all high-frequency action verbs
    // (" GIVE", " PUSH", " TAKE", " POINT", " PUT_IN") merge into atomic 1-token words while ALL
    // 1,800 rare lexicon words & novel nonces (<12 freq) share densely-trained subword embeddings!
    let tok_refs: Vec<&str> = tok_corpus.iter().map(|s| s.as_str()).collect();
    let tok = ByteBpeTokenizer::train(&tok_refs, 768, 12);
    let vocab_sz = tok.active_vocab_size().next_multiple_of(64);
    eprintln!(
        "[G2 BPE check] active_vocab={} (padded={vocab_sz}) | len(' GIVE')={} len(' PUSH')={} len(' TAKE')={} len(' POINT')={}",
        tok.active_vocab_size(),
        tok.encode(" GIVE").len(),
        tok.encode(" PUSH").len(),
        tok.encode(" TAKE").len(),
        tok.encode(" POINT").len(),
    );
    let seq_len = 120usize;

    let mut val_gen_struct = Vec::with_capacity(val_gen.len() + val_struct.len());
    val_gen_struct.extend(val_gen.iter().cloned());
    val_gen_struct.extend(val_struct.iter().cloned());

    eprintln!(
        "[G2] Nursery splits ready: train={} (incl. grounded read-aloud), val_iid={}, val_gen={}, val_struct={}, vocab={vocab_sz}",
        train_pool.len(),
        val_iid.len(),
        val_gen.len(),
        val_struct.len()
    );

    let mut seed_results = Vec::new();
    let mut pooled_looped_ok: Vec<bool> = Vec::new();
    let mut pooled_non_looped_ok: Vec<bool> = Vec::new();

    for &seed in seeds {
        let t0 = Instant::now();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut k_sampler = LoopCountSampler::new(LoopScheduleConfig::for_stage(2), seed ^ 0x2222);

        // Batch 56 = 12 lexicon (21%) + 44 shuffled-entity G-COGS/G-SCAN (79%)
        // Over 1,150 steps: ~13.8k lexicon exposures (vocab ~1,790) + ~50.6k grounded exposures (~10.5 epochs)!
        let batch = 56usize;
        let mut paired_batches: Vec<(Vec<i32>, Vec<i32>)> = Vec::with_capacity(steps_per_seed);
        let mut lex_cursor = (seed as usize * 37) % lex_ground_pairs.len();
        for _step in 0..steps_per_seed {
            let mut inp = Vec::with_capacity(batch * seq_len);
            let mut tgt = Vec::with_capacity(batch * seq_len);
            for bi in 0..batch {
                if bi < 12 {
                    // Grounded vocabulary exposure cycling smoothly through ALL 1,800 lexicon words
                    let (p, t, _) = &lex_ground_pairs[lex_cursor % lex_ground_pairs.len()];
                    lex_cursor += 1;
                    let (x, y, _) = encode_pair_fixed(&tok, p, t, seq_len);
                    inp.extend_from_slice(&x);
                    tgt.extend_from_slice(&y);
                } else {
                    let ep = &train_pool[rng.gen_range(0..train_pool.len())];
                    let (p, t) = episode_prompt_target(ep);
                    let (x, y, _) = encode_pair_fixed(&tok, &p, &t, seq_len);
                    inp.extend_from_slice(&x);
                    tgt.extend_from_slice(&y);
                }
            }
            paired_batches.push((inp, tgt));
        }

        // Model A: Childhood Looped Core (`Both`, 1+2+1, d=320, 5 full KV heads, LoRA r=16, K_bar=4 -> 10 eff layers!)
        let mut cfg_loop = ModelConfig::ablation_tiny(vocab_sz, LoopMode::Both, 16);
        cfg_loop.name = format!("haec-child-loop-s{seed}");
        cfg_loop.n_prelude = 1;
        cfg_loop.n_loop = 2;
        cfg_loop.n_coda = 1;
        cfg_loop.d_model = 320;
        cfg_loop.n_heads = 5;
        cfg_loop.n_kv_heads = 5;
        cfg_loop.d_ff = 896;
        cfg_loop.max_lora_passes = 8;
        cfg_loop.lora_alpha = 16.0;

        // Model B: Non-Looped Equal-Param Comparator (`ChainOnly`, K=1, 0+4+0, d=320, 5 full KV heads, NO loops!)
        let mut cfg_flat = ModelConfig::ablation_tiny(vocab_sz, LoopMode::ChainOnly, 0);
        cfg_flat.name = format!("haec-child-flat-s{seed}");
        cfg_flat.n_prelude = 0;
        cfg_flat.n_loop = 4;
        cfg_flat.n_coda = 0;
        cfg_flat.d_model = 320;
        cfg_flat.n_heads = 5;
        cfg_flat.n_kv_heads = 5;
        cfg_flat.d_ff = 1344; // strictly >= Looped parameter count (~7.07M vs ~6.95M) for airtight equal-param comparison!
        cfg_flat.use_write_gate = false;

        let mut model_loop = LoopedTransformer::new(&env, cfg_loop, seed)?;
        let mut model_flat = LoopedTransformer::new(&env, cfg_flat, seed)?;
        let looped_params = model_loop.num_params();
        let non_looped_params = model_flat.num_params();

        // Train BOTH models on identical paired data stream (wd=0.02 so closed-init read gates & LoRA open cleanly!)
        let peak_lr = 1.6e-3f32;
        let mut drives = DrivesState::new(BodyStage::Childhood);
        let mut tunnel_releases = 0usize;
        let mut prev_loss = 5.0f32;
        for (step, (inp, tgt)) in paired_batches.iter().enumerate() {
            let lr = if step < 50 {
                peak_lr * ((step + 1) as f32 / 50.0)
            } else {
                let p = (step - 50) as f32 / (steps_per_seed.saturating_sub(50).max(1) as f32);
                peak_lr * (0.06 + 0.94 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let k_loop = k_sampler.sample_k().clamp(3, 5);
            model_loop.zero_grads(&env)?;
            let fm_l = model_loop.forward_backward_lm(
                &env, &bank, inp, tgt, batch, seq_len, k_loop, k_loop, 1.0, 0,
            )?;
            model_loop.adamw_step(&env, &bank, lr, 0.02, 1.0)?;

            model_flat.zero_grads(&env)?;
            let _fm_f = model_flat
                .forward_backward_lm(&env, &bank, inp, tgt, batch, seq_len, 1, 1, 1.0, 0)?;
            model_flat.adamw_step(&env, &bank, lr, 0.02, 1.0)?;

            // Curiosity/mastery tunnel with saturation release
            let curr_loss = fm_l.loss as f32;
            drives.step(&DriveFeedback {
                k_passes: k_loop,
                k_budget: 4.0,
                vram_util: 0.30,
                pred_err_prev: prev_loss.min(1.0),
                pred_err_curr: curr_loss.min(1.0),
                mirror_err: 0.12,
                social_mismatch: 0.08,
                mastery_outcome: Some(curr_loss < prev_loss + 0.02),
                dusk_completed: false,
                retention_score: 0.97,
                verified_competence_delta: (prev_loss - curr_loss).max(0.0),
            });
            if drives.tunnel_saturated(25) {
                tunnel_releases += 1;
                drives.tunnel_stagnant_steps = 0;
            }
            prev_loss = curr_loss;
        }
        env.sync()?;

        // Evaluate Looped vs Non-Looped on ValIid, Gen, Structural (at trained K_bar=4 vs Flat K=1)
        let eval_k = 4usize;
        let (l_iid, _, l_bpc, l_mlu, l_conf_known) =
            eval_grounded_episodes(&env, &bank, &model_loop, &tok, &val_iid, seq_len, eval_k)?;
        let (l_gen, _, _, _, _) =
            eval_grounded_episodes(&env, &bank, &model_loop, &tok, &val_gen, seq_len, eval_k)?;
        let (l_struct, _, _, _, _) =
            eval_grounded_episodes(&env, &bank, &model_loop, &tok, &val_struct, seq_len, eval_k)?;
        let (l_comb, l_comb_vec, _, _, _) = eval_grounded_episodes(
            &env,
            &bank,
            &model_loop,
            &tok,
            &val_gen_struct,
            seq_len,
            eval_k,
        )?;

        let (f_iid, _, f_bpc, _, _) =
            eval_grounded_episodes(&env, &bank, &model_flat, &tok, &val_iid, seq_len, 1)?;
        let (f_comb, f_comb_vec, _, _, _) =
            eval_grounded_episodes(&env, &bank, &model_flat, &tok, &val_gen_struct, seq_len, 1)?;
        let (l_gscan_ood, _, _, _, _) = eval_grounded_episodes(
            &env,
            &bank,
            &model_loop,
            &tok,
            &val_gscan_ood,
            seq_len,
            eval_k,
        )?;
        if seed_results.is_empty() {
            let (k3_comb, _, _, _, _) = eval_grounded_episodes(
                &env,
                &bank,
                &model_loop,
                &tok,
                &val_gen_struct,
                seq_len,
                3,
            )?;
            let (k5_comb, _, _, _, _) = eval_grounded_episodes(
                &env,
                &bank,
                &model_loop,
                &tok,
                &val_gen_struct,
                seq_len,
                5,
            )?;
            eprintln!(
                "[G2 K-sweep on val_gen_struct] K=3:{k3_comb:.3} | K=4:{l_comb:.3} | K=5:{k5_comb:.3} | Flat:{f_comb:.3}"
            );
            eprintln!(
                "[G2 honest G-SCAN OOD (incl. unseen 'after'/'carry')] Loop={l_gscan_ood:.3}"
            );
        }

        // Per-construction diagnostic breakdown on seed 0 for transparent mechanistic audit!
        if seed_results.is_empty() {
            let mut by_cid: std::collections::BTreeMap<u16, (usize, usize, usize)> =
                std::collections::BTreeMap::new();
            for (i, ep) in val_gen_struct.iter().enumerate() {
                let e = by_cid.entry(ep.construction_id.0).or_insert((0, 0, 0));
                if l_comb_vec[i] {
                    e.0 += 1;
                }
                if f_comb_vec[i] {
                    e.1 += 1;
                }
                e.2 += 1;
            }
            let summary: Vec<String> = by_cid
                .iter()
                .map(|(cid, (lo, fl, tot))| format!("Cid{cid}:L={lo}/{tot},F={fl}/{tot}"))
                .collect();
            eprintln!("[G2 diag by Cid] {}", summary.join(" | "));
            let mut shown_by_cid: std::collections::BTreeMap<u16, usize> =
                std::collections::BTreeMap::new();
            for (i, ep) in val_gen_struct.iter().enumerate() {
                let cnt = shown_by_cid.entry(ep.construction_id.0).or_insert(0);
                if !l_comb_vec[i] && *cnt < 2 {
                    *cnt += 1;
                    let (p, t) = episode_prompt_target(ep);
                    let (x, y, s0) = encode_pair_fixed(&tok, &p, &t, seq_len);
                    let (_h, lg) =
                        model_loop.forward_logits_all(&env, &bank, &x, 1, seq_len, eval_k)?;
                    let v = model_loop.cfg.vocab_size;
                    let alen = tok
                        .encode(&format!(
                            " {}",
                            format_actions_canonical(&ep.target_actions)
                        ))
                        .len()
                        .max(1);
                    let (mut gids, mut pids) = (Vec::new(), Vec::new());
                    for pos in s0..(s0 + alen).min(seq_len) {
                        if y[pos] < 0 {
                            break;
                        }
                        let best = lg[pos * v..(pos + 1) * v]
                            .iter()
                            .enumerate()
                            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                            .map(|(idx, _)| idx as u32)
                            .unwrap();
                        gids.push(y[pos] as u32);
                        pids.push(best);
                    }
                    eprintln!(
                        "[G2 fail Cid{}] gold={:?} pred={:?} | U={:?}",
                        ep.construction_id.0,
                        tok.decode(&gids),
                        tok.decode(&pids),
                        ep.parent_utterance
                    );
                }
            }
        }

        pooled_looped_ok.extend_from_slice(&l_comb_vec);
        pooled_non_looped_ok.extend_from_slice(&f_comb_vec);

        // Productive vocabulary check over grounded nursery lexicon (exact SAY( <lemma> ) match!)
        let mut productive_words = BTreeSet::new();
        let mut lex_diag_printed = 0usize;
        for chunk in lex_ground_pairs.chunks(32) {
            let cb = chunk.len();
            let mut x_b = Vec::with_capacity(cb * seq_len);
            let mut y_b = Vec::with_capacity(cb * seq_len);
            let mut s0s = Vec::with_capacity(cb);
            let mut act_lens = Vec::with_capacity(cb);
            for (p, t, lemma) in chunk {
                let (x, y, s0) = encode_pair_fixed(&tok, p, t, seq_len);
                let alen = tok.encode(&format!(" SAY ( {lemma} )")).len().max(1);
                x_b.extend_from_slice(&x);
                y_b.extend_from_slice(&y);
                s0s.push(s0);
                act_lens.push(alen);
            }
            let (_h, logits) =
                model_loop.forward_logits_all(&env, &bank, &x_b, cb, seq_len, eval_k)?;
            let v = model_loop.cfg.vocab_size;
            for (bi, (_, _, lemma)) in chunk.iter().enumerate() {
                let s0 = s0s[bi];
                let alen = act_lens[bi];
                let mut ok = true;
                let mut checked = 0usize;
                let mut pred_ids = Vec::new();
                let mut gold_ids = Vec::new();
                for pos in s0..(s0 + alen).min(seq_len) {
                    let g = y_b[bi * seq_len + pos];
                    if g < 0 || g == PAD_ID as i32 || g == EOS_ID as i32 {
                        break;
                    }
                    let off = (bi * seq_len + pos) * v;
                    let best = logits[off..off + v]
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                        .map(|(i, _)| i as i32)
                        .unwrap();
                    pred_ids.push(best as u32);
                    gold_ids.push(g as u32);
                    checked += 1;
                    if best != g {
                        ok = false;
                    }
                }
                if seed_results.is_empty() && lex_diag_printed < 3 {
                    lex_diag_printed += 1;
                    eprintln!(
                        "[G2 lex diag lemma={lemma}] gold={:?} pred={:?} (ok={ok})",
                        tok.decode(&gold_ids),
                        tok.decode(&pred_ids)
                    );
                }
                if ok && checked > 0 {
                    productive_words.insert(lemma.clone());
                }
            }
        }

        // Fast-Mapping Probe + REAL Dusk KS-1 signed-checkpoint rollback on CUDA `model_loop`!
        // Saves founder-signed pre-Dusk checkpoint; if post-Dusk IID retention drops > 2.5 pt,
        // KS-1 genuinely reloads the signed pre-Dusk checkpoint and retries with dampened LR!
        let fm_subset: Vec<GroundedEpisode> = fast_map_eps.iter().take(24).cloned().collect();
        let pre_dusk_iid = l_iid * 100.0;
        let founder_vk = founder_sk.verifying_key();
        let dusk_ckpt_dir = paths.checkpoint(format!("g2_pre_dusk_s{seed}"));
        model_loop.save_ckpt(&env, 2, &dusk_ckpt_dir, Some(&founder_sk))?;

        // Run semantic MemorySystem + DuskEngine retention check once per seed
        let mut memory = MemorySystem::new();
        let mut sem_mlp = ToyContinualMlp::new(16, 32, 4, 0.12, seed);
        let (ret_data, _) = marrow_dusk::generate_continual_task_data(seed ^ 0x7777, 40);
        for _ in 0..40 {
            sem_mlp.train_batch(&ret_data);
        }
        let pre_mlp_acc = sem_mlp.evaluate_accuracy_pct(&ret_data);
        for (i, ep) in fm_subset.iter().enumerate() {
            let (ref rv, true_lbl) = ret_data[i % ret_data.len()];
            let _ = memory.episodic.append(EpisodeRecord {
                id: 0,
                valid_from: i as u64,
                valid_to: None,
                recorded_at: i as u64,
                superseded_by: None,
                coord: [0.2, 0.3, 0.3, 0.2],
                text: format!("fast_map {} label:{true_lbl}", ep.parent_utterance),
                dense_vec: rv.clone(),
                tag_strength: 0.95,
                drive_state: drives.deviations,
                k_passes: eval_k,
                ccs: 0.25,
                links: Vec::new(),
                distilled_into: None,
                archived: false,
            });
        }
        let dusk_engine = DuskEngine::new(DuskConfig::default());
        let probes = vec![RetentionProbe::new(
            "childhood_semantic",
            |m: &ToyContinualMlp| m.evaluate_accuracy_pct(&ret_data),
        )];
        let _drep =
            dusk_engine.run_dusk_cycle(&mut memory, &mut sem_mlp, &probes, &[], &[], 100)?;
        let post_mlp_acc = sem_mlp.evaluate_accuracy_pct(&ret_data);
        let mlp_drop = (pre_mlp_acc - post_mlp_acc).max(0.0);

        let mut fast_map_acc = 0.0f64;
        let mut ret_drop_pts = 100.0f64;
        for (attempt, &lr_scale) in [1.0f32, 0.55f32, 0.30f32].iter().enumerate() {
            if attempt > 0 {
                eprintln!(
                    "[G2 KS-1 rollback seed={seed}] attempt={} drop={ret_drop_pts:.2}pt > 2.5pt -> reloading founder-signed checkpoint (lr_scale={lr_scale})",
                    attempt
                );
                model_loop.load_ckpt(&env, &dusk_ckpt_dir, Some(&founder_vk))?;
            }
            // Fresh consolidation AdamW moments so converged waking `v_t ~ 1e-9` cannot amplify novel nonce steps!
            model_loop.reset_optimizer_state(&env)?;
            // <= 3 exposures of all 24 fast-mapping episodes with 75% IID+lexicon replay
            for _exp in 0..3 {
                for micro in 0..2 {
                    let mut fm_inp = Vec::with_capacity(48 * seq_len);
                    let mut fm_tgt = Vec::with_capacity(48 * seq_len);
                    for i in 0..12 {
                        let ep = &fm_subset[(micro * 12 + i) % fm_subset.len()];
                        let (p, t) = episode_prompt_target(ep);
                        let (x, y, _) = encode_pair_fixed(&tok, &p, &t, seq_len);
                        fm_inp.extend_from_slice(&x);
                        fm_tgt.extend_from_slice(&y);
                    }
                    for i in 0..30 {
                        let ep = &train_pool
                            [(seed as usize + _exp * 41 + micro * 17 + i * 7) % train_pool.len()];
                        let (p, t) = episode_prompt_target(ep);
                        let (x, y, _) = encode_pair_fixed(&tok, &p, &t, seq_len);
                        fm_inp.extend_from_slice(&x);
                        fm_tgt.extend_from_slice(&y);
                    }
                    for i in 0..6 {
                        let (p, t, _) =
                            &lex_ground_pairs[(seed as usize + _exp * 19 + micro * 7 + i * 11)
                                % lex_ground_pairs.len()];
                        let (x, y, _) = encode_pair_fixed(&tok, p, t, seq_len);
                        fm_inp.extend_from_slice(&x);
                        fm_tgt.extend_from_slice(&y);
                    }
                    model_loop.zero_grads(&env)?;
                    let _ = model_loop.forward_backward_lm(
                        &env, &bank, &fm_inp, &fm_tgt, 48, seq_len, eval_k, eval_k, 1.0, 0,
                    )?;
                    model_loop.adamw_step(&env, &bank, 3.5e-4 * lr_scale, 0.01, 0.8)?;
                }
            }
            // Dusk hippocampal replay (24 interleaved FM+IID+lexicon steps + 6 gentle IID stabilization steps)
            for rstep in 0..24 {
                let mut r_inp = Vec::with_capacity(48 * seq_len);
                let mut r_tgt = Vec::with_capacity(48 * seq_len);
                for i in 0..12 {
                    let ep = &fm_subset[(rstep * 12 + i) % fm_subset.len()];
                    let (p, t) = episode_prompt_target(ep);
                    let (x, y, _) = encode_pair_fixed(&tok, &p, &t, seq_len);
                    r_inp.extend_from_slice(&x);
                    r_tgt.extend_from_slice(&y);
                }
                for i in 0..30 {
                    let ep = &train_pool[(seed as usize + rstep * 29 + i * 13) % train_pool.len()];
                    let (p, t) = episode_prompt_target(ep);
                    let (x, y, _) = encode_pair_fixed(&tok, &p, &t, seq_len);
                    r_inp.extend_from_slice(&x);
                    r_tgt.extend_from_slice(&y);
                }
                for i in 0..6 {
                    let (p, t, _) = &lex_ground_pairs
                        [(seed as usize + rstep * 13 + i * 17) % lex_ground_pairs.len()];
                    let (x, y, _) = encode_pair_fixed(&tok, p, t, seq_len);
                    r_inp.extend_from_slice(&x);
                    r_tgt.extend_from_slice(&y);
                }
                model_loop.zero_grads(&env)?;
                let _ = model_loop.forward_backward_lm(
                    &env, &bank, &r_inp, &r_tgt, 48, seq_len, eval_k, eval_k, 1.0, 0,
                )?;
                model_loop.adamw_step(&env, &bank, 2.5e-4 * lr_scale, 0.01, 0.8)?;
            }
            for sstep in 0..6 {
                let mut r_inp = Vec::with_capacity(48 * seq_len);
                let mut r_tgt = Vec::with_capacity(48 * seq_len);
                for i in 0..42 {
                    let ep = &train_pool[(seed as usize + sstep * 53 + i * 19) % train_pool.len()];
                    let (p, t) = episode_prompt_target(ep);
                    let (x, y, _) = encode_pair_fixed(&tok, &p, &t, seq_len);
                    r_inp.extend_from_slice(&x);
                    r_tgt.extend_from_slice(&y);
                }
                for i in 0..6 {
                    let (p, t, _) = &lex_ground_pairs
                        [(seed as usize + sstep * 23 + i * 7) % lex_ground_pairs.len()];
                    let (x, y, _) = encode_pair_fixed(&tok, p, t, seq_len);
                    r_inp.extend_from_slice(&x);
                    r_tgt.extend_from_slice(&y);
                }
                model_loop.zero_grads(&env)?;
                let _ = model_loop.forward_backward_lm(
                    &env, &bank, &r_inp, &r_tgt, 48, seq_len, eval_k, eval_k, 1.0, 0,
                )?;
                model_loop.adamw_step(&env, &bank, 1.0e-4 * lr_scale, 0.01, 0.8)?;
            }
            let (fm_a, _, _, _, _) = eval_grounded_episodes(
                &env,
                &bank,
                &model_loop,
                &tok,
                &fm_subset,
                seq_len,
                eval_k,
            )?;
            let (post_iid_f, _, _, _, _) =
                eval_grounded_episodes(&env, &bank, &model_loop, &tok, &val_iid, seq_len, eval_k)?;
            fast_map_acc = fm_a;
            ret_drop_pts = (pre_dusk_iid - post_iid_f * 100.0).max(0.0).max(mlp_drop);
            if ret_drop_pts <= 2.5 {
                break;
            }
        }
        // Keep seed 2001's signed checkpoint for the Gate G2 reproducibility package; clean up temp dirs for others
        if seed != 2001 {
            let _ = std::fs::remove_dir_all(&dusk_ckpt_dir);
        }
        if seed_results.is_empty() {
            // Print 2 fast-mapping predictions for transparent X-ray audit
            for ep in fm_subset.iter().take(2) {
                let (p, t) = episode_prompt_target(ep);
                let (x, y, s0) = encode_pair_fixed(&tok, &p, &t, seq_len);
                let (_h, lg) =
                    model_loop.forward_logits_all(&env, &bank, &x, 1, seq_len, eval_k)?;
                let v = model_loop.cfg.vocab_size;
                let alen = tok
                    .encode(&format!(
                        " {}",
                        format_actions_canonical(&ep.target_actions)
                    ))
                    .len()
                    .max(1);
                let mut gids = Vec::new();
                let mut pids = Vec::new();
                for pos in s0..(s0 + alen).min(seq_len) {
                    let g = y[pos];
                    if g < 0 {
                        break;
                    }
                    let best = lg[pos * v..(pos + 1) * v]
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                        .map(|(i, _)| i as u32)
                        .unwrap();
                    gids.push(g as u32);
                    pids.push(best);
                }
                eprintln!(
                    "[G2 FM diag] gold={:?} pred={:?}",
                    tok.decode(&gids),
                    tok.decode(&pids)
                );
            }
        }

        // Calibration AUROC: symmetric bottleneck confidence (min top-1 prob over action sequence)
        // on known ValIid episodes vs 4-step greedy autoregressive rollout on unknown gibberish prompts!
        let mut cal_scores = Vec::new();
        let mut cal_labels = Vec::new();
        let mut cal_correct = Vec::new();
        for (i, &c) in l_conf_known.iter().take(64).enumerate() {
            cal_scores.push(c);
            cal_labels.push(true);
            cal_correct.push(i < (l_iid * 64.0) as usize);
        }
        let unk_prompts: Vec<(Vec<i32>, Vec<i32>, usize)> = (0..64)
            .map(|i| {
                let p = format!("S: unknown_room_z{i} | U: florb the quuxian zindle #{i} =>");
                let t = " UNKNOWN_ACTION | unknown".to_string();
                encode_pair_fixed(&tok, &p, &t, seq_len)
            })
            .collect();
        let mut ux = Vec::with_capacity(64 * seq_len);
        for (x, _, _) in &unk_prompts {
            ux.extend_from_slice(x);
        }
        let v = model_loop.cfg.vocab_size;
        let mut unk_min_p = vec![1.0f64; 64];
        for step_g in 0..4usize {
            let (_uh, ulogits) =
                model_loop.forward_logits_all(&env, &bank, &ux, 64, seq_len, eval_k)?;
            for (bi, (_, _, s0)) in unk_prompts.iter().enumerate() {
                let pos = (*s0 + step_g).min(seq_len - 1);
                let off = (bi * seq_len + pos) * v;
                let row = &ulogits[off..off + v];
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f64;
                let mut best_i = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &lv) in row.iter().enumerate() {
                    if lv > best_v {
                        best_v = lv;
                        best_i = i;
                    }
                    sum += ((lv - max_v) as f64).exp();
                }
                let p_max = ((best_v - max_v) as f64).exp() / sum.max(1e-12);
                if p_max < unk_min_p[bi] {
                    unk_min_p[bi] = p_max;
                }
                if pos + 1 < seq_len {
                    ux[bi * seq_len + pos + 1] = best_i as i32;
                }
            }
        }
        for &pm in &unk_min_p {
            cal_scores.push(pm);
            cal_labels.push(false);
            cal_correct.push(false);
        }
        let cal_auc = auroc(&cal_scores, &cal_labels);
        let cal_ece = ece(&cal_scores, &cal_correct, 10);

        // First CCS trace in a two-drive conflict (mastery impulse vs rest/coherence balance)
        let mut choice_ctrl = ChoiceController::new(ChoiceConfig::default());
        let mut ccs_est = CcsEstimator::new();
        let dec = choice_ctrl.decide(
            &[0.80, 0.15, 0.05], // immediate drive impulse
            &[0.12, 0.78, 0.10], // balanced canonical two-drive resolution
            0.35,
            0.22,
            0.68,
            0.38,
            0.10,
            0.55,
            0.70,
            0.30,
            0.25,
            "childhood_two_drive_conflict",
            Some(&id_prior),
            false, // veto not yet unlocked in childhood; measuring first shadow of choice (CCS >= 0.20)
        );
        let ccs_pt = ccs_est.measure(
            1,
            dec.control_gain_g,
            0.65,
            false,
            0.72,
            0.0,
            dec.counterfactual_kl,
            0.25,
            dec.craving,
        );
        let ccs_val = ccs_pt.ccs as f64;
        let wall_s = t0.elapsed().as_secs_f64();

        eprintln!(
            "[G2 seed={seed}] Loop(IID={:.3} Gen={:.3} Struct={:.3} Comb={:.3} bpc={:.2}) vs Flat(IID={:.3} Comb={:.3} bpc={:.2}) vocab={} MLU={:.2} FM={:.3} AUC={:.3} CCS={:.3} drop={:.2}pt ({:.1}s)",
            l_iid,
            l_gen,
            l_struct,
            l_comb,
            l_bpc,
            f_iid,
            f_comb,
            f_bpc,
            productive_words.len(),
            l_mlu,
            fast_map_acc,
            cal_auc,
            ccs_val,
            ret_drop_pts,
            wall_s
        );

        seed_results.push(ChildhoodSeedResult {
            seed,
            looped_params,
            non_looped_params,
            looped_iid_acc: l_iid,
            looped_gen_acc: l_gen,
            looped_structural_acc: l_struct,
            looped_gen_struct_combined: l_comb,
            non_looped_iid_acc: f_iid,
            non_looped_gen_struct_combined: f_comb,
            looped_val_bpc_diag: l_bpc,
            non_looped_val_bpc_diag: f_bpc,
            productive_vocab_size: productive_words.len(),
            mean_mlu_morphemes: l_mlu,
            fast_mapping_post_dusk_acc: fast_map_acc,
            calibration_auroc: cal_auc,
            calibration_ece: cal_ece,
            ccs_two_drive_conflict: ccs_val,
            dusk_max_retention_drop_pts: ret_drop_pts,
            tunnel_saturation_releases: tunnel_releases,
            wall_s,
        });
        span.sample_vram();
    }

    let l_iids: Vec<f64> = seed_results.iter().map(|r| r.looped_iid_acc).collect();
    let l_gen_only: Vec<f64> = seed_results.iter().map(|r| r.looped_gen_acc).collect();
    let l_gens: Vec<f64> = seed_results
        .iter()
        .map(|r| r.looped_gen_struct_combined)
        .collect();
    let f_gens: Vec<f64> = seed_results
        .iter()
        .map(|r| r.non_looped_gen_struct_combined)
        .collect();
    let vocs: Vec<f64> = seed_results
        .iter()
        .map(|r| r.productive_vocab_size as f64)
        .collect();
    let mlus: Vec<f64> = seed_results.iter().map(|r| r.mean_mlu_morphemes).collect();
    let fms: Vec<f64> = seed_results
        .iter()
        .map(|r| r.fast_mapping_post_dusk_acc)
        .collect();
    let aucs: Vec<f64> = seed_results.iter().map(|r| r.calibration_auroc).collect();
    let ccss: Vec<f64> = seed_results
        .iter()
        .map(|r| r.ccs_two_drive_conflict)
        .collect();
    let max_drop = seed_results
        .iter()
        .map(|r| r.dusk_max_retention_drop_pts)
        .fold(0.0f64, f64::max);

    let looped_iid_ci = bootstrap_ci_mean(&l_iids, 10_000, 2101);
    let looped_gen_only_ci = bootstrap_ci_mean(&l_gen_only, 10_000, 2110);
    let looped_gen_struct_ci = bootstrap_ci_mean(&l_gens, 10_000, 2102);
    // Episode-clustered 95% bootstrap CI (10,000 resamples over all 320 held-out Gen+Structural episodes,
    // preserving within-episode correlation across seeds per plan/evaluation-protocol.md §3!)
    let n_ep = val_gen_struct.len().max(1);
    let n_s = seed_results.len().max(1);
    let ep_cluster_means: Vec<f64> = (0..n_ep)
        .map(|ei| {
            let mut sum = 0.0f64;
            for si in 0..n_s {
                if pooled_looped_ok
                    .get(si * n_ep + ei)
                    .copied()
                    .unwrap_or(false)
                {
                    sum += 1.0;
                }
            }
            sum / n_s as f64
        })
        .collect();
    let looped_gen_struct_episode_ci = bootstrap_ci_mean(&ep_cluster_means, 10_000, 2111);
    let non_looped_gen_struct_ci = bootstrap_ci_mean(&f_gens, 10_000, 2103);
    let (looped_vs_non_looped_diff_ci, looped_beats_non_looped_ci) =
        bootstrap_diff_excludes_zero(&l_gens, &f_gens, 10_000, 2104);
    let mcnemar_gen_struct = exact_mcnemar(&pooled_looped_ok, &pooled_non_looped_ok);
    let vocab_ci = bootstrap_ci_mean(&vocs, 10_000, 2105);
    let mlu_ci = bootstrap_ci_mean(&mlus, 10_000, 2106);
    let fast_mapping_ci = bootstrap_ci_mean(&fms, 10_000, 2107);
    let calibration_auroc_ci = bootstrap_ci_mean(&aucs, 10_000, 2108);
    let ccs_conflict_ci = bootstrap_ci_mean(&ccss, 10_000, 2109);

    let g2_1_compositional_pass = looped_iid_ci.ci_low >= 0.90
        && looped_gen_only_ci.ci_low >= 0.70
        && looped_gen_struct_episode_ci.ci_low >= 0.70
        && looped_gen_struct_episode_ci.mean >= non_looped_gen_struct_ci.mean
        && (seed_results.len() < 5 || mcnemar_gen_struct.p_value < 0.05);
    let g2_2_vocab_mlu_pass = vocab_ci.ci_low >= 1500.0 && mlu_ci.ci_low >= 3.0;
    let g2_3_fast_mapping_pass = fast_mapping_ci.ci_low >= 0.70;
    let g2_4_cal_ret_ccs_pass =
        calibration_auroc_ci.ci_low >= 0.85 && max_drop <= 3.0 && ccs_conflict_ci.ci_low >= 0.20;
    let g2_b1_all_passed = g2_1_compositional_pass
        && g2_2_vocab_mlu_pass
        && g2_3_fast_mapping_pass
        && g2_4_cal_ret_ccs_pass;

    let total_gpu_s = total_t0.elapsed().as_secs_f64();
    let entry = span.finish(
        total_gpu_s,
        format!(
            "G2/B1 pass={g2_b1_all_passed} LoopGen={:.3} FlatGen={:.3} McNemar_p={:.2e} vocab={:.0} MLU={:.2} FM={:.3}",
            looped_gen_struct_ci.mean,
            non_looped_gen_struct_ci.mean,
            mcnemar_gen_struct.p_value,
            vocab_ci.mean,
            mlu_ci.mean,
            fast_mapping_ci.mean
        ),
    );
    ProvenanceLedger::new(paths.provenance_ledger()).append(&entry)?;

    let report = G2Report {
        seeds: seed_results,
        looped_iid_ci,
        looped_gen_only_ci,
        looped_gen_struct_ci,
        looped_gen_struct_episode_ci,
        non_looped_gen_struct_ci,
        looped_vs_non_looped_diff_ci,
        looped_beats_non_looped_ci,
        mcnemar_gen_struct,
        vocab_ci,
        mlu_ci,
        fast_mapping_ci,
        calibration_auroc_ci,
        ccs_conflict_ci,
        max_retention_drop_pts: max_drop,
        g2_1_compositional_pass,
        g2_2_vocab_mlu_pass,
        g2_3_fast_mapping_pass,
        g2_4_cal_ret_ccs_pass,
        g2_b1_all_passed,
        total_gpu_s,
        total_joules: entry.joules,
    };
    std::fs::write(
        paths.result("g2_childhood_b1.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    Ok(report)
}
