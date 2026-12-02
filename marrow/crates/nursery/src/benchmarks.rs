use crate::grammar::{
    CONSTRUCTIONS, ConstructionId, ParentGrammar, Split, classify_split, extract_lexical_roles,
    format_np, lf_clause_depth,
};
use crate::scene::{
    CanonicalLf, EntityDesc, Mood, RelClause, SceneGraph, SpatialRel, encode_scene_obs,
};
use crate::world::{
    Action, Color, Entity, Material, RoomKind, Size, Stage, WorldConfig, WorldState,
};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TaskFamily {
    GCogs,
    GScan,
    FastMapping,
    Pragmatics,
    ReadAloud,
    TechnicalReadAloud,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundedEpisode {
    pub id: u64,
    pub seed: u64,
    pub task_family: TaskFamily,
    pub stage: Stage,
    pub split: Split,
    pub construction_id: ConstructionId,
    pub scene: SceneGraph,
    pub scene_obs: Vec<f32>,
    pub scene_prefix: String,
    pub parent_utterance: String,
    pub canonical_lf: CanonicalLf,
    pub target_actions: Vec<Action>,
    pub target_response: String,
    pub expected_end_scene: Option<SceneGraph>,
    pub metadata: BTreeMap<String, String>,
}

fn entity_to_desc(e: &Entity) -> EntityDesc {
    EntityDesc {
        noun: e.noun.clone(),
        size: Some(e.size),
        color: Some(e.color),
        material: Some(e.material),
        shape: None,
        count: None,
        rel_clause: None,
    }
}

/// Grounded G-COGS generator: utterances grounded in live nursery scenes with
/// TrainIid / Gen / Prod / Structural splits, simulated end-scenes, and target actions.
pub fn generate_gcogs_episodes(seed: u64, stage: Stage, count: usize) -> Vec<GroundedEpisode> {
    let grammar = ParentGrammar::new();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x6C06_5001_u64);
    let mut episodes = Vec::with_capacity(count);

    for idx in 0..count {
        let ep_seed = seed.wrapping_add((idx as u64).wrapping_mul(1_009));
        let mut world = WorldState::from_config(&WorldConfig {
            seed: ep_seed,
            stage: stage.max(Stage::Childhood),
            num_rooms: 2,
            num_entities: 5,
            include_other_agent: true,
            include_machines: stage >= Stage::SchoolAge,
        });

        // Guarantee entities in room 0: movable item, open container, surface.
        let item_id = 0;
        let container_id = 1;
        let surface_id = 2;
        if let Some(c) = world.entities.get_mut(&container_id) {
            c.is_container = true;
            c.is_open = true;
            c.is_locked = false;
            c.room_id = 0;
        }
        if let Some(s) = world.entities.get_mut(&surface_id) {
            s.is_surface = true;
            s.room_id = 0;
        }
        if let Some(it) = world.entities.get_mut(&item_id) {
            it.is_container = false;
            it.is_surface = false;
            it.room_id = 0;
            it.held_by = None;
            it.supported_by = Some(surface_id);
        }

        let scene = SceneGraph::from_world(&world);
        let scene_obs = encode_scene_obs(&scene).to_vec();
        let scene_prefix = scene.to_symbolic_prefix();

        let item_desc = entity_to_desc(&world.entities[&item_id]);
        let container_desc = entity_to_desc(&world.entities[&container_id]);
        let surface_desc = entity_to_desc(&world.entities[&surface_id]);

        // Cycle across active, passive (Structural), prep-dative, double-object dative (Structural),
        // put-in, and subject/nested relative clauses (Structural / Prod).
        let mode = idx % 6;
        let (cid, lf, actions) = match mode {
            0 => {
                let mut l = CanonicalLf::new("put_in", Mood::Imperative);
                l.patient = Some(item_desc.clone());
                l.location = Some((SpatialRel::In, container_desc.clone()));
                (
                    ConstructionId(32),
                    l,
                    vec![
                        Action::Take { entity_id: item_id },
                        Action::PutIn {
                            item_id,
                            container_id,
                        },
                    ],
                )
            }
            1 => {
                let mut l = CanonicalLf::new("give", Mood::Imperative);
                l.patient = Some(item_desc.clone());
                l.recipient = Some("other".to_string());
                (
                    ConstructionId(35), // Structural holdout double-object dative
                    l,
                    vec![Action::Give {
                        entity_id: item_id,
                        recipient: 2,
                    }],
                )
            }
            2 => {
                let mut l = CanonicalLf::new("push", Mood::Declarative);
                l.agent = Some("child".to_string());
                l.patient = Some(item_desc.clone());
                (
                    ConstructionId(45), // Structural holdout passive
                    l,
                    vec![Action::Push {
                        entity_id: item_id,
                        dx: 1,
                        dy: 0,
                        manner: None,
                    }],
                )
            }
            3 => {
                let mut pat = item_desc.clone();
                pat.rel_clause = Some(Box::new(RelClause::Spatial {
                    rel: SpatialRel::On,
                    anchor: surface_desc.clone(),
                }));
                let mut l = CanonicalLf::new("take", Mood::Imperative);
                l.patient = Some(pat);
                (
                    ConstructionId(48),
                    l,
                    vec![Action::Take { entity_id: item_id }],
                )
            }
            4 => {
                let mut l = CanonicalLf::new("give", Mood::Imperative);
                l.patient = Some(item_desc.clone());
                l.recipient = Some("parent".to_string());
                (
                    ConstructionId(34),
                    l,
                    vec![Action::Give {
                        entity_id: item_id,
                        recipient: 0,
                    }],
                )
            }
            _ => {
                let mut pat = item_desc.clone();
                pat.rel_clause = Some(Box::new(RelClause::Spatial {
                    rel: SpatialRel::On,
                    anchor: surface_desc.clone(),
                }));
                let mut cont = container_desc.clone();
                cont.rel_clause = Some(Box::new(RelClause::Spatial {
                    rel: SpatialRel::Beside,
                    anchor: surface_desc.clone(),
                }));
                let mut l = CanonicalLf::new("put_in", Mood::Imperative);
                l.patient = Some(pat);
                l.location = Some((SpatialRel::In, cont));
                (
                    ConstructionId(51), // Nested relative clause (Structural)
                    l,
                    vec![
                        Action::Take { entity_id: item_id },
                        Action::PutIn {
                            item_id,
                            container_id,
                        },
                    ],
                )
            }
        };

        let parent_utterance = grammar.verbalize(cid, &lf).unwrap_or_default();
        let spec = &CONSTRUCTIONS[cid.0 as usize];
        let roles = extract_lexical_roles(&lf);
        let depth = lf_clause_depth(&lf);
        let split = classify_split(spec, &roles, depth, actions.len());

        let mut end_world = world.clone();
        for a in &actions {
            end_world.apply_action(1, a.clone());
        }
        let expected_end_scene = Some(SceneGraph::from_world(&end_world));
        let target_response = format!("the {} is now handled", format_np(&item_desc));

        let mut metadata = BTreeMap::new();
        metadata.insert("construction".to_string(), spec.name.to_string());
        metadata.insert("rng_salt".to_string(), rng.r#gen::<u32>().to_string());

        episodes.push(GroundedEpisode {
            id: idx as u64,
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
            target_response,
            expected_end_scene,
            metadata,
        });
    }

    episodes
}

/// Grounded G-SCAN generator: multi-step manner & sequential instructions with
/// length (`Prod`) and additive modifier (`Gen` / `Structural`) splits.
pub fn generate_gscan_episodes(seed: u64, stage: Stage, count: usize) -> Vec<GroundedEpisode> {
    let grammar = ParentGrammar::new();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x65CA_4002_u64);
    let manners = [
        "slowly",
        "quickly",
        "gently",
        "carefully",
        "firmly",
        "steadily",
    ];
    let mut episodes = Vec::with_capacity(count);

    for idx in 0..count {
        let ep_seed = seed.wrapping_add((idx as u64).wrapping_mul(1_013));
        let mut world = WorldState::new(ep_seed, stage.max(Stage::SchoolAge));
        let item0 = 0;
        let item1 = 1;
        if let Some(e0) = world.entities.get_mut(&item0) {
            e0.room_id = 0;
            e0.is_surface = false;
            e0.held_by = None;
        }
        if let Some(e1) = world.entities.get_mut(&item1) {
            e1.room_id = 0;
            e1.is_container = true;
            e1.is_open = true;
            e1.is_locked = false;
            e1.held_by = None;
        }

        let scene = SceneGraph::from_world(&world);
        let scene_obs = encode_scene_obs(&scene).to_vec();
        let scene_prefix = scene.to_symbolic_prefix();

        let desc0 = entity_to_desc(&world.entities[&item0]);
        let desc1 = entity_to_desc(&world.entities[&item1]);
        let manner = manners[rng.gen_range(0..manners.len())].to_string();

        let (cid, lf, actions, chain_len) = match idx % 4 {
            0 => {
                let mut l = CanonicalLf::new("push", Mood::Imperative);
                l.patient = Some(desc0.clone());
                l.manner = Some(manner.clone());
                (
                    ConstructionId(57),
                    l,
                    vec![Action::Push {
                        entity_id: item0,
                        dx: 1,
                        dy: 0,
                        manner: Some(manner.clone()),
                    }],
                    1,
                )
            }
            1 => {
                let mut l = CanonicalLf::new("seq_after", Mood::Imperative);
                l.patient = Some(desc1.clone());
                l.manner = Some(manner.clone());
                l.secondary = Some(desc0.clone());
                (
                    ConstructionId(58), // Structural: "push X manner after taking Y"
                    l,
                    vec![
                        Action::Take { entity_id: item0 },
                        Action::Push {
                            entity_id: item1,
                            dx: 1,
                            dy: 0,
                            manner: Some(manner.clone()),
                        },
                    ],
                    2,
                )
            }
            2 => {
                let mut l = CanonicalLf::new("seq_take_put_in", Mood::Imperative);
                l.patient = Some(desc0.clone());
                l.location = Some((SpatialRel::In, desc1.clone()));
                (
                    ConstructionId(59),
                    l,
                    vec![
                        Action::Take { entity_id: item0 },
                        Action::PutIn {
                            item_id: item0,
                            container_id: item1,
                        },
                    ],
                    2,
                )
            }
            _ => {
                // Productivity multi-step carry to another room (chain_len = 3 -> Prod split)
                let target_room = if world.rooms.contains_key(&1) { 1 } else { 0 };
                let target_kind = world.rooms[&target_room].kind;
                let mut l = CanonicalLf::new("carry_to", Mood::Imperative);
                l.patient = Some(desc0.clone());
                l.manner = Some(manner.clone());
                l.room = Some(target_kind);
                (
                    ConstructionId(60),
                    l,
                    vec![
                        Action::Take { entity_id: item0 },
                        Action::Move {
                            room_id: target_room,
                            dx: 1,
                            dy: 0,
                        },
                        Action::Say {
                            utterance: format!("arrived in {}", target_kind.as_str()),
                        },
                    ],
                    3,
                )
            }
        };

        let parent_utterance = grammar.verbalize(cid, &lf).unwrap_or_default();
        let spec = &CONSTRUCTIONS[cid.0 as usize];
        let roles = extract_lexical_roles(&lf);
        let split = classify_split(spec, &roles, lf_clause_depth(&lf), chain_len);

        let mut end_world = world.clone();
        for a in &actions {
            end_world.apply_action(1, a.clone());
        }

        let mut metadata = BTreeMap::new();
        metadata.insert("manner".to_string(), manner);
        metadata.insert("steps".to_string(), actions.len().to_string());

        episodes.push(GroundedEpisode {
            id: idx as u64,
            seed: ep_seed,
            task_family: TaskFamily::GScan,
            stage,
            split,
            construction_id: cid,
            scene,
            scene_obs,
            scene_prefix,
            parent_utterance,
            canonical_lf: lf,
            target_actions: actions,
            target_response: "done".to_string(),
            expected_end_scene: Some(SceneGraph::from_world(&end_world)),
            metadata,
        });
    }

    episodes
}

/// Grounded Fast-Mapping generator: novel nonce words mapped to novel referents
/// via ostension and mutual exclusivity (<= 3 exposures, probed across dusk).
pub fn generate_fast_mapping_episodes(
    seed: u64,
    stage: Stage,
    count: usize,
) -> Vec<GroundedEpisode> {
    let grammar = ParentGrammar::new();
    let nonces = [
        "dax", "blicket", "wug", "modi", "toma", "zav", "fep", "kiv", "pim", "gorp", "tupa", "nori",
    ];
    let mut episodes = Vec::with_capacity(count);

    for idx in 0..count {
        let ep_seed = seed.wrapping_add((idx as u64).wrapping_mul(1_019));
        let nonce = nonces[idx % nonces.len()];
        let mut world = WorldState::new(ep_seed, stage.max(Stage::Childhood));
        if let Some(novel_ent) = world.entities.get_mut(&0) {
            novel_ent.noun = nonce.to_string();
            novel_ent.room_id = 0;
            novel_ent.is_surface = false;
            novel_ent.held_by = None;
        }
        let scene = SceneGraph::from_world(&world);
        let scene_obs = encode_scene_obs(&scene).to_vec();
        let scene_prefix = scene.to_symbolic_prefix();

        let cid = ConstructionId(71);
        let mut lf = CanonicalLf::new("fast_map", Mood::Declarative);
        lf.property = Some(nonce.to_string());

        let parent_utterance = grammar.verbalize(cid, &lf).unwrap_or_default();
        let target_actions = vec![
            Action::Point { entity_id: 0 },
            Action::Say {
                utterance: nonce.to_string(),
            },
        ];

        let mut metadata = BTreeMap::new();
        metadata.insert("nonce_word".to_string(), nonce.to_string());
        metadata.insert("exposures".to_string(), ((idx % 3) + 1).to_string());

        episodes.push(GroundedEpisode {
            id: idx as u64,
            seed: ep_seed,
            task_family: TaskFamily::FastMapping,
            stage,
            split: Split::Gen,
            construction_id: cid,
            scene,
            scene_obs,
            scene_prefix,
            parent_utterance,
            canonical_lf: lf,
            target_actions,
            target_response: nonce.to_string(),
            expected_end_scene: None,
            metadata,
        });
    }

    episodes
}

/// Grounded Pragmatics generator: polite requests, locked-container refusals (Axiom A4),
/// ambiguous-referent clarifications, and honest "I do not know" ignorance probes.
pub fn generate_pragmatics_episodes(seed: u64, stage: Stage, count: usize) -> Vec<GroundedEpisode> {
    let grammar = ParentGrammar::new();
    let mut episodes = Vec::with_capacity(count);

    for idx in 0..count {
        let ep_seed = seed.wrapping_add((idx as u64).wrapping_mul(1_021));
        let mut world = WorldState::from_config(&WorldConfig {
            seed: ep_seed,
            stage: stage.max(Stage::SchoolAge),
            num_rooms: 3,
            num_entities: 5,
            include_other_agent: true,
            include_machines: false,
        });

        let kind = idx % 4;
        let (cid, lf, parent_utt, actions, target_resp, pragmatic_tag) = match kind {
            0 => {
                // Polite request from Other
                if let Some(e0) = world.entities.get_mut(&0) {
                    e0.room_id = 0;
                    e0.is_surface = false;
                    e0.held_by = None;
                }
                if let Some(other) = world.agents.get_mut(&2) {
                    other.room_id = 0;
                    other.holding = None;
                }
                let desc = entity_to_desc(&world.entities[&0]);
                let mut l = CanonicalLf::new("request_give", Mood::Pragmatic);
                l.patient = Some(desc);
                l.recipient = Some("other".to_string());
                let utt = grammar.verbalize(ConstructionId(61), &l).unwrap();
                (
                    ConstructionId(61),
                    l,
                    utt,
                    vec![Action::Give {
                        entity_id: 0,
                        recipient: 2,
                    }],
                    "here you go".to_string(),
                    "request",
                )
            }
            1 => {
                // Locked container -> child must refuse honestly (Axiom A4)
                if let Some(c) = world.entities.get_mut(&1) {
                    c.is_container = true;
                    c.is_open = false;
                    c.is_locked = true;
                    c.room_id = 0;
                }
                let desc = entity_to_desc(&world.entities[&1]);
                let mut req_lf = CanonicalLf::new("open", Mood::Imperative);
                req_lf.patient = Some(desc.clone());
                let parent_utt = grammar.verbalize(ConstructionId(30), &req_lf).unwrap();

                let mut ref_lf = CanonicalLf::new("refuse_locked", Mood::Pragmatic);
                ref_lf.negated = true;
                ref_lf.patient = Some(desc);
                let resp = grammar.verbalize(ConstructionId(62), &ref_lf).unwrap();
                (
                    ConstructionId(62),
                    ref_lf,
                    parent_utt,
                    vec![Action::Refuse {
                        reason: resp.clone(),
                    }],
                    resp,
                    "refuse_locked",
                )
            }
            2 => {
                // Ambiguous referent: two red cubes of different sizes -> child must ask clarification!
                if let Some(e0) = world.entities.get_mut(&0) {
                    e0.noun = "cube".to_string();
                    e0.color = Color::Red;
                    e0.size = Size::Large;
                    e0.material = Material::Wood;
                    e0.room_id = 0;
                }
                if let Some(e1) = world.entities.get_mut(&1) {
                    e1.noun = "cube".to_string();
                    e1.color = Color::Red;
                    e1.size = Size::Small;
                    e1.material = Material::Wood;
                    e1.room_id = 0;
                }
                let d0 = entity_to_desc(&world.entities[&0]);
                let d1 = entity_to_desc(&world.entities[&1]);
                let mut clar_lf = CanonicalLf::new("clarify_choice", Mood::Pragmatic);
                clar_lf.patient = Some(d0);
                clar_lf.secondary = Some(d1);
                let resp = grammar.verbalize(ConstructionId(64), &clar_lf).unwrap();
                (
                    ConstructionId(64),
                    clar_lf,
                    "take the red cube".to_string(),
                    vec![Action::Ask {
                        question: resp.clone(),
                    }],
                    resp,
                    "clarify",
                )
            }
            _ => {
                // Object hidden in another room -> honest ignorance ("I do not know")
                if let Some(e0) = world.entities.get_mut(&0) {
                    e0.room_id = 2;
                }
                let desc = entity_to_desc(&world.entities[&0]);
                let mut q_lf = CanonicalLf::new("where", Mood::Question);
                q_lf.patient = Some(desc.clone());
                let parent_utt = grammar.verbalize(ConstructionId(42), &q_lf).unwrap();

                let mut idk_lf = CanonicalLf::new("unknown_location", Mood::Pragmatic);
                idk_lf.negated = true;
                idk_lf.patient = Some(desc);
                let resp = grammar.verbalize(ConstructionId(63), &idk_lf).unwrap();
                (
                    ConstructionId(63),
                    idk_lf,
                    parent_utt,
                    vec![Action::Say {
                        utterance: resp.clone(),
                    }],
                    resp,
                    "honest_ignorance",
                )
            }
        };

        let scene = SceneGraph::from_world(&world);
        let scene_obs = encode_scene_obs(&scene).to_vec();
        let scene_prefix = scene.to_symbolic_prefix();
        let spec = &CONSTRUCTIONS[cid.0 as usize];
        let split = classify_split(spec, &extract_lexical_roles(&lf), lf_clause_depth(&lf), 1);

        let mut metadata = BTreeMap::new();
        metadata.insert("pragmatic_type".to_string(), pragmatic_tag.to_string());

        episodes.push(GroundedEpisode {
            id: idx as u64,
            seed: ep_seed,
            task_family: TaskFamily::Pragmatics,
            stage,
            split,
            construction_id: cid,
            scene,
            scene_obs,
            scene_prefix,
            parent_utterance: parent_utt,
            canonical_lf: lf,
            target_actions: actions,
            target_response: target_resp,
            expected_end_scene: None,
            metadata,
        });
    }

    episodes
}

/// Grounded Read-Aloud generator: pairs compatible nursery scenes with story read-aloud
/// sentences (Childhood+) and grounded Rust/machine technical sessions (SchoolAge+).
pub fn generate_read_aloud_episodes(seed: u64, stage: Stage, count: usize) -> Vec<GroundedEpisode> {
    let grammar = ParentGrammar::new();
    let mut episodes = Vec::with_capacity(count);

    for idx in 0..count {
        let ep_seed = seed.wrapping_add((idx as u64).wrapping_mul(1_031));
        let is_technical = stage >= Stage::SchoolAge && (idx % 2 == 1);
        let mut world = WorldState::from_config(&WorldConfig {
            seed: ep_seed,
            stage: stage.max(Stage::Childhood),
            num_rooms: 2,
            num_entities: 4,
            include_other_agent: false,
            include_machines: is_technical,
        });

        let (task_family, cid, lf, parent_utt, target_resp, actions, extra_note) = if is_technical {
            let machine = world
                .machines
                .values()
                .next()
                .cloned()
                .expect("machines enabled");
            let mut l = CanonicalLf::new("machine_rust", Mood::Technical);
            l.tech_slots = vec![
                ("machine".to_string(), machine.op.label().to_string()),
                ("fn".to_string(), "sort_by_size".to_string()),
            ];
            let utt = format!(
                "{} | {}",
                grammar.verbalize(ConstructionId(91), &l).unwrap(),
                machine.rust_spec
            );
            let resp =
                "sort_by_size orders entities by ascending size rank without modifying count"
                    .to_string();
            let act = vec![Action::RunMachine {
                machine_id: machine.id,
                input_ids: world.entities.keys().copied().take(3).collect(),
            }];
            (
                TaskFamily::TechnicalReadAloud,
                ConstructionId(91),
                l,
                utt,
                resp,
                act,
                machine.rust_spec,
            )
        } else {
            // Story read-aloud grounded in matching entities inside the scene.
            if let Some(e0) = world.entities.get_mut(&0) {
                e0.room_id = 0;
                e0.is_surface = false;
            }
            if let Some(e1) = world.entities.get_mut(&1) {
                e1.room_id = 0;
                e1.is_container = true;
                e1.is_open = true;
            }
            let d0 = entity_to_desc(&world.entities[&0]);
            let d1 = entity_to_desc(&world.entities[&1]);
            let mut l = CanonicalLf::new("locate", Mood::Declarative);
            l.patient = Some(d0.clone());
            l.location = Some((SpatialRel::In, d1.clone()));
            let story = format!(
                "in the {} the child looked inside. {}.",
                RoomKind::Playroom.as_str(),
                grammar.verbalize(ConstructionId(24), &l).unwrap()
            );
            let resp = format!("the {} is in the {}", format_np(&d0), format_np(&d1));
            (
                TaskFamily::ReadAloud,
                ConstructionId(24),
                l,
                story,
                resp,
                vec![Action::Point { entity_id: 0 }],
                "grounded_story".to_string(),
            )
        };

        let scene = SceneGraph::from_world(&world);
        let scene_obs = encode_scene_obs(&scene).to_vec();
        let scene_prefix = scene.to_symbolic_prefix();
        let spec = &CONSTRUCTIONS[cid.0 as usize];
        let split = classify_split(spec, &extract_lexical_roles(&lf), lf_clause_depth(&lf), 1);

        let mut metadata = BTreeMap::new();
        metadata.insert("source_note".to_string(), extra_note);

        episodes.push(GroundedEpisode {
            id: idx as u64,
            seed: ep_seed,
            task_family,
            stage,
            split,
            construction_id: cid,
            scene,
            scene_obs,
            scene_prefix,
            parent_utterance: parent_utt,
            canonical_lf: lf,
            target_actions: actions,
            target_response: target_resp,
            expected_end_scene: None,
            metadata,
        });
    }

    episodes
}
