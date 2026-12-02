use crate::world::{
    Action, Agent, AgentId, AgentRole, Category, Color, Entity, EntityId, MachineId, MachineOp,
    Material, ProgramMachine, RoomId, RoomKind, Shape, Size, Stage, WorldState,
};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SpatialRel {
    In,
    On,
    Under,
    Beside,
    Near,
    Behind,
    Holding,
}

impl SpatialRel {
    pub fn as_str(self) -> &'static str {
        match self {
            SpatialRel::In => "in",
            SpatialRel::On => "on",
            SpatialRel::Under => "under",
            SpatialRel::Beside => "beside",
            SpatialRel::Near => "near",
            SpatialRel::Behind => "behind",
            SpatialRel::Holding => "holding",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s {
            "in" | "inside" | "into" => Some(SpatialRel::In),
            "on" | "onto" | "upon" => Some(SpatialRel::On),
            "under" | "beneath" | "below" => Some(SpatialRel::Under),
            "beside" => Some(SpatialRel::Beside),
            "near" => Some(SpatialRel::Near),
            "behind" => Some(SpatialRel::Behind),
            "holding" => Some(SpatialRel::Holding),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RelationEdge {
    pub subject_id: u32,
    pub subject_is_agent: bool,
    pub rel: SpatialRel,
    pub object_id: EntityId,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntitySnapshot {
    pub id: EntityId,
    pub noun: String,
    pub color: Color,
    pub shape: Shape,
    pub size: Size,
    pub material: Material,
    pub category: Category,
    pub count: u32,
    pub is_container: bool,
    pub is_surface: bool,
    pub is_open: bool,
    pub is_locked: bool,
    pub room_id: RoomId,
    pub pos: (i16, i16),
    pub held_by: Option<AgentId>,
    pub contained_in: Option<EntityId>,
    pub supported_by: Option<EntityId>,
}

impl From<&Entity> for EntitySnapshot {
    fn from(e: &Entity) -> Self {
        Self {
            id: e.id,
            noun: e.noun.clone(),
            color: e.color,
            shape: e.shape,
            size: e.size,
            material: e.material,
            category: e.category,
            count: e.count,
            is_container: e.is_container,
            is_surface: e.is_surface,
            is_open: e.is_open,
            is_locked: e.is_locked,
            room_id: e.room_id,
            pos: e.pos,
            held_by: e.held_by,
            contained_in: e.contained_in,
            supported_by: e.supported_by,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSnapshot {
    pub id: AgentId,
    pub role: AgentRole,
    pub name: String,
    pub room_id: RoomId,
    pub pos: (i16, i16),
    pub holding: Option<EntityId>,
    pub goal_kind: u8,
}

impl From<&Agent> for AgentSnapshot {
    fn from(a: &Agent) -> Self {
        Self {
            id: a.id,
            role: a.role,
            name: a.name.clone(),
            room_id: a.room_id,
            pos: a.pos,
            holding: a.holding,
            goal_kind: a.goal.kind_index() as u8,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachineSnapshot {
    pub id: MachineId,
    pub name: String,
    pub room_id: RoomId,
    pub op: MachineOp,
    pub input_len: usize,
    pub output_len: usize,
    pub last_run_ok: bool,
}

impl From<&ProgramMachine> for MachineSnapshot {
    fn from(m: &ProgramMachine) -> Self {
        let (output_len, last_run_ok) = match &m.last_output {
            Some(out) => (out.ordered_ids.len(), true),
            None => (0, false),
        };
        Self {
            id: m.id,
            name: m.name.clone(),
            room_id: m.room_id,
            op: m.op.clone(),
            input_len: m.input_tray.len(),
            output_len,
            last_run_ok,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SymbolicEvent {
    pub step: u64,
    pub actor_role: AgentRole,
    pub predicate: String,
    pub patient_id: Option<EntityId>,
    pub secondary_id: Option<EntityId>,
    pub ok: bool,
    pub detail: String,
}

/// Canonical symbolic scene description (ground truth the parent verbalizes).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneGraph {
    pub seed: u64,
    pub stage: Stage,
    pub step: u64,
    pub active_room_id: RoomId,
    pub active_room_kind: RoomKind,
    pub entities: Vec<EntitySnapshot>,
    pub agents: Vec<AgentSnapshot>,
    pub machines: Vec<MachineSnapshot>,
    pub relations: Vec<RelationEdge>,
    pub last_event: Option<SymbolicEvent>,
}

impl SceneGraph {
    pub fn from_world(world: &WorldState) -> Self {
        let active_room_id = world
            .agent_by_role(AgentRole::Child)
            .map(|a| a.room_id)
            .unwrap_or(0);
        let active_room_kind = world
            .rooms
            .get(&active_room_id)
            .map(|r| r.kind)
            .unwrap_or(RoomKind::Playroom);

        let entities: Vec<EntitySnapshot> =
            world.entities.values().map(EntitySnapshot::from).collect();
        let agents: Vec<AgentSnapshot> = world.agents.values().map(AgentSnapshot::from).collect();
        let machines: Vec<MachineSnapshot> =
            world.machines.values().map(MachineSnapshot::from).collect();

        let mut relations = Vec::new();
        for a in &agents {
            if let Some(eid) = a.holding {
                relations.push(RelationEdge {
                    subject_id: a.id,
                    subject_is_agent: true,
                    rel: SpatialRel::Holding,
                    object_id: eid,
                });
            }
        }
        for e in &entities {
            if let Some(cid) = e.contained_in {
                relations.push(RelationEdge {
                    subject_id: e.id,
                    subject_is_agent: false,
                    rel: SpatialRel::In,
                    object_id: cid,
                });
            }
            if let Some(sid) = e.supported_by {
                relations.push(RelationEdge {
                    subject_id: e.id,
                    subject_is_agent: false,
                    rel: SpatialRel::On,
                    object_id: sid,
                });
            }
        }
        // Deterministic proximity relations (`Beside` when Manhattan distance == 1 in same room).
        for i in 0..entities.len() {
            for j in (i + 1)..entities.len() {
                let a = &entities[i];
                let b = &entities[j];
                if a.room_id == b.room_id && a.contained_in.is_none() && b.contained_in.is_none() {
                    let dist = (a.pos.0 - b.pos.0).abs() + (a.pos.1 - b.pos.1).abs();
                    if dist == 1 {
                        relations.push(RelationEdge {
                            subject_id: a.id,
                            subject_is_agent: false,
                            rel: SpatialRel::Beside,
                            object_id: b.id,
                        });
                    }
                }
            }
        }

        let last_event = world.event_log.last().map(|ev| {
            let actor_role = world
                .agents
                .get(&ev.actor)
                .map(|a| a.role)
                .unwrap_or(AgentRole::Child);
            let (pred, p1, p2) = match &ev.action {
                Action::Move { .. } => ("move", None, None),
                Action::Take { entity_id } => ("take", Some(*entity_id), None),
                Action::Give {
                    entity_id,
                    recipient,
                } => ("give", Some(*entity_id), Some(*recipient)),
                Action::Open { entity_id } => ("open", Some(*entity_id), None),
                Action::Close { entity_id } => ("close", Some(*entity_id), None),
                Action::Push { entity_id, .. } => ("push", Some(*entity_id), None),
                Action::PutIn {
                    item_id,
                    container_id,
                } => ("put_in", Some(*item_id), Some(*container_id)),
                Action::PutOn {
                    item_id,
                    surface_id,
                } => ("put_on", Some(*item_id), Some(*surface_id)),
                Action::Say { .. } => ("say", None, None),
                Action::RunMachine { machine_id, .. } => ("run_machine", Some(*machine_id), None),
                Action::Point { entity_id } => ("point", Some(*entity_id), None),
                Action::Ask { .. } => ("ask", None, None),
                Action::Refuse { .. } => ("refuse", None, None),
                Action::Wait => ("wait", None, None),
            };
            SymbolicEvent {
                step: ev.step,
                actor_role,
                predicate: pred.to_string(),
                patient_id: p1,
                secondary_id: p2,
                ok: ev.ok,
                detail: ev.message.clone(),
            }
        });

        Self {
            seed: world.seed,
            stage: world.stage,
            step: world.step,
            active_room_id,
            active_room_kind,
            entities,
            agents,
            machines,
            relations,
            last_event,
        }
    }

    /// Compact canonical symbolic prefix for teacher logging and episode audits.
    pub fn to_symbolic_prefix(&self) -> String {
        let mut parts = vec![format!(
            "scene(stage={},room={},step={})",
            self.stage.name(),
            self.active_room_kind.as_str(),
            self.step
        )];
        for e in &self.entities {
            parts.push(format!(
                "ent#{}:{}[c={},sh={},sz={},m={},n={},open={},lock={}]",
                e.id,
                e.noun,
                e.color.as_str(),
                e.shape.as_str(),
                e.size.as_str(),
                e.material.as_str(),
                e.count,
                e.is_open as u8,
                e.is_locked as u8
            ));
        }
        for r in &self.relations {
            let subj = if r.subject_is_agent {
                format!("ag#{}", r.subject_id)
            } else {
                format!("ent#{}", r.subject_id)
            };
            parts.push(format!(
                "rel({},{},ent#{})",
                subj,
                r.rel.as_str(),
                r.object_id
            ));
        }
        parts.join(" | ")
    }
}

/// Canonical noun-phrase semantic descriptor used inside `CanonicalLf`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EntityDesc {
    pub noun: String,
    pub size: Option<Size>,
    pub color: Option<Color>,
    pub material: Option<Material>,
    pub shape: Option<Shape>,
    pub count: Option<u32>,
    pub rel_clause: Option<Box<RelClause>>,
}

impl EntityDesc {
    pub fn simple(noun: impl Into<String>) -> Self {
        Self {
            noun: noun.into(),
            size: None,
            color: None,
            material: None,
            shape: None,
            count: None,
            rel_clause: None,
        }
    }

    pub fn from_snapshot(
        e: &EntitySnapshot,
        include_size: bool,
        include_color: bool,
        include_material: bool,
    ) -> Self {
        Self {
            noun: e.noun.clone(),
            size: include_size.then_some(e.size),
            color: include_color.then_some(e.color),
            material: include_material.then_some(e.material),
            shape: None,
            count: None,
            rel_clause: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RelClause {
    Spatial { rel: SpatialRel, anchor: EntityDesc },
    ObjectRel { agent: String, verb: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Mood {
    Holophrase,
    Declarative,
    Imperative,
    Question,
    Pragmatic,
    Technical,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Quantifier {
    None,
    Universal,
    Existential,
    NegUniversal,
    Zero,
}

/// Canonical logical form (semantic frame) shared across parent generation,
/// compositional round-trip self-test, and grounded benchmark evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CanonicalLf {
    pub predicate: String,
    pub mood: Mood,
    pub negated: bool,
    pub quantifier: Quantifier,
    pub agent: Option<String>,
    pub patient: Option<EntityDesc>,
    pub recipient: Option<String>,
    pub location: Option<(SpatialRel, EntityDesc)>,
    pub secondary: Option<EntityDesc>,
    pub manner: Option<String>,
    pub room: Option<RoomKind>,
    pub count: Option<u32>,
    pub property: Option<String>,
    pub cause: Option<Box<CanonicalLf>>,
    pub condition: Option<Box<CanonicalLf>>,
    pub then_clause: Option<Box<CanonicalLf>>,
    pub tech_slots: Vec<(String, String)>,
}

impl CanonicalLf {
    pub fn new(predicate: impl Into<String>, mood: Mood) -> Self {
        Self {
            predicate: predicate.into(),
            mood,
            negated: false,
            quantifier: Quantifier::None,
            agent: None,
            patient: None,
            recipient: None,
            location: None,
            secondary: None,
            manner: None,
            room: None,
            count: None,
            property: None,
            cause: None,
            condition: None,
            then_clause: None,
            tech_slots: Vec::new(),
        }
    }
}

/// Deterministic signed feature hash into a slice of `buf`.
fn hash_add(buf: &mut [f32], key: &str, scale: f32) {
    let mut hasher = Sha256::new();
    hasher.update(key.as_bytes());
    let digest = hasher.finalize();
    let len = buf.len();
    if len == 0 {
        return;
    }
    for k in 0..4 {
        let idx = ((digest[k * 2] as usize) | ((digest[k * 2 + 1] as usize) << 8)) % len;
        let sign = if (digest[8 + k] & 1) == 0 { 1.0 } else { -1.0 };
        buf[idx] += sign * scale;
    }
}

/// Deterministic 256-dim typed observation vector encoder for `SceneGraph`.
///
/// Layout:
/// - `[0..16]`: global header (stage 6, room kind 6, step, entity/agent/machine counts)
/// - `[16..144]`: 8 entity slots x 16 dims
/// - `[144..192]`: 3 agent slots x 16 dims
/// - `[192..224]`: 4 program machine slots x 8 dims
/// - `[224..256]`: spatial relation & symbolic event signed projections (16 + 16 dims)
pub fn encode_scene_obs(scene: &SceneGraph) -> [f32; 256] {
    let mut obs = [0.0f32; 256];

    // [0..16] Global scene header
    obs[scene.stage.as_index().min(5)] = 1.0;
    obs[6 + scene.active_room_kind.index().min(5)] = 1.0;
    obs[12] = ((scene.step as f32) + 1.0).ln() / 8.0;
    obs[13] = (scene.entities.len() as f32 / 16.0).min(1.0);
    obs[14] = (scene.agents.len() as f32 / 4.0).min(1.0);
    obs[15] = (scene.machines.len() as f32 / 4.0).min(1.0);

    // [16..144] 8 entity slots x 16 dims
    let mut sorted_entities = scene.entities.clone();
    sorted_entities.sort_by_key(|e| e.id);
    for (slot, e) in sorted_entities.iter().take(8).enumerate() {
        let base = 16 + slot * 16;
        let c_ang = std::f32::consts::TAU * (e.color.index() as f32) / (Color::ALL.len() as f32);
        let sh_ang = std::f32::consts::TAU * (e.shape.index() as f32) / (Shape::ALL.len() as f32);
        let m_ang =
            std::f32::consts::TAU * (e.material.index() as f32) / (Material::ALL.len() as f32);
        let cat_ang =
            std::f32::consts::TAU * (e.category.index() as f32) / (Category::ALL.len() as f32);

        obs[base] = 1.0;
        obs[base + 1] = c_ang.sin();
        obs[base + 2] = c_ang.cos();
        obs[base + 3] = sh_ang.sin();
        obs[base + 4] = sh_ang.cos();
        obs[base + 5] = e.size.scalar();
        obs[base + 6] = m_ang.sin();
        obs[base + 7] = m_ang.cos();
        obs[base + 8] = cat_ang.sin();
        obs[base + 9] = cat_ang.cos();
        obs[base + 10] = ((e.count as f32) + 1.0).ln() / 4.0;
        obs[base + 11] = if e.is_container { 1.0 } else { 0.0 };
        obs[base + 12] = if e.is_open { 1.0 } else { 0.0 };
        obs[base + 13] = if e.is_locked { 1.0 } else { 0.0 };
        obs[base + 14] = if e.held_by.is_some() { 1.0 } else { 0.0 };
        obs[base + 15] =
            ((e.room_id as f32) * 8.0 + e.pos.0 as f32 + e.pos.1 as f32 * 0.125) / 64.0;
    }

    // [144..192] 3 agent slots x 16 dims
    let mut sorted_agents = scene.agents.clone();
    sorted_agents.sort_by_key(|a| a.id);
    for (slot, a) in sorted_agents.iter().take(3).enumerate() {
        let base = 144 + slot * 16;
        obs[base] = 1.0;
        obs[base + 1 + a.role.index().min(2)] = 1.0;
        obs[base + 4] = (a.room_id as f32) / 6.0;
        obs[base + 5] = (a.pos.0 as f32) / 8.0;
        obs[base + 6] = (a.pos.1 as f32) / 8.0;
        obs[base + 7] = if a.holding.is_some() { 1.0 } else { 0.0 };
        obs[base + 8] = a.holding.map(|id| ((id + 1) as f32) / 16.0).unwrap_or(0.0);
        obs[base + 9 + (a.goal_kind as usize).min(4)] = 1.0;
        obs[base + 14] = (a.id as f32) / 4.0;
        obs[base + 15] = if a.room_id == scene.active_room_id {
            1.0
        } else {
            0.0
        };
    }

    // [192..224] 4 machine slots x 8 dims
    let mut sorted_machines = scene.machines.clone();
    sorted_machines.sort_by_key(|m| m.id);
    for (slot, m) in sorted_machines.iter().take(4).enumerate() {
        let base = 192 + slot * 8;
        obs[base] = 1.0;
        obs[base + 1 + m.op.kind_index().min(3)] = 1.0;
        obs[base + 5] = (m.input_len as f32 / 8.0).min(1.0);
        obs[base + 6] = (m.output_len as f32 / 8.0).min(1.0);
        obs[base + 7] = if m.last_run_ok { 1.0 } else { 0.0 };
    }

    // [224..240] Spatial relation summary
    let rel_slice = &mut obs[224..240];
    for edge in &scene.relations {
        let key = format!(
            "rel:{}:{}:{}:{}",
            edge.subject_is_agent as u8,
            edge.subject_id,
            edge.rel.as_str(),
            edge.object_id
        );
        hash_add(rel_slice, &key, 0.25);
    }
    for v in rel_slice.iter_mut() {
        *v = v.tanh();
    }

    // [240..256] Last symbolic event summary
    let ev_slice = &mut obs[240..256];
    if let Some(ev) = &scene.last_event {
        let key = format!(
            "ev:{}:{}:{:?}:{:?}:{}",
            ev.actor_role.as_str(),
            ev.predicate,
            ev.patient_id,
            ev.secondary_id,
            ev.ok as u8
        );
        hash_add(ev_slice, &key, 0.5);
    }
    for v in ev_slice.iter_mut() {
        *v = v.tanh();
    }

    obs
}

/// Reward-free transition triple `(obs_t, action_t, obs_{t+1})` for R08 JEPA world encoder training.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JepaTransition {
    pub seed: u64,
    pub step: u64,
    pub obs_t: Vec<f32>,
    pub action_id: u16,
    pub action: Action,
    pub obs_t1: Vec<f32>,
    pub ok: bool,
}

/// Deterministic sampler of `(obs_t, action_t, obs_{t+1})` transitions across nursery steps.
pub fn sample_jepa_transitions(seed: u64, stage: Stage, count: usize) -> Vec<JepaTransition> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x4A45_5041_u64);
    let mut world = WorldState::new(seed, stage);
    let mut out = Vec::with_capacity(count);

    for i in 0..count {
        if i > 0 && i % 16 == 0 {
            world = WorldState::new(seed.wrapping_add((i as u64) * 97), stage);
        }
        let obs_t = encode_scene_obs(&SceneGraph::from_world(&world));
        let child_id = 1;
        let child_room = world.agents[&child_id].room_id;

        let room_entities: Vec<EntityId> = world
            .entities
            .values()
            .filter(|e| e.room_id == child_room)
            .map(|e| e.id)
            .collect();
        let containers: Vec<EntityId> = world
            .entities
            .values()
            .filter(|e| e.room_id == child_room && e.is_container)
            .map(|e| e.id)
            .collect();
        let surfaces: Vec<EntityId> = world
            .entities
            .values()
            .filter(|e| e.room_id == child_room && e.is_surface)
            .map(|e| e.id)
            .collect();
        let machines: Vec<MachineId> = world
            .machines
            .values()
            .filter(|m| m.room_id == child_room)
            .map(|m| m.id)
            .collect();

        let action = match rng.gen_range(0..9) {
            0 => {
                let target_room = rng.gen_range(0..world.rooms.len()) as RoomId;
                let dx = rng.gen_range(-1..=1);
                let dy = rng.gen_range(-1..=1);
                Action::Move {
                    room_id: target_room,
                    dx,
                    dy,
                }
            }
            1 if !room_entities.is_empty() => Action::Take {
                entity_id: room_entities[rng.gen_range(0..room_entities.len())],
            },
            2 if !containers.is_empty() => Action::Open {
                entity_id: containers[rng.gen_range(0..containers.len())],
            },
            3 if !containers.is_empty() => Action::Close {
                entity_id: containers[rng.gen_range(0..containers.len())],
            },
            4 if !room_entities.is_empty() => Action::Push {
                entity_id: room_entities[rng.gen_range(0..room_entities.len())],
                dx: rng.gen_range(-1..=1),
                dy: rng.gen_range(-1..=1),
                manner: Some("slowly".to_string()),
            },
            5 if !room_entities.is_empty() && !containers.is_empty() => Action::PutIn {
                item_id: room_entities[rng.gen_range(0..room_entities.len())],
                container_id: containers[rng.gen_range(0..containers.len())],
            },
            6 if !room_entities.is_empty() && !surfaces.is_empty() => Action::PutOn {
                item_id: room_entities[rng.gen_range(0..room_entities.len())],
                surface_id: surfaces[rng.gen_range(0..surfaces.len())],
            },
            7 if !machines.is_empty() && !room_entities.is_empty() => Action::RunMachine {
                machine_id: machines[rng.gen_range(0..machines.len())],
                input_ids: room_entities.iter().take(3).copied().collect(),
            },
            _ => Action::Wait,
        };

        let action_id = action.action_kind_id();
        let outcome = world.apply_action(child_id, action.clone());
        let obs_t1 = encode_scene_obs(&SceneGraph::from_world(&world));

        out.push(JepaTransition {
            seed: world.seed,
            step: outcome.step,
            obs_t: obs_t.to_vec(),
            action_id,
            action,
            obs_t1: obs_t1.to_vec(),
            ok: outcome.ok,
        });
    }

    out
}
