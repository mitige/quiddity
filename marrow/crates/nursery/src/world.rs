use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Developmental stage matching `spec/developmental-stages.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Stage {
    Birth = 0,
    Infancy = 1,
    Childhood = 2,
    SchoolAge = 3,
    Adolescence = 4,
    Adulthood = 5,
}

impl Stage {
    pub const ALL: [Stage; 6] = [
        Stage::Birth,
        Stage::Infancy,
        Stage::Childhood,
        Stage::SchoolAge,
        Stage::Adolescence,
        Stage::Adulthood,
    ];

    pub fn as_index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Stage::Birth => "birth",
            Stage::Infancy => "infancy",
            Stage::Childhood => "childhood",
            Stage::SchoolAge => "school_age",
            Stage::Adolescence => "adolescence",
            Stage::Adulthood => "adulthood",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Color {
    Red,
    Blue,
    Green,
    Yellow,
    Orange,
    Purple,
    White,
    Black,
    Brown,
    Gray,
    Pink,
    Silver,
    Gold,
    Teal,
}

impl Color {
    pub const ALL: [Color; 14] = [
        Color::Red,
        Color::Blue,
        Color::Green,
        Color::Yellow,
        Color::Orange,
        Color::Purple,
        Color::White,
        Color::Black,
        Color::Brown,
        Color::Gray,
        Color::Pink,
        Color::Silver,
        Color::Gold,
        Color::Teal,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Color::Red => "red",
            Color::Blue => "blue",
            Color::Green => "green",
            Color::Yellow => "yellow",
            Color::Orange => "orange",
            Color::Purple => "purple",
            Color::White => "white",
            Color::Black => "black",
            Color::Brown => "brown",
            Color::Gray => "gray",
            Color::Pink => "pink",
            Color::Silver => "silver",
            Color::Gold => "gold",
            Color::Teal => "teal",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|c| c.as_str() == s)
    }

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|c| *c == self).unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Shape {
    Cube,
    Sphere,
    Cylinder,
    Cone,
    Prism,
    Pyramid,
    Ring,
    Disc,
    Star,
    Box,
    Block,
    Wedge,
}

impl Shape {
    pub const ALL: [Shape; 12] = [
        Shape::Cube,
        Shape::Sphere,
        Shape::Cylinder,
        Shape::Cone,
        Shape::Prism,
        Shape::Pyramid,
        Shape::Ring,
        Shape::Disc,
        Shape::Star,
        Shape::Box,
        Shape::Block,
        Shape::Wedge,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Shape::Cube => "cube",
            Shape::Sphere => "sphere",
            Shape::Cylinder => "cylinder",
            Shape::Cone => "cone",
            Shape::Prism => "prism",
            Shape::Pyramid => "pyramid",
            Shape::Ring => "ring",
            Shape::Disc => "disc",
            Shape::Star => "star",
            Shape::Box => "box",
            Shape::Block => "block",
            Shape::Wedge => "wedge",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|c| c.as_str() == s)
    }

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|c| *c == self).unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Size {
    Tiny,
    Small,
    Medium,
    Large,
    Huge,
}

impl Size {
    pub const ALL: [Size; 5] = [
        Size::Tiny,
        Size::Small,
        Size::Medium,
        Size::Large,
        Size::Huge,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Size::Tiny => "tiny",
            Size::Small => "small",
            Size::Medium => "medium",
            Size::Large => "large",
            Size::Huge => "huge",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s {
            "tiny" | "little" => Some(Size::Tiny),
            "small" => Some(Size::Small),
            "medium" => Some(Size::Medium),
            "large" | "big" => Some(Size::Large),
            "huge" | "giant" => Some(Size::Huge),
            _ => None,
        }
    }

    pub fn scalar(self) -> f32 {
        match self {
            Size::Tiny => 0.2,
            Size::Small => 0.4,
            Size::Medium => 0.6,
            Size::Large => 0.8,
            Size::Huge => 1.0,
        }
    }

    pub fn rank(self) -> u8 {
        match self {
            Size::Tiny => 1,
            Size::Small => 2,
            Size::Medium => 3,
            Size::Large => 4,
            Size::Huge => 5,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Material {
    Wood,
    Metal,
    Plastic,
    Glass,
    Cloth,
    Stone,
    Paper,
    Rubber,
    Clay,
    Cardboard,
}

impl Material {
    pub const ALL: [Material; 10] = [
        Material::Wood,
        Material::Metal,
        Material::Plastic,
        Material::Glass,
        Material::Cloth,
        Material::Stone,
        Material::Paper,
        Material::Rubber,
        Material::Clay,
        Material::Cardboard,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Material::Wood => "wooden",
            Material::Metal => "metal",
            Material::Plastic => "plastic",
            Material::Glass => "glass",
            Material::Cloth => "cloth",
            Material::Stone => "stone",
            Material::Paper => "paper",
            Material::Rubber => "rubber",
            Material::Clay => "clay",
            Material::Cardboard => "cardboard",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s {
            "wood" | "wooden" => Some(Material::Wood),
            "metal" | "iron" | "steel" => Some(Material::Metal),
            "plastic" => Some(Material::Plastic),
            "glass" => Some(Material::Glass),
            "cloth" | "fabric" => Some(Material::Cloth),
            "stone" | "marble" => Some(Material::Stone),
            "paper" => Some(Material::Paper),
            "rubber" => Some(Material::Rubber),
            "clay" | "ceramic" => Some(Material::Clay),
            "cardboard" => Some(Material::Cardboard),
            _ => None,
        }
    }

    pub fn weight_rank(self) -> u8 {
        match self {
            Material::Paper => 1,
            Material::Cloth => 2,
            Material::Cardboard => 3,
            Material::Plastic => 4,
            Material::Rubber => 5,
            Material::Wood => 6,
            Material::Glass => 7,
            Material::Clay => 8,
            Material::Stone => 9,
            Material::Metal => 10,
        }
    }

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|m| *m == self).unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Category {
    Toy,
    Container,
    Surface,
    Tool,
    Food,
    Book,
    Token,
    MachinePart,
    Key,
    Instrument,
}

impl Category {
    pub const ALL: [Category; 10] = [
        Category::Toy,
        Category::Container,
        Category::Surface,
        Category::Tool,
        Category::Food,
        Category::Book,
        Category::Token,
        Category::MachinePart,
        Category::Key,
        Category::Instrument,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Category::Toy => "toy",
            Category::Container => "container",
            Category::Surface => "surface",
            Category::Tool => "tool",
            Category::Food => "food",
            Category::Book => "book",
            Category::Token => "token",
            Category::MachinePart => "part",
            Category::Key => "key",
            Category::Instrument => "instrument",
        }
    }

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|c| *c == self).unwrap_or(0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RoomKind {
    Playroom,
    Kitchen,
    Workshop,
    Library,
    Garden,
    Hallway,
}

impl RoomKind {
    pub const ALL: [RoomKind; 6] = [
        RoomKind::Playroom,
        RoomKind::Kitchen,
        RoomKind::Workshop,
        RoomKind::Library,
        RoomKind::Garden,
        RoomKind::Hallway,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            RoomKind::Playroom => "playroom",
            RoomKind::Kitchen => "kitchen",
            RoomKind::Workshop => "workshop",
            RoomKind::Library => "library",
            RoomKind::Garden => "garden",
            RoomKind::Hallway => "hallway",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|r| r.as_str() == s)
    }

    pub fn index(self) -> usize {
        Self::ALL.iter().position(|r| *r == self).unwrap_or(0)
    }
}

pub type RoomId = u32;
pub type EntityId = u32;
pub type AgentId = u32;
pub type MachineId = u32;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Room {
    pub id: RoomId,
    pub kind: RoomKind,
    pub name: String,
    pub width: u8,
    pub height: u8,
    pub neighbors: Vec<RoomId>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Entity {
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
    pub contents: Vec<EntityId>,
    pub supported_by: Option<EntityId>,
    pub contained_in: Option<EntityId>,
    pub room_id: RoomId,
    pub pos: (i16, i16),
    pub held_by: Option<AgentId>,
}

impl Entity {
    pub fn is_accessible(&self) -> bool {
        self.held_by.is_none()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AgentRole {
    Parent,
    Child,
    Other,
}

impl AgentRole {
    pub fn as_str(self) -> &'static str {
        match self {
            AgentRole::Parent => "parent",
            AgentRole::Child => "child",
            AgentRole::Other => "other",
        }
    }

    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s {
            "parent" | "teacher" => Some(AgentRole::Parent),
            "child" | "learner" => Some(AgentRole::Child),
            "other" | "friend" | "visitor" | "peer" => Some(AgentRole::Other),
            _ => None,
        }
    }

    pub fn index(self) -> usize {
        match self {
            AgentRole::Parent => 0,
            AgentRole::Child => 1,
            AgentRole::Other => 2,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgentGoal {
    Idle,
    ObtainEntity(EntityId),
    PlaceInContainer { item: EntityId, container: EntityId },
    PlaceOnSurface { item: EntityId, surface: EntityId },
    GoToRoom(RoomId),
    RunMachine { machine: MachineId },
    ClarifyAmbiguity { noun: String },
}

impl AgentGoal {
    pub fn kind_index(&self) -> usize {
        match self {
            AgentGoal::Idle => 0,
            AgentGoal::ObtainEntity(_) => 1,
            AgentGoal::PlaceInContainer { .. } | AgentGoal::PlaceOnSurface { .. } => 2,
            AgentGoal::GoToRoom(_) => 3,
            AgentGoal::RunMachine { .. } | AgentGoal::ClarifyAmbiguity { .. } => 4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Agent {
    pub id: AgentId,
    pub role: AgentRole,
    pub name: String,
    pub room_id: RoomId,
    pub pos: (i16, i16),
    pub holding: Option<EntityId>,
    pub goal: AgentGoal,
    pub last_utterance: Option<String>,
}

/// Deterministic machine-as-object inside the nursery (`spec/architecture.md` §2).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MachineOp {
    SortBySizeAsc,
    SortByWeightAsc,
    CountAll,
    CountByColor(Color),
    FilterByColor(Color),
    FilterByMaterial(Material),
    MapIncreaseCount(u32),
}

impl MachineOp {
    pub fn kind_index(&self) -> usize {
        match self {
            MachineOp::SortBySizeAsc | MachineOp::SortByWeightAsc => 0,
            MachineOp::CountAll | MachineOp::CountByColor(_) => 1,
            MachineOp::FilterByColor(_) | MachineOp::FilterByMaterial(_) => 2,
            MachineOp::MapIncreaseCount(_) => 3,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            MachineOp::SortBySizeAsc => "sorter",
            MachineOp::SortByWeightAsc => "weigher",
            MachineOp::CountAll | MachineOp::CountByColor(_) => "counter",
            MachineOp::FilterByColor(_) | MachineOp::FilterByMaterial(_) => "filter",
            MachineOp::MapIncreaseCount(_) => "mapper",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MachineOutput {
    pub ordered_ids: Vec<EntityId>,
    pub scalar_count: Option<u32>,
    pub summary: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramMachine {
    pub id: MachineId,
    pub name: String,
    pub room_id: RoomId,
    pub op: MachineOp,
    pub input_tray: Vec<EntityId>,
    pub last_output: Option<MachineOutput>,
    pub rust_spec: String,
}

/// Complete nursery action enum covering movement, manipulation, speech, machines, and pragmatics.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Action {
    Move {
        room_id: RoomId,
        dx: i8,
        dy: i8,
    },
    Take {
        entity_id: EntityId,
    },
    Give {
        entity_id: EntityId,
        recipient: AgentId,
    },
    Open {
        entity_id: EntityId,
    },
    Close {
        entity_id: EntityId,
    },
    Push {
        entity_id: EntityId,
        dx: i8,
        dy: i8,
        manner: Option<String>,
    },
    PutIn {
        item_id: EntityId,
        container_id: EntityId,
    },
    PutOn {
        item_id: EntityId,
        surface_id: EntityId,
    },
    Say {
        utterance: String,
    },
    RunMachine {
        machine_id: MachineId,
        input_ids: Vec<EntityId>,
    },
    Point {
        entity_id: EntityId,
    },
    Ask {
        question: String,
    },
    Refuse {
        reason: String,
    },
    Wait,
}

impl Action {
    /// Stable compact action-kind discriminant for policy/JEPA heads.
    pub fn action_kind_id(&self) -> u16 {
        match self {
            Action::Move { .. } => 0,
            Action::Take { .. } => 1,
            Action::Give { .. } => 2,
            Action::Open { .. } => 3,
            Action::Close { .. } => 4,
            Action::Push { .. } => 5,
            Action::PutIn { .. } => 6,
            Action::PutOn { .. } => 7,
            Action::Say { .. } => 8,
            Action::RunMachine { .. } => 9,
            Action::Point { .. } => 10,
            Action::Ask { .. } => 11,
            Action::Refuse { .. } => 12,
            Action::Wait => 13,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepOutcome {
    pub ok: bool,
    pub actor: AgentId,
    pub action: Action,
    pub message: String,
    pub step: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldConfig {
    pub seed: u64,
    pub stage: Stage,
    pub num_rooms: usize,
    pub num_entities: usize,
    pub include_other_agent: bool,
    pub include_machines: bool,
}

impl WorldConfig {
    pub fn for_stage(seed: u64, stage: Stage) -> Self {
        match stage {
            Stage::Birth => Self {
                seed,
                stage,
                num_rooms: 1,
                num_entities: 1,
                include_other_agent: false,
                include_machines: false,
            },
            Stage::Infancy => Self {
                seed,
                stage,
                num_rooms: 1,
                num_entities: 2,
                include_other_agent: false,
                include_machines: false,
            },
            Stage::Childhood => Self {
                seed,
                stage,
                num_rooms: 2,
                num_entities: 4,
                include_other_agent: false,
                include_machines: false,
            },
            Stage::SchoolAge => Self {
                seed,
                stage,
                num_rooms: 3,
                num_entities: 6,
                include_other_agent: true,
                include_machines: true,
            },
            Stage::Adolescence | Stage::Adulthood => Self {
                seed,
                stage,
                num_rooms: 4,
                num_entities: 8,
                include_other_agent: true,
                include_machines: true,
            },
        }
    }
}

/// Deterministic, seeded procedural nursery state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldState {
    pub seed: u64,
    pub stage: Stage,
    pub step: u64,
    pub rooms: BTreeMap<RoomId, Room>,
    pub entities: BTreeMap<EntityId, Entity>,
    pub agents: BTreeMap<AgentId, Agent>,
    pub machines: BTreeMap<MachineId, ProgramMachine>,
    pub event_log: Vec<StepOutcome>,
}

const OBJECT_NOUNS: &[(&str, Category, bool, bool)] = &[
    ("ball", Category::Toy, false, false),
    ("block", Category::Toy, false, false),
    ("cube", Category::Toy, false, false),
    ("sphere", Category::Toy, false, false),
    ("ring", Category::Toy, false, false),
    ("cup", Category::Container, true, false),
    ("box", Category::Container, true, false),
    ("crate", Category::Container, true, false),
    ("bin", Category::Container, true, false),
    ("basket", Category::Container, true, false),
    ("jar", Category::Container, true, false),
    ("bowl", Category::Container, true, false),
    ("table", Category::Surface, false, true),
    ("shelf", Category::Surface, false, true),
    ("tray", Category::Surface, false, true),
    ("bench", Category::Surface, false, true),
    ("book", Category::Book, false, false),
    ("wrench", Category::Tool, false, false),
    ("hammer", Category::Tool, false, false),
    ("apple", Category::Food, false, false),
    ("coin", Category::Token, false, false),
    ("gear", Category::MachinePart, false, false),
    ("key", Category::Key, false, false),
    ("bell", Category::Instrument, false, false),
];

impl WorldState {
    pub fn from_config(cfg: &WorldConfig) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(cfg.seed ^ ((cfg.stage as u64) << 40));
        let num_rooms = cfg.num_rooms.clamp(1, RoomKind::ALL.len());
        let mut rooms = BTreeMap::new();
        for idx in 0..num_rooms {
            let kind = RoomKind::ALL[idx];
            let mut neighbors = Vec::new();
            if idx > 0 {
                neighbors.push((idx - 1) as RoomId);
            }
            if idx + 1 < num_rooms {
                neighbors.push((idx + 1) as RoomId);
            }
            rooms.insert(
                idx as RoomId,
                Room {
                    id: idx as RoomId,
                    kind,
                    name: kind.as_str().to_string(),
                    width: 8,
                    height: 8,
                    neighbors,
                },
            );
        }

        let mut agents = BTreeMap::new();
        agents.insert(
            0,
            Agent {
                id: 0,
                role: AgentRole::Parent,
                name: "parent".to_string(),
                room_id: 0,
                pos: (1, 1),
                holding: None,
                goal: AgentGoal::Idle,
                last_utterance: None,
            },
        );
        agents.insert(
            1,
            Agent {
                id: 1,
                role: AgentRole::Child,
                name: "child".to_string(),
                room_id: 0,
                pos: (2, 1),
                holding: None,
                goal: AgentGoal::Idle,
                last_utterance: None,
            },
        );
        if cfg.include_other_agent {
            let other_room = if num_rooms > 1 {
                rng.gen_range(0..num_rooms) as RoomId
            } else {
                0
            };
            agents.insert(
                2,
                Agent {
                    id: 2,
                    role: AgentRole::Other,
                    name: "other".to_string(),
                    room_id: other_room,
                    pos: (4, 3),
                    holding: None,
                    goal: AgentGoal::Idle,
                    last_utterance: None,
                },
            );
        }

        let mut entities = BTreeMap::new();
        let num_entities = cfg.num_entities.clamp(1, 16);
        let mut container_ids = Vec::new();
        let mut surface_ids = Vec::new();

        for i in 0..num_entities {
            let id = i as EntityId;
            // Ensure at least one container and one surface when num_entities >= 3.
            let (noun, category, is_container, is_surface) = if i == 1 && num_entities >= 3 {
                ("box", Category::Container, true, false)
            } else if i == 2 && num_entities >= 4 {
                ("table", Category::Surface, false, true)
            } else {
                OBJECT_NOUNS[rng.gen_range(0..OBJECT_NOUNS.len())]
            };

            let color = Color::ALL[rng.gen_range(0..Color::ALL.len())];
            let shape = if noun == "box" || noun == "crate" || noun == "bin" {
                Shape::Box
            } else if noun == "ball" || noun == "sphere" {
                Shape::Sphere
            } else if noun == "cube" || noun == "block" {
                Shape::Cube
            } else if noun == "ring" {
                Shape::Ring
            } else {
                Shape::ALL[rng.gen_range(0..Shape::ALL.len())]
            };
            let size = Size::ALL[rng.gen_range(0..Size::ALL.len())];
            let material = Material::ALL[rng.gen_range(0..Material::ALL.len())];
            let count = if cfg.stage >= Stage::Childhood && !is_container && !is_surface {
                rng.gen_range(1..=4)
            } else {
                1
            };
            let room_id = if i < 3 {
                0
            } else {
                rng.gen_range(0..num_rooms) as RoomId
            };
            let pos = (rng.gen_range(0..8), rng.gen_range(0..8));
            let is_open = if is_container {
                rng.gen_bool(0.75)
            } else {
                false
            };
            let is_locked = if is_container && !is_open && cfg.stage >= Stage::SchoolAge {
                rng.gen_bool(0.25)
            } else {
                false
            };

            if is_container {
                container_ids.push(id);
            }
            if is_surface {
                surface_ids.push(id);
            }

            entities.insert(
                id,
                Entity {
                    id,
                    noun: noun.to_string(),
                    color,
                    shape,
                    size,
                    material,
                    category,
                    count,
                    is_container,
                    is_surface,
                    is_open,
                    is_locked,
                    contents: Vec::new(),
                    supported_by: None,
                    contained_in: None,
                    room_id,
                    pos,
                    held_by: None,
                },
            );
        }

        // Optionally place one non-container object on a surface or inside an open container.
        if let Some(&surf_id) = surface_ids.first() {
            let surf_room = entities[&surf_id].room_id;
            let surf_pos = entities[&surf_id].pos;
            if let Some(item_id) = entities
                .values()
                .find(|e| {
                    e.id != surf_id && !e.is_container && !e.is_surface && e.room_id == surf_room
                })
                .map(|e| e.id)
            {
                if let Some(ent) = entities.get_mut(&item_id) {
                    ent.supported_by = Some(surf_id);
                    ent.pos = surf_pos;
                }
            }
        }

        // Assign a simple goal to `Other` if present.
        if let Some(other) = agents.get_mut(&2) {
            if let Some(&first_obj) = entities.keys().next() {
                other.goal = AgentGoal::ObtainEntity(first_obj);
            }
        }

        let mut machines = BTreeMap::new();
        if cfg.include_machines {
            let filter_color = Color::ALL[rng.gen_range(0..4)];
            machines.insert(
                0,
                ProgramMachine {
                    id: 0,
                    name: "sorter_box".to_string(),
                    room_id: 0,
                    op: MachineOp::SortBySizeAsc,
                    input_tray: Vec::new(),
                    last_output: None,
                    rust_spec: "fn sort_by_size(items: &mut [Entity]) { items.sort_by_key(|e| e.size.rank()); }".to_string(),
                },
            );
            machines.insert(
                1,
                ProgramMachine {
                    id: 1,
                    name: "counter_box".to_string(),
                    room_id: 0,
                    op: MachineOp::CountAll,
                    input_tray: Vec::new(),
                    last_output: None,
                    rust_spec: "fn count_items(items: &[Entity]) -> u32 { items.iter().map(|e| e.count).sum() }".to_string(),
                },
            );
            machines.insert(
                2,
                ProgramMachine {
                    id: 2,
                    name: "filter_box".to_string(),
                    room_id: if num_rooms > 1 { 1 } else { 0 },
                    op: MachineOp::FilterByColor(filter_color),
                    input_tray: Vec::new(),
                    last_output: None,
                    rust_spec: format!(
                        "fn filter_color(items: &[Entity]) -> Vec<u32> {{ items.iter().filter(|e| e.color == Color::{:?}).map(|e| e.id).collect() }}",
                        filter_color
                    ),
                },
            );
        }

        Self {
            seed: cfg.seed,
            stage: cfg.stage,
            step: 0,
            rooms,
            entities,
            agents,
            machines,
            event_log: Vec::new(),
        }
    }

    pub fn new(seed: u64, stage: Stage) -> Self {
        Self::from_config(&WorldConfig::for_stage(seed, stage))
    }

    pub fn agent_by_role(&self, role: AgentRole) -> Option<&Agent> {
        self.agents.values().find(|a| a.role == role)
    }

    /// Execute one deterministic action by `actor_id`.
    pub fn apply_action(&mut self, actor_id: AgentId, action: Action) -> StepOutcome {
        self.step += 1;
        let step = self.step;
        if !self.agents.contains_key(&actor_id) {
            let outcome = StepOutcome {
                ok: false,
                actor: actor_id,
                action,
                message: format!("unknown actor {actor_id}"),
                step,
            };
            self.event_log.push(outcome.clone());
            return outcome;
        }

        let (ok, message) = match &action {
            Action::Move { room_id, dx, dy } => self.exec_move(actor_id, *room_id, *dx, *dy),
            Action::Take { entity_id } => self.exec_take(actor_id, *entity_id),
            Action::Give {
                entity_id,
                recipient,
            } => self.exec_give(actor_id, *entity_id, *recipient),
            Action::Open { entity_id } => self.exec_open(actor_id, *entity_id),
            Action::Close { entity_id } => self.exec_close(actor_id, *entity_id),
            Action::Push {
                entity_id,
                dx,
                dy,
                manner,
            } => self.exec_push(actor_id, *entity_id, *dx, *dy, manner.as_deref()),
            Action::PutIn {
                item_id,
                container_id,
            } => self.exec_put_in(actor_id, *item_id, *container_id),
            Action::PutOn {
                item_id,
                surface_id,
            } => self.exec_put_on(actor_id, *item_id, *surface_id),
            Action::Say { utterance } => {
                if let Some(a) = self.agents.get_mut(&actor_id) {
                    a.last_utterance = Some(utterance.clone());
                }
                (true, format!("said: {utterance}"))
            }
            Action::RunMachine {
                machine_id,
                input_ids,
            } => self.exec_run_machine(actor_id, *machine_id, input_ids),
            Action::Point { entity_id } => {
                if self.entities.contains_key(entity_id) {
                    (true, format!("pointed at entity {entity_id}"))
                } else {
                    (false, format!("entity {entity_id} not found"))
                }
            }
            Action::Ask { question } => {
                if let Some(a) = self.agents.get_mut(&actor_id) {
                    a.last_utterance = Some(question.clone());
                }
                (true, format!("asked: {question}"))
            }
            Action::Refuse { reason } => {
                if let Some(a) = self.agents.get_mut(&actor_id) {
                    a.last_utterance = Some(reason.clone());
                }
                (true, format!("refused: {reason}"))
            }
            Action::Wait => (true, "waited".to_string()),
        };

        let outcome = StepOutcome {
            ok,
            actor: actor_id,
            action,
            message,
            step,
        };
        self.event_log.push(outcome.clone());
        outcome
    }

    fn exec_move(&mut self, actor_id: AgentId, room_id: RoomId, dx: i8, dy: i8) -> (bool, String) {
        let Some(room) = self.rooms.get(&room_id) else {
            return (false, format!("unknown room {room_id}"));
        };
        let (max_x, max_y) = (room.width as i16 - 1, room.height as i16 - 1);
        let held = self.agents[&actor_id].holding;
        let new_pos = {
            let agent = self.agents.get_mut(&actor_id).unwrap();
            agent.room_id = room_id;
            agent.pos.0 = (agent.pos.0 + dx as i16).clamp(0, max_x);
            agent.pos.1 = (agent.pos.1 + dy as i16).clamp(0, max_y);
            agent.pos
        };
        if let Some(item_id) = held {
            if let Some(ent) = self.entities.get_mut(&item_id) {
                ent.room_id = room_id;
                ent.pos = new_pos;
            }
        }
        (true, format!("moved to room {room_id} at {new_pos:?}"))
    }

    fn exec_take(&mut self, actor_id: AgentId, entity_id: EntityId) -> (bool, String) {
        let actor_room = self.agents[&actor_id].room_id;
        if self.agents[&actor_id].holding.is_some() {
            return (false, "agent hands already full".to_string());
        }
        let Some((ent_room, is_surface, contained_in, held_by)) = self
            .entities
            .get(&entity_id)
            .map(|e| (e.room_id, e.is_surface, e.contained_in, e.held_by))
        else {
            return (false, format!("unknown entity {entity_id}"));
        };
        if ent_room != actor_room {
            return (false, "entity in different room".to_string());
        }
        if is_surface {
            return (false, "cannot lift surface".to_string());
        }
        if held_by.is_some() {
            return (false, "entity already held".to_string());
        }
        if let Some(parent_c) = contained_in {
            if !self.entities[&parent_c].is_open {
                return (false, "container is closed".to_string());
            }
            if let Some(c) = self.entities.get_mut(&parent_c) {
                c.contents.retain(|&id| id != entity_id);
            }
        }
        let actor_pos = self.agents[&actor_id].pos;
        if let Some(ent_mut) = self.entities.get_mut(&entity_id) {
            ent_mut.held_by = Some(actor_id);
            ent_mut.contained_in = None;
            ent_mut.supported_by = None;
            ent_mut.pos = actor_pos;
        }
        self.agents.get_mut(&actor_id).unwrap().holding = Some(entity_id);
        (true, format!("took entity {entity_id}"))
    }

    fn exec_give(
        &mut self,
        actor_id: AgentId,
        entity_id: EntityId,
        recipient: AgentId,
    ) -> (bool, String) {
        if !self.agents.contains_key(&recipient) {
            return (false, format!("unknown recipient {recipient}"));
        }
        if self.agents[&actor_id].holding != Some(entity_id) {
            // Allow direct handoff if entity is free in same room.
            let take_res = self.exec_take(actor_id, entity_id);
            if !take_res.0 {
                return take_res;
            }
        }
        if self.agents[&recipient].holding.is_some() {
            return (false, "recipient already holding an item".to_string());
        }
        let rec_room = self.agents[&recipient].room_id;
        let rec_pos = self.agents[&recipient].pos;
        self.agents.get_mut(&actor_id).unwrap().holding = None;
        self.agents.get_mut(&recipient).unwrap().holding = Some(entity_id);
        if let Some(ent) = self.entities.get_mut(&entity_id) {
            ent.held_by = Some(recipient);
            ent.room_id = rec_room;
            ent.pos = rec_pos;
        }
        (
            true,
            format!("gave entity {entity_id} to agent {recipient}"),
        )
    }

    fn exec_open(&mut self, actor_id: AgentId, entity_id: EntityId) -> (bool, String) {
        let actor_room = self.agents[&actor_id].room_id;
        let Some(ent) = self.entities.get_mut(&entity_id) else {
            return (false, format!("unknown entity {entity_id}"));
        };
        if ent.room_id != actor_room {
            return (false, "container in different room".to_string());
        }
        if !ent.is_container {
            return (false, "entity is not a container".to_string());
        }
        if ent.is_locked {
            return (false, "container is locked".to_string());
        }
        ent.is_open = true;
        (true, format!("opened entity {entity_id}"))
    }

    fn exec_close(&mut self, actor_id: AgentId, entity_id: EntityId) -> (bool, String) {
        let actor_room = self.agents[&actor_id].room_id;
        let Some(ent) = self.entities.get_mut(&entity_id) else {
            return (false, format!("unknown entity {entity_id}"));
        };
        if ent.room_id != actor_room {
            return (false, "container in different room".to_string());
        }
        if !ent.is_container {
            return (false, "entity is not a container".to_string());
        }
        ent.is_open = false;
        (true, format!("closed entity {entity_id}"))
    }

    fn exec_push(
        &mut self,
        actor_id: AgentId,
        entity_id: EntityId,
        dx: i8,
        dy: i8,
        manner: Option<&str>,
    ) -> (bool, String) {
        let actor_room = self.agents[&actor_id].room_id;
        let Some(room) = self.rooms.get(&actor_room) else {
            return (false, "invalid room".to_string());
        };
        let (max_x, max_y) = (room.width as i16 - 1, room.height as i16 - 1);
        let Some(ent) = self.entities.get_mut(&entity_id) else {
            return (false, format!("unknown entity {entity_id}"));
        };
        if ent.room_id != actor_room {
            return (false, "entity in different room".to_string());
        }
        if ent.held_by.is_some() {
            return (false, "cannot push held entity".to_string());
        }
        ent.pos.0 = (ent.pos.0 + dx as i16).clamp(0, max_x);
        ent.pos.1 = (ent.pos.1 + dy as i16).clamp(0, max_y);
        let pos = ent.pos;
        let contents = ent.contents.clone();
        for child_id in contents {
            if let Some(c) = self.entities.get_mut(&child_id) {
                c.pos = pos;
            }
        }
        let manner_note = manner.unwrap_or("steadily");
        (
            true,
            format!("pushed entity {entity_id} {manner_note} to {pos:?}"),
        )
    }

    fn exec_put_in(
        &mut self,
        actor_id: AgentId,
        item_id: EntityId,
        container_id: EntityId,
    ) -> (bool, String) {
        if item_id == container_id {
            return (false, "cannot put entity inside itself".to_string());
        }
        if !self.entities.contains_key(&item_id) || !self.entities.contains_key(&container_id) {
            return (false, "unknown item or container".to_string());
        }
        let container_ok = {
            let c = &self.entities[&container_id];
            c.is_container && c.is_open && c.room_id == self.agents[&actor_id].room_id
        };
        if !container_ok {
            return (false, "container unavailable or closed".to_string());
        }
        if self.agents[&actor_id].holding == Some(item_id) {
            self.agents.get_mut(&actor_id).unwrap().holding = None;
        }
        let (c_room, c_pos) = {
            let c = &self.entities[&container_id];
            (c.room_id, c.pos)
        };
        if let Some(old_c) = self.entities[&item_id].contained_in {
            if let Some(oc) = self.entities.get_mut(&old_c) {
                oc.contents.retain(|&id| id != item_id);
            }
        }
        if let Some(item) = self.entities.get_mut(&item_id) {
            item.held_by = None;
            item.supported_by = None;
            item.contained_in = Some(container_id);
            item.room_id = c_room;
            item.pos = c_pos;
        }
        let c = self.entities.get_mut(&container_id).unwrap();
        if !c.contents.contains(&item_id) {
            c.contents.push(item_id);
        }
        (true, format!("put entity {item_id} into {container_id}"))
    }

    fn exec_put_on(
        &mut self,
        actor_id: AgentId,
        item_id: EntityId,
        surface_id: EntityId,
    ) -> (bool, String) {
        if item_id == surface_id {
            return (false, "cannot put entity on itself".to_string());
        }
        if !self.entities.contains_key(&item_id) || !self.entities.contains_key(&surface_id) {
            return (false, "unknown item or surface".to_string());
        }
        let surface_room = self.entities[&surface_id].room_id;
        let surface_pos = self.entities[&surface_id].pos;
        if surface_room != self.agents[&actor_id].room_id {
            return (false, "surface in different room".to_string());
        }
        if self.agents[&actor_id].holding == Some(item_id) {
            self.agents.get_mut(&actor_id).unwrap().holding = None;
        }
        if let Some(old_c) = self.entities[&item_id].contained_in {
            if let Some(oc) = self.entities.get_mut(&old_c) {
                oc.contents.retain(|&id| id != item_id);
            }
        }
        if let Some(item) = self.entities.get_mut(&item_id) {
            item.held_by = None;
            item.contained_in = None;
            item.supported_by = Some(surface_id);
            item.room_id = surface_room;
            item.pos = surface_pos;
        }
        (true, format!("put entity {item_id} on {surface_id}"))
    }

    fn exec_run_machine(
        &mut self,
        actor_id: AgentId,
        machine_id: MachineId,
        input_ids: &[EntityId],
    ) -> (bool, String) {
        let Some(machine) = self.machines.get(&machine_id).cloned() else {
            return (false, format!("unknown machine {machine_id}"));
        };
        if machine.room_id != self.agents[&actor_id].room_id {
            return (false, "machine in different room".to_string());
        }
        let valid_inputs: Vec<&Entity> = input_ids
            .iter()
            .filter_map(|id| self.entities.get(id))
            .collect();
        let output = match machine.op {
            MachineOp::SortBySizeAsc => {
                let mut pairs: Vec<(u8, EntityId)> =
                    valid_inputs.iter().map(|e| (e.size.rank(), e.id)).collect();
                pairs.sort();
                let ordered: Vec<EntityId> = pairs.into_iter().map(|(_, id)| id).collect();
                MachineOutput {
                    summary: format!("sorted {} items by size", ordered.len()),
                    ordered_ids: ordered,
                    scalar_count: None,
                }
            }
            MachineOp::SortByWeightAsc => {
                let mut pairs: Vec<(u8, EntityId)> = valid_inputs
                    .iter()
                    .map(|e| (e.material.weight_rank(), e.id))
                    .collect();
                pairs.sort();
                let ordered: Vec<EntityId> = pairs.into_iter().map(|(_, id)| id).collect();
                MachineOutput {
                    summary: format!("sorted {} items by weight", ordered.len()),
                    ordered_ids: ordered,
                    scalar_count: None,
                }
            }
            MachineOp::CountAll => {
                let total: u32 = valid_inputs.iter().map(|e| e.count).sum();
                MachineOutput {
                    ordered_ids: valid_inputs.iter().map(|e| e.id).collect(),
                    scalar_count: Some(total),
                    summary: format!("counted total={total}"),
                }
            }
            MachineOp::CountByColor(color) => {
                let total: u32 = valid_inputs
                    .iter()
                    .filter(|e| e.color == color)
                    .map(|e| e.count)
                    .sum();
                MachineOutput {
                    ordered_ids: valid_inputs
                        .iter()
                        .filter(|e| e.color == color)
                        .map(|e| e.id)
                        .collect(),
                    scalar_count: Some(total),
                    summary: format!("counted {} {} items", total, color.as_str()),
                }
            }
            MachineOp::FilterByColor(color) => {
                let kept: Vec<EntityId> = valid_inputs
                    .iter()
                    .filter(|e| e.color == color)
                    .map(|e| e.id)
                    .collect();
                MachineOutput {
                    summary: format!("kept {} {} items", kept.len(), color.as_str()),
                    ordered_ids: kept,
                    scalar_count: None,
                }
            }
            MachineOp::FilterByMaterial(mat) => {
                let kept: Vec<EntityId> = valid_inputs
                    .iter()
                    .filter(|e| e.material == mat)
                    .map(|e| e.id)
                    .collect();
                MachineOutput {
                    summary: format!("kept {} {} items", kept.len(), mat.as_str()),
                    ordered_ids: kept,
                    scalar_count: None,
                }
            }
            MachineOp::MapIncreaseCount(delta) => {
                let ids: Vec<EntityId> = valid_inputs.iter().map(|e| e.id).collect();
                for &id in &ids {
                    if let Some(ent) = self.entities.get_mut(&id) {
                        ent.count = ent.count.saturating_add(delta);
                    }
                }
                MachineOutput {
                    summary: format!("incremented {} items by {delta}", ids.len()),
                    ordered_ids: ids,
                    scalar_count: None,
                }
            }
        };

        let summary = output.summary.clone();
        if let Some(m) = self.machines.get_mut(&machine_id) {
            m.input_tray = input_ids.to_vec();
            m.last_output = Some(output);
        }
        (true, format!("ran machine {}: {summary}", machine.name))
    }
}
