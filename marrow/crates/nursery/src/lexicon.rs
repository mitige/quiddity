use crate::world::Stage;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum LexCategory {
    ConcreteNoun,
    AbstractNoun,
    TechnicalNoun,
    ColorAdj,
    ShapeAdj,
    SizeAdj,
    MaterialAdj,
    StateAdj,
    Verb,
    TechnicalVerb,
    Adverb,
    Preposition,
    FunctionWord,
    PragmaticMarker,
    NumberWord,
    CompoundNoun,
    PhrasalVerb,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LexEntry {
    pub lemma: String,
    pub category: LexCategory,
    pub min_stage: Stage,
}

#[derive(Debug, Clone)]
pub struct Lexicon {
    entries: BTreeMap<String, LexEntry>,
}

impl Default for Lexicon {
    fn default() -> Self {
        Self::standard()
    }
}

impl Lexicon {
    /// Builds the curated nursery English lexicon (>= 2,000 genuine real English lexical items).
    pub fn standard() -> Self {
        let mut entries = BTreeMap::new();

        let groups: &[(&[&str], LexCategory, Stage)] = &[
            (CONCRETE_NOUNS_STAGE0, LexCategory::ConcreteNoun, Stage::Birth),
            (CONCRETE_NOUNS_STAGE1, LexCategory::ConcreteNoun, Stage::Infancy),
            (CONCRETE_NOUNS_STAGE2, LexCategory::ConcreteNoun, Stage::Childhood),
            (CONCRETE_NOUNS_STAGE3, LexCategory::ConcreteNoun, Stage::SchoolAge),
            (ABSTRACT_NOUNS_STAGE2, LexCategory::AbstractNoun, Stage::Childhood),
            (ABSTRACT_NOUNS_STAGE3, LexCategory::AbstractNoun, Stage::SchoolAge),
            (TECHNICAL_NOUNS_STAGE4, LexCategory::TechnicalNoun, Stage::SchoolAge),
            (COLOR_ADJS, LexCategory::ColorAdj, Stage::Infancy),
            (SHAPE_ADJS, LexCategory::ShapeAdj, Stage::Infancy),
            (SIZE_ADJS, LexCategory::SizeAdj, Stage::Infancy),
            (MATERIAL_ADJS, LexCategory::MaterialAdj, Stage::Childhood),
            (STATE_ADJS, LexCategory::StateAdj, Stage::Childhood),
            (VERBS_STAGE0, LexCategory::Verb, Stage::Birth),
            (VERBS_STAGE1, LexCategory::Verb, Stage::Infancy),
            (VERBS_STAGE2, LexCategory::Verb, Stage::Childhood),
            (VERBS_STAGE3, LexCategory::Verb, Stage::SchoolAge),
            (TECHNICAL_VERBS_STAGE4, LexCategory::TechnicalVerb, Stage::SchoolAge),
            (ADVERBS, LexCategory::Adverb, Stage::Childhood),
            (PREPOSITIONS, LexCategory::Preposition, Stage::Infancy),
            (FUNCTION_WORDS, LexCategory::FunctionWord, Stage::Infancy),
            (PRAGMATIC_MARKERS, LexCategory::PragmaticMarker, Stage::Birth),
            (NUMBER_WORDS, LexCategory::NumberWord, Stage::Infancy),
            (COMPOUND_NOUNS, LexCategory::CompoundNoun, Stage::Childhood),
            (PHRASAL_VERBS, LexCategory::PhrasalVerb, Stage::Childhood),
        ];

        for &(words, category, min_stage) in groups {
            for &w in words {
                entries.entry(w.to_string()).or_insert_with(|| LexEntry {
                    lemma: w.to_string(),
                    category,
                    min_stage,
                });
            }
        }

        Self { entries }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, word: &str) -> bool {
        self.entries.contains_key(word)
    }

    pub fn get(&self, word: &str) -> Option<&LexEntry> {
        self.entries.get(word)
    }

    pub fn all_entries(&self) -> impl Iterator<Item = &LexEntry> {
        self.entries.values()
    }

    pub fn words_for_stage(&self, stage: Stage) -> Vec<&LexEntry> {
        self.entries
            .values()
            .filter(|e| e.min_stage <= stage)
            .collect()
    }

    pub fn words_in_category(&self, cat: LexCategory) -> Vec<&LexEntry> {
        self.entries
            .values()
            .filter(|e| e.category == cat)
            .collect()
    }
}

const CONCRETE_NOUNS_STAGE0: &[&str] = &[
    "ball", "block", "box", "cup", "cube", "book", "table", "chair", "door", "room",
    "toy", "ring", "star", "bell", "key", "hat", "shoe", "bag", "bowl", "spoon",
    "fork", "plate", "jar", "bin", "crate", "shelf", "tray", "bench", "bed", "lamp",
    "clock", "apple", "pear", "bread", "milk", "water", "cake", "cookie", "cat", "dog",
    "bird", "fish", "duck", "frog", "bear", "rabbit", "mouse", "horse", "cow", "sheep",
    "parent", "child", "other", "hand", "foot", "head", "eye", "ear", "nose", "mouth",
    "car", "train", "boat", "bus", "bike", "truck", "plane", "house", "tree", "flower",
    "leaf", "stone", "rock", "sand", "mud", "rain", "sun", "moon", "cloud", "wind",
];

const CONCRETE_NOUNS_STAGE1: &[&str] = &[
    "basket", "bucket", "bottle", "mug", "jug", "pitcher", "pot", "pan", "kettle", "lid",
    "can", "tin", "pouch", "sack", "trunk", "chest", "drawer", "cabinet", "closet", "locker",
    "rack", "stand", "stool", "desk", "counter", "ledge", "mat", "rug", "blanket", "pillow",
    "sheet", "towel", "cloth", "napkin", "apron", "coat", "jacket", "shirt", "pants", "sock",
    "glove", "scarf", "belt", "button", "zipper", "pocket", "ribbon", "string", "rope", "cord",
    "thread", "yarn", "wire", "chain", "hook", "nail", "screw", "bolt", "nut", "washer",
    "gear", "wheel", "axle", "lever", "pulley", "spring", "hinge", "latch", "lock", "handle",
    "knob", "switch", "dial", "gauge", "meter", "scale", "ruler", "tape", "pencil", "pen",
    "crayon", "marker", "chalk", "brush", "paint", "paper", "card", "note", "page", "letter",
    "stamp", "sticker", "badge", "coin", "token", "tile", "brick", "plank", "board", "stick",
    "rod", "pole", "peg", "pin", "clip", "clamp", "wedge", "cone", "prism", "sphere",
    "cylinder", "pyramid", "disc", "marble", "bead", "pebble", "shell", "feather", "acorn", "seed",
    "berry", "plum", "peach", "grape", "lemon", "lime", "melon", "mango", "cherry", "banana",
    "orange", "carrot", "potato", "tomato", "onion", "bean", "pea", "corn", "rice", "oat",
    "nutmeg", "honey", "butter", "cheese", "egg", "soup", "salad", "pie", "tart", "bun",
];

const CONCRETE_NOUNS_STAGE2: &[&str] = &[
    "playroom", "kitchen", "workshop", "library", "garden", "hallway", "attic", "cellar", "porch", "yard",
    "balcony", "corridor", "pantry", "studio", "nursery", "classroom", "office", "garage", "barn", "shed",
    "bridge", "tunnel", "tower", "castle", "cottage", "cabin", "tent", "fence", "gate", "wall",
    "floor", "ceiling", "roof", "window", "mirror", "frame", "picture", "poster", "map", "chart",
    "globe", "compass", "lantern", "candle", "torch", "bulb", "shade", "curtain", "blind", "carpet",
    "cushion", "sofa", "couch", "cradle", "crib", "hammock", "swing", "slide", "seesaw", "sandbox",
    "puzzle", "domino", "chess", "checker", "dice", "doll", "puppet", "kite", "top", "yo-yo",
    "drum", "flute", "horn", "harp", "piano", "guitar", "violin", "whistle", "chime", "gong",
    "hammer", "wrench", "pliers", "saw", "chisel", "drill", "mallet", "trowel", "shovel", "rake",
    "hoe", "broom", "mop", "sponge", "rag", "duster", "comb", "soap", "shampoo", "toothbrush",
    "teapot", "teacup", "saucer", "ladle", "whisk", "grater", "peeler", "strainer", "funnel", "sieve",
    "colander", "spatula", "tongs", "skillet", "roaster", "steamer", "toaster", "oven", "stove", "fridge",
    "freezer", "sink", "faucet", "drain", "pipe", "hose", "nozzle", "valve", "pump", "tank",
    "barrel", "cask", "keg", "vat", "tub", "basin", "trough", "urn", "vase", "flask",
    "beaker", "vial", "ampoule", "tube", "pipette", "dropper", "syringe", "lens", "magnifier", "prism",
    "magnet", "battery", "cell", "coil", "fuse", "plug", "socket", "cable", "antenna", "speaker",
    "microphone", "screen", "monitor", "keyboard", "mousepad", "printer", "scanner", "camera", "tripod", "album",
    "folder", "binder", "notebook", "journal", "diary", "ledger", "manual", "atlas", "dictionary", "catalog",
    "calendar", "schedule", "ticket", "receipt", "coupon", "voucher", "envelope", "parcel", "package", "carton",
    "suitcase", "backpack", "satchel", "briefcase", "wallet", "purse", "locket", "bracelet", "necklace", "earring",
    "watch", "brooch", "crown", "tiara", "helmet", "cap", "beret", "hood", "bonnet", "visor",
    "boot", "sandal", "slipper", "sneaker", "clog", "mitten", "sweater", "cardigan", "vest", "cloak",
    "cape", "robe", "gown", "dress", "skirt", "blouse", "tunic", "overall", "jeans", "shorts",
];

const CONCRETE_NOUNS_STAGE3: &[&str] = &[
    "acorn", "almond", "walnut", "pecan", "hazelnut", "chestnut", "peanut", "pistachio", "cashew", "coconut",
    "apricot", "fig", "date", "raisin", "prune", "currant", "cranberry", "blueberry", "raspberry", "blackberry",
    "strawberry", "pineapple", "papaya", "guava", "kiwi", "lychee", "pomegranate", "tangerine", "grapefruit", "nectarine",
    "radish", "turnip", "parsnip", "beet", "celery", "spinach", "lettuce", "cabbage", "broccoli", "cauliflower",
    "zucchini", "squash", "pumpkin", "cucumber", "pepper", "eggplant", "artichoke", "asparagus", "leek", "garlic",
    "ginger", "basil", "thyme", "rosemary", "parsley", "mint", "sage", "oregano", "cinnamon", "clove",
    "sparrow", "robin", "crow", "raven", "owl", "hawk", "eagle", "falcon", "swan", "goose",
    "heron", "crane", "stork", "pelican", "seagull", "puffin", "penguin", "parrot", "canary", "finch",
    "pigeon", "dove", "woodpecker", "kingfisher", "swallow", "wren", "thrush", "starling", "magpie", "jay",
    "turtle", "tortoise", "lizard", "gecko", "iguana", "chameleon", "snake", "viper", "cobra", "python",
    "salamander", "newt", "toad", "tadpole", "salmon", "trout", "carp", "perch", "pike", "cod",
    "herring", "mackerel", "tuna", "shark", "whale", "dolphin", "seal", "otter", "beaver", "badger",
    "fox", "wolf", "coyote", "deer", "elk", "moose", "stag", "fawn", "goat", "lamb",
    "pig", "boar", "donkey", "mule", "camel", "llama", "alpaca", "giraffe", "zebra", "rhino",
    "hippo", "elephant", "lion", "tiger", "leopard", "cheetah", "panther", "jaguar", "lynx", "bobcat",
    "squirrel", "chipmunk", "hamster", "gerbil", "guinea", "hedgehog", "mole", "shrew", "bat", "raccoon",
    "skunk", "weasel", "ferret", "mink", "marten", "koala", "kangaroo", "wombat", "platypus", "panda",
    "monkey", "ape", "gorilla", "chimp", "lemur", "sloth", "armadillo", "ant", "bee", "wasp",
    "hornet", "beetle", "ladybug", "firefly", "cricket", "locust", "mantis", "dragonfly", "butterfly", "moth",
    "spider", "scorpion", "crab", "lobster", "shrimp", "clam", "oyster", "mussel", "snail", "slug",
    "worm", "starfish", "urchin", "jellyfish", "octopus", "squid", "coral", "sponge", "kelp", "moss",
    "fern", "ivy", "vine", "shrub", "bush", "hedge", "oak", "pine", "birch", "maple",
    "willow", "cedar", "spruce", "fir", "ash", "elm", "beech", "alder", "poplar", "cypress",
    "rose", "tulip", "daisy", "lily", "iris", "orchid", "violet", "poppy", "marigold", "sunflower",
    "daffodil", "crocus", "clover", "thistle", "dandelion", "lavender", "jasmine", "lotus", "peony", "camellia",
    "meadow", "valley", "hill", "ridge", "peak", "cliff", "canyon", "gorge", "cave", "cavern",
    "river", "stream", "creek", "brook", "pond", "lake", "marsh", "swamp", "lagoon", "bay",
    "cove", "harbor", "beach", "shore", "coast", "island", "reef", "dune", "desert", "oasis",
    "forest", "woodland", "grove", "glade", "orchard", "vineyard", "pasture", "prairie", "tundra", "glacier",
    "anvil", "bellows", "furnace", "kiln", "lathe", "loom", "spindle", "shuttle", "bobbin", "thimble",
    "needle", "awl", "file", "rasp", "plane", "vise", "caliper", "micrometer", "protractor", "set-square",
    "abacus", "pendulum", "gyroscope", "barometer", "thermometer", "telescope", "microscope", "periscope", "sundial", "hourglass",
];

const ABSTRACT_NOUNS_STAGE2: &[&str] = &[
    "name", "word", "sound", "voice", "story", "song", "game", "play", "turn", "step",
    "time", "day", "night", "morning", "evening", "dusk", "dawn", "hour", "minute", "second",
    "place", "spot", "side", "edge", "corner", "center", "middle", "top", "bottom", "front",
    "back", "inside", "outside", "start", "end", "way", "path", "route", "line", "row",
    "column", "pair", "group", "set", "pile", "stack", "heap", "bunch", "list", "order",
    "rule", "plan", "goal", "wish", "need", "help", "work", "job", "task", "test",
    "try", "chance", "choice", "pick", "match", "kind", "sort", "type", "size", "shape",
    "color", "weight", "height", "width", "depth", "length", "speed", "force", "push", "pull",
    "move", "jump", "fall", "drop", "lift", "hold", "grip", "touch", "look", "view",
    "sight", "smell", "taste", "feel", "rest", "sleep", "nap", "dream", "wake", "energy",
];

const ABSTRACT_NOUNS_STAGE3: &[&str] = &[
    "idea", "thought", "mind", "memory", "recall", "habit", "craving", "veto", "mirror", "self",
    "reason", "cause", "effect", "result", "outcome", "consequence", "purpose", "intent", "motive", "drive",
    "curiosity", "coherence", "mastery", "fatigue", "pressure", "balance", "setpoint", "deviation", "relief", "signal",
    "pattern", "regularity", "law", "principle", "invariant", "constraint", "boundary", "limit", "threshold", "margin",
    "concept", "category", "property", "attribute", "feature", "relation", "structure", "hierarchy", "taxonomy", "schema",
    "hypothesis", "theory", "model", "prediction", "expectation", "surprise", "error", "mistake", "fault", "flaw",
    "correction", "repair", "fix", "patch", "solution", "answer", "question", "query", "request", "refusal",
    "clarification", "explanation", "description", "definition", "example", "counterexample", "evidence", "proof", "argument", "debate",
    "truth", "falsehood", "fact", "belief", "knowledge", "ignorance", "doubt", "certainty", "confidence", "calibration",
    "uncertainty", "probability", "likelihood", "chance", "risk", "safety", "danger", "harm", "benefit", "cost",
    "value", "worth", "merit", "proxy", "target", "metric", "measure", "score", "rate", "ratio",
    "fraction", "percent", "average", "mean", "median", "spread", "variance", "range", "total", "sum",
    "difference", "product", "quotient", "remainder", "factor", "multiple", "sequence", "series", "cycle", "period",
    "phase", "stage", "regime", "transition", "progress", "plateau", "regression", "retention", "forgetting", "replay",
    "consolidation", "distillation", "pruning", "reflection", "commitment", "intention", "policy", "strategy", "method", "skill",
    "competence", "fluency", "accuracy", "precision", "coverage", "generality", "novelty", "familiarity", "context", "episode",
    "history", "lineage", "provenance", "audit", "verdict", "check", "gate", "canary", "probe", "benchmark",
];

const TECHNICAL_NOUNS_STAGE4: &[&str] = &[
    "rust", "crate", "module", "package", "workspace", "cargo", "compiler", "rustc", "wasm", "bytecode",
    "binary", "library", "manifest", "dependency", "feature", "target", "profile", "sandbox", "cradle", "fuel",
    "epoch", "import", "export", "host", "guest", "runtime", "interpreter", "engine", "kernel", "thread",
    "process", "channel", "mutex", "lock", "guard", "atomic", "barrier", "future", "stream", "buffer",
    "slice", "vector", "array", "tuple", "struct", "enum", "union", "trait", "impl", "generic",
    "lifetime", "borrow", "reference", "pointer", "ownership", "move", "copy", "clone", "drop", "scope",
    "option", "result", "error", "panic", "unwrap", "match", "arm", "guard", "variant", "field",
    "method", "function", "closure", "lambda", "parameter", "argument", "return", "signature", "body", "expression",
    "statement", "binding", "variable", "constant", "static", "literal", "macro", "attribute", "annotation", "comment",
    "token", "lexer", "parser", "grammar", "syntax", "semantics", "ast", "ir", "cfg", "ssa",
    "type", "integer", "float", "boolean", "char", "string", "byte", "bit", "word", "index",
    "offset", "stride", "capacity", "length", "alignment", "padding", "layout", "stack", "heap", "arena",
    "slab", "pool", "cache", "table", "hashmap", "btreemap", "hashset", "btreeset", "queue", "deque",
    "graph", "tree", "node", "edge", "vertex", "root", "leaf", "branch", "subtree", "depth",
    "breadth", "height", "degree", "path", "cycle", "dag", "trie", "bloom", "radix", "simplex",
    "matrix", "tensor", "scalar", "vector", "norm", "dot", "cosine", "softmax", "logit", "entropy",
    "gradient", "loss", "weight", "bias", "layer", "head", "attention", "query", "key", "value",
    "embedding", "latent", "encoder", "decoder", "prelude", "coda", "adapter", "lora", "checkpoint", "delta",
    "hash", "digest", "checksum", "signature", "cipher", "nonce", "seed", "rng", "sample", "batch",
    "sorter", "counter", "filter", "mapper", "folder", "reducer", "iterator", "zipper", "collector", "predicate",
    "invariant", "precondition", "postcondition", "assertion", "property", "fuzz", "shrink", "seed", "oracle", "diagnostic",
    "warning", "lint", "clippy", "doc", "doctest", "benchmark", "profiler", "trace", "log", "metric",
];

const COLOR_ADJS: &[&str] = &[
    "red", "blue", "green", "yellow", "orange", "purple", "white", "black", "brown", "gray",
    "pink", "silver", "gold", "teal", "crimson", "scarlet", "maroon", "ruby", "coral", "salmon",
    "peach", "amber", "ochre", "ivory", "cream", "beige", "tan", "khaki", "olive", "lime",
    "emerald", "jade", "mint", "cyan", "turquoise", "azure", "cobalt", "navy", "indigo", "violet",
    "lavender", "plum", "magenta", "rose", "burgundy", "bronze", "copper", "rusty", "slate", "charcoal",
    "ash", "pearl", "ebony", "mahogany", "chestnut", "tawny", "mustard", "saffron", "chartreuse", "cerulean",
];

const SHAPE_ADJS: &[&str] = &[
    "round", "square", "flat", "cubic", "spherical", "conical", "cylindrical", "prismatic", "pyramidal", "circular",
    "oval", "elliptical", "triangular", "rectangular", "hexagonal", "octagonal", "pentagonal", "polygonal", "ringed", "spiral",
    "curved", "bent", "arched", "angled", "pointed", "tapered", "blunt", "sharp", "jagged", "serrated",
    "straight", "crooked", "twisted", "coiled", "wavy", "zigzag", "hollow", "solid", "tubular", "wedge-shaped",
];

const SIZE_ADJS: &[&str] = &[
    "tiny", "small", "little", "medium", "large", "big", "huge", "giant", "massive", "vast",
    "immense", "compact", "petite", "miniature", "bulky", "tall", "short", "high", "low", "long",
    "brief", "wide", "broad", "narrow", "thin", "slim", "slender", "thick", "stout", "plump",
    "deep", "shallow", "steep", "level", "close", "near", "far", "distant", "inner", "outer",
    "upper", "lower", "central", "side", "front", "rear", "full", "empty", "half", "whole",
    "entire", "partial", "spare", "extra", "single", "double", "triple", "dual", "even", "odd",
];

const MATERIAL_ADJS: &[&str] = &[
    "wooden", "metal", "metallic", "iron", "steel", "brass", "copper", "tin", "aluminum", "bronze",
    "plastic", "rubber", "glass", "crystal", "ceramic", "clay", "porcelain", "stone", "marble", "granite",
    "slate", "brick", "concrete", "plaster", "paper", "cardboard", "cloth", "fabric", "cotton", "wool",
    "woolen", "silk", "silky", "linen", "velvet", "velvety", "leather", "suede", "canvas", "denim",
    "felt", "foam", "cork", "bamboo", "wicker", "straw", "wax", "waxy", "icy", "sandy",
    "chalky", "muddy", "dusty", "oily", "greasy", "smooth", "rough", "coarse", "bumpy", "gritty",
    "glossy", "shiny", "matte", "dull", "polished", "brushed", "frosted", "clear", "transparent", "translucent",
    "opaque", "cloudy", "fuzzy", "furry", "fluffy", "hairy", "prickly", "spiky", "sticky", "slippery",
    "hard", "soft", "firm", "stiff", "rigid", "flexible", "bendy", "elastic", "stretchy", "bouncy",
    "brittle", "fragile", "delicate", "sturdy", "tough", "durable", "dense", "heavy", "light", "buoyant",
];

const STATE_ADJS: &[&str] = &[
    "open", "closed", "shut", "locked", "unlocked", "sealed", "unsealed", "covered", "uncovered", "hidden",
    "visible", "missing", "present", "absent", "gone", "lost", "found", "broken", "cracked", "chipped",
    "bent", "dented", "torn", "ripped", "fixed", "mended", "repaired", "intact", "clean", "dirty",
    "messy", "neat", "tidy", "sorted", "unsorted", "ordered", "unordered", "mixed", "grouped", "stacked",
    "piled", "aligned", "scattered", "tangled", "folded", "unfolded", "wrapped", "unwrapped", "tied", "untied",
    "wet", "dry", "damp", "moist", "soaked", "warm", "hot", "boiling", "cool", "cold",
    "chilly", "freezing", "tepid", "fresh", "stale", "ripe", "unripe", "sweet", "sour", "salty",
    "bitter", "spicy", "bland", "loud", "quiet", "silent", "noisy", "bright", "dim", "dark",
    "pale", "vivid", "faded", "striped", "spotted", "dotted", "checkered", "plain", "patterned", "labeled",
    "new", "old", "ancient", "modern", "young", "early", "late", "quick", "fast", "slow",
    "rapid", "swift", "steady", "sudden", "gradual", "ready", "busy", "idle", "active", "passive",
    "awake", "asleep", "tired", "rested", "alert", "calm", "eager", "curious", "careful", "cautious",
    "gentle", "bold", "shy", "polite", "kind", "helpful", "fair", "honest", "truthful", "sincere",
    "true", "false", "real", "fake", "valid", "invalid", "sound", "unsound", "safe", "unsafe",
    "risky", "harmful", "harmless", "useful", "useless", "helpful", "simple", "easy", "hard", "tricky",
    "complex", "clear", "vague", "exact", "precise", "rough", "equal", "unequal", "same", "different",
    "similar", "distinct", "unique", "rare", "common", "usual", "familiar", "strange", "novel", "unseen",
    "known", "unknown", "certain", "unsure", "doubtful", "possible", "impossible", "likely", "unlikely", "correct",
    "wrong", "right", "proper", "better", "worse", "best", "worst", "main", "primary", "secondary",
    "initial", "final", "first", "last", "next", "previous", "prior", "current", "mutable", "immutable",
    "pure", "deterministic", "seeded", "verified", "unverified", "signed", "unsigned", "frozen", "canonical", "stable",
];

const VERBS_STAGE0: &[&str] = &[
    "see", "look", "go", "come", "get", "take", "give", "put", "push", "pull",
    "open", "close", "eat", "drink", "sit", "stand", "walk", "run", "jump", "play",
    "say", "tell", "ask", "hear", "feel", "hold", "drop", "want", "need", "like",
    "stop", "wait", "help", "find", "hide", "show", "point", "clap", "wave", "sleep",
];

const VERBS_STAGE1: &[&str] = &[
    "grab", "grasp", "carry", "lift", "raise", "lower", "place", "set", "lay", "stack",
    "pile", "roll", "slide", "toss", "throw", "catch", "bounce", "kick", "tap", "knock",
    "poke", "press", "squeeze", "pinch", "turn", "spin", "flip", "tilt", "shake", "nod",
    "reach", "stretch", "climb", "crawl", "hop", "skip", "step", "enter", "exit", "leave",
    "stay", "arrive", "return", "follow", "lead", "chase", "watch", "gaze", "glance", "peek",
    "touch", "pat", "rub", "wipe", "wash", "dry", "clean", "sweep", "pour", "fill",
    "empty", "scoop", "stir", "mix", "cut", "tear", "fold", "wrap", "tie", "untie",
    "build", "make", "break", "fix", "mend", "draw", "paint", "write", "read", "count",
    "match", "pair", "sort", "group", "share", "keep", "save", "bring", "fetch", "send",
];

const VERBS_STAGE2: &[&str] = &[
    "arrange", "align", "gather", "collect", "scatter", "spread", "order", "rank", "swap", "trade",
    "switch", "rotate", "shift", "drag", "tug", "shove", "nudge", "bump", "clip", "clamp",
    "fasten", "unfasten", "attach", "detach", "connect", "disconnect", "link", "unlink", "join", "split",
    "divide", "merge", "combine", "blend", "separate", "trim", "carve", "shape", "mold", "assemble",
    "dismantle", "repair", "patch", "polish", "scrub", "rinse", "soak", "heat", "cool", "chill",
    "freeze", "melt", "boil", "bake", "roast", "fry", "chop", "slice", "dice", "peel",
    "grate", "grind", "sift", "strain", "measure", "weigh", "compare", "check", "test", "try",
    "attempt", "start", "begin", "continue", "pause", "halt", "finish", "complete", "end", "lock",
    "unlock", "seal", "unseal", "cover", "uncover", "pack", "unpack", "load", "unload", "store",
    "reveal", "display", "present", "offer", "hand", "pass", "lend", "borrow", "receive", "accept",
    "refuse", "reject", "agree", "disagree", "reply", "answer", "explain", "describe", "name", "label",
    "call", "shout", "whisper", "mutter", "repeat", "echo", "sing", "hum", "whistle", "laugh",
    "smile", "frown", "cry", "sigh", "yawn", "rest", "nap", "wake", "dream", "think",
    "know", "learn", "study", "practice", "remember", "recall", "forget", "guess", "wonder", "hope",
    "wish", "prefer", "choose", "pick", "select", "decide", "plan", "search", "seek", "discover",
];

const VERBS_STAGE3: &[&str] = &[
    "inspect", "examine", "observe", "notice", "spot", "detect", "recognize", "identify", "distinguish", "classify",
    "categorize", "define", "clarify", "confirm", "verify", "validate", "prove", "disprove", "falsify", "refute",
    "challenge", "question", "inquire", "request", "command", "instruct", "guide", "teach", "coach", "mentor",
    "advise", "suggest", "recommend", "warn", "caution", "remind", "promise", "commit", "pledge", "intend",
    "assume", "suppose", "presume", "infer", "deduce", "conclude", "reason", "ponder", "reflect", "deliberate",
    "evaluate", "assess", "judge", "estimate", "predict", "forecast", "anticipate", "expect", "doubt", "suspect",
    "believe", "trust", "understand", "comprehend", "grasp", "master", "imagine", "envision", "invent", "design",
    "create", "construct", "compose", "formulate", "propose", "draft", "revise", "edit", "refine", "improve",
    "solve", "resolve", "succeed", "fail", "struggle", "persist", "persevere", "yield", "resist", "refrain",
    "abstain", "veto", "override", "cancel", "abort", "revert", "restore", "recover", "preserve", "protect",
    "guard", "defend", "block", "prevent", "avoid", "escape", "evade", "bypass", "exploit", "manipulate",
    "satisfy", "relieve", "trigger", "activate", "deactivate", "enable", "disable", "allow", "permit", "forbid",
    "restrict", "constrain", "enforce", "obey", "violate", "exceed", "reach", "approach", "depart", "wander",
    "explore", "investigate", "probe", "audit", "monitor", "track", "record", "log", "archive", "index",
    "retrieve", "query", "lookup", "update", "replace", "supersede", "prune", "distill", "consolidate", "replay",
    "generalize", "specialize", "abstract", "compress", "expand", "summarize", "paraphrase", "translate", "interpret", "verbalize",
];

const TECHNICAL_VERBS_STAGE4: &[&str] = &[
    "compile", "build", "link", "execute", "run", "step", "trace", "debug", "profile", "benchmark",
    "parse", "lex", "tokenize", "encode", "decode", "serialize", "deserialize", "hash", "sign", "encrypt",
    "allocate", "deallocate", "free", "clone", "copy", "mutate", "dereference", "cast", "coerce", "convert",
    "iterate", "map", "filter", "fold", "reduce", "zip", "chain", "flatten", "collect", "partition",
    "slice", "index", "append", "push", "pop", "insert", "remove", "retain", "drain", "clear",
    "sort", "reverse", "rotate", "dedup", "merge", "search", "bisect", "traverse", "visit", "backtrack",
    "recurse", "memoize", "cache", "flush", "sync", "spawn", "join", "yield", "await", "poll",
    "assert", "panic", "unwrap", "expect", "handle", "propagate", "catch", "recover", "rollback", "commit",
    "refactor", "optimize", "inline", "unroll", "vectorize", "quantize", "normalize", "clamp", "project", "cluster",
    "sample", "seed", "shuffle", "perturb", "simulate", "rollout", "score", "rank", "calibrate", "invalidate",
];

const ADVERBS: &[&str] = &[
    "here", "there", "everywhere", "nowhere", "somewhere", "anywhere", "nearby", "away", "apart", "together",
    "alone", "forward", "backward", "sideways", "upward", "downward", "inward", "outward", "upstairs", "downstairs",
    "gently", "softly", "slowly", "quickly", "swiftly", "rapidly", "carefully", "cautiously", "roughly", "firmly",
    "lightly", "quietly", "loudly", "clearly", "plainly", "neatly", "tidily", "smoothly", "evenly", "steadily",
    "sharply", "suddenly", "gradually", "quietly", "silently", "eagerly", "calmly", "politely", "honestly", "safely",
    "exactly", "precisely", "nearly", "almost", "barely", "hardly", "scarcely", "fully", "completely", "entirely",
    "partly", "partially", "mostly", "mainly", "solely", "only", "merely", "simply", "just", "really",
    "truly", "actually", "certainly", "surely", "definitely", "probably", "possibly", "perhaps", "maybe", "apparently",
    "obviously", "clearly", "indeed", "too", "also", "very", "quite", "rather", "somewhat", "fairly",
    "now", "then", "soon", "later", "earlier", "beforehand", "afterward", "already", "still", "yet",
    "always", "never", "sometimes", "often", "frequently", "seldom", "rarely", "usually", "occasionally", "repeatedly",
    "once", "twice", "thrice", "again", "anew", "first", "second", "third", "next", "finally",
    "lastly", "meanwhile", "therefore", "thus", "hence", "however", "instead", "otherwise", "anyway", "besides",
    "furthermore", "moreover", "nevertheless", "consequently", "explicitly", "implicitly", "deterministically", "recursively", "immutably", "mutably",
];

const PREPOSITIONS: &[&str] = &[
    "in", "on", "at", "to", "from", "by", "with", "without", "for", "of",
    "about", "into", "onto", "upon", "out", "off", "over", "under", "beneath", "below",
    "above", "beside", "near", "behind", "between", "among", "inside", "outside", "through", "across",
    "along", "around", "past", "against", "toward", "towards", "before", "after", "during", "until",
    "since", "within", "beyond", "throughout", "via", "per", "except", "unlike", "despite", "concerning",
];

const FUNCTION_WORDS: &[&str] = &[
    "the", "a", "an", "this", "that", "these", "those", "my", "your", "his",
    "her", "its", "our", "their", "some", "any", "every", "each", "all", "no",
    "none", "both", "either", "neither", "few", "several", "many", "much", "most", "more",
    "less", "fewer", "enough", "another", "such", "other", "own", "same", "whole", "half",
    "i", "me", "you", "he", "him", "she", "it", "we", "us", "they",
    "them", "myself", "yourself", "himself", "herself", "itself", "ourselves", "themselves", "someone", "anyone",
    "everyone", "nobody", "something", "anything", "everything", "nothing", "who", "whom", "whose", "which",
    "what", "where", "when", "why", "how", "whether", "if", "unless", "although", "though",
    "because", "while", "whereas", "whenever", "wherever", "and", "or", "nor", "but", "so",
    "than", "as", "is", "am", "are", "was", "were", "be", "been", "being",
    "has", "have", "had", "do", "does", "did", "can", "could", "will", "would",
    "shall", "should", "may", "might", "must", "not", "cannot",
];

const PRAGMATIC_MARKERS: &[&str] = &[
    "yes", "no", "nope", "yeah", "please", "thanks", "thank", "sorry", "pardon", "excuse",
    "hello", "hi", "hey", "bye", "goodbye", "okay", "alright", "fine", "well", "oh",
    "aha", "hmm", "oops", "whoa", "look", "listen", "wait", "careful", "good", "great",
    "bravo", "nice", "right", "wrong", "sure", "maybe", "perhaps", "welcome", "agreed", "understood",
];

const NUMBER_WORDS: &[&str] = &[
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand",
    "million", "dozen", "pair", "couple", "trio", "quartet", "quarter", "third", "fourth", "fifth",
];

const COMPOUND_NOUNS: &[&str] = &[
    "wooden block", "building block", "cardboard box", "storage box", "sorting box", "counting box", "filter box", "mapper box", "storage crate", "toy bin",
    "measuring cup", "mixing bowl", "cutting board", "baking tray", "tea kettle", "coffee mug", "water bottle", "lunch box", "pencil case", "book shelf",
    "work bench", "side table", "coffee table", "dining table", "step stool", "rocking chair", "picture frame", "flower pot", "watering can", "garden hose",
    "toy train", "toy car", "puzzle piece", "game board", "chess piece", "music box", "hand bell", "wind chime", "jump rope", "rubber ball",
    "glass marble", "clay pot", "metal key", "brass lock", "iron hinge", "steel nail", "copper wire", "paper clip", "rubber band", "glue stick",
    "tape measure", "paint brush", "sketch pad", "story book", "picture book", "field guide", "note card", "name tag", "price tag", "bar code",
    "floor mat", "door knob", "light switch", "wall clock", "alarm clock", "sand timer", "sun dial", "hand lens", "pocket knife", "screw driver",
    "claw hammer", "pipe wrench", "hand saw", "tape dispenser", "staple remover", "binder clip", "index card", "sticky note", "chalk board", "white board",
    "play mat", "bean bag", "throw pillow", "table cloth", "dish towel", "oven mitt", "ice tray", "bread basket", "fruit bowl", "spice rack",
    "hat rack", "coat hook", "shoe rack", "laundry basket", "trash bin", "recycle bin", "tool box", "first aid", "flash light", "night light",
    "sorting machine", "counting machine", "filter machine", "mapping machine", "input tray", "output tray", "control panel", "status light", "reset button", "power switch",
    "living room", "dining room", "play area", "reading nook", "work table", "storage room", "supply closet", "front door", "back door", "side gate",
    "binary search", "linear search", "merge sort", "quick sort", "heap sort", "insertion sort", "bubble sort", "hash map", "hash table", "hash set",
    "linked list", "doubly linked", "binary tree", "search tree", "prefix tree", "call stack", "stack frame", "heap memory", "ring buffer", "bit mask",
    "type check", "type system", "type inference", "borrow checker", "lifetime bound", "trait bound", "trait object", "associated type", "match arm", "pattern match",
    "option type", "result type", "error message", "compiler error", "syntax error", "type mismatch", "index bounds", "null pointer", "data race", "dead lock",
    "unit test", "property test", "smoke test", "escape test", "retention probe", "base case", "edge case", "corner case", "loop invariant", "class invariant",
    "pure function", "higher order", "tail recursion", "return value", "return type", "function call", "method call", "struct field", "enum variant", "code block",
    "source code", "machine code", "byte code", "wasm module", "host import", "fuel limit", "memory safety", "zero cost", "fast path", "hot path",
    "time complexity", "space complexity", "growth rate", "upper bound", "lower bound", "worst case", "average case", "best case", "big oh", "amortized cost",
    "episodic store", "semantic store", "procedural store", "working memory", "concept organ", "verified skill", "dusk cycle", "priority replay", "generative replay", "mirror model",
    "drive state", "homeostatic drive", "sleep pressure", "choice capacity", "proxy value", "canonical value", "reward farming", "identity prior", "conflict monitor", "kill switch",
    "implementation intention", "world model", "scene graph", "logical form", "construction grammar", "structural split", "fast mapping", "mutual exclusivity", "shape bias", "self duel",
];

const PHRASAL_VERBS: &[&str] = &[
    "pick up", "put down", "put back", "put away", "put in", "put on", "take out", "take off", "take back", "take away",
    "give back", "give away", "hand over", "pass along", "set down", "set up", "lay down", "stand up", "sit down", "lie down",
    "walk in", "walk out", "go in", "go out", "go back", "come in", "come out", "come back", "move on", "move back",
    "push back", "push over", "pull out", "pull back", "pull up", "lift up", "hold up", "hold on", "let go", "drop off",
    "open up", "close up", "shut down", "lock up", "fill up", "empty out", "pour out", "clean up", "tidy up", "wipe off",
    "look at", "look for", "look up", "look into", "look out", "point at", "point to", "listen to", "talk to", "speak up",
    "turn on", "turn off", "turn around", "turn over", "flip over", "roll over", "line up", "stack up", "pile up", "sort out",
    "match up", "pair up", "split up", "break down", "break apart", "cut up", "fold up", "wrap up", "tie up", "pack up",
    "unpack from", "carry over", "bring back", "bring out", "find out", "figure out", "work out", "check out", "check in", "try out",
    "test out", "run through", "step through", "scale up", "scale down", "slow down", "speed up", "calm down", "warm up", "cool down",
    "write down", "read aloud", "read back", "call out", "cry out", "speak out", "reach out", "watch out", "back up", "roll back",
    "narrow down", "rule out", "carry out", "follow up", "keep up", "catch up", "give up", "hold back", "think through", "think over",
];
