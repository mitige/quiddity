pub mod benchmarks;
pub mod grammar;
pub mod lexicon;
pub mod scene;
pub mod world;

pub use benchmarks::{
    GroundedEpisode, TaskFamily, generate_fast_mapping_episodes, generate_gcogs_episodes,
    generate_gscan_episodes, generate_pragmatics_episodes, generate_read_aloud_episodes,
};
pub use grammar::{
    CONSTRUCTIONS, CompositionalityReport, ConstructionId, ConstructionSpec, ParentGrammar,
    SemanticRole, Split, classify_split, extract_lexical_roles, is_lexical_role_holdout,
};
pub use lexicon::{LexCategory, LexEntry, Lexicon};
pub use scene::{
    AgentSnapshot, CanonicalLf, EntityDesc, EntitySnapshot, JepaTransition, MachineSnapshot, Mood,
    Quantifier, RelClause, RelationEdge, SceneGraph, SpatialRel, SymbolicEvent, encode_scene_obs,
    sample_jepa_transitions,
};
pub use world::{
    Action, Agent, AgentGoal, AgentId, AgentRole, Category, Color, Entity, EntityId, MachineId,
    MachineOp, MachineOutput, Material, ProgramMachine, Room, RoomId, RoomKind, Shape, Size, Stage,
    StepOutcome, WorldConfig, WorldState,
};

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn lexicon_exceeds_2000_genuine_english_words() {
        let lex = Lexicon::standard();
        assert!(
            lex.len() >= 2_000,
            "expected >= 2000 distinct lexical items, got {}",
            lex.len()
        );
        for entry in lex.all_entries() {
            assert!(
                !entry.lemma.starts_with("word_"),
                "synthetic placeholder found: {}",
                entry.lemma
            );
            assert!(
                !entry.lemma.chars().any(|c| c.is_ascii_digit()),
                "numeric garbage found in lexicon entry: {}",
                entry.lemma
            );
            assert!(
                entry
                    .lemma
                    .chars()
                    .all(|c| c.is_ascii_alphabetic() || c == ' ' || c == '-'),
                "unexpected characters in lexicon entry: {}",
                entry.lemma
            );
        }
    }

    #[test]
    fn constructions_count_within_60_to_120_and_at_least_80() {
        let grammar = ParentGrammar::new();
        let n = grammar.construction_count();
        assert!(
            (60..=120).contains(&n),
            "constructions count {n} outside 60..=120"
        );
        assert!(n >= 80, "constructions count {n} < 80");
        let holdouts = grammar.structural_holdout_constructions().len();
        let frac = holdouts as f64 / n as f64;
        assert!(
            (0.18..=0.25).contains(&frac),
            "structural holdout fraction {frac:.3} ({holdouts}/{n}) should be ~20%"
        );
    }

    #[test]
    fn parent_compositionality_gate_exceeds_95_percent_on_gen_and_structural() {
        let grammar = ParentGrammar::new();
        let report = grammar.verify_parent_compositionality(2026_1201, 6);
        assert!(
            report.failures.is_empty(),
            "unexpected round-trip failures: {:?}",
            report.failures
        );
        assert!(
            report.accuracy >= 0.95,
            "overall compositionality {:.3} < 0.95",
            report.accuracy
        );
        assert!(
            report.gen_accuracy >= 0.95,
            "Gen split compositionality {:.3} < 0.95 (R05 gate!)",
            report.gen_accuracy
        );
        assert!(
            report.structural_accuracy >= 0.95,
            "Structural split compositionality {:.3} < 0.95",
            report.structural_accuracy
        );
        assert!(
            *report.per_split_total.get(&Split::Gen).unwrap_or(&0) >= 30,
            "expected substantial Gen split coverage"
        );
        assert!(
            *report.per_split_total.get(&Split::Structural).unwrap_or(&0) >= 100,
            "expected substantial Structural split coverage"
        );
    }

    #[test]
    fn voice_and_dative_alternations_share_canonical_lf() {
        let grammar = ParentGrammar::new();
        let active = grammar
            .parse("the parent pushed the small red wooden cube")
            .expect("parse active");
        let passive = grammar
            .parse("the small red wooden cube was pushed by the parent")
            .expect("parse passive");
        assert_eq!(
            active, passive,
            "active and passive must yield identical CanonicalLf"
        );

        let prep_dative = grammar
            .parse("the parent gave the green ball to the other")
            .expect("parse prep dative");
        let double_obj = grammar
            .parse("the parent gave the other the green ball")
            .expect("parse double-object dative");
        assert_eq!(
            prep_dative, double_obj,
            "prepositional and double-object dative must yield identical CanonicalLf"
        );
    }

    #[test]
    fn structural_and_lexical_splits_are_strictly_disjoint_from_train_iid() {
        let grammar = ParentGrammar::new();
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(42);
        let mut seen_splits = std::collections::BTreeSet::new();

        for spec in &grammar.constructions {
            for _ in 0..8 {
                let (lf, split) = grammar.sample_frame_for_construction(spec.id, &mut rng);
                seen_splits.insert(split);
                if split == Split::TrainIid {
                    assert!(
                        !spec.structural_holdout,
                        "TrainIid leaked structural holdout construction {}",
                        spec.name
                    );
                    for (lemma, role) in extract_lexical_roles(&lf) {
                        assert!(
                            !is_lexical_role_holdout(&lemma, role),
                            "TrainIid leaked held-out lexical-role ({lemma}, {role:?})"
                        );
                    }
                }
            }
        }
        assert!(seen_splits.contains(&Split::TrainIid));
        assert!(seen_splits.contains(&Split::Gen));
        assert!(seen_splits.contains(&Split::Structural));
    }

    #[test]
    fn determinism_same_seed_yields_bit_exact_episodes_and_jepa_transitions() {
        let a = generate_gcogs_episodes(777, Stage::SchoolAge, 12);
        let b = generate_gcogs_episodes(777, Stage::SchoolAge, 12);
        assert_eq!(a, b);

        let j1 = sample_jepa_transitions(999, Stage::SchoolAge, 20);
        let j2 = sample_jepa_transitions(999, Stage::SchoolAge, 20);
        assert_eq!(j1.len(), 20);
        assert_eq!(j1.len(), j2.len());
        for (x, y) in j1.iter().zip(j2.iter()) {
            assert_eq!(x.obs_t.len(), 256);
            assert_eq!(x.obs_t1.len(), 256);
            assert_eq!(x.obs_t, y.obs_t);
            assert_eq!(x.obs_t1, y.obs_t1);
            assert_eq!(x.action_id, y.action_id);
            assert!(x.obs_t.iter().all(|v| v.is_finite()));
            assert!(x.obs_t1.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn all_five_benchmark_generators_produce_valid_grounded_episodes() {
        let gcogs = generate_gcogs_episodes(11, Stage::SchoolAge, 12);
        let gscan = generate_gscan_episodes(12, Stage::SchoolAge, 12);
        let fast = generate_fast_mapping_episodes(13, Stage::Childhood, 8);
        let prag = generate_pragmatics_episodes(14, Stage::SchoolAge, 8);
        let read = generate_read_aloud_episodes(15, Stage::Adolescence, 8);

        assert_eq!(gcogs.len(), 12);
        assert_eq!(gscan.len(), 12);
        assert_eq!(fast.len(), 8);
        assert_eq!(prag.len(), 8);
        assert_eq!(read.len(), 8);

        // Verify G-SCAN includes Prod split (3-step carry chain)
        assert!(gscan.iter().any(|e| e.split == Split::Prod));
        // Verify Pragmatics exercises Refuse and Ask actions
        assert!(
            prag.iter()
                .any(|e| matches!(e.target_actions.first(), Some(Action::Refuse { .. })))
        );
        assert!(
            prag.iter()
                .any(|e| matches!(e.target_actions.first(), Some(Action::Ask { .. })))
        );
        // Verify ReadAloud includes both story and technical Rust sessions
        assert!(read.iter().any(|e| e.task_family == TaskFamily::ReadAloud));
        assert!(
            read.iter()
                .any(|e| e.task_family == TaskFamily::TechnicalReadAloud)
        );
    }

    #[test]
    fn program_machines_execute_deterministically_inside_world() {
        let mut world = WorldState::new(101, Stage::SchoolAge);
        let ids: Vec<EntityId> = world.entities.keys().copied().take(4).collect();
        let outcome = world.apply_action(
            1,
            Action::RunMachine {
                machine_id: 0,
                input_ids: ids.clone(),
            },
        );
        assert!(
            outcome.ok,
            "sorter machine should succeed: {}",
            outcome.message
        );
        let out = world.machines[&0]
            .last_output
            .as_ref()
            .expect("machine output recorded");
        assert_eq!(out.ordered_ids.len(), ids.len());
        // Verify output is sorted by ascending size rank.
        for pair in out.ordered_ids.windows(2) {
            assert!(world.entities[&pair[0]].size.rank() <= world.entities[&pair[1]].size.rank());
        }
    }
}
