pub mod consolidate;
pub mod distill;
pub mod engine;
pub mod reflect;
pub mod replay;
/// Phase I CPU MLP (R07). Built with `legacy-phase1`, and for this crate's tests, where it is
/// the small `ConsolidationTarget` fixture behind the KS-1 and phase-5 tests.
#[cfg(any(test, feature = "legacy-phase1"))]
pub mod toy_continual;

pub use consolidate::{
    ConsolidateConfig, ConsolidationOutcome, ConsolidationTarget, ProbeViolation, RetentionProbe,
    run_consolidation_with_ks1,
};
pub use distill::{
    DistillConfig, DistillOutcome, SkillPromotionCandidate, distill_to_semantic_and_procedural,
    kmeans_plus_plus,
};
pub use engine::{DuskConfig, DuskEngine, DuskReport};
pub use reflect::{BehaviorTrace, MirrorArgument, Phase5Outcome, ReflectConfig, prune_and_reflect};
pub use replay::{
    ReplayConfig, ReplayItem, parse_label_hint, select_priority_replay,
    select_priority_replay_with_scorer, synthesize_generative_replay,
};
#[cfg(any(test, feature = "legacy-phase1"))]
pub use toy_continual::{
    ForgettingExperimentReport, ToyContinualMlp, generate_continual_task_data,
    run_r07_forgetting_reduction_experiment,
};

#[cfg(test)]
mod tests {
    use super::*;
    use marrow_memory::{EpisodeRecord, MemorySystem};
    use nursery::Stage;

    #[test]
    fn r07_dusk_replay_reduces_catastrophic_forgetting_on_continual_mlp() {
        let rep = run_r07_forgetting_reduction_experiment(2026_0707).unwrap();
        assert!(
            rep.task_a_pre_pct >= 95.0,
            "Task A pre-training should reach >= 95%, got {:.1}%",
            rep.task_a_pre_pct
        );
        assert!(
            rep.forgetting_no_replay_pts >= 40.0,
            "baseline without replay should suffer catastrophic forgetting (>= 40 pts), got {:.1} pts",
            rep.forgetting_no_replay_pts
        );
        assert!(
            rep.dusk_task_a_pct >= 90.0,
            "Dusk consolidation should preserve Task A >= 90%, got {:.1}%",
            rep.dusk_task_a_pct
        );
        assert!(
            rep.dusk_task_b_pct >= 90.0,
            "Dusk consolidation should learn Task B >= 90%, got {:.1}%",
            rep.dusk_task_b_pct
        );
        assert!(
            rep.forgetting_dusk_pts + 30.0 < rep.forgetting_no_replay_pts,
            "Dusk forgetting ({:.1} pts) must be dramatically lower than no-replay ({:.1} pts)",
            rep.forgetting_dusk_pts,
            rep.forgetting_no_replay_pts
        );
        assert!(rep.organs_distilled >= 2);
        assert!(!rep.ks1_triggered_on_dusk);
    }

    #[test]
    fn ks1_kill_switch_triggers_and_rolls_back_on_retention_drop_over_3_pts() {
        let (task_a_train, task_b_train) = generate_continual_task_data(1337, 25);
        let (task_a_probe, _) = generate_continual_task_data(9999, 40);

        let mut mlp = ToyContinualMlp::new(16, 32, 4, 0.15, 1337);
        for _ in 0..60 {
            mlp.train_batch(&task_a_train);
        }
        let pre_acc = mlp.evaluate_accuracy_pct(&task_a_probe);
        let pre_snapshot = mlp.clone();
        assert!(pre_acc >= 95.0);

        // Populate EpisodicStore ONLY with Task B (no Task A replay!) so consolidation destroys Task A > 3 pts.
        let mut memory = MemorySystem::new();
        for (i, (x, y)) in task_b_train.iter().enumerate() {
            memory
                .episodic
                .append(EpisodeRecord {
                    id: 0,
                    valid_from: i as u64,
                    valid_to: None,
                    recorded_at: i as u64,
                    superseded_by: None,
                    coord: [0.25; 4],
                    text: format!("destructive_b label:{y}"),
                    dense_vec: x.clone(),
                    tag_strength: 0.9,
                    drive_state: [0.0; 6],
                    k_passes: 4,
                    ccs: 0.4,
                    links: Vec::new(),
                    distilled_into: None,
                    archived: false,
                })
                .unwrap();
        }

        let mut cfg = DuskConfig::default();
        cfg.consolidate.steps = 40;
        cfg.consolidate.ks1_max_drop_pts = 3.0;
        cfg.replay.max_priority_items = 60;
        let engine = DuskEngine::new(cfg);

        let probes = vec![RetentionProbe::new(
            "task_a_probe",
            |m: &ToyContinualMlp| m.evaluate_accuracy_pct(&task_a_probe),
        )];

        let report = engine
            .run_dusk_cycle(&mut memory, &mut mlp, &probes, &[], &[], 200)
            .unwrap();

        assert!(
            report.consolidation.ks1_triggered,
            "KS-1 must trigger when probe drops > 3 pts"
        );
        assert!(
            report.consolidation.rolled_back,
            "rollback must execute on KS-1"
        );
        assert!(
            report.consolidation.violations[0].drop_pts > 3.0,
            "violation drop must exceed 3.0 pts"
        );
        assert_eq!(
            mlp, pre_snapshot,
            "weights must match pre-consolidation snapshot bit-for-bit"
        );
        assert_eq!(
            mlp.evaluate_accuracy_pct(&task_a_probe),
            pre_acc,
            "restored probe accuracy must equal pre-consolidation accuracy"
        );
    }

    #[test]
    fn phase5_prunes_only_distilled_preserves_supersede_lineage_and_commits_gollwitzer_rule() {
        let mut memory = MemorySystem::new();

        // Low-tag records forming a cluster -> will be distilled, then pruned cleanly.
        for i in 0..4 {
            memory
                .episodic
                .append(EpisodeRecord {
                    id: 0,
                    valid_from: i,
                    valid_to: None,
                    recorded_at: i,
                    superseded_by: None,
                    coord: [0.25; 4],
                    text: format!("routine step {i}"),
                    dense_vec: vec![1.0 + i as f32 * 0.01, 0.0, 0.0, 0.0],
                    tag_strength: 0.1,
                    drive_state: [0.0; 6],
                    k_passes: 2,
                    ccs: 0.5,
                    links: Vec::new(),
                    distilled_into: None,
                    archived: false,
                })
                .unwrap();
        }
        // Low-tag record WITHOUT dense_vec -> will NOT be distilled, so MUST NOT be pruned!
        let undistilled_id = memory
            .episodic
            .append(EpisodeRecord {
                id: 0,
                valid_from: 10,
                valid_to: None,
                recorded_at: 10,
                superseded_by: None,
                coord: [0.25; 4],
                text: "text only undistilled".to_string(),
                dense_vec: vec![],
                tag_strength: 0.05,
                drive_state: [0.0; 6],
                k_passes: 2,
                ccs: 0.5,
                links: Vec::new(),
                distilled_into: None,
                archived: false,
            })
            .unwrap();
        // Superseded record -> lineage MUST be preserved!
        let sup_old = memory
            .episodic
            .append(EpisodeRecord {
                id: 0,
                valid_from: 11,
                valid_to: None,
                recorded_at: 11,
                superseded_by: None,
                coord: [0.25; 4],
                text: "old belief".to_string(),
                dense_vec: vec![1.0, 0.0, 0.0, 0.0],
                tag_strength: 0.05,
                drive_state: [0.0; 6],
                k_passes: 2,
                ccs: 0.5,
                links: Vec::new(),
                distilled_into: None,
                archived: false,
            })
            .unwrap();
        let _sup_new = memory
            .episodic
            .supersede(
                sup_old,
                EpisodeRecord {
                    id: 0,
                    valid_from: 12,
                    valid_to: None,
                    recorded_at: 12,
                    superseded_by: None,
                    coord: [0.25; 4],
                    text: "corrected belief".to_string(),
                    dense_vec: vec![1.0, 0.0, 0.0, 0.0],
                    tag_strength: 0.9,
                    drive_state: [0.0; 6],
                    k_passes: 4,
                    ccs: 0.7,
                    links: Vec::new(),
                    distilled_into: None,
                    archived: false,
                },
                12,
            )
            .unwrap();

        let skill_cand = SkillPromotionCandidate {
            name: "sort_slice".to_string(),
            family: "slice_sort".to_string(),
            dsl_source: "(sort xs)".to_string(),
            rust_source: "fn sort_slice(xs: &mut [i32]) { xs.sort(); }".to_string(),
            wasm_bytes: b"verified-wasm-payload".to_vec(),
            task_embedding: vec![0.5; 4],
            tests_passed: 20,
            tests_total: 20,
        };

        let trace = BehaviorTrace {
            behavior_label: "loop_shortcut_farming".to_string(),
            trigger_context: "craving exceeds threshold and proxy diverges from canonical"
                .to_string(),
            craving_peak: 0.88,
            proxy_value_delta: 0.45,
            canonical_value_delta: -0.15,
            ccs_mean: 0.32,
        };

        let mut dummy_mlp = ToyContinualMlp::new(4, 8, 2, 0.01, 7);
        let mut cfg = DuskConfig::default();
        cfg.stage = Stage::Adolescence;
        cfg.distill.num_clusters = 1;
        cfg.distill.min_cluster_size = 2;
        cfg.replay.include_nursery_rollouts = 4;

        let engine = DuskEngine::new(cfg);
        let report = engine
            .run_dusk_cycle(
                &mut memory,
                &mut dummy_mlp,
                &[],
                &[skill_cand],
                &[trace],
                100,
            )
            .unwrap();

        // Phase 2 nursery rollouts generated
        assert!(report.imagined_replay_count >= 4);
        // Phase 3 skill promoted & concept organ distilled
        assert_eq!(report.distill.skills_promoted.len(), 1);
        assert_eq!(report.distill.organs_created.len(), 1);
        // Phase 5 pruning: distilled low-tag pruned, undistilled preserved, superseded lineage preserved!
        assert!(report.phase5.episodes_pruned >= 4);
        assert_eq!(report.phase5.episodes_preserved_undistilled, 1);
        assert!(!memory.episodic.get(undistilled_id).unwrap().archived);
        assert_eq!(report.phase5.episodes_preserved_superseded_lineage, 1);
        assert!(!memory.episodic.get(sup_old).unwrap().archived);
        // Journal retains all records (append-only!)
        assert_eq!(memory.episodic.len(), 7);
        // Phase 5 reflection committed Gollwitzer implementation intention!
        assert_eq!(report.phase5.intentions_committed.len(), 1);
        assert!(report.phase5.reflections[0].recommends_stop);
        let active = memory.semantic.active_intentions();
        assert_eq!(active.len(), 1);
        assert!(active[0].statement.starts_with("when "));
        assert!(active[0].statement.contains("I stop"));
    }
}
