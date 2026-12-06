use crate::consolidate::{
    ConsolidateConfig, ConsolidationOutcome, ConsolidationTarget, RetentionProbe,
    run_consolidation_with_ks1,
};
use crate::distill::{
    DistillConfig, DistillOutcome, SkillPromotionCandidate, distill_to_semantic_and_procedural,
};
use crate::reflect::{BehaviorTrace, Phase5Outcome, ReflectConfig, prune_and_reflect};
use crate::replay::{
    ReplayConfig, ReplayItem, select_priority_replay_with_scorer, synthesize_generative_replay,
};
use anyhow::Result;
use marrow_memory::MemorySystem;
use nursery::Stage;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuskConfig {
    pub seed: u64,
    pub stage: Stage,
    pub replay: ReplayConfig,
    pub distill: DistillConfig,
    pub consolidate: ConsolidateConfig,
    pub reflect: ReflectConfig,
}

impl Default for DuskConfig {
    fn default() -> Self {
        Self {
            seed: 2026_1201,
            stage: Stage::Childhood,
            replay: ReplayConfig::default(),
            distill: DistillConfig::default(),
            consolidate: ConsolidateConfig::default(),
            reflect: ReflectConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuskReport {
    pub now_ts: u64,
    pub priority_replay_count: usize,
    pub imagined_replay_count: usize,
    pub distill: DistillOutcome,
    pub consolidation: ConsolidationOutcome,
    pub phase5: Phase5Outcome,
}

/// Five-phase Dusk sleep & consolidation engine (`spec/architecture.md` §6):
/// 1. Priority replay selection by synaptic `tag_strength` + recency (high-K ripple schedule)
/// 2. Generative replay (world-model imagined variant episode synthesis)
/// 3. Distillation into semantic `ConceptOrgan`s (K-Means++) & procedural `VerifiedSkill` promotion
/// 4. Consolidation gradient steps with KS-1 3-point retention kill-switch & automatic rollback
/// 5. Post-distillation pruning (preserving audit lineage) + Dusk Reflection (Gollwitzer intentions)
#[derive(Debug, Clone)]
pub struct DuskEngine {
    pub config: DuskConfig,
}

impl DuskEngine {
    pub fn new(config: DuskConfig) -> Self {
        Self { config }
    }

    pub fn run_dusk_cycle<T: ConsolidationTarget>(
        &self,
        memory: &mut MemorySystem,
        target: &mut T,
        probes: &[RetentionProbe<'_, T>],
        skill_candidates: &[SkillPromotionCandidate],
        reflection_traces: &[BehaviorTrace],
        now_ts: u64,
    ) -> Result<DuskReport> {
        self.run_dusk_cycle_with_priority_scorer(
            memory,
            target,
            probes,
            skill_candidates,
            reflection_traces,
            now_ts,
            None,
        )
    }

    pub fn run_dusk_cycle_with_priority_scorer<T: ConsolidationTarget>(
        &self,
        memory: &mut MemorySystem,
        target: &mut T,
        probes: &[RetentionProbe<'_, T>],
        skill_candidates: &[SkillPromotionCandidate],
        reflection_traces: &[BehaviorTrace],
        now_ts: u64,
        priority_scorer: Option<&dyn Fn(i32, i32, i32, i32) -> i32>,
    ) -> Result<DuskReport> {
        // Phase 1: Priority replay selection (optionally Pulley-interpreted Loop 4 tool)
        let priority_items = select_priority_replay_with_scorer(
            &memory.episodic,
            now_ts,
            &self.config.replay,
            priority_scorer,
        );

        // Phase 2: Generative replay (imagined variant synthesis)
        let imagined_items = synthesize_generative_replay(
            &priority_items,
            self.config.seed.wrapping_add(now_ts),
            self.config.stage,
            &self.config.replay,
        );

        let mut combined_batch: Vec<ReplayItem> =
            Vec::with_capacity(priority_items.len() + imagined_items.len());
        combined_batch.extend(priority_items.iter().cloned());
        combined_batch.extend(imagined_items.iter().cloned());

        // Phase 3 (guarded): Consolidation gradient steps verified by KS-1 3-point retention switch
        // BEFORE mutating semantic/procedural stores or pruning episodes.
        let consolidation =
            run_consolidation_with_ks1(target, &combined_batch, probes, &self.config.consolidate)?;

        // If KS-1 rolled back the weight update, do not commit semantic distillation or prune episodes.
        let (distill, phase5) = if consolidation.ks1_triggered {
            (Default::default(), Default::default())
        } else {
            let d = distill_to_semantic_and_procedural(
                &mut memory.episodic,
                &mut memory.semantic,
                &mut memory.procedural,
                skill_candidates,
                now_ts,
                self.config.seed.wrapping_add(now_ts),
                &self.config.distill,
            )?;
            let p5 = prune_and_reflect(
                &mut memory.episodic,
                &mut memory.semantic,
                reflection_traces,
                now_ts,
                &self.config.reflect,
            )?;
            (d, p5)
        };

        Ok(DuskReport {
            now_ts,
            priority_replay_count: priority_items.len(),
            imagined_replay_count: imagined_items.len(),
            distill,
            consolidation,
            phase5,
        })
    }
}
