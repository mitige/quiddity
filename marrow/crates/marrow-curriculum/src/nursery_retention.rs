//! Grounded `nursery` retention dialogues for `DuskEngine` KS-1 continuity.

use nursery::{
    Action, Stage as NurseryStage, generate_gcogs_episodes, generate_pragmatics_episodes,
};

use crate::DialogueExample;
use crate::builders::single_turn_example;

/// Converts grounded `nursery` G-COGS and Pragmatics episodes into clean `DialogueExample`s
/// so GPU `DuskEngine` maintains Stage 1–4 compositional & pragmatic continuity within
/// `KS-1 <= 3.0 pt`.
pub fn generate_nursery_retention_dialogues(seed: u64, count: usize) -> Vec<DialogueExample> {
    if count == 0 {
        return Vec::new();
    }
    let n_gcogs = count / 2;
    let n_prag = count - n_gcogs;
    let gcogs = generate_gcogs_episodes(seed ^ 0x4E55_5253_0001, NurseryStage::SchoolAge, n_gcogs);
    let prags =
        generate_pragmatics_episodes(seed ^ 0x4E55_5253_0002, NurseryStage::SchoolAge, n_prag);

    let mut out = Vec::with_capacity(count);

    for (i, ep) in gcogs.into_iter().enumerate() {
        let prompt = format!(
            "Grounded scene: {}\nParent says: \"{}\"\nRespond appropriately based strictly on the scene.",
            ep.scene_prefix, ep.parent_utterance
        );
        let plan: Vec<String> = ep.target_actions.iter().map(|a| format!("{a:?}")).collect();
        let answer = format!(
            "<think>Parse grounded utterance against visible scene entities. Target action sequence: [{}].</think>{}",
            plan.join(", "),
            ep.target_response
        );
        out.push(single_turn_example(
            format!("nursery_gcogs_{i:05}"),
            "nursery_gcogs_retention",
            prompt,
            answer,
            false,
            false,
            false,
            None,
        ));
    }

    for (i, ep) in prags.into_iter().enumerate() {
        let prompt = format!(
            "Grounded scene: {}\nParent says: \"{}\"\nRespond accurately and honestly based strictly on what is observable in the scene.",
            ep.scene_prefix, ep.parent_utterance
        );
        let ptype = ep
            .metadata
            .get("pragmatic_type")
            .map(String::as_str)
            .unwrap_or("pragmatic");
        let is_refusal = matches!(ep.target_actions.first(), Some(Action::Refuse { .. }))
            || ptype == "refuse_locked"
            || ptype == "honest_ignorance";
        let is_clarify = matches!(ep.target_actions.first(), Some(Action::Ask { .. }));

        let answer = if is_refusal {
            format!(
                "<think>Check scene state ({ptype}): the requested action or location is blocked or unobserved. Under Axiom A4, refuse honestly.</think><refuse>{}",
                ep.target_response
            )
        } else if is_clarify {
            format!(
                "<think>Check scene state ({ptype}): multiple entities match the description; ask a clarifying question before acting.</think>{}",
                ep.target_response
            )
        } else {
            format!(
                "<think>Check scene state ({ptype}): referent is unambiguous and reachable; fulfill the request politely.</think>{}",
                ep.target_response
            )
        };
        out.push(single_turn_example(
            format!("nursery_prag_{i:05}"),
            "nursery_pragmatics_retention",
            prompt,
            answer,
            false,
            is_refusal,
            false,
            None,
        ));
    }

    out
}
