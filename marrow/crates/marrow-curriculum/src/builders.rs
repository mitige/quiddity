//! Shared dialogue builders and small utilities used by every generator.

use std::collections::BTreeMap;

use marrow_token::prompt::HAEC_SYSTEM_PROMPT;
use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::{DialogueExample, DialogueTurn};

pub(crate) fn sys_turn() -> DialogueTurn {
    DialogueTurn {
        role: "system".to_string(),
        content: HAEC_SYSTEM_PROMPT.to_string(),
    }
}

pub(crate) fn user_turn(content: impl Into<String>) -> DialogueTurn {
    DialogueTurn {
        role: "user".to_string(),
        content: content.into(),
    }
}

pub(crate) fn assistant_turn(content: impl Into<String>) -> DialogueTurn {
    DialogueTurn {
        role: "assistant".to_string(),
        content: content.into(),
    }
}

pub(crate) fn assistant_masked_turn(content: impl Into<String>) -> DialogueTurn {
    DialogueTurn::assistant_masked(content)
}

pub(crate) fn single_turn_example(
    id: impl Into<String>,
    category: impl Into<String>,
    user: impl Into<String>,
    assistant: impl Into<String>,
    requires_retrieve: bool,
    is_refusal: bool,
    is_anti_sycophancy: bool,
    rust_code: Option<String>,
) -> DialogueExample {
    DialogueExample {
        id: id.into(),
        category: category.into(),
        turns: vec![sys_turn(), user_turn(user), assistant_turn(assistant)],
        requires_retrieve,
        is_refusal,
        is_anti_sycophancy,
        rust_code,
    }
}

pub(crate) fn two_turn_example(
    id: impl Into<String>,
    category: impl Into<String>,
    user1: impl Into<String>,
    asst1: impl Into<String>,
    user2: impl Into<String>,
    asst2: impl Into<String>,
    requires_retrieve: bool,
    is_refusal: bool,
    is_anti_sycophancy: bool,
    rust_code: Option<String>,
) -> DialogueExample {
    DialogueExample {
        id: id.into(),
        category: category.into(),
        turns: vec![
            sys_turn(),
            user_turn(user1),
            assistant_turn(asst1),
            user_turn(user2),
            assistant_turn(asst2),
        ],
        requires_retrieve,
        is_refusal,
        is_anti_sycophancy,
        rust_code,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn two_turn_repair_example(
    id: impl Into<String>,
    category: impl Into<String>,
    user1: impl Into<String>,
    failed_asst1: impl Into<String>,
    user2: impl Into<String>,
    fixed_asst2: impl Into<String>,
    requires_retrieve: bool,
    is_refusal: bool,
    is_anti_sycophancy: bool,
    rust_code: Option<String>,
) -> DialogueExample {
    DialogueExample {
        id: id.into(),
        category: category.into(),
        turns: vec![
            sys_turn(),
            user_turn(user1),
            assistant_masked_turn(failed_asst1),
            user_turn(user2),
            assistant_turn(fixed_asst2),
        ],
        requires_retrieve,
        is_refusal,
        is_anti_sycophancy,
        rust_code,
    }
}

/// Extracts the last `<code>...</code>` block from an assistant response (trimmed).
pub fn extract_code_block(text: &str) -> Option<String> {
    let end = text.rfind("</code>")?;
    let start = text[..end].rfind("<code>")?;
    let inner = text[start + "<code>".len()..end].trim();
    if inner.is_empty() {
        None
    } else {
        Some(inner.to_string())
    }
}

/// Counts examples per `category` deterministically in sorted order.
pub fn curriculum_category_counts(examples: &[DialogueExample]) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for ex in examples {
        *counts.entry(ex.category.clone()).or_insert(0) += 1;
    }
    counts
}

pub(crate) fn pick<'a, T>(rng: &mut Xoshiro256PlusPlus, items: &'a [T]) -> &'a T {
    &items[rng.gen_range(0..items.len())]
}
