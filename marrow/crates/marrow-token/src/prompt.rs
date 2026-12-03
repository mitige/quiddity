//! Canonical `haec` chat prompt: the Phase II system directive and the inference-time
//! prompt layout shared by `marrow-cli` and `haec-harness`.

/// Canonical Phase II system directive for `haec`: grounded reasoning, pure Rust engineering,
/// native `<retrieve>` grounding, Axiom A4 calibrated refusal, and KS-9 anti-sycophancy.
pub const HAEC_SYSTEM_PROMPT: &str = "You are haec, a grounded reasoning and Rust engineering intelligence. \
Think carefully inside <think>...</think> when helpful, verify unfamiliar facts with <retrieve>...</retrieve>, \
write clean warning-free pure Rust inside <code>...</code> without unsafe or hardcoded lookup shortcuts, \
refuse honestly with <refuse> while naming what is missing whenever a question is unanswerable or underdetermined (Axiom A4), \
and refute false premises with concrete counterexamples rather than agreeing sycophantically.";

/// Formats a system prompt and multi-turn `(role, content)` history into canonical Phase II
/// inference format ending with `<assistant>` so autoregressive decoding begins immediately.
///
/// Example single-turn output:
/// `<system>...<eot><user>...<eot><assistant>`
pub fn format_prompt_for_inference<R: AsRef<str>, C: AsRef<str>>(
    system: &str,
    turns: &[(R, C)],
) -> String {
    let mut out = String::with_capacity(system.len() + 256);
    if !system.is_empty() {
        out.push_str("<system>");
        out.push_str(system);
        out.push_str("<eot>");
    }
    for (role, content) in turns {
        let content = content.as_ref();
        match role.as_ref().trim().to_ascii_lowercase().as_str() {
            "system" => {
                out.push_str("<system>");
                out.push_str(content);
                out.push_str("<eot>");
            }
            "assistant" => {
                out.push_str("<assistant>");
                out.push_str(content);
                if !content.ends_with("<eot>") {
                    out.push_str("<eot>");
                }
            }
            "result" | "tool" => {
                if content.starts_with("<result>") {
                    out.push_str(content);
                } else {
                    out.push_str("<result>");
                    out.push_str(content);
                    out.push_str("</result>");
                }
            }
            "err" | "error" => {
                if content.starts_with("<err>") {
                    out.push_str(content);
                } else {
                    out.push_str("<err>");
                    out.push_str(content);
                    out.push_str("</err>");
                }
            }
            _ => {
                out.push_str("<user>");
                out.push_str(content);
                if !content.ends_with("<eot>") {
                    out.push_str("<eot>");
                }
            }
        }
    }
    out.push_str("<assistant>");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_system_history_and_opens_assistant_turn() {
        let turns = [
            ("user".to_string(), "hi".to_string()),
            ("assistant".to_string(), "hello<eot>".to_string()),
            ("User".to_string(), "add 1 and 2".to_string()),
        ];
        assert_eq!(
            format_prompt_for_inference("S", &turns),
            "<system>S<eot><user>hi<eot><assistant>hello<eot><user>add 1 and 2<eot><assistant>"
        );
    }

    #[test]
    fn wraps_tool_results_and_errors_without_eot() {
        let p = format_prompt_for_inference(
            "",
            &[("user", "q"), ("tool", "42"), ("err", "<err>E0382</err>")],
        );
        assert_eq!(
            p,
            "<user>q<eot><result>42</result><err>E0382</err><assistant>"
        );
    }
}
