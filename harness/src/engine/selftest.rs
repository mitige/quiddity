//! Turns a snippet's own checks into Wasm exports the Pulley sandbox can call.
//!
//! A snippet's `#[test]` functions (usually in `#[cfg(test)] mod tests`) and a crate-root
//! `self_test()` are the only oracles a generated block carries. `instrument` rewrites the source
//! so they compile into a `cdylib` and appends one nullary export per check. A guest panic becomes
//! a Wasm trap. A bare `solve(..)` has no expected value to compare against, so it is not run.

/// One callable check in the instrumented module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Check {
    /// Wasm export to call: `() -> i32`, `0` on success.
    pub export: String,
    /// Path shown to the user, e.g. `tests::adds`.
    pub label: String,
    /// `#[should_panic]`: the check passes only if the guest traps.
    pub expect_panic: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Instrumented {
    pub source: String,
    pub checks: Vec<Check>,
}

#[derive(Default)]
struct Pending {
    should_panic: bool,
    ignore: bool,
}

/// Rewrites `source` so its checks are reachable from a generated export module, or returns `None`
/// when the snippet has nothing to run. The rewrite keeps line numbers stable:
/// - drops `#[cfg(test)]`, `#[should_panic…]` and `#[ignore…]` lines;
/// - turns `#[test]` into `#[allow(dead_code)]`;
/// - makes every inline `mod` and every test function `pub(crate)`;
/// - relaxes `#![forbid(unsafe_code)]` to `deny`, because `export_name` needs a local allow.
pub(super) fn instrument(source: &str) -> Option<Instrumented> {
    let mut out = Vec::new();
    let mut checks = Vec::new();
    let mut mods: Vec<(String, usize)> = Vec::new();
    let mut depth = 0usize;
    let mut pending: Option<Pending> = None;

    for line in source.lines() {
        let t = line.trim();
        let indent = &line[..line.len() - line.trim_start().len()];
        let mut emitted = line.to_string();

        if t == "#[cfg(test)]" {
            emitted.clear();
        } else if t == "#[test]" {
            pending = Some(Pending::default());
            emitted = format!("{indent}#[allow(dead_code)]");
        } else if let Some(p) = pending.as_mut().filter(|_| t.starts_with("#[should_panic")) {
            p.should_panic = true;
            emitted.clear();
        } else if let Some(p) = pending.as_mut().filter(|_| t.starts_with("#[ignore")) {
            p.ignore = true;
            emitted.clear();
        } else if t.starts_with("#![forbid(") && t.contains("unsafe_code") {
            emitted = line.replacen("forbid", "deny", 1);
        } else if let Some((vis, name)) = fn_header(t) {
            let path = mods.iter().map(|(m, _)| m.as_str()).collect::<Vec<_>>();
            if let Some(p) = pending.take() {
                if vis.is_empty() {
                    emitted = format!("{indent}pub(crate) {t}");
                }
                if !p.ignore {
                    checks.push(check(&path, name, p.should_panic, checks.len()));
                }
            } else if name == "self_test" && mods.is_empty() && depth == 0 {
                checks.push(check(&path, name, false, checks.len()));
            }
        } else if let Some((vis, name)) = mod_header(t) {
            mods.push((name.to_string(), depth));
            if vis.is_empty() {
                emitted = format!("{indent}pub(crate) {t}");
            }
        }

        depth = (depth + count_braces(t, '{')).saturating_sub(count_braces(t, '}'));
        while mods.last().is_some_and(|&(_, open)| depth <= open) {
            mods.pop();
        }
        out.push(emitted);
    }

    if checks.is_empty() {
        return None;
    }
    let mut src = out.join("\n");
    src.push_str(&runner_module(&checks));
    Some(Instrumented {
        source: src,
        checks,
    })
}

fn check(path: &[&str], name: &str, expect_panic: bool, index: usize) -> Check {
    let label = path
        .iter()
        .copied()
        .chain(std::iter::once(name))
        .collect::<Vec<_>>()
        .join("::");
    Check {
        export: format!("__haec_check_{index}"),
        label,
        expect_panic,
    }
}

fn runner_module(checks: &[Check]) -> String {
    let mut m = String::from(
        "\n\n#[allow(dead_code, unsafe_code)]\nmod __haec_selftest {\n    \
         pub trait Outcome { fn passed(self) -> bool; }\n    \
         impl Outcome for () { fn passed(self) -> bool { true } }\n    \
         impl Outcome for bool { fn passed(self) -> bool { self } }\n    \
         impl Outcome for i32 { fn passed(self) -> bool { self == 0 } }\n    \
         impl<T, E> Outcome for core::result::Result<T, E> { fn passed(self) -> bool { self.is_ok() } }\n",
    );
    for c in checks {
        m.push_str(&format!(
            "    #[export_name = \"{e}\"]\n    pub extern \"C\" fn {e}() -> i32 {{\n        \
             if Outcome::passed(super::{p}()) {{ 0 }} else {{ 1 }}\n    }}\n",
            e = c.export,
            p = c.label,
        ));
    }
    m.push_str("}\n");
    m
}

/// `(visibility, name)` of a plain function header line.
fn fn_header(t: &str) -> Option<(&str, &str)> {
    let (vis, rest) = split_vis(t);
    let rest = rest.strip_prefix("fn ")?;
    let end = rest.find(|c: char| !(c.is_alphanumeric() || c == '_'))?;
    (end > 0).then(|| (vis, &rest[..end]))
}

/// `(visibility, name)` of an inline `mod name {` line; `mod name;` is not inline.
fn mod_header(t: &str) -> Option<(&str, &str)> {
    let (vis, rest) = split_vis(t);
    let rest = rest.strip_prefix("mod ")?;
    let name = rest.split(|c: char| c == '{' || c.is_whitespace()).next()?;
    (!name.is_empty() && rest.contains('{')).then_some((vis, name))
}

fn split_vis(t: &str) -> (&str, &str) {
    for vis in ["pub(crate) ", "pub(super) ", "pub(self) ", "pub "] {
        if let Some(rest) = t.strip_prefix(vis) {
            return (vis, rest);
        }
    }
    ("", t)
}

/// Counts `brace` outside `//` comments, string literals and `'{'`-style char literals.
fn count_braces(line: &str, brace: char) -> usize {
    let mut n = 0;
    let mut in_str = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if in_str => {
                chars.next();
            }
            '"' => in_str = !in_str,
            '/' if !in_str && chars.peek() == Some(&'/') => break,
            '\'' if !in_str => {
                // Skip a char literal such as '{' or '\u{7b}'; a lifetime has no closing quote.
                let mut look = chars.clone();
                match (look.next(), look.next()) {
                    (Some('\\'), _) => while chars.next().is_some_and(|c| c != '\'') {},
                    (Some(_), Some('\'')) => {
                        chars.nth(1);
                    }
                    _ => {}
                }
            }
            c if c == brace && !in_str => n += 1,
            _ => {}
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    const SNIPPET: &str = r#"#![forbid(unsafe_code)]
pub fn add(a: i32, b: i32) -> i32 {
    let open = '{';
    let _ = open;
    a + b // closing } in a comment
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds() {
        assert_eq!(add(2, 3), 5);
    }

    #[test]
    #[should_panic(expected = "boom")]
    fn panics() {
        panic!("boom");
    }

    #[test]
    #[ignore]
    fn slow() {}

    mod nested {
        #[test]
        pub fn deep() -> Result<(), ()> { Ok(()) }
    }
}

fn helper() {}
"#;

    #[test]
    fn finds_tests_with_their_module_path() {
        let inst = instrument(SNIPPET).unwrap();
        let got: Vec<_> = inst
            .checks
            .iter()
            .map(|c| (c.label.as_str(), c.expect_panic))
            .collect();
        assert_eq!(
            got,
            [
                ("tests::adds", false),
                ("tests::panics", true),
                ("tests::nested::deep", false)
            ]
        );
        assert_eq!(inst.checks[2].export, "__haec_check_2");
    }

    #[test]
    fn rewrite_keeps_lines_and_exposes_tests() {
        let inst = instrument(SNIPPET).unwrap();
        let body: Vec<_> = inst.source.lines().take(SNIPPET.lines().count()).collect();
        assert_eq!(body.len(), SNIPPET.lines().count());
        assert_eq!(body[0], "#![deny(unsafe_code)]");
        assert!(!inst.source.contains("#[cfg(test)]"));
        assert!(!inst.source.contains("#[test]"));
        assert!(!inst.source.contains("should_panic"));
        assert!(inst.source.contains("pub(crate) mod tests {"));
        assert!(inst.source.contains("    pub(crate) mod nested {"));
        assert!(inst.source.contains("    pub(crate) fn adds() {"));
        assert!(inst.source.contains("        pub fn deep()"));
        assert!(inst.source.contains("fn helper() {}"));
        assert!(!inst.source.contains("pub(crate) fn helper"));
        assert!(inst.source.contains("super::tests::nested::deep()"));
    }

    #[test]
    fn crate_root_self_test_is_a_check_but_nested_ones_are_not() {
        let inst =
            instrument("pub fn self_test() -> i32 { 0 }\nmod m {\n    fn self_test() {}\n}\n")
                .unwrap();
        assert_eq!(inst.checks.len(), 1);
        assert_eq!(inst.checks[0].label, "self_test");
    }

    #[test]
    fn snippet_without_checks_is_left_alone() {
        assert_eq!(
            instrument("pub fn solve(a: i32, b: i32, c: i32, d: i32) -> i32 { a }"),
            None
        );
        assert_eq!(instrument("#[test]\n#[ignore]\nfn later() {}\n"), None);
    }
}
