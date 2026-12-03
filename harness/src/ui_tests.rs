//! Headless UI checks: each demo scene is laid out by a windowless `rune::Runtime` and its
//! accessibility tree (roles, names, states; no bounds) is compared with a golden under
//! `harness/tests/golden/`. Accept an intended change with `RUNE_BLESS=1` and review the diff.

use std::path::PathBuf;

use rune::{Env, Runtime};
use serde_json::Value;

use crate::state::{
    AppState, EngineEvent, EnginePhase, populate_demo_conversation, populate_demo_empty,
};

fn mount(populate: fn(&mut AppState)) -> Runtime<AppState> {
    let mut state = AppState::new();
    populate(&mut state);
    let mut rt = Runtime::new(state, crate::view, (1180.0, 780.0), Env::new(false, 1.0));
    settle(&mut rt);
    rt
}

fn settle(rt: &mut Runtime<AppState>) {
    rt.frame(0.0);
    rt.settle_all();
    rt.frame(1.0 / 60.0);
    rt.frame(1.0 / 60.0);
}

fn find<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    if v["key"] == key {
        return Some(v);
    }
    v["children"].as_array()?.iter().find_map(|c| find(c, key))
}

fn node<'a>(tree: &'a Value, key: &str) -> &'a Value {
    find(tree, key).unwrap_or_else(|| panic!("no node keyed {key:?}"))
}

/// Names of every label under `v`, in reading order.
fn label_names(v: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if v["role"] == "label"
        && let Some(n) = v["name"].as_str()
    {
        out.push(n.to_string());
    }
    for c in v["children"].as_array().into_iter().flatten() {
        out.extend(label_names(c));
    }
    out
}

fn strip(v: &mut Value) {
    if let Some(o) = v.as_object_mut() {
        for k in ["bounds", "scroll", "selection", "shortcut"] {
            o.remove(k);
        }
        if let Some(Value::Array(c)) = o.get_mut("children") {
            c.iter_mut().for_each(strip);
        }
    }
}

fn golden(name: &str, tree: &Value) {
    let mut tree = tree.clone();
    strip(&mut tree);
    let actual = serde_json::to_string_pretty(&tree).unwrap() + "\n";
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(format!("{name}.json"));
    if std::env::var_os("RUNE_BLESS").is_some_and(|v| v != "0") {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &actual).unwrap();
        return;
    }
    let want = std::fs::read_to_string(&path)
        .unwrap_or_else(|_| panic!("missing golden {name}; run with RUNE_BLESS=1"))
        .replace("\r\n", "\n");
    if want != actual {
        let fresh = std::env::temp_dir().join(format!("haec-a11y-{name}.json"));
        std::fs::write(&fresh, &actual).unwrap();
        let line = want
            .lines()
            .zip(actual.lines())
            .position(|(a, b)| a != b)
            .unwrap_or(want.lines().count().min(actual.lines().count()));
        panic!(
            "accessibility golden differs: {name} (first difference at line {})\n  golden: {}\n  \
             fresh:  {}\n  accept with RUNE_BLESS=1 after review",
            line + 1,
            path.display(),
            fresh.display(),
        );
    }
}

#[test]
fn empty_scene_matches_golden() {
    let rt = mount(populate_demo_empty);
    let tree = rt.accessibility_json();
    assert_eq!(node(&tree, "composer-input")["name"], "Message haec");
    golden("empty", &tree);
}

#[test]
fn conversation_scene_matches_golden() {
    let rt = mount(populate_demo_conversation);
    let tree = rt.accessibility_json();
    let code_card = label_names(node(&tree, "code-card-11-0"));
    assert!(
        code_card.iter().any(|n| n.starts_with("verified")),
        "code card lost its verify status: {code_card:?}"
    );
    golden("conversation", &tree);
}

#[test]
fn toggles_change_the_tree() {
    let mut rt = mount(populate_demo_conversation);
    assert!(find(&rt.accessibility_json(), "telemetry-bar").is_some());
    assert!(find(&rt.accessibility_json(), "sidebar").is_some());
    rt.update(|s, _| {
        s.inspector_open = false;
        s.sidebar_open = false;
    });
    settle(&mut rt);
    let tree = rt.accessibility_json();
    assert!(find(&tree, "telemetry-bar").is_none());
    assert!(find(&tree, "sidebar").is_none());
    assert!(find(&tree, "topbar-sidebar-open").is_some());
}

#[test]
fn failed_boot_is_not_shown_as_ready() {
    let mut rt = mount(populate_demo_empty);
    rt.update(|s, _| {
        s.telemetry.phase = EnginePhase::Booting;
        s.apply_engine_event(EngineEvent::Error {
            message: "cuda init failed".to_string(),
        });
    });
    settle(&mut rt);
    let topbar = label_names(node(&rt.accessibility_json(), "topbar"));
    assert!(
        !topbar.iter().any(|n| n == "ready"),
        "top bar claims ready after a failed boot: {topbar:?}"
    );
    assert!(
        topbar.iter().any(|n| n.contains("cuda init failed")),
        "top bar hides the boot error: {topbar:?}"
    );
}
