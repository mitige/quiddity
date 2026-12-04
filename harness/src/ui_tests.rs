//! Headless UI checks for the unified twelve-panel shell: each demo scene is laid out by a
//! windowless `rune::Runtime` and its accessibility tree (roles, names, states; no bounds) is
//! compared with a golden under `harness/tests/golden/`. Accept an intended change with
//! `RUNE_BLESS=1` and review the diff. GPU-free.

use std::path::PathBuf;

use quiddity_ui::state::QuiddityUiState;
use quiddity_ui::telemetry::UiSnapshot;
use quiddity_ui::tokens::{VIEWPORT_H, VIEWPORT_W};
use quiddity_ui::view::view_for_state;
use rune::{Env, Runtime};
use serde_json::Value;

use crate::shell::HarnessShell;
use crate::state::{EngineEvent, EnginePhase, populate_demo_conversation, populate_demo_empty};

fn mount(populate: impl FnOnce(&mut HarnessShell)) -> Runtime<HarnessShell> {
    let mut state = HarnessShell::new();
    populate(&mut state);
    let mut rt = Runtime::new(
        state,
        |s, _cx| view_for_state::<HarnessShell>(s),
        (VIEWPORT_W, VIEWPORT_H),
        Env::new(false, 1.0),
    );
    settle(&mut rt);
    rt
}

fn settle(rt: &mut Runtime<HarnessShell>) {
    rt.frame(0.0);
    rt.settle_all();
    rt.frame(1.0 / 60.0);
    rt.frame(1.0 / 60.0);
}

fn pop_empty(s: &mut HarnessShell) {
    populate_demo_empty(&mut s.app);
    s.ui = QuiddityUiState::from_snapshot(UiSnapshot::idle());
}

fn pop_conversation(s: &mut HarnessShell) {
    populate_demo_conversation(&mut s.app);
    s.ui = QuiddityUiState::from_snapshot(UiSnapshot::turn());
}

fn pop_ws(ws: usize) -> impl Fn(&mut HarnessShell) {
    move |s: &mut HarnessShell| {
        populate_demo_conversation(&mut s.app);
        s.ui = QuiddityUiState::from_snapshot(UiSnapshot::turn());
        s.ui.switch_workspace(ws);
    }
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
    let rt = mount(pop_empty);
    let tree = rt.accessibility_json();
    assert_eq!(node(&tree, "composer-input")["name"], "message haec");
    // The unified shell exposes all twelve panel kinds across five workspaces.
    assert!(find(&tree, "top-bar").is_some());
    assert!(find(&tree, "chat-center").is_some());
    golden("empty", &tree);
}

#[test]
fn conversation_scene_matches_golden() {
    let rt = mount(pop_conversation);
    let tree = rt.accessibility_json();
    let code_card = label_names(node(&tree, "code-card-11-0"));
    assert!(
        code_card.iter().any(|n| n.starts_with("verified")),
        "code card lost its verify status: {code_card:?}"
    );
    golden("conversation", &tree);
}

#[test]
fn workspace_switch_changes_the_tree() {
    let mut rt = mount(pop_conversation);
    assert!(find(&rt.accessibility_json(), "chat-center").is_some());
    assert!(find(&rt.accessibility_json(), "panel-league").is_none());
    rt.update(|s, _| {
        s.ui.switch_workspace(1);
    });
    settle(&mut rt);
    let tree = rt.accessibility_json();
    assert!(find(&tree, "chat-center").is_none());
    assert!(find(&tree, "panel-league").is_some());
    assert!(find(&tree, "panel-system").is_some());
}

#[test]
fn failed_boot_is_not_shown_as_ready() {
    let mut rt = mount(pop_empty);
    rt.update(|s, _| {
        s.app.telemetry.phase = EnginePhase::Booting;
        s.app.apply_engine_event(EngineEvent::Error { message: "cuda init failed".to_string() });
        s.ui.snapshot.system.stage = "error: cuda init failed".into();
        s.ui.switch_workspace(1);
    });
    settle(&mut rt);
    let tree = rt.accessibility_json();
    let sys = label_names(node(&tree, "panel-system"));
    assert!(
        sys.iter().any(|n| n.contains("cuda init failed")),
        "system panel hides the boot error: {sys:?}"
    );
    assert!(
        !sys.iter().any(|n| n == "ready"),
        "system panel claims ready after a failed boot: {sys:?}"
    );
}

#[test]
fn live_ws1_matches_golden() {
    let rt = mount(pop_ws(0));
    golden("live-ws1", &rt.accessibility_json());
}

#[test]
fn analytics_ws2_matches_golden() {
    let rt = mount(pop_ws(1));
    let tree = rt.accessibility_json();
    assert!(find(&tree, "btn-experts").is_some());
    assert!(find(&tree, "btn-ckpt-verify").is_some());
    golden("analytics-ws2", &tree);
}

#[test]
fn sandbox_ws3_matches_golden() {
    let rt = mount(pop_ws(2));
    let tree = rt.accessibility_json();
    assert!(find(&tree, "slider-fuel").is_some());
    assert!(find(&tree, "launch-search").is_some());
    golden("sandbox-ws3", &tree);
}

#[test]
fn ml_ws4_matches_golden() {
    let rt = mount(pop_ws(3));
    let tree = rt.accessibility_json();
    assert!(find(&tree, "panel-train").is_some());
    assert!(find(&tree, "panel-eval").is_some());
    assert!(find(&tree, "btn-job-start").is_some());
    assert!(find(&tree, "btn-run-eval").is_some());
    golden("ml-ws4", &tree);
}

#[test]
fn research_ws5_matches_golden() {
    let rt = mount(pop_ws(4));
    let tree = rt.accessibility_json();
    assert!(find(&tree, "panel-research").is_some());
    golden("research-ws5", &tree);
}
