//! Locates the Quiddity workspace root (the checkout holding `marrow/`, `harness/`
//! and `results/`) and names the well-known paths beneath it.
//!
//! Resolution order, first match wins:
//! 1. an explicit root (e.g. the CLI's `--repo-root`);
//! 2. the `QUIDDITY_ROOT`, then `HAEC_ROOT`, environment variable;
//! 3. walking upward from the current directory, then from the executable,
//!    to the first directory that looks like the workspace root;
//! 4. otherwise a descriptive error: there is no machine-specific fallback.
//!
//! An explicit root or environment variable must name an existing directory.
//! It need not contain `results/` yet (e.g. `phase2-init` on a fresh tree), but
//! a wrong value fails loudly instead of being silently skipped.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};

/// Environment variables naming the workspace root, highest priority first.
pub const ROOT_ENV_VARS: [&str; 2] = ["QUIDDITY_ROOT", "HAEC_ROOT"];

/// The resolved workspace root plus accessors for the paths beneath it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspacePaths {
    root: PathBuf,
}

impl WorkspacePaths {
    /// Resolves the root from `explicit`, the environment, the current
    /// directory and the executable location, in that order.
    pub fn resolve(explicit: Option<&Path>) -> Result<Self> {
        let mut search_from = Vec::new();
        if let Ok(cwd) = std::env::current_dir() {
            search_from.push(cwd);
        }
        if let Some(exe_dir) = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(Path::to_path_buf))
        {
            search_from.push(exe_dir);
        }
        Self::resolve_with(explicit, |key| std::env::var_os(key), &search_from)
    }

    /// [`Self::resolve`] with injected environment and search starts (for tests).
    pub fn resolve_with(
        explicit: Option<&Path>,
        env: impl Fn(&str) -> Option<OsString>,
        search_from: &[PathBuf],
    ) -> Result<Self> {
        if let Some(root) = explicit {
            return Self::from_configured(root, "--repo-root");
        }
        for key in ROOT_ENV_VARS {
            if let Some(value) = env(key).filter(|v| !v.is_empty()) {
                return Self::from_configured(Path::new(&value), key);
            }
        }
        if let Some(root) = search_from
            .iter()
            .flat_map(|start| start.ancestors())
            .find(|dir| looks_like_workspace_root(dir))
        {
            return Ok(Self {
                root: root.to_path_buf(),
            });
        }
        let searched: Vec<String> = search_from
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        bail!(
            "could not locate the Quiddity workspace root (a directory with `results/` and \
             `marrow/Cargo.toml` or `results/checkpoints/`): pass --repo-root, set {} or {}, \
             or run from inside the checkout (searched upward from: {})",
            ROOT_ENV_VARS[0],
            ROOT_ENV_VARS[1],
            if searched.is_empty() {
                "nothing".to_string()
            } else {
                searched.join(", ")
            }
        )
    }

    /// Wraps a root that is already known (no validation).
    pub fn at(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    fn from_configured(root: &Path, source: &str) -> Result<Self> {
        if !root.is_dir() {
            bail!(
                "workspace root from {source} is not a directory: {}",
                root.display()
            );
        }
        Ok(Self {
            root: root.to_path_buf(),
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// `results/`: reports, ledgers and checkpoints.
    pub fn results(&self) -> PathBuf {
        self.root.join("results")
    }

    /// `results/<name>`.
    pub fn result(&self, name: impl AsRef<Path>) -> PathBuf {
        self.results().join(name)
    }

    /// `results/checkpoints/`.
    pub fn checkpoints(&self) -> PathBuf {
        self.results().join("checkpoints")
    }

    /// `results/checkpoints/<name>`.
    pub fn checkpoint(&self, name: impl AsRef<Path>) -> PathBuf {
        self.checkpoints().join(name)
    }

    /// `results/founder_private/`: the founder signing key (never shipped).
    pub fn founder_private(&self) -> PathBuf {
        self.results().join("founder_private")
    }

    /// `results/provenance.jsonl`: the append-only run ledger.
    pub fn provenance_ledger(&self) -> PathBuf {
        self.results().join("provenance.jsonl")
    }

    /// `data/`: local corpora and knowledge bases.
    pub fn data(&self) -> PathBuf {
        self.root.join("data")
    }

    /// `models/`: GGUF expert models served by `llama-server`.
    pub fn models(&self) -> PathBuf {
        self.root.join("models")
    }
}

/// A workspace root holds `results/` plus either the marrow sources or checkpoints.
pub fn looks_like_workspace_root(dir: &Path) -> bool {
    dir.join("results").is_dir()
        && (dir.join("marrow").join("Cargo.toml").is_file()
            || dir.join("results").join("checkpoints").is_dir())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    struct Tree(PathBuf);

    impl Tree {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!(
                "quiddity_paths_{tag}_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        /// A minimal checkout: `ws/marrow/Cargo.toml`, `ws/results/`, `ws/harness/src/`.
        fn workspace(&self) -> PathBuf {
            let ws = self.0.join("ws");
            fs::create_dir_all(ws.join("marrow")).unwrap();
            fs::create_dir_all(ws.join("results")).unwrap();
            fs::create_dir_all(ws.join("harness/src")).unwrap();
            fs::write(ws.join("marrow/Cargo.toml"), "[workspace]\n").unwrap();
            ws
        }
    }

    impl Drop for Tree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn no_env(_: &str) -> Option<OsString> {
        None
    }

    #[test]
    fn explicit_root_beats_env_and_search() {
        let t = Tree::new("explicit");
        let ws = t.workspace();
        let other = t.0.join("other");
        fs::create_dir_all(&other).unwrap();
        let env = |k: &str| (k == "QUIDDITY_ROOT").then(|| ws.clone().into_os_string());
        let p = WorkspacePaths::resolve_with(Some(&other), env, &[ws.join("harness/src")]).unwrap();
        assert_eq!(p.root(), other);
    }

    #[test]
    fn quiddity_root_beats_haec_root_and_empty_is_ignored() {
        let t = Tree::new("env");
        let a = t.0.join("a");
        let b = t.0.join("b");
        fs::create_dir_all(&a).unwrap();
        fs::create_dir_all(&b).unwrap();
        let both = |k: &str| match k {
            "QUIDDITY_ROOT" => Some(a.clone().into_os_string()),
            "HAEC_ROOT" => Some(b.clone().into_os_string()),
            _ => None,
        };
        assert_eq!(
            WorkspacePaths::resolve_with(None, both, &[])
                .unwrap()
                .root(),
            a
        );
        let empty_first = |k: &str| match k {
            "QUIDDITY_ROOT" => Some(OsString::new()),
            "HAEC_ROOT" => Some(b.clone().into_os_string()),
            _ => None,
        };
        assert_eq!(
            WorkspacePaths::resolve_with(None, empty_first, &[])
                .unwrap()
                .root(),
            b
        );
    }

    #[test]
    fn configured_root_must_exist() {
        let t = Tree::new("missing");
        let missing = t.0.join("does-not-exist");
        let err = WorkspacePaths::resolve_with(Some(&missing), no_env, &[]).unwrap_err();
        assert!(format!("{err}").contains("--repo-root"), "{err}");
        let env = |k: &str| (k == "HAEC_ROOT").then(|| missing.clone().into_os_string());
        let err = WorkspacePaths::resolve_with(None, env, &[t.workspace()]).unwrap_err();
        assert!(format!("{err}").contains("HAEC_ROOT"), "{err}");
    }

    #[test]
    fn walks_up_from_nested_directory() {
        let t = Tree::new("walk");
        let ws = t.workspace();
        let p = WorkspacePaths::resolve_with(None, no_env, &[ws.join("harness/src")]).unwrap();
        assert_eq!(p.root(), ws);
        assert_eq!(p.checkpoint("m6"), ws.join("results/checkpoints/m6"));
        assert_eq!(p.provenance_ledger(), ws.join("results/provenance.jsonl"));
    }

    #[test]
    fn falls_back_to_second_search_start_then_errors() {
        let t = Tree::new("fallback");
        let ws = t.workspace();
        let outside = t.0.join("outside");
        fs::create_dir_all(&outside).unwrap();
        let p = WorkspacePaths::resolve_with(None, no_env, &[outside.clone(), ws.join("marrow")])
            .unwrap();
        assert_eq!(p.root(), ws);

        let err = WorkspacePaths::resolve_with(None, no_env, &[outside]).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("--repo-root") && msg.contains("QUIDDITY_ROOT"),
            "{msg}"
        );
        assert!(!msg.contains("/home/yes"), "{msg}");
    }

    #[test]
    fn this_checkout_is_found_from_the_crate_dir() {
        let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let p = WorkspacePaths::resolve_with(None, no_env, &[crate_dir]).unwrap();
        assert!(p.root().join("marrow/crates/quiddity-paths").is_dir());
    }
}
