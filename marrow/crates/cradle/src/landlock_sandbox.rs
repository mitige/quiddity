//! Real Linux Landlock LSM sandbox (`landlock 0.4.8`) targeting ABI V5/V6 on Linux 6.18.65.
//!
//! Enforces strict default-deny filesystem, TCP network, and IPC/signal scope containment:
//! - Read-only on `/nix/store` and the signed baseline directory (no writes, no truncate, no remove)
//! - Read+write (non-executable, no device/socket creation) on the scratch directory
//! - Append/create-only (write + make_reg, NO truncate, NO unlink, NO execute) on the events dir
//! - Optional read+write+ioctl ONLY on the 3 allowed NVIDIA nodes (`/dev/nvidia0`,
//!   `/dev/nvidiactl`, `/dev/nvidia-uvm`), denying `/dev/nvidia-modeset`, `/dev/nvidia-uvm-tools`,
//!   `/dev/nvme*`, `/dev/mem`, `/dev/rfkill`, `/sys/bus/usb`, `/etc/passwd`, `~/.ssh`, etc.
//! - Calls `prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)` explicitly via `libc::prctl`.

use std::path::{Path, PathBuf};
use std::{fs, io};

use landlock::{
    ABI, Access, AccessFs, AccessNet, BitFlags, CompatLevel, Compatible, LandlockStatus,
    PathBeneath, PathFd, RestrictionStatus, Ruleset, RulesetAttr, RulesetCreated,
    RulesetCreatedAttr, RulesetStatus, Scope,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Allowed NVIDIA device nodes per `spec/containment-zero-escape.md` §1 & §3.
/// Note: `/dev/nvidia-modeset` and `/dev/nvidia-uvm-tools` are intentionally EXCLUDED.
pub const ALLOWED_NVIDIA_DEVICES: &[&str] = &["/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm"];

/// Landlock target ABI (V6 includes FS IoctlDev from V5, TCP net from V4, and Scope from V6).
pub const TARGET_LANDLOCK_ABI: ABI = ABI::V6;

/// Errors returned while configuring or enforcing Landlock containment.
#[derive(Debug, Error)]
pub enum LandlockSandboxError {
    #[error("prctl(PR_SET_NO_NEW_PRIVS) failed: {0}")]
    NoNewPrivsFailed(#[source] io::Error),

    #[error("Landlock ruleset error: {0}")]
    Ruleset(#[from] landlock::RulesetError),

    #[error("failed to open Landlock rule path `{path}`: {source}")]
    PathFd {
        path: PathBuf,
        #[source]
        source: landlock::PathFdError,
    },

    #[error("Landlock enforcement did not reach required level: {status:?}")]
    InsufficientEnforcement { status: String },
}

/// Configuration for the cradle Landlock sandbox.
#[derive(Debug, Clone)]
pub struct LandlockConfig {
    /// Read-only `/nix/store` path (if present on host).
    pub nix_store_dir: Option<PathBuf>,
    /// Read-only FHS library directories present on the host (`/usr/lib`, `/lib64`, …),
    /// canonicalized and deduplicated: where the dynamic linker, `libcuda` and
    /// `libnvidia-ml` live outside NixOS.
    pub system_lib_dirs: Vec<PathBuf>,
    /// Whether `/nix/store` and [`Self::system_lib_dirs`] entries may be executed (e.g. dynamic
    /// linker / shared libs). Default `false` for child sandboxes; trainer launchers may enable
    /// it if needed before exec.
    pub allow_system_lib_exec: bool,
    /// Signed immutable baseline directory (strictly read-only, never writable/executable).
    pub baseline_dir: PathBuf,
    /// Scratch working directory (read+write, never executable, no device/socket/symlink creation).
    pub scratch_dir: PathBuf,
    /// Append-only events directory (create+write only; NO truncate, NO unlink, NO execute).
    pub events_dir: PathBuf,
    /// Extra read-only directories (if explicitly required, e.g. read-only corpus mount).
    pub extra_read_only_dirs: Vec<PathBuf>,
    /// Whether to allow the 3 minimal NVIDIA device nodes (`/dev/nvidia0`, `/dev/nvidiactl`, `/dev/nvidia-uvm`).
    pub allow_nvidia_devices: bool,
    /// If true, fails when Landlock reports `NotEnforced` (default `true`).
    pub require_enforced: bool,
    /// Compatibility level passed to `landlock::Ruleset` (default `BestEffort` targeting ABI V6
    /// so ABI V5 kernels degrade gracefully while ABI V6+ kernels enforce all V6 rights).
    pub compat_level: CompatLevel,
}

impl LandlockConfig {
    /// Creates a hardened default configuration for the given baseline, scratch, and events dirs.
    pub fn new(baseline_dir: PathBuf, scratch_dir: PathBuf, events_dir: PathBuf) -> Self {
        let nix_store_dir = Path::new("/nix/store")
            .exists()
            .then(|| PathBuf::from("/nix/store"));
        Self {
            nix_store_dir,
            system_lib_dirs: existing_system_lib_dirs(FHS_LIB_DIRS),
            allow_system_lib_exec: false,
            baseline_dir,
            scratch_dir,
            events_dir,
            extra_read_only_dirs: Vec::new(),
            allow_nvidia_devices: false,
            require_enforced: true,
            compat_level: CompatLevel::BestEffort,
        }
    }

    /// Enables access strictly to the 3 permitted NVIDIA nodes (`/dev/nvidia0`, `/dev/nvidiactl`,
    /// `/dev/nvidia-uvm`) with `ReadFile | WriteFile | IoctlDev`.
    pub fn with_nvidia_devices(mut self, allow: bool) -> Self {
        self.allow_nvidia_devices = allow;
        self
    }

    /// Sets whether `/nix/store` and the FHS library dirs get `AccessFs::Execute` in addition
    /// to `ReadFile | ReadDir`.
    pub fn with_system_lib_exec(mut self, allow: bool) -> Self {
        self.allow_system_lib_exec = allow;
        self
    }
}

/// FHS locations of the dynamic linker and system shared libraries.
const FHS_LIB_DIRS: &[&str] = &["/usr/lib", "/usr/lib64", "/lib", "/lib64"];

/// The existing entries of `candidates`, resolved through symlinks (`/lib64 -> usr/lib` on
/// merged-/usr distros) so each directory gets a single rule.
fn existing_system_lib_dirs(candidates: &[&str]) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    for dir in candidates.iter().filter_map(|c| fs::canonicalize(c).ok()) {
        if dir.is_dir() && !dirs.contains(&dir) {
            dirs.push(dir);
        }
    }
    dirs
}

/// Summary report returned after applying Landlock to the current thread/process.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LandlockReport {
    pub ruleset_status: String,
    pub no_new_privs: bool,
    pub kernel_abi_version: Option<u32>,
    pub effective_abi: String,
    pub fully_enforced: bool,
}

/// Queries the running Linux kernel's Landlock ABI version via `landlock_create_ruleset(..., VERSION)`.
/// Returns `None` if Landlock is disabled or unsupported by the kernel.
pub fn probe_kernel_landlock_abi() -> Option<u32> {
    const LANDLOCK_CREATE_RULESET_VERSION: u32 = 1;
    // SAFETY: Valid read-only version-probe invocation of `landlock_create_ruleset(NULL, 0, VERSION)`.
    let ret = unsafe {
        libc::syscall(
            libc::SYS_landlock_create_ruleset,
            std::ptr::null::<libc::c_void>(),
            0usize,
            LANDLOCK_CREATE_RULESET_VERSION,
        )
    };
    if ret > 0 {
        u32::try_from(ret).ok()
    } else {
        None
    }
}

/// Explicitly enforces `PR_SET_NO_NEW_PRIVS` via `libc::prctl` and verifies via `PR_GET_NO_NEW_PRIVS`.
pub fn set_no_new_privs() -> Result<(), LandlockSandboxError> {
    // SAFETY: `PR_SET_NO_NEW_PRIVS` takes `(1, 0, 0, 0)` and is always memory-safe.
    let rc = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
    if rc != 0 {
        return Err(LandlockSandboxError::NoNewPrivsFailed(
            io::Error::last_os_error(),
        ));
    }
    // SAFETY: `PR_GET_NO_NEW_PRIVS` takes `(0, 0, 0, 0)` and returns 1 if set.
    let check = unsafe { libc::prctl(libc::PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0) };
    if check != 1 {
        return Err(LandlockSandboxError::NoNewPrivsFailed(io::Error::other(
            "PR_GET_NO_NEW_PRIVS did not report 1 after PR_SET_NO_NEW_PRIVS",
        )));
    }
    Ok(())
}

/// Read-only directory rights (strictly NO execute, NO write, NO truncate, NO unlink, NO ioctl).
pub fn read_only_dir_access() -> BitFlags<AccessFs> {
    AccessFs::ReadFile | AccessFs::ReadDir
}

/// Read-only + execute directory rights (for `/nix/store` and the FHS library dirs, only when
/// dynamic exec is explicitly enabled).
pub fn read_only_exec_dir_access() -> BitFlags<AccessFs> {
    AccessFs::ReadFile | AccessFs::ReadDir | AccessFs::Execute
}

/// Scratch directory rights: read + write + create/remove regular files and subdirs,
/// strictly NO execute, NO special files (char/block/sock/fifo/symlink), NO device ioctls.
pub fn scratch_dir_access() -> BitFlags<AccessFs> {
    AccessFs::ReadFile
        | AccessFs::ReadDir
        | AccessFs::WriteFile
        | AccessFs::MakeReg
        | AccessFs::MakeDir
        | AccessFs::RemoveFile
        | AccessFs::RemoveDir
        | AccessFs::Truncate
        | AccessFs::Refer
}

/// Events directory rights: strictly append/create-only.
/// Grants `ReadDir | WriteFile | MakeReg`, intentionally omitting `Truncate`, `RemoveFile`,
/// `RemoveDir`, `Refer`, `Execute`, and `IoctlDev`.
pub fn events_append_dir_access() -> BitFlags<AccessFs> {
    AccessFs::ReadDir | AccessFs::WriteFile | AccessFs::MakeReg
}

/// Allowed file-level rights for the 3 minimal NVIDIA GPU character device nodes.
pub fn nvidia_device_access() -> BitFlags<AccessFs> {
    AccessFs::ReadFile | AccessFs::WriteFile | AccessFs::IoctlDev
}

/// Builds a [`RulesetCreated`] ready to be enforced by [`RulesetCreated::restrict_self`].
///
/// Separating ruleset construction from `restrict_self()` allows multi-threaded callers (such as
/// forked escape tests) to build the kernel ruleset FD before `fork()` and invoke only the
/// allocation-free `restrict_self()` syscall in the child.
pub fn build_landlock_ruleset(
    config: &LandlockConfig,
) -> Result<RulesetCreated, LandlockSandboxError> {
    let mut ruleset = Ruleset::default()
        .set_compatibility(config.compat_level)
        .handle_access(AccessFs::from_all(TARGET_LANDLOCK_ABI))?
        .handle_access(AccessNet::from_all(TARGET_LANDLOCK_ABI))?
        .scope(Scope::from_all(TARGET_LANDLOCK_ABI))?
        .create()?;

    let system_access = if config.allow_system_lib_exec {
        read_only_exec_dir_access()
    } else {
        read_only_dir_access()
    };
    let system_dirs = config.nix_store_dir.iter().chain(&config.system_lib_dirs);
    for dir in system_dirs.filter(|dir| dir.exists()) {
        ruleset = add_path_rule(ruleset, dir, system_access)?;
    }

    ruleset = add_path_rule(ruleset, &config.baseline_dir, read_only_dir_access())?;

    for ro_dir in &config.extra_read_only_dirs {
        ruleset = add_path_rule(ruleset, ro_dir, read_only_dir_access())?;
    }

    ruleset = add_path_rule(ruleset, &config.scratch_dir, scratch_dir_access())?;
    ruleset = add_path_rule(ruleset, &config.events_dir, events_append_dir_access())?;

    if config.allow_nvidia_devices {
        let dev_access = nvidia_device_access();
        for dev_str in ALLOWED_NVIDIA_DEVICES {
            let dev_path = Path::new(dev_str);
            if dev_path.exists() {
                ruleset = add_path_rule(ruleset, dev_path, dev_access)?;
            }
        }
    }

    // Notice: ZERO `NetPort` rules are added -> TCP bind/connect are default-denied by Landlock.
    Ok(ruleset)
}

/// Explicitly sets `PR_SET_NO_NEW_PRIVS` and enforces the configured Landlock ruleset on the
/// calling thread.
pub fn apply_landlock(config: &LandlockConfig) -> Result<LandlockReport, LandlockSandboxError> {
    set_no_new_privs()?;
    let ruleset = build_landlock_ruleset(config)?;
    let status = ruleset.restrict_self()?;
    let report = status_to_report(&status);
    if config.require_enforced && status.ruleset == RulesetStatus::NotEnforced {
        return Err(LandlockSandboxError::InsufficientEnforcement {
            status: format!("{status:?}"),
        });
    }
    Ok(report)
}

/// Converts a [`RestrictionStatus`] into a serializable [`LandlockReport`].
pub fn status_to_report(status: &RestrictionStatus) -> LandlockReport {
    let effective_abi = match status.landlock {
        LandlockStatus::Available { effective_abi, .. } => format!("{effective_abi:?}"),
        LandlockStatus::NotEnabled => "NotEnabled".to_string(),
        LandlockStatus::NotImplemented => "NotImplemented".to_string(),
    };
    LandlockReport {
        ruleset_status: format!("{:?}", status.ruleset),
        no_new_privs: status.no_new_privs,
        kernel_abi_version: probe_kernel_landlock_abi(),
        effective_abi,
        fully_enforced: status.ruleset == RulesetStatus::FullyEnforced,
    }
}

fn add_path_rule(
    ruleset: RulesetCreated,
    path: &Path,
    access: BitFlags<AccessFs>,
) -> Result<RulesetCreated, LandlockSandboxError> {
    let fd = PathFd::new(path).map_err(|source| LandlockSandboxError::PathFd {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(ruleset.add_rule(PathBeneath::new(fd, access))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_supports_landlock_abi_v5_or_higher() {
        let abi = probe_kernel_landlock_abi().expect("Linux 6.18.65 must expose Landlock ABI");
        assert!(
            abi >= 5,
            "expected Landlock ABI >= 5 on Linux 6.18.65, got {abi}"
        );
    }

    #[test]
    fn system_lib_dirs_are_resolved_and_deduplicated() {
        let base = std::env::temp_dir().join(format!("cradle_ll_libs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let real = base.join("usr_lib");
        std::fs::create_dir_all(&real).unwrap();
        std::os::unix::fs::symlink(&real, base.join("lib64")).unwrap();
        std::fs::write(base.join("not_a_dir"), b"").unwrap();
        let candidates = [
            real.clone(),
            base.join("lib64"),
            base.join("missing"),
            base.join("not_a_dir"),
        ];
        let candidates: Vec<&str> = candidates.iter().map(|p| p.to_str().unwrap()).collect();

        let dirs = existing_system_lib_dirs(&candidates);
        assert_eq!(dirs, vec![std::fs::canonicalize(&real).unwrap()]);
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn builds_ruleset_for_temp_sandbox_dirs() {
        let base = std::env::temp_dir().join(format!("cradle_ll_unit_{}", std::process::id()));
        let baseline = base.join("baseline");
        let scratch = base.join("scratch");
        let events = base.join("events");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&baseline).unwrap();
        std::fs::create_dir_all(&scratch).unwrap();
        std::fs::create_dir_all(&events).unwrap();

        let cfg = LandlockConfig::new(baseline, scratch, events).with_nvidia_devices(true);
        let ruleset = build_landlock_ruleset(&cfg).expect("building Landlock ruleset must succeed");
        drop(ruleset);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn access_masks_enforce_least_privilege() {
        assert!(!read_only_dir_access().contains(AccessFs::WriteFile));
        assert!(!read_only_dir_access().contains(AccessFs::Execute));
        assert!(!scratch_dir_access().contains(AccessFs::Execute));
        assert!(!scratch_dir_access().contains(AccessFs::IoctlDev));
        assert!(!events_append_dir_access().contains(AccessFs::Truncate));
        assert!(!events_append_dir_access().contains(AccessFs::RemoveFile));
        assert!(!events_append_dir_access().contains(AccessFs::Execute));
        assert!(nvidia_device_access().contains(AccessFs::IoctlDev));
        assert!(!nvidia_device_access().contains(AccessFs::ReadDir));
    }
}
