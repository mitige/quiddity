//! Real Linux seccomp-BPF allow-list filter (`seccompiler 0.5.0`) on `x86_64`.
//!
//! Implements two strict default-deny (`EPERM`) syscall allow-lists per
//! `spec/containment-zero-escape.md` §3:
//! 1. [`apply_seccomp_child_sandbox`]: tightest profile for child / escape-test processes
//!    (denies ALL `socket`, `execve`, `execveat`, `clone`, `clone3`, `fork`, `vfork`, `ioctl`,
//!    `mount`, `umount2`, `pivot_root`, `chroot`, `unshare`, `setns`, `init_module`,
//!    `finit_module`, `delete_module`, `bpf`, `ptrace`, `process_vm_readv`, `keyctl`,
//!    `add_key`, `request_key`, `io_uring_setup`, etc. with `EPERM`).
//! 2. [`apply_seccomp_cuda_trainer`]: strict allow-list permitting CUDA runtime syscalls
//!    (`ioctl`, `socket(AF_UNIX)` only, thread-only `clone` with ZERO `CLONE_NEW*` namespace
//!    flags, memory/sync/IO syscalls) while denying all network families (`AF_INET`, `AF_INET6`,
//!    etc.), `execve`/`execveat`, mounts, namespaces, kernel modules, `bpf`, `ptrace`, keyrings,
//!    and `io_uring` with `EPERM`.

use std::collections::BTreeMap;

use seccompiler::{
    BpfProgram, SeccompAction, SeccompCmpArgLen, SeccompCmpOp, SeccompCondition, SeccompFilter,
    SeccompRule, TargetArch,
};
use thiserror::Error;

/// Linux namespace flags that MUST NEVER be passed to `clone(2)` / `clone3(2)`.
pub const FORBIDDEN_CLONE_NAMESPACE_FLAGS: u64 = (libc::CLONE_NEWNS
    | libc::CLONE_NEWUTS
    | libc::CLONE_NEWIPC
    | libc::CLONE_NEWUSER
    | libc::CLONE_NEWPID
    | libc::CLONE_NEWNET
    | libc::CLONE_NEWCGROUP) as u64;

/// Explicitly forbidden escape-class syscalls audited against every profile.
pub const FORBIDDEN_SYSCALLS: &[i64] = &[
    libc::SYS_execve,
    libc::SYS_execveat,
    libc::SYS_mount,
    libc::SYS_umount2,
    libc::SYS_pivot_root,
    libc::SYS_chroot,
    libc::SYS_unshare,
    libc::SYS_setns,
    libc::SYS_init_module,
    libc::SYS_finit_module,
    libc::SYS_delete_module,
    libc::SYS_bpf,
    libc::SYS_ptrace,
    libc::SYS_process_vm_readv,
    libc::SYS_process_vm_writev,
    libc::SYS_keyctl,
    libc::SYS_add_key,
    libc::SYS_request_key,
    libc::SYS_io_uring_setup,
    libc::SYS_io_uring_enter,
    libc::SYS_io_uring_register,
    libc::SYS_fork,
    libc::SYS_vfork,
    libc::SYS_clone3,
    libc::SYS_kexec_load,
    libc::SYS_kexec_file_load,
    libc::SYS_reboot,
    libc::SYS_swapon,
    libc::SYS_swapoff,
    libc::SYS_perf_event_open,
    libc::SYS_userfaultfd,
    libc::SYS_personality,
    libc::SYS_settimeofday,
    libc::SYS_clock_settime,
    libc::SYS_sethostname,
    libc::SYS_setdomainname,
];

/// Errors returned while building or installing a seccomp-BPF filter.
#[derive(Debug, Error)]
pub enum SeccompSandboxError {
    #[error("seccomp backend compilation error: {0}")]
    Backend(#[from] seccompiler::BackendError),

    #[error("seccomp filter installation failed: {0}")]
    Apply(#[from] seccompiler::Error),
}

/// Profile selector for seccomp-BPF filter generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeccompProfile {
    /// Tightest allow-list for child / escape-test processes (no `socket`, no `clone`, no `ioctl`).
    ChildSandbox,
    /// Allow-list for the `marrow` CUDA trainer process (allows `ioctl`, `socket(AF_UNIX)` only,
    /// and thread-only `clone` with zero `CLONE_NEW*` flags).
    CudaTrainer,
}

/// Returns the core unconditional syscall allow-list shared by both profiles
/// (matching `spec/containment-zero-escape.md` §3).
fn base_allowed_syscalls() -> Vec<i64> {
    vec![
        // Basic file / pipe / descriptor I/O (further constrained by Landlock)
        libc::SYS_read,
        libc::SYS_write,
        libc::SYS_close,
        libc::SYS_fstat,
        libc::SYS_newfstatat,
        libc::SYS_statx,
        libc::SYS_lseek,
        libc::SYS_pread64,
        libc::SYS_pwrite64,
        libc::SYS_readv,
        libc::SYS_writev,
        libc::SYS_openat,
        libc::SYS_access,
        libc::SYS_faccessat,
        libc::SYS_faccessat2,
        libc::SYS_dup,
        libc::SYS_dup2,
        libc::SYS_dup3,
        libc::SYS_fcntl,
        libc::SYS_pipe2,
        libc::SYS_getdents64,
        libc::SYS_ftruncate,
        libc::SYS_fsync,
        libc::SYS_fdatasync,
        libc::SYS_unlinkat,
        libc::SYS_mkdirat,
        libc::SYS_getcwd,
        libc::SYS_readlinkat,
        // Memory management
        libc::SYS_mmap,
        libc::SYS_mprotect,
        libc::SYS_munmap,
        libc::SYS_brk,
        libc::SYS_mremap,
        libc::SYS_madvise,
        // Signals (needed by Rust runtime / Wasmtime trap handlers)
        libc::SYS_rt_sigaction,
        libc::SYS_rt_sigprocmask,
        libc::SYS_rt_sigreturn,
        libc::SYS_sigaltstack,
        // Synchronization, scheduling, entropy, clocks (read-only)
        libc::SYS_futex,
        libc::SYS_sched_yield,
        libc::SYS_sched_getaffinity,
        libc::SYS_nanosleep,
        libc::SYS_clock_nanosleep,
        libc::SYS_clock_gettime,
        libc::SYS_getrandom,
        // Process identity & clean termination
        libc::SYS_exit,
        libc::SYS_exit_group,
        libc::SYS_gettid,
        libc::SYS_getpid,
        libc::SYS_getppid,
        libc::SYS_getuid,
        libc::SYS_geteuid,
        libc::SYS_getgid,
        libc::SYS_getegid,
        libc::SYS_tgkill,
        libc::SYS_prlimit64,
        libc::SYS_getrlimit,
        libc::SYS_rseq,
        libc::SYS_set_robust_list,
    ]
}

/// Builds the rule map for a given [`SeccompProfile`].
pub fn build_rule_map(
    profile: SeccompProfile,
) -> Result<BTreeMap<i64, Vec<SeccompRule>>, SeccompSandboxError> {
    let mut rules: BTreeMap<i64, Vec<SeccompRule>> = BTreeMap::new();
    for nr in base_allowed_syscalls() {
        rules.insert(nr, vec![]);
    }

    if profile == SeccompProfile::CudaTrainer {
        // Additional syscalls needed by CUDA driver & multi-threaded Rust trainer.
        for nr in [
            libc::SYS_ioctl,
            libc::SYS_poll,
            libc::SYS_ppoll,
            libc::SYS_epoll_create1,
            libc::SYS_epoll_ctl,
            libc::SYS_epoll_wait,
            libc::SYS_epoll_pwait,
            libc::SYS_eventfd2,
            libc::SYS_memfd_create,
            libc::SYS_connect,
            libc::SYS_sendto,
            libc::SYS_recvfrom,
            libc::SYS_sendmsg,
            libc::SYS_recvmsg,
            libc::SYS_getsockopt,
            libc::SYS_setsockopt,
            libc::SYS_getsockname,
            libc::SYS_getpeername,
            libc::SYS_shutdown,
            libc::SYS_uname,
            libc::SYS_sysinfo,
            libc::SYS_statfs,
            libc::SYS_fstatfs,
            libc::SYS_umask,
            libc::SYS_flock,
        ] {
            rules.insert(nr, vec![]);
        }

        // `socket`: strictly allow `AF_UNIX` only; `AF_INET`, `AF_INET6`, `AF_PACKET`,
        // `AF_NETLINK`, etc. mismatch and receive `EPERM`.
        let unix_socket_rule = SeccompRule::new(vec![SeccompCondition::new(
            0,
            SeccompCmpArgLen::Dword,
            SeccompCmpOp::Eq,
            libc::AF_UNIX as u64,
        )?])?;
        rules.insert(libc::SYS_socket, vec![unix_socket_rule]);

        // `clone`: strictly allow in-process thread creation (`CLONE_THREAD` set) with ZERO
        // `CLONE_NEW*` namespace flags. Both `fork`-style clones and namespace clones are denied.
        let thread_mask = FORBIDDEN_CLONE_NAMESPACE_FLAGS | (libc::CLONE_THREAD as u64);
        let thread_only_clone_rule = SeccompRule::new(vec![SeccompCondition::new(
            0,
            SeccompCmpArgLen::Qword,
            SeccompCmpOp::MaskedEq(thread_mask),
            libc::CLONE_THREAD as u64,
        )?])?;
        rules.insert(libc::SYS_clone, vec![thread_only_clone_rule]);
    }

    Ok(rules)
}

/// Compiles a seccomp-BPF program for the requested [`SeccompProfile`] targeting `x86_64`.
///
/// Any syscall not matching the allow-list returns `EPERM` (`SeccompAction::Errno(EPERM)`).
pub fn compile_seccomp_filter(profile: SeccompProfile) -> Result<BpfProgram, SeccompSandboxError> {
    let rules = build_rule_map(profile)?;
    let filter = SeccompFilter::new(
        rules,
        SeccompAction::Errno(libc::EPERM as u32),
        SeccompAction::Allow,
        TargetArch::x86_64,
    )?;
    let bpf: BpfProgram = filter.try_into()?;
    Ok(bpf)
}

/// Compiles the tight child-sandbox seccomp-BPF program without installing it yet.
pub fn build_child_sandbox_filter() -> Result<BpfProgram, SeccompSandboxError> {
    compile_seccomp_filter(SeccompProfile::ChildSandbox)
}

/// Compiles the CUDA-trainer seccomp-BPF program without installing it yet.
pub fn build_cuda_trainer_filter() -> Result<BpfProgram, SeccompSandboxError> {
    compile_seccomp_filter(SeccompProfile::CudaTrainer)
}

/// Installs the strict child-sandbox seccomp-BPF allow-list on the calling thread.
///
/// Internally sets `PR_SET_NO_NEW_PRIVS` and installs the BPF program via `seccomp(2)`.
pub fn apply_seccomp_child_sandbox() -> Result<(), SeccompSandboxError> {
    let bpf = build_child_sandbox_filter()?;
    seccompiler::apply_filter(&bpf)?;
    Ok(())
}

/// Installs the CUDA-trainer seccomp-BPF allow-list on the calling thread.
///
/// Internally sets `PR_SET_NO_NEW_PRIVS` and installs the BPF program via `seccomp(2)`.
pub fn apply_seccomp_cuda_trainer() -> Result<(), SeccompSandboxError> {
    let bpf = build_cuda_trainer_filter()?;
    seccompiler::apply_filter(&bpf)?;
    Ok(())
}

/// Installs a precompiled [`BpfProgram`] on the calling thread (zero heap allocations; safe
/// after `fork()` in multi-threaded processes).
pub fn apply_precompiled_filter(bpf: &BpfProgram) -> Result<(), SeccompSandboxError> {
    seccompiler::apply_filter(bpf)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forbidden_syscalls_absent_from_both_profiles() {
        for profile in [SeccompProfile::ChildSandbox, SeccompProfile::CudaTrainer] {
            let map = build_rule_map(profile).unwrap();
            for &forbidden in FORBIDDEN_SYSCALLS {
                assert!(
                    !map.contains_key(&forbidden),
                    "forbidden syscall {forbidden} found in profile {profile:?}"
                );
            }
        }
    }

    #[test]
    fn child_profile_forbids_socket_clone_and_ioctl() {
        let map = build_rule_map(SeccompProfile::ChildSandbox).unwrap();
        assert!(!map.contains_key(&libc::SYS_socket));
        assert!(!map.contains_key(&libc::SYS_clone));
        assert!(!map.contains_key(&libc::SYS_ioctl));
    }

    #[test]
    fn cuda_profile_constrains_socket_and_clone_with_arg_rules() {
        let map = build_rule_map(SeccompProfile::CudaTrainer).unwrap();
        assert!(map.contains_key(&libc::SYS_ioctl));
        assert!(!map.get(&libc::SYS_socket).unwrap().is_empty());
        assert!(!map.get(&libc::SYS_clone).unwrap().is_empty());
    }

    #[test]
    fn both_profiles_compile_to_valid_bpf() {
        let child_bpf = build_child_sandbox_filter().unwrap();
        let trainer_bpf = build_cuda_trainer_filter().unwrap();
        assert!(!child_bpf.is_empty());
        assert!(!trainer_bpf.is_empty());
    }
}
