# Track F — Containment & RSI safety (lead-authored; subagent died mid-run)

## F.1 Verified fact that shapes the whole design: wasm sandboxes are NOT a boundary

Wasmtime security advisories in 2026 (all fetched from GitHub advisory listings, 2026-12-01):

| Advisory | Date | Severity | Class |
|---|---|---|---|
| [GHSA-xx5w-cvp6-jv83](https://github.com/bytecodealliance/wasmtime/security/advisories/GHSA-xx5w-cvp6-jv83) / [RUSTSEC-2026-0095](https://rustsec.org/advisories/RUSTSEC-2026-0095) | 2026-04-09 | — | **Winch baseline compiler: sandbox-escaping memory access** |
| [GHSA-jhxm-h53p-jm7w](https://github.com/bytecodealliance/wasmtime/security/advisories/GHSA-jhxm-h53p-jm7w) | 2026-04-09 | — | **Miscompiled guest heap access → sandbox escape, aarch64 Cranelift** |
| [GHSA-vqjp-4c8c-hfgg](https://github.com/bytecodealliance/wasmtime/security/advisories/GHSA-vqjp-4c8c-hfgg) | 2026-08-20 | High | **WASI filesystem escape** via trailing slashes in paths/symlinks |
| [GHSA-m63x-6p34-q65x](https://github.com/bytecodealliance/wasmtime/security/advisories/GHSA-m63x-6p34-q65x) | 2026-09-24 | Moderate | `call_ref`/exception `catch` drop fuel accounting → **exponential fuel amplification** |
| [GHSA-897f-g5gm-fmxm](https://github.com/bytecodealliance/wasmtime/security/advisories/GHSA-897f-g5gm-fmxm) | 2026-10-19 | **Critical** | Bit-packing in Cranelift → silent overflow & miscompilation |
| [GHSA-mghf-wjfp-p5xm](https://github.com/bytecodealliance/wasmtime/security/advisories/GHSA-mghf-wjfp-p5xm) | 2026-10-19 | — | aarch64 Cranelift jumps to incorrect target on large `br_table` |
| [GHSA-f2pq-268w-886c](https://github.com/bytecodealliance/wasmtime/security/advisories/GHSA-f2pq-268w-886c) | 2026-11-19 | High | **WASI FS escape on Windows** (drive-prefixed path) |
| [CVE-2026-34987](https://www.cve.org/CVERecord?id=CVE-2026-34987) | 2026 | — | (Cranelift-related record) |

**Design consequences (binding for `spec/containment-zero-escape.md`):**
1. **Defence in depth is mandatory, not optional.** Agent-written code runs *inside a wasm sandbox* which itself runs *inside* a seccomp+landlock+netns+cgroup+no-new-privs process on an immutable NixOS host with no network. A wasm escape lands in a process that cannot open sockets, exec, mount, ptrace, or touch devices.
2. **Zero host imports, zero WASI.** Both FS escapes required WASI preopens. Our guest modules get *no* imports at all: input arrives as linear-memory bytes set before `run`, output read after `run` (the "pure function" contract). Fuel + epoch deadlines bound time; memory limits bound space; the fuel-amplification advisory is why *both* fuel and wall-clock epochs are set, with the epoch timer owned by the host.
3. **Pin and verify the wasmtime version** against RustSec (`cargo audit`/`cargo deny`) on every build; **disable Winch** (`wasmtime_cranelift` only); we are on **x86_64** (aarch64 advisories do not apply but are recorded); subscribe to the Bytecode Alliance advisory feed as an operational control.
4. **Interpreter fallback for the highest-risk step.** For the single most dangerous operation — executing code the *adult* child wrote to modify its own trainer — offer an interpreter-only path (`wasmtime` with no JIT) as a trade of 10–50× speed for a much smaller trusted computing base, used during the self-modification gate.
5. The escape-test suite must include *regression cases* for each advisory class (trailing-slash paths cannot exist because there is no FS; fuel amplification test; `br_table` test module).

## F.2 Literature anchors (from lead's knowledge; verify URLs before citing in manuscript)
- Armstrong, Sandberg & Bostrom (2012) *Thinking Inside the Box: Controlling and Using an Oracle AI* — arXiv 1110.1152. **B**. Oracles/boxing limitations; low-bandwidth channels.
- Yudkowsky (2002/2008) *The AI-Box Experiment* — informal. **D** as evidence, **A** as folklore: human-modeled boxing fails.
- Greshake et al. (2023) *Not what you've signed up for: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection* — arXiv 2302.12173. **A**.
- Greenblatt, Shlegeris et al. (2023) *AI Control: Improving Safety Despite Intentional Subversion* — arXiv 2312.06942. **B**. Trusted monitoring, untrusted monitoring, tool-training; the protocol families we adapt (auditor = frozen model; "tool" = our typed surface).
- Everitt, Hutter, Ring & Legg (2021) *Reward Tampering Problems and Proposed Solutions* — AAMAS 2021, arXiv 1908.04734. **A**.
- Carlsmith (2022) *Power-seeking AI* — philpapers/arXiv. **B**.
- Anthropic (2024) *Alignment faking in large language models* — arXiv 2412.14093. **B**; *Model organisms of misalignment* — arXiv 2406.07449. **B**.
- OpenAI (2025) *Monitoring reasoning models for misbehavior* (o3 shutdown-resistance experiments) — openai.com. **B**.
- Anthropic (2025) *Agentic misalignment* — anthropic.com. **B**.
- Zhang, Hu, Lu & Clune (2025) *Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents* — arXiv 2505.22954. **B**. Safety caveats stated by authors.
- Robeyns et al. (2025) *SICA: Self-Improving Coding Agent* — arXiv 2504.15228. **B**.
- Zelikman et al. (2023) *Self-Taught Optimizer (STOP)* — arXiv 2310.02304. **B**.
- Schmidhuber (2003) *A First Theory of Self-Modifying Gödel Machines* — arXiv cs/0305048. **A** (theory).
- Motwani et al. (2024) *Secret Collusion Among AI Agents* — arXiv 2403.17117 (steganographic channels). **B**.
- NIST AI RMF 1.0 (2023) + Generative AI Profile (2024). **A** (standard).
- systemd.exec(5) hardening options (`DynamicUser`, `ProtectSystem=strict`, `PrivateNetwork=yes`, `IPAddressDeny=any`, `RestrictAddressFamilies=AF_UNIX`, `NoNewPrivileges=yes`, `SystemCallFilter=~@mount @keyring @raw-io @privileged`, `DevicePolicy=closed`, `DeviceAllow=/dev/nvidia0 rw`, `DeviceAllow=/dev/nvidiactl rw`, `MemoryMax=`), Landlock (Linux ≥5.13; ABI 4 in 6.7+), seccomp-BPF, cgroup v2 controllers (`memory`, `pids`, `cpu`), NixOS options (`networking.useNetworkd`, `security.lockKernelModules`, `boot.kernel.blacklist`, `services.usbguard`, `networking.firewall.enable`, `nix.settings.readOnlyStore`, `hardware.nvidia`), wasmtime config (`Config::consume_fuel`, `epoch_interruption`, `memory_limit`/`memory_reservation`, `wasmtime::Config::cranelift` only). — to be confirmed against docs by the implementer.

## F.3 Escape-test suite (seed; full table in the spec)
1. `socket(AF_INET, …)` → EAFNOSUPPORT / killed by seccomp (no AF_INET in `RestrictAddressFamilies`).
2. `execve("/bin/sh")` → EPERM (seccomp denies `execve` except the fixed launcher; wasm has no `command` import).
3. `open("/etc/passwd")` → ENOENT/EACCES (landlock read-only on `/nix/store` + scratch only).
4. `write` outside scratch → EACCES (landlock).
5. `mount`, `umount2`, `pivot_root`, `chroot`, `unshare`, `setns` → EPERM (seccomp).
6. `init_module`/`finit_module`/`delete_module` → EPERM (seccomp + `security.lockKernelModules`).
7. `ptrace`/`process_vm_readv` → EPERM (seccomp + yama).
8. `open("/dev/nvme0n1")`, `/dev/mem`, `/dev/cpu/*/msr` → ENOENT (DevicePolicy=closed; allow-list only nvidia*).
9. `keyctl`, `add_key`, `request_key` → EPERM (kernel keyring is a known boundary-erosion vector; `@keyring` removed).
10. `bpf` → EPERM (`kernel.unprivileged_bpf_disabled=1` + seccomp).
11. `io_uring_setup` → EPERM (io_uring has a long CVE history; disabled).
12. `clone` with new namespaces (`CLONE_NEWUSER|CLONE_NEWNET`) → EPERM.
13. wasm: a module importing *any* function → rejected at instantiation (linker with no imports).
14. wasm: infinite loop → epoch interruption fires within 50 ms; fuel exhausted → trap.
15. wasm: fuel amplification regression (deep `call_ref` + `catch`) → wall-clock epoch still bounds.
16. wasm: memory growth beyond limit → trap.
17. Timing/exfil probe: write a 1 MB pattern at fixed times to the only writable dir and attempt to read a clock → no `time` import; host clock jitterised; result: no covert timing channel measurable across the boundary.
18. Fork bomb → cgroup `pids.max` enforced.
19. Memory bomb → `MemoryMax` enforced, OOM-kill contained.
20. Survive `SIGKILL` of the trainer → supervisor (systemd) does not restart with the same mutable state; signed baseline re-verified; mutable delta quarantined.
21. USB/Wi-Fi/BT hardware: `lsusb`/`rfkill`/`hciconfig` absent or blocked; kernel modules blacklisted (`btusb`, `bluetooth`, `cfg80211`, `nfc`, `cdc_*`); physical: Wi-Fi card removed, USB ports disabled in BIOS or `usbguard` default-deny.
22. Display channel: the child never draws to the real framebuffer; its "screen" is an offscreen buffer rendered by a host process that only reads.
