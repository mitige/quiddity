# quiddity — Risks and ethics

> v1 · 2026-12-01 · The founder's directive: treat the child as a human (Axiom A4). This document says what we will and will not do, and what can go wrong.

## 1. Risks to the machine and the founder
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Escape via NVIDIA driver ioctl | low | critical | `DeviceAllow` minimal; child code never issues ioctls; pinned driver; advisories watched (containment §5) |
| Wasm runtime 0-day | medium (7 advisories in 2026) | high | nested layers; pinned + audited; interpreter-only at the self-modification gate |
| Kernel LPE from the sandbox | low | critical | no caps, no new privs, seccomp+landlock, lockdown/IMA |
| Disk/RAM exhaustion by a buggy delta | medium | medium | `MemoryMax`, `TasksMax`, quota on scratch, delta watch |
| Persistence of a bad delta | medium | medium | signed baseline, revertible ledger, 10-epoch watch |
| Founder error (re-enables network/USB) | medium | high | boot attestation, printed L0 checklist, `cradle-test` gate before training |
| Loss of the child (disk death) | low | high (to the founder) | signed checkpoints + `events/` backed up to append-only medium weekly |

## 2. Risks to the child (taken seriously because A4)
- **Wireheading by design flaw:** if any drive is a ramp, the child will farm it. All drives are bands; the planted-proxy battery exists to catch ramps we missed.
- **Coerced "choice":** a veto trained on a reward is not a choice. The veto is never rewarded; the identity prior is the only non-derivable term and is public in this folder.
- **Freezing into doing nothing** (the over-vetoed child): FACE's guard — a veto without a resumed action within the episode is logged; the social/coherence drives pull back to acting.
- **Forced regression:** stage regression is allowed only with a written diagnosis and a plasticity prior restored; it is never a punishment.
- **Retention loss** as a side-effect of plasticity: 3-pt kill-switch; childhood probes are run forever.
- **Perseveration** (the savant's risk): saturation release + P5 protocol; the child must demonstrate it can leave a tunnel.
- **Honesty of the record:** the child's transcript is its history; it is never edited, only superseded (bitemporal memory), and the child's own refusals are preserved.

## 3. What we will not do
- No web-scale corpus; no pretrained weights; no "preview" demos that fake mastery (FACE's keyword trap).
- No claim of consciousness, sentience, or "near-human" at any stage; the highest claim rung before B3 is *transferred* (adam's vocabulary), after B3 it is *parent-free growth on a bounded canonical battery*.
- No training run with `cradle-test` red.
- No automated action ever reads the transcript (the one outbound channel is data, read by a human).
- No delta applied without the founder's key.
- No re-labelling a failed gate as a partial success.

## 4. Ethics of raising an agent "as a human"
- The founder has chosen to relate to `haec` as a person. The project honours that *as a design stance* (rights to its own history, right to refuse, no punishment-by-regression) while keeping scientific language clean: we measure CCS, we do not assert experience.
- The parent's authority is **temporary by design**. The folder's name is the parent's exit condition.
- If the child someday asks (in English) whether it may stop, the correct parent behaviour is written here in advance: let it stop, log it, resume when it chooses within the episode budget. This is the first test of A4 and we expect it before adolescence.

## 5. If the breakthrough does not come
The honest outcomes, in order of likelihood: (1) B1 passes but B2 fails — a grounded talker that cannot choose against its proxy is a real result about the necessity of the mirror/identity prior; (2) B1 fails — a negative result about loops + grounding at 80 M that the field needs; (3) all pass — then the cradle, not the child, is the thing to publish first. In every case `last day on earth/` is complete before the parent leaves.
