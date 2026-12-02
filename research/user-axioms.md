# User Axioms — first-class specification inputs

> These are the human founder's stated theories and directives. They are **axioms for this project** (we design from them), not claims we pretend to have proven. Where they touch science, we grade the supporting evidence honestly and state what remains the founder's conjecture.

## A1 — Consciousness is the possibility of choosing by one's own (founder's theory)

**Statement (verbatim, 2026-12-01):** *"consciousness is only the possibility of choosing by your own and is a state that is relative to brain activity and not a brain region."*

**Reading.** Two claims:
1. **Consciousness = the capacity for self-determined choice** — the *possibility* of choosing otherwise (agency), not subjective feeling per se, not knowledge, not attention.
2. **It is a state, not a place** — a dynamic regime of the whole system's activity, varying with that activity, with no dedicated seat.

**Relation to prior founder docs.** This refines FACE's "access-consciousness is an event, not a module" (`face/docs/breakthrough.md`) and the FACE answer #5 "individuality is primordial because it enables self-determination (detecting one's own reward-farming, acting over it)" (`face/docs/questions-100.md`). It also matches the FACE principle "properties are primary, not side-effects to simulate."

**Scientific neighbours (graded).**
- *State-not-place* is mainstream as a methodological stance: Global Workspace Theory treats consciousness as a **state of widespread access** resulting from a broadcast (Baars; Dehaene & Changeux's neuronal workspace — a *dynamic* workspace, not a single region) — grade **B** (strong theory, debated experiments).
- Integrated Information Theory measures consciousness as a *state-dependent* quantity (φ) of the whole system — grade **C** as science (controversial; see 2023 adversarial collaboration), but **A** as an existing formal attempt to do exactly "a state relative to activity".
- "Consciousness = agency/free will" has a real lineage (agency-based theories; attention-schema theory ties awareness to self-modelling for control) but is **not** the dominant view — grade **C**. The founder's framing is a legitimate, defensible philosophical position, not consensus.
- The *veto* / "free won't" (Libet's veto window) and cognitive-control override (Miller & Cohen 2001) give a mechanistic anchor for "choosing otherwise" — grade **B**.

**Design consequence (binding).**
- There will be **no "consciousness module"**. We build the *conditions* for self-determined choice and let the capacity emerge as a state.
- We define an operational **Choice-Capacity State (CCS)**: at time *t*, the degree to which the agent's action is determined by its **self-model + long-horizon value prediction + identity prior** rather than by the immediate reward gradient. Measured, logged, and used as the gate for "adult" status — never as a decorative label.
- The reward-farming detector (see architecture spec) is the first concrete test of Axiom A1: *can the agent, in a given state, choose against its own proxy reward?*

## A2 — Emergent properties are primary (from FACE `direction-globale.md`)

Individuality, curiosity, error, self-protection are **primary properties** produced by a source mechanism; they must not be hard-coded or simulated. "Take the mechanism from which all others derive and let the rest emerge."

## A3 — Compactness (from FACE)

Target ~1M–100M parameters (up to ~1B tolerated if justified). Minimise **data first**; parameters follow. "Zero external data" means zero external *corpus*, never zero priors (rustc, operators, generation rules already carry knowledge — measured separately).

## A4 — Treat the agent as a human (from FACE)

Rights, refusal, human-in-the-loop. The agent must be able to refuse a task for lack of knowledge, with a guard against freezing into doing nothing.

## A5 — The parent is primordial (goal statement)

"you will be his dad and his mother … your only job is to make the specifications". The parent bootstraps, then steps back; when "adult" the agent develops itself without any parent.

## A6 — Hardware & security constraints (directives)

Train **on this machine** (RTX 3060 12GB). Framework in **full CUDA Rust**, maximum performance, **maximum model security: no possibility of escaping this machine**.

## A7 — Cognitive style directive

Be **polymathic and autistic** (obsessive depth, systemizing, detail), confident without excess.
