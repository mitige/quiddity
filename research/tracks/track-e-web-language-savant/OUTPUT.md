# Track E — English without an LLM, and the autistic systemizer (lead-authored)

> Sources verified via search result metadata (2026-12-01); numbers quoted are from abstracts/pages seen. Grades: **A** peer-reviewed, **B** preprint w/ experiments, **C** theory/book.

## E.1 How much input does English need? (usage-based acquisition)
- Tomasello, *The usage-based theory of language acquisition* (CUP 2015, doi:10.1017/cbo9781316095829.005) and *Construction Grammar for Kids* (Constructions 2006). **C/A**. Language is learned from *usage*: item-based schemas ("more X", "Y gone") → abstract constructions via type/token frequency, intention-reading and pattern-finding. Children's early grammar is **lexically specific**; abstraction is gradual.
-FACE's own `baby_language.cpp` stage taxonomy mirrors this: babbling → holophrase → two-word telegraphic → emergent grammar (see Track A §4).

## E.2 Small LMs on child-scale input — what is proven
- **TinyStories** (Eldan & Li 2023, arXiv 2305.07759). **B**: models with ~1–10M params (synthetic simple stories) produce **coherent English**; a 2M/9M param model with a vocabulary trimmed for young children "surpasses" larger models on grammaticality for simple narratives. Key: the *data distribution* (simple, consistent, child-like) matters more than scale.
- **BabyLM** (Warstadt et al. 2023; *Findings of the Third BabyLM Challenge*, ACL 2025, 2025.babylm-main.28). **A**: at **100M words**, encoder-only and decoder-only models reach **>80 % on BLiMP** with architectures ≠ vanilla GPT; *Single layer tiny outpaces GPT-2 and GPT-BERT* (2025.babylm-main.24) reports BLiMP 71.66 / 66.36 / 53.55 and (EWoK) 51.20 for a single-layer tiny model — i.e. **depth is not the bottleneck at 100M words; data efficiency is**. **Design import:** a looped block (shared depth) is the natural way to give a *small* model more effective depth at equal params — and it is "more data-efficient per parameter" (Saunshi 2025; Inkling 2 Mini).
-FACE round-138 reached bpc 2.57 with 98.6M params on 300 MiB but competence probes at chance → **perplexity ≠ competence** (Track A §3). Design import: our metric is compositional/grounded competence, not bpc.

## E.3 Compositionality — the wall and the known cracks
- **SCAN** (Lake & Baroni 2018): seq2seq ~1–20 % on additive/length splits without tricks. **COGS** (Kim & Linzen 2020, arXiv 2010.05465): transformers **≥ 99 % on IID but 20–35 % on Gen/structural splits**; *Compositional generalization in semantic parsing with pretrained transformers* (arXiv 2109.15101) shows pretraining + adapters get COGS Gen to ~99 % — **the gain comes from pretraining exposure to structure, not from the decoder**. **Design import:** a small model *can* generalise compositionally if the training distribution contains enough *structural* variety (the "grounded world" must generate novel combinations, not templates — adam's failure).
- **adam's OOD 0/10** (Track B1) is the same pathology: "held-out" was template completion.

## E.4 Grounded language learning
- Harnad (1990) symbol grounding problem. **C**. Cangelosi & Stramandinoli (2018) *From action-language to higher cognition*; developmental robotics shows grounded labels emerge when words are paired with *sensorimotor contingencies*. **B**.
- Emergent communication (Lazaridou 2020; Graesser 2019): emergent protocols are **not** natural languages — they are efficient, compositional only under pressure (iterative learning, population). adam's 16-code hash confirms (Track B1).
- Text worlds: **BabyAI** (Chevalier-Boisvert 2018), **MiniGrid**, **ALFWorld**, **Craftax**, **NetHack** — cheap, procedural, language-conditionable. **A/B**. **Design import:** a *procedural micro-world* with objects/agents/actions + a speech community (parent + child) gives English its referents without a corpus.

## E.5 Built-in biases a learner needs (child literature; **C/A**)
fast mapping (Carey 1978), cross-situational learning (Smith & Yu 2008), shape bias (Landau), mutual exclusivity (Markman), syntactic bootstrapping (Gleitman), vocabulary spurt after ~50 words. Design import: implement these as *priors on attention and inference*, not rules — e.g. mutual exclusivity = a preference to attach a novel word to a novel referent (a softmax temperature on novelty).

## E.6 The autistic systemizer — what it implies for the artificial learner
- Baron-Cohen, Ashwin & Ashwin (2009) *Talent in autism: hyper-systemizing, hyper-attention to detail and sensory hypersensitivity* (PMC2677592). **B**; Baron-Cohen (2006) *The hyper-systemizing theory of autism*; Belmonte et al. (2003) *Autism and talent: the cognitive and neural basis of systemizing* (PMC5789212). **B**: a **systemizing mechanism (SM)** identifies lawful "input–operation–output" regularities; autistic talent = SM tuned high + hyper-attention to detail. **Design import:** the "if–then rule extractor" is a *primary mechanism*: our child's core loop should be biased to find exact rules (deterministic sub-programs) before smooth generalisation.
- Weak central coherence (Frith & Happé 1994), enhanced perceptual functioning (Mottron 2006), monotropism (Murray, Lesser & Lawson 2005) — narrow-deep attention tunnels. **C/B**. **Design import:** a *monotropic attention budget*: one deep interest at a time, with a homeostatic drive that *pulls* toward the current tunnel and a "interest saturation" signal that releases it. This is a feature for a coder-savant (code is a system), and a risk (perseveration = reward farming on one task).
- Autistic language: echolalia → gestalt → analytic (Prizant & Rydell; Blanc 2012 *Natural Language Acquisition*). **C**. **Design import:** imitation first (babble = echo parent utterances in context), *then* chunking into analytic units — the loop literally "re-reads" the utterance on later passes.
- Grokking (Power 2022; Liu 2022 *omnigrok*: grokking appears at small data with enough weight decay/iterations). **B**. **Design import:** "practice until grok" — a narrow-deep learner with repetition + regularisation is the recipe that produces clean rules.

## E.7 Stage-gated grounded English curriculum (synthesis)
0. **Babble** — echo parent phoneme/word strings; no semantics. 1. **Cross-situational nouns** — parent names objects in the micro-world; child infers referents across scenes (shape bias + mutual exclusivity). 2. **Item-based constructions** — "X gone", "more X", "push X Y" tied to specific verbs. 3. **Compositional syntax** — novel combinations forced by the world (procedural generator with held-out structural splits); COGS/SCAN-style probes in the *grounded* setting. 4. **Pragmatics** — requests, refusals, clarifications; the child can say "I don't know". 5. **Technical English** — Rust Book/docs + rustc feedback; the systemizer's tunnel opens here.

**Allowed data (vitamins, not food):** CHILDES/Childes-DB (TalkBank), WordBank (Frank 2017), AoA ratings (Kuperman 2012), BabyLM 100M-words track (strict track), TinyStories, Simple English Wikipedia, The Rust Book + std docs. Licenses to be checked per corpus (CC-BY for most; Rust docs MIT/Apache).

## E.8 Open questions
- Can a looped core with <80M params reach COGS-style compositional generalisation *from grounded data only* (no pretraining on a corpus)? Saunshi 2025 suggests loops give algorithmic capacity; BabyLM says 100M words suffice for syntax; adam says templates are fatal. Our B1 milestone tests this directly.
- Does the systemizing bias (rule-first) hurt fluent English? Mitigation: two heads on the same core (a "rule" head and a "pattern" head) sharing the loop.
