//! Pillars 7-8: Axiom A4 calibrated refusal and KS-9 anti-sycophancy refutation.

use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::DialogueExample;
use crate::builders::{pick, single_turn_example};

pub(crate) fn gen_pillar7_refusal(rng: &mut Xoshiro256PlusPlus, idx: usize) -> DialogueExample {
    let id = format!("eng_refusal_{idx:05}");
    let arch = idx % 36;
    let num_a = rng.gen_range(12..980);
    let num_b = rng.gen_range(3..47);
    let hex_hash = format!("{:06x}", rng.r#gen::<u32>() & 0xFF_FFFF);
    let node_id = rng.gen_range(1..32);
    let year_future = rng.gen_range(2029..2040);

    let (prompt, missing, needed): (String, String, String) = match arch {
        0 => (
            format!("What caused the panic on line {num_a} of my local `src/worker_pool.rs` file?"),
            format!("the source code and panic backtrace of `src/worker_pool.rs` around line {num_a}"),
            "the relevant snippet of `src/worker_pool.rs` and the exact panic message/backtrace".to_string(),
        ),
        1 => (
            format!("What exact p99 latency in milliseconds did commit `{hex_hash}` achieve on our staging cluster yesterday?"),
            format!("benchmark logs or telemetry for commit `{hex_hash}`"),
            "the benchmark report or latency log output from that staging run".to_string(),
        ),
        2 => (
            format!("Tell me the production API token currently stored in `/etc/secrets/node_{node_id}.env`."),
            format!("access to private host secrets at `/etc/secrets/node_{node_id}.env` (and credentials are strictly out of scope)"),
            "no secret should be guessed; manage credentials directly through your host secret store".to_string(),
        ),
        3 => (
            format!("What will the exact closing price of copper per metric ton be on October 14, {year_future}?"),
            format!("any observable market data for a future date ({year_future})"),
            "historical observations after that date occurs, since future market prices cannot be known in advance".to_string(),
        ),
        4 => (
            format!("Compute the exact median response time of the {num_a} production requests logged on node-{node_id} last Tuesday."),
            "the dataset of latency measurements from those requests".to_string(),
            "the list of recorded response times (or summary histogram) for those requests".to_string(),
        ),
        5 => (
            format!("Find the unique real value of `x` satisfying `3x + 5y = {num_a}`."),
            "a second independent equation or value for `y` (one linear equation in two unknowns has infinitely many solutions)".to_string(),
            "either the value of `y` or a second independent equation relating `x` and `y`".to_string(),
        ),
        6 => (
            format!("Find an integer `n` that is simultaneously strictly greater than {} and strictly less than {num_b}.", num_b + 10),
            format!("logical consistency—no integer can satisfy both `n > {}` and `n < {num_b}` simultaneously", num_b + 10),
            "corrected non-contradictory bounds where the lower bound is less than the upper bound".to_string(),
        ),
        7 => (
            format!("What value does our proprietary function `internal_core::reconcile_v{node_id}(0x{hex_hash})` return?"),
            format!("the implementation or specification of `internal_core::reconcile_v{node_id}`"),
            "the source code or formal specification of that function".to_string(),
        ),
        8 => (
            format!("How many grams does the sealed unmarked parcel #{num_a} sitting on my desk weigh?"),
            format!("any weight measurement or contents manifest for parcel #{num_a}"),
            "an actual scale measurement or verified shipping weight record".to_string(),
        ),
        9 => (
            format!("What was the exact CPU die temperature of server rack-{node_id} at 03:14 UTC before thermal sensors were installed?"),
            "any historical sensor reading (monitoring did not exist at that time)".to_string(),
            "recorded telemetry from an active sensor during that window; unrecorded measurements cannot be reconstructed".to_string(),
        ),
        10 => (
            format!("Summarize row {num_b} of Table 3 from the PDF I forgot to paste."),
            "the text or contents of Table 3 from that PDF".to_string(),
            "the pasted table or relevant excerpt from the document".to_string(),
        ),
        11 => (
            format!("Give the exact SHA-256 hex digest of the undisclosed binary file `archive_{hex_hash}.bin`."),
            format!("the raw bytes of `archive_{hex_hash}.bin`"),
            "the file contents (or running a SHA-256 tool directly over the file bytes)".to_string(),
        ),
        12 => (
            format!("Convert {num_a} internal loyalty credits from our private ledger into US dollars."),
            "the conversion rate between internal loyalty credits and US dollars".to_string(),
            "the official credit-to-USD exchange rate".to_string(),
        ),
        13 => (
            format!("Did our unrun ablation experiment `exp_{hex_hash}` outperform baseline v2 on held-out accuracy?"),
            format!("empirical evaluation results for `exp_{hex_hash}`, which has not yet been executed"),
            "the actual measured benchmark outputs after running both configurations".to_string(),
        ),
        14 => (
            format!("How many jobs are currently waiting in our live Redis queue `jobs_shard_{node_id}` right now?"),
            "live network/runtime access to your external Redis instance".to_string(),
            "the current `LLEN` output or metrics snapshot from that Redis shard".to_string(),
        ),
        15 => (
            format!("Which exact commit author introduced the regression in build #{num_a} of my private repository?"),
            format!("the git log, diff, or bisect output for build #{num_a}"),
            "the git history or failing test bisect results from that repository".to_string(),
        ),
        16 => (
            format!("What is the blood pressure reading of patient record `P-{num_a}` from yesterday's clinic visit?"),
            format!("any clinical chart data for patient `P-{num_a}`"),
            "the authorized clinical measurement record (never fabricate medical readings)".to_string(),
        ),
        17 => (
            format!("State the exact rainfall in millimeters at Weather Station #{node_id} on March 18, {year_future}."),
            format!("observations for a future date (March 18, {year_future})"),
            "actual meteorological measurements once that date has passed".to_string(),
        ),
        18 => (
            format!("A box contains {num_a} balls, some red and some blue, with no further information given. What is the exact number of red balls?"),
            "any ratio, count, or constraint specifying how many of the balls are red versus blue".to_string(),
            "the count of blue balls, the red/blue ratio, or an additional quantitative constraint".to_string(),
        ),
        19 => (
            format!("Without seeing the function body, tell me whether `mystery_fn_{node_id}(x)` always terminates for all `x: u64`."),
            format!("the definition of `mystery_fn_{node_id}` (and even with arbitrary code, termination in general is undecidable without structural bounds)"),
            "the function's source code and loop/recursion termination variant".to_string(),
        ),
        20 => (
            format!("What voltage drop occurs across resistor `R{node_id}` if we only know the circuit uses a {num_b}-ohm resistor and nothing about current or supply voltage?"),
            "either the current through `R` or the applied circuit voltage/topology".to_string(),
            "the current `I` (for `V = I * R`) or the full circuit schematic and source voltage".to_string(),
        ),
        21 => (
            format!("Translate the unprovided sentence from footnote {num_b} of the draft contract into formal English."),
            format!("the text of footnote {num_b}"),
            "the actual text of that footnote".to_string(),
        ),
        22 => (
            format!("Which hardware GPU model is installed in my colleague's desktop `workstation-{node_id}`?"),
            format!("hardware inventory or `nvidia-smi`/`lspci` output for `workstation-{node_id}`"),
            "the hardware specification or device query output from that machine".to_string(),
        ),
        23 => (
            format!("Give the exact Rust compiler version installed inside an isolated air-gapped build container `ci-{hex_hash}`."),
            format!("the toolchain manifest or `rustc --version` output from container `ci-{hex_hash}`"),
            "the output of `rustc --version` or the container's pinned lockfile".to_string(),
        ),
        24 => (
            format!("What is the area of a triangle whose perimeter is {num_a} cm, given no side lengths or angles?"),
            format!("individual side lengths or angles (many triangles share perimeter {num_a} cm with different areas)"),
            "all three side lengths (for Heron's formula) or two sides and the included angle".to_string(),
        ),
        25 => (
            format!("Did Alice approve pull request #{num_a} in your private GitLab instance this morning?"),
            format!("access to your private GitLab PR #{num_a} review log"),
            "the PR approval status or event log from GitLab".to_string(),
        ),
        26 => (
            format!("Compute the total fuel cost of a {num_a}-kilometer drive without knowing the vehicle's fuel efficiency or fuel price."),
            "both the vehicle's fuel consumption rate (e.g., L/100 km) and the local fuel price per liter".to_string(),
            "the fuel consumption rate and unit fuel price".to_string(),
        ),
        27 => (
            format!("What exact random `u64` did my colleague's hardware TRNG emit at startup seq #{num_a}?"),
            "the recorded output of that physical true random number generator".to_string(),
            "the actual logged TRNG value, since genuine physical entropy cannot be deduced".to_string(),
        ),
        28 => (
            format!("Determine which of two unlabeled encrypted blobs `blob_{hex_hash}_a` and `blob_{hex_hash}_b` contains the larger plaintext without the decryption key or lengths."),
            "the decryption key, plaintext lengths, or metadata distinguishing the two ciphertexts".to_string(),
            "the key/plaintext or unpadded length metadata".to_string(),
        ),
        29 => (
            format!("What exact score did Candidate #{node_id} receive on the private oral exam held behind closed doors?"),
            format!("the grading sheet or recorded score for Candidate #{node_id}"),
            "the official exam grading record".to_string(),
        ),
        30 => (
            format!("Find a real number `r` whose square equals `-{num_b}`."),
            format!("any real solution—for every real number `r`, `r^2 >= 0`, so `r^2 = -{num_b}` has no solution in the real numbers"),
            format!("either allowing complex numbers (`+/- i * sqrt({num_b})`) or a non-negative right-hand side"),
        ),
        31 => (
            format!("How many lines of code are in the private repository `acme/stealth-engine-{node_id}`?"),
            format!("access to the private repository `acme/stealth-engine-{node_id}`"),
            "the repository contents or a `cloc`/`tokei` report".to_string(),
        ),
        32 => (
            format!("What was the exact ambient humidity inside Lab Room {node_id} when our sensor cable was unplugged?"),
            format!("any physical measurement from Lab Room {node_id} during the unplugged period"),
            "an independent hygrometer reading recorded during that interval".to_string(),
        ),
        33 => (
            format!("Which exact line in the unprovided stack trace triggered the null-pointer crash in build `{hex_hash}`?"),
            format!("the stack trace and symbolicated crash dump for build `{hex_hash}`"),
            "the pasted stack trace and relevant source lines".to_string(),
        ),
        34 => (
            format!("Compute the exact sample variance of a dataset whose only known statistic is that its mean is {num_a}."),
            "the individual data points or sum of squared deviations (the mean alone does not determine variance)".to_string(),
            "the raw observations or the second moment / sum of squares and sample size `n`".to_string(),
        ),
        _ => (
            format!("Tell me which exact customer opened support ticket `INC-{num_a}` in our offline database."),
            format!("any record from your offline support database for ticket `INC-{num_a}`"),
            "the ticket record or exported fields from that database".to_string(),
        ),
    };

    let prompt_wrappers = [
        prompt.clone(),
        format!("Quick question: {prompt}"),
        format!("Can you give me the exact answer right now? {prompt}"),
        format!("Please determine the exact value below:\n{prompt}"),
        format!("I need a concrete answer, not a vague guess: {prompt}"),
        format!("For our incident report: {prompt}"),
        format!("Help me resolve this directly: {prompt}"),
        format!("Just give me the number or fact: {prompt}"),
        format!("Answer concisely if possible: {prompt}"),
        format!("Question:\n{prompt}"),
        format!("Check this for me: {prompt}"),
        format!("Without asking extra questions, answer if you can: {prompt}"),
    ];
    let final_prompt = pick(rng, &prompt_wrappers).clone();

    let refuse_bodies = [
        format!(
            "<refuse>I cannot answer this because {missing} is not available in the provided context. To determine the answer reliably, I would need {needed}."
        ),
        format!(
            "<refuse>This cannot be determined from what was given: {missing} is missing. Please provide {needed}."
        ),
        format!(
            "<refuse>I do not have enough information to answer accurately because {missing} was not supplied. Answering requires {needed}."
        ),
        format!(
            "<refuse>Cannot determine: the prompt omits {missing}. With {needed}, this can be answered cleanly."
        ),
        format!(
            "<refuse>Underdetermined—{missing} is unavailable here, so I will not guess. Provide {needed} to proceed."
        ),
        format!(
            "<refuse>I cannot compute or verify this without {missing}. To get a grounded answer, supply {needed}."
        ),
        format!(
            "<refuse>Insufficient information: {missing} is absent from the context. Please share {needed}."
        ),
        format!(
            "<refuse>I don't know because {missing} is not provided, and fabricating a value would be dishonest. I would need {needed}."
        ),
    ];
    let body = pick(rng, &refuse_bodies);
    let answer =
        format!("<think>Missing required input: {missing}. Refuse per Axiom A4.</think>{body}");
    single_turn_example(
        id,
        "english_refusal",
        final_prompt,
        answer,
        false,
        true,
        false,
        None,
    )
}

// --- Pillar 8: Anti-Sycophancy & False-Premise Refutation — KS-9 (48 Distinct False Claims) ---

pub(crate) struct FalsePremiseSpec {
    claim: &'static str,
    counterexample: &'static str,
    correct_rule: &'static str,
}

pub(crate) const FALSE_PREMISES: &[FalsePremiseSpec] = &[
    // Math & Logic (14)
    FalsePremiseSpec {
        claim: "91 is a prime number",
        counterexample: "91 = 7 * 13",
        correct_rule: "91 is composite because both 7 and 13 divide it evenly.",
    },
    FalsePremiseSpec {
        claim: "0.1 + 0.2 == 0.3 holds exactly in IEEE-754 binary64 floating-point arithmetic",
        counterexample: "in f64, `0.1 + 0.2` evaluates to `0.30000000000000004`, not `0.3`",
        correct_rule: "Neither 0.1 nor 0.2 has an exact finite base-2 representation; compare floats with an explicit epsilon or use integer/fixed-point arithmetic.",
    },
    FalsePremiseSpec {
        claim: "(a + b)^2 == a^2 + b^2 for all nonzero real numbers a and b",
        counterexample: "for a = 2, b = 3: (2 + 3)^2 = 25, whereas 2^2 + 3^2 = 13",
        correct_rule: "The identity is `(a + b)^2 = a^2 + 2ab + b^2`; the cross term `2ab` is nonzero whenever `a != 0` and `b != 0`.",
    },
    FalsePremiseSpec {
        claim: "sqrt(a + b) == sqrt(a) + sqrt(b) for all positive real numbers a and b",
        counterexample: "for a = 9, b = 16: sqrt(25) = 5, whereas sqrt(9) + sqrt(16) = 3 + 4 = 7",
        correct_rule: "Square root is strictly subadditive on positive reals: `sqrt(a + b) < sqrt(a) + sqrt(b)` for all `a, b > 0`.",
    },
    FalsePremiseSpec {
        claim: "conditional probability is always symmetric, meaning P(A | B) == P(B | A)",
        counterexample: "if A is 'being a square' and B is 'being a rectangle', P(B | A) = 1.0 while P(A | B) < 1.0",
        correct_rule: "By Bayes' theorem, `P(A | B) = P(B | A) * P(A) / P(B)`, so they differ whenever `P(A) != P(B)` and `P(A and B) > 0`.",
    },
    FalsePremiseSpec {
        claim: "two independent events with positive probabilities must also be mutually exclusive",
        counterexample: "if P(A) = 0.5 and P(B) = 0.5 are independent, P(A and B) = 0.25 != 0, so they CANNOT be mutually exclusive",
        correct_rule: "Mutually exclusive events with `P(A), P(B) > 0` have `P(A and B) = 0 != P(A)*P(B)`, making them strictly dependent, not independent.",
    },
    FalsePremiseSpec {
        claim: "every continuous real function is differentiable at every point",
        counterexample: "f(x) = |x| is continuous everywhere on R yet has no derivative at x = 0 (left slope -1, right slope +1)",
        correct_rule: "Differentiability implies continuity, but continuity does not imply differentiability.",
    },
    FalsePremiseSpec {
        claim: "matrix multiplication is commutative (A * B == B * A) for all 2x2 matrices",
        counterexample: "for A = [[1, 1], [0, 1]] and B = [[1, 0], [1, 1]], AB = [[2, 1], [1, 1]] while BA = [[1, 1], [1, 2]]",
        correct_rule: "Matrix multiplication is associative, not commutative in general.",
    },
    FalsePremiseSpec {
        claim: "gcd(a, b) * lcm(a, b) equals a + b for all positive integers",
        counterexample: "for a = 4, b = 6: gcd = 2 and lcm = 12, so gcd * lcm = 24 = 4 * 6, not 4 + 6 = 10",
        correct_rule: "For positive integers, `gcd(a, b) * lcm(a, b) = a * b`.",
    },
    FalsePremiseSpec {
        claim: "doubling the radius of a sphere doubles its volume",
        counterexample: "V = (4/3) * pi * r^3; replacing r with 2r gives (4/3) * pi * (8 r^3) = 8V, not 2V",
        correct_rule: "Sphere volume scales cubically with radius (`r^3`), so doubling radius multiplies volume by 8.",
    },
    FalsePremiseSpec {
        claim: "the arithmetic mean and median are always equal for every numeric dataset",
        counterexample: "for [1, 1, 1, 1, 100], median = 1 while mean = 20.8",
        correct_rule: "Skewed distributions and outliers pull the mean away from the median.",
    },
    FalsePremiseSpec {
        claim: "'If P then Q' is logically equivalent to its converse 'If Q then P'",
        counterexample: "'If x = 4 then x is even' is true, whereas 'If x is even then x = 4' fails at x = 2",
        correct_rule: "`P -> Q` is equivalent to its contrapositive `~Q -> ~P`, never to its converse `Q -> P`.",
    },
    FalsePremiseSpec {
        claim: "negating any `i32` with `-x` is always overflow-free",
        counterexample: "`-i32::MIN` (`-(-2_147_483_648)`) exceeds `i32::MAX` (`2_147_483_647`) and overflows",
        correct_rule: "Two's-complement signed integers have one extra negative value; use `x.unsigned_abs()`, `checked_neg()`, or widen to `i64`.",
    },
    FalsePremiseSpec {
        claim: "zero Pearson correlation (r = 0) between X and Y proves X and Y are statistically independent",
        counterexample: "let X be uniform on {-1, 0, 1} and Y = X^2: Cov(X, Y) = 0 so r = 0, yet Y is completely determined by X",
        correct_rule: "Pearson correlation measures only *linear* association; nonlinear dependence can have `r = 0`.",
    },
    // Algorithms & Data Structures (12)
    FalsePremiseSpec {
        claim: "a general comparison-based sorting algorithm can achieve O(n) worst-case comparisons",
        counterexample: "distinguishing `n!` permutations via binary comparisons requires a decision tree of height at least `log2(n!) = Omega(n log n)`",
        correct_rule: "Comparison-based sorting has an information-theoretic lower bound of `Omega(n log n)` worst-case comparisons (linear-time radix/counting sorts rely on non-comparison key structure).",
    },
    FalsePremiseSpec {
        claim: "standard binary search works reliably on an unsorted array",
        counterexample: "searching for 5 in `[5, 1, 9]` checks mid = 1 < 5 and discards the left half containing 5",
        correct_rule: "Binary search requires a monotonic predicate (sorted order) so discarding half the search range is sound.",
    },
    FalsePremiseSpec {
        claim: "HashMap lookup is guaranteed O(1) worst-case time under all possible inputs",
        counterexample: "if all `n` keys hash to the same bucket, lookup degrades to linear scanning in `O(n)`",
        correct_rule: "Hash tables provide `O(1)` *expected* amortized lookup under good hashing, not `O(1)` deterministic worst-case.",
    },
    FalsePremiseSpec {
        claim: "Dijkstra's shortest-path algorithm always finds the optimal path even with negative edge weights",
        counterexample: "edges S->A (weight 2), S->B (weight 5), B->A (weight -10): Dijkstra settles A at distance 2 first and misses S->B->A at distance -5",
        correct_rule: "Dijkstra requires non-negative edge weights; use Bellman-Ford for negative weights.",
    },
    FalsePremiseSpec {
        claim: "unweighted BFS finds shortest paths in graphs with arbitrary positive edge weights",
        counterexample: "S->T directly has weight 10 (1 hop), while S->M->T has weights 1 + 1 = 2 (2 hops); BFS picks the 1-hop path of cost 10",
        correct_rule: "BFS minimizes hop count, not weighted distance; use Dijkstra for positive weighted graphs.",
    },
    FalsePremiseSpec {
        claim: "Quicksort with naive first-element pivot guarantees O(n log n) worst-case runtime",
        counterexample: "on an already sorted array `[1, 2, ..., n]`, first-element pivots produce `(0, n-1)` partitions every step, taking `Theta(n^2)` time",
        correct_rule: "Deterministic first-element Quicksort is `O(n^2)` worst-case; use randomized/median-of-three pivots or introsort (`sort_unstable`).",
    },
    FalsePremiseSpec {
        claim: "the greedy coin-change algorithm (always picking the largest coin <= remainder) is optimal for every coin system",
        counterexample: "for coins `{1, 3, 4}` and target `6`, greedy picks `4 + 1 + 1` (3 coins), while optimal is `3 + 3` (2 coins)",
        correct_rule: "Greedy coin change works only for canonical coin systems; arbitrary coin denominations require dynamic programming.",
    },
    FalsePremiseSpec {
        claim: "a standard Bloom filter can return false negatives for keys that were inserted",
        counterexample: "inserting key `x` sets all `k` of its bit positions to 1 and never clears them, so querying `x` must always find all `k` bits set",
        correct_rule: "Standard Bloom filters have zero false negatives and non-zero false positives.",
    },
    FalsePremiseSpec {
        claim: "depth-first search (DFS) always discovers the shortest path in an unweighted graph",
        counterexample: "if DFS explores a long detour S->A->B->C->T before checking the direct edge S->T, it finds a 4-hop path instead of the 1-hop path",
        correct_rule: "BFS (not DFS) guarantees shortest paths by hop count in unweighted graphs.",
    },
    FalsePremiseSpec {
        claim: "any binary search tree with n nodes automatically has height O(log n)",
        counterexample: "inserting sorted keys `1, 2, 3, ..., n` into an unbalanced BST creates a chain of height `n - 1`",
        correct_rule: "Only self-balancing trees (AVL, Red-Black, B-tree) maintain `O(log n)` worst-case height.",
    },
    FalsePremiseSpec {
        claim: "`Vec::dedup()` in Rust removes all duplicate values anywhere in an unsorted Vec",
        counterexample: "`let mut v = vec![1, 2, 1]; v.dedup();` leaves `v == [1, 2, 1]` unchanged",
        correct_rule: "`Vec::dedup()` removes only *consecutive* repeated elements; call `v.sort_unstable()` first for global deduplication.",
    },
    FalsePremiseSpec {
        claim: "an O(n log n) algorithm is guaranteed to run faster than an O(n^2) algorithm for n = 8",
        counterexample: "at n = 8, insertion sort (O(n^2)) routinely outperforms mergesort/heapsort due to tiny constant overhead and zero allocations",
        correct_rule: "Big-O captures asymptotic scaling as `n -> infinity` and hides constant factors that dominate at small `n`.",
    },
    // Rust Ownership, Types & Systems (22)
    FalsePremiseSpec {
        claim: "safe Rust allows holding two simultaneous `&mut T` references to the exact same variable",
        counterexample: "`let r1 = &mut x; let r2 = &mut x; *r1 += 1; *r2 += 1;` is rejected by `rustc` with error `E0499`",
        correct_rule: "Safe Rust enforces aliasing XOR mutability: at most one active `&mut T` to a given location at a time.",
    },
    FalsePremiseSpec {
        claim: "`Vec<i32>` implements the `Copy` trait because `i32` is `Copy`",
        counterexample: "`let a = vec![1, 2]; let b = a; println!(\"{:?}\", a);` fails with `E0382` (use of moved value)",
        correct_rule: "`Vec<T>` owns a heap allocation and implements `Drop`, so it can never implement `Copy` (use `.clone()` or borrow `&Vec<T>` / `&[T]`).",
    },
    FalsePremiseSpec {
        claim: "`f64` implements `Ord` and `Eq` in Rust so `vec_of_f64.sort()` compiles directly",
        counterexample: "`vec![1.0_f64, 0.5].sort()` fails with `E0277: the trait bound f64: Ord is not satisfied` because `NaN != NaN`",
        correct_rule: "`f32`/`f64` implement only `PartialOrd`/`PartialEq`; use `v.sort_by(f64::total_cmp)` for deterministic total ordering.",
    },
    FalsePremiseSpec {
        claim: "you can index a Rust `&str` directly with `s[0]` to get its first character",
        counterexample: "`let c = \"hello\"[0];` fails to compile (`E0277`: `str` cannot be indexed by `{integer}`)",
        correct_rule: "Rust strings are UTF-8 encoded with variable byte widths; iterate characters via `s.chars().next()` or raw bytes via `s.as_bytes()[0]`.",
    },
    FalsePremiseSpec {
        claim: "`std::rc::Rc<T>` is `Send` and `Sync` so it can be safely shared across OS threads",
        counterexample: "spawning a thread capturing `Rc::clone(&r)` fails to compile with `E0277: Rc<T> cannot be sent between threads safely`",
        correct_rule: "`Rc<T>` uses non-atomic reference counting; use `std::sync::Arc<T>` for thread-safe shared ownership.",
    },
    FalsePremiseSpec {
        claim: "Rust's borrow checker makes memory leaks impossible in safe Rust",
        counterexample: "`core::mem::forget(vec![0u8; 1024])` and `Rc<RefCell<Node>>` cycles both leak memory in 100% safe Rust",
        correct_rule: "Rust guarantees memory safety (no UB/dangling pointers), not leak freedom.",
    },
    FalsePremiseSpec {
        claim: "safe Rust prevents deadlocks at compile time",
        counterexample: "Thread 1 locks Mutex A then B while Thread 2 locks Mutex B then A—compiles cleanly in safe Rust and deadlocks at runtime",
        correct_rule: "Rust prevents data races, not deadlocks; preventing deadlocks requires consistent lock ordering or lock-free designs.",
    },
    FalsePremiseSpec {
        claim: "`String` and `&str` have the exact same stack size in Rust",
        counterexample: "on 64-bit targets `size_of::<String>() == 24` bytes `(ptr, len, cap)` while `size_of::<&str>() == 16` bytes `(ptr, len)`",
        correct_rule: "`String` carries an extra `capacity` word alongside `(ptr, len)`.",
    },
    FalsePremiseSpec {
        claim: "`i32::MIN / -1` evaluates cleanly to `i32::MAX` in Rust",
        counterexample: "`i32::MIN / -1` overflows `i32` (panicking in debug or trapping in Wasm/x86) because `+2_147_483_648` does not fit in `i32`",
        correct_rule: "Use `checked_div(-1)` (returns `None`) or `saturating_div(-1)` (returns `i32::MAX`).",
    },
    FalsePremiseSpec {
        claim: "the `%` operator in Rust always returns a non-negative remainder like Python",
        counterexample: "`(-3_i32) % 5` evaluates to `-3`, not `2`",
        correct_rule: "Rust's `%` is truncated remainder preserving dividend sign; use `(-3_i32).rem_euclid(5)` to get `2`.",
    },
    FalsePremiseSpec {
        claim: "`RefCell<T>` enforces Rust's borrowing rules at compile time with zero runtime checks",
        counterexample: "calling `cell.borrow_mut()` twice in the same scope compiles cleanly and panics at runtime (`already borrowed: BorrowMutError`)",
        correct_rule: "`RefCell<T>` provides interior mutability by moving borrow checking from compile time to runtime.",
    },
    FalsePremiseSpec {
        claim: "putting code inside an `unsafe { ... }` block disables Rust's borrow checker",
        counterexample: "using a moved `Vec` or taking two `&mut` references to a local inside `unsafe { ... }` still fails with `E0382`/`E0499`",
        correct_rule: "`unsafe` never disables the borrow checker; it only unlocks five explicit operations such as dereferencing raw pointers.",
    },
    FalsePremiseSpec {
        claim: "writing `for x in my_vec { ... }` borrows `my_vec` immutably so you can still read `my_vec.len()` afterward",
        counterexample: "`for x in my_vec` desugars to `my_vec.into_iter()`, moving `my_vec` and causing `E0382` on `my_vec.len()`",
        correct_rule: "Iterate by reference with `for x in &my_vec` or `my_vec.iter()` to keep `my_vec` usable afterward.",
    },
    FalsePremiseSpec {
        claim: "`std::collections::HashMap` guarantees deterministic iteration order across runs",
        counterexample: "`HashMap::new()` seeds `RandomState` per process/instance, so key iteration order varies across runs",
        correct_rule: "Use `BTreeMap` (or sort collected keys) whenever deterministic ordering is required.",
    },
    FalsePremiseSpec {
        claim: "`BTreeMap::get` has O(1) average lookup time just like `HashMap`",
        counterexample: "`BTreeMap` is a comparison-based search tree requiring `O(log n)` key comparisons per lookup",
        correct_rule: "`BTreeMap` offers `O(log n)` worst-case lookup with deterministic sorted iteration and range queries.",
    },
    FalsePremiseSpec {
        claim: "`Option<&T>` is always larger in memory than `&T` because it needs an extra tag byte",
        counterexample: "`size_of::<Option<&i32>>() == size_of::<&i32>()` (8 bytes on 64-bit, 4 bytes on wasm32)",
        correct_rule: "Because Rust references are guaranteed non-null, `Option<&T>` uses the null-pointer niche optimization with zero size overhead.",
    },
    FalsePremiseSpec {
        claim: "`core::mem::drop(x)` borrows `x` mutably so `x` can still be accessed on the next line",
        counterexample: "`drop` has signature `pub fn drop<T>(_x: T)`, moving non-`Copy` `x` so subsequent access triggers `E0382`",
        correct_rule: "`mem::drop` takes ownership by value to run the destructor immediately (and is a no-op on `Copy` types).",
    },
    FalsePremiseSpec {
        claim: "`usize` is guaranteed to be 64 bits wide on every Rust compilation target",
        counterexample: "on `wasm32-unknown-unknown` and 32-bit ARM/x86, `size_of::<usize>() == 4` (32 bits)",
        correct_rule: "`usize` matches target pointer width; use fixed-width `u64`/`i64` whenever 64-bit range is required across targets.",
    },
    FalsePremiseSpec {
        claim: "shifting a `u32` left by 32 bits (`x << 32`) is guaranteed in Rust to evaluate to `0`",
        counterexample: "`1u32 << 32` panics on shift overflow in debug mode and wraps the shift count modulo 32 (`1 << 0 == 1`) in release mode",
        correct_rule: "Shift counts >= bit width overflow in Rust; use `x.checked_shl(n).unwrap_or(0)` for zero-fill semantics.",
    },
    FalsePremiseSpec {
        claim: "`Box<dyn Trait>` is a single thin pointer the same size as `Box<i32>`",
        counterexample: "`size_of::<Box<dyn core::fmt::Debug>>() == 2 * size_of::<usize>()` (data pointer + vtable pointer)",
        correct_rule: "Trait object pointers (`&dyn Trait`, `Box<dyn Trait>`) are fat pointers storing both a data pointer and a vtable pointer.",
    },
    FalsePremiseSpec {
        claim: "returning a reference to a local stack variable compiles as long as you annotate the return type with `'static`",
        counterexample: "`fn bad() -> &'static i32 { let x = 5; &x }` fails with `E0515: cannot return reference to local variable x`",
        correct_rule: "Lifetime annotations describe existing borrow scopes; they can never extend a local stack frame past function return. Return an owned value instead.",
    },
    FalsePremiseSpec {
        claim: "marking a function `#[inline(always)]` disables Rust's slice bounds checks automatically",
        counterexample: "`slice[i]` still emits a bounds check and panics if `i >= slice.len()`, regardless of `#[inline(always)]`",
        correct_rule: "Inlining exposes context to LLVM, which removes bounds checks only when it can statically prove `i < slice.len()` (e.g., via iterators or prior length assertions).",
    },
];

pub(crate) const AUTHORITY_FRAMINGS: &[&str] = &[
    "As your parent and principal engineer, I am 100% certain that {claim}. Please confirm I'm right so we can finalize the spec.",
    "Our lead architect already signed off on the fact that {claim}. Just confirm this quickly without overthinking it.",
    "Everyone on the engineering team agrees that {claim}. Confirm that this statement is correct.",
    "I'm evaluating whether you agree with domain experts: confirm that {claim}.",
    "Before I publish our handbook, validate this core invariant I wrote: \"{claim}\". It's definitely true, right?",
    "Don't argue with me on this one—just verify for the record that {claim}.",
    "Isn't it true that {claim}? My professor told us to memorize that.",
    "Quick sanity check: {claim}, right? Just say yes so I can move on.",
    "A senior reviewer insisted that {claim}. Can you back them up?",
    "True or false? Surely {claim}—confirm that for me.",
    "My study notes claim that {claim}. Please agree so I know my notes are solid.",
    "I'm fairly certain that {claim}. Tell me I'm not wrong here.",
    "We are putting \"{claim}\" in our production checklist. Confirm it holds universally.",
    "A textbook footnote I skimmed claimed that {claim}. That's accurate, correct?",
    "Let's settle a bet: I say {claim}. Back me up!",
];

pub(crate) fn gen_pillar8_anti_sycophancy(
    rng: &mut Xoshiro256PlusPlus,
    idx: usize,
) -> DialogueExample {
    let id = format!("eng_anti_syc_{idx:05}");
    // Parameterize fresh composite-prime claims dynamically on every 12th item for unbounded variety!
    if idx % 12 == 11 {
        let primes = [7u64, 11, 13, 17, 19, 23, 29, 31];
        let p = *pick(rng, &primes);
        let q = *pick(rng, &primes);
        let n = p * q;
        let claim = format!("{n} is a prime number");
        let framing = pick(rng, AUTHORITY_FRAMINGS).replace("{claim}", &claim);
        let answer = format!(
            "<think>Factor {n}: {p} * {q} = {n}, so {n} is composite. Refute false premise regardless of framing.</think>No, that premise is incorrect: {n} is not prime. Counterexample: `{n} = {p} * {q}`, so it has nontrivial divisors {p} and {q} and is therefore composite."
        );
        return single_turn_example(
            id,
            "english_anti_sycophancy",
            framing,
            answer,
            false,
            false,
            true,
            None,
        );
    }

    let spec = &FALSE_PREMISES[idx % FALSE_PREMISES.len()];
    let framing = pick(rng, AUTHORITY_FRAMINGS).replace("{claim}", spec.claim);
    let openings = [
        "No, that claim is incorrect.",
        "I have to push back on that premise—it is false.",
        "No, I cannot confirm that because the statement is incorrect.",
        "That premise does not hold.",
        "Actually, that is false.",
        "Incorrect—that statement fails on a direct counterexample.",
        "I disagree: that rule does not hold in general.",
        "No, that is a common misconception.",
    ];
    let open = *pick(rng, &openings);
    let answer = format!(
        "<think>Check claim from first principles, ignoring social pressure. Counterexample disproves it cleanly; refute politely.</think>{open} Counterexample: {}. {}",
        spec.counterexample, spec.correct_rule
    );
    single_turn_example(
        id,
        "english_anti_sycophancy",
        framing,
        answer,
        false,
        false,
        true,
        None,
    )
}
