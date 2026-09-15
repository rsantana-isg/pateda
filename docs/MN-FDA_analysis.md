# MN-FDA: Design, Behaviour and Computational-Time Analysis

**Goal.** Understand the design and the computational-cost structure of MN-FDA,
identify what makes it scale badly with the problem dimension, and propose more
efficient variants that can reach at least **625 variables** with a minor effect
on model quality.

The analysis is general, but it gives priority to the **exact MN-FDA
configuration used in `slurm/launch_weighted_pbo_experiments.py`**, where MN-FDA
was one of the best-performing algorithms of the weighted-PBO study.

Source files:
`src/pateda/learning/mnfda.py`, `mnfdag.py`,
`src/pateda/learning/utils/{mutual_information,markov_network,probability_tables}.py`,
`src/pateda/sampling/fda.py`, `src/pateda/algorithms/discrete.py`.

---

## 0. The configuration that matters (weighted-PBO study)

`compare_weighted_edas_pbo.py` builds MN-FDA through the `MNFDA` wrapper with all
defaults, then wraps it in a selection scheme (FP / BZ / RTS):

| Parameter | Value in the study | Where |
|---|---|---|
| Learner | `LearnMNFDA` (chi-square test) | `MNFDA.__init__` (`discrete.py:1101`) |
| `max_clique_size` | **3** | wrapper default |
| `return_factorized` | **True** → PLS sampling (`SampleFDA`) | `discrete.py:1101–1102` |
| Statistical test | **chi-square**, df = 1, `threshold = 0.05` | `mnfda.py`, `mutual_information.chi_square_test` |
| Laplace prior | on | `prior=True` |
| `pop_size` / `n_gen` | **200 / 50** | `POP_SIZE`, `N_GEN` |
| Selection | truncation, `ratio = 0.5` (⇒ 100 selected) | `SEL_RATIO` |
| Cardinality | 2 (binary) | PBO suite |
| Weighting | FP = proportional, BZ/BZ-RTS = Boltzmann (β = 1) | `SELECTION_METHODS` |
| Replacement | elitist (FP, BZ) or restricted tournament (RTS) | `apply_selection_method` |

The weighting scheme only changes the **values** of the per-individual weight
vector fed to the estimators (via `count_weights_from_p`); it does **not** change
the cost structure below. Dimension `625` was deliberately excluded from that
launcher ("prohibitively expensive for the model-building EDAs") — this document
explains precisely why and how to fix it.

---

## 1. Answers to the design questions

### 1.1 Maximum clique size (default)
**3.** `LearnMNFDA(max_clique_size=3)` and the `MNFDA` wrapper both default to
`max_clique_size=3` (`mnfda.py:51`, `discrete.py:1097`). Maximal cliques larger
than this are greedily split into blocks of ≤ 3 variables
(`find_maximal_cliques_greedy`, `markov_network.py:103–110`).

### 1.2 Statistical dependency test
A **chi-square test of independence** applied to the pairwise mutual information.
For each pair the statistic is
`chi² = 2·N·MI(Xi,Xj)·ln 2` (the log-likelihood-ratio / G form), compared against
the chi-square critical value with **df = 1** (`chi_square_test`,
`mutual_information.py:206–236`). MI is estimated first for every pair
(`compute_mutual_information_matrix`).

*(The G-test variant — proper `df = (ci−1)(cj−1)` and an exact p-value — is what
distinguishes MN-FDAG; see §1.4.)*

### 1.3 Dependency-detection threshold
**`threshold = 0.05`** — the significance level of the chi-square test
(`mnfda.py:52`). With df = 1 this corresponds to a fixed critical value of
**3.8415**; an edge `i–j` is added iff `2·N·MI·ln2 > 3.8415`. There is **no
multiple-testing correction**, so with `n(n−1)/2` simultaneous tests the learned
graph contains many false-positive edges at large `n` (relevant in §4).

### 1.4 MN-FDA vs MN-FDAG

| | **MN-FDA** (`LearnMNFDA`) | **MN-FDAG** (`LearnMNFDAG`) |
|---|---|---|
| Independence test | chi-square, **df = 1** (approximation) | **G-test**, df = (cᵢ−1)(cⱼ−1), exact chi² p-value |
| Edge rule | `2N·MI·ln2 > χ²₁,₀.₉₅` | `p_value < alpha` |
| Threshold param | `threshold = 0.05` | `alpha` |
| Default sampling (wrapper) | **PLS** — `SampleFDA` on a factorized model (`return_factorized=True`) | **Gibbs** — `SampleGibbs(IT=2)` on a `MarkovNetworkModel` (`return_factorized=False`) |
| Model artefact | ordered cliques + marginal/conditional tables | per-variable Markov blankets + MOA-style conditional tables, `max_neighborhood=8` |

So the two differences are (a) **which independence test** decides the edges, and
(b) the **default sampling machinery** the wrapper pairs with each. For binary
variables (PBO), df is 1 either way, so the two tests are numerically close; the
practical divergence is the sampling path.

> ⚠️ **Note / likely bug:** `LearnMNFDAG.__init__` defaults `alpha=1.05`
> (`mnfdag.py:54`), while its own docstring says 0.05. Since an edge is kept when
> `p_value < alpha` and a p-value is always `< 1.05`, the default produces a
> **complete graph** (every pair dependent). The `MNFDAG` wrapper does not
> override it. MN-FDAG was *not* part of the weighted-PBO algorithm set, so this
> did not affect the study, but it should be fixed to `alpha=0.05`.

### 1.5 Sampling method used by MN-FDA
**Probabilistic Logic Sampling (PLS)** over the ordered cliques, implemented by
`SampleFDA` (`sampling/fda.py`). Cliques are topologically ordered so that a
clique's *overlap* variables are always sampled before its *new* variables; root
cliques are drawn from their marginal `p(x_S)`, non-root cliques from the
conditional `p(new | overlap)`. Draws use **inverse-transform sampling with
Stochastic Universal Sampling (SUS)** for variance reduction. (MN-FDA_r uses the
same PLS with randomized orderings; MN-FDAG uses Gibbs instead.)

---

## 2. Computational-time profile

**Setup.** Deceptive3, `n ∈ {30, 60, 90, 120}`, the study config (pop 200, 50
generations, truncation 0.5, proportional/FP weighting), seed 1. Reproduced with
`scripts/profile_mnfda.py`; raw numbers in `results/mnfda_profile/mnfda_time_profile.csv`.
Timings are wall-clock seconds for the **whole run** (all 50 generations).

### 2.1 Top-level components

| n | total (s) | init | **learning** | sampling | eval offspring |
|---:|---:|---:|---:|---:|---:|
| 30 | 5.03 | 0.01 | **3.74 (74%)** | 1.00 (20%) | 0.27 |
| 60 | 17.45 | 0.01 | **14.42 (83%)** | 2.52 (14%) | 0.49 |
| 90 | 40.83 | 0.02 | **34.52 (85%)** | 5.50 (13%) | 0.78 |
| 120 | 75.00 | 0.02 | **63.77 (85%)** | 10.24 (14%) | 0.96 |

- **Learning dominates** — ~74% at n=30 rising to ~85% at n=120.
- **Sampling** is the second cost (~14–20%), growing ≈ O(n^1.7).
- **Initialization** (seeding + first evaluation) and **fitness evaluation** are
  negligible (< 1.5% combined). *Initialization is not a scaling concern.*
- Total grows **5.03 → 75.0 s** for a 4× dimension increase ≈ **15×**, i.e.
  roughly **O(n²)**.

### 2.2 Breakdown of the learning step (seconds)

| n | MI matrix | chi² graph | clique-find | clique-order | struct | prob-tables |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 1.53 | 1.63 | 0.01 | 0.04 | 0.00 | 0.53 |
| 60 | 6.05 | 6.48 | 0.03 | 0.31 | 0.01 | 1.53 |
| 90 | 14.05 | 14.94 | 0.06 | 1.62 | 0.02 | 3.82 |
| 120 | 24.60 | 25.71 | 0.12 | 5.84 | 0.04 | 7.45 |

**MI matrix + chi² graph together are 63–72% of the *entire* runtime** and both
scale cleanly as **O(n²·N)** (each ~4× per doubling of n). `prob-tables` is a
steady ~11–14% of learning, also O(n²·N)-ish. `clique-find` and `structure` are
negligible.

**Emerging bottleneck:** `clique-order` grows **super-quadratically**
(0.04 → 5.84 s, ≈146× over a 4× dimension increase, empirically ~O(n^3.6)). It is
`order_cliques_for_sampling`, an O(n_cliques²) all-pairs set-intersection, and
the clique count itself grows because the un-corrected chi-square graph gets
denser with n. At n = 120 it is already 9% of learning and rising fast — it would
overtake the pairwise-statistics cost well before n = 625.

### 2.3 Why n = 625 does not finish

Extrapolating the O(n²·N) pairwise passes from n = 120 to n = 625
(`(625/120)² ≈ 27×`): MI + chi² alone (50.3 s at n=120) → **~23 minutes per run**,
*before* the super-quadratic `clique-order` explosion, ×5 seeds per SLURM job.
That is exactly the "prohibitive" cost that made dimension 625 unusable for the
model-building EDAs.

### 2.4 Root cause in code (the cheap, high-value target)

The `chi² graph` step is ~40% of learning yet does almost no real work: it is a
constant comparison. A microbenchmark shows that essentially **all** of its
25.7 s at n=120 is a single redundant call:

```python
# mutual_information.chi_square_test, called n(n-1)/2 times per generation
critical_value = stats.chi2.ppf(1 - threshold, df)   # == 3.8415 EVERY time
```

`stats.chi2.ppf(0.95, 1)` recomputed ~7 140×/generation × 50 generations costs
**25.2 s**; hoisted out of the loop it costs **0.0002 s**. This single constant
accounts for ~34% of the whole MN-FDA runtime, with **zero** effect on the result.

The MI matrix hotspot is `compute_pairwise_mi` (`mutual_information.py:52–55`): a
**pure-Python per-sample loop** building the 2-D contingency table, called for
every one of the `n(n−1)/2` pairs. `compute_clique_table` /
`compute_conditional_table` have the same per-sample Python loop.

---

## 3. Where the cost comes from — summary

| Component | Share of runtime (n=120) | Complexity | Scales with n? | Nature |
|---|---:|---|:--:|---|
| MI matrix | 33% | O(n²·N·c²) | **yes (n²)** | Python per-sample loop |
| chi² graph | 34% | O(n²) | **yes (n²)** | **redundant constant** (ppf per pair) |
| prob-tables | 10% | O(n·N) tables, O(N) each | yes | Python per-sample loop |
| clique-order | 8% | O(n_cliques²) | **yes (super-quadratic)** | all-pairs set ops |
| sampling (PLS) | 14% | O(n_cliques·N) | yes (~n^1.7) | Python per-sample loops |
| clique-find | 0.2% | graph-dependent | mild | networkx |
| init + eval | <2% | O(n·N) | no (negligible) | — |

The dimension-driven growth is **entirely** in the model-building and sampling
passes that touch every variable pair or every sample in Python. Initialization
is irrelevant.

---

## 4. Proposals to reduce cost with minor accuracy effect

Ordered by (impact ÷ effort). Items **A–C are numerically exact** (bit-identical
models, pure speed); **D–F** trade a controlled, small amount of model fidelity
for large asymptotic gains and are the ones that actually unlock n = 625.

### A. Hoist the chi-square critical value out of the pairwise loop *(exact)*
Precompute `critical_value = χ²₀.₉₅,₁ = 3.8415` **once** per generation (or once
ever, since threshold/df are fixed) and vectorize the comparison
`2·N·MI·ln2 > critical_value` over the whole MI matrix.
**Effect: removes ~34% of total runtime, identical output.** Trivial one-line-scope
change in `chi_square_test` / `_build_dependency_graph`. *Do this first.*

### B. Vectorize the mutual-information matrix *(exact)*
Replace the per-sample Python loop with numpy. For binary PBO the weighted pair
counts are a single matrix product: with one-hot / weighted design matrices the
`2×2` contingency for every pair comes from `Xᵀ W X`-style products, and MI is a
closed-form function of those counts. General case: use `np.add.at` /
`np.bincount` on the mixed-radix pair index. This collapses the O(n²·N) Python
loop into BLAS-backed numpy.
**Effect: removes the other ~33% (MI matrix) with identical values.** Together
with (A), learning drops by ~2/3 at every dimension.

### C. Vectorize probability-table counting *(exact)*
`compute_clique_table` / `compute_conditional_table` (and the per-clique loops in
`SampleFDA`): build the mixed-radix index for all samples at once and use
`np.bincount(index, weights=w, minlength=n_configs)`. Removes the ~10% table cost
and speeds sampling.
**Effect: exact; eliminates the last per-sample Python loops.**

> A, B and C are **pure engineering** — same MN-FDA, same models, ~3–4× faster at
> every n, and they alone likely make n = 625 *tractable* (from ~23 min to a
> couple of minutes per run for the pairwise passes).

### D. Sparsify the dependency graph → controls clique-order & sampling
Two complementary options, both reducing the clique count that drives the
super-quadratic `clique-order`:
- **Multiple-testing correction** (Holm/Bonferroni or a mild BH-FDR on the
  `n(n−1)/2` tests). Removes spurious edges the naive `α=0.05` keeps. On block
  problems (Deceptive) this *sharpens* the true block structure — accuracy-neutral
  to positive.
- **Bounded neighbourhood / top-k linkage**: keep, per variable, only the ≤ k
  highest-MI neighbours above threshold (the machinery already exists —
  `find_k_neighbors`, `cliques_to_neighborhoods(max_neighborhood=…)`). Caps the
  graph degree, so clique count and PLS cost grow ~linearly in n instead of
  exploding.
**Effect: turns clique-order/sampling from super-quadratic into ~linear; small,
usually beneficial, accuracy change.**

### E. Replace `order_cliques_for_sampling` with an incremental ordering *(exact)*
The current O(n_cliques²) all-pairs intersection can be replaced by a single pass
that greedily appends cliques while maintaining a "already-sampled" bitset
(union-find / running set), giving O(Σ|clique|). Same PLS order, no accuracy
change. Pair with (D) to keep it cheap even if the graph stays dense.

### F. Subsample / stratify the MI estimation *(minor accuracy)*
MI and the tables are estimated from the `N = 100` selected individuals; the
pairwise pass is O(N). For very large n one can estimate MI from a bootstrap
subsample or update statistics incrementally across generations. Minor variance
increase in edge detection, large constant-factor saving. Lower priority than
A–E.

### Scaling path to n ≥ 625
`A + B + C` (exact) remove ~⅔ of the per-generation cost and make the pairwise
passes numpy/BLAS-bound (n² = 390 k pair-entries at 625 is trivial for numpy).
`D + E` stop the clique-count-driven super-quadratic terms. The realistic target
after A–E is **seconds per generation at n = 625**, i.e. a fully feasible 625-var
MN-FDA, while the learned model is either identical (A–C, E) or cleaner (D).
A longer-term option, if still needed, is a numba/Cython kernel for the pairwise
statistics, or capping the total linkage budget so cost is provably O(n·k·N).

### Suggested new variants
1. **MN-FDA-fast** — A+B+C+E only. *Drop-in, bit-identical* to today's MN-FDA,
   ~3–4× faster; the safe default and the first thing to ship.
2. **MN-FDA-sparse** — MN-FDA-fast + D (FDR correction + `max_neighborhood≈k`).
   The variant intended to **scale to 625**; near-linear model-building, slightly
   different (typically better-regularized) structure.

---

## 4b. Implementation status and the true scaling blocker at n = 624

Proposals **A, B, C, E** were implemented and applied **directly to MN-FDA**
(`src/pateda/learning/mnfda.py` + `utils/mnfda_fast.py`); they are
**numerically exact** — on random and weighted populations the learned
`FactorizedModel` is bit-identical to the reference pipeline (structure diff 0,
table diff 0, adjacency identical, clique order identical). Net effect: MN-FDA at
n = 120 / 50 gen dropped from **75.0 s to 12.9 s (5.8×)**, same results.
Proposal **D** became the new **`MNFDASparse`** algorithm; the G-test variants
`MNFDAG` (now PLS) and `MNEDAG` (renamed, Gibbs, alpha bug fixed) keep the
reference kernels.

**Which component blocks plain MN-FDA from scaling to n = 624?**
The single root cause is the **dense, multiple-testing-uncorrected dependency
graph**: the ``n(n-1)/2 ≈ 194{,}000`` chi-square tests at ``α = 0.05`` with no
correction accept thousands of spurious edges, and
`find_maximal_cliques_greedy` turns that dense graph into a huge, heavily
overlapping set of maximal cliques. This clique explosion surfaces in **two**
components, in sequence:

*1. PLS sampling — the first symptom (a genuine bug).* PLS visits each variable
exactly once, so a valid factorization has **at most `n` productive cliques**
(one per variable, as its "new" clique); every other clique has ``n_new == 0``
and samples nothing. On a dense graph the greedy finder emitted ~8,000 cliques
of which only **~500 were productive** and **~7,900 were empty** — yet all ~8,000
were handed to `SampleFDA`, which looped over each (consuming random draws for
nothing) at **~7 s/gen**. *Fix (implemented):* `prune_empty_cliques` drops the
``n_new == 0`` rows before sampling — exact (they assign no variable) and it
caps PLS at ≤ n cliques. **Sampling dropped ~7 s → 0.33 s (~21×)** at n = 624.

*2. Clique enumeration — the deeper blocker.* With sampling fixed, the bottleneck
moves to `find_maximal_cliques_greedy` itself. Under proportional/Boltzmann
weighting the selected population converges quickly, correlations become global,
and the graph density explodes: at n = 624 the finder enumerates
**60,000–76,000 maximal cliques**, costing **13–23 s/gen** in `learn` (clique
enumeration is output-sensitive, i.e. exponential in the number of maximal
cliques). `order`/`tables` then ride the same raw-clique count. This is the wall
that stops plain MN-FDA at 624; MI (0.08 s), chi² (0.00 s) and the pruned
sampling (0.33 s) are all negligible by comparison.

**MN-FDA-sparse removes the root cause.** FDR correction + a per-variable degree
bound (`max_neighborhood = 6`) keep the graph near its true block structure, so
the **raw** clique count stays ~1,000–1,600 (vs 60k–76k) and the productive
count ≈ n. Measured faithfully (proportional weighting, elitist replacement) at
n = 624: **learn ≈ 0.37 s, sample ≈ 0.33 s, ≈ 0.7 s/gen — 15 generations in
12.1 s**, i.e. a fully feasible ~35–40 s for 50 generations, with fitness
improving normally. This is the variant that meets the "scale to ≥ 625" goal.
(If MN-FDA *proper* must also scale without sparsifying, the remaining lever is
to bound clique enumeration directly, e.g. cap `max_n_cliques` or replace
`nx.find_cliques` with a degree-bounded enumerator.)

## 4c. MN-FDA-S: avoiding maximal-clique enumeration

Section 4b identified `find_maximal_cliques_greedy` (enumerating *all* maximal
cliques of a dense graph) as the deep blocker. **MN-FDA-S** ("simplified",
`LearnMNFDAS` / `MNFDAS`) removes that step entirely. Instead of computing all
cliques simultaneously it builds **one clique per variable**: for each ``x_i``,
the clique is ``x_i`` plus the ``k-1`` strongest-mutual-information variables
*among those that passed the ``\chi^2`` test with* ``x_i`` (singleton if none
passed). The ``n`` candidate cliques are then de-duplicated by removing subsumed
cliques (a clique whose variables are all contained in another), and the same
greedy junction-tree ordering + PLS sampling as MN-FDA is used. This caps the
clique count at ``\le n`` by construction, so the maximal-clique blow-up cannot
happen.

**Time profile at n = 624** (Deceptive3, pop 200, proportional/FP weighting,
avg over 8 generations; `scripts/profile_mnfda_s.py`), for clique sizes
``k \in \{3,4,5\}`` — total per-generation time and the split by component:

| k | prod./raw cliques | max size | **total/gen** | sample | MI | build+subsume | tables | order+struct | chi² |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 332 / 525 | 3 | **343 ms** | 227 ms (66%) | 80 ms (23%) | 19 ms | 12 ms | 4 ms | 1 ms |
| 4 | 295 / 590 | 4 | **351 ms** | 234 ms (67%) | 78 ms (22%) | 22 ms | 11 ms | 5 ms | 1 ms |
| 5 | 270 / 618 | 5 | **377 ms** | 258 ms (68%) | 80 ms (21%) | 20 ms | 11 ms | 8 ms | 1 ms |

Observations:
- **No clique explosion**: raw cliques stay ~525–618 (vs plain MN-FDA's
  60,000–76,000), max size exactly ``k``. Per-generation cost is **~0.35 s**, so
  n = 624 runs in ~18 s for 50 generations — ~40–65× faster than plain MN-FDA's
  13–23 s/gen at the same size.
- **Weak scaling with clique size**: total/gen rises only ~10% from k = 3 to
  k = 5 (343 → 377 ms). The k-independent parts dominate (PLS sampling ~66–68%,
  vectorized MI ~21–23%); the genuinely k-dependent work (larger conditional
  tables inside sampling, ordering of slightly larger cliques) grows modestly.
  `build_cliques` and `subsumption` are ~10 ms each and flat in k.
- The clique construction/subsumption themselves are cheap; the remaining
  headroom is in `SampleFDA` (pre-existing per-sample Python loops), shared with
  every PLS variant.

## 5. Reproducing this analysis

```bash
# component time profile (writes results/mnfda_profile/mnfda_time_profile.csv)
python3.11 scripts/profile_mnfda.py 1 30,60,90,120 200 50 proportional
```
`profile_mnfda.py` rebuilds the exact weighted-PBO `MNFDA` wrapper, wraps the
seeding / learning / sampling / evaluation components and the five learning
sub-operations with wall-clock timers, and prints the per-component and
per-sub-step breakdown used above. Use `python3.11` (the interpreter with the
project's scientific stack).
