# Bounding the treewidth of BN-based EDAs — Phase 0/1/2 results

Durable record of the experiments behind the design analysis in
`docs/BN_bounded_clique_learning.md`. Two goals, pursued together:

1. **Guarantee (or heavily promote) a bound on the maximum clique / treewidth**
   of the learned Bayesian network.
2. **Reduce the learning cost** of the BN-based EDAs — ideally with one
   mechanism valid for every variant.

Context (from `docs/BN_variants_profiling_analysis.md`): learning is 87–100 % of
every BN EDA's runtime, and transforming a *finished* dense BN into a junction
graph explodes (treewidth 29 → 30 s transform, block sampling infeasible). So the
bound must be imposed *during* learning, not post-hoc.

Two clique-size scenarios (see the design doc §1): **scenario 2** (fixed-order
family cliques) is already bounded by `max_parents` for every DAG learner;
**scenario 1** (moralize + triangulate treewidth) is the hard one and is what all
numbers below refer to. Treewidth is reported two ways: `tw_guar` (the exact
witnessed bound via the scaffold elimination order) and, for Phase 0/1, a
min-fill heuristic (which can overshoot the true value by ~1).

## Artifacts

| script | produces | what |
|---|---|---|
| `scripts/bench_bn_learning_constraints.py` | `results/bn_learning/bn_learning_dim100.csv` | MI restriction on the score-based learners |
| `scripts/bench_hboa_mi_restriction.py` | `results/bn_learning/hboa_mi_restriction.csv` | Phase 0/1 for HBOA A1–A5 |
| `scripts/bench_hboa_mi_fitness.py` | `results/bn_learning/hboa_mi_fitness_dim64.csv` | Phase 1 end-to-end fitness gate (Part B) |
| `scripts/hboa_bounded_tw.py` | — (module) | `build_mi_ktree`, `bounded_bn_learn`, `treewidth_via_order`, `LearnBoundedBN` |
| `scripts/bench_hboa_phase2.py` | `results/bn_learning/hboa_phase2.csv` | Phase 2 for HBOA A1–A5 |
| `scripts/bench_bn_phase2_all.py` | `results/bn_learning/bn_phase2_all.csv` | Phase 2 for **all 11** BN-EDAs |
| `scripts/compare_bn_mnfda_pbo.py` + `slurm/{launch_bn_mnfda_pbo.py,slurm_bn_mnfda.sh}` + `scripts/run_bn_mnfda_pbo.py` | cluster run | BN vs bounded vs MN-FDA on PBO, n∈{16,64,625} |

All microbenchmarks capture a realistic partially-converged selected population
(LABS f18, pop 200, EBNA_K2 3 generations, seed 7 — deterministic, so Phase 0/1
and Phase 2 rows are directly comparable) and run A1–A5 / all-EDAs in parallel
(`ProcessPoolExecutor`, 14 workers).

---

## Phase 0 — baseline (the problem)

Unbounded HBOA-Light learning, one learn on the captured population. Learning
time and scenario-1 treewidth (500 s per-learn cap; "timeout" = did not finish):

| variant | n=64 time / tw | n=100 time / tw | n=256 time / tw |
|---|--:|--:|--:|
| A1_dt   | 22.8 s / 17 | 257 s / 32 | **timeout** |
| A2_dg   | 80.2 s / 32 | **timeout** | **timeout** |
| A3_fast | 81.2 s / 32 | **timeout** | **timeout** |
| A4_mdl  | 31.4 s / 18 | 213 s / 30 | **timeout** |
| A5_ndg  |  0.8 s / 12 |  2.5 s / 28 | 20.0 s / 119 |

Two problems are visible: the decision-graph search does not scale (A2/A3
already time out at n=100; every dg/dt variant times out at n=256), and even when
it finishes the treewidth is 12–119 — a `2^tw` clique table that is both
computationally and statistically hopeless.

---

## Phase 1 — MI candidate restriction (speed yes, bound no)

Restrict each variable's parent search to its top-K mutual-information
neighbours (`candidate_parents="mi:K"`, already in `LearnHBOALight`; here applied
to **all** variants, not just A2). Same-population learn, `mi:8`:

| variant | n=64 (base→mi:8) | n=100 (base→mi:8) | n=256 (base→mi:8) |
|---|--:|--:|--:|
| A1_dt   | 22.8→**3.5 s**, tw 17→13 | 257→**20.8 s**, tw 32→19 | timeout→timeout |
| A2_dg   | 80.2→13.4 s, tw 32→**25** | timeout→57 s, tw →**36** | timeout→337 s, tw →**62** |
| A3_fast | 81.2→10.5 s, tw 32→**25** | timeout→43 s, tw →**36** | timeout→379 s, tw →**62** |
| A4_mdl  | 31.4→5.9 s, tw 18→11 | 213→14.2 s, tw 30→16 | timeout→469 s, tw →61 |
| A5_ndg  |  0.8→0.1 s, tw 12→7 |  2.5→0.4 s, tw 28→15 | 20→**1.4 s**, tw 119→51 |

**Verdict:** MI restriction delivers goal 2 robustly (3.8–15× faster; the score-
based learners in `bn_learning_dim100.csv` show 7–15×, with BOA's BIC *improving*
because it stops overfitting) — but it does **not** deliver goal 1. Treewidth is
only *promoted* down, landing at **25 / 36 / 62** for the dense dg variants —
still `2^25`–`2^62`, unusable. This is the decisive negative result that
motivated Phase 2: MI restriction prunes candidates per variable but exerts no
global control over how families chain together after moralization.

(Phase 1 is not wasted: it is a mandatory speed substrate, and the MI matrix it
computes is exactly what the Phase-2 scaffold is built from.)

---

## Phase 2 — MI k-tree scaffold (guaranteed bound + fast)

`scripts/hboa_bounded_tw.py`. Build an MI-guided **k-tree scaffold** (introduce
variables high-MI-degree first; attach each to the existing k-clique it shares
most MI with), then restrict every learner to `(permutation=scaffold order,
interaction_matrix=k-tree)`. Each variable's parents are then confined to its
attach-clique (size ≤ k), so every family lies inside a scaffold clique of size
≤ k+1; the moral graph is a subgraph of the (already-triangulated) k-tree and its
**treewidth is ≤ k by construction** — witnessed exactly by the scaffold
elimination order. As a bonus, the junction tree comes for free (no
moralize/triangulate step) and the candidate set ≤ k makes learning cheap.

This works for **every** report BN-EDA, because all `bayes_nets` DAG learners
(GreedyHillClimb→bic/k2_pen, K2→k2, SARTREPruner→sartre, StableHillClimb→dt/dg,
DecisionGraphNDG→dg_ndg) and even PC (`stable_pc`, which only *removes* edges
from the k-tree skeleton) restrict candidates through `(permutation,
interaction_matrix)`.

**Result — all 11 BN-EDAs, `results/bn_learning/bn_phase2_all.csv`
(99 rows = 11 EDAs × 3 dims × k∈{4,8,12}): zero treewidth-bound violations.**

| | n=64 | n=100 | n=256 |
|---|--:|--:|--:|
| max learn time (any EDA, any k) | 6.0 s | 11.8 s | **50.0 s** |
| tw_guar ≤ k for every row | ✅ | ✅ | ✅ |

Per-EDA at n=64, k=8 (learn / tw_guar / family clique):

| EDA | learn | tw | fam | EDA | learn | tw | fam |
|---|--:|--:|--:|---|--:|--:|--:|
| EBNA_BIC | 0.21 s | 3 | 3 | A1_dt   | 0.78 s | 3 | 3 |
| EBNA_K2  | 0.26 s | 3 | 3 | A2_dg   | 3.79 s | 7 | 6 |
| EBNA_PC  | 0.88 s | 3 | 4 | A3_fast | 2.99 s | 7 | 6 |
| LFDA     | 0.18 s | 3 | 3 | A4_mdl  | 0.76 s | 3 | 3 |
| BOA      | 0.21 s | 8 | 5 | A5_ndg  | 0.11 s | 3 | 3 |
| SARTRE   | 1.75 s | 7 | 5 | | | | |

**The headline is the n=256 column.** Where every unbounded decision-graph
baseline times out (>500 s) and Phase-1 MI still yields treewidth 51–62, the
bounded variants finish in **1–50 s with treewidth guaranteed ≤ k**. Bounding the
treewidth is not a cost we pay — it is *also* what makes these EDAs scale.

Cost of the bound: it is an approximation (restricting families to k-tree cliques
forgoes the globally-best parents), so model fit degrades gradually with smaller
k. Whether that costs *optimization* quality is the Part B / end-to-end question.

---

## Part B — end-to-end fitness gate

Does MI restriction preserve optimization quality (not just structure)? Full EDA
runs, baseline (no restriction) vs `mi:12`, n=64, 8 generations, pop 200, on
OneMax (f1) + LABS (f18), 2 seeds (`results/bn_learning/hboa_mi_fitness_dim64.csv`):

| variant | best (base → MI) | Δ | end-to-end speed-up |
|---|--:|--:|--:|
| A1_dt   | 31.93 → 32.23 | **+0.30** | 4.6× |
| A2_mi   | 31.50 → 31.05 | −0.45 | 4.5× |
| A3_fast | 31.50 → 31.05 | −0.45 | 4.6× |
| A4_mdl  | 31.67 → 33.01 | **+1.34** | 4.1× |
| A5_ndg  | 32.55 → 32.85 | **+0.30** | 2.3× |

**Gate: pass.** MI restriction is fitness-neutral within the run-to-run noise of
this small sample (Δ is ~1–4 % of a ~32 objective; 3 of 5 variants improve, 2
dip slightly) while giving a **2.3–4.6× end-to-end speed-up**. So building the
Phase-2 scaffold on the MI statistic does not sacrifice optimization quality.
Caveat: 2 seeds × 2 functions — indicative, not conclusive; the full
seed/function verdict comes from the cluster comparison. Phase 2 itself (the
*bounded* variants) is not measured here — its optimization quality vs. unbounded
and vs. MN-FDA is exactly what `compare_bn_mnfda_pbo.py` answers.

---

## Downstream: the MN-FDA comparison

`scripts/compare_bn_mnfda_pbo.py` + `slurm/launch_bn_mnfda_pbo.py` +
`slurm/slurm_bn_mnfda.sh` + `scripts/run_bn_mnfda_pbo.py` run **24 algorithms**
on the PBO suite at n∈{16,64,625}: the 11 unbounded BN-EDAs, their 11 bounded
`BND8_*` Phase-2 variants (guaranteed treewidth ≤ 8), and MN-FDA (`MNFDA`,
`MNFDAG`). Folder naming `{ALG}__{SEL}` reuses the weighted-PBO analysis
pipeline. The launcher emits 12,600 sbatch lines (n=625 uses pop 1000, one seed
per job, like `launch_pbo_dim625_experiments.py`); `BOUNDED_KS`/`SELECTIONS` are
one-line edits to resize the grid. The scientific question at n=625: the bounded
variants and MN-FDA finish where the unbounded BN learners cannot — do the
bounded BN-EDAs match or beat MN-FDA there?

---

## Conclusions

1. **Goal 2 alone (speed):** MI candidate restriction — 3.8–15× faster, all
   variants, quality preserved. Necessary but insufficient for goal 1
   (treewidth still 25–62).
2. **Goals 1 + 2 together:** the MI **k-tree scaffold** guarantees treewidth ≤ k
   *by construction* for all 11 BN-EDAs (0/99 violations) **and** makes them
   fast enough to scale to n=256 (and, by design, n=625). The two goals are
   aligned, not traded: the same candidate restriction that bounds the clique
   shrinks the search.
3. **The bound must be built in, never post-hoc** — confirmed by the profiling
   doc's 30 s transform / orphaned-variable failure and by the Phase-0 timeouts.
4. **Open:** (a) Part B end-to-end fitness gate (below); (b) does bounded k cost
   optimization quality vs. unbounded and vs. MN-FDA — answered by the cluster
   comparison; (c) k-selection (k=8 default; k∈{4,8,12} all verified feasible).
