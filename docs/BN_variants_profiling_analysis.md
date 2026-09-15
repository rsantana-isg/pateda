# Profiling analysis of the BN-based EDAs (pbo_bn_variants study)

**Goal.** For the 11 Bayesian-network–based EDAs compared in
`results/pbo_bn_variants_analysis/pbo_report.pdf`, determine

1. how each algorithm distributes its computational time across components;
2. whether sampling is done **one solution at a time** or **by blocks** of
   solutions (as in the MN-FDA / `SampleFDA` sampler); and
3. whether the learned Bayesian network could be transformed into an MN-FDA-style
   **junction (clique) graph** so that new solutions are drawn with MN-FDA's
   block sampler — how long that transform would take, and whether it would be
   more efficient than the current per-network sampler.

Reproducibility:
- component profiling — `scripts/profile_bn_variants.py` → `results/bn_profile/bn_profile.csv`
- junction-transform benchmark — `scripts/bench_bn_to_junction.py` → `results/bn_junction/bn_junction.csv`

Both scripts run the algorithms in parallel (`ProcessPoolExecutor`, 14 workers).
All measurements use the LABS function (IOH PBO f18, a densely-interacting
problem so the learned models are non-trivial), population 200, BZ selection.

The 11 algorithms fall into two families that differ **only** in the sampler
they are paired with (both learn a Bayesian network with `max_parents = 6`):

| family | algorithms | sampler | sampling style |
|---|---|---|---|
| tabular BN | `EBNA_BIC`, `EBNA_K2`, `EBNA_PC`, `LFDA_mp6`, `BOA_mp6`, `SARTRE_mp6` | `SampleBayesianNetwork` | **one solution at a time** |
| local-structure BN (HBOA-Light) | `A1_dt`, `A2_mi`, `A3_fast`, `A4_mdl`, `A5_ndg` | `SampleLocalStructureBN` | **block: whole population, variable by variable** |

---

## 1. How the time is distributed across components

`profile_bn_variants.py` wraps every EDA component (structure+parameter
`learn`, `sample`, `evaluate_fitness`, `select`, `replace`) with a timer and
runs each algorithm for 8 generations, pop = 200, at n = 64 and n = 100.
Component share (% of total wall time) and the absolute sampling cost:

### n = 64

| alg | total (s) | learn % | sample % | sample (s) | eval % | sampler |
|---|--:|--:|--:|--:|--:|---|
| EBNA_BIC   |  64.2 | 98.43 |  1.55 | 0.995 | 0.01 | per-solution |
| EBNA_K2    |   5.5 | 87.72 | 12.09 | 0.662 | 0.13 | per-solution |
| EBNA_PC    |   9.1 | 92.83 |  7.07 | 0.641 | 0.07 | per-solution |
| LFDA_mp6   |   8.0 | 87.49 | 12.36 | 0.983 | 0.10 | per-solution |
| BOA_mp6    |   5.3 | 86.96 | 12.86 | 0.680 | 0.12 | per-solution |
| SARTRE_mp6 |  37.1 | 95.73 |  4.24 | 1.574 | 0.02 | per-solution |
| A1_dt      | 333.5 | 99.99 |  0.007| 0.022 | 0.00 | block (vectorised) |
| A2_mi      |  58.0 | 99.93 |  0.055| 0.032 | 0.01 | block (vectorised) |
| A3_fast    | 249.2 | 99.99 |  0.009| 0.023 | 0.00 | block (vectorised) |
| A4_mdl     | 152.0 | 99.98 |  0.012| 0.018 | 0.00 | block (vectorised) |
| A5_ndg     |   2.9 | 98.82 |  0.834| 0.024 | 0.22 | block (vectorised) |

### n = 100

| alg | total (s) | learn % | sample % | sample (s) | eval % | sampler |
|---|--:|--:|--:|--:|--:|---|
| EBNA_BIC   |  411.5 | 99.69 |  0.31 | 1.256 | 0.00 | per-solution |
| EBNA_K2    |   19.0 | 93.71 |  6.21 | 1.181 | 0.05 | per-solution |
| EBNA_PC    |   32.8 | 89.51 | 10.41 | 3.412 | 0.05 | per-solution |
| LFDA_mp6   |   31.2 | 92.48 |  7.45 | 2.322 | 0.05 | per-solution |
| BOA_mp6    |   32.9 | 93.52 |  6.42 | 2.114 | 0.04 | per-solution |
| SARTRE_mp6 |   33.7 | 94.34 |  5.60 | 1.890 | 0.05 | per-solution |
| A1_dt      | 1964.5 | 100.0 |  0.002| 0.034 | 0.00 | block (vectorised) |
| A2_mi      |  398.0 | 99.98 |  0.013| 0.053 | 0.00 | block (vectorised) |
| A3_fast    | 3241.7 | 100.0 |  0.001| 0.047 | 0.00 | block (vectorised) |
| A4_mdl     | 2099.6 | 100.0 |  0.001| 0.027 | 0.00 | block (vectorised) |
| A5_ndg     |    6.6 | 99.23 |  0.562| 0.037 | 0.15 | block (vectorised) |

**Findings.**

- **Learning dominates every algorithm: 87–100 % of the wall time.** Selection,
  replacement, fitness evaluation and loop overhead are together well under 0.5 %
  in every case — the offspring are cheap to evaluate (binary PBO) and the
  population operations are vectorised.
- **Sampling is the only component that ever rivals learning, and only for the
  tabular family.** Its share is largest precisely when learning is *cheap*:
  `EBNA_K2`, `BOA_mp6`, `LFDA_mp6` learn a BN in 5–33 s and then spend
  **6–13 %** of the run in the per-solution sampler. For the expensive learners
  (`EBNA_BIC`, and all HBOA-Light variants whose decision-graph search costs
  hundreds to thousands of seconds) sampling drops to a rounding error.
- **The sampler choice, not the model, sets the sampling cost.** Both families
  learn the same kind of BN, but the per-solution `SampleBayesianNetwork`
  costs **0.6–3.4 s** per 8-generation run whereas the vectorised
  `SampleLocalStructureBN` costs **0.02–0.05 s** — a ~45× difference on
  identical work. This is the single most actionable observation for sampling.

---

## 2. One solution at a time, or by blocks?

The two families answer this differently; MN-FDA is a third style.

**Tabular family — one solution at a time.**
`SampleBayesianNetwork.sample` (`src/pateda/sampling/bayesian_network.py:65`)
performs ancestral sampling in topological order, but with a Python
`for i in range(n_samples)` loop *inside* every variable: for each individual it
recomputes the parent configuration and calls `rng.choice(k, p=probs)`
(lines 118–135). Cost is `O(n_samples · n_vars)` Python-level draws — this is
exactly the 0.6–3.4 s seen above, and the reason the tabular EDAs spend up to
13 % of their time sampling.

**Local-structure family — by blocks (whole population, one variable at a
time).** `SampleLocalStructureBN.sample`
(`src/pateda/sampling/bayesian_network.py:156`) keeps the same topological order
but samples **all `n_samples` at once** per variable: it builds the mixed-radix
parent-configuration index for the whole population, gathers the conditional
rows, forms the cumulative distribution and does one vectorised inverse-CDF
draw (`(u < cdf).argmax(axis=1)`, lines 193–201); decision-graph CPDs are routed
through `LocalStructureCPD.sample_rows` for the whole population at once. No
per-individual Python loop — hence the ~45× speed-up.

**MN-FDA — by blocks over cliques.** `SampleFDA` (`src/pateda/sampling/fda.py`)
uses Probabilistic Logic Sampling over the ordered junction/clique
factorization: root cliques are drawn from their marginal `p(x_S)`, and each
non-root clique from `p(new | overlap)`. For every clique it groups the
population **by overlap configuration** and assigns all individuals sharing a
configuration together (via Stochastic Universal Sampling), i.e. block sampling
by clique rather than by variable.

So: the tabular BN EDAs of the report sample **one solution at a time**; the
HBOA-Light variants already sample **in blocks** (per variable); MN-FDA samples
**in blocks per clique**.

---

## 3. Could the learned BN be turned into an MN-FDA junction graph, and would that sample faster?

`bench_bn_to_junction.py` takes each tabular BN EDA, runs it for 4 generations
to obtain a realistically (partially) converged learned BN, and then times four
ways to produce one population of 200 offspring from that model:

| label | method |
|---|---|
| **persol** | current `SampleBayesianNetwork` — ancestral, **one solution at a time** |
| **vec** | vectorised ancestral over the **same** BN (topological order, whole-population inverse-CDF) — the "simple win", no transform, samples the BN exactly |
| **transform** | `bn_to_factorization(adjacency, card, cpds, data=selected_pop)` → moralize → triangulate → junction tree → clique tables (MN-FDA-style) |
| **block** | `SampleFDA` over the transformed factorization — MN-FDA's block sampler |

Timings (ms to produce a full pop=200), LABS f18:

| alg | n | max in-deg | junction treewidth | persol | vec | transform | block | transform+block vs persol |
|---|--:|--:|--:|--:|--:|--:|--:|--|
| EBNA_BIC   | 64  | 2 | 5  | 123.6 | 1.68 |    57.8 | 37.2 | faster (95 ms) |
| EBNA_BIC   | 100 | 2 | 4  | 191.1 | 2.35 |    65.7 | 57.0 | faster (123 ms) |
| EBNA_K2    | 64  | 2 | 4  | 124.5 | 1.43 |    19.9 | 34.6 | faster (55 ms) |
| EBNA_K2    | 100 | 2 | 12 | 196.0 | 2.75 |   223.3 | 104.2 | **slower (328 ms)** |
| EBNA_PC    | 64  | 3 | 4  | 268.2 | 2.30 |    26.0 | 42.1 | faster (68 ms) |
| EBNA_PC    | 100 | 4 | 5  | 191.1 | 2.21 |    29.7 | 35.1 | faster (65 ms) |
| LFDA_mp6   | 64  | 2 | 5  | 279.8 | 2.99 |   135.2 | 67.1 | faster (202 ms) |
| LFDA_mp6   | 100 | 2 | 5  | 195.4 | 2.41 |   105.4 | 55.5 | faster (161 ms) |
| BOA_mp6    | 64  | 4 | 5  | 261.6 | 1.65 |    26.1 | 58.4 | faster (85 ms) |
| BOA_mp6    | 100 | 5 | 8  | 189.2 | 2.17 |    57.6 | 57.2 | faster (115 ms) |
| SARTRE_mp6 | 64  | 1 | 2  | 263.3 | 1.63 |    26.9 | 59.5 | faster (86 ms) |
| SARTRE_mp6 | 100 | 6 | **29** | 200.5 | 2.59 | **29997** | **∞** | **infeasible** |

**Findings.**

1. **Yes, the transform is possible** — `bn_to_factorization` moralizes,
   triangulates and builds an MN-FDA-style `CliqueFactorization` that `SampleFDA`
   can block-sample. For most (alg, n) it costs 20–230 ms and `transform+block`
   (55–330 ms) is somewhat **faster** than the current per-solution sampler.

2. **But it is never the efficient choice.** For every single case, simply
   **vectorising the existing BN sampler** (`vec`, 1.4–3.0 ms) beats
   `transform+block` by **20–100×** and beats `persol` by **71–162×** — with *no*
   transform, *no* approximation, and sampling the BN's exact distribution.
   The per-solution `persol` sampler is slow purely because of its Python
   `for i in range(n_samples)` loop, not because of the model.

3. **The transform can explode.** The cost of both the transform and block
   sampling is exponential in the junction-graph **treewidth**, which the BN's
   `max_parents = 6` does *not* bound (see §4). For `SARTRE_mp6` at n = 100 the
   learned BN (max in-degree 6, 292 edges) triangulates to **treewidth 29**
   (a 2²⁹ ≈ 5·10⁸-entry clique table): the transform alone took **30 s** and
   block sampling was infeasible (skipped at treewidth > 20). The current
   per-solution BN sampler is `O(pop·n)` regardless of structure and never has
   this failure mode.

4. **Fidelity caveat.** The transform above uses `data = selected_pop`, so the
   clique tables are re-estimated **empirically** from the selected population —
   it does **not** reproduce the learned BN's own distribution. Reproducing the
   BN faithfully requires calibrating the junction tree to the CPDs, which
   enumerates the full joint (`_joint_distribution_from_bn`, `∏ cardinality = 2ⁿ`
   states) — exponential in n and infeasible at n ≥ 100. So the only *cheap*
   transform is also an *approximation*.

**Verdict on question 3.** Transforming these BNs to an MN-FDA junction graph is
possible and, with empirical clique tables, is often modestly faster than the
current per-solution sampler — but it is dominated in every case by the trivial
alternative of vectorising `SampleBayesianNetwork`, it introduces an
approximation (empirical tables) or an exponential cost (faithful calibration),
and it can blow up entirely on a densely-learned BN (treewidth 29 for
SARTRE at n = 100). **Recommendation: vectorise the per-solution BN sampler; do
not route these EDAs through a junction-graph transform for speed.**

---

## 4. Maximum clique vs. maximum in-degree (why the transform can blow up)

The 11 report algorithms all bound the **in-degree** (`max_parents = 6`), but
none bound the **maximum clique / treewidth** of the moralized-and-triangulated
graph — a strictly weaker constraint. `SARTRE_mp6` at n = 100 has max in-degree
6 yet treewidth 29. Moralization turns each 7-variable family into a clique and
triangulation fills overlapping families into much larger cliques.

Methods that *do* bound the maximum clique live **outside** the report set:

- **MN-FDA / MN-FDA_G** — explicit `max_clique_size` (default 3); maximal cliques
  above the cap are greedily split. This is why MN-FDA's block sampler stays
  cheap and scales.
- **`bounded_tw` / `ktree`** (`BoundedTreewidthLearner` in `bayes_nets`) — learns
  a BN of treewidth ≤ k by construction (k-tree based, BIC-scored).

Setting the constraint while keeping each learner's strategy:

- **(A) At factorization time (learner untouched):**
  `bn_to_factorization(..., max_clique_width=k, width_control="split")` splits
  over-wide cliques post-hoc (exactly MN-FDA's trick). Bounds treewidth for any
  learner, but it is an **approximation** (splitting drops the highest-order
  interactions), and the current split path is **not robust** for aggressive caps
  on a dense BN — at `max_clique_width=3` on the treewidth-29 SARTRE model it
  produced a clique cover that `SampleFDA` could not sample (variables 41 and 87
  were left unassigned).
- **(B) During learning (strategy kept, search restricted):** add a treewidth
  guard to the greedy edge search. Fits the **score-based** learners cleanly
  (EBNA_BIC, EBNA_K2, BOA, LFDA — the BIC/K2/BDe score is unchanged, only the
  feasibility test is added); fits **poorly** for the constraint-based `EBNA_PC`
  and the decision-graph `HBOA-Light` variants, where a treewidth bound is a
  post-hoc add-on rather than intrinsic.

Either way, bounding the clique is worthwhile only if an MN-FDA-style factor
model is the goal in itself; it is **not** the efficient route to faster
sampling of these EDAs (§3, finding 2).

---

## 5. Individualized time profiles (per algorithm)

Per-generation cost and component split at n = 100 (pop = 200, 8 generations),
with the total-time scaling exponent estimated from n = 64 → 100. Figures:
`results/bn_profile/fig_bn_component_profile.pdf` (component share) and
`fig_bn_sampling_cost.pdf` (absolute sampling cost, per-solution vs block).

| EDA | sampler / style | total / gen | learn % | sample % | sample (ms/gen) | total-time scaling |
|---|---|--:|--:|--:|--:|--:|
| EBNA_BIC   | per-solution | 51.4 s  | 99.7  | 0.31  | 157 | O(n^4.2) |
| EBNA_K2    | per-solution | 2.38 s  | 93.7  | 6.21  | 148 | O(n^2.8) |
| EBNA_PC    | per-solution | 4.10 s  | 89.5  | 10.41 | 426 | O(n^2.9) |
| LFDA_mp6   | per-solution | 3.89 s  | 92.5  | 7.45  | 290 | O(n^3.1) |
| BOA_mp6    | per-solution | 4.12 s  | 93.5  | 6.42  | 264 | O(n^4.1) |
| SARTRE_mp6 | per-solution | 4.22 s  | 94.3  | 5.60  | 236 | ~flat (noisy) |
| A1_dt      | block (vec)  | 245.6 s | 100.0 | 0.002 | 4   | O(n^4.0) |
| A2_mi      | block (vec)  | 49.8 s  | 100.0 | 0.013 | 7   | O(n^4.3) |
| A3_fast    | block (vec)  | 405.2 s | 100.0 | 0.001 | 6   | O(n^5.7) |
| A4_mdl     | block (vec)  | 262.4 s | 100.0 | 0.001 | 3   | O(n^5.9) |
| A5_ndg     | block (vec)  | 0.82 s  | 99.2  | 0.56  | 5   | O(n^1.9) |

Scaling exponents come from only two dimensions and are indicative, not exact
(SARTRE's total is essentially flat between n = 64 and 100).

**Reading the profiles.**

- The three **cheap-learning** tabular EDAs — `EBNA_K2`, `BOA_mp6`, `LFDA_mp6`
  (and `EBNA_PC`) — are the only algorithms where sampling is a real slice of the
  budget (6–10 %), *purely* because of the per-solution sampler. These are the
  ones a vectorised sampler would visibly accelerate (up to ~10 % end-to-end).
- The **expensive-learning** algorithms — `EBNA_BIC`, and every HBOA-Light
  variant (`A1`–`A4` cost hundreds–thousands of seconds per run) — are
  learning-bound; sampling is < 1 % and any sampler change is irrelevant to
  them. Their scaling is dominated by the structure/decision-graph search, and
  they are the ones that fail to finish at n = 625 (cf. the report's "cells"
  column).
- `A5_ndg` is the cheap outlier of the HBOA-Light family (non-search
  decision-graph construction): ~0.8 s/gen, ~O(n^1.9).

## 6. Summary of answers

1. **Component distribution:** learning is 87–100 % of the runtime for all 11
   algorithms; everything except sampling is < 0.5 %. Sampling matters (6–10 %)
   only for the fast-learning tabular EDAs.
2. **One-at-a-time vs blocks:** the 6 tabular EDAs (`SampleBayesianNetwork`)
   sample **one solution at a time**; the 5 HBOA-Light variants
   (`SampleLocalStructureBN`) already sample **in blocks** (whole population,
   variable by variable); MN-FDA (`SampleFDA`) samples **in blocks per clique**.
3. **Junction-graph transform:** possible, and often modestly faster than the
   per-solution sampler, but always dominated by simply vectorising the existing
   BN sampler (20–100× faster, exact, no transform); it is either an
   approximation (empirical clique tables) or exponential to do faithfully, and
   can blow up on a densely-learned BN (treewidth 29 → transform 30 s, block
   sampling infeasible). The efficient fix is to vectorise
   `SampleBayesianNetwork`, not to transform.

**Follow-on:** the per-algorithm design analysis of *how to bound the maximum
clique while reducing learning time* (the two clique-size scenarios, the MI
candidate-restriction lever, and the k-tree treewidth guard) is in
`docs/BN_bounded_clique_learning.md`, backed by
`scripts/bench_bn_learning_constraints.py` →
`results/bn_learning/bn_learning_dim100.csv`.
