# Accelerating Gibbs sampling for MOA / Markov-network EDAs (Problem P8)

MOA and other Markov-network EDAs (`learning/moa.py`, `markov.py`, `regularized_markov.py`)
generate each new population by **Gibbs sampling** (`sampling/gibbs.py`). The default
implementation is an outer Python loop over the `n_samples` individuals, each running
`r = IT·n·ln(n)` sweeps, each sweep updating `n` variables with a scalar
`rng.choice` — total **O(n_samples · n² · ln n) scalar draws**, which becomes
prohibitive as `n` grows (n=20 already ≈ 12 s for 300 samples here; it does not finish
at n≥40). This note reviews the fast-GS literature, assesses each method's feasibility
*inside an EDA*, and delivers an exact accelerated fast path.

## 1. Methods in the literature (`docs/papers_for_PROBLEMS/fast_GS/`)

| Method | Idea | Assumptions | Cost model |
|---|---|---|---|
| **Batched / vectorized chains** (standard practice; here) | run all `n_samples` chains at once with array ops (one table lookup + one categorical draw per variable, over all chains) | the sampler already needs *many* independent samples (true for EDAs) | removes the `n_samples` Python factor: O(n² ln n) *vectorized* steps of width `n_samples`; **exact** |
| **Chromatic / blocked GS** (Gonzalez et al. 2011; blocking discussed in Luu, Xu, Surjanovic, *Is Gibbs faster than HMC on GLMs?*, 2025) | colour the Markov graph; variables in one colour class are mutually non-adjacent → update them **simultaneously** | sparse graph (few colours); a colouring is available | a sweep costs `#colours` parallel updates instead of `n`; **exact** for a proper colouring |
| **Precomputed / cached conditionals, incremental index** (Shim, Vo, Vo, *Linear-Complexity Gibbs for GLMB Filtering*, IEEE TSP 2023; Shakya & Santana, *An EDA Based on the Local Markov Property and Gibbs Sampling*) | precompute each variable's Markov-blanket conditional once per model; update the neighbour-config index incrementally | conditionals fixed within a generation (true: model learned once/gen) | O(1) amortised per variable update; O(n) per sweep; **exact** |
| **Asynchronous / Hogwild Gibbs** (Terenin, Simpson et al., *Asynchronous Gibbs sampling*) | update variables in parallel without the sequential-scan lock, tolerating stale reads | weak enough dependence (Dobrushin-type condition) for the chain to stay close to the target | massively parallel; **approximate** — biased under strong dependence |
| **Local samplers** (Liu, Wang, Yin, *Local Gibbs Sampling Beyond Local Uniformity*, 2025) | answer a *marginal* query in time scaling with local structure, not `n`; perfect/local sampling | local-uniformity / spectral conditions on the distribution | sublinear per query; theoretical, hard to make generic |
| **Sliced Gibbs** (Ghosh & Ghosh, *Efficient and Fast Sampling … Sliced Gibbs Sampler*, 2026) | automated slice sampling of each conditional | **continuous** kernels | N/A for discrete EDAs |
| **Alternative samplers** (Luu et al. 2025 — GS vs HMC) | replace GS by HMC/NUTS where GS mixes slowly | differentiable / continuous relaxation | different regime; not a GS acceleration |
| **MOA reference** (Shakya & Santana, *A Markovianity based Optimisation Algorithm*) | defines MOA and its `r = n·ln(n)·IT` GS schedule | — | the baseline this work accelerates |

## 2. Feasibility inside the EDA framework

Three EDA-specific constraints decide feasibility: (i) the **model changes every
generation** (a freshly learned Markov network), so any per-model preprocessing must be
cheap enough to amortise over one generation's samples; (ii) it must stay **generic** over
pateda's Markov models (MOA's per-variable conditionals; MN-FDAG's `neighbors`); (iii)
**correctness** — the sampled population must follow the learned distribution.

* **Batched/vectorized chains — fully feasible, exact, generic, zero setup.** EDAs draw
  hundreds–thousands of samples per generation, and those chains are *independent*, so
  batching them is exact and needs no per-model analysis. This is the ideal first lever.
* **Chromatic/blocked — feasible, exact.** Needs a graph colouring each generation; a
  greedy colouring is O(n·degree), negligible vs learning. MOA graphs are sparse
  (bounded neighbourhood), so few colours. Extra speedup on top of batching. Good second
  step.
* **Precomputed/incremental — feasible, exact, small gain.** The conditionals are already
  precomputed per generation; the only extra win is incremental neighbour-index updates.
  Low priority once batching removes the Python overhead.
* **Asynchronous/Hogwild — feasible but approximate/risky.** The learned model can be
  strongly dependent (that is the point of a multivariate EDA), where async GS is biased.
  Only attractive for GPU scale, and even then batching independent chains already gives
  the parallelism *without* the bias.
* **Local samplers / sliced Gibbs / HMC — not feasible/generic now** (theoretical,
  continuous, or a different sampler class).

## 3. Ranking (expected speedup vs implementation cost)

| Rank | Method | Speedup | Impl cost | Correctness | Verdict |
|---|---|---|---|---|---|
| **1** | **Vectorized batched chains** | **very high** (removes the `n_samples` loop; ~100× measured) | **low** (done) | exact | **implemented** ✅ (`vectorized=True`) |
| 2 | Chromatic / blocked GS | ~10 % extra on CPU; the enabler for GPU/parallel | medium (per-gen colouring) | exact | **implemented** ✅ (`chromatic=True`) |
| 3 | Precomputed / incremental index | modest | low | exact | fold in opportunistically |
| 4 | GPU (numpy→cupy/torch) of #1 | high at very large n·n_samples | medium (heavy optional dep) | exact | future |
| 5 | Asynchronous / Hogwild | high (parallel) | medium | approximate | only if #1/#2 insufficient |
| — | Local / sliced / HMC | — | high | — | not generic for discrete EDAs |

## 4. Prototype and benchmark

`sampling/gibbs.py` gains an **opt-in `vectorized=True`** flag (default `False` →
original behaviour byte-for-byte). When set and the model uses the MOA per-variable
conditional layout, `_gibbs_sample_vectorized` runs **all chains in parallel**: each
variable update gathers every chain's neighbour configuration, indexes the conditional
table once (`pop[:, neighbours] @ acc`), and draws all chains with one inverse-CDF step
(`_vectorized_choice`). It is **exact** — the `n_samples` chains are independent, so
batching changes nothing about the distribution. Non-MOA models fall back silently.

A **second opt-in path, `chromatic=True`** (blocked Gibbs), is also implemented:
`_greedy_coloring` (Welsh-Powell) colours the Markov graph so same-colour variables
are mutually non-adjacent, and each sweep updates a whole colour class in one batched
draw (`_vectorized_choice_batch`), cutting the categorical draws per sweep from `n` to
`#colours`. It is **exact** (a valid blocked-Gibbs update) and implies the batched-chains
path. On MOA's sparse graphs the colouring finds very few colours (3 in the benchmarks),
and it is ~10 % faster than the plain vectorized path *on CPU* — the ragged per-variable
table lookups still dominate there, so batching only the draw is a modest gain. Its
principal value is that it reduces the **sequential depth** of a sweep from `n` to
`#colours`, which is the structure a GPU/parallel implementation needs (and it issues
`#colours` RNG calls per sweep instead of `n`).

**Correctness** (`tests/test_fast_gibbs.py`): on an independent-variable model **both**
fast paths recover the exact marginals (max error 0.004 at 20 000 samples); on a
2-variable chain both recover the exact conditional `P(x1|x0)`; both match the standard
sampler's marginals on a learned MOA model; and the greedy colouring is verified proper
(no adjacent variables share a colour). **MOA end-to-end**: on OneMax
(n=16, 5 seeds) both samplers reach the optimum (`1.000 ± 0.000`) — the acceleration does
not change solution quality.

**Speed** (`scripts/benchmark_fast_gibbs.py`, seed 111, 300 samples, IT=3;
`results/fast_gibbs/`):

| n | standard | vectorized | speedup |
|--:|--:|--:|--:|
| 10 | 2.39 s | 0.024 s | **101×** |
| 20 | 12.1 s | 0.120 s | **101×** |
| 40 | *intractable* | 0.29 s | — |
| 80 | *intractable* | 2.84 s | — |
| 160 | *intractable* | 13.1 s | — |

The standard sampler is already ~12 s at n=20 and does not finish beyond n≈25 here; the
vectorized path handles n=160 in ~13 s at the same quality. Figures (no titles):
`fast_gibbs_time.eps`, `fast_gibbs_quality.eps`.

## 5. Beyond vectorization — the asymptotic levers (a 100× constant factor is not enough)

Vectorization removes the `n_samples` **constant factor**; the per-generation work is
still **O(n_samples · n² · ln n)** (each of `IT·n·ln n` sweeps visits `n` variables).
For genuinely large `n` that `n²·ln n` dominates, so further methodological gains must
attack the *algorithm*, not the constant. Ranked by asymptotic payoff:

1. **Exploit structure — sample exactly, skip MCMC entirely (the biggest win).** Gibbs
   is only needed for *loopy / high-treewidth* models. When the learned Markov network is
   **sparse with bounded treewidth**, its distribution factorizes and can be sampled
   **exactly in O(n · 2^tw) per individual with no iterations at all** (a single
   junction-tree / running-intersection forward pass) — versus Gibbs' `IT·n·ln n` sweeps
   *plus* mixing bias. This is the discrete analogue of "linear-complexity Gibbs by
   structure" (Shim, Vo, Vo 2023) and the local-Markov-property view (Shakya & Santana).
   **pateda already has this**: MN-FDA learns a treewidth-bounded running-intersection
   forest and samples it exactly with `SampleFDA` (and the `JT_*` bounded-BN family from
   P1). So the highest-leverage change for MOA at scale is *structural*: **bound the
   treewidth of the learned Markov network and route it to exact factorized sampling,
   reserving Gibbs only for models that are truly loopy.** This removes the `ln n` mixing
   factor and the MCMC bias, and turns the n² sweep cost into a single O(n·2^tw) pass.

   *Empirical evidence* (same learned population, 300 samples): exact factorized
   sampling (`SampleFDA` on an MN-FDA model, no iterations) vs the **vectorized**
   Gibbs — the gap **widens with n** because exact is ~linear and Gibbs is ~quadratic:

   | n | vectorized Gibbs | exact factorized (`SampleFDA`) | ratio |
   |--:|--:|--:|--:|
   | 80  | 3.06 s | 0.047 s | 65× |
   | 160 | 14.5 s | 0.099 s | 147× |
   | 320 | 67.5 s | 0.203 s | **332×** |

   i.e. structure exploitation buys another ~2–330× *on top of* vectorization, and the
   advantage keeps growing — the actual answer to "100× is not enough for large n".

2. **Cut the iteration count `r = IT·n·ln n`.** The `n·ln n` schedule is a
   conservative mixing heuristic. For sparse/low-treewidth models the chain mixes far
   faster; an **adaptive iteration count** (convergence diagnostics, or `r` scaled by the
   graph's mixing time rather than `n`) can shave a large factor. Low risk, complements
   both the exact route (where it becomes moot) and the loopy route.

3. **Chromatic / blocked GS — reduce sequential depth for parallel hardware.**
   **Implemented** (`chromatic=True`): colouring the graph lets a whole colour class
   update at once. On CPU/numpy this is a modest ~10 % gain (variables in a class have
   ragged neighbour sets/tables, so they cannot share one table-lookup op — only the draw
   is batched), but it cuts the *sequential depth* of a sweep from `n` to `#colours`,
   which is the enabling step for a **GPU** implementation (numpy → cupy/torch) where the
   batched chains × colour-parallel width give the real large-`n` throughput. Exact.

4. **Asynchronous / Hogwild GS** — parallel updates with stale reads; only for the loopy
   case at massive scale, and approximate (biased under strong dependence, which is common
   in a multivariate EDA), so a last resort.

**Net:** for larger problems the recommended path is **structure-first** — bound the
treewidth and sample exactly (already available in pateda) — with vectorized (and later
chromatic/GPU) Gibbs kept as the fallback for models that must remain loopy. Vectorization
is the right, low-risk first step; it is necessary but, as the reviewer notes, not
sufficient alone at very large `n`.

## 6. Conclusion — does any method make MOA meaningfully more competitive?

**Yes.** The vectorized batched-chains fast path is exact, generic, low-risk, and gives
a **~100× speedup at small n and, more importantly, makes previously-intractable sizes
(n ≥ 40) runnable** — directly addressing the dimensionality cost that made GS-based
EDAs uncompetitive. It changes neither the sampled distribution nor MOA's solution
quality. A second exact path, **chromatic (blocked) GS** (`chromatic=True`), is also
implemented; it cuts the per-sweep draws from `n` to `#colours` on MOA's sparse graphs
(~10 % extra on CPU, and the enabling structure for a future GPU backend). For truly
large `n` the decisive lever is **structure exploitation** (§5): bound the treewidth and
sample exactly (already in pateda for MN-FDA / `JT_*`), which grows to 65–332× *on top of*
vectorization and keeps widening with `n`. The remaining literature methods (asynchronous
GS, local samplers, sliced Gibbs, HMC) are higher-effort or not generic for discrete EDAs.
Recommendation: keep the default paths off for exact backward compatibility; enable
`vectorized=True` / `chromatic=True` for loopy Markov models at scale, and prefer
**bounded-treewidth models with exact factorized sampling** when the structure allows.
