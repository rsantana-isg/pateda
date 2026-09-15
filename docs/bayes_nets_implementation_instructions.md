# Implementation instructions for `bayes_nets` — DG-search speed-ups and EBNA warm-start

**Audience.** The agent extending the `bayes_nets` library.
**Goal.** After these additions, the downstream `pateda` library will build **five
HBOA-Light variants (A1–A5)** and give the **EBNA family a warm-started
add/delete/reverse search** that clearly departs from LFDA. This document is the
contract: it fixes the *public API* (method strings, class names, keyword
arguments, defaults, return types) that `pateda` will call, plus the behaviour and
acceptance tests for each item.

**Read first (shipped in `docs/` inside the `bayes_nets` repo):**
`Fast_DG_Learning.md` (the ranked rationale for A1–A5 and Part B), and the papers
in `docs/Fast_DG_Learning/`. `LFDA_departure_from_EBNA.md` explains the EBNA/LFDA
separation. The present file supersedes those where they disagree on API names.

---

## 0. Current architecture (verified — do not re-derive)

- `BayesianNetwork.fit(data, method="bic", max_parents=None, alpha=1.0,
  ordering=None, limit_table_size=True, *, permutation=None,
  interaction_matrix=None, sample_weights=None, local_structure=None,
  **learn_kwargs)` → calls `learn_structure(...)` then, if `local_structure in
  {"dt","dg"}`, `learn_local_structure(...)`, else `learn_parameters(...)`.
- `learn_structure(..., **learn_kwargs)` dispatches `method` → a learner class in
  `structure_learning.py`. It already forwards `permutation`,
  `interaction_matrix`, `sample_weights`, and named extras (`treewidth_bound`,
  `n_ktrees`, `seed`, `fs_importance`, `rfe_selector`).
- **`method="dg"` → `DecisionGraphLearner`**, which runs
  `StableHillClimbLearner` (add/delete/reverse, `max_iter=500`) whose scorer is
  `DecisionGraphBayesianScorer`. **Every candidate move rebuilds the full decision
  graph (grow K2 tree + `_merge_leaves`, an O(#leaves²)-per-sweep merge) from
  scratch, rescanning `data[idx, p]` for every candidate parent at every node.**
  This nested cost is what makes HBOA ~9 h/run at n=100.
- `method="dt"` → `DecisionTreeLearner` = same `StableHillClimbLearner` but with
  `DecisionTreeMDLScorer` (MDL tree, **no merge step**).
- Scorers live in `scoring.py`: `ScoringMethod` (abstract, `local_score(var,
  parents, data, cardinality)`, `.with_weights(sample_weights)`),
  `BICScoringMethod`, `AICScoringMethod`, `K2ScoringMethod`,
  `DecisionTreeMDLScorer(alpha, sample_weights, max_tree_depth)`,
  `DecisionGraphBayesianScorer(alpha, sample_weights, max_tree_depth)`.
- The **final, samplable** compact CPDs are built by
  `local_structure.py:learn_local_cpd(var, parents, data, cardinality,
  method="dt"|"dg", alpha=1.0, sample_weights=None, max_depth=None)` →
  `LocalStructureCPD` (has `max_depth`; **no** `max_leaves`, **no** score switch).
  `BayesianNetwork.learn_local_structure(data, structure, alpha, sample_weights)`
  calls it per variable; `LocalStructureSampler` samples it.
- `StableHillClimbLearner.learn` initialises `adjacency = np.zeros(...)`
  (structure_learning.py ≈ line 641). **There is no warm-start.**
- Candidate-restriction helpers already exist: `mi_candidate_mask`,
  `mi_variable_ordering`, `elasticnet_candidate_mask` (exported).

## 1. Ground rules (apply to every item)

1. **Backward compatibility is mandatory.** All new parameters must be
   keyword-only with defaults that reproduce today's behaviour bit-for-bit.
   Existing `pateda` callers (`LearnEBNA`, `LearnHBOA`, `LearnSARTRE`,
   `LearnBINOTEARS`, `LearnPCBN`, `_LearnDGRefined`) must keep working unchanged.
2. **`sample_weights` contract (unchanged):** a probability vector over rows
   summing to 1, turned into effective counts `w = sample_weights * N`; `None`
   means uniform. Every new scorer/learner must honour it identically.
3. **Weighted counts everywhere**, Laplace/Dirichlet smoothing on top, exactly as
   the existing scorers do (see `scoring.py:_log_likelihood`, `_effective_weights`).
4. **Determinism:** given a fixed `seed`/inputs, learners return identical
   structures across runs. New randomised steps take a `seed`/`rng`.
5. **New `method=` strings and class names must match §5 exactly** — `pateda`
   hard-codes them.
6. **Every item ships with unit tests** (see per-item "Acceptance"). Add them under
   the `bayes_nets` test suite; keep the existing suite green.
7. When in doubt about a scoring formula, prefer the **exact** form in the cited
   paper (in `docs/Fast_DG_Learning/`) and document the equation in the docstring.

---

## 2. PRIORITY 1 — EBNA warm-start + penalized-K2 (separates EBNA from LFDA)

### 2.1 `initial_structure=` warm-start for the add/delete/reverse hill-climbers
**Why:** LFDA is add-only greedy from an arc-less start *every generation*; the
original EBNA (Larrañaga et al. 2000) uses Algorithm B for the first model then
**add/delete/reverse local search warm-started from the previous generation's
DAG**. Warm-start is the missing capability that lets `pateda` implement that.

**Change `StableHillClimbLearner` and `TabuHillClimbLearner`:**
- Add a keyword-only parameter to **`.learn(...)`** (preferred over `__init__` so
  the same learner instance can be reused across generations):
  ```
  def learn(self, data, n_vars, cardinality, *, permutation=None,
            interaction_matrix=None, sample_weights=None,
            initial_structure=None):   # NEW
  ```
- Semantics: when `initial_structure` is not `None`, initialise
  `adjacency = np.asarray(initial_structure, dtype=int).copy()` instead of zeros.
  It must be an `(n_vars, n_vars)` 0/1 adjacency (`adjacency[u, v]=1` ⇒ edge
  u→v, matching the library convention). **Validate** it: square, 0/1, acyclic
  (raise `ValueError` otherwise), and consistent with `interaction_matrix`/
  `permutation` constraints (silently drop edges that violate `allowed[v]` or
  `max_parents`, or raise — your choice, but **document it**). The hill-climb then
  proceeds with add/delete/reverse from that seed; everything else unchanged.
- `initial_structure=None` ⇒ **identical to today** (zeros).

**Thread it through `fit`/`learn_structure`:** add `initial_structure=None` as a
keyword to `learn_structure(...)` and forward it to the `stable_hc`/`tabu`
branches only (ignore, with a warning, for methods that cannot use it). `fit`
already forwards `**learn_kwargs`, so `pateda` will call:
```python
bn.fit(data, method="stable_hc", max_parents=k, alpha=a,
       sample_weights=w, initial_structure=prev_adjacency)
```

**Acceptance:**
- With `initial_structure=None`, results byte-identical to current `stable_hc`.
- Passing the *true* DAG as `initial_structure` on data sampled from it returns
  that DAG unchanged (no improving move) — verifies the seed is honoured.
- Warm-starting from the previous step's result on slowly-changing data reaches
  the same local optimum in **fewer iterations** than from zeros (assert iteration
  count drops). Cyclic/invalid `initial_structure` raises `ValueError`.

### 2.2 Penalized-K2 scorer (`k2_pen`) with automatic per-variable parent bound
**Why:** completes the faithful `EBNA_K2+pen` of Larrañaga et al. (2000):
`log p(D|S) − f(N)·dim(S)` with the Etxeberria et al. (1997) theorem that bounds
each variable's parent count automatically.

**Add a scorer** `K2PenScoringMethod(ScoringMethod)` in `scoring.py`:
```
K2PenScoringMethod(alpha=1.0, sample_weights=None, penalty="bic")
# local_score = K2ScoringMethod.local_score  -  f(N) * dim_local
# dim_local = n_parent_configs * (k - 1)         (free params of this CPD)
# penalty="bic": f(N) = 0.5*log(N);  penalty="aic": f(N)=1;  penalty=float: f(N)=that constant
```
Reuse `K2ScoringMethod` for the marginal-likelihood term; subtract the explicit
penalty. Register `method="k2_pen"` in `learn_structure` dispatch, using
`GreedyHillClimbLearner` (add-only, matching the paper's Algorithm B) with this
scorer — mirror the existing `bic` branch.

**Etxeberria automatic parent bound (optional but requested):** add a helper
`etxeberria_max_parents(cardinality, n_samples, f_N) -> np.ndarray` returning a
per-variable parent-count cap (Theorem 1 of Etxeberria, Larrañaga & Picaza 1997,
restated in `docs/EBNA_LFDA_papers/EBNA_Larranaga.pdf` eq. 9). The `k2_pen` branch
should accept `max_parents=None` and, in that case, use this per-variable bound to
prune the candidate search. Document the equation.

**Acceptance:** `k2_pen` with `f(N)=0` reproduces plain `k2`; increasing `f(N)`
yields monotonically sparser graphs; `etxeberria_max_parents` matches the worked
example in the paper (n=20 mixed-cardinality example, X₈ bound = 5).

---

## 3. PRIORITY 2 — A-series primitives for the five HBOA-Light variants

Each Ax below states the **pateda-visible capability** and the **bayes_nets work**.
§5 lists the exact `fit(...)` call each HBOA-Light variant will make.

### A1 — decision-tree CPDs instead of decision graphs *(mostly verify)*
**Capability:** `method="dt", local_structure="dt"` already runs end-to-end.
**bayes_nets work:** (a) **benchmark** `dt` vs `dg` structure-search time at n∈{32,
64,100} (selected set N≈100, `max_parents=6`) and record it in a short note — A1's
value is empirical. (b) Confirm `DecisionTreeLearner` honours `interaction_matrix`,
`sample_weights`, and `max_tree_depth` (it forwards them today except
`sample_weights` — **fix:** `DecisionTreeLearner.learn` and
`DecisionGraphLearner.learn` must pass `sample_weights` into the scorer via
`DecisionTreeMDLScorer(..., sample_weights=sample_weights)` — they already do — but
they **drop `sample_weights` when calling `StableHillClimbLearner.learn`**;
ensure the weights reach parameter estimation too). No new public API.

### A2 — top-k mutual-information candidate pruning + adaptive parent bound
**Capability:** restrict the DG/DT search to the top-k MI candidate parents per
variable (turns the O(n) candidate loop into O(k)), plus an adaptive in-degree cap.
**bayes_nets work:**
1. **`mi_candidate_mask(data, n_vars, cardinality, top_k, sample_weights=None)`
   already exists, is symmetric, honours `sample_weights`, and returns a 0/1
   `(n_vars, n_vars)` matrix usable directly as `interaction_matrix`** — reuse it
   as-is; no signature change. (Confirm it is exported.)
2. Add a convenience so `pateda` need not precompute the mask: accept
   **`candidate_parents=None | "mi:<k>"`** in `fit`/`learn_structure`. When
   `candidate_parents="mi:20"`, internally build the top-20 MI mask (AND it with any
   supplied `interaction_matrix`) and pass it down. Default `None` = today.
3. Confirm `interaction_matrix` reaches the `dt`/`dg`/`stable_hc` learners (it does
   for dt/dg via `_build_allowed_parents`; verify for the local-structure path).

**Acceptance:** on a chain/blocks problem, `candidate_parents="mi:4"` recovers the
same edges as unrestricted search among the true neighbours, with measured
speed-up; mask is symmetric and honours `sample_weights`.

### A3 — cached sufficient statistics / naive-Bayes "IIG" (O(m·n) split scoring)
**Why:** the DG/DT scorers recompute leaf statistics by rescanning `data[idx, p]`
for **every** candidate parent at **every** node (Su & Zhang 2006, *A Fast Decision
Tree Learning Algorithm*, `docs/Fast_DG_Learning/`). Precompute per-variable joint
counts once and score splits from the cache → factor-n speed-up.
**bayes_nets work:** add **fast scorer variants** that consume cached sufficient
statistics:
- A `SufficientStats` helper (or reuse existing count utilities) computing, once
  per `local_score`/per generation, the weighted joint counts needed for candidate
  splits (per (var, candidate-parent) contingency, and per parent-config leaf
  counts along the growing path).
- New scorers **`FastDecisionTreeMDLScorer`** and **`FastDecisionGraphBayesianScorer`**
  (same public constructor as their non-fast versions: `(alpha=1.0,
  sample_weights=None, max_tree_depth=None)` **plus** `max_leaves=None` — see A4),
  computing the identical score to the exact versions (assert equality in tests) but
  using cached counts and the naive-Bayes independent-information-gain approximation
  for candidate ranking. Where the IIG approximation is used for *ranking* splits,
  the accepted split's score must still be the exact score (approximate to choose,
  exact to accept), so results match the exact scorer within a documented tolerance.
- Wire them behind **`fit(..., fast_local_scoring=True)`** (keyword, default
  `False`) for `method in {"dt","dg"}`, so `pateda` opts in explicitly.

**Acceptance:** on random data, `Fast*Scorer.local_score == *Scorer.local_score`
for the accepted structure (exact) or within tolerance for ranking; wall-clock of
`method="dg", fast_local_scoring=True` is materially lower than the exact path at
n∈{48,64,100} (report the numbers).

### A4 — bounded local structure (`max_leaves`) + split-score switch
**Capability:** cap the local structure size and pick the split score.
**bayes_nets work:**
1. Add **`max_leaves: Optional[int] = None`** to `DecisionTreeMDLScorer`,
   `DecisionGraphBayesianScorer` (and the Fast variants), to `DecisionTreeLearner`,
   `DecisionGraphLearner`, and to **`learn_local_cpd`** and
   `learn_local_structure`. Semantics: stop splitting once the tree/graph reaches
   `max_leaves` distinct leaves (in addition to the existing `max_depth`/
   `max_tree_depth` and the positive-gain stop). `None` = today.
2. Add a **`split_score: {"mdl","bic","k2"}`** selector so a *decision graph*
   structure can be grown with the cheaper MDL/BIC split gain instead of the K2
   gain (Mühlenbein & Mahnig note BDe/K2 is more expensive and prefers denser
   nets). Concretely: give `learn_local_cpd` and the DG learner/scorer a
   `split_score` argument; `"k2"` = today's behaviour for `dg`, `"mdl"`/`"bic"` =
   grow with the MDL gain but still allow leaf-merging (a cheaper DG). Keep
   `dt`'s default `"mdl"`.
3. Thread `max_leaves` and `split_score` through `fit(..., local_structure=...,
   max_leaves=..., split_score=...)` and the corresponding `learn_kwargs`.

**Acceptance:** `max_leaves=1` ⇒ a single leaf (marginal CPD); increasing
`max_leaves` monotonically increases `n_distinct_leaves` up to the unbounded value;
`split_score="mdl"` on a `dg` build is faster than `"k2"` and yields a valid,
samplable `LocalStructureCPD`.

### A5 — non-search decision-graph construction (`dg_ndg`, linear in nodes)
**Why:** replace the *combinatorial* DG search (StableHC × per-candidate rebuild)
with a **single** cheap pass: grow one decision tree, then greedily merge
equivalent leaves — the Naive Decision Graph / Tree-in-Tree recipe (Zhu & Shoaran
2021; NDG Algorithm 1, `docs/Fast_DG_Learning/`), whose cost is ~linear in the
number of nodes.
**bayes_nets work:** add a learner **`DecisionGraphNDGLearner`** and register
**`method="dg_ndg"`** in `learn_structure`:
```
DecisionGraphNDGLearner(max_parents=None, alpha=1.0, max_tree_depth=None,
                        max_leaves=None, split_score="mdl", seed=None)
.learn(data, n_vars, cardinality, *, permutation=None,
       interaction_matrix=None, sample_weights=None) -> adjacency
```
Algorithm: for each variable, greedily grow **one** decision tree over the allowed
candidate parents (respecting `interaction_matrix`, `max_parents`, `max_depth`,
`max_leaves`) using cached statistics (reuse A3), then run one greedy
leaf-merge pass (NDG). The variable's parent set = the split variables used; union
across variables → adjacency (break cycles with the existing
`_acyclic_orientation`-style repair if needed, or grow under a permutation/cycle
guard). It must also produce the compact CPDs (so `local_structure="dg"` sampling
works) — either return them or make `learn_local_structure` reuse the trees.
**Contrast with `dg`:** `dg_ndg` does **not** call `StableHillClimbLearner`; it is a
one-shot constructive learner. This is the core new algorithm.

**Acceptance:** on data with clear context-specific structure, `dg_ndg` recovers
comparable structure/quality to `dg` at **an order-of-magnitude less time** at
n=64/100 (report the numbers); output is a valid DAG whose local CPDs sample
correctly (KL to the `dg` model within tolerance on a known distribution).

---

## 4. PRIORITY 3 — longer-term (interfaces only; implement if time allows)

These are not needed for the five HBOA-Light variants but are the Part-B items of
`Fast_DG_Learning.md`. Provide the listed entry points; full implementation can
follow later.
- **DTSL (Markov networks):** `learn_markov_structure(data, cardinality, method=
  "dtsl", *, sample_weights=None, max_parents=None)` returning a set of conjunctive
  features / an undirected structure (Lowd & Davis 2014). Also a
  `decision_tree_to_features(tree) -> list[feature]` helper.
- **GSP graph learning:** `learn_graph_smoothness(X, *, alpha, beta) -> Laplacian/
  adjacency` (Dong et al. 2019), for the continuous/GMRF path.
- **PDG:** a `ProbabilisticDecisionGraph` representation + a `bn_to_pdg(bn)`
  compiler (Jaeger et al. 2006). Largest item; specify the class skeleton only.

---

## 5. Exact downstream usage (freeze these signatures)

After the above, `pateda` will add the following. **The `method=` strings, keyword
names, and return contracts below must match your implementation.**

**Five HBOA-Light variants** (all: `SampleLocalStructureBN` sampler,
restricted-tournament replacement; only the structure/CPD learning differs). Each
maps to one `bn.fit(...)` call inside a pateda `LearningMethod`:

| Variant | `bn.fit(...)` call (n_vars, cardinality on the BN; data/sample_weights per generation) |
|---------|----------------------------------------------------------------------------------------|
| `HBOA_Light_A1` (DT) | `fit(data, method="dt", local_structure="dt", max_parents=6, alpha=a, sample_weights=w)` |
| `HBOA_Light_A2` (MI-pruned) | `fit(data, method="dg", local_structure="dg", max_parents=6, alpha=a, sample_weights=w, candidate_parents="mi:20")` |
| `HBOA_Light_A3` (cached stats) | `fit(data, method="dg", local_structure="dg", max_parents=6, alpha=a, sample_weights=w, fast_local_scoring=True)` |
| `HBOA_Light_A4` (bounded+MDL) | `fit(data, method="dt", local_structure="dt", max_parents=6, alpha=a, sample_weights=w, max_leaves=32, split_score="mdl")` |
| `HBOA_Light_A5` (NDG) | `fit(data, method="dg_ndg", local_structure="dg", max_parents=6, alpha=a, sample_weights=w)` |

For every variant, after `fit`, `pateda` reads `bn.to_adjacency_matrix()` and
`bn.cpds` and samples with the existing `SampleLocalStructureBN`. **Therefore
`bn.cpds` must carry the compact `LocalStructureCPD` objects for the
`local_structure`-using variants exactly as `method="dg"/"dt"` does today** — do
not change that storage contract.

**EBNA departure from LFDA** (pateda side, enabled by §2):
- `EBNA_BIC`: a *stateful* learner that, from generation 2 on, calls
  `fit(data, method="stable_hc", max_parents=2, alpha=a, sample_weights=w,
  initial_structure=prev_adjacency)` (generation 1: `method="bic"` add-only =
  Algorithm B). `prev_adjacency = bn.to_adjacency_matrix()` from the previous
  generation.
- `EBNA_K2`: `fit(..., method="k2_pen", alpha=a, sample_weights=w)` (with
  `max_parents=None` → Etxeberria bound), giving the `EBNA_K2+pen` of the paper.
- `LFDA` stays `method="bic"` add-only `GreedyHillClimbLearner` from scratch each
  generation — unchanged — so the two now genuinely differ in search strategy.

**Non-negotiable invariants for §5 to hold:**
1. `fit(method="stable_hc", initial_structure=A)` learns from `A` and returns a DAG.
2. `fit(method="dg_ndg", local_structure="dg")` populates `bn.cpds` with samplable
   `LocalStructureCPD`s.
3. `candidate_parents="mi:k"`, `fast_local_scoring=True`, `max_leaves`, and
   `split_score` are accepted by `fit` and are **no-ops at their defaults**.
4. Every new path honours `sample_weights` (customized-selection weighting) — this
   is essential; the pateda EDAs pass a non-uniform `p` every generation.

---

## 6. Suggested order of work
1. §2.1 warm-start (`initial_structure`) — unblocks the EBNA departure. Small.
2. A4 (`max_leaves`, `split_score`) and A2 (`mi_candidate_mask` signature +
   `candidate_parents`) — small, unlock two variants immediately.
3. A3 (`Fast*Scorer` + `fast_local_scoring`) — the main speed win; medium.
4. A5 (`DecisionGraphNDGLearner`, `method="dg_ndg"`) — the core new algorithm.
5. §2.2 `k2_pen` + Etxeberria bound.
6. A1 benchmark note + the `sample_weights`-to-parameter-learning fix.
7. Priority 3 interfaces if time permits.

Deliver a short `CHANGES.md` note listing the new `method=` strings, new keyword
arguments on `fit`/`learn_structure`, and new exported names, so the pateda side
can be wired without re-reading the source.
