# BN-based EDAs — naming analysis and corroboration (Problem P1)

**Task.** Corroborate whether keeping the *new* (tree-width-bounded / junction-tree)
BN-EDAs together with the *original* BN-EDAs in pateda is the correct design, and
then re-incorporate the original LFDA/BOA/EBNA implementations. See
`docs/List_PROBLEMS_pateda.txt` (first PROBLEM) and `docs/PATEDA_TASK_PLAN.md` (P1).

**Headline finding (important — the premise has partly shifted).**
The problem statement assumes that the canonical names `EBNA`, `BOA`, `LFDA`
now point to *modified* junction-tree/tree-width-bounded variants and that the
**original implementations were lost**. That is **not** the current state of the
repository:

* The canonical classes `EBNA`, `EBNA_BIC`, `EBNA_K2`, `EBNA_PC`, `BOA`, `LFDA`,
  `HBOA`, `HBOA_Light_A1..A5`, `SARTRE_EDA`, … in
  `src/pateda/algorithms/discrete.py` **are the faithful, unbounded, score-and-search
  originals**, documented against their source papers (Etxeberria & Larrañaga 1999;
  Larrañaga et al. 2000; Mühlenbein & Mahnig 1999; Pelikan et al. hBOA). They are
  exported from `src/pateda/algorithms/__init__.py`. **Nothing needs to be
  "recovered" — the originals are present and correct.**
* The tree-width-**bounded** ("junction-tree") variants are the `BND{k}_{base}`
  and `BND{k}_{base}_MPC` families. They are **not library classes**: they are
  built on the fly, only inside `scripts/compare_bn_mnfda_pbo.py`, from
  `LearnBoundedBN` (defined in `scripts/hboa_bounded_tw.py`). They do **not** occupy
  the canonical names.

So the two families **already coexist** (Option 1 / "keep both" is effectively
already realised). The real, remaining gap is narrower than the problem describes:
the bounded/junction-tree variants are second-class citizens living in a benchmark
script, without a systematic, discoverable name or a library home.

---

## 1. What each canonical BN-EDA actually does today (verified in source)

| Class (canonical) | Learner | Structure search | Tree-width bounded? | Faithful to |
|---|---|---|:--:|---|
| `EBNA` / `EBNA_BIC` | `LearnEBNA(score_metric="bic")` → `bayes_nets` BIC greedy | add-only greedy (BIC); `EBNA_BIC` warm-starts add/delete/reverse | **No** (only `max_parents` + optional `limit_joint_table_size`) | Larrañaga et al. 2000 |
| `EBNA_K2` | `LearnEBNA(score_metric="k2_pen")` | K2 marginal likelihood + explicit penalty + Etxeberria bound | No | Larrañaga et al. 2000 (`EBNA_K2+pen`) |
| `EBNA_PC` | `LearnEBNA(score_metric="stable_pc")` | constraint-based (PC-Stable) | No | Larrañaga et al. 2000 (`EBNA_PC`) |
| `BOA` | `LearnBOA(max_parents=3)` → BD/K2 greedy | greedy add (BDe/K2) | No | Pelikan et al. 1999 |
| `LFDA` | `LearnLFDA(bic_weight=α, max_parents=4)` | add-only greedy, weighted BIC penalty | No | Mühlenbein & Mahnig 1999 |
| `HBOA` / `HBOA_Light_A1..A5` | local-structure BN (decision tree/graph) + RTR niching | greedy dt/dg | No (unbounded — this is the variant that *freezes* at large n) | Pelikan & Goldberg hBOA |
| `SARTRE_EDA`, `BINOTEARS_EDA`, `PCBN_EDA`, … | order-based / continuous-relaxation learners | various | No | resp. papers |

Two orthogonal "efficiency" additions the problem refers to are present, but they
are **defaults on the shared EDA driver, not modifications baked into the BN
algorithms**, and each is individually faithful/benign:

* **Selection weighting.** The EDA driver (`core/eda.py`) supports
  `selection_weighting` (`"uniform"` default → weight vector `p = None`). With the
  default the learners receive **uniform** weights over the selected set — exactly
  equivalent to plain truncation selection. So the default introduces **no**
  deviation from the originals. (As the problem notes, "selection weighting could be
  kept since the uniform weights of selected solutions is equivalent to what these
  methods do." Corroborated.)
* **Probability smoothing.** Learners default to Laplace smoothing `alpha=1.0`. This
  is a standard, benign regulariser (avoids zero CPD entries → degenerate sampling);
  set `alpha=0` for pure maximum-likelihood if strict fidelity is wanted. It changes
  parameter *estimation*, not the *algorithm*.

**Sampling.** Canonical BN-EDAs sample with `SampleBayesianNetwork` (Probabilistic
Logic Sampling / ancestral sampling in topological order) — the textbook BN sampler,
not a junction-tree/block sampler. Junction-tree machinery is used only by the
FDA/MN-FDA factorisation samplers (`sampling/fda*.py`) and by the *bounded* variants
(where the k-tree scaffold yields a junction tree "for free").

**Sampling never needs a bounded treewidth (important correction).** PLS draws each
variable, in a topological order of the learned DAG, from its CPD conditioned on the
*already-sampled parents* (verified: `SampleBayesianNetwork.sample` → `_topological_sort`
+ per-node `cpd[parent_config, :]`; identical to the C++ `CBayesianNetwork::Simulate` in
`external_code/cpp_EDAs/BayesianNetwork.cpp`, which walks `m_ordered` and indexes
`Probabilities(node, instance)`). Its cost is **linear in n and exponential only in the
maximum in-degree** (the family/CPD table `∏ card(parents)·card(var)`), never in
treewidth — because PLS uses the factorisation directly and never moralises,
triangulates, or marginalises. So with `max_parents` capped (which EBNA/LFDA/BOA all do
— the C++ even hard-truncates parents at `MAXPARENTSBN` inside `Probabilities`),
**sampling is always feasible at any treewidth.** Treewidth governs a *different*
operation — exact inference: marginals, the partition function, and the **most-probable
configuration (MPC)**, whose junction-tree/max-product cost is `2^tw`. That is the only
place the bound is required, and it is exactly why the bounded family's MPC (`_MPC` /
MN-FDA-P analogue) is tractable while the originals' MPC is not (§2).

### Where the tree-width control lives

Tree-width bounding is **not** in the canonical classes. It is the Phase-2 **MI
k-tree scaffold** (`scripts/hboa_bounded_tw.py`): build an MI-guided k-tree, confine
every variable's parents to its attach-clique (size ≤ k), so the moral graph's
treewidth is ≤ k *by construction* and a junction tree is obtained without a
moralize/triangulate step. Applied via `LearnBoundedBN`, this converts any base
BN-EDA into a bounded ("junction-tree") variant `BND{k}_{base}`. Evidence and
guarantees: `docs/BN_treewidth_phase012_results.md`, `docs/BN_bounded_clique_learning.md`
(0/99 treewidth-bound violations across 11 BN-EDAs × 3 dims × k∈{4,8,12}).

**This is the crux for naming.** A `BND{k}_EBNA_K2` is *not* the original `EBNA_K2`:
it learns a k-tree-constrained network (a junction tree of clique size ≤ k+1), which
is precisely the "learns a junction tree using BN-learning methods" object the
problem wants renamed. The original `EBNA_K2` is unbounded score-and-search. **They
must not share a name — and today they do not.**

---

## 2. How the originals avoid "freezing" (tree-width control in the papers/code)

The problem asks specifically how LFDA, BOA, HBOA and EBNA keep the model tractable.
In the *original* algorithms the control is the **`max_parents` (k_max) cap** plus the
score's complexity penalty — **not** an explicit treewidth bound:

* **LFDA** — `k_max` on parents + tunable MDL/BIC penalty weight α (`bic_weight`);
  denser networks are penalised, sparser preferred. (Mühlenbein & Mahnig 1999, Eq. 1.21.)
* **EBNA** — `max_parents` cap + BIC/AIC or penalised-K2 score; `EBNA_K2+pen` adds the
  Etxeberria et al. (1997) *automatic per-variable parent bound*. (Larrañaga et al. 2000.)
* **BOA** — `max_parents` cap on the BDe/K2 greedy add. (Pelikan et al. 1999.)
* **hBOA** — local structure (decision trees/graphs) compresses CPDs, but the *global*
  network is **unbounded in treewidth**; the decision-graph variants (A2/A3) time out at
  n≥100 with treewidth 12–119 in `docs/BN_treewidth_phase012_results.md`, Phase 0.
  `max_parents` bounds each family but **not** how families chain after moralisation.

**What the unbounded treewidth actually blocks (correction — it is *not* sampling).**
As established above, PLS sampling never needs a bounded treewidth. The Phase-0
"time-outs" are two distinct, non-sampling costs:

1. **Exact inference / MPC.** Computing marginals or the most-probable configuration is
   `2^tw`; at treewidth 12–119 it is hopeless. So the *originals cannot offer an exact
   MPC in the general case* — this is the real capability gap the bounded family closes
   (its treewidth-≤-k junction tree makes exact MPC always feasible; the `_MPC` variants).
2. **Structure-learning cost.** The Phase-0 time-outs themselves are the *dense
   decision-graph search* blowing up (a learning-time cost), tamed by MI candidate
   restriction — a separate issue from both sampling and inference.

**Conclusion:** `max_parents` bounds the *family/CPD* size (treewidth "scenario 2") —
enough for **sampling** and for **BIC/K2 learning** — but the *moralised+triangulated*
treewidth ("scenario 1") is left unbounded, which makes **exact inference (MPC)**
intractable and lets the dense-dg *learning* search explode. The bounded (`BND{k}` / `JT_`)
variants add the missing scenario-1 guarantee, so exact MPC becomes tractable and the
candidate restriction also speeds learning. This confirms the two families are genuinely
different objects and both are worth keeping: the originals for fidelity/small-to-medium n
(sampling-only EDAs), the bounded variants for scaling and for exact-MPC use at large n.

### How the variable ordering (which constrains parents) is set, per method

"Order of the parents" has two meanings; only the first is a modelling choice. (a) The
*variable ordering* that decides **which** variables may be a node's parents (parents
must precede the node) — this enforces acyclicity and, for the k-tree scaffold, the
treewidth bound. (b) The *index order of parents inside a CPD* (the mixed-radix digit
order in `parent_config`) — pure bookkeeping; it changes the table layout, not the
distribution. Sense (a), per method:

| Method (pateda `method`) | Variable ordering | Acyclicity | Order source |
|---|---|---|---|
| `EBNA_BIC` (`bic`), `EBNA_K2` (`k2_pen`), `LFDA` (`bic`) | **none / emergent** | cycle detection (`_would_create_cycle`) | greedy add/(delete) of best-scoring arc; a topological order is derived from the finished DAG only for sampling |
| `BOA` (`k2`) | **fixed a-priori permutation** | predecessors-only ⇒ acyclic by construction | `LearnBOA` passes `ordering=np.arange(n_vars)` — the **identity `[0…n-1]`** by default (constructor `ordering=` overrides; `bayes_nets` offers `mi_/feature_importance_/rfe_variable_ordering` and `FeatureImportanceK2Learner`/`RFEK2Learner`). Fixed, not reshuffled per generation, not data-driven |
| `EBNA_PC` (`stable_pc`) | **order-independent** | CI-test skeleton + v-structure/Meek orientation | none needed (PC-Stable is deterministic w.r.t. input order) |
| `SARTRE` (`sartre`) | **given permutation** | order-based | group-sparse regression prunes edges to predecessors of a supplied order |
| `JT_*` / `BND{k}_*` (all bases) | **MI-degree scaffold order** | predecessors within k-tree clique | `build_mi_ktree` orders by descending MI-degree (hubs first), passed as `permutation=` with `interaction_matrix=ktree`; this order is *also* a perfect elimination order of the k-tree ⇒ acyclic **and** treewidth ≤ k **and** the junction tree — which is precisely why JT's exact MPC is always feasible |

So among the *originals*, **BOA is the only one that rides on a fixed permutation, and that permutation is the identity `[0…n-1]`** by default (hence order-sensitive: variable `i` can parent `j` only if `i<j`, regardless of the data). `EBNA_K2` does **not** use a fixed order — its `k2_pen` is greedy-with-cycle-detection.

**Cross-implementation note (`external_code/cpp_EDAs`).** The C++ EDAs implement **only
EBNA** (`CBayesianNetwork::LearnEBNALocal`): a greedy add/delete search where the best
arc `j→i` is chosen by the `SCORE` metric (`BIC_SCORE` *or* `K2_SCORE`, switched in
`CalculateANode`) subject to an acyclicity guard (`m_paths[j][i]==0`, no path `i⇝j`).
**There is no `BOA` class and no fixed-permutation K2 in the C++ at all** — even "EBNA
with the K2 score" uses the ordering-free greedy search, not Cooper–Herskovits
predecessors-only K2. The fixed-identity-order K2 is specifically pateda's `BOA`
(`method="k2"`) via `bayes_nets`, not something inherited from the C++.

---

## 3. Corroboration: is "keep both families" correct? — YES

The researcher leaned toward Option 1 (rename the new variants; keep the originals).
Corroborated, with one correction to how it should be *done* given the actual repo
state:

* **Keeping both families is correct and already largely true.** The originals are
  present and faithful; the bounded/junction-tree variants are a distinct, valuable
  object (they scale where the originals freeze — the whole point of
  `BN_treewidth_phase012_results.md`).
* **The correct action is therefore ADDITIVE, not a rename of the canonical
  classes.** Renaming `EBNA → JT_EBNA_K2` (as the literal problem text suggests)
  would be a *mistake*: it would mislabel the faithful, unbounded original as a
  junction-tree variant, and there is no separate original to put back under the
  freed name. Instead:
  1. **Leave the originals under their canonical names** (`EBNA`, `EBNA_K2`, `BOA`,
     `LFDA`, `HBOA`, …) — unchanged.
  2. **Promote the bounded/junction-tree variants into the library as first-class
     classes** with a systematic name, so they are discoverable and selectable
     alongside the originals (today they only exist inside a benchmark script).

---

## 4. Proposed naming scheme for the junction-tree / bounded family

The variants are parameterised by (base learner, treewidth bound *k*, and optionally
whether MPC is inserted). A systematic, self-describing scheme:

```
JT_<BASE>[_k<k>][_MPC]
```

* `JT_` marks "junction-tree / bounded-treewidth" (learns a k-tree-constrained network
  ≡ a junction tree of clique ≤ k+1). Alias prefix `BND<k>_` kept for the existing
  benchmark scripts (`BND8_A3_fast`, …) so nothing already written breaks.
* `<BASE>` is the base learner reusing the canonical name: `EBNA_K2`, `EBNA_BIC`,
  `BOA`, `LFDA`, `SARTRE`, `A1_dt`, `A2_dg`, `A3_fast`, `A4_mdl`, `A5_ndg`.
* `_k<k>` records the treewidth bound (default k=8, matching the benchmarks). Omit for
  the default.
* `_MPC` marks the most-probable-configuration-injecting variant (analogue of MN-FDA-P).

Examples mapping the problem's suggested names → this scheme:

| Problem's example | This scheme | Meaning |
|---|---|---|
| `JT_EBNA_K2` | `JT_EBNA_K2` (k=8) | penalised-K2 BN, treewidth ≤ 8 |
| `JT_BOA_mp3` | `JT_BOA` (max_parents=3 is BOA's default) | BDe BN, treewidth ≤ 8, ≤3 parents |
| `JT_A1_dt` | `JT_A1_dt` | hBOA decision-tree local structure, treewidth ≤ 8 |
| `JT_SARTRE_mp3` | `JT_SARTRE` | SARTRE order-based learner, treewidth ≤ 8 |

(The `mp3` suffix in the problem is just BOA/SARTRE's `max_parents`; it is a
constructor argument, so it need not be encoded in the class name unless a
non-default is wanted.)

**Implementation shape (proposed, additive, non-breaking):**
1. Move `LearnBoundedBN` (+ `build_mi_ktree`, `treewidth_via_order`,
   `bounded_hboa_learn`) out of `scripts/hboa_bounded_tw.py` into a library module
   `src/pateda/learning/bounded_bn.py`; re-export from `scripts/hboa_bounded_tw.py`
   for backward compatibility so the existing benchmarks keep working.
2. Add first-class classes `JT_EBNA_K2`, `JT_EBNA_BIC`, `JT_BOA`, `JT_LFDA`,
   `JT_SARTRE`, `JT_A1_dt … JT_A5_ndg` (and `*_MPC` variants) in `discrete.py`, each =
   the canonical base EDA with its learner swapped to `LearnBoundedBN(k=…)` (and, for
   `_MPC`, the sampler wrapped in `SampleBNWithMPC`). Export from
   `algorithms/__init__.py`.
3. Keep `BND{k}_*` as string aliases in the benchmark dispatch.
4. Tests: instantiate + run one generation of each original and each `JT_` variant on
   OneMax/Deceptive3; assert the `JT_` variants produce a model with treewidth ≤ k.
5. Example under `examples/` contrasting an original (`EBNA_K2`) vs its bounded
   counterpart (`JT_EBNA_K2`) at a size where the original starts to struggle.

No canonical class is renamed; no behaviour of any existing algorithm changes.

---

## 5. Recommendation — and what was implemented

Decision (confirmed by the researcher): **add the `JT_` classes; keep the originals;
promote the bounded learner into the library.** Delivered:

1. **Originals left untouched.** `EBNA`/`EBNA_*`/`BOA`/`LFDA`/`HBOA`/`SARTRE_EDA`/…
   are unchanged (44 existing BN/discrete tests still pass). Renaming them was
   rejected as it would mislabel the faithful originals.
2. **Bounded learner promoted into `src/`:**
   * `src/pateda/learning/bounded_bn.py` — `build_mi_ktree`, `treewidth_via_order`,
     `bounded_bn_learn` (alias `bounded_hboa_learn`), `LearnBoundedBN`, `VARIANT_KW`,
     `BN_EDA_KW`.
   * `src/pateda/sampling/bounded_bn_mpc.py` — `mpc_from_bn`, `SampleBNWithMPC`.
   * `scripts/hboa_bounded_tw.py` is now a thin backward-compat shim that re-exports
     these (so `compare_bn_mnfda_pbo.py`, `bench_hboa_phase2.py`,
     `bench_bn_phase2_all.py` keep working unchanged) and keeps its treewidth self-test.
3. **First-class `JT_` classes** in `src/pateda/algorithms/discrete.py`, exported from
   `pateda.algorithms` and top-level `pateda`:
   `JT_EBNA_K2`, `JT_EBNA_BIC`, `JT_BOA`, `JT_LFDA`, `JT_SARTRE` (tabular; BN sampler +
   elitism) and `JT_A1_dt`, `JT_A2_dg`, `JT_A3_fast`, `JT_A4_mdl`, `JT_A5_ndg`
   (decision-graph; local-structure sampler + RTR niching). Each takes `k` (treewidth
   bound, default 8) and `mpc=False`. Named MPC variants `JT_EBNA_K2_MPC`,
   `JT_A1_dt_MPC` are provided; any `JT_` class accepts `mpc=True`. `BND{k}_*` remains
   the string alias used by the benchmark dispatch.
4. **Tests + example:** `tests/test_jt_bn_edas.py` (32 tests: originals still run; every
   `JT_` variant runs on Deceptive-3; treewidth ≤ k witnessed for
   bic/k2/k2_pen/sartre/dt/dg/dg_ndg at k∈{4,8}; shim re-exports; package exports).
   `examples/jt_vs_original_bn_eda.py` contrasts `EBNA_K2` vs `JT_EBNA_K2` and prints
   the guaranteed treewidth of a JT-learned network.

**Naming note.** The primary user-facing name is `JT_<BASE>` with `k` as a constructor
argument (rather than baking `_k<k>` into the class name), because the same class
serves any bound and the benchmarks already carry the numeric `BND{k}_` alias. The
optional `_k<k>`/`_MPC` suffixes from §4 remain available as documentation shorthand.
