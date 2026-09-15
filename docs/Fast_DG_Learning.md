# Fast Decision-Graph Learning for hBOA, and faster structure learning for other EDAs

**Scope.** This document distils, from the papers in `docs/Fast_DG_Learning/`, a
ranked set of alternatives for

1. **Part A — HBOA-Light:** reducing the cost of *searching the space of decision
   graphs* (DGs) that dominates `HBOA` in pateda, without losing much
   representational power; and
2. **Part B:** transferring the same ideas to the *other* model-building EDAs —
   principally those that learn **Markov networks** (`MN-FDA`, `MN-FDA_g`, `MOA`)
   and **factorizations / cliques** (`FDA`, `MT-EDA`, `AffEDA`).

Each alternative is tagged with **Impact** (expected speed-up / quality
retention) and **Feasibility** (how much new code, and specifically what — if
anything — `bayes_nets` would need to expose). A summary ranking is given first;
the "What `bayes_nets` needs" call-outs are collected in the last section so they
can be actioned independently.

---

## 0. Why HBOA is the bottleneck (measured)

`HBOA` calls `bayes_nets` with `method="dg"`, which dispatches to
`DecisionGraphLearner`: the decision graph is the *scoring model that drives a
combinatorial structure search*. Every candidate parent addition (O(n²) per
step, iterated, up to `max_parents=6`) is rescored by **constructing and merging
a decision graph**. By contrast `HSARTRE`/`HBINOTEARS` obtain the structure from
a *separate, cheaper* learner (`SARTREPruner`, `BinaryNotearsLearner`) and apply
the decision graph only *once per node, post-hoc*, as a local-CPD representation.

Isolated structure-search timing (selected set N=100, `max_parents=6`, this repo):

| n  | DG-search (HBOA, `DecisionGraphLearner`) | SARTRE skeleton | ratio |
|---:|-----------------------------------------:|----------------:|------:|
| 16 | 0.26 s | 0.05 s | 5× |
| 32 | 2.72 s | 0.14 s | 19× |
| 48 | 11.93 s | 0.25 s | 47× |

The ratio grows super-linearly; extrapolated to n=100 the DG search alone is
hundreds of seconds *per generation* (≈ 9 h for a full 50-generation run). **The
target of every alternative below is that inner combinatorial DG search.**

The two levers available, following the literature, are: **(i) relax the local
representation** (a decision *tree* instead of a decision *graph*, or a bounded
one), and **(ii) shrink / cheapen the search** (fewer candidate parents, cheaper
per-candidate scoring, non-search DG construction, or warm-starting across
generations).

---

## Part A — HBOA-Light: ranked alternatives

| # | Alternative | Impact | Feasibility | Needs `bayes_nets`? |
|---|-------------|--------|-------------|---------------------|
| A1 | **Decision *tree* CPDs instead of decision *graphs*** (drop leaf-merging) | High | **Immediate** (already `local_structure="dt"`) | No |
| A2 | **Prune candidate parents** (top-k mutual information) + adaptive in-degree bound | High | High | Small |
| A3 | **Precompute sufficient statistics / factored split gain** (naive-Bayes "IIG") → O(n) split scoring | High | Medium | Yes (scorer) |
| A4 | **Bound the local structure** (max depth / max leaves) + **cheaper MDL split score** than K2/BDe | Medium | High | Small |
| A5 | **Non-search DG construction**: grow a tree, then greedily merge leaves (NDG / Tree-in-Tree, linear in #nodes) | High | Medium | Yes (new learner) |
| A6 | **Warm-start / incremental** DG across generations (reuse last gen's structure) | Medium | Medium | Yes (incremental API) |
| A7 | **Probabilistic Decision Graph (PDG) hybrid**: cheap BN/forest → compile → refine | Medium | Low (research) | Yes (PDG support) |

### A1 — Decision tree instead of decision graph *(rank 1: do first)*
**Source:** Boutilier, Friedman, Goldszmidt & Koller, *Context-Specific
Independence in Bayesian Networks* (UAI 1996).
A tabular CPT is exponential in the number of parents; a **tree-structured CPT**
captures the same *context-specific independence* (CSI) with far fewer
parameters. A decision **graph** adds *leaf merging* on top of the tree — and
that merge step (pairwise leaf comparisons, the Chickering–Heckerman–Meek
Bayesian-Dirichlet leaf score) is the most expensive, most combinatorial part of
`DecisionGraphLearner`. Dropping it retains most of the CSI benefit at a fraction
of the cost.
**Action:** `HBOA(..., local_structure="dt")` is already wired end-to-end
(`LearnHBOA` → `method="dt"` → `DecisionTreeLearner`, sampled by
`SampleLocalStructureBN`). Ship an **`HBOA_Light`** plug-and-play class that fixes
`local_structure="dt"` and benchmark it against `HBOA` on the PBO suite.
**Impact:** removes the merge search entirely; expected several-× speed-up with
little loss on non-hierarchical problems (merging mainly helps *hierarchical*
building-block problems). **Feasibility:** immediate — no new code beyond the
wrapper.

### A2 — Prune candidate parents + adaptive in-degree bound *(rank 2)*
**Sources:** de Campos & Ji, *Efficient Structure Learning of Bayesian Networks
using Constraints* (JMLR 2011); Etxeberria, Larrañaga & Picaza (1997), the
per-variable parent bound cited in the EBNA paper (`docs/EBNA_LFDA_papers/`).
The inner loop scores *every* not-yet-parent as a candidate. Most are useless.
Two cheap constraints prune it drastically **without losing the best structure**:
- **Top-k mutual-information pre-filter:** restrict `allowed_parents[var]` to the
  k variables with highest pairwise MI to `var` (k ≈ 10–20). Turns the O(n)
  candidate loop into O(k). MI is computed once per generation from the same
  counts already needed for scoring.
- **Score-based / data-based in-degree bound:** de Campos gives properties of
  *decomposable* scores (BIC/AIC/BDeu) under which a parent set can be discarded
  because no superset can beat a subset; the Etxeberria (1997) theorem bounds the
  maximum number of parents of each variable *automatically from N and the
  cardinalities*. Either caps the search depth adaptively rather than at a fixed
  `max_parents`.
**Impact:** high — attacks both the width (O(n)→O(k)) and the depth of the
search; provably retains the optimum under the decomposable-score conditions.
**Feasibility:** high — the MI pre-filter is a small addition to the DG/DT
learner (it already accepts an `interaction_matrix`; feed it the top-k MI graph).

### A3 — Precomputed sufficient statistics / factored split gain *(rank 3)*
**Source:** Su & Zhang, *A Fast Decision Tree Learning Algorithm* (AAAI 2006).
Standard tree growing is **O(m·n²)** because, at every node and for every
candidate split attribute, it *passes through the data subset* to recompute the
gain. Su & Zhang introduce a naive-Bayes-style **Independent Information Gain
(IIG)**: assume candidate attributes are conditionally independent given the path
context, so the gain is computed from **per-attribute statistics gathered once**,
giving **O(m·n)** — a full factor-n speed-up — with negligible accuracy loss.
In the DG/DT-for-CPD setting the analogue is: precompute, once per generation, the
weighted joint counts for each (variable, candidate-parent) pair (pateda's
`weighted_bivariate_counts` already does this), and score every candidate
split/parent from cached sufficient statistics instead of re-scanning the
selected set. This also composes with A2.
**Impact:** high (asymptotic factor-n on the dominant term). **Feasibility:**
medium — requires the `DecisionTreeLearner`/`DecisionGraphLearner` scorer to
consume cached statistics rather than raw data. *(bayes_nets change — see §C.)*

### A4 — Bounded local structure + cheaper split score *(rank 4)*
**Sources:** Boutilier et al. (CSI, bounded trees); Mühlenbein & Mahnig
(`docs/EBNA_LFDA_papers/`) observe the **BDe score is more sensitive to
coincidental correlations than MDL/BIC and prefers denser structures**.
Two independent knobs:
- **Bound the tree/graph** by `max_depth` and/or `max_leaves`. The number of
  parameters (hence overfitting *and* build cost) is controlled by the local
  structure size directly, which is exactly what CSI is for.
- **Score splits with MDL/BIC instead of the K2/Bayesian-Dirichlet leaf score.**
  `local_structure="dg"` uses the K2 gain plus leaf merging (`use_k2=True` in
  `bayes_nets/local_structure.py`); an MDL/BIC split gain is cheaper to evaluate
  and yields sparser trees, curbing the growth that drives cost.
**Impact:** medium (bounds worst-case cost; sparser = fewer candidate
evaluations). **Feasibility:** high — `DecisionGraphLearner` already takes
`max_parents`; add `max_depth`/`max_leaves` and a `score={"mdl","k2"}` switch.

### A5 — Non-search DG construction (grow tree, then merge) *(rank 5)*
**Sources:** Zhu & Shoaran, *Tree in Tree: from Decision Trees to Decision
Graphs* (NeurIPS 2021) — builds DGs in time **linear in the number of nodes**;
the **Naive Decision Graph (NDG)** greedy split/merge (their Algorithm 1).
Instead of *searching* the DG space, **grow a decision tree cheaply (A1/A3), then
greedily merge equivalent leaves in one linear pass** (NDG), or recursively grow
micro-trees inside nodes (TnT). This reaches a decision *graph* (recovering the
merge benefit for hierarchical problems) but at construction cost close to a
tree — i.e. it generalises the `HSARTRE` recipe (cheap structure + post-hoc
compact local model) to genuine DGs.
**Impact:** high — keeps the DG representational power that A1 gives up, at
near-tree cost. **Feasibility:** medium — a new `bayes_nets` local-structure
learner (`dg_from_tree` / NDG merge pass). *(bayes_nets change — see §C.)*

### A6 — Warm-start / incremental across generations *(rank 6)*
**Sources:** de Campos & Ji (anytime B&B with caches); the EBNA paper's
observation that *"p(x|Dˢᵉ) will not differ very much from the previous
generation, so the previous model can be the initial structure"*; Manapragada et
al., *Extremely Fast Decision Tree* (incremental/anytime Hoeffding trees).
EDA populations change slowly generation-to-generation. Rather than rebuilding the
DG from an arc-less/empty structure every generation, **cache the previous
generation's DG and locally refine it** (incremental split/merge, Hoeffding-style
"split only when statistically justified"). Amortises the search over the run.
**Impact:** medium (removes the per-generation from-scratch factor; larger later
in the run when the model stabilises). **Feasibility:** medium — needs an
incremental-learning entry point and a warm-start argument. *(bayes_nets — §C.)*

### A7 — PDG hybrid (research) *(rank 7)*
**Sources:** Jaeger, Nielsen & Silander, *Learning Probabilistic Decision Graphs*
(Int. J. Approx. Reasoning 2006); *Probabilistic Decision Graphs – Combining …*;
*Supervised Classification using PDGs*.
PDGs are OBDD-style graphs over a *variable forest* that capture CSI and can be
**more efficient than BNs** for inference/sampling. Jaeger's **hybrid** learner is
the relevant recipe: learn a cheap BN (or forest), compute its junction tree, and
**compile it into a PDG**, then optimise — never doing an expensive search in DG
space. Attractive long-term because sampling from a PDG is also fast, but it is
the largest new-code item.
**Impact:** medium–high (fast learn *and* fast sample). **Feasibility:** low —
first-class PDG representation + compiler in `bayes_nets`. *(bayes_nets — §C.)*

### Recommended HBOA-Light path
Ship **A1** now (`HBOA_Light`, `local_structure="dt"`), layer **A2** (top-k MI
pre-filter — biggest bang for the buck and reusable by *every* BN learner), then
**A3** (cached sufficient statistics). A4 is a cheap safety bound to add
alongside. A5 is the principled way to *recover* the decision-graph power later at
tree cost; A6/A7 are longer-term.

---

## Part B — transferring the ideas to the other EDAs

The same two levers — **decision-tree local models** and **cheaper/constrained
search** — improve the Markov-network and factorization EDAs, several of which in
pateda still rely on pairwise chi-square tests (`MN-FDA`, `BMDA`) or fixed cliques.

| # | Target EDA(s) | Improvement | Source | Impact | Feasibility |
|---|---------------|-------------|--------|--------|-------------|
| B1 | `MN-FDA`, `MN-FDA_g`, `MOA` | **DTSL**: per-variable decision trees → conjunctive features → MN structure | Lowd & Davis 2014 | High | Medium |
| B2 | `MOA`, `regularized_markov` | **DT-BLM / DT+L1**: DT structure as *initialisation* for search-/L1-based MN learning | Lowd & Davis 2014 | Medium–High | Medium |
| B3 | `FDA`, `MT-EDA`, `AffEDA` | **CSI clique potentials**: represent clique factors as decision trees to afford larger cliques | Boutilier et al. 1996 | Medium | Medium |
| B4 | `GMRF-EDA`, continuous EDAs; MN EDAs | **GSP / smoothness graph learning** of the interaction graph (Laplacian/precision) | Dong et al. 2019 | Medium | Medium |
| B5 | all MN / factorization learners | **Top-k MI + decomposable-score pruning** of the (doubly-exponential) feature/clique space | de Campos & Ji 2011 | High | High |

### B1 — Decision-tree Markov-network structure learning (DTSL)
**Source:** Lowd & Davis, *Improving Markov Network Structure Learning Using
Decision Trees* (JMLR 2014).
The space of conjunctive MN features is **doubly-exponential** in n, so pateda's
`MN-FDA` restricts itself to pairwise chi-square cliques. **DTSL** learns, for each
variable, a probabilistic **decision tree** predicting that variable from the
rest, then **converts each tree's paths into conjunctive features** that define the
Markov network. Trees are fast and naturally express **higher-order** interactions
that pairwise tests miss; DTSL was as fast as L1 and more accurate than the other
baselines in their 20-dataset study. This is the single highest-value transfer:
it upgrades the MN-based EDAs from pairwise to higher-order structure at low cost,
reusing the *same* fast tree learner built for A1/A3.

### B2 — Decision trees as initialisation (DT-BLM / DT+L1)
Lowd & Davis's **DT-BLM** uses the DTSL structure to *initialise* a search-based
MN learner (a good starting structure → faster convergence, higher accuracy), and
**DT+L1** unions DTSL's higher-order features with L1-logistic-regression pairwise
features. For pateda this means: seed `MOA` / a regularized-Markov learner with the
DTSL graph instead of an empty/pairwise one — the Markov analogue of A6's
warm-start.

### B3 — Context-specific independence in clique / factor models
The CSI argument (A1) is representation-agnostic: a **clique potential** stored as a
decision tree needs parameters proportional to the *complexity of the interaction*
rather than to `∏ cardinalities`. `FDA`, `MT-EDA` and `AffEDA` could then afford
**larger cliques** without the table blow-up — the same trade hBOA makes for BNs,
applied to factorized/mixture-of-trees models.

### B4 — Graph-signal-processing / smoothness-based graph learning
**Source:** Dong, Thanou, Rabbat & Frossard, *Learning Graphs From Data: A Signal
Representation Perspective* (IEEE SP Magazine 2019).
Learning a factorization *is* learning a graph. GSP casts it as: find the graph
(Laplacian / precision matrix) under which the selected population behaves like a
**smooth graph signal**, via an efficient **convex** optimisation — an alternative
to score-and-search and to CI-testing that avoids combinatorial search entirely.
Most directly applicable to the **continuous / GMRF** EDAs (`GMRF-EDA`, Gaussian
EDAs), where the precision matrix *is* the model, and transferable to discrete MN
EDAs through precision-/covariance-based interaction estimation.

### B5 — Constrained search for the feature / clique space
de Campos & Ji's decomposable-score pruning and the top-k MI pre-filter (A2) apply
verbatim to the MN feature space and to clique selection: only consider candidate
features/cliques over variable pairs (or groups) that pass an MI/score threshold,
and use the decomposable-score bounds to discard dominated feature sets. Cheap,
high-value, and shared with the BN path.

---

## §C. What `bayes_nets` would need (actionable list)

Items that require extending `bayes_nets` (the rest are pateda-side wrappers /
pre-filters):

1. **(A3) Cached-sufficient-statistics scoring** for `DecisionTreeLearner` /
   `DecisionGraphLearner`: accept precomputed weighted joint counts (or a
   `SufficientStats` object) so per-candidate split scoring does not rescan the
   data — target O(m·n) split selection (Su & Zhang IIG).
2. **(A4) Local-structure bounds & score switch:** `max_depth` / `max_leaves`
   parameters, and a `split_score ∈ {"mdl","bic","k2"}` option, on the
   decision-tree/graph learners (K2 currently hard-wired via `use_k2`).
3. **(A5) `dg_from_tree` / NDG learner:** build a decision graph by growing a tree
   then greedily merging equivalent leaves in a linear pass (Tree-in-Tree / NDG),
   exposed as e.g. `method="dg_ndg"`.
4. **(A2/A6) Warm-start + interaction-restricted DG search:** let the DT/DG
   learners accept an initial structure (previous generation's DG) and honour a
   supplied top-k MI `interaction_matrix` for candidate restriction (the BN
   learners already accept `interaction_matrix`; extend it to the DG path).
5. **(B1) DTSL feature extraction:** a routine that turns a learned decision tree
   into the set of conjunctive Markov-network features (and a MN learner that
   consumes them), or a `method="dtsl"` on the Markov-network learner.
6. **(B4) GSP graph learner:** a smoothness/precision-based graph-learning routine
   (convex) returning an interaction graph / Laplacian.
7. **(A7) PDG representation + hybrid compiler** (BN/junction-tree → PDG), longest
   term.

Priority for `bayes_nets` work mirrors the ranking: **1 and 2 first** (unlock A3/A4
and, with the pateda-side MI pre-filter, most of the practical HBOA-Light
speed-up), then **5** (DTSL, the highest-value non-BN transfer), then 3/4, then
6/7.

---

## References (in `docs/Fast_DG_Learning/`)
- Boutilier, Friedman, Goldszmidt, Koller. *Context-Specific Independence in
  Bayesian Networks.* UAI 1996.
- de Campos, Ji. *Efficient Structure Learning of Bayesian Networks using
  Constraints.* JMLR 12 (2011) 663–689.
- Su, Zhang. *A Fast Decision Tree Learning Algorithm.* AAAI 2006.
- Zhu, Shoaran. *Tree in Tree: from Decision Trees to Decision Graphs.* NeurIPS
  2021.
- Jaeger, Nielsen, Silander. *Learning Probabilistic Decision Graphs.* Int. J.
  Approx. Reasoning 42 (2006) 84–100. (+ *Probabilistic Decision Graphs –
  Combining …*; *Supervised Classification using PDGs.*)
- Manapragada, Webb, Salehi. *Extremely Fast Decision Tree.* (Hoeffding Anytime
  Tree.)
- Benbouzid et al. *Fast classification using sparse decision DAGs.*
- *Circuit Learning: From Decision Trees to Decision Graphs.*
- Lowd, Davis. *Improving Markov Network Structure Learning Using Decision
  Trees.* JMLR 15 (2014) 501–532.
- Dong, Thanou, Rabbat, Frossard. *Learning Graphs From Data: A Signal
  Representation Perspective.* IEEE Signal Processing Magazine, 2019.
