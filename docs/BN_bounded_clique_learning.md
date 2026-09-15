# Bounding the maximum clique *and* reducing learning time — per-algorithm design analysis

Companion to `docs/BN_variants_profiling_analysis.md`. That document showed
learning is 87–100 % of every BN EDA's runtime and that a junction-graph
transform of a *finished* BN can explode (SARTRE n=100 → treewidth 29). This
document asks the design question: **for each BN-learning algorithm as currently
implemented, can we modify learning to simultaneously (i) reduce learning time
and (ii) guarantee a bounded maximum clique?**

The learners analysed are exactly those in the pbo_bn_variants report; all of
them delegate to `bayes_nets` (`BayesianNetwork.fit(method=…)`):

| report EDA | `bayes_nets` method | learner class | search style |
|---|---|---|---|
| EBNA_BIC   | `bic` (gen 1) / `stable_hc` (warm) | `GreedyHillClimbLearner` / `StableHillClimbLearner` | greedy add (+del/rev when warm) |
| EBNA_K2    | `k2_pen` | `GreedyHillClimbLearner` | greedy add, penalized-K2 |
| BOA        | `k2` | `K2StructureLearner` | ordered greedy add (K2/BDe) |
| LFDA       | weighted `bic` | `GreedyHillClimbLearner` | greedy add-only |
| SARTRE     | `sartre` | `SARTREPruner` | ordered group-lasso pruning |
| EBNA_PC    | `stable_pc` | `StablePCLearner` | constraint-based skeleton |
| A1_dt      | `dt` | `DecisionTreeLearner` → `StableHillClimbLearner` | decision-tree CPD search |
| A2/A3/A4   | `dg` | `DecisionGraphLearner` → `StableHillClimbLearner` | decision-graph CPD search |
| A5_ndg     | `dg_ndg` | `DecisionGraphNDGLearner` | non-search DG construction |

---

## 1. The two clique-size scenarios are fundamentally different

**Scenario 2 — fixed ancestral order, family cliques.** With a fixed variable
order and in-degree ≤ k, the natural factorization
`p(x) = ∏_i p(x_i | Pa(x_i))` has exactly n factors, each over the family
`{x_i} ∪ Pa(x_i)` of size ≤ **k+1**. So **bounding the in-degree already bounds
the maximum clique to k+1 in scenario 2 — for every DAG learner here, with no
change.** Our experiment (§3) confirms it: the "family_clique(sc2)" column is
always `max_parents+1` (or less), regardless of everything else. Moreover this
family factorization is directly a valid PLS/ancestral factorization, so
"MN-FDA-style block sampling" over it *is* vectorised ancestral sampling — the
exact recommendation of the profiling document. **Scenario 2 is therefore
already solved on the model side; the only missing piece is the vectorised
sampler, not a learning change.**

**Scenario 1 — moralize + triangulate treewidth.** Moralization marries
co-parents (each family becomes a (k+1)-clique) and triangulation fills
overlapping families into much larger cliques. In-degree does **not** bound this:
`SARTRE` at n=100 had in-degree 6 but treewidth 29; `BOA` below reaches treewidth
36. Scenario 1 is the hard one and is the only case that needs a learning-time
change to bound the clique.

**Consequence for the "post-hoc" question.** The user's constraint — *post-hoc
simplification only makes sense when learning is extremely fast; don't learn a
complex structure just to simplify it later* — rules out the "learn freely →
triangulate → split cliques" route for scenario 1 (it is also the route that
orphaned variables in the profiling doc). The two viable routes are:
(a) **live in scenario 2**: bound in-degree + fix an order + vectorise sampling
(nothing new to learn); (b) for scenario 1, **bound treewidth during the search**
so a wide structure is never built.

---

## 2. The shared lever that serves *both* goals: MI-restricted candidate parents

Every score-based learner in `bayes_nets` already accepts an
`interaction_matrix` — a symmetric 0/1 matrix restricting which parents each
variable may consider (`_build_allowed_parents`, and the equivalent inline
filters in `K2StructureLearner`, `PCLearner`, `SARTREPruner`). **pateda currently
passes `interaction_matrix=None`, so every learner considers all n−1 candidate
parents per slot** — this is the dominant O(n²·k·score) cost.

A cheap preliminary step — compute pairwise mutual information once (O(n²·N)),
keep each variable's top-K neighbours, symmetrise — turns this into an
O(n·K·k·score) search. It directly serves goal (i). It also *helps* goal (ii):
fewer candidate co-parents ⇒ a sparser moral graph ⇒ smaller treewidth. It does
**not by itself guarantee** a scenario-1 bound (see BOA in §3), but it is the
common first move for every algorithm below and it is essentially free
(the MI matrix is the same statistic several learners already compute).

---

## 3. Experiment: MI restriction on a realistic LABS n=100 selected population

`scripts/bench_bn_learning_constraints.py` captures a partially-converged
selected population (LABS f18, n=100, pop=200) and re-learns each structure
unconstrained vs. restricted to each variable's top-K MI neighbours.
`results/bn_learning/bn_learning_dim100.csv`:

| learner | top-K | learn (s) | treewidth (sc1) | family clique (sc2) | edges | BIC |
|---|--:|--:|--:|--:|--:|--:|
| EBNA_BIC | none | 2.94 | 9  | 3 | 120 | −3129 |
| EBNA_BIC | 12   | 0.61 | 8  | 3 | 117 | −3151 |
| EBNA_BIC | 8    | **0.40** | 7 | 3 | 115 | −3170 |
| EBNA_K2  | none | 3.76 | 12 | 3 | 142 | −3064 |
| EBNA_K2  | 12   | 0.65 | 12 | 3 | 136 | −3096 |
| EBNA_K2  | 8    | **0.24** | 11 | 3 | 133 | −3126 |
| BOA      | none | 3.23 | 36 | 6 | 320 | −5045 |
| BOA      | 12   | 0.33 | 28 | 6 | 235 | −4067 |
| BOA      | 8    | **0.31** | 27 | 6 | 219 | **−3939** |
| SARTRE   | none | 1.60 | 12 | 7 | 158 | −4091 |
| SARTRE   | 8    | 1.03 | 12 | 7 | 149 | −3960 |
| EBNA_PC  | none | 2.11 | 4  | 4 | 98  | −3674 |
| EBNA_PC  | 8    | 0.79 | 4  | 4 | 99  | −3612 |

Readings: **learning time drops 3–15×**; the **scenario-2 family clique is always
max_parents+1** (never larger, MI or not); the **scenario-1 treewidth shrinks but
is not bounded** by MI alone (BOA stays at 27–28); model quality is preserved and
BOA even improves (its unconstrained search overfits a 320-edge net). Note
EBNA_BIC/K2 chose in-degree 2 here because the penalized score did not want 6
parents — the cap only ever *bounds* the family clique, it does not force it.

---

## 4. Per-algorithm analysis

For each learner: current cost driver, scenario-2 status, scenario-1 status, and
the concrete modification that achieves *both* goals.

### EBNA_BIC — `GreedyHillClimbLearner` (add) / `StableHillClimbLearner` (warm)
- **Cost driver:** O(n²·mp) local BIC scores in gen 1; the warm-started
  add/delete/reverse `stable_hc` re-scans O(n²) operators per iteration ×
  iterations — this is why EBNA_BIC is the most expensive tabular learner.
- **Scenario 2:** already bounded (in-degree ≤ mp ⇒ clique ≤ mp+1).
- **Scenario 1:** unbounded (co-parent chains).
- **Both goals:** (i) pass an MI `interaction_matrix` to shrink the operator set
  from O(n²) to O(n·K) — 7× faster here, quality intact. (ii) For a scenario-1
  bound, replace the free hill-climb with the **treewidth-guarded** greedy add:
  restrict candidate families to those inside a growing k-tree (exactly
  `BoundedTreewidthLearner._best_dag_for_ktree`, BIC-scored). Keeps the BIC score
  and greedy strategy; only the feasibility test changes. Warm-starting the
  k-tree from the previous generation preserves EBNA's incremental character.

### EBNA_K2 — `GreedyHillClimbLearner` (penalized-K2)
- Same structure/cost as EBNA_BIC with the penalized-K2 local score; the
  Etxeberria per-variable parent bound is threaded as a per-variable
  `max_parents` array. Everything in the EBNA_BIC entry applies verbatim — MI
  restriction gave the largest speed-up here (15×). Scenario-1 bound: same
  treewidth-guarded add.

### BOA — `K2StructureLearner` (ordered)
- **Cost driver:** ordered greedy — candidate parents of `var` are the vars
  earlier in the order; O(Σ_pos pos·mp·score) = O(n²·mp·score). No cycle checks
  (order is fixed).
- **Scenario 2:** already bounded, and BOA is the *natural* scenario-2 learner —
  it already has a fixed order, so its output is literally n families of size
  ≤ mp+1 with no triangulation needed.
- **Scenario 1:** the *worst* here (treewidth 36) — a fixed order with mp=6 packs
  many overlapping families.
- **Both goals:** (i) MI restriction on the already-ordered candidate list (10×
  faster, and it *improved* BIC by killing overfit edges). (ii) For scenario 1,
  bound treewidth in the same ordered pass: maintain the running elimination
  clique of already-added families and reject a candidate parent whose addition
  would push the induced clique above k (an ordered-k-tree / "thin junction tree"
  constraint). This is a small, local test inside the existing K2 loop and keeps
  the K2/BDe score and the order.

### LFDA — `GreedyHillClimbLearner` (weighted BIC, add-only, from scratch)
- Identical machinery to EBNA_BIC gen 1 (no warm start, weighted BIC). Cheaper
  than EBNA_BIC because it never runs the O(n²)-operator `stable_hc` phase.
- Scenario 2 bounded; scenario 1 unbounded. Both goals: MI restriction (add-only
  search shrinks directly) + the same treewidth-guarded add for scenario 1.

### SARTRE — `SARTREPruner` (ordered group-lasso)
- **Cost driver:** one weighted group-lasso regression per variable over its
  ordered candidate parents — O(n) regressions, already the fastest tabular
  learner. MI restriction helps modestly (the MI computation nearly offsets the
  regression saving at n=100) but shrinks the candidate feature blocks.
- **Scenario 2:** bounded (keeps top-mp surviving groups). SARTRE is, like BOA, a
  native scenario-2 learner.
- **Scenario 1:** unbounded (the profiling doc's treewidth-29 case was SARTRE).
- **Both goals:** (i) MI to trim candidate groups; more importantly the
  regularisation `lam` already controls sparsity — raising `lam` prunes more,
  lowering treewidth for free at no time cost (unlike the score-based learners,
  SARTRE's sparsity is a continuous knob). (ii) For a hard scenario-1 bound, add
  the same running-elimination-clique rejection when selecting survivors in
  order; SARTRE's group-norm ranking makes "keep the highest-scoring parents that
  keep the clique ≤ k" a one-line change.

### EBNA_PC — `StablePCLearner` (constraint-based)
- **Cost driver:** skeleton discovery by conditional-independence tests, growing
  conditioning-set size d; O(n²·2^d) χ²-tests worst case. Then orient +
  `_skeleton_to_adjacency` caps in-degree at mp.
- **Scenario 2:** the mp cap is applied only when converting the (undirected)
  skeleton to a DAG, so the *family* clique is bounded — **but** the CPDAG's
  skeleton is itself the moral graph, so scenario 1 = the skeleton's treewidth,
  which PC does not control (here it happened to be small, tw=4, because LABS'
  true skeleton is sparse).
- **Both goals:** (i) MI restriction is *native and important* here — it prunes
  the initial adjacency (`adj[v] = {u : interaction_matrix[u,v]≠0}`), removing CI
  tests before they run (2.7× faster). Capping `max_cond_set_size` (d) is the
  other big time lever. (ii) A scenario-1 bound is **awkward** for PC: treewidth
  is a global property of the recovered skeleton, not a local search decision, so
  the only handle is to thin the skeleton (raise the CI threshold / lower max-d /
  tighten the MI cut) — an approximation, not a guarantee. If a hard scenario-1
  bound is required, PC is the wrong base learner; use `bounded_tw` instead.

### HBOA-Light A1–A5 — decision-tree / decision-graph CPDs
- **Cost driver:** per variable, a greedy split search over candidate parents
  (`DecisionGraphLearner` routes through `StableHillClimbLearner`; `A5_ndg` grows
  one tree per variable). A1/A3/A4 are the most expensive learners overall
  (hundreds–thousands of s), dominated by repeated split scoring.
- **Scenario 2:** the decision graph bounds the *CPD table* size (leaves), and
  the distinct split variables per node are capped at `max_parents`, so the
  family clique is ≤ mp+1 — bounded. (This is HBOA's whole point: bound the
  representation, not the in-degree count.)
- **Scenario 1:** unbounded, exactly as the tabular learners — the moral treewidth
  is driven by how many split variables the families share.
- **Both goals:** (i) MI restriction *is* threaded (via `StableHillClimbLearner`'s
  `allowed`); passing it cuts the split-candidate loop, the dominant cost —
  potentially the largest absolute saving of any learner. (ii) A scenario-1 bound
  is **awkward**: the decision-graph search optimises the CPD representation, not
  the moral graph, so a treewidth guard is again an add-on (reject a split
  variable that would push the induced clique above k). Because these learners are
  already learning-bound, and MI restriction attacks that directly, the practical
  recommendation is to use MI + scenario-2 sampling and not attempt a scenario-1
  bound for the HBOA family.

---

## 5. Recommendations

**By scenario.**

- **Scenario 2 (family cliques) — already achievable for all nine DAG learners,
  no learning change.** Fix a variable order, keep `max_parents = k`, and sample
  with the vectorised ancestral sampler (profiling doc §2–3). The learned model
  already satisfies "≤ n cliques of size ≤ k+1". Add MI restriction to cut
  learning time 3–15×. This is the recommended default: fast, exact, bounded, and
  it needs only the sampler change already recommended.

- **Scenario 1 (triangulated treewidth) — bound it during the search, never
  post-hoc.** For the score-based ordered/greedy learners (EBNA_BIC, EBNA_K2,
  BOA, LFDA, SARTRE) this is a *local, cheap* addition: keep a running
  elimination clique and reject any parent that would raise it above k — i.e.
  restrict families to a growing k-tree, which is exactly what
  `BoundedTreewidthLearner` already does (Nie et al. 2014 k-tree sampling, BIC/K2
  scored, `interaction_matrix`-aware). It is *awkward and approximate* for
  EBNA_PC (global skeleton property) and the HBOA-Light family (they optimise the
  CPD, not the moral graph); for those, prefer scenario 2, or switch to
  `bounded_tw` when a scenario-1 guarantee is mandatory.

**Ordering.** Scenario 1's live treewidth guard needs a variable order. Reuse the
same MI statistic: order variables by a max-weight-spanning-tree / feedback
heuristic on the MI matrix (cheap, and it doubles as the candidate-restriction
matrix). BOA and SARTRE already assume an order and slot in directly.

**Do not** learn an unconstrained BN and triangulate/split afterwards: the
profiling doc shows both the cost (30 s transform) and the fragility (orphaned
variables) of that route. The only place post-hoc splitting is defensible is
after an already-treewidth-bounded or already-sparse (SARTRE/EBNA_PC) learner,
where the triangulation is cheap because the structure is thin to begin with.

**Net.** The single change that most improves every learner on goal (i), and
partially on goal (ii), is to compute the MI matrix once per generation and pass
it as `interaction_matrix` (and reuse it for the order). A hard scenario-1 bound
should be obtained by the k-tree-constrained search for the score-based learners,
and by choosing scenario-2 (or `bounded_tw`) for PC and HBOA-Light.
