# Making LFDA depart from EBNA — feasibility evaluation

**Question.** Can the pateda `LFDA` implementation be modified so that it *better
departs* from `EBNA`, adding every unique detail that made LFDA different in the
original paper (Mühlenbein & Mahnig, *Evolutionary Synthesis of Bayesian Networks
for Optimization*, `docs/EBNA_LFDA_papers/LFD_Muhlenbein.pdf`, §1.4)?

**Short answer.** LFDA's single defining ingredient — the **tunable complexity
penalization α** — is *already* implemented in pateda (`bic_weight`). Beyond that,
`LFDA` and `EBNA_BIC` in pateda are genuinely the *same* algorithm because both
delegate to the same add-only greedy learner. Making them depart further is
feasible; the highest-fidelity way is to move **EBNA_BIC** to the paper's
warm-started add/delete/reverse local search (which needs a small `bayes_nets`
addition), leaving **LFDA** as the from-scratch add-only `BN(α, k_max)`. Details
and a ranked plan below.

---

## 1. What the two papers actually specify

**EBNA (Larrañaga et al., 2000 — `EBNA_Larranaga.pdf`).**
`EBNA_BIC` maximises the penalized log-likelihood BIC(S,D) and searches with:
- **Algorithm B** (greedy *arc addition*) to learn the first model `M₁`; then
- **local search** — *addition or deletion* of an arc — for later generations,
  **warm-started from the previous generation's structure** ("the model found in
  the previous generation could be used as the initial one"). Larrañaga also
  defines `EBNA_PC` (constraint-based) and `EBNA_K2+pen` (Bayesian marginal
  likelihood + explicit penalty + automatic per-variable parent bound).

**LFDA (Mühlenbein & Mahnig, 1999 — `LFD_Muhlenbein.pdf`, §1.4, Eq. 1.21).**
Score = MDL/BIC in bits with an explicit **weight α** on the penalty:

> BIC(B, D, α) = − M · H(B, D) − α · PA · ld(M)

where `M = |D|` (selected-set size), `H(B,D)` is the conditional entropy
(negative average log-likelihood), `PA = Σᵢ 2^{|paᵢ|}` is the number of
parameters (bit form; for binary variables this equals the standard free-parameter
count), and `ld = log₂`. **α = 0.5 recovers Schwarz's BIC.** The search is
`BN(α, k_max)`:
- **STEP 0** start arc-less; **STEP 1** add the arc `(xᵢ,xⱼ)` giving the maximum
  increase of `BIC(α)` subject to `|PAⱼ| ≤ k_max` and no cycle; **STEP 2** stop
  when no arc improves. Run **from scratch every generation**.

The paper is explicit that "**FDA and LFDA should behave fairly similar**" and
that the only real knob is α (with the aside that BDe — used by BOA — is more
sensitive to coincidental correlations and prefers denser networks than MDL/BIC).

## 2. What pateda does today (verified in source)

- `EBNA` → `LearnEBNA(score_metric="bic")` → `bayes_nets.fit(method="bic")` →
  `GreedyHillClimbLearner(scoring=BICScoringMethod)`.
- `LFDA` → `LearnLFDA` builds `GreedyHillClimbLearner(scoring=_WeightedBICScoringMethod(weight=bic_weight))`.
- **`GreedyHillClimbLearner` is documented as "greedy *add-only* hill-climbing"** —
  it only ever *adds* one parent at a time (no delete/reverse), with cycle
  detection and a `max_parents` cap.

Consequences:
- Both `EBNA_BIC` and `LFDA` use the **same add-only greedy engine** = exactly
  LFDA's `BN(α, k_max)`. So pateda's `EBNA_BIC` is *already* closer to LFDA's
  search than to Larrañaga's warm-started add/delete EBNA.
- `_WeightedBICScoringMethod` short-circuits to the standard BIC at `weight=1`, and
  otherwise reweights the Schwarz (natural-log) penalty. This **is** LFDA's α, up
  to the base-2-vs-natural-log constant (Schwarz ⇒ α=0.5 in the paper's bit form,
  ⇒ `bic_weight=1` in pateda's nat form; the mapping is `bic_weight = α/0.5`).
- Therefore the **only** current difference between `LFDA` and `EBNA_BIC` is that
  `LFDA` exposes `bic_weight`. Every other "unique LFDA detail" (add-only greedy,
  `k_max`, from-scratch per generation, efficient cycle checking) is *shared*.

**So the unique LFDA ingredient — complexity penalization α — is already present.**
The task "add every unique detail" is, for LFDA, essentially already satisfied; the
real opportunity is to make the *pair* diverge so each matches its own paper.

## 3. Ranked options to make LFDA/EBNA genuinely depart

| # | Change | Fidelity to papers | Feasibility | Needs `bayes_nets`? |
|---|--------|--------------------|-------------|---------------------|
| L1 | **Keep α as LFDA's defining knob; document the α↔bic_weight mapping; set an LFDA-appropriate default** | High | **Done / trivial** | No |
| L2 | **Exact bit-form `BIC(B,D,α)` scorer** (`PA=Σ2^{|paᵢ|}`, `ld`, α=0.5≡Schwarz) as LFDA's own scoring class | High (formula-exact) | Medium (pateda-side scorer) | No (nat-form already equivalent for binary) |
| L3 | **Move `EBNA_BIC` to the paper's search**: Algorithm B for `M₁`, then **add/delete/reverse local search warm-started from the previous generation's model** | High (this is *the* EBNA/LFDA distinction) | Medium | **Yes** — warm-start + stateful HC |
| L4 | **`k_max` semantics / adaptive parent bound** faithful to LFDA (and the Etxeberria bound for `EBNA_K2+pen`) | Medium | High | Small |

### L1 — already done *(recommended baseline)*
`LFDA(..., bic_weight=α_eff)` already realises LFDA's tunable penalization. The
only action is documentation (make explicit that `bic_weight` **is** the paper's
α, with `bic_weight=1` ≡ Schwarz ≡ paper α=0.5, `>1` sparser, `<1` denser) and,
optionally, choosing a distinct default so `LFDA` and `EBNA_BIC` do not coincide
out of the box. No code risk.

### L2 — exact bit-form BIC(α) *(optional, faithfulness)*
Add an `LFDABICScoringMethod` computing `−M·H(B,D) − α·PA·ld(M)` with
`PA = Σ 2^{|paᵢ|}` and `ld = log₂`, so α has the paper's literal meaning
(α=0.5 ≡ Schwarz) rather than a rescaled Schwarz penalty. For **binary** PBO
variables this is numerically equivalent to the current implementation up to the
`ln2` constant folded into α, so the value is *faithfulness/traceability*, not
behaviour. Pure pateda-side (subclass the scorer); no `bayes_nets` change.

### L3 — the real departure: paper-faithful EBNA search *(recommended, needs bayes_nets)*
The genuine EBNA-vs-LFDA distinction in the source papers is **search strategy**,
not score: LFDA rebuilds add-only from scratch each generation; EBNA warm-starts
from the previous model and uses **add/delete/reverse** local search. Implementing
this makes the two genuinely different:
- `bayes_nets` already has `StableHillClimbLearner`/`TabuHillClimbLearner`
  (`method="stable_hc"`/`"tabu"`) which *do* add/delete/reverse.
- **What's missing:** those learners cannot be **warm-started from an initial
  adjacency**, and `LearnEBNA` is stateless across generations. Add (a) an
  `initial_structure=` argument to the stable/tabu learner in `bayes_nets`, and
  (b) a stateful `LearnEBNA` that caches the previous generation's DAG and passes
  it as the initial structure (Algorithm B only for `M₁`). This is the single
  change that most faithfully separates `EBNA_BIC` (warm-started local search) from
  `LFDA` (from-scratch add-only) — exactly as the two papers describe.
- **Bonus fidelity for `EBNA_K2+pen`:** the paper adds an explicit penalty
  `−f(N)·dim(S)` to the K2 marginal likelihood plus the Etxeberria (1997)
  automatic per-variable parent bound. `bayes_nets` `method="k2"` has neither; a
  `k2_pen` scorer (K2 marginal likelihood minus `f(N)·dim(S)`, with the parent
  bound) would complete the flexible-EBNA family faithfully.

### L4 — parent-bound faithfulness *(cheap)*
Expose `k_max` prominently on `LFDA` (it maps to `max_parents`) and, for
`EBNA_K2+pen`, add the Etxeberria automatic per-variable bound (also listed in
`Fast_DG_Learning.md` A2 as a search-space constraint). Small, high-clarity.

## 4. Recommendation

1. **L1 now** (documentation + default): LFDA's complexity penalization is already
   implemented as `bic_weight`; make that explicit and pick a default that keeps
   `LFDA` ≠ `EBNA_BIC` out of the box. Zero risk.
2. **L3 next** (the real departure), which needs two small `bayes_nets` additions:
   *warm-start (`initial_structure`) for the add/delete/reverse hill-climbers*, and
   — to finish the flexible-EBNA family — *a penalized-K2 (`k2_pen`) scorer with an
   automatic parent bound*. With these, `EBNA_BIC` becomes the warm-started
   add/delete/reverse learner of Larrañaga (2000) while `LFDA` stays the
   from-scratch add-only `BN(α, k_max)` of Mühlenbein & Mahnig (1999) — a genuine,
   paper-grounded separation.
3. **L2 / L4** are optional faithfulness polish (exact bit-form BIC; explicit
   `k_max` / Etxeberria bound).

### `bayes_nets` additions this implies
- `initial_structure=` (warm-start) for `StableHillClimbLearner` /
  `TabuHillClimbLearner`, so EBNA can carry the previous generation's DAG.
- a **penalized-K2 scorer** `k2_pen` = `log p(D|S) − f(N)·dim(S)` with the
  Etxeberria automatic per-variable parent bound (completes `EBNA_K2+pen`).

Everything else (α complexity penalization, add-only `BN(α,k_max)`, `k_max`) is
already available in pateda today.
