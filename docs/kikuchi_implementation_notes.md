# Kikuchi-approximation EDAs — implementation notes (Problem P9)

Block-by-block map from the pateda code to the two source papers. These models are
subtle, so this document pins every code block to the exact equation/algorithm it
implements, and states clearly where the sampler is approximate.

Papers:
* **[K1]** R. Santana, *Estimation of Distribution Algorithms with Kikuchi
  Approximations*, Evolutionary Computation 13(1):67–97, 2005
  (`docs/papers_for_PROBLEMS/Kikuchi/LastKikuchiLast.pdf`).
* **[K2]** R. Santana, P. Larrañaga, J. A. Lozano, *Mixtures of Kikuchi
  Approximations*, ECML 2006, LNAI 4212:365–376
  (`docs/papers_for_PROBLEMS/Kikuchi/Mixtures of Kikuchi Approximations.pdf`).

## 1. What a Kikuchi approximation is

Over a **region-based decomposition** `R` of the independence graph (a set of regions
closed under intersection, with integer *counting numbers* `c_R`), the Kikuchi
approximation of the distribution is **[K1] Eq. 3**

```
k(x) = ∏_{R ∈ R} p(x_R) ** c_R .
```

It is generally **not** a normalized probability (its partition function `Z_k` is
intractable), so it is used either as an *evaluator* (product/division of region
marginals by the sign of `c_R`) or, via `p̃(x)=k(x)/Z`, as a *generator* by Gibbs
sampling. A decomposition is **valid** when every variable's counting numbers sum to
one, **[K1] Eq. 2**: `∑_{R: i∈R} c_R = 1`.

## 2. MN-EDA learning — `learning/mnkikuchi.py`

Implements **[K1] Algorithm 2** (learn a Kikuchi approximation from the selected set):

| Code | Paper |
|---|---|
| `LearnKikuchi.learn` → `compute_mi_matrix_fast` + `corrected_adjacency(alpha)` | Alg. 2 step 1: independence graph via chi-square tests at significance `alpha` (paper default 0.75) |
| `bound_neighborhood(adjacency, mi, max_neighbors)` | Alg. 2 step 2 / §6.2: refine — cap incident edges to `r−1` so max clique ≤ `r` |
| `nx.find_cliques` (+ `_bound_clique_sizes`) | Alg. 2 step 3 / §6.3: maximal cliques (Bron–Kerbosch) |
| `build_region_decomposition(cliques)` | Alg. 2 step 4 / **Algorithm 1**: `R0` = maximal cliques (`c=1`), close under intersection (`Φ`), order by inclusion, counting numbers **Eq. 4** `c_R = 1 − ∑_{S⊃R} c_S`, keep `c_R≠0` |
| `_region_marginal` | Alg. 2 step 5: region marginals `p(x_R)` (Laplace estimator) |
| `counting_numbers_valid` | validity check **Eq. 2** |

`build_region_decomposition` is verified against **[K1] Example 2/4**: for that graph
the maximal cliques get `c=1`, the size-2 regions `c=−1`, the singletons `c=1`, and
`c_{1,2} = 1 − (c_{1,2,5}+c_{1,2,3}) = −1` (`tests/test_kikuchi.py`).

The model is returned as a `MarkovNetworkModel`: `structure` = the regions,
`parameters` = the region marginal tables, `metadata` = the counting numbers `c_R`,
the per-variable region membership `regions_of_var`, and the cardinalities.

## 3. MN-EDA sampling — `sampling/kikuchi.py`  (**approximate: Gibbs/MCMC**)

Implements **[K1] §5**. `k` satisfies the local Markov property (**[K1] Theorem 4**),
so the Gibbs full conditional (**[K1] Theorem 3 / Eq. 15**) depends only on the
regions containing `X_i`:

```
k(x_i | x_{-i})  ∝  ∏_{R: i∈R} p(x_R) ** c_R ,   normalized over x_i .
```

| Code (`SampleKikuchi`) | Paper |
|---|---|
| `_region_index_tables` | precompute, per variable, the regions containing it (`Theorem 3` uses only these) |
| inner loop `logits += c_R * log p(x_R with x_i=v)` then softmax | the conditional Eq. 15; computed in **log space** because `c_R` can be negative |
| `n_iters = IT·n·ln n`, `random_order` | GS schedule: `Cy` cycles, visitation scheme `VS` |
| random initial `pop` | `In = 0` (random start) |

**This sampler is approximate** — it is MCMC and converges to `p̃(x)` only in the
limit of long chains (the paper's own choice; the intractable `Z_k` rules out exact
sampling). Laplace-smoothed marginals keep every conditional positive, so the chain
is ergodic (**[K1] §5**). Following Problem P8, all chains are advanced in parallel
with numpy for speed.

`kikuchi_logscore(model, X)` returns `log k(x) = ∑_R c_R log p(x_R)` (**Eq. 3**),
used by the mixture E-step.

## 4. Mixture of Kikuchi — `learning/mixture_kikuchi.py`, `sampling/mixture_kikuchi.py`

Implements **[K2]**: `k^m(x) = ∑_j λ_j k_j(x)` (**[K2] Eq. 4**), fit by **Kikuchi-EM**
(**[K2] Algorithm 1**):

| Code (`LearnMixtureKikuchi`) | Paper |
|---|---|
| initial components, one per `alpha` in `linspace(0.3,0.9,m)` | §3 heuristic: init each component with a different significance `alpha` |
| E-step: `logk = kikuchi_logscore`; softmax of `log λ_j + log k_j` | **Eq. 7** `γ_j(x^i)=λ_j k_j(x^i)/∑ λ k` — uses the **raw (unnormalized) Kikuchi values**, as the paper states after Eq. 6 |
| `Gamma = γ.sum(0)`, `q_j = γ_j/Γ_j` | **Eqs. 8–9** |
| M-step: `_fit_component(data, p=q_j)` (re-learn Kikuchi from data weighted by `q^j`); `λ_j = Γ_j/Z` | **Alg. 1** lines 6–8 |
| terminate on `|Δ mean log-mixture| < tol` | paper's likelihood-change stop |

`SampleMixtureKikuchi` implements **[K2] Algorithm 2** sampling: draw a component
`j ~ λ` (the latent choice variable `Z`), then Gibbs-sample from `k_j` with
`SampleKikuchi`; individuals of the same component are batched.

## 5. Registration, tests, example

* Algorithms `MNEDA` (`MN-EDA`) and `MixKikuchiEDA` (`MIX-KIKUCHI`) in
  `algorithms/discrete.py`, exported from `pateda`.
* `tests/test_kikuchi.py`: region decomposition vs the paper example; Eq. 2 validity;
  valid sampling that captures within-block (not cross-block) dependence; MN-EDA
  improving to near-optimum on Deceptive3 and one-generation Trap5; mixture learn +
  sample.
* `examples/mnkikuchi_deceptive.py`: MN-EDA vs UMDA on a concatenated deceptive
  function (MN-EDA reaches the optimum where UMDA's independence model cannot).

## 6. Honest limitations

* **Sampling is approximate** (Gibbs/MCMC), exactly as in [K1]; exact sampling is
  infeasible because `Z_k` is intractable. For chordal graphs the decomposition
  reduces to a junction tree (**[K1] Theorem 2**) and would be exactly samplable — a
  possible fast path, not implemented here.
* The mixture E-step uses raw Kikuchi values (unnormalized), per [K2]; this is an
  approximation of a true likelihood and can make the EM objective non-monotone.
* The independence-graph learning reuses pateda's MN-FDA chi-square machinery rather
  than the paper's exact order-0/1/2 PC-style tests; the region-decomposition and
  Kikuchi/counting-number machinery (the novel parts) follow the papers exactly.
