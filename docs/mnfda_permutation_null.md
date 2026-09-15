# A permutation-null dependency test for MN-FDA (calibration study)

Idea (user): given the selected population, permute each column independently to
build a second matrix, and use the MI between the original columns and the permuted
columns as an empirical example of MI **between independent variables with the data's
own marginals** — a per-pair "permutation test" null. This note asks whether that
`aux_MI` can strengthen MN-FDA's edge-detection power, and implements + tests it.

## 1. What the permutation null gives (and where it can help)

MN-FDA declares an edge when the asymptotic chi-square p-value of `G = 2·ESS·MI·ln2`
falls below a threshold. The asymptotic `χ²₁` null assumes balanced marginals and
large samples. The permutation null instead measures the **actual** finite-sample MI
distribution between independent variables *at the observed marginals*. Two ways to
use it were considered:

* **(a) empirical p-value** — `p[i,j] = P(null MI ≥ MI[i,j])` from the permutation
  null (calibration);
* **(b) marginal-standardized z-score** — `z = (MI − μ_null)/σ_null` to homogenize a
  heteroscedastic null (power).

**Prototype finding (the key diagnostic).** At **balanced** marginals with `N=1000`,
the asymptotic `χ²` is already well-calibrated (false-positive rate 0.050 at nominal
0.05), so both (a) and (b) reproduce the `χ²` result *exactly* — no gain, and a
recall-at-matched-FPR comparison is identical. The permutation null only matters when
the marginals are **skewed**, i.e. **near convergence**, where `χ²` breaks:

| independent-var marginal `p` | actual χ² FPR @ nominal 0.05 | permutation-p FPR |
|--:|--:|--:|
| 0.50 | 0.049 | 0.049 |
| 0.85 | 0.053 | 0.049 |
| 0.95 | **0.025** (conservative) | 0.038 |
| 0.98 | **0.013** (conservative) | 0.042 |

As variables converge (skewed, sparse rare cells) the discrete MI statistic makes
`χ²` erratic — conservative at high skew (0.013 ≪ 0.05), sometimes liberal at
intermediate skew — so it **loses power / mis-detects late in a run**. The
permutation null stays near nominal. So the lever is **calibration near convergence**,
not raw power at balanced marginals; the z-score (b) added nothing over (a) in the
prototype, so the implementation uses the empirical p-value (a).

## 2. Implementation (efficient, opt-in, non-breaking)

`pateda.learning.utils.mnfda_fast`:

* `permutation_null_mi(pop, card, weights)` — shuffles each column independently and
  returns the pairwise MI of the shuffled data. Its off-diagonal `[i,j]` is a null MI
  sample at variables `i`, `j`'s exact marginals. **Cost: one extra MI matrix (2×).**
* `permutation_pvalues(mi, mi_null, marginals)` — marginal-binned empirical upper-tail
  p-values (pairs are compared against a null pooled over the same marginal class).
* `corrected_adjacency(..., pvals_override=…)` — accepts external p-values and applies
  the same multiple-testing correction, so the permutation p-values are a drop-in for
  the `χ²` p-values.
* Toggle `LearnMNFDA(use_permutation_null=True)` / `MNFDA(use_permutation_null=True)`
  (default `False`, behaviour unchanged).

## 3. End-to-end (n ∈ {100, 300, 625}, pop 1000, proportional weighting)

`scripts/validate_mnfda_permnull.py`, MN-FDA best fitness / optimum, χ² vs
permutation-null, Mann-Whitney:

| problem | n | χ² (baseline) | permutation_null | Δ | p |
|---|--:|--:|--:|--:|--:|
| deceptive3 | 99 | 0.944 | **0.969** | +0.024 | **0.010** |
| deceptive3 | 300 | 0.785 | 0.796 | +0.011 | 0.24 |
| deceptive3 | 624 | 0.707 | 0.700 | −0.007 | 0.20 |
| trap5 | 100 | 0.800 | 0.800 | 0 | 1.0 |
| trap5 | 300 | 0.798 | 0.798 | 0 | 1.0 |
| trap5 | 625 | 0.712 | 0.712 | −0.0003 | 0.94 |

**The permutation null is a genuine, significant improvement at small n** (deceptive3
n=99: +0.024, p=0.010) — where MN-FDA converges fast, marginals skew early, and the
better calibration recovers detections the conservative `χ²` misses. It is **neutral
at large n** (no significant difference) and **does not close the n=625 gap**.

## 4. Conclusion

* **Yes, `aux_MI` strengthens the test — via calibration, not raw power.** The
  asymptotic `χ²` is well-calibrated at balanced marginals but erratic once variables
  skew near convergence; the permutation null fixes that, and it helps optimization
  significantly at small n and never significantly hurts.
* **It does not close the n=625 gap.** Consistent with the weighting study and P16, the
  n=625 bottleneck is *signal-limited* (the true per-block dependency in the selected
  set is below the detection floor regardless of the null used), not
  *calibration-limited*. Better calibration cannot manufacture absent signal.
* **Recommendation:** enable `use_permutation_null=True` for small-to-medium `n` and for
  runs that converge quickly (where late-generation skew makes `χ²` unreliable); at very
  large `n` it is a safe no-op. The remaining lever for n=625 is unchanged — larger `N`
  or a higher-order model (Kikuchi / P9).

Artifacts: `scripts/validate_mnfda_permnull.py`, `results/mnfda_signal_boost/validation_permnull.csv`,
`tests/test_permutation_null.py`.
