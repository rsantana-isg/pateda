# Can fitness weighting beat the n=625 MN-FDA gap? (signal-boost study)

Follow-up to `docs/Enhancing_Discrimination_Interactions.txt`. The earlier study
concluded, from the **raw intra/inter mutual-information ratio → 1**, that no scheme
can improve discrimination at large `n` / small `N` without increasing `N`. This
study (a) corrects the metric, (b) implements and tests the ESS-preserving weighting
schemes suggested (ranking, log, ESS-targeted Boltzmann), and (c) validates
end-to-end at `n ∈ {100, 300, 625}`. **Bottom line: fitness-proportional weighting —
the existing MN-FDA baseline — is already near-optimal; ranking / log / ESS-targeted
Boltzmann and a structural (common-neighbour) statistic do *not* beat it, and the
n=625 gap is not closable by re-weighting.**

## 1. The metric was measuring the wrong thing

MN-FDA declares an edge from the statistic `G = 2·ESS·MI·ln2` compared to a
`χ²₁` null, so **detection power is governed by the noncentrality**

```
λ = E[G_intra] − 1 = 2 · ESS · MI_true ,
```

not by the raw ratio `mean(MI_intra)/mean(MI_inter)`. The raw ratio is
`(MI_true + floor)/floor`, which stays ≈ 1 whenever the `1/ESS` noise floor
dominates — **hiding a real, growing signal**. Measuring `λ` and the recall of
intra-block pairs at a fixed 5 % false-positive rate on `G`
(`scripts/mnfda_signal_boost.py`), the signal is clearly present and weighting
boosts it — e.g. deceptive3, n=300, N=1000:

| scheme | ESS | λ | recall@5%FPR |
|---|--:|--:|--:|
| uniform | 500 | 0.316 | 0.089 |
| **proportional** | 316 | 0.500 | 0.107 |
| boltzmann(β=0.5) | 339 | 0.474 | 0.110 |
| ranking(s=1.8) | 412 | 0.490 | 0.109 |
| log | 412 | 0.519 | 0.110 |
| ESS-Boltzmann(0.7) | 350 | 0.508 | 0.116 |

So weighting roughly **doubles the noncentrality** vs uniform even at n=300 — the
document's "ratio → 1" pessimism was a metric artefact. But note the second column:
**every ESS-preserving scheme lands within noise of proportional.** Fixed
Boltzmann's advantage erodes at large n (uncontrolled ESS collapse), exactly as the
document found; the ESS-preserving schemes avoid that but do not exceed proportional.

## 2. ESS-preserving weighting schemes (implemented)

`pateda.selection.weighting` gained three ESS-controlled schemes (backward
compatible; `compute_selection_probabilities(mode=…)`):

* `"ranking"` — linear ranking with pressure `s = beta ∈ [1,2]`; bounded weight
  ratio ⇒ ESS stays `~O(N)` regardless of the fitness distribution.
* `"log"` — `p_i ∝ log(1 + (f_i − f_min))`; compresses the range, very gentle.
* `"boltzmann_ess"` — Boltzmann whose `β` is found by bisection so that
  `ESS = target · N` (`beta` = target fraction). Plus the helpers
  `ess_targeted_boltzmann(...)` and `effective_sample_size_from_p(...)`.

The rationale: Boltzmann helps at small n but **collapses ESS** at large n (ESS → 2.5
in the document), inflating the `1/ESS` floor. ESS-targeting concentrates weight on
the fittest *only as much as the ESS budget allows*.

## 3. End-to-end validation (n ∈ {100, 300, 625}, pop 1000)

`scripts/validate_mnfda_weighting.py`, MN-FDA best fitness / optimum, 6 seeds,
Kruskal–Wallis + Dunn (p vs. **proportional**), non-uniform schemes paired with
`use_ess=True`:

| problem | n | uniform | **proportional+ESS** | ranking(1.8)+ESS | log+ESS | ESS-Boltz(0.7)+ESS |
|---|--:|--:|--:|--:|--:|--:|
| deceptive3 | 300 | 0.716 | **0.786** | 0.748 (p=0.003) | 0.765 (p=0.08) | 0.778 (p=0.53) |
| deceptive3 | 624 | 0.664 | **0.697** | 0.679 (p=0.006) | 0.681 (p=0.01) | 0.690 (p=0.31) |
| trap5 | 300 | 0.714 | **0.797** | 0.773 (p=0.006) | 0.771 (p=0.001) | 0.789 (p=0.23) |
| trap5 | 625 | 0.595 | **0.714** | 0.672 (p=0.016) | 0.657 (p=0.0005) | 0.692 (p=0.24) |

**Proportional is the best in every cell.** The uplift over *uniform* is large and
highly significant (trap5 n=625: 0.595 → 0.714, Dunn p = 2.3e-6) — this is the known
MN-FDA baseline (the PBO results used proportional). The user's two suggested schemes,
**ranking and log, are significantly *worse* than proportional** at n=625 (trap5 Dunn
p = 0.016 and 5e-4): they are ESS-preserving but *too gentle* — their bounded /
compressed weight ratios under-concentrate, so the true intra-block signal `MI_true`
is under-boosted and the higher ESS does not compensate (lower `λ = 2·ESS·MI_true`).
ESS-targeted Boltzmann is the only scheme that **ties** proportional (not significantly
different) but never beats it. So **no scheme beats the proportional baseline**, and
the gentle ranking/log schemes are actively worse.

Why proportional is already good: on bounded-fitness problems (deceptive/trap, range
`0…n/k`) proportional's concentration is naturally moderate (ESS ≈ 0.63 N), which is
near the `argmax ESS·MI_true` sweet spot. The fixed 0.7 ESS target is slightly *too
conservative* here, and matching proportional's operating point just reproduces it.

## 4. Structural (higher-order) statistic — also no gain

Since true edges form **cliques** (all intra-block pairs co-elevated) while spurious
edges are isolated, a common-neighbour-boosted score `S_ij = G_ij + γ·Σ_l √(G_il·G_jl)`
was tested. It gave **no improvement** (recall 0.186 → 0.184 at n=120; flat in γ):
at ESS ≈ 500 the per-partner MI estimates are so noisy that pooling `n−2` of them adds
as much noise as signal. Simple pairwise-derived structural pooling cannot rescue the
signal at this SNR.

## 5. Conclusion and recommendations

* **The document's metric understated the signal** (raw ratio vs the noncentrality
  `λ = 2·ESS·MI_true`). Weighting *does* recover substantial detectable signal — which
  is precisely why proportional weighting is the MN-FDA baseline and beats uniform by
  a wide, significant margin at n=625.
* **But there is no further free lunch from re-weighting.** Ranking and log are
  *significantly worse* than proportional at n=625 (too gentle), ESS-targeted
  Boltzmann only ties it, and a common-neighbour structural statistic does not help.
  The n=625 degradation is a
  genuine pairwise-power floor (`λ` too small because the *true* per-block dependency
  in the selected set decays with n), not a weighting-calibration problem — consistent
  with the document and the P16 threshold study.
* **Robustness contribution:** `boltzmann_ess` is a *safer default than proportional*
  for landscapes with unbounded / heavy-tailed fitness, where proportional (like fixed
  Boltzmann) would collapse ESS; on bounded deceptive/trap fitness the two coincide.
* **Where the real gains must come from (unchanged):** larger `N` at large `n`, or a
  genuinely higher-order model that tests block/`k`-way dependencies directly rather
  than pooling pairwise estimates (e.g. the Kikuchi models of P9). Re-weighting the
  same pairwise statistic cannot cross the floor.

Artifacts: `scripts/mnfda_signal_boost.py` (power/λ/recall study),
`scripts/validate_mnfda_weighting.py` (end-to-end), `results/mnfda_signal_boost/*.csv`,
`tests/test_weighting_schemes.py`.
