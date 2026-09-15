# A1 benchmark note — decision-tree vs decision-graph structure search

**Purpose.** A1 of `bayes_nets_implementation_instructions.md` asks for an
empirical comparison of the `dt` (decision-tree CPD) and `dg` (decision-graph
CPD) structure-search cost, since A1's value is empirical: `dt` already runs
end-to-end and is the cheap alternative to the expensive `dg` search.

**Setup.** Selected-set size `N = 100` rows, `max_parents = 6`, `alpha = 1.0`,
binary variables, a noisy chain/blocks generative structure, one full
`BayesianNetwork.fit(...)` per configuration (structure search **and**
local-structure CPDs). Times are wall-clock seconds on the development machine;
they are meant for *relative* comparison, not as absolute guarantees.

## Structure-search time (seconds)

| n (vars) | `dt` | `dg` (exact) | `dg` + `fast_local_scoring` | `dg_ndg` |
|---------:|-----:|-------------:|----------------------------:|---------:|
|   32     | 0.63 |  2.76        | 2.53                        | **0.048** |
|   48     | 2.64 | 12.71        | 12.24                       | **0.114** |
|   64     | 8.80 | > 100 (impractical) | —                    | **0.202** |
|  100     | > 100 (impractical) | > 100 (impractical) | —          | **0.523** |

Notes:

- **`dt` ≈ 4–5× cheaper than exact `dg`** at the sizes where both finish
  (n = 32: 2.76 / 0.63 ≈ 4.4×; n = 48: 12.71 / 2.64 ≈ 4.8×). The gap is the
  `dg` leaf-merge step (`_merge_leaves`, `O(#leaves²)` per candidate move) that
  `dt` does not pay. This is exactly why HBOA-Light **A1** uses `dt` CPDs.
- Exact `dg` becomes impractical from n ≈ 64 upward under a full HC search
  (the ~9 h/run at n = 100 quoted in the instructions). `dt` is still feasible
  at n = 64 but also blows up by n = 100 because the HC search itself is
  `O(iter · n² · score)`.
- **`fast_local_scoring` (A3)** gives a modest constant-factor improvement on
  the *whole fit* at these sizes (~1.05–1.09×) because the HC search cost is
  dominated by the number of candidate moves and by the merge step, neither of
  which the cached statistics change. In isolation the per-split score is much
  cheaper — see below.
- **`dg_ndg` (A5)** is the decisive win: it avoids the HC search entirely and
  is **1–2 orders of magnitude** faster than exact `dg` (n = 32: 2.76 / 0.048 ≈
  57×; n = 48: 12.71 / 0.114 ≈ 111×), and it is the only decision-graph builder
  that stays sub-second at n = 100 (0.52 s).

## A3 per-split speed-up (cached sufficient statistics)

Isolating the scorer (where A3 actually acts): `local_score` for one variable
with 6 candidate parents, all cardinality 4, `N = 100`, averaged over 300 calls.

| scorer | ms / call | speed-up |
|--------|----------:|---------:|
| `DecisionGraphBayesianScorer` (exact) | 0.16 | 1.0× |
| `FastDecisionGraphBayesianScorer`     | 0.06 | **2.8×** |

The fast scorer returns the **identical** score (asserted in
`tests/test_dg_speedups.py::TestFastScorers`); the win grows with cardinality
and parent-set size, where per-value masking in the exact scorer is most
wasteful.

## sample_weights fix (A1)

`DecisionTreeLearner.learn` and `DecisionGraphLearner.learn` now forward
`sample_weights` into `StableHillClimbLearner.learn` (previously they baked the
weights into the scorer only and dropped them on the `.learn(...)` call). The
weighted structure search is unchanged numerically, but the weights now reach
every code path explicitly, matching the `sample_weights` contract used by the
customized-selection EDAs.

## Takeaways for HBOA-Light

- **A1 (`dt`)**: a ~4–5× cheaper, still-samplable alternative to `dg`.
- **A3 (`fast_local_scoring`)**: same score, ~3× cheaper per split; helps most
  at higher cardinality.
- **A5 (`dg_ndg`)**: the constructive learner that makes decision-graph EDAs
  tractable at n = 64/100, where the search-based `dg` is not.
