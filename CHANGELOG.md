# Changelog

All notable changes to `pateda` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project aims to follow
[Semantic Versioning](https://semver.org/) from `1.0.0` on.

## Deprecation policy

* `pateda` is `3 - Alpha` until `1.0.0`; minor releases (`0.x`) may change
  behaviour, but every user-visible behavioural change is listed here under
  **Changed** or **Deprecated**.
* A deprecated argument or behaviour keeps working for at least **one minor
  release** after the release that announces it, and emits a `FutureWarning`
  (argument aliases) or `UserWarning` (behaviour that may silently give a
  different result than the user expects).
* Removals happen only in a minor release (`0.x`) after that grace period and
  are listed under **Removed**. From `1.0.0`, removals happen only in major
  releases.
* Every warning message names the replacement.

## [0.4.0] - unreleased

### Added
- `pateda.acceleration_summary()`: one-block, human-readable state of the 10
  compiled extensions. A one-time `UserWarning` is emitted the first time a
  pure-Python fallback is used because an extension is missing (silence with
  `PATEDA_SILENCE_C_EXT_WARNING=1`; not emitted when you disable the extensions
  on purpose with `PATEDA_DISABLE_C_EXT=1`).
- `SampleCUMDA(method=...)` and `CUMDA(method=...)`: `"sus"` (default, as before),
  `"permuted_sus"` (SUS over a fresh random permutation of the variables per
  individual) and `"choice"` (exact sampling without replacement). The last two
  do not depend on the variable order and keep diversity on large sparse
  problems.
- `LearnTreeModel` / `LearnTreeModelR` / `TreeEDA` / `TreeEDAR`: `min_smooth`
  (default `1.0`, identical to the former hard-coded floor). Use
  `alpha=0.01, min_smooth=0.0` for large-n problems.
- `PBIL(learning_rate=...)`: preferred name of the PBIL learning rate.
- `ElitistReplacement(mode="pareto")`: non-dominated-front + crowding-distance
  elitism for multi-objective fitness.
- `UnitationRepairing.repair(..., rng=...)` and `unitation_repairing(..., rng=...)`;
  `EDA` passes its own generator when the repairing method accepts one.
- `pateda.learning.utils.markov_network.fda_to_markov_network`.
- `PATEDA_NATIVE_ARCH=1` environment variable for opt-in `-march=native` source
  builds.
- `MANIFEST.in`, this changelog.
- Release workflow: `publish.yml` now builds manylinux wheels (cp310-cp312, x86_64+aarch64) and the sdist, and publishes only if all succeed; rationale and risks in `.github/workflows/README_publish_change.md`. `tests.yml` adds the compatibility matrix.
- Pytest markers `slow` and `external` (see *Testing*).

### Changed
- **Build:** `setup.py` no longer passes `-march=native` (it produced binaries
  that die with `SIGILL` on older CPUs). Default builds and wheels use portable
  code generation. Local builds can opt in with `PATEDA_NATIVE_ARCH=1`.
- **Python support:** `requires-python = ">=3.10"` (Python 3.9 dropped; wheels
  target cp310, cp311, cp312).
- **OpenMP threads:** `c_mutual_info` kernels called with `num_threads=0` now
  honour `OMP_NUM_THREADS` and `SLURM_CPUS_PER_TASK` (the smaller one) before
  falling back to all cores.
- **`LearnMNFDAR` / `LearnMNFDAGR`:** mutual information and the chi-square /
  G-test are evaluated only on the pairs allowed by the interaction matrix,
  through the compiled `pair_mask` kernel (about 30-45x faster at n=1802 with a
  5% mask; adjacency matrices are identical to the former per-pair loops).
- **`SampleCUMDA`:** every individual now has *exactly* `n_ones` ones in all
  modes. Previously `"sus"` could return fewer when one variable had
  `n_ones * q_i > 1` (duplicate picks); the missing ones are now drawn without
  replacement.
- **`LearnMNFDA`, `LearnMNFDAG`, `LearnMNFDAR` with `return_factorized=False`**
  now return a `MarkovNetworkModel` with clique variable lists and N-d clique
  potentials (their product equals the factorized model). Before, the FDA row
  matrix was stored verbatim, which made `SampleGibbs` (IndexError),
  `MAPInference` and `SampleInsertMAP` fail. The exact FDA structure is kept in
  `model.metadata["fda_structure" / "fda_tables"]`, so `model_logprob` is
  unchanged.
- `SampleGibbs` general-clique path now reads N-d clique potentials.
- `GMRFEDA` / `GaussianNetworkEDA`: fills the model/population/fitness cache and
  is reproducible for a fixed `random_seed` (the sampler now receives the EDA's
  generator).
- `tests/test_discrete_eda.py::test_ebna_on_deceptive` uses `max_parents=3` and
  elitism (order-4 traps cannot be captured with the default `max_parents=2`).
- Vendored GNBG instances (`functions/GNBG_Instances.Python-main/`, 24 `.mat`
  files) are no longer shipped inside the package (licensing). Use the upstream
  GNBG library and apply `pateda` to it.

### Deprecated
- `PBIL(alpha=...)` as the name of the learning rate. It keeps working; passing
  both `alpha` and `learning_rate` emits a `FutureWarning` and `learning_rate`
  wins. `alpha` elsewhere in `pateda` is a Laplace pseudo-count, a different
  quantity. Planned removal of the alias: not before `0.6.0`.
- `ElitistReplacement` on multi-objective fitness with the default
  `mode="scalar"` (ranks by the row *mean* of the objectives) emits a
  `UserWarning` once per instance. Use `mode="pareto"`. The scalar behaviour
  stays available; the default will change at `1.0.0`.

### Behaviour notes
- `fresh_random`-style replenishment of exhausted candidate pools is unchanged
  in this release; it will be documented with its own switch in a later release.
- The `"rl"` auto-configurator is registered but needs the companion package
  `rl_eda`, which is not part of the PyPI distribution (planned as
  `pateda[rl]`). Creating it without `rl_eda` raises an explanatory
  `ImportError`.

### Testing
- `@pytest.mark.external` tests (need P3/GOMEA binaries or external datasets) and
  `@pytest.mark.slow` benchmark gates are deselected by default; run them with
  `pytest -m "external or slow"`.

## [0.3.0]

Last release published to PyPI before this changelog (pure-Python wheel
without the compiled `pateda._accelerated` extensions).
