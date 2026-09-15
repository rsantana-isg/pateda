# excluded_code

Superseded implementations moved out of the active `pateda` package.

## MN-FDA clique-enumeration family (replaced by the new two-variant MN-FDA)
The new `MNFDA` (sparse graph -> per-variable cliques -> running-intersection
forest) and `MNFDA-P` (the same, plus the junction-tree most-probable
configuration) replace the following, which suffered a maximal-clique
enumeration blow-up on dense graphs at large n:

- `pateda_learning/mnfda_maxclique.py` — the original `LearnMNFDA` (all maximal
  cliques via networkx `find_cliques`; the OOM/hang source).
- `pateda_learning/mnfda_s.py`         — `LearnMNFDAS` (per-variable cliques).
- `pateda_learning/mnfda_sparse.py`    — `LearnMNFDASparse` (sparse graph).
- `pateda_learning/mnfda_s_sparse.py`  — `LearnMNFDASSparse`.
- `pateda_learning/mnfda_forest.py`    — `LearnMNFDAForest` (forest over maximal cliques).

Reusable kernels (`corrected_adjacency`, `bound_neighborhood`,
`build_per_variable_cliques`, `build_running_intersection_forest`, ...) live in
`pateda.learning.utils.mnfda_fast` and are used by the new `LearnMNFDA`.

`MNFDAR` (interaction-matrix-restricted) and `MNFDAG`/`MNFDAGR` (Gibbs) remain in
the library.

## Scripts
The MN-FDA "selected study" scripts (compare/run/launch/slurm_selected_pbo).

## Tests
`tests/test_map_sampling.py` (moved to `excluded_code/tests/`) exercised the
`SampleInsertMAP` MAP-sampling sampler on the OLD MN-FDA `MarkovNetworkModel`
(maximal-clique structure with full-joint clique tables).  The new `MNFDA`
returns a running-intersection-**forest** `FactorizedModel`, and `MNFDA-P` now
gets its most-probable configuration natively via `SampleFDAWithMPC`
(`pateda.sampling.fda_mpc`), so the `SampleInsertMAP` + old-MN-FDA path is
superseded.  `pateda.sampling.map_sampling` itself remains in the library.

The pre-existing failures `test_fda_splits_oversized_cliques` and
`test_mnfdar_limits_clique_table_size` (both unrelated to this refactor) were
already failing on the committed tree and are left untouched.

## High-cardinality note
The new `LearnMNFDA` bounds clique **size** (`max_clique_size`) but not clique
**table size**, so on high-cardinality problems a size-k clique table is
`prod(card)`-large.  For binary problems (the PBO study) this is at most
`2^max_clique_size`.  Restore a table-size cap if high-cardinality MN-FDA is
needed (the old learner had `limit_table_size` / oversized-clique splitting).
