# Bounded-BN-EDAs vs MN-FDA on PBO — analysis outputs

Produced by `scripts/analyze_bn_mnfda_results.py` from
`results/pbo_bn_mnfda_data_cluster/` (results of `slurm/launch_bn_mnfda_pbo.py`).

Grid (derived from disk): **48 algorithms × 3 selections (FP, BZ, RTS) × 25 PBO
functions × dims {16, 64, 625} = 25200 jobs.**
Algorithm families: 11 base BN learners × k∈{4,8} × {bounded (`BND{k}_*`),
bounded+MPC (`BND{k}_*_MPC`)} = 44, plus `MNFDA_k{4,8}` / `MNFDAP_k{4,8}` = 4.

## 1. Completion (`completion/`)
- **24 694 / 25 200 jobs finished** with all expected runs (98.0 %).
- **174 jobs produced no output** (no JSON — killed mid-run); **all at n=625**,
  concentrated on the hardest functions (f21:60, f22:55, f18:21, f20:16) and
  spread across many BN learners. **MN-FDA / MNFDAP finished everything.**
- **331 partial-run jobs** (fewer runs than expected), dominated by
  `EBNA_PC` / `EBNA_PC_MPC` at n=16/64 (per-run learner failures). 1 bad JSON.
- Files: `job_status.csv` (per job), `incomplete_jobs.csv`,
  `incomplete_cells.csv` (per (algorithm,dim,function) cell < 100 %),
  `completion_cells.csv`, `completion_by_alg_dim.csv`, `completion_heatmap.pdf`.
  52 820 individual runs were recovered and used (partial jobs' completed runs
  are kept).

## 2. Grouped iohinspector figures & tables (`groups/<G>/<SEL>/`)
The 48 algorithms are split into **four groups** (≈13 lines each, MN-FDA refs
included for comparison) to avoid clutter:
`bnd_k4`, `bnd_k8`, `mpc_k4`, `mpc_k8`. Per group × selection × dimension:
- `table_final_dim{d}.tex` — final best fitness (mean ± std), functions × algorithms.
- `table_aocc_dim{d}.tex` + `aocc_dim{d}.csv` — AOCC (anytime performance).
- `ecdf_dim{d}.pdf` — ECDF of target achievement, pooled over functions.

## 3. Champion convergence (`champions/<SEL>/`)
Fixed-budget convergence per (function, dimension) for a curated champion set
(best of each family + all MN-FDA): `fixed_budget_f{fid}_dim{d}.pdf`.

## 4. Cross-cutting analysis over ALL algorithm–selection combinations (`overall/`)
Here an **"algorithm" is a (model, selection) combination** — the three selection
methods are distinct configurations, so all **48 × 3 = 144 combinations** compete
independently in the ranking, success rate and significance tests.
- `final_fitness.csv` — master per-run table (algorithm, selection, function,
  dim, seed, best_y, evals, normalized quality, reached-best flag).
- `summary_by_alg.csv` — per (model, selection, dim): n_runs, mean final,
  mean normalized quality, success rate (`combo` column = `model__SEL`).
- `success_rate.csv` — combination × dim (success = reached the best value found
  by any run of that (function, dim), i.e. best-known-in-study).
- `ranking_dim{d}.csv`, `ranking_all_dims.csv`, `table_ranking_dim{d}.tex` —
  ranking of the 144 combinations by **average rank**, with mean normalized
  quality and success rate (CSV = all 144; LaTeX table = top 30).
- `friedman_dim{d}.txt`, `nemenyi_dim{d}.csv`, `kruskal_wallis.csv` —
  significance across the combinations.
- `avg_rank_dim{d}.pdf`, `success_rate_dim{d}.pdf` — bar charts over all 144
  combinations (colour: blue = MN-FDA, orange = BND+MPC, grey = BND).

## Headline findings (ranking each model×selection independently)
- **Selection method is the dominant factor at n=625.** The top combinations are
  all **FP (fitness-proportional)** selection; **RTS collapses** (mean success
  0.028 vs FP 0.283, BZ 0.239). Best combos: `BND4_A4_mdl__FP`,
  `BND4_A1_dt__FP`, `BND4_EBNA_K2__FP` … Friedman over 124 fully-covered combos
  p ≈ 1.6e-240.
- **n=16 (easy):** MN-FDA / MNFDAP win, best with **RTS** (`MNFDAP_k8__RTS`,
  `MNFDA_k8__RTS`, ~0.95 success) — RTS is good for MN-FDA on easy problems but
  poor for the BN learners at scale.
- MPC and k=8 still help within a fixed selection, but the earlier
  pooled-over-selection picture (which made BND+MPC/k8 look best at n=625) was
  masking that **FP is what carries those variants**; with selection separated,
  FP variants of several learners top the ranking.
- `EBNA_PC*` remains the least reliable learner (partial/failed runs, AOCC≈0.15
  on f1).

Note: the per-group tables/figures in `groups/` are already split by selection,
so they are unaffected by this combination-based view.

## Combined LaTeX report
`bn_mnfda_report.pdf` (100 pp.) gathers all of the above — completion, the
144-combination overall ranking (tables + average-rank/success figures +
Friedman), the four groups' per-function final-fitness and AOCC tables + ECDF
figures, and champion convergence curves. Regenerate with:
```
python3 scripts/make_bn_mnfda_report.py results/pbo_bn_mnfda_analysis
cd results/pbo_bn_mnfda_analysis && latexmk -pdf bn_mnfda_report.tex
```

## Reproduce
```
python3 scripts/analyze_bn_mnfda_results.py \
    results/pbo_bn_mnfda_data_cluster results/pbo_bn_mnfda_analysis [all|fast|figs]
```
`fast` = completion + tables/rankings/CSVs (pandas, seconds); `figs` = the
iohinspector AOCC/ECDF/convergence figures (a few minutes; builds one small
DataManager per (function,dimension) to stay linear).
