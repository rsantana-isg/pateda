"""
Generate sbatch commands for the TriModel ensemble EDA study (stage 1).

The single JT scaffold model of the rtr+hyb50w pipeline is replaced by an ensemble of three models:
- a univariate model (independent marginals)                                        (u)
- a connected tree model (maximum spanning tree on the MI matrix, strictly connected)   (t)
- a JT scaffold model, MI k-tree with k=8 parents (bounded-treewidth Bayesian network)   (s)
The tree and the scaffold use the exact same Mutual Information (MI) matrix.  The offspring of a generation are divided among the
models by a splitting rule (tag SPLIT):
  uniform            equal split (SPLIT.uniform)
  improvement        proportional to the cumulative fraction of each model's offspring that beat the threshold fitness of the previous
                     population (SPLIT.improvement; formerly called worst_improvement, still accepted as an alias).  The threshold is the
                     mean fitness of the best half of the previous population (tag TT.mean_best, the default); TT.worst = its worst fitness
  correlation        proportional to the Spearman correlation between the model log-probability and the fitness on the selected
                     population (SPLIT.correlation)

Stage 1 -- 8 configurations (VARIANTS), 150 cells each = 1 200 jobs:
  uniform, improvement, correlation         the ensemble with full sampling only (S.full), no MPC
  scaf_only                                 control: the scaffold alone (MEM.s), full sampling: the same pipeline without ensemble
  tree_scaf, uni_scaf                       ensemble ablations (MEM.ts / MEM.us), uniform split
  hyb_uniform, hyb_improvement              hybrid sampler (S.hyb, RHO.0.5): half of the offspring are full rows, half partial rows (one
                                            family re-sampled from a parent, inverse-entropy choice); the split rule decides how many rows
                                            of each kind every model produces; the parents of the partial rows are the population members
                                            outside the worst slots (the full rows take their place), as in rtr+hyb50w
The baseline rtr+hyb50w and the best JT configuration SG R+ are NOT run here: their cells are in results/pbo_jts_s2_screening_v2 (same code,
caps and seeds), and the analysis compares against them there.

Fixed pipeline (aligned with slurm/launch_pbo_v2.py):
  - replacement: Restricted Tournament Replacement (RTR, window max(2, pop/20))
  - selection: truncation selection (top 50%) with proportional weights
  - mpc: none;  budget: 101 x population evaluations;  random initialisation
  - populations: 10n and 50n for n in {16, 64, 100};  problems: 25 PBO functions, seeds 1-5 (N_RUNS=5)

Usage:
    python3 slurm/launch_pbo_tri_model_experiments.py --summary
    python3 slurm/launch_pbo_tri_model_experiments.py | bash
    TRI_VARIANTS=uniform,scaf_only python3 slurm/launch_pbo_tri_model_experiments.py --summary      # a subset (TRI_SPLITS is an alias)
    TRI_THRESH=mean_best,worst python3 slurm/launch_pbo_tri_model_experiments.py --summary          # also the worst-fitness threshold for the improvement rule
    TRI_BLOCKS=1,6 python3 slurm/launch_pbo_tri_model_experiments.py --summary                      # 10 runs per cell
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_jts_base", os.path.join(_HERE, "launch_pbo_jts_experiments.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

OUT_ROOT = os.path.join("results", "pbo_jts_tri_model")

FIXED = dict(
    learner="tri_model",
    sampler="full",
    mpc="none",
    replacement="rts",
    weighting="prop",
    sel=0.5,
    tw_k=8,
)

VARIANTS = {
    "uniform": dict(tri_split="uniform"),
    "improvement": dict(tri_split="improvement"),
    "correlation": dict(tri_split="correlation"),
    "scaf_only": dict(tri_members="s"),
    "tree_scaf": dict(tri_members="ts"),
    "uni_scaf": dict(tri_members="us"),
    "hyb_uniform": dict(sampler="hyb", rho=0.5, tri_split="uniform"),
    "hyb_improvement": dict(sampler="hyb", rho=0.5, tri_split="improvement"),
}
SPLITS = VARIANTS                                    # legacy name
ALIASES = {"worst_improvement": "improvement", "hyb_worst": "hyb_improvement"}     # former variant names


def split_configs():
    sel = os.environ.get("TRI_VARIANTS") or os.environ.get("TRI_SPLITS")
    names = [ALIASES.get(x.strip(), x.strip()) for x in sel.split(",") if x.strip()] if sel else list(VARIANTS)
    bad = [x for x in names if x not in VARIANTS]
    if bad:
        raise SystemExit(f"TRI_VARIANTS: unknown variants {bad}; choose from {list(VARIANTS)}")
    thr = [x.strip() for x in os.environ.get("TRI_THRESH", "mean_best").split(",") if x.strip()]
    badt = [x for x in thr if x not in ("mean_best", "worst")]
    if badt:
        raise SystemExit(f"TRI_THRESH: unknown levels {badt}; choose from mean_best, worst")
    out = {}
    for n in names:
        kw = VARIANTS[n]
        if kw.get("tri_split") == "improvement":                  # the threshold only matters for this rule
            for t in thr:
                out[n if t == "mean_best" else f"{n}+TT.{t}"] = {**kw, "tri_thresh": t}
        else:
            out[n] = kw
    return out


def config_tag(kw: dict) -> str:
    return L.T(**{**FIXED, **kw})


def all_tags():
    return [config_tag(kw) for kw in split_configs().values()]


def exp_tri(a):
    blocks = tuple(int(b) for b in os.environ.get("TRI_BLOCKS", "1").split(","))
    return L.ALL25, [
        L.cell(t, d, pm, blocks=blocks)
        for t in all_tags()
        for d in a.dims_or((16, 64, 100))
        for pm in (10, 50)
    ]


L.EXPERIMENTS = {"tri": exp_tri}
L.OUT_BASE = "results"

if __name__ == "__main__":
    if "--out-root" not in sys.argv:
        sys.argv += ["--out-root", OUT_ROOT]
    L.main()
