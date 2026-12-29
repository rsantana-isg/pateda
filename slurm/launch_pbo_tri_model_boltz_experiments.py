"""
Variant of slurm/launch_pbo_tri_model_experiments.py (E20): the same eight TriModel configurations, but every model learns from the WHOLE population
(selection ratio 1.0, tag SEL.1) with Boltzmann weights, beta = 1.5 (tag W.boltz1.5), instead of the top 50% with proportional weights.
Truncation selection with ratio 1 keeps all N solutions; the weights p_i ~ exp(beta * standardised fitness_i) are passed to the three learners (univariate, tree, JT
scaffold: the shared MI matrix and all conditional probability tables) as sample weights.  Everything else is as in E20 (RTR, no MPC, no BHC, cap 101 x population,
25 PBO functions, n in {16,64,100}, populations 10n and 50n, seeds 1-5).  Results go to results/pbo_jts_tri_model_boltz, so the E20 results are not touched.

Usage (same switches as the E20 launcher):
    python3 slurm/launch_pbo_tri_model_boltz_experiments.py --summary
    python3 slurm/launch_pbo_tri_model_boltz_experiments.py | bash                 # cluster
    python3 scripts/run_local_tri_boltz_grid.py --workers 14                        # THIS computer, no Slurm
    TRI_VARIANTS=uniform,scaf_only python3 slurm/launch_pbo_tri_model_boltz_experiments.py --summary
"""
import importlib.util
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_tri_base", os.path.join(_HERE, "launch_pbo_tri_model_experiments.py"))
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

BETA = os.environ.get("TRI_BETA", "1.5")            # TRI_BETA=2.0 -> tag W.boltz2.0, results/pbo_jts_tri_model_boltz_b2.0
OUT_ROOT = os.path.join("results", "pbo_jts_tri_model_boltz" + ("" if BETA == "1.5" else f"_b{BETA}"))
M.FIXED = {**M.FIXED, "weighting": f"boltz{BETA}", "sel": 1.0}      # read at call time by config_tag()/all_tags()
M.OUT_ROOT = OUT_ROOT
L = M.L                                                         # base launcher module (read by scripts/analyze_pbo_jts.py)

if __name__ == "__main__":
    if "--out-root" not in sys.argv:
        sys.argv += ["--out-root", OUT_ROOT]
    M.L.main()
