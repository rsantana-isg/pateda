"""
Variant of the E22 launcher (slurm/launch_pbo_tri_model_boltz_experiments.py with TRI_BETA=2.0: whole population, Boltzmann beta=2.0 weights) in which the ONLY
difference is that the exact most probable configuration (MPC) of every model of the ensemble is computed each generation and put among the offspring (tag M.tri
instead of M.none).
  * One MPC per active model (univariate, connected tree, JT scaffold; fewer in the ablations), computed exactly (mpc_from_bn: junction-tree max-product; the
    univariate and tree MPCs are exact too, see scripts/check_tri_mpc.py).
  * An MPC is NOT added if it is already a member of the current population, or if it equals the MPC of an earlier model (order uni, tree, scaffold).
  * An MPC takes one of the offspring slots of its model (the other rows of the model are sampled as in E22), so there are N offspring and N evaluations per
    generation as before; the MPCs then go through RTR replacement with the other offspring.  In the hybrid sampler the MPC takes a full-row slot.
Results go to results/pbo_jts_tri_model_boltz_b2.0_mpc; E20-E22 are not touched.

Usage (same switches as the E20 launcher):
    python3 slurm/launch_pbo_tri_model_boltz_b2.0_mpc_experiments.py --summary
    python3 scripts/run_local_tri_boltz_grid.py --script slurm/launch_pbo_tri_model_boltz_b2.0_mpc_experiments.py --workers 14        # THIS computer
"""
import importlib.util
import os
import sys

os.environ["TRI_BETA"] = "2.0"
_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("launch_tri_boltz_base", os.path.join(_HERE, "launch_pbo_tri_model_boltz_experiments.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)
M = B.M

OUT_ROOT = os.path.join("results", "pbo_jts_tri_model_boltz_b2.0_mpc")
M.FIXED = {**M.FIXED, "mpc": "tri"}                 # read at call time by config_tag()/all_tags()
M.OUT_ROOT = OUT_ROOT
L = M.L                                             # base launcher module (read by scripts/analyze_pbo_jts.py)

if __name__ == "__main__":
    if "--out-root" not in sys.argv:
        sys.argv += ["--out-root", OUT_ROOT]
    M.L.main()
