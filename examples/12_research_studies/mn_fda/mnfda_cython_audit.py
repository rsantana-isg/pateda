"""Cython-support + single-generation timing audit for MN-FDA variants.

Runs a few generations of each MN-FDA variant (and the MI-bounded-parent BN-EDAs)
on deceptive3 at n=615, N=10*n, and reports the per-generation wall time so we can
confirm each variant is C-accelerated and fast enough before the large-scale run.
"""
import os, sys, time
for _v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v,"1")
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))   # run without installation
from pateda._accelerated import get_acceleration_status
from pateda.algorithms.discrete import (
    MNFDA, MNFDAR, MNFDAP, MNFDAG, MNFDAGR, JT_EBNA_K2, JT_BOA, JT_LFDA)
from pateda.functions.discrete_binary.toy_functions.deceptive import deceptive3

N_VARS = int(sys.argv[1]) if len(sys.argv) > 1 else 615
POP    = int(sys.argv[2]) if len(sys.argv) > 2 else 10 * N_VARS
NGEN   = int(sys.argv[3]) if len(sys.argv) > 3 else 3
SEED   = 111


def build(name):
    common = dict(n_vars=N_VARS, cardinality=2, fitness_func=deceptive3,
                  pop_size=POP, n_gen=NGEN, random_seed=SEED)
    if name == "MNFDA test o0":     return MNFDA(**common, order=0, edge_test=True)
    if name == "MNFDA test o1":     return MNFDA(**common, order=1, edge_test=True)
    if name == "MNFDA kMI  o0":     return MNFDA(**common, order=0, edge_test=False)
    if name == "MNFDA kMI  o1":     return MNFDA(**common, order=1, edge_test=False)
    if name == "MNFDA-R":           return MNFDAR(**common)
    if name == "MNFDA-P (MPC)":     return MNFDAP(**common)
    if name == "MNFDA-G (Gibbs)":   return MNFDAG(**common)
    if name == "MNFDA-GR":          return MNFDAGR(**common)
    if name == "JT_EBNA_K2 (BN/MI)":return JT_EBNA_K2(**common)
    if name == "JT_BOA (BN/MI)":    return JT_BOA(**common)
    if name == "JT_LFDA (BN/MI)":   return JT_LFDA(**common)
    raise ValueError(name)


VARIANTS = ["MNFDA test o0", "MNFDA test o1", "MNFDA kMI  o0", "MNFDA kMI  o1",
            "MNFDA-R", "MNFDA-P (MPC)", "MNFDA-G (Gibbs)", "MNFDA-GR",
            "JT_EBNA_K2 (BN/MI)", "JT_BOA (BN/MI)", "JT_LFDA (BN/MI)"]

if __name__ == "__main__":
    st = get_acceleration_status()
    # Optional 4th arg: run only the variant with this index (for per-variant
    # timeouts so one slow/hung variant does not block the rest of the audit).
    only = int(sys.argv[4]) if len(sys.argv) > 4 else None
    names = [VARIANTS[only]] if only is not None else VARIANTS
    if only is None:
        print(f"Cython available={st['available']} enabled={st['enabled']}  "
              f"n={N_VARS} pop={POP} gens={NGEN}")
        print(f"{'variant':<22}{'best':>10}{'total(s)':>10}{'s/gen':>9}  note")
        print("-" * 66)
    for name in names:
        try:
            alg = build(name)
            t0 = time.perf_counter()
            stats, _ = alg.run(verbose=False)
            el = time.perf_counter() - t0
            flag = "SLOW?" if el / NGEN > 20 else ""
            print(f"{name:<22}{stats.best_fitness_overall:>10.2f}{el:>10.1f}"
                  f"{el/NGEN:>9.2f}  {flag}")
        except Exception as e:
            print(f"{name:<22}{'ERR':>10}  {type(e).__name__}: {str(e)[:60]}")
