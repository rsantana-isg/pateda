"""
Optimise a GNBG instance with pateda continuous EDAs -- WITHOUT bundling GNBG.

pateda does not ship the GNBG instances or code (they are distributed under the GPL by
their authors).  Download the upstream package yourself and point this script at the
directory that contains ``f1.mat`` ... ``f24.mat``:

    https://github.com/rohitsalgotra/GNBG-Instances      (``GNBG_Instances.Python-main``)

This file only *reads* the parameter files with SciPy and evaluates the GNBG objective
from its published definition (one pass, vectorised over the population):

    f(x) = min_k [ sigma_k + ( T(R_k (x - m_k))^T  diag(h_k)  T(R_k (x - m_k)) )^lambda_k ]

where T is the asymmetric/oscillatory transformation of the paper.  A self-check at the
start verifies that f(optimum position) equals the stored optimum value.

References
----------
D. Yazdani, M. N. Omidvar, D. Yazdani, K. Deb, A. H. Gandomi.  GNBG: A Generalized and
Configurable Benchmark Generator for Continuous Numerical Optimization.  arXiv:2312.07083.
A. H. Gandomi, D. Yazdani, M. N. Omidvar, K. Deb.  GNBG-Generated Test Suite for
Box-Constrained Numerical Global Optimization.  arXiv:2312.07034.

Usage (positional arguments, seed first)
-----------------------------------------
    python gnbg_external_example.py SEED INSTANCE GNBG_DIR [ALGORITHM] [POP_SIZE] [N_GEN]

    SEED       random seed
    INSTANCE   1..24
    GNBG_DIR   directory containing f1.mat ... f24.mat
    ALGORITHM  GaussianUMDA | GaussianEDA | StudentTEDA | CMAES   (default StudentTEDA)
    POP_SIZE   default 200
    N_GEN      default 200
"""
import os
import sys

import numpy as np
from scipy.io import loadmat


class GNBGInstance:
    """Read-only wrapper around one GNBG ``.mat`` parameter file."""

    def __init__(self, path):
        g = loadmat(path)["GNBG"]
        num = lambda key: np.array([item[0] for item in g[key].flatten()])[0, 0]
        arr = lambda key: np.array(g[key][0, 0])
        self.max_evals = int(num("MaxEvals"))
        self.threshold = float(num("AcceptanceThreshold"))
        self.dim = int(num("Dimension"))
        self.n_comp = int(num("o"))
        self.lb = float(num("MinCoordinate"))
        self.ub = float(num("MaxCoordinate"))
        self.mpos = arr("Component_MinimumPosition").astype(float)      # (o, d)
        self.sigma = arr("ComponentSigma").astype(float).ravel()        # (o,)
        self.h = arr("Component_H").astype(float)                       # (o, d)
        self.mu = arr("Mu").astype(float)                               # (o, 2)
        self.omega = arr("Omega").astype(float)                         # (o, 4)
        self.lam = arr("lambda").astype(float).ravel()                  # (o,)
        self.rot = arr("RotationMatrix").astype(float)                  # (d, d) or (d, d, o)
        self.opt_value = float(num("OptimumValue"))
        self.opt_pos = arr("OptimumPosition").astype(float).ravel()
        self.n_evals = 0

    def _rotation(self, k):
        return self.rot[:, :, k] if self.rot.ndim == 3 else self.rot

    @staticmethod
    def _transform(z, alpha, beta):
        out = z.copy()
        pos, neg = z > 0, z < 0
        lp = np.log(z[pos])
        out[pos] = np.exp(lp + alpha[0] * (np.sin(beta[0] * lp) + np.sin(beta[1] * lp)))
        ln = np.log(-z[neg])
        out[neg] = -np.exp(ln + alpha[1] * (np.sin(beta[2] * ln) + np.sin(beta[3] * ln)))
        return out

    def __call__(self, X):
        """Objective values (to MINIMISE) of the rows of ``X``."""
        X = np.atleast_2d(np.asarray(X, dtype=float))
        self.n_evals += X.shape[0]
        comp = np.empty((X.shape[0], self.n_comp))
        for k in range(self.n_comp):
            z = (X - self.mpos[k]) @ self._rotation(k).T                  # R (x - m), row-wise
            t = self._transform(z, self.mu[k], self.omega[k])
            comp[:, k] = self.sigma[k] + (np.sum(self.h[k] * t * t, axis=1)) ** self.lam[k]
        return comp.min(axis=1)


def main(argv):
    seed = int(argv[1])
    inst_id = int(argv[2])
    gnbg_dir = argv[3]
    alg = argv[4] if len(argv) > 4 else "StudentTEDA"
    pop_size = int(argv[5]) if len(argv) > 5 else 200
    n_gen = int(argv[6]) if len(argv) > 6 else 200
    if not 1 <= inst_id <= 24:
        raise SystemExit("INSTANCE must be in 1..24")
    path = os.path.join(gnbg_dir, f"f{inst_id}.mat")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} not found: download the upstream GNBG instances first (see the docstring)")

    gnbg = GNBGInstance(path)
    print(f"Seed:             {seed}")
    print(f"Instance:         f{inst_id}  (dim={gnbg.dim}, components={gnbg.n_comp})")
    print(f"Algorithm:        {alg}")
    print(f"Population Size:  {pop_size}")
    print(f"Generations:      {n_gen}")
    print(f"Bounds:           [{gnbg.lb}, {gnbg.ub}]")

    check = float(gnbg(gnbg.opt_pos)[0])
    print(f"Self-check:       f(x*) = {check:.6g}  (stored optimum {gnbg.opt_value:.6g})")
    if abs(check - gnbg.opt_value) > 1e-6 * max(1.0, abs(gnbg.opt_value)):
        raise SystemExit("self-check failed: the evaluator does not reproduce the stored optimum")
    gnbg.n_evals = 0

    from pateda.algorithms import continuous as C
    bounds = (gnbg.lb, gnbg.ub)

    def neg_gnbg(x):                     # pateda maximises
        x = np.asarray(x)
        out = -gnbg(x)
        return float(out[0]) if x.ndim == 1 else out

    if alg == "CMAES":
        eda = C.CMAES(n_vars=gnbg.dim, bounds=bounds, fitness_func=neg_gnbg,
                      pop_size=pop_size, n_gen=n_gen, random_seed=seed)
    else:
        eda = getattr(C, alg)(n_vars=gnbg.dim, bounds=bounds, fitness_func=neg_gnbg,
                              pop_size=pop_size, n_gen=n_gen, random_seed=seed)
    stats, _ = eda.run()
    best = -float(stats.best_fitness_overall)
    print(f"Best f(x):        {best:.6g}")
    print(f"Error to optimum: {best - gnbg.opt_value:.6g}   (acceptance {gnbg.threshold:g})")
    print(f"Evaluations:      {gnbg.n_evals}  (budget in the benchmark: {gnbg.max_evals})")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print(__doc__)
        raise SystemExit(1)
    main(sys.argv)
