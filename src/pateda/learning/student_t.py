"""
Multivariate Student-t model learning for continuous EDAs (StudentTEDA).

The multivariate Student-t distribution t_nu(mu, S) has heavier tails than a
Gaussian and is the scale-mixture N(mu, S / g) with g ~ Gamma(nu/2, nu/2).
Heavy tails give the EDA a higher chance of escaping a prematurely collapsed
Gaussian search distribution on multimodal landscapes.

Parameters (mu, S) are fitted by the EM algorithm for a fixed number of degrees
of freedom nu; nu can optionally be selected from a grid by maximum likelihood.

References:
- Liu, C., & Rubin, D. B. (1995). ML estimation of the t distribution using EM
  and its extensions, ECM and ECME. Statistica Sinica, 5, 19-39.
- Lange, K. L., Little, R. J. A., & Taylor, J. M. G. (1989). Robust statistical
  modeling using the t distribution. JASA, 84(408), 881-896.
- MATEDA-2.0 continuous model library (Student-t EDA).
"""

from typing import Any, Optional, Sequence, Union

import numpy as np
from scipy.special import gammaln

from pateda.core.components import LearningMethod
from pateda.core.models import GaussianModel
from pateda.learning.utils.weights import normalize_probabilities

_DOF_GRID = (2.5, 3.0, 5.0, 10.0, 30.0)


def _safe_cholesky(S: np.ndarray, reg: float = 1e-8) -> np.ndarray:
    """Cholesky factor of symmetric matrix S, adding scale-aware jitter if needed."""
    d = S.shape[0]
    S = 0.5 * (S + S.T)
    scale = max(1.0, float(np.trace(S)) / max(1, d))
    jitter = max(reg, 1e-12 * scale)
    for _ in range(10):
        try:
            return np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            S = S + jitter * np.eye(d)
            jitter *= 10.0
    eigvals, eigvecs = np.linalg.eigh(S)
    eigvals = np.maximum(eigvals, max(reg, 1e-12 * scale))
    return np.linalg.cholesky((eigvecs * eigvals) @ eigvecs.T)


def _t_logpdf_sum(x, mu, S, nu, p):
    """Weighted total log-likelihood of the multivariate t."""
    d = x.shape[1]
    L = _safe_cholesky(S)
    z = np.linalg.solve(L, (x - mu).T)
    m = np.sum(z * z, axis=0)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    ll = (gammaln((nu + d) / 2.0) - gammaln(nu / 2.0) - 0.5 * d * np.log(nu * np.pi)
          - 0.5 * logdet - 0.5 * (nu + d) * np.log1p(m / nu))
    return float(np.sum(p * ll) * len(p))


def fit_student_t(x: np.ndarray, nu: float, p: Optional[np.ndarray] = None,
                  n_iter: int = 50, tol: float = 1e-6, reg: float = 1e-8):
    """EM estimate of (mu, S) of a multivariate t with fixed ``nu``.

    ``p`` are optional normalised sample weights (sum to one).
    Returns ``(mu, S)``.
    """
    nu = float(nu)
    if not np.isfinite(nu) or nu <= 0.0:
        raise ValueError(f"nu must be finite and > 0, got {nu}")
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("fit_student_t needs a 2-D sample with at least 2 rows")
    if not np.all(np.isfinite(x)):
        raise ValueError("fit_student_t: sample contains NaN or infinite values")
    n, d = x.shape
    p = np.full(n, 1.0 / n) if p is None else p
    mu = np.average(x, axis=0, weights=p)
    xc = x - mu
    S = (xc * p[:, None]).T @ xc
    base_reg = max(reg, 1e-12 * max(1.0, float(np.trace(S)) / max(1, d)))
    S = S + base_reg * np.eye(d)
    for _ in range(n_iter):
        L = _safe_cholesky(S, reg=base_reg)
        z = np.linalg.solve(L, (x - mu).T)
        m = np.sum(z * z, axis=0)
        w = (nu + d) / (nu + m)                 # E-step weights
        pw = p * w
        mu_new = (pw[:, None] * x).sum(0) / pw.sum()
        xc = x - mu_new
        S_new = (xc * pw[:, None]).T @ xc + base_reg * np.eye(d)
        done = np.max(np.abs(mu_new - mu)) < tol and np.max(np.abs(S_new - S)) < tol
        mu, S = mu_new, S_new
        if done:
            break
    return mu, S


class LearnStudentT(LearningMethod):
    """Learn a multivariate Student-t model from the selected population.

    Parameters
    ----------
    dof : float or "auto"
        Degrees of freedom nu (> 2 for a finite covariance). ``"auto"`` chooses
        nu from ``dof_grid`` by maximum likelihood each generation.
    dof_grid : sequence of float
        Candidate values when ``dof="auto"``.
    n_iter : int
        EM iterations.
    regularization : float
        Diagonal added to the scatter matrix for positive definiteness.
    """

    def __init__(self, dof: Union[float, str] = 5.0,
                 dof_grid: Sequence[float] = _DOF_GRID,
                 n_iter: int = 50, regularization: float = 1e-8):
        if dof != "auto":
            dof_val = float(dof)
            if not np.isfinite(dof_val) or dof_val <= 0.0:
                raise ValueError("dof must be finite and positive or 'auto'")
        grid = tuple(float(v) for v in dof_grid)
        if dof == "auto" and (not grid or any(not np.isfinite(v) or v <= 0.0 for v in grid)):
            raise ValueError("dof_grid must be a non-empty sequence of finite positive numbers")
        self.dof = dof
        self.dof_grid = grid
        self.n_iter = n_iter
        self.regularization = regularization

    def learn(self, generation: int, n_vars: int, cardinality: np.ndarray,
              population: np.ndarray, fitness: np.ndarray, **params: Any) -> GaussianModel:
        x = np.asarray(population, dtype=float)
        p = normalize_probabilities(params.get("p"), x.shape[0])
        if p is None:
            p = np.full(x.shape[0], 1.0 / x.shape[0])
        if self.dof == "auto":
            best = None
            for nu in self.dof_grid:
                mu, S = fit_student_t(x, nu, p, self.n_iter, reg=self.regularization)
                ll = _t_logpdf_sum(x, mu, S, nu, p)
                if best is None or ll > best[0]:
                    best = (ll, nu, mu, S)
            _, nu, mu, S = best
        else:
            nu = float(self.dof)
            mu, S = fit_student_t(x, nu, p, self.n_iter, reg=self.regularization)
        return GaussianModel(
            structure=None,
            parameters={"mean": mu, "scatter": S, "dof": float(nu), "type": "student_t"},
            metadata={"generation": generation, "model_type": "Student-t"},
        )
