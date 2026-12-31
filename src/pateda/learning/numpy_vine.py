"""
Pure-NumPy C-vine copula (fallback when ``pyvinecopulib`` is not installed).

Supports the bivariate families Gaussian, Clayton (rotation 0 / 180 degrees),
Gumbel (rotation 0 / 180 degrees), Frank and independence.  Families with
negative dependence are limited to Gaussian and Frank.  Parameters are
estimated by inversion of Kendall's tau; the family of each pair can be
selected by log-likelihood.  The vine structure is always a **C-vine**, either
in the natural variable order or with the roots chosen greedily by the sum of
absolute Kendall's tau (Czado, Schepsmeier & Min, 2012).  General R-vines and
the wider family set (Joe, BB*, TLL) need ``pyvinecopulib``.

The interface mimics the subset of ``pyvinecopulib.Vinecop`` used by pateda:
``simulate``, ``inverse_rosenblatt``, ``order``, ``truncate``.

References:
- Aas, K., Czado, C., Frigessi, A., & Bakken, H. (2009). Pair-copula
  constructions of multiple dependence. Insurance: Mathematics and Economics,
  44(2), 182-198.
- Czado, C., Schepsmeier, U., & Min, A. (2012). Maximum likelihood estimation
  of mixed C-vines with application to exchange rates. Statistical Modelling,
  12(3), 229-255.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri
from scipy.stats import kendalltau

_EPS = 1e-10
FAMILIES = ("gaussian", "clayton", "gumbel", "frank", "indep")


def _clip(u):
    return np.clip(u, _EPS, 1.0 - _EPS)


# ---------------------------------------------------------------------------
# Base (unrotated) pair copulas: h(u|v) = dC(u,v)/dv, its inverse in u, log-pdf
# ---------------------------------------------------------------------------

def _h_gauss(u, v, r):
    return ndtr((ndtri(u) - r * ndtri(v)) / np.sqrt(1 - r * r))


def _hinv_gauss(w, v, r):
    return ndtr(ndtri(w) * np.sqrt(1 - r * r) + r * ndtri(v))


def _lp_gauss(u, v, r):
    a, b = ndtri(u), ndtri(v)
    return -0.5 * np.log(1 - r * r) - (r * r * (a * a + b * b) - 2 * r * a * b) / (2 * (1 - r * r))


def _h_clayton(u, v, th):
    # log-space to avoid overflow when v is tiny and th is large
    lu, lv = np.log(u), np.log(v)
    a = -th * lu
    b = -th * lv
    mx = np.maximum(np.maximum(a, b), 0.0)
    log_s = mx + np.log(np.maximum(np.exp(a - mx) + np.exp(b - mx) - np.exp(-mx), 1e-300))
    return np.clip(np.exp(-(th + 1.0) * lv - (1.0 + 1.0 / th) * log_s), _EPS, 1.0 - _EPS)


def _hinv_clayton(w, v, th):
    lw, lv = np.log(w), np.log(v)
    # 1 + v^(-th) * (w^(-th/(th+1)) - 1) = (1 - v^(-th)) + v^(-th) * w^(-th/(th+1))
    a = -th * lv - (th / (th + 1.0)) * lw
    b = -th * lv
    # compute log(exp(a) - exp(b) + 1) stably; since w <= 1, a >= b always
    mx = np.maximum(a, 0.0)
    inner = np.exp(a - mx) - np.exp(b - mx) + np.exp(-mx)
    log_arg = mx + np.log(np.maximum(inner, 1e-300))
    return np.clip(np.exp(-log_arg / th), _EPS, 1.0 - _EPS)


def _lp_clayton(u, v, th):
    lu, lv = np.log(u), np.log(v)
    a = -th * lu
    b = -th * lv
    mx = np.maximum(np.maximum(a, b), 0.0)
    log_s = mx + np.log(np.maximum(np.exp(a - mx) + np.exp(b - mx) - np.exp(-mx), 1e-300))
    return np.log1p(th) - (1.0 + th) * (lu + lv) - (2.0 + 1.0 / th) * log_s


def _gumbel_parts(u, v, th):
    s, t = -np.log(u), -np.log(v)
    A = s ** th + t ** th
    return s, t, A


def _h_gumbel(u, v, th):
    s, t, A = _gumbel_parts(u, v, th)
    return np.exp(-A ** (1 / th)) * t ** (th - 1) / v * A ** (1 / th - 1)


def _hinv_gumbel(w, v, th):
    lo, hi = np.full_like(w, _EPS), np.full_like(w, 1 - _EPS)
    for _ in range(60):                       # h is increasing in u: bisection
        mid = 0.5 * (lo + hi)
        up = _h_gumbel(mid, v, th) < w
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    return 0.5 * (lo + hi)


def _lp_gumbel(u, v, th):
    s, t, A = _gumbel_parts(u, v, th)
    return (-A ** (1 / th) - np.log(u * v) + (th - 1) * np.log(s * t)
            + (2 / th - 2) * np.log(A) + np.log1p((th - 1) * A ** (-1 / th)))


def _h_frank(u, v, th):
    th = float(np.clip(th, -30.0, 30.0))
    q = np.exp(-th * v)
    a = np.expm1(-th * u)
    den = np.expm1(-th) + a * (q - 1.0)
    den = np.where(np.abs(den) < 1e-300, np.copysign(1e-300, den), den)
    return np.clip(q * a / den, _EPS, 1.0 - _EPS)


def _hinv_frank(w, v, th):
    th = float(np.clip(th, -30.0, 30.0))
    q = np.exp(-th * v)
    den = q - w * (q - 1.0)
    den = np.where(np.abs(den) < 1e-300, np.copysign(1e-300, den), den)
    a = w * np.expm1(-th) / den
    return np.clip(-np.log1p(np.maximum(a, -1.0 + 1e-15)) / th, _EPS, 1.0 - _EPS)


def _lp_frank(u, v, th):
    th = float(np.clip(th, -30.0, 30.0))
    e = np.expm1(-th)
    num = np.abs(-th * e * np.exp(-th * (u + v)))
    den = (e + np.expm1(-th * u) * np.expm1(-th * v)) ** 2
    return np.log(np.maximum(num, 1e-300)) - np.log(np.maximum(den, 1e-300))


_BASE = {
    "gaussian": (_h_gauss, _hinv_gauss, _lp_gauss),
    "clayton": (_h_clayton, _hinv_clayton, _lp_clayton),
    "gumbel": (_h_gumbel, _hinv_gumbel, _lp_gumbel),
    "frank": (_h_frank, _hinv_frank, _lp_frank),
}


class PairCopula:
    """A bivariate copula (family, rotation in {0, 180}, parameter)."""

    def __init__(self, family: str, theta: float = 0.0, rotation: int = 0):
        if family not in FAMILIES:
            raise ValueError(f"family must be one of {FAMILIES}")
        self.family, self.theta, self.rotation = family, float(theta), int(rotation)

    def h(self, u, v):
        """P(U <= u | V = v)."""
        if self.family == "indep":
            return u
        f = _BASE[self.family][0]
        if self.rotation == 180:
            return 1.0 - f(_clip(1 - u), _clip(1 - v), self.theta)
        return f(_clip(u), _clip(v), self.theta)

    def hinv(self, w, v):
        """Inverse of ``h`` in its first argument."""
        if self.family == "indep":
            return w
        f = _BASE[self.family][1]
        if self.rotation == 180:
            return 1.0 - f(_clip(1 - w), _clip(1 - v), self.theta)
        return f(_clip(w), _clip(v), self.theta)

    def logpdf(self, u, v):
        if self.family == "indep":
            return np.zeros_like(u)
        f = _BASE[self.family][2]
        if self.rotation == 180:
            return f(_clip(1 - u), _clip(1 - v), self.theta)
        return f(_clip(u), _clip(v), self.theta)

    def __repr__(self):
        return f"PairCopula({self.family}, theta={self.theta:.3f}, rot={self.rotation})"


# ---------------------------------------------------------------------------
# Parameter estimation by Kendall's tau inversion
# ---------------------------------------------------------------------------

_FRANK_GRID = None


def _frank_tau_grid():
    global _FRANK_GRID
    if _FRANK_GRID is None:
        th = np.concatenate([np.linspace(-30, -1e-3, 400), np.linspace(1e-3, 30, 400)])

        def tau(t):
            d1 = quad(lambda x: x / np.expm1(x) if abs(x) > 1e-12 else 1.0, 0, t)[0] / t
            return 1 - 4 / t * (1 - d1)
        _FRANK_GRID = (th, np.array([tau(t) for t in th]))
    return _FRANK_GRID


def _theta_from_tau(family: str, tau: float) -> float:
    tau = float(np.clip(tau, -0.95, 0.95))
    if family == "gaussian":
        return float(np.clip(np.sin(np.pi * tau / 2), -0.995, 0.995))
    if family == "clayton":
        return float(np.clip(2 * tau / (1 - tau), 1e-3, 30.0))
    if family == "gumbel":
        return float(np.clip(1 / (1 - tau), 1.0 + 1e-3, 30.0))
    if family == "frank":
        th, ta = _frank_tau_grid()
        return float(np.interp(tau, ta, th))
    return 0.0


def fit_pair(a: np.ndarray, b: np.ndarray, families: Sequence[str],
             indep_alpha: Optional[float] = 0.05) -> PairCopula:
    """Fit a pair copula to pseudo-observations ``a`` (first arg) and ``b`` (conditioning).

    Among ``families`` the one of maximum log-likelihood is returned (``"indep"``
    when Kendall's tau is not significant at ``indep_alpha``).
    """
    tau, pval = kendalltau(a, b)
    tau = 0.0 if not np.isfinite(tau) else float(tau)
    allow_indep = ("indep" in families) or (indep_alpha is not None and len(families) > 1)
    if allow_indep and (
            ("indep" in families and len(families) == 1)
            or (indep_alpha is not None and np.isfinite(pval) and pval > indep_alpha)):
        return PairCopula("indep")
    cands: List[PairCopula] = []
    for fam in families:
        if fam == "indep":
            continue
        if fam in ("clayton", "gumbel"):
            if tau <= 0.02:
                continue
            for rot in (0, 180):
                cands.append(PairCopula(fam, _theta_from_tau(fam, tau), rot))
        else:
            cands.append(PairCopula(fam, _theta_from_tau(fam, tau), 0))
    if not cands:
        cands = [PairCopula("gaussian", _theta_from_tau("gaussian", tau))]
    if len(cands) == 1:
        return cands[0]
    ll = []
    for c in cands:
        val = float(np.sum(c.logpdf(a, b)))
        ll.append(val if np.isfinite(val) else -np.inf)
    return cands[int(np.argmax(ll))]


# ---------------------------------------------------------------------------
# C-vine
# ---------------------------------------------------------------------------

class NumpyVinecop:
    """A fitted C-vine copula on d variables (pure NumPy)."""

    def __init__(self, order: List[int], pairs: List[Dict[int, PairCopula]]):
        self.order = list(order)       # order[k] = original index of the k-th root
        self.pairs = pairs             # pairs[k][var] couples original variable var with root k
        self.dim = len(order)
        self.trunc_level: Optional[int] = None

    @property
    def n_vars(self) -> int:
        return self.dim

    def truncate(self, level: int) -> None:
        """Use independence copulas in trees deeper than ``level``."""
        self.trunc_level = int(level)

    def _pair(self, k: int, j: int) -> Optional[PairCopula]:
        if self.trunc_level is not None and k >= self.trunc_level:
            return None
        return self.pairs[k][self.order[j]]

    # -- fitting ----------------------------------------------------------
    @classmethod
    def fit(cls, u: np.ndarray, families: Sequence[str] = ("gaussian", "clayton", "gumbel", "frank"),
            order: str = "natural", truncation_level: Optional[int] = None,
            indep_alpha: Optional[float] = 0.05) -> "NumpyVinecop":
        n, d = u.shape
        cur = {i: _clip(u[:, i]) for i in range(d)}
        remaining = list(range(d))
        roots: List[int] = []
        pairs: List[Dict[int, PairCopula]] = []
        for k in range(d - 1):
            if truncation_level is not None and k >= truncation_level:
                pairs.append({j: PairCopula("indep") for j in remaining[1:]})
                roots.append(remaining.pop(0))
                continue
            if order == "auto" and len(remaining) > 2:
                score = []
                for i in remaining:
                    sc = 0.0
                    for j in remaining:
                        if j != i:
                            t = kendalltau(cur[i], cur[j])[0]
                            sc += abs(t) if np.isfinite(t) else 0.0
                    score.append(sc)
                r = remaining[int(np.argmax(score))]
                remaining.remove(r)
                remaining.insert(0, r)
            root = remaining.pop(0)
            roots.append(root)
            level = {}
            for j in remaining:
                pc = fit_pair(cur[j], cur[root], families, indep_alpha)
                level[j] = pc
                cur[j] = _clip(pc.h(cur[j], cur[root]))
            pairs.append(level)
        roots.append(remaining.pop(0))
        return cls(roots, pairs)

    # -- simulation -------------------------------------------------------
    def inverse_rosenblatt(self, w: np.ndarray) -> np.ndarray:
        """Map independent uniforms ``w`` (n, d) to vine samples (original column order)."""
        w = _clip(np.asarray(w, dtype=float))
        n, d = w.shape
        cond = [[None] * d for _ in range(d)]          # cond[m][i]: var i given roots < m
        x = np.empty((n, d))
        for j in range(d):
            t = w[:, j]
            for k in range(j - 1, -1, -1):
                pc = self._pair(k, j)
                if pc is not None:
                    t = pc.hinv(t, cond[k][k])
            t = _clip(t)
            cond[0][j] = t
            for m in range(j):
                pc = self._pair(m, j)
                cond[m + 1][j] = (_clip(pc.h(cond[m][j], cond[m][m])) if pc is not None
                                  else cond[m][j])
            x[:, self.order[j]] = t
        return x

    def simulate(self, n: int, seeds: Optional[Sequence[int]] = None,
                 rng: Optional[np.random.Generator] = None) -> np.ndarray:
        if rng is None:
            rng = np.random.default_rng(list(seeds) if seeds is not None else None)
        return self.inverse_rosenblatt(rng.random((n, self.dim)))

    def loglik(self, u: np.ndarray) -> float:
        """Log-likelihood of pseudo-observations ``u`` (original column order)."""
        n, d = u.shape
        cur = {j: _clip(u[:, self.order[j]]) for j in range(d)}
        total = 0.0
        for k in range(d - 1):
            for j in range(k + 1, d):
                pc = self._pair(k, j)
                if pc is None:
                    continue
                total += float(np.sum(pc.logpdf(cur[j], cur[k])))
                cur[j] = _clip(pc.h(cur[j], cur[k]))
        return total
