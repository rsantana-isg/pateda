"""Log-density and component-mode "most probable configuration" of continuous models.

Supported (all return the **exact** ``log pdf`` of the distribution the matching
sampler draws from, ignoring bound clipping):

=====================================  ================================================
model                                  density
=====================================  ================================================
``GaussianModel`` univariate           ``prod_i N(x_i; mean_i, std_i^2)``
``GaussianModel`` full                 ``N(x; mean, cov)``
GMRF-EDA dict (``type='gmrf_eda'``)    product over the (disjoint) cliques of
                                       ``N(x_C; mean_C, cov_C)`` -- what
                                       ``sample_gmrf_eda`` samples
vine-copula dict (``vine_copula_*``)   ``c(u) / prod_i (hi_i - lo_i)`` with
                                       ``u_i = (x_i - lo_i) / (hi_i - lo_i)``
``MixtureModel`` of Gaussians          ``log sum_k w_k N_k(x)``
=====================================  ================================================

Vine densities need ``pyvinecopulib`` (the model carries a fitted ``Vinecop``).

``continuous_mpc`` returns the mode of Gaussian / GMRF models (the mean) and, for
mixtures, the **component mode**: the component mean with the highest mixture density
(the global mode of a Gaussian mixture has no closed form).  Vine models have no MPC.
"""
from typing import Any, Optional

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from pateda.core.models import GaussianModel, MixtureModel, Model

_LOG_2PI = np.log(2.0 * np.pi)


def _kind(model: Any) -> Optional[str]:
    """Continuous-model kind or ``None`` if ``model`` is not a continuous model."""
    if isinstance(model, GaussianModel):
        return "gaussian"
    if isinstance(model, MixtureModel):
        comps = model.parameters.get("components") if isinstance(model.parameters, dict) else None
        if comps and isinstance(comps[0], dict) and ("cov" in comps[0] or "stds" in comps[0]):
            return "mixture_gaussian"
        return None
    if isinstance(model, dict):
        t = str(model.get("type", ""))
        if t == "gmrf_eda":
            return "gmrf"
        if t.startswith("vine_copula"):
            return "vine"
        if t == "mixture_gaussian_em" and "gm_model" in model:
            return "mixture_gaussian_em"
        if t.startswith("mixture_gaussian") and "components" in model:
            return "mixture_gaussian_dict"
        if t.startswith("gaussian"):
            return "gaussian_dict"
    return None


def is_continuous_model(model: Any) -> bool:
    """True if :func:`continuous_logprob` handles ``model``."""
    return _kind(model) is not None


def _gauss_params(par: dict):
    """``(mean, cov_or_None, stds_or_None)`` of a Gaussian parameter dict."""
    if "cov" in par and "mean" in par:
        return np.asarray(par["mean"], float), np.asarray(par["cov"], float), None
    if "means" not in par or "stds" not in par:
        raise NotImplementedError(
            "Gaussian model without ('mean', 'cov') or ('means', 'stds') parameters "
            f"(found {sorted(par)}): no log-density available")
    return np.asarray(par["means"], float), None, np.asarray(par["stds"], float)


def _logpdf_gauss(X: np.ndarray, par: dict) -> np.ndarray:
    mean, cov, stds = _gauss_params(par)
    if cov is not None:
        return np.atleast_1d(multivariate_normal(mean, cov, allow_singular=True).logpdf(X))
    if np.any(stds <= 0):
        zero = stds <= 0
        pos = ~zero
        out = np.zeros(X.shape[0], dtype=float)
        if np.any(pos):
            z = (X[:, pos] - mean[pos]) / stds[pos]
            out += (-0.5 * np.sum(z * z, axis=1)
                    - np.sum(np.log(stds[pos]))
                    - 0.5 * int(np.sum(pos)) * _LOG_2PI)
        off_support = np.any(X[:, zero] != mean[zero], axis=1)
        out = np.where(off_support, -np.inf, np.inf)
        return out
    z = (X - mean) / stds
    return -0.5 * np.sum(z * z, axis=1) - np.sum(np.log(stds)) - 0.5 * X.shape[1] * _LOG_2PI


def _logpdf_gmrf(X: np.ndarray, model: dict) -> np.ndarray:
    out = np.zeros(X.shape[0])
    for clique, cm in zip(model["cliques"], model["clique_models"]):
        idx = list(np.atleast_1d(clique))
        mean, cov = np.atleast_1d(cm["mean"]), np.atleast_2d(cm["cov"])
        out += np.atleast_1d(multivariate_normal(mean, cov, allow_singular=True).logpdf(X[:, idx]))
    return out


def _logpdf_vine(X: np.ndarray, model: dict, bounds: Optional[np.ndarray]) -> np.ndarray:
    b = np.asarray(model["bounds"] if bounds is None else bounds, float)
    width = b[1] - b[0]
    if np.any(width <= 0):
        raise ValueError("vine bounds must satisfy upper > lower for every variable")
    out = np.full(X.shape[0], -np.inf, dtype=float)
    in_bounds = np.all((X >= b[0]) & (X <= b[1]), axis=1)
    if np.any(in_bounds):
        u = (X[in_bounds] - b[0]) / width
        c = np.atleast_1d(np.asarray(model["vine_model"].pdf(np.clip(u, 1e-12, 1 - 1e-12)), float))
        out[in_bounds] = np.log(np.maximum(c, 1e-300)) - np.sum(np.log(width))
    return out


def _logpdf_mixture_comps(X: np.ndarray, comps: list) -> np.ndarray:
    w = np.array([c.get("weight", 1.0) for c in comps], float)
    w = w / w.sum()
    L = np.column_stack([_logpdf_gauss(X, c) + np.log(max(wk, 1e-300))
                         for c, wk in zip(comps, w)])
    return logsumexp(L, axis=1)


def continuous_logprob(model: Any, X: np.ndarray, bounds: Optional[np.ndarray] = None):
    """``log pdf`` of each row of ``X`` under a continuous model (see module doc).

    Returns a float for a 1-D ``x`` and an ``(m,)`` array for an ``(m, n)`` matrix.
    ``bounds`` (``(2, n)``) overrides the bounds stored in a vine model.
    """
    kind = _kind(model)
    if kind is None:
        raise NotImplementedError(f"No continuous log-density for {type(model).__name__}")
    X = np.asarray(X, dtype=float)
    single = X.ndim == 1
    X = np.atleast_2d(X)
    if kind == "gaussian":
        lp = _logpdf_gauss(X, model.parameters)
    elif kind == "gaussian_dict":
        lp = _logpdf_gauss(X, model)
    elif kind == "gmrf":
        lp = _logpdf_gmrf(X, model)
    elif kind == "vine":
        lp = _logpdf_vine(X, model, bounds)
    elif kind == "mixture_gaussian":
        lp = _logpdf_mixture_comps(X, model.parameters["components"])
    elif kind == "mixture_gaussian_dict":
        lp = _logpdf_mixture_comps(X, model["components"])
    else:  # mixture_gaussian_em
        lp = np.atleast_1d(np.asarray(model["gm_model"].score_samples(X), float))
    return float(lp[0]) if single else lp


def continuous_mpc(model: Any) -> np.ndarray:
    """Mode (Gaussian, GMRF) or component mode (Gaussian mixture) of a continuous model."""
    kind = _kind(model)
    if kind == "gaussian":
        par = model.parameters
        return _gauss_params(par)[0].copy()
    if kind == "gaussian_dict":
        return _gauss_params(model)[0].copy()
    if kind == "gmrf":
        n = sum(len(np.atleast_1d(c)) for c in model["cliques"])
        out = np.zeros(n)
        for clique, cm in zip(model["cliques"], model["clique_models"]):
            out[list(np.atleast_1d(clique))] = np.atleast_1d(cm["mean"])
        return out
    if kind in ("mixture_gaussian", "mixture_gaussian_dict"):
        comps = model.parameters["components"] if kind == "mixture_gaussian" else model["components"]
        centers = np.array([_gauss_params(c)[0] for c in comps])
        return centers[int(np.argmax(continuous_logprob(model, centers)))].copy()
    if kind == "mixture_gaussian_em":
        centers = np.asarray(model["gm_model"].means_, float)
        return centers[int(np.argmax(continuous_logprob(model, centers)))].copy()
    if kind == "vine":
        raise NotImplementedError("vine-copula models have no closed-form mode")
    raise NotImplementedError(f"No continuous MPC for {type(model).__name__}")
