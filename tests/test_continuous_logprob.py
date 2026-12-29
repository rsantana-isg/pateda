"""Continuous model_logprob / MPC (roadmap 4.3.2); match scipy to 1e-12."""
import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from pateda.core.models import GaussianModel, MixtureModel
from pateda.inference import model_logprob
from pateda.inference.model_mpc import compute_model_mpc
from pateda.learning.basic_gaussian import LearnGaussianFull, LearnGaussianUnivariate
from pateda.learning.gmrf_eda import learn_gmrf_eda
from pateda.learning.mixture_gaussian import LearnMixtureGaussian

RNG = np.random.default_rng(0)
POP = RNG.normal(size=(200, 4)) @ np.array([[1, .5, 0, 0], [0, 1, .3, 0], [0, 0, 1, .2], [0, 0, 0, 1.]])
X = RNG.normal(size=(7, 4))
B = np.array([[-3.0] * 4, [3.0] * 4])


def test_gaussian_full_matches_scipy():
    m = LearnGaussianFull().learn(0, 4, B, POP, None)
    ref = multivariate_normal(m.parameters["mean"], m.parameters["cov"]).logpdf(X)
    np.testing.assert_allclose(model_logprob(m, X), ref, rtol=0, atol=1e-12)
    assert isinstance(model_logprob(m, X[0]), float)


def test_gaussian_univariate_matches_scipy():
    m = LearnGaussianUnivariate().learn(0, 4, B, POP, None)
    p = m.parameters
    ref = norm.logpdf(X, p["means"], p["stds"]).sum(1)
    np.testing.assert_allclose(model_logprob(m, X), ref, rtol=0, atol=1e-12)


def test_gmrf_is_sum_over_cliques():
    gm = learn_gmrf_eda(POP, np.zeros(len(POP)), {})
    ref = np.zeros(len(X))
    for c, cm in zip(gm["cliques"], gm["clique_models"]):
        ref += multivariate_normal(np.atleast_1d(cm["mean"]), np.atleast_2d(cm["cov"])).logpdf(X[:, list(c)])
    np.testing.assert_allclose(model_logprob(gm, X), ref, rtol=0, atol=1e-12)


def test_mixture_logsumexp():
    m = LearnMixtureGaussian(n_clusters=2, covariance_type="full").learn(0, 4, B, POP, RNG.normal(size=200))
    comps = m.parameters["components"]
    w = np.array([c["weight"] for c in comps]); w = w / w.sum()
    dens = sum(wk * multivariate_normal(c["mean"], c["cov"]).pdf(X) for wk, c in zip(w, comps))
    np.testing.assert_allclose(model_logprob(m, X), np.log(dens), rtol=0, atol=1e-10)


def test_mpc_modes():
    m = LearnGaussianFull().learn(0, 4, B, POP, None)
    np.testing.assert_allclose(compute_model_mpc(m, None, 4), m.parameters["mean"])
    gm = learn_gmrf_eda(POP, np.zeros(len(POP)), {})
    mode = compute_model_mpc(gm, None, 4)
    assert mode.shape == (4,)
    assert model_logprob(gm, mode) >= model_logprob(gm, X).max()
    mix = LearnMixtureGaussian(n_clusters=2, covariance_type="full").learn(0, 4, B, POP, RNG.normal(size=200))
    cm = compute_model_mpc(mix, None, 4)
    centers = np.array([c["mean"] for c in mix.parameters["components"]])
    assert any(np.allclose(cm, c) for c in centers)
    assert model_logprob(mix, cm) >= model_logprob(mix, centers).max() - 1e-12


def test_vine_density_uses_bounds_jacobian():
    class FakeVine:                       # independence copula: density 1 everywhere
        def pdf(self, u):
            return np.ones(len(u))
    lo, hi = np.full(4, -1.0), np.full(4, 3.0)
    model = {"type": "vine_copula_cvine", "vine_model": FakeVine(), "bounds": np.vstack([lo, hi])}
    Xi = RNG.uniform(-1, 3, (5, 4))
    np.testing.assert_allclose(model_logprob(model, Xi), -4 * np.log(4.0), atol=1e-12)
    # Out-of-bounds points must have zero density (-inf logpdf)
    assert model_logprob(model, hi + 5.0) == -np.inf
    mixed_x = np.vstack([Xi[:2], [hi + 1.0]])
    lp_mixed = model_logprob(model, mixed_x)
    assert np.all(np.isfinite(lp_mixed[:2])) and lp_mixed[2] == -np.inf
    # Collapsed bounds (lo == hi) raise ValueError cleanly
    bad = {"type": "vine_copula_cvine", "vine_model": FakeVine(),
           "bounds": np.vstack([lo, np.array([-1.0, 3.0, 3.0, 3.0])])}
    with pytest.raises(ValueError):
        model_logprob(bad, Xi)
    with pytest.raises(NotImplementedError):
        compute_model_mpc(model, None, 4)


def test_model_score_info_and_functional_mixture_dicts():
    from pateda.inference import model_score_info
    from pateda.learning.mixture_gaussian import (
        learn_mixture_gaussian_univariate,
        learn_mixture_gaussian_full,
        learn_mixture_gaussian_em,
    )

    fit = RNG.normal(size=len(POP))
    m_full = LearnGaussianFull().learn(0, 4, B, POP, None)
    assert model_score_info(m_full) == {"kind": "exact", "normalized": True}

    d_univ = learn_mixture_gaussian_univariate(POP, fit, {"n_clusters": 2})
    d_full = learn_mixture_gaussian_full(POP, fit, {"n_clusters": 2})
    d_em = learn_mixture_gaussian_em(POP, fit, {"n_components": 2})

    for dm in (d_univ, d_full, d_em):
        assert model_score_info(dm) == {"kind": "exact", "normalized": True}
        lp = model_logprob(dm, X)
        assert lp.shape == (len(X),) and np.all(np.isfinite(lp))
        mpc = compute_model_mpc(dm, None, 4)
        assert mpc.shape == (4,)

    # EM dict must match sklearn GaussianMixture.score_samples exactly
    np.testing.assert_allclose(model_logprob(d_em, X), d_em["gm_model"].score_samples(X), atol=1e-12)


def test_degenerate_gaussian_handled_without_nan():
    g_zero = GaussianModel(structure=None,
                           parameters={"means": np.zeros(2), "stds": np.array([0.0, 1.0])},
                           metadata={})
    lp = model_logprob(g_zero, np.array([[0.0, 0.0], [1.0, 0.0]]))
    assert not np.any(np.isnan(lp))
    assert lp[0] == np.inf and lp[1] == -np.inf

    g_sing = GaussianModel(structure=None,
                           parameters={"mean": np.zeros(2), "cov": np.ones((2, 2))},
                           metadata={})
    lp_s = model_logprob(g_sing, np.zeros((2, 2)))
    assert lp_s.shape == (2,) and np.all(np.isfinite(lp_s))


def test_real_pyvinecopulib_density_and_oob():
    pytest.importorskip("pyvinecopulib")
    from pateda.learning.vine_copula import (
        learn_vine_copula_cvine,
        learn_vine_copula_dvine,
        learn_vine_copula_auto,
    )

    rng = np.random.default_rng(42)
    cov = np.array([[1.0, 0.7, 0.4], [0.7, 1.0, 0.6], [0.4, 0.6, 1.0]])
    pop = rng.multivariate_normal([1.0, -2.0, 3.0], cov, size=300)
    fit = -np.sum(pop ** 2, axis=1)

    for fn in (learn_vine_copula_cvine, learn_vine_copula_dvine, learn_vine_copula_auto):
        model = fn(pop, fit, {})
        b = model["bounds"]
        vol = float(np.prod(b[1] - b[0]))
        u_mc = rng.uniform(b[0], b[1], size=(15000, 3))
        lp = model_logprob(model, u_mc)
        assert np.all(np.isfinite(lp))
        # Monte Carlo integral of exp(logpdf) over the bounding box must be ~1
        est_integral = vol * float(np.mean(np.exp(lp)))
        assert 0.85 < est_integral < 1.15
        # Single-point call returns Python float
        assert isinstance(model_logprob(model, u_mc[0]), float)
        # Out-of-bounds must be -inf (never clipped onto copula corner singularity)
        assert model_logprob(model, b[1] + 5.0) == -np.inf
        assert model_logprob(model, b[0] - 5.0) == -np.inf
