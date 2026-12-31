"""Phase 2 lightweight classical models: StudentTEDA, GMRF options, NumPy vine, CGA, RBM-EDA, CMAES."""
import warnings

import numpy as np
import pytest
from scipy.stats import kendalltau, rankdata
from scipy.special import ndtri

from pateda import CGA, CMAES, RBMEDA, StudentTEDA, GMRFEDA, VineEDA, CVineEDA
from pateda.learning.numpy_vine import NumpyVinecop, PairCopula, fit_pair
from pateda.learning.numpy_vine import _theta_from_tau
from pateda.learning.student_t import LearnStudentT
from pateda.sampling.student_t import SampleStudentT


def sphere(x):
    return -float(np.sum(np.asarray(x) ** 2))


def rosenbrock(x):
    x = np.asarray(x)
    return -float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


# ---------------------------------------------------------------- Student-t
def test_student_t_em_recovers_parameters():
    rng = np.random.default_rng(0)
    S = np.array([[1, .5, 0], [.5, 2, 0], [0, 0, 1.]])
    L = np.linalg.cholesky(S)
    x = np.array([1., 2., 3.]) + (rng.standard_normal((20000, 3)) @ L.T) / \
        np.sqrt(rng.chisquare(4, 20000) / 4)[:, None]
    m = LearnStudentT(dof=4.0).learn(0, 3, None, x, None)
    assert np.allclose(m.parameters["mean"], [1, 2, 3], atol=0.05)
    assert np.allclose(m.parameters["scatter"], S, atol=0.08)


def test_student_t_auto_dof_picks_small_dof_for_heavy_tails():
    rng = np.random.default_rng(1)
    heavy = rng.standard_t(2.5, size=(5000, 2))
    light = rng.standard_normal((5000, 2))
    assert LearnStudentT(dof="auto").learn(0, 2, None, heavy, None).parameters["dof"] <= 3.0
    assert LearnStudentT(dof="auto").learn(0, 2, None, light, None).parameters["dof"] >= 10.0


def test_student_t_sampler_respects_bounds_and_seed():
    m = LearnStudentT(dof=3.0).learn(0, 2, None, np.random.default_rng(0).normal(size=(50, 2)), None)
    b = np.array([[-1., -1.], [1., 1.]])
    a = SampleStudentT(300).sample(2, m, b, rng=np.random.default_rng(5))
    c = SampleStudentT(300).sample(2, m, b, rng=np.random.default_rng(5))
    assert np.array_equal(a, c) and a.min() >= -1 and a.max() <= 1


def test_student_t_eda_converges_on_sphere():
    s, _ = StudentTEDA(5, (-5, 5), sphere, pop_size=200, n_gen=100, random_seed=1).run()
    assert s.best_fitness_overall > -1e-4


def test_student_t_rejects_bad_dof():
    with pytest.raises(ValueError):
        LearnStudentT(dof=-1.0)


# ------------------------------------------------------------------ GMRF
def test_gmrf_graphical_lasso_and_ledoit_wolf_run_and_validate():
    s, _ = GMRFEDA(6, (-5, 5), sphere, pop_size=120, n_gen=15, random_seed=1,
                   weights_method='graphical_lasso_cv', cov_estimator='ledoit_wolf').run()
    assert s.best_fitness_overall > -2.0
    from pateda.learning.gmrf_eda import learn_gmrf_eda
    x = np.random.default_rng(0).normal(size=(40, 4))
    with pytest.raises(ValueError):
        learn_gmrf_eda(x, None, {'weights_method': 'nope'})
    with pytest.raises(ValueError):
        learn_gmrf_eda(x, None, {'cov_estimator': 'nope'})


def test_gmrf_graphical_lasso_finds_block_structure():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(300, 1)), rng.normal(size=(300, 1))
    x = np.hstack([a + .3 * rng.normal(size=(300, 2)), b + .3 * rng.normal(size=(300, 2))])
    from pateda.learning.gmrf_eda import learn_gmrf_eda
    m = learn_gmrf_eda(x, None, {'weights_method': 'graphical_lasso_cv'})
    cl = sorted(sorted(c) for c in m['cliques'])
    assert cl == [[0, 1], [2, 3]]


# ---------------------------------------------------------- NumPy vine
@pytest.mark.parametrize("fam,rot,th", [("gaussian", 0, .6), ("gaussian", 0, -.5), ("clayton", 0, 2.),
                                        ("clayton", 180, 3.), ("gumbel", 0, 2.5), ("gumbel", 180, 1.8),
                                        ("frank", 0, 5.), ("frank", 0, -4.)])
def test_pair_copula_h_inverse_and_density(fam, rot, th):
    pc = PairCopula(fam, th, rot)
    u = np.linspace(.03, .97, 9)[None, :]
    v = np.linspace(.05, .95, 9)[:, None]
    U, V = np.broadcast_arrays(u, v)
    assert np.abs(pc.hinv(pc.h(U, V), V) - U).max() < 1e-6
    eps = 1e-6
    dens = (pc.h(U + eps, V) - pc.h(U - eps, V)) / (2 * eps)       # dh/du = c(u, v)
    assert np.abs(np.log(dens) - pc.logpdf(U, V)).max() < 1e-4


@pytest.mark.parametrize("fam,rot,th", [("gaussian", 0, .6), ("clayton", 0, 2.), ("gumbel", 0, 2.5),
                                        ("frank", 0, 5.), ("clayton", 180, 2.), ("frank", 0, -4.)])
def test_pair_fit_recovers_family_and_parameter(fam, rot, th):
    rng = np.random.default_rng(0)
    pc = PairCopula(fam, th, rot)
    v = rng.random(20000)
    u = pc.hinv(rng.random(20000), v)
    tau = kendalltau(u, v)[0]
    assert abs(_theta_from_tau(fam, tau) - th) < 0.1 * max(1.0, abs(th))
    if fam != "gaussian":                       # Gaussian vs Frank are close; others are identifiable
        got = fit_pair(u, v, ("gaussian", "clayton", "gumbel", "frank"))
        assert (got.family, got.rotation) == (fam, rot)


def _gauss_pseudo(d_corr, n, seed):
    rng = np.random.default_rng(seed)
    x = rng.multivariate_normal(np.zeros(len(d_corr)), d_corr, n)
    return np.column_stack([rankdata(x[:, i]) / (n + 1) for i in range(x.shape[1])])


@pytest.mark.parametrize("order", ["natural", "auto"])
def test_numpy_cvine_reproduces_gaussian_dependence(order):
    S = np.array([[1, .7, .3, 0], [.7, 1, .5, .2], [.3, .5, 1, .6], [0, .2, .6, 1]])
    u = _gauss_pseudo(S, 3000, 0)
    v = NumpyVinecop.fit(u, order=order)
    s = v.simulate(20000, rng=np.random.default_rng(1))
    C = np.corrcoef(ndtri(np.clip(s, 1e-6, 1 - 1e-6)).T)
    assert np.abs(C - S).max() < 0.06
    assert np.abs(s.mean(0) - .5).max() < 0.01
    assert sorted(v.order) == [0, 1, 2, 3]


def test_numpy_vine_truncation_reduces_dependence_and_is_seeded():
    S = np.array([[1, .7, .3], [.7, 1, .5], [.3, .5, 1]])
    u = _gauss_pseudo(S, 2000, 0)
    v = NumpyVinecop.fit(u)
    full = v.loglik(u)
    v.truncate(1)
    assert v.loglik(u) < full
    a = v.simulate(50, seeds=[1, 2, 3])
    b = v.simulate(50, seeds=[1, 2, 3])
    assert np.array_equal(a, b)


def test_vine_eda_runs_with_numpy_backend(monkeypatch):
    monkeypatch.setenv("PATEDA_VINE_BACKEND", "numpy")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for cls, kw in ((VineEDA, {}), (CVineEDA, {"copula_family": "frank"})):
            s, c = cls(4, (-5, 5), sphere, pop_size=80, n_gen=10, random_seed=3, **kw).run(cache_models=True)
            assert c.models[0]["backend"] == "numpy"
            assert s.best_fitness_overall > -12.0


def test_numpy_backend_rejects_unsupported_family(monkeypatch):
    monkeypatch.setenv("PATEDA_VINE_BACKEND", "numpy")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="pyvinecopulib"):
            CVineEDA(3, (-1, 1), sphere, pop_size=30, n_gen=2, copula_family="joe").run()


# ------------------------------------------------------------- CGA / RBM
def test_cga_solves_onemax_and_is_deterministic():
    s1, _ = CGA(30, lambda x: float(np.sum(x)), virtual_pop=100, n_gen=20000, random_seed=1).run()
    s2, _ = CGA(30, lambda x: float(np.sum(x)), virtual_pop=100, n_gen=20000, random_seed=1).run()
    assert s1.best_fitness_overall == 30 and s1.best_fitness_overall == s2.best_fitness_overall


def test_cga_probability_vector_converges_and_validates():
    a = CGA(20, lambda x: float(np.sum(x)), virtual_pop=50, n_gen=50000, random_seed=2)
    a.run()
    assert np.all((a.prob_vector == 0) | (a.prob_vector == 1))
    assert a.n_evaluations % 2 == 0
    with pytest.raises(ValueError):
        CGA(5, lambda x: 0.0, virtual_pop=1)


def _deceptive3(x):
    b = np.asarray(x).reshape(-1, 3).sum(1)
    return float(np.sum(np.where(b == 3, 3, np.where(b == 0, 2, np.where(b == 1, 1, 0)))))


def test_rbm_eda_solves_onemax():
    s, _ = RBMEDA(24, lambda x: float(np.sum(x)), pop_size=300, n_gen=40, random_seed=1).run()
    assert s.best_fitness_overall == 24


def test_rbm_eda_improves_on_deceptive3():
    # Single-seed results vary with the platform's BLAS/numpy RNG streams (seed 1 gave 20 locally but 19 on
    # CI / Python 3.10; seeds 1-6 range 18-23), so test the mean over several seeds against random search.
    best = [RBMEDA(24, _deceptive3, pop_size=300, n_gen=30, random_seed=sd).run()[0].best_fitness_overall
            for sd in (1, 2, 3, 4)]
    assert np.mean(best) >= 18                   # random search reaches about 14-16


def test_rbm_rejects_non_binary_and_is_seed_reproducible():
    from pateda.learning.rbm import LearnRBM
    with pytest.raises(ValueError):
        LearnRBM().learn(0, 3, None, np.array([[0, 2, 1]]), None)
    f = lambda x: float(np.sum(x))
    a, _ = RBMEDA(12, f, pop_size=100, n_gen=8, random_seed=4).run()
    b, _ = RBMEDA(12, f, pop_size=100, n_gen=8, random_seed=4).run()
    assert a.best_fitness == b.best_fitness


# ------------------------------------------------------------------ CMAES
def test_cmaes_solves_sphere_and_rosenbrock():
    s, _ = CMAES(5, (-5, 5), sphere, pop_size=20, n_gen=200, random_seed=1).run()
    assert s.best_fitness_overall > -1e-8
    s, _ = CMAES(5, (-5, 5), rosenbrock, pop_size=20, n_gen=400, random_seed=1).run()
    assert s.best_fitness_overall > -1e-4


def test_cmaes_respects_bounds_counts_evaluations_and_seed():
    a = CMAES(4, (-1, 1), sphere, pop_size=10, n_gen=20, random_seed=3)
    sa, _ = a.run()
    sb, _ = CMAES(4, (-1, 1), sphere, pop_size=10, n_gen=20, random_seed=3).run()
    assert a.n_evaluations == 200 and sa.best_fitness == sb.best_fitness


# ---------------------------------------------------------------------------
# GMRF-EDA affinity-propagation similarity sign (regression mode)
# ---------------------------------------------------------------------------
def _block_data(nb, bs, n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, nb * bs))
    for b in range(nb):
        z = rng.normal(size=(n, 1))
        X[:, b * bs:(b + 1) * bs] = z + 0.4 * rng.normal(size=(n, bs))
    return X


@pytest.mark.parametrize("nb,bs", [(3, 4), (4, 5)])
def test_gmrf_regression_clusters_do_not_cross_blocks(nb, bs):
    from pateda.learning.gmrf_eda import learn_gmrf_eda
    X = _block_data(nb, bs)
    m = learn_gmrf_eda(X, None, {"weights_method": "regression"})
    for c in m["cliques"]:
        assert len({v // bs for v in c}) == 1, f"clique {c} mixes blocks"


def test_gmrf_legacy_inverted_similarity_still_available():
    from pateda.learning.gmrf_eda import learn_gmrf_eda
    X = _block_data(3, 4)
    m = learn_gmrf_eda(X, None, {"weights_method": "regression", "strong_is_similar": False})
    assert any(len({v // 4 for v in c}) > 1 for c in m["cliques"])


def test_new_learners_reject_nonfinite_or_tiny_samples():
    from pateda.learning.student_t import fit_student_t
    from pateda.learning.vine_copula import _learn_numpy
    bad = np.random.default_rng(0).normal(size=(30, 3))
    bad[3, 1] = np.nan
    with pytest.raises(ValueError):
        fit_student_t(bad, 5.0)
    with pytest.raises(ValueError):
        fit_student_t(bad[:1] * 0, 5.0)
    with pytest.raises(ValueError):
        _learn_numpy(bad, {}, "cvine")
    with pytest.raises(ValueError):
        _learn_numpy(bad[:1] * 0, {}, "cvine")


def test_vine_eda_warns_without_nameerror_when_pyvinecopulib_missing(monkeypatch):
    import sys
    import pateda.algorithms.continuous as cont
    import pateda.learning.vine_copula as vc
    monkeypatch.setitem(sys.modules, "pyvinecopulib", None)
    monkeypatch.setattr(vc, "PYVINECOPULIB_AVAILABLE", False)
    with pytest.warns(UserWarning, match="pure-NumPy"):
        alg = cont.VineEDA(n_vars=3, bounds=(-1.0, 1.0), fitness_func=lambda x: -float(np.sum(x ** 2)),
                           pop_size=20, n_gen=2, random_seed=0)
    st, _ = alg.run()
    assert np.isfinite(st.best_fitness_overall)


def test_numpy_vine_strong_correlation_and_dvine_fixed_family(monkeypatch):
    from pateda.learning.numpy_vine import fit_pair
    from pateda.learning.vine_copula import learn_vine_copula_dvine
    monkeypatch.setenv("PATEDA_VINE_BACKEND", "numpy")
    rng = np.random.default_rng(0)
    z = rng.normal(size=300)
    x = np.column_stack([z, 0.99 * z + np.sqrt(1 - 0.99 ** 2) * rng.normal(size=300)])
    u = (np.argsort(np.argsort(x, axis=0), axis=0) + 0.5) / len(x)
    pc = fit_pair(u[:, 0], u[:, 1], families=("frank", "clayton", "gaussian"))
    assert np.all(np.isfinite(pc.logpdf(u[:, 0], u[:, 1])))
    assert np.all(np.isfinite(pc.hinv(u[:, 0], u[:, 1])))
    # Independent variables with indep_alpha select "indep"
    u_ind = rng.uniform(0.01, 0.99, size=(300, 2))
    pc_ind = fit_pair(u_ind[:, 0], u_ind[:, 1], families=("gaussian", "frank"), indep_alpha=0.05)
    assert pc_ind.family == "indep"
    # D-vine with select_families=False honors copula_family=0 (gaussian)
    pop = rng.normal(size=(80, 4))
    bounds = np.array([[-4.0] * 4, [4.0] * 4])
    with pytest.warns(UserWarning, match="D-vine"):
        res = learn_vine_copula_dvine(pop, bounds, {"select_families": False, "copula_family": 0})
    fams = {pc.family for tr in res["vine_model"].pairs for pc in tr.values()}
    assert fams == {"gaussian"}


def test_lightweight_model_validation_edge_cases_and_eval_reset():
    from pateda.learning.student_t import LearnStudentT
    from pateda.learning.rbm import LearnRBM
    from pateda.algorithms.continuous import CMAES
    from pateda.algorithms.discrete import CGA
    from pateda.learning.gmrf_eda import learn_gmrf_eda

    with pytest.raises(ValueError):
        LearnStudentT(dof=np.inf)
    with pytest.raises(ValueError):
        LearnRBM(k=0)
    with pytest.raises(ValueError):
        CMAES(n_vars=3, bounds=(-1.0, 1.0), fitness_func=lambda x: 0.0, pop_size=1)

    # Equal bounds in CMAES remain finite and reset n_evaluations across runs
    cma = CMAES(n_vars=3, bounds=(1.0, 1.0), fitness_func=lambda x: -float(np.sum((x - 1.0) ** 2)),
                pop_size=6, n_gen=3, random_seed=0)
    st1, _ = cma.run()
    evals1 = cma.n_evaluations
    st2, _ = cma.run()
    assert np.isfinite(st1.best_fitness_overall) and np.isfinite(st2.best_fitness_overall)
    assert cma.n_evaluations == evals1

    # CGA resets n_evaluations and does not drift on constant (tied) fitness
    cga = CGA(n_vars=6, fitness_func=lambda x: 1.0, n_gen=10, virtual_pop=5, random_seed=0)
    cga.run()
    assert cga.n_evaluations == 20 and np.allclose(cga.prob_vector, 0.5)
    cga.run()
    assert cga.n_evaluations == 20

    # GMRF graphical_lasso_cv handles constant column without crashing
    pop = np.random.default_rng(0).normal(size=(40, 4))
    pop[:, 2] = 5.0
    m = learn_gmrf_eda(pop, np.zeros(40), {"weights_method": "graphical_lasso_cv"})
    assert "cliques" in m and len(m["cliques"]) >= 1
