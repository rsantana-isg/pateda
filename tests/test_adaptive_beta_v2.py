"""Adaptive Beta v2 (Phase 1b, §4.4.1)."""
import warnings

import numpy as np
import pytest

from pateda.selection import adaptive_beta as ab
from pateda.selection.adaptive_beta import (
    EffectiveSampleSizeBetaController, DualCoAdaptationBetaController,
    RTREnsembleBetaController, build_adaptive_beta_controller,
    ess_sample_budget, small_sample_weight,
)
from pateda.replacement.niching import RestrictedTournamentReplacement
from pateda.replacement.tri_model import TriModelReplacement
from pateda.sampling.tri_model import TriModelBridge

warnings.filterwarnings("ignore")


def _pop(N, n, seed=0):
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 2, (N, n))
    fit = pop.sum(axis=1).astype(float) + rng.normal(0, 0.5, N)
    order = np.argsort(-fit)
    return pop, fit, pop[order[: N // 2]], fit[order[: N // 2]]


# --------------------------------------------------------------------------- #
# sample-size-driven regime (replaces the N/n <= 15 switches)
# --------------------------------------------------------------------------- #
def test_budget_and_weight_formula():
    assert ess_sample_budget(64, k=8, c=0.25) == pytest.approx(0.25 * 256 * 64 / 8)
    w_small = small_sample_weight(50, 64)
    w_big = small_sample_weight(5000, 64)
    assert 0.9 < w_small <= 1.0 and 0.0 < w_big < 0.05
    ws = [small_sample_weight(m, 64) for m in (10, 50, 200, 800, 3200, 12800)]
    assert all(a > b for a, b in zip(ws, ws[1:]))                 # monotone decreasing


def test_ess_regime_is_continuous_where_legacy_jumps():
    """beta around the old N = 15n switch: legacy jumps, the ESS regime does not."""
    n = 40

    def beta_at(N, regime):
        pop, fit, sp, sf = _pop(N, n, seed=1)
        c = EffectiveSampleSizeBetaController(regime=regime)
        return c.update(0, pop, fit, sp, sf)

    Ns = [int(r * n) for r in (13, 14, 15, 16, 17, 18)]
    smooth = [beta_at(N, "ess") for N in Ns]
    legacy = [beta_at(N, "legacy") for N in Ns]
    jump = lambda xs: max(abs(a - b) / max(a, b) for a, b in zip(xs, xs[1:]))
    assert jump(smooth) < 0.5 * jump(legacy) or jump(smooth) < 0.05
    assert jump(legacy) > 0.02                                      # the old hard switch is visible


def test_legacy_regime_reproduces_old_branches():
    c = build_adaptive_beta_controller("ess", regime="legacy")
    assert c._small_sample(100, 50, 20) == 1.0       # N/n = 5   <= 15
    assert c._small_sample(1000, 500, 20) == 0.0     # N/n = 50  >  15
    with pytest.raises(ValueError):
        build_adaptive_beta_controller("ess", regime="bogus")


def test_dual_and_rtr_ceilings_follow_sample_size():
    """ceiling = w*1.8 + (1-w)*beta_max with w = small_sample_weight (smooth, not a switch)."""
    n = 40
    for n_total, want_small in ((100, True), (20000, False)):
        pop, fit, sp, sf = _pop(n_total, n)
        w = small_sample_weight(len(sf), n)
        ceiling = w * 1.8 + (1 - w) * 2.0
        d = DualCoAdaptationBetaController(beta_max=2.0, beta_init=1.7)
        for g in range(40):
            d.update(g, pop, fit + g, sp, sf)                 # steady progress pushes beta up
        assert d.beta == pytest.approx(ceiling, abs=1e-9) or d.beta <= ceiling + 1e-9
        assert d.beta >= min(ceiling, 1.7) - 1e-9
        assert (ceiling < 1.85) == want_small

    # RTR: same ceiling logic with 1.9 in the small-sample regime
    pop, fit, sp, sf = _pop(100, n)
    r = RTREnsembleBetaController(beta_max=3.0, beta_init=1.8)
    eda = _FakeEDA(_FakeRepl(0.9))                            # high acceptance -> beta grows
    for g in range(40):
        r.update(g, pop, fit, sp, sf, eda=eda)
    w = small_sample_weight(len(sf), n)
    assert r.beta <= w * 1.9 + (1 - w) * 3.0 + 1e-9


# --------------------------------------------------------------------------- #
# true RTR acceptance
# --------------------------------------------------------------------------- #
def _rtr_case(n_hi, n_lo, compiled, seed=0):
    rng = np.random.default_rng(seed)
    N, n = 40, 16
    old = rng.integers(0, 2, (N, n))
    old_f = np.full(N, 5.0)
    new = rng.integers(0, 2, (n_hi + n_lo, n))
    # strictly increasing: a later offspring that lands on a slot already taken by an earlier
    # one must still be strictly fitter, so every "high" offspring is accepted
    new_f = np.concatenate([100.0 + np.arange(n_hi), np.full(n_lo, -100.0)])
    r = RestrictedTournamentReplacement(window_size=6)
    if not compiled:                                       # 2-D fitness forces the Python path
        r.replace(old, old_f.reshape(-1, 1), new, new_f.reshape(-1, 1), rng=rng)
    else:
        r.replace(old, old_f, new, new_f, rng=rng)
    return r


@pytest.mark.parametrize("compiled", [True, False])
def test_acceptance_rate_is_exact(compiled):
    r = _rtr_case(10, 10, compiled)
    assert (r.last_n_accepted, r.last_n_offspring) == (10, 20)
    assert r.last_acceptance_rate == pytest.approx(0.5)
    assert _rtr_case(0, 12, compiled).last_acceptance_rate == 0.0
    assert _rtr_case(12, 0, compiled).last_acceptance_rate == 1.0
    # Equal fitness (ties) must NOT be accepted (strict win >)
    rng = np.random.default_rng(9)
    old = rng.integers(0, 2, (20, 8))
    new = rng.integers(0, 2, (12, 8))
    f_old = np.full(20, 5.0) if compiled else np.full((20, 1), 5.0)
    f_new = np.full(12, 5.0) if compiled else np.full((12, 1), 5.0)
    rt = RestrictedTournamentReplacement(window_size=4)
    rt.replace(old, f_old, new, f_new, rng=rng)
    assert (rt.last_n_accepted, rt.last_n_offspring) == (0, 12)
    assert rt.last_acceptance_rate == 0.0


def test_acceptance_matches_independent_count_python_path():
    """Replay the Python path's RNG and count strictly-fitter wins independently."""
    rng = np.random.default_rng(3)
    N, n, M, w = 30, 12, 25, 5
    old = rng.integers(0, 2, (N, n)); old_f = rng.normal(size=N).reshape(-1, 1)
    new = rng.integers(0, 2, (M, n)); new_f = rng.normal(size=M).reshape(-1, 1)
    r = RestrictedTournamentReplacement(window_size=w)
    pop, fit = r.replace(old, old_f, new, new_f, rng=np.random.default_rng(4))
    # independent replay
    rr = np.random.default_rng(4)
    p, f = old.copy(), old_f.ravel().copy()
    acc = 0
    for i in range(M):
        idx = rr.choice(N, size=w, replace=False)
        d = np.sum(p[idx] != new[i], axis=1)
        j = int(idx[int(np.argmin(d))])
        if new_f[i, 0] > f[j]:
            p[j], f[j] = new[i], new_f[i, 0]
            acc += 1
    assert r.last_n_accepted == acc
    np.testing.assert_array_equal(pop, p)


def test_tri_model_replacement_exposes_inner_rate():
    inner = RestrictedTournamentReplacement(window_size=4)
    wrapper = TriModelReplacement(inner, bridge=TriModelBridge())
    assert wrapper.last_acceptance_rate is None
    rng = np.random.default_rng(0)
    old = rng.integers(0, 2, (20, 10)); new = rng.integers(0, 2, (10, 10))
    wrapper.replace(old, np.zeros(20), new, 1.0 + np.arange(10.0), rng=rng)
    assert wrapper.last_acceptance_rate == pytest.approx(1.0)


class _FakeRepl:
    def __init__(self, rate):
        self.last_acceptance_rate = rate


class _FakeComponents:
    def __init__(self, repl):
        self.replacement = repl


class _FakeEDA:
    def __init__(self, repl):
        self.components = _FakeComponents(repl)


def test_rtr_controller_uses_true_acceptance_and_labels_proxy():
    pop, fit, sp, sf = _pop(200, 20)
    low = RTREnsembleBetaController()
    b0 = low.beta
    low.update(0, pop, fit, sp, sf, eda=_FakeEDA(_FakeRepl(0.0)))
    assert low.beta < b0 and low.acc_source == "rtr" and low.last_acc_rate == 0.0
    high = RTREnsembleBetaController()
    high.update(0, pop, fit, sp, sf, eda=_FakeEDA(_FakeRepl(0.9)))
    assert high.beta > b0 and high.acc_source == "rtr"
    # replacement without a rate: first call has nothing, the second uses the labelled proxy
    prox = RTREnsembleBetaController()
    prox.update(0, pop, fit, sp, sf, eda=_FakeEDA(_FakeRepl(None)))
    assert prox.acc_source is None
    prox.update(1, np.where(pop == 0, 1, 0), fit, sp, sf, eda=_FakeEDA(_FakeRepl(None)))
    assert prox.acc_source == "proxy"


def test_rtr_window_scaling_follows_sample_size():
    class Inner:
        window_size = 40

    class Repl:
        inner = Inner()

    eda = _FakeEDA(Repl())
    pop, fit, sp, sf = _pop(200, 40)                  # selected 100 < budget 320 -> small
    RTREnsembleBetaController(scale_window=True).update(0, pop, fit, sp, sf, eda=eda)
    assert Repl.inner.window_size == max(2, 200 // 40)
    Repl.inner.window_size = 40
    pop, fit, sp, sf = _pop(20000, 40)
    RTREnsembleBetaController(scale_window=True).update(0, pop, fit, sp, sf, eda=eda)
    assert Repl.inner.window_size == 40               # large samples: window untouched


# --------------------------------------------------------------------------- #
# beta_struct / beta_param decoupling in LearnTriModel
# --------------------------------------------------------------------------- #
def _selected(N=200, n=16, seed=0):
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 2, (N, n))
    pop[:, 1] = pop[:, 0] ^ (rng.random(N) < 0.1)
    fit = pop.sum(axis=1) + 3.0 * pop[:, 0] + rng.normal(0, 0.3, N)
    return pop, fit


def test_struct_beta_zero_uses_unweighted_mi_while_parameters_keep_p():
    from pateda.learning.tri_model import LearnTriModel
    from pateda.learning.utils.mutual_information import compute_mutual_information_matrix
    from pateda.selection.weighting import compute_selection_probabilities
    pop, fit = _selected()
    card = np.full(pop.shape[1], 2)
    p = compute_selection_probabilities(fit, mode="boltzmann", beta=3.0)
    m_dec = LearnTriModel(k=3, struct_beta=0.0).learn(0, pop.shape[1], card, pop, fit, p=p)
    m_def = LearnTriModel(k=3).learn(0, pop.shape[1], card, pop, fit, p=p)
    np.testing.assert_allclose(m_dec.mi_matrix, compute_mutual_information_matrix(pop, card, weights=None))
    assert not np.allclose(m_dec.mi_matrix, m_def.mi_matrix)           # structure differs ...
    pa, pb = m_dec.univariate.parameters, m_def.univariate.parameters
    pa = list(pa.values()) if isinstance(pa, dict) else list(pa)
    pb = list(pb.values()) if isinstance(pb, dict) else list(pb)
    for a, b in zip(pa, pb):                                              # ... parameters do not
        np.testing.assert_allclose(np.asarray(a["cpd"] if isinstance(a, dict) else a.cpd if hasattr(a, "cpd") else a),
                                   np.asarray(b["cpd"] if isinstance(b, dict) else b.cpd if hasattr(b, "cpd") else b))


def test_struct_beta_default_is_backward_compatible():
    from pateda.learning.tri_model import LearnTriModel
    pop, fit = _selected(seed=1)
    card = np.full(pop.shape[1], 2)
    a = LearnTriModel(k=3).learn(0, pop.shape[1], card, pop, fit)
    b = LearnTriModel(k=3, struct_beta=None).learn(0, pop.shape[1], card, pop, fit)
    np.testing.assert_allclose(a.mi_matrix, b.mi_matrix)
    assert LearnTriModel(k=3).last_struct_beta is None


def test_ess_struct_controller_logs_its_own_history():
    from pateda.learning.tri_model import LearnTriModel
    pop, fit = _selected(seed=2)
    card = np.full(pop.shape[1], 2)

    class _Stats:
        custom = {}

    class _E:
        statistics = _Stats()
        population = pop
        fitness = fit

    lrn = LearnTriModel(k=3, struct_beta="ess_struct")
    lrn.bind_eda(_E())
    lrn.learn(0, pop.shape[1], card, pop, fit)
    assert lrn.last_struct_beta is not None and lrn.last_struct_beta > 0
    assert "beta_struct_history" in _E.statistics.custom
    assert "beta_history" not in _E.statistics.custom            # does not pollute beta_param's log


def test_ess_struct_keeps_higher_ess_than_selection_beta():
    """The structure controller targets a high ESS band, i.e. a gentler beta than ess."""
    pop, fit, sp, sf = _pop(400, 30, seed=5)
    hs = build_adaptive_beta_controller("ess_struct")
    lo = build_adaptive_beta_controller("ess")
    bs = hs.update(0, pop, fit, sp, sf)
    bl = lo.update(0, pop, fit, sp, sf)
    assert bs <= bl + 1e-9


def test_bad_struct_beta_rejected():
    from pateda.learning.tri_model import LearnTriModel
    with pytest.raises(Exception):
        LearnTriModel(k=3, struct_beta="not_a_controller")
    for bad in (object(), True, False, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            LearnTriModel(k=3, struct_beta=bad)
    # Invalid controller arguments must also be rejected
    with pytest.raises(ValueError):
        RTREnsembleBetaController(mode="bogus")
    with pytest.raises(ValueError):
        ess_sample_budget(20, k=0)
    with pytest.raises(ValueError):
        ess_sample_budget(20, c=-0.5)
    # ref with fitness=None falls back cleanly to selected population
    class _BadRef:
        population = np.zeros((20, 6), dtype=int)
        fitness = None
        statistics = None
    lrn = LearnTriModel(k=2, struct_beta="ess_struct")
    assert lrn.struct_controller.k == 2
    lrn.bind_eda(_BadRef())
    lrn.learn(0, 6, np.full(6, 2), np.zeros((10, 6), dtype=int), np.arange(10, dtype=float))
    assert lrn.last_struct_beta is not None


# --------------------------------------------------------------------------- #
# tag grammar + end-to-end adaptive TriModel
# --------------------------------------------------------------------------- #
BASE = "jts-L.tri_model-A.0.01-S.hyb-K.1-M.none-R.rts-RHO.0.5"


def test_tag_roundtrip_and_validation():
    from pateda.algorithms.jts import parse_tag, format_tag
    cfg = parse_tag(BASE + "-W.boltz_rtr_local-BSP.ess_struct")
    assert cfg.tri_beta_struct == "ess_struct" and cfg.weighting == "boltz_rtr_local"
    assert parse_tag(format_tag(cfg)) == cfg
    assert parse_tag(BASE + "-BSP.1.5").tri_beta_struct == "1.5"
    with pytest.raises(ValueError):
        parse_tag(BASE + "-BSP.nonsense")
    with pytest.raises(ValueError):
        parse_tag(BASE + "-BSP.nan")
    with pytest.raises(ValueError):
        parse_tag(BASE + "-BSP.inf")
    with pytest.raises(ValueError):
        parse_tag("jts-L.tri_scaffold-A.0.01-S.hyb-K.1-M.none-R.rts-RHO.0.5-BSP.ess_struct")
    with pytest.raises(ValueError):
        parse_tag("jts-L.kikuchi-A.0.01-S.hyb-K.1-M.none-R.rts-RHO.0.5-BSP.ess_struct")
    with pytest.raises(ValueError):
        parse_tag("jts-L.kikuchi-A.0.01-S.hyb-K.1-M.none-R.rts-RHO.0.5-BSP.nonsense")


@pytest.mark.parametrize("ctrl", ["fps", "vfs", "ess", "dual", "rtr", "rtr_local", "rtr_global", "rtr_window"])
def test_adaptive_trimodel_runs_with_every_controller(ctrl):
    from pateda.algorithms.jts import build_jts
    from pateda.functions.discrete_binary.toy_functions import create_trap_objective_function
    e = build_jts(f"{BASE}-W.boltz_{ctrl}-BSP.ess_struct", 30,
                  create_trap_objective_function(5), pop_size=120, n_gen=5, seed=3)
    e.run(verbose=False)
    st = e._eda.statistics
    assert len(st.custom["beta_history"]) >= 5
    assert len(st.custom.get("beta_struct_history", [])) >= 5
    if ctrl in ("rtr", "rtr_global", "rtr_window"):
        assert e._eda.weighting_beta.acc_source == "rtr"      # the true RTR rate, not the proxy
    if ctrl == "rtr_local":
        assert e._eda.weighting_beta.acc_source == "bridge"


# --------------------------------------------------------------------------- #
# TriScaffold: controllers see the whole population and real statistics
# --------------------------------------------------------------------------- #
class _Spy(ab.BaseAdaptiveBetaController):
    seen = []

    def update(self, generation, population, fitness, selected_pop, selected_fitness,
               statistics=None, eda=None):
        _Spy.seen.append((population.shape[0], selected_pop.shape[0],
                          statistics is not None and len(getattr(statistics, "mean_fitness", [])) > 0))
        self._record(statistics)
        return self.beta


@pytest.mark.parametrize("inputs,expect_full", [("full", True), ("selected", False)])
def test_triscaffold_controller_inputs(inputs, expect_full):
    from pateda.algorithms.jts import build_jts
    from pateda.functions.discrete_binary.toy_functions import create_trap_objective_function
    _Spy.seen = []
    e = build_jts("jts-L.tri_scaffold-A.0.01-S.hyb-K.1-M.none-R.rts-RHO.0.5-W.multi_beta",
                  20, create_trap_objective_function(5), pop_size=100, n_gen=3, seed=1)
    e.learner.controllers = [_Spy(beta_init=1.2) for _ in range(3)]
    e.learner.controller_inputs = inputs
    e.run(verbose=False)
    assert _Spy.seen
    for n_pop, n_sel, has_stats in _Spy.seen:
        assert (n_pop == 100) == expect_full and n_sel < 100
        assert has_stats                                   # EDA.statistics is published


def test_fps_inside_triscaffold_is_adaptive_and_logs_to_statistics():
    """audit C1: FPS used to see ``statistics=None`` inside TriScaffold and stay constant."""
    from pateda.algorithms.jts import build_jts
    from pateda.functions.discrete_binary.toy_functions import create_trap_objective_function
    e = build_jts("jts-L.tri_scaffold-A.0.01-S.hyb-K.1-M.none-R.rts-RHO.0.5-W.multi_beta",
                  30, create_trap_objective_function(5), pop_size=150, n_gen=12, seed=2)
    e.run(verbose=False)
    betas = e.learner.beta_history[0]                     # scaffold 1 = FPS
    assert len(betas) >= 10 and len(set(np.round(betas, 6))) > 2
    assert len(e._eda.statistics.custom["beta_history"]) >= 3 * 10   # every controller logs
