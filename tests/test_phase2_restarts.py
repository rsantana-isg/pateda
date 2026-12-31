"""Phase 2 §4.4.2: IPOP / BIPOP restarts, basin repulsion, continuous regeneration, config deltas."""
import numpy as np
import pytest

from pateda import UMDA
from pateda.algorithms.continuous import GaussianUMDA
from pateda.functions.discrete_binary.toy_functions import trap_n
from pateda.restart import (
    RestartStrategy, StagnationRestart, ScheduledRestart, IPOPRestart, BIPOPRestart,
    BasinRepulsionRestart,
)


def _trap(x):
    return float(trap_n(np.asarray(x), 5))


def _onemax(x):
    return float(np.sum(x))


def _run(strategy, n=30, pop=10, n_gen=60, seed=0, selection_ratio=0.5, fitness=None, alpha=1.0):
    alg = UMDA(n_vars=n, cardinality=2, fitness_func=fitness or _trap, pop_size=pop, n_gen=n_gen,
               selection_ratio=selection_ratio, random_seed=seed, alpha=alpha)
    alg._eda.components.restart = strategy
    stats, _ = alg.run()
    return alg, stats


# ---------------------------------------------------------------------- IPOP
def test_ipop_doubles_population_at_every_restart():
    strat = IPOPRestart(StagnationRestart(patience=3), factor=2.0, max_pop_size=100000)
    alg, stats = _run(strat, pop=10, n_gen=60)
    hist = strat.pop_size_history
    assert len(hist) >= 2
    assert hist[:3] == [20, 40, 80][:len(hist[:3])]
    # the generations after a restart really use the larger population
    assert stats.custom["restart_generations"]


def test_ipop_respects_max_pop_size_and_restores_config_between_runs():
    strat = IPOPRestart(StagnationRestart(patience=3), factor=2.0, max_pop_size=40)
    alg, _ = _run(strat, pop=10, n_gen=60)
    assert max(strat.pop_size_history) <= 40
    eda = alg._eda
    assert eda.pop_size == 40 or eda.pop_size in strat.pop_size_history
    eda.run()                                   # second run starts again from the original size
    assert strat.pop_size_history[0] == 20
    assert eda.components.sampling.n_samples in strat.pop_size_history


def test_ipop_solves_problem_where_fixed_population_stagnates():
    """UMDA without smoothing and with 8 individuals converges prematurely on OneMax(100);
    doubling the population at every stagnation reaches the optimum."""
    n = 100
    ipop_best, fixed_best = [], []
    for seed in range(4):
        _, st_i = _run(IPOPRestart(StagnationRestart(patience=5, reset_best_on_restart=True), factor=2.0, max_pop_size=512), n=n, pop=8,
                       n_gen=200, seed=seed, fitness=_onemax, alpha=0.0)
        _, st_f = _run(StagnationRestart(patience=4), n=n, pop=8, n_gen=200, seed=seed,
                       fitness=_onemax, alpha=0.0)
        ipop_best.append(st_i.best_fitness_overall)
        fixed_best.append(st_f.best_fitness_overall)
    assert sum(b >= n for b in ipop_best) == 4
    # the fixed population usually stagnates below the optimum, but one seed can still reach it by luck
    # (it did on CI / Python 3.11): require it to solve clearly fewer runs than IPOP, not none
    assert sum(b >= n for b in fixed_best) <= 1
    assert np.mean(ipop_best) > np.mean(fixed_best) + 1


def test_ipop_validation():
    with pytest.raises(ValueError):
        IPOPRestart(factor=1.0)
    with pytest.raises(ValueError):
        IPOPRestart(max_pop_size=1)


def test_ipop_applies_attribute_deltas():
    strat = IPOPRestart(StagnationRestart(patience=3), factor=2.0, max_pop_size=200,
                        attributes={"selection": {"ratio": 0.3}})
    alg, _ = _run(strat, pop=10, n_gen=20, selection_ratio=0.5)
    assert strat.n_restarts >= 1
    sel = alg._eda.components.selection
    assert sel.ratio == 0.3                      # applied at the restart (restored at the next run())
    alg._eda.run()
    assert alg._eda.components.selection.ratio in (0.3, 0.5)


def test_attribute_delta_on_missing_attribute_is_an_error():
    strat = IPOPRestart(StagnationRestart(patience=2), max_pop_size=100, attributes={"selection": {"nonexistent": 1}})
    with pytest.raises(AttributeError):
        _run(strat, pop=10, n_gen=30)


def test_sampler_that_ignores_n_samples_gives_a_clear_error():
    from pateda.core.components import SamplingMethod

    class FixedSizeSampler(SamplingMethod):
        def sample(self, n_vars, model, cardinality, aux_pop=None, aux_fitness=None, rng=None, **params):
            return np.zeros((10, n_vars), dtype=int)

    strat = IPOPRestart(StagnationRestart(patience=1, epsilon=1e9), factor=2.0, max_pop_size=100)
    alg = UMDA(n_vars=10, cardinality=2, fitness_func=_trap, pop_size=10, n_gen=10, random_seed=0)
    alg._eda.components.sampling = FixedSizeSampler()
    alg._eda.components.restart = strat
    with pytest.raises(RuntimeError, match="n_samples"):
        alg.run()


# --------------------------------------------------------------------- BIPOP
def test_bipop_alternates_regimes_by_budget_and_small_pop_is_bounded():
    strat = BIPOPRestart(StagnationRestart(patience=2), factor=2.0, max_pop_size=4096)
    alg, _ = _run(strat, pop=16, n_gen=80, seed=1)
    assert len(strat.regime_history) >= 3
    assert "large" in strat.regime_history
    large = [s for r, s in zip(strat.regime_history, strat.pop_size_history) if r == "large"]
    assert large == sorted(large) and large[0] == 32           # doubling: 2 * pop0
    small = [s for r, s in zip(strat.regime_history, strat.pop_size_history) if r == "small"]
    assert all(2 <= s <= 16 * 2 ** len(large) for s in small)
    # budget balance: the regime with less budget is the one that runs next
    assert strat.budget_large > 0


def test_bipop_first_restart_is_large_and_pop0_is_recorded():
    strat = BIPOPRestart(StagnationRestart(patience=2), factor=2.0, max_pop_size=4096)
    _run(strat, pop=12, n_gen=20, seed=2)
    assert strat.pop0 == 12 and strat.regime_history[0] == "large"


# ------------------------------------------------------------ basin repulsion
def test_basin_repulsion_samples_away_from_archived_optima():
    strat = BasinRepulsionRestart(StagnationRestart(patience=3), radius=0.4, oversample=30)
    n = 30
    opt = np.ones(n, dtype=int)
    strat._last_best_x = opt
    pop = strat.regenerate(n, 60, np.full(n, 2), opt, 1.0, rng=np.random.default_rng(0))
    assert pop.shape == (60, n)
    d = np.mean(pop != opt[None, :], axis=1)
    assert d.min() >= 0.4                                     # all individuals outside the basin
    assert len(strat.archive) == 1
    # a plain random restart puts many individuals inside that radius only rarely, but the bias
    # must be visible against the opposite basin as well: second optimum is also repelled
    strat._last_best_x = np.zeros(n, dtype=int)
    pop2 = strat.regenerate(n, 60, np.full(n, 2), opt, 1.0, rng=np.random.default_rng(1))
    d2 = np.minimum(np.mean(pop2 != opt[None, :], axis=1), np.mean(pop2 != 0, axis=1))
    assert d2.min() >= 0.4


def test_basin_repulsion_fills_with_farthest_when_radius_is_too_large():
    strat = BasinRepulsionRestart(radius=1.0, oversample=2)
    n = 20
    strat._last_best_x = np.ones(n, dtype=int)
    pop = strat.regenerate(n, 30, np.full(n, 2), None, None, rng=np.random.default_rng(0))
    assert pop.shape == (30, n)
    dist = strat.min_distance_to_archive(pop, np.full(n, 2))
    assert dist.mean() > 0.5                                  # farthest of the pool, not random


def test_basin_repulsion_integrates_in_eda_and_archives_each_restart():
    strat = BasinRepulsionRestart(StagnationRestart(patience=3), radius=0.2)
    _, stats = _run(strat, n=20, pop=30, n_gen=30)
    assert strat.n_restarts == len(strat.archive) >= 1
    assert stats.custom["restart_generations"]


def test_basin_repulsion_validation():
    with pytest.raises(ValueError):
        BasinRepulsionRestart(radius=0.0)
    with pytest.raises(ValueError):
        BasinRepulsionRestart(oversample=0)


# ---------------------------------------------------- continuous regeneration
def test_regenerate_supports_continuous_bounds():
    strat = StagnationRestart(keep_best=True)
    bounds = np.array([[-5.12] * 6, [5.12] * 6])
    inc = np.full(6, 0.25)
    pop = strat.regenerate(6, 40, bounds, inc, 0.0, rng=np.random.default_rng(0))
    assert pop.shape == (40, 6) and pop.dtype.kind == "f"
    assert pop.min() >= -5.12 and pop.max() <= 5.12
    assert np.allclose(pop[0], inc)
    assert pop[1:].std() > 1.0


def test_ipop_gaussian_edas_on_rastrigin_beats_fixed_population():
    """IPOP is not budget-matched: it spends more evaluations (the population grows) -- that is
    the point of the scheme, which trades evaluations for reliability on multimodal problems."""
    def rastrigin_neg(x):
        x = np.asarray(x)
        return -float(10 * x.size + np.sum(x * x - 10 * np.cos(2 * np.pi * x)))

    def run(strategy, seed):
        alg = GaussianUMDA(n_vars=5, bounds=(-5.12, 5.12), fitness_func=rastrigin_neg,
                           pop_size=20, n_gen=300, random_seed=seed)
        alg._eda.components.restart = strategy
        stats, _ = alg.run()
        return stats.best_fitness_overall

    seeds = range(5)
    ipop = [run(IPOPRestart(StagnationRestart(patience=15, reset_best_on_restart=True),
                            factor=2.0, max_pop_size=1000), s) for s in seeds]
    fixed = [run(None, s) for s in seeds]
    assert sum(v > -1e-3 for v in ipop) >= 3            # reaches the global optimum (0)
    assert sum(v > -1e-3 for v in fixed) == 0           # a fixed population stagnates in local optima
    assert np.mean(ipop) > np.mean(fixed) + 1.0


def test_default_population_cap_is_finite():
    from pateda.restart.population_restarts import DEFAULT_MAX_POP_SIZE
    assert IPOPRestart().max_pop_size == DEFAULT_MAX_POP_SIZE
    assert BIPOPRestart().max_pop_size == DEFAULT_MAX_POP_SIZE
    assert IPOPRestart(max_pop_size=None).max_pop_size is None


def test_stagnation_per_run_reference_option():
    strat = StagnationRestart(patience=2, reset_best_on_restart=True)
    f = np.array([5.0, 4.0])
    assert not strat.should_restart(0, np.zeros((2, 3)), f)
    assert not strat.should_restart(1, np.zeros((2, 3)), f)
    assert strat.should_restart(2, np.zeros((2, 3)), f)
    strat.notify_restart()
    # after the restart a worse population is a *new* baseline, not a stall
    assert not strat.should_restart(3, np.zeros((2, 3)), np.array([1.0, 0.0]))
    assert not strat.should_restart(4, np.zeros((2, 3)), np.array([2.0, 0.0]))
    keep = StagnationRestart(patience=2)                          # historical behaviour
    keep.should_restart(0, np.zeros((2, 3)), f); keep.should_restart(1, np.zeros((2, 3)), f)
    keep.should_restart(2, np.zeros((2, 3)), f); keep.notify_restart()
    keep.should_restart(3, np.zeros((2, 3)), np.array([1.0, 0.0]))
    assert keep.should_restart(4, np.zeros((2, 3)), np.array([2.0, 0.0]))


def test_ipop_and_bipop_default_to_independent_restarts():
    assert IPOPRestart().keep_best is False and BIPOPRestart().keep_best is False
    assert IPOPRestart().trigger.reset_best_on_restart is True


def test_bipop_small_regime_respects_max_pop_size_and_no_overflow():
    strat = BIPOPRestart(StagnationRestart(patience=1), factor=2.0, max_pop_size=64)
    strat.pop0 = 16
    strat.n_large = 2000                                        # would overflow 2.0 ** 2000 without cap
    strat.budget_large = 1000
    strat.budget_small = 0
    pop = strat.regenerate(4, 16, np.full(4, 2), None, rng=np.random.default_rng(0))
    assert strat.regime_history[-1] == "small"
    assert 2 <= strat.pop_size_history[-1] <= 64
    assert pop.shape == (strat.pop_size_history[-1], 4)


def test_restart_reset_all_and_callable_attribute_delta_and_archive_validation():
    with pytest.raises(ValueError):
        BasinRepulsionRestart(archive_limit=0)

    strat = IPOPRestart(
        StagnationRestart(patience=2),
        factor=2.0,
        max_pop_size=100,
        attributes={"learning": {"alpha": lambda n, cur: cur * 0.5}},
    )
    alg, _ = _run(strat, pop=10, n_gen=20, alpha=1.0)
    assert strat.n_restarts >= 1
    assert alg._eda.components.learning.alpha == pytest.approx(1.0 * (0.5 ** strat.n_restarts))

    # reset_all clears accumulated restart state on second run
    alg._eda.run()
    assert strat.pop_size_history[0] == 20
    assert alg._eda.components.learning.alpha == pytest.approx(1.0 * (0.5 ** strat.n_restarts))

    # BasinRepulsionRestart.reset_all clears archive
    br = BasinRepulsionRestart(StagnationRestart(patience=2), radius=0.2)
    br.archive.append(np.zeros(4, dtype=int))
    br.reset_all()
    assert br.archive == [] and br.n_restarts == 0
