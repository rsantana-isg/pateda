"""Phase 1b (4.3): SampleGibbs cooling_rate and BoltzmannSelection linear schedule,
and the EDA passing ``generation`` to samplers/selectors that accept it."""
import numpy as np
import pytest

from pateda.core.components import EDAComponents
from pateda.core.eda import EDA
from pateda.learning.moa import LearnMOA
from pateda.seeding import RandomInit
from pateda.sampling.gibbs import SampleGibbs
from pateda.selection.boltzmann import BoltzmannSelection
from pateda.stop_conditions import MaxGenerations


def test_cooling_none_matches_static():
    g = SampleGibbs(n_samples=5, temperature=1.0)
    assert g.temperature_at(7) == 1.0 == g.temperature_at(None)


def test_cooling_monotonically_decreasing():
    g = SampleGibbs(n_samples=5, cooling_rate=0.5)
    temps = [g.temperature_at(k) for k in range(1, 30)]
    assert all(a > b for a, b in zip(temps, temps[1:]))
    assert temps[0] == pytest.approx(2.0)          # 1/(1*0.5)
    assert g.temperature_at(4) == pytest.approx(0.5)
    assert g.temperature_at(0) == g.temperature_at(1)  # g clamped to >= 1


def test_cooling_rate_must_be_positive():
    with pytest.raises(ValueError):
        SampleGibbs(n_samples=5, cooling_rate=0.0)


def test_sample_uses_cooled_temperature():
    pop = np.random.default_rng(0).integers(0, 2, (60, 8))
    model = LearnMOA().learn(0, 8, np.full(8, 2), pop, np.sum(pop, 1))
    g = SampleGibbs(n_samples=10, n_iterations=3, cooling_rate=0.25)
    g.sample(8, model, np.full(8, 2), rng=np.random.default_rng(1), generation=8)
    assert g.last_temperature == pytest.approx(0.5)
    g.sample(8, model, np.full(8, 2), rng=np.random.default_rng(1))   # no generation
    assert g.last_temperature == 1.0


def test_eda_passes_generation_to_gibbs():
    n = 10
    sampler = SampleGibbs(n_samples=30, n_iterations=2, cooling_rate=0.5)
    comps = EDAComponents(
        seeding=RandomInit(), selection=BoltzmannSelection(ratio=0.5, schedule="linear", beta_start=1, beta_slope=1),
        learning=LearnMOA(), sampling=sampler, stop_condition=MaxGenerations(4))
    eda = EDA(30, n, lambda x: float(np.sum(x)), np.full(n, 2), comps, random_seed=2)
    eda.run()
    # last sampling happened at generation >= 3 -> T = 1/(g*0.5) <= 2/3
    assert sampler.last_temperature <= 2.0 / 3.0 + 1e-12


def test_linear_boltzmann_pressure_rises():
    rng = np.random.default_rng(0)
    pop = np.arange(200).reshape(200, 1)
    fit = np.arange(200, dtype=float) / 20.0
    sel = BoltzmannSelection(n_select=100, schedule="linear", beta_start=0.1, beta_slope=0.5)
    means = []
    for gen in (0, 5, 20):
        _, f = sel.select(pop, fit, rng=np.random.default_rng(3), generation=gen)
        means.append(float(np.mean(f)))
    assert means[0] < means[1] < means[2]
    # no generation -> static temperature (1.0), identical to a plain selector
    a = sel.select(pop, fit, rng=np.random.default_rng(4))[1]
    b = BoltzmannSelection(n_select=100).select(pop, fit, rng=np.random.default_rng(4))[1]
    np.testing.assert_array_equal(a, b)


def test_invalid_schedule():
    with pytest.raises(ValueError):
        BoltzmannSelection(schedule="bogus")
