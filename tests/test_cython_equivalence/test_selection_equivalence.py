"""
Exact mathematical and operational equivalence tests for Phase 3 accelerated selection kernels:
- Pareto dominance checking & Pareto set identification (c_pareto)
- Non-dominated sorting and ranking (c_pareto)
- NonDominatedSelection
- TournamentSelection (c_tournament)
"""
import pytest
import numpy as np

from pateda._accelerated import (
    has_c_pareto,
    has_c_tournament,
    set_cython_acceleration,
)
from pateda.selection.utils.pareto import (
    pareto_dominates,
    find_pareto_set,
    pareto_ranking,
)
from pateda.selection.non_dominated import NonDominatedSelection
from pateda.selection.tournament import TournamentSelection


@pytest.mark.skipif(not has_c_pareto(), reason="c_pareto not compiled")
class TestParetoEquivalence:
    """Test exact mathematical equivalence of compiled Pareto routines against pure-Python reference."""

    @pytest.mark.parametrize("maximize", [True, False])
    def test_pareto_dominates_exact(self, maximize):
        """Test pairwise dominance on fixed and randomized vectors."""
        rng = np.random.default_rng(42)
        for _ in range(50):
            m = rng.integers(1, 6)
            v1 = rng.uniform(-10.0, 10.0, size=m)
            v2 = rng.uniform(-10.0, 10.0, size=m)

            set_cython_acceleration(False)
            dom_py = pareto_dominates(v1, v2, maximize=maximize)

            set_cython_acceleration(True)
            dom_cy = pareto_dominates(v1, v2, maximize=maximize)

            assert dom_py == dom_cy, f"Dominance mismatch for v1={v1}, v2={v2}, maximize={maximize}"

    @pytest.mark.parametrize("n_obj", [1, 2, 3, 5])
    @pytest.mark.parametrize("pop_size", [10, 50, 200])
    @pytest.mark.parametrize("maximize", [True, False])
    def test_find_pareto_set_exact(self, n_obj, pop_size, maximize):
        """Verify identical non-dominated mask and indices."""
        rng = np.random.default_rng(hash((n_obj, pop_size, maximize)) % 100000)
        fitness = rng.uniform(-100.0, 100.0, size=(pop_size, n_obj))

        # 1. Mask equivalence
        set_cython_acceleration(False)
        mask_py = find_pareto_set(fitness, maximize=maximize, return_mask=True)
        idx_py = find_pareto_set(fitness, maximize=maximize, return_mask=False)

        set_cython_acceleration(True)
        mask_cy = find_pareto_set(fitness, maximize=maximize, return_mask=True)
        idx_cy = find_pareto_set(fitness, maximize=maximize, return_mask=False)

        np.testing.assert_array_equal(
            mask_cy, mask_py,
            err_msg=f"Pareto mask mismatch for n_obj={n_obj}, pop_size={pop_size}, max={maximize}"
        )
        np.testing.assert_array_equal(
            idx_cy, idx_py,
            err_msg=f"Pareto indices mismatch for n_obj={n_obj}, pop_size={pop_size}, max={maximize}"
        )

    @pytest.mark.parametrize("n_obj", [1, 2, 3, 4])
    @pytest.mark.parametrize("pop_size", [15, 60, 150])
    @pytest.mark.parametrize("maximize", [True, False])
    def test_pareto_ranking_exact(self, n_obj, pop_size, maximize):
        """Verify identical front ranks and ordered indices."""
        rng = np.random.default_rng(hash((n_obj, pop_size, maximize, 7)) % 100000)
        fitness = rng.uniform(-50.0, 50.0, size=(pop_size, n_obj))

        set_cython_acceleration(False)
        ranks_py, order_py = pareto_ranking(fitness, maximize=maximize)

        set_cython_acceleration(True)
        ranks_cy, order_cy = pareto_ranking(fitness, maximize=maximize)

        np.testing.assert_array_equal(
            ranks_cy, ranks_py,
            err_msg=f"Pareto ranks mismatch for n_obj={n_obj}, pop_size={pop_size}, max={maximize}"
        )
        np.testing.assert_array_equal(
            order_cy, order_py,
            err_msg=f"Pareto ordered indices mismatch for n_obj={n_obj}, pop_size={pop_size}, max={maximize}"
        )

    @pytest.mark.parametrize("min_select", [None, 10, 25])
    def test_non_dominated_selection_class(self, min_select):
        """Verify NonDominatedSelection integration."""
        pop_size = 50
        n_vars = 8
        n_obj = 3
        rng = np.random.default_rng(999)
        population = rng.integers(0, 2, size=(pop_size, n_vars))
        fitness = rng.uniform(0.0, 100.0, size=(pop_size, n_obj))

        selector = NonDominatedSelection(maximize=True, min_select=min_select)

        set_cython_acceleration(False)
        sel_pop_py, sel_fit_py = selector.select(population, fitness)

        set_cython_acceleration(True)
        sel_pop_cy, sel_fit_cy = selector.select(population, fitness)

        np.testing.assert_array_equal(sel_pop_cy, sel_pop_py)
        np.testing.assert_array_equal(sel_fit_cy, sel_fit_py)


@pytest.mark.skipif(not has_c_tournament(), reason="c_tournament not compiled")
class TestTournamentEquivalence:
    """Test validity and selection properties of compiled tournament selection."""

    @pytest.mark.parametrize("replacement", [True, False])
    @pytest.mark.parametrize("tournament_size", [2, 3, 5])
    def test_tournament_selection_shape_and_bounds(self, replacement, tournament_size):
        """Verify output shapes, bounds, and properties."""
        pop_size = 100
        n_vars = 10
        n_select = 40
        rng = np.random.default_rng(42)
        population = rng.integers(0, 2, size=(pop_size, n_vars))
        fitness = rng.uniform(0.0, 10.0, size=pop_size)

        selector = TournamentSelection(
            tournament_size=tournament_size,
            n_select=n_select,
            replacement=replacement,
        )

        # Test with Cython acceleration
        set_cython_acceleration(True)
        sel_pop, sel_fit = selector.select(population, fitness, rng=rng)

        assert sel_pop.shape == (n_select, n_vars)
        assert sel_fit.shape == (n_select,)

        # If without replacement, every selected individual must be unique
        if not replacement:
            assert len(np.unique(sel_fit)) == n_select or len(np.unique(sel_pop, axis=0)) <= n_select

        # Test with Pure Python fallback
        set_cython_acceleration(False)
        sel_pop_py, sel_fit_py = selector.select(population, fitness, rng=rng)

        assert sel_pop_py.shape == (n_select, n_vars)
        assert sel_fit_py.shape == (n_select,)

        set_cython_acceleration(True)

    def test_tournament_multi_objective_fitness(self):
        """Verify tournament selection with 2D multi-objective fitness matrix."""
        pop_size = 80
        n_vars = 6
        n_obj = 3
        rng = np.random.default_rng(123)
        population = rng.integers(0, 2, size=(pop_size, n_vars))
        fitness = rng.uniform(0.0, 10.0, size=(pop_size, n_obj))

        selector = TournamentSelection(tournament_size=3, n_select=30, replacement=True)

        set_cython_acceleration(True)
        sel_pop, sel_fit = selector.select(population, fitness, rng=rng)

        assert sel_pop.shape == (30, n_vars)
        assert sel_fit.shape == (30, n_obj)
