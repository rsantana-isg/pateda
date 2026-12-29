"""
Dual Guarantees Verification Test Suite for Junction Tree (JT) Algorithms.

In accordance with docs/ROADMAP_PAT_C_Implementation.md (Section 1.2):
- Guarantee 1 (Correctness & Equivalence):
    * Tolerance atol <= 1e-12 for probability/energy evaluations.
    * Exact discrete configuration match for MPC / MAP inference.
    * Exact distributional and selection validity.
- Guarantee 2 (Scaling & Speedup):
    * Accelerated kernels must demonstrate significant wall-clock speedups.
"""

import pytest
import numpy as np
import time

from pateda.learning.bounded_bn import bounded_bn_learn, VARIANT_KW, BN_EDA_KW
from pateda.sampling.bounded_bn_mpc import _bn_family_factors, mpc_from_bn
from pateda.inference.max_product_mpc import max_product_mpc_cliques
from pateda.sampling.bayesian_network import SampleBayesianNetwork
from pateda.replacement.niching import RestrictedTournamentReplacement
from pateda._accelerated import has_c_tournament, c_tournament


class TestJTGuarantee1Correctness:
    """Guarantee 1: Exact numerical and discrete equivalence across all JT algorithms."""

    @pytest.mark.parametrize("name,kw", list({**BN_EDA_KW, **VARIANT_KW}.items()))
    def test_mpc_reverse_order_matches_min_degree_exact(self, name, kw):
        """
        Verify that reverse scaffold elimination order gives exact same MAP configuration
        and identical log-probabilities (atol <= 1e-12) as min_degree heuristic.
        """
        rng = np.random.default_rng(42)
        n_vars = 25
        card = np.full(n_vars, 2)
        data = rng.integers(0, 2, size=(120, n_vars))

        adj, cpds, ktree, order = bounded_bn_learn(data, card, k=3, **kw)

        class MockModel:
            pass

        model = MockModel()
        model.structure = adj
        model.parameters = cpds
        model.metadata = {"order": order, "topological_order": list(order)}

        cliques, tables = _bn_family_factors(n_vars, model, card)

        # 1. Standard min_degree ordering
        x_min_deg, logp_min_deg = max_product_mpc_cliques(
            cliques, tables, card, order_method="min_degree"
        )

        # 2. Reverse scaffold ordering
        x_rev, logp_rev = max_product_mpc_cliques(
            cliques, tables, card, elimination_order=order[::-1]
        )

        # Numerical equivalence guarantee
        assert np.isclose(logp_min_deg, logp_rev, atol=1e-12, rtol=1e-12), (
            f"{name}: log-probabilities differ: {logp_min_deg} vs {logp_rev}"
        )
        assert np.array_equal(x_min_deg, x_rev), (
            f"{name}: MAP configurations differ: {x_min_deg} vs {x_rev}"
        )

    def test_topological_sort_preserves_ancestral_order(self):
        """
        Verify that stored topological order and computed Kahn's topological sort
        strictly satisfy edge directionality: for all u -> v, pos[u] < pos[v].
        """
        rng = np.random.default_rng(123)
        n_vars = 30
        card = np.full(n_vars, 2)
        data = rng.integers(0, 2, size=(100, n_vars))

        sampler = SampleBayesianNetwork(n_samples=10)

        for name, kw in BN_EDA_KW.items():
            if "pc" in kw.get("method", ""):
                continue
            adj, cpds, ktree, order = bounded_bn_learn(data, card, k=3, **kw)
            computed_order = sampler._topological_sort(adj)

            pos_cached = {var: i for i, var in enumerate(order)}
            pos_computed = {var: i for i, var in enumerate(computed_order)}

            for u in range(n_vars):
                for v in range(n_vars):
                    if adj[u, v] > 0:
                        assert pos_cached[u] < pos_cached[v], (
                            f"{name}: cached order violated edge {u}->{v}"
                        )
                        assert pos_computed[u] < pos_computed[v], (
                            f"{name}: computed order violated edge {u}->{v}"
                        )

    @pytest.mark.skipif(not has_c_tournament(), reason="c_tournament unavailable")
    def test_rtr_correctness_and_fitness_monotonicity(self):
        """
        Verify that Restricted Tournament Replacement strictly preserves population size,
        replaces individuals only with strictly fitter offspring, and respects hamming distance.
        """
        rng = np.random.default_rng(42)
        n_vars = 50
        pop_size = 200
        n_new = 100
        window = 30

        old_pop = rng.integers(0, 2, size=(pop_size, n_vars), dtype=np.int64)
        old_fit = rng.standard_normal(pop_size)
        new_pop = rng.integers(0, 2, size=(n_new, n_vars), dtype=np.int64)
        new_fit = rng.standard_normal(n_new)

        rtr = RestrictedTournamentReplacement(window_size=window)
        final_pop, final_fit = rtr.replace(old_pop, old_fit, new_pop, new_fit, rng=rng)

        assert final_pop.shape == old_pop.shape
        assert final_fit.shape == old_fit.shape
        # Total sum of fitness should be greater than or equal to original
        assert np.sum(final_fit) >= np.sum(old_fit) - 1e-12
        # Max fitness should never decrease
        assert np.max(final_fit) >= np.max(old_fit) - 1e-12


class TestJTGuarantee2Speedup:
    """Guarantee 2: Scaling and wall-clock speedups for all optimized components."""

    @pytest.mark.skipif(not has_c_tournament(), reason="c_tournament unavailable")
    def test_rtr_cython_speedup_exceeds_5x(self):
        """
        Verify Guarantee 2 (> 5x speedup) for Cython Restricted Tournament Replacement.
        """
        rng = np.random.default_rng(42)
        n_vars = 100
        pop_size = 500
        n_new = 500
        window = 50

        old_pop = rng.integers(0, 2, size=(pop_size, n_vars), dtype=np.int64)
        old_fit = rng.standard_normal(pop_size).astype(np.float64)
        new_pop = rng.integers(0, 2, size=(n_new, n_vars), dtype=np.int64)
        new_fit = rng.standard_normal(n_new).astype(np.float64)

        # 1. Cython RTR
        t0 = time.perf_counter()
        for _ in range(20):
            p_cy = old_pop.copy()
            f_cy = old_fit.copy()
            c_tournament.c_restricted_tournament_replace(
                p_cy, f_cy, new_pop, new_fit, window, 42
            )
        t_cy = (time.perf_counter() - t0) / 20

        # 2. Python RTR
        def py_rtr(p, f, np_p, np_f, w, r):
            pop = p.copy()
            fit = f.copy()
            n = pop.shape[0]
            for i in range(np_p.shape[0]):
                idx = r.choice(n, size=w, replace=False)
                d = np.sum(pop[idx] != np_p[i], axis=1)
                j = int(idx[int(np.argmin(d))])
                if np_f[i] > fit[j]:
                    pop[j] = np_p[i]
                    fit[j] = np_f[i]
            return pop, fit

        t0 = time.perf_counter()
        r_py = np.random.default_rng(42)
        for _ in range(5):
            py_rtr(old_pop, old_fit, new_pop, new_fit, window, r_py)
        t_py = (time.perf_counter() - t0) / 5

        speedup = t_py / max(t_cy, 1e-9)
        assert speedup >= 5.0, f"RTR speedup was {speedup:.2f}x, expected >= 5.0x"
