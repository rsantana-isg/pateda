"""
Integration and linkage tests connecting Nevergrad discrete benchmark functions
to PATEDA Estimation of Distribution Algorithms (UMDA and TreeEDA).
"""

import sys
import types
import numpy as np
import pytest

# Optional dependencies: skip the whole module when they are not installed.
ioh = pytest.importorskip("ioh")
pytest.importorskip("nevergrad")

# Ensure modern 'ioh' satisfies Nevergrad's legacy 'IOHexperimenter' import
class _IOHWrapper:
    def __init__(self, prob):
        self.prob = prob
        self.number_of_variables = prob.meta_data.n_variables

    def __call__(self, x):
        return self.prob(x)

def _ioh_function_factory(fid=1, dim=16, iid=0, suite="PBO", name=None):
    p = ioh.get_problem(
        fid if name is None else name,
        instance=iid,
        dimension=dim,
        problem_class=ioh.ProblemClass.PBO,
    )
    return _IOHWrapper(p)

if "IOHexperimenter" not in sys.modules:
    sys.modules["IOHexperimenter"] = types.SimpleNamespace(
        IOH_function=_ioh_function_factory
    )

from nevergrad.functions.cycling import Cycling
from nevergrad.functions.corefuncs import DiscreteFunction
from nevergrad.functions import iohprofiler
from nevergrad.functions.arcoating import ARCoating
from pateda.algorithms.discrete import UMDA, TreeEDA


def test_nevergrad_cycling_linkage():
    """Test linking Nevergrad's Cycling pursuit problem with PATEDA UMDA and TreeEDA."""
    cyc = Cycling(strategy_index=30)  # Men's transition strategy (30 binary vars)

    def fitness_cycling(x):
        # Nevergrad Cycling minimizes race time in seconds -> PATEDA maximizes -time
        return -float(cyc(tuple(bool(v) for v in x)))

    eda_umda = UMDA(
        n_vars=30,
        cardinality=2,
        fitness_func=fitness_cycling,
        pop_size=30,
        n_gen=5,
        random_seed=42,
    )
    stats_umda, _ = eda_umda.run()
    assert stats_umda.best_fitness_overall < 0.0
    assert len(stats_umda.best_individual) == 30

    eda_tree = TreeEDA(
        n_vars=30,
        cardinality=2,
        fitness_func=fitness_cycling,
        pop_size=30,
        n_gen=5,
        random_seed=42,
    )
    stats_tree, _ = eda_tree.run()
    assert stats_tree.best_fitness_overall < 0.0
    assert len(stats_tree.best_individual) == 30


def test_nevergrad_pbo_labs_linkage():
    """Test linking Nevergrad's PBO FID 18 (LABS) with PATEDA UMDA and TreeEDA."""
    pbo_labs = iohprofiler.PBOFunction(fid=18, dim=16)

    def fitness_labs(x):
        return -float(pbo_labs(x))

    eda_umda = UMDA(
        n_vars=16,
        cardinality=2,
        fitness_func=fitness_labs,
        pop_size=30,
        n_gen=5,
        random_seed=42,
    )
    stats_umda, _ = eda_umda.run()
    assert stats_umda.best_fitness_overall > 0.0  # Merit factor is positive

    eda_tree = TreeEDA(
        n_vars=16,
        cardinality=2,
        fitness_func=fitness_labs,
        pop_size=30,
        n_gen=5,
        random_seed=42,
    )
    stats_tree, _ = eda_tree.run()
    assert stats_tree.best_fitness_overall > 0.0


def test_nevergrad_pbo_nqueens_linkage():
    """Test linking Nevergrad's PBO FID 23 (N-Queens, 4x4 board) with PATEDA."""
    pbo_nq = iohprofiler.PBOFunction(fid=23, dim=16)

    def fitness_nq(x):
        return -float(pbo_nq(x))

    eda = UMDA(
        n_vars=16,
        cardinality=2,
        fitness_func=fitness_nq,
        pop_size=30,
        n_gen=5,
        random_seed=42,
    )
    stats, _ = eda.run()
    assert stats.best_fitness_overall >= 0.0


def test_nevergrad_nonbinary_jump_linkage():
    """Test linking Nevergrad's non-binary DiscreteFunction (Jump, arity=3) with PATEDA."""
    df = DiscreteFunction("jump", arity=3)

    def fitness_jump(x):
        return -float(df(x))

    eda = UMDA(
        n_vars=12,
        cardinality=3,
        fitness_func=fitness_jump,
        pop_size=30,
        n_gen=5,
        random_seed=42,
    )
    stats, _ = eda.run()
    assert len(stats.best_individual) == 12
    assert all(0 <= v < 3 for v in stats.best_individual)


def test_nevergrad_arcoating_discrete_linkage():
    """Test linking Nevergrad's ARCoating with a discrete material library with PATEDA."""
    # 5 discrete optical materials with permittivities spanning [1.5, 8.5]
    materials = np.linspace(1.5, 8.5, 5)
    arc = ARCoating(nbslab=10, d_ar=400)

    def fitness_arc(x):
        permittivities = materials[x]
        return -float(arc._get_minimum_average_reflexion(permittivities))

    eda = TreeEDA(
        n_vars=10,
        cardinality=5,
        fitness_func=fitness_arc,
        pop_size=30,
        n_gen=5,
        random_seed=42,
    )
    stats, _ = eda.run()
    assert stats.best_fitness_overall < 0.0  # Reflectance is positive, fitness is -reflectance
    assert len(stats.best_individual) == 10
    assert all(0 <= v < 5 for v in stats.best_individual)
