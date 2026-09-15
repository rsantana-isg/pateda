"""Tests for the junction-tree / bounded-treewidth BN-EDA family (Problem P1).

Covers:
* the original unbounded BN-EDAs remain importable and runnable (unchanged);
* every ``JT_*`` variant instantiates and runs, returning a best solution;
* the treewidth guarantee: each ``JT_*`` learner produces a model whose treewidth
  is <= k (witnessed exactly by the scaffold elimination order);
* the ``scripts/hboa_bounded_tw`` backward-compatibility shim re-exports the
  library symbols the benchmark scripts import.

See docs/BN_EDA_naming_analysis.md.
"""
import os
import sys

import numpy as np
import pytest

pytest.importorskip("bayes_nets")

import pateda
from pateda.algorithms.discrete import (
    EBNA_K2, BOA, LFDA,                                   # originals (unchanged)
    JT_EBNA_K2, JT_EBNA_BIC, JT_BOA, JT_LFDA, JT_SARTRE,  # JT tabular
    JT_A1_dt, JT_A2_dg, JT_A3_fast, JT_A4_mdl, JT_A5_ndg, # JT decision-graph
    JT_EBNA_K2_MPC, JT_A1_dt_MPC,                         # JT + MPC
)
from pateda.learning.bounded_bn import bounded_bn_learn, treewidth_via_order


def onemax(x):
    return float(np.sum(x))


def deceptive3(x):
    x = np.asarray(x)
    n = (len(x) // 3) * 3
    tot = 0.0
    for i in range(0, n, 3):
        u = int(x[i:i + 3].sum())
        tot += 1.0 if u == 3 else (0.9 - 0.3 * u)
    return tot


JT_TABULAR = [JT_EBNA_K2, JT_EBNA_BIC, JT_BOA, JT_LFDA, JT_SARTRE]
JT_DG = [JT_A1_dt, JT_A2_dg, JT_A3_fast, JT_A4_mdl, JT_A5_ndg]
JT_MPC = [JT_EBNA_K2_MPC, JT_A1_dt_MPC]


# --------------------------------------------------------------------------- #
# Originals are untouched: still importable and runnable.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls", [EBNA_K2, BOA, LFDA])
def test_original_bn_edas_still_run(cls):
    alg = cls(n_vars=12, cardinality=2, fitness_func=onemax,
              pop_size=60, n_gen=3, random_seed=1)
    stats, _ = alg.run()
    assert stats.best_individual is not None
    assert stats.best_fitness_overall is not None


# --------------------------------------------------------------------------- #
# Every JT variant instantiates and runs, returning a best solution.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls", JT_TABULAR + JT_DG + JT_MPC)
def test_jt_variant_runs(cls):
    alg = cls(n_vars=12, cardinality=2, fitness_func=deceptive3,
              pop_size=60, n_gen=3, k=6, random_seed=7)
    stats, _ = alg.run()
    assert stats.best_individual is not None
    assert stats.best_individual.shape == (12,)
    assert stats.best_fitness_overall is not None


# --------------------------------------------------------------------------- #
# Treewidth guarantee: JT learners produce treewidth <= k by construction.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", ["bic", "k2", "k2_pen", "sartre",
                                    "dt", "dg", "dg_ndg"])
@pytest.mark.parametrize("k", [4, 8])
def test_bounded_learn_treewidth_le_k(method, k):
    rng = np.random.default_rng(0)
    n, N = 30, 200
    base = rng.integers(0, 2, size=(N, 1))
    data = np.concatenate(
        [(base + rng.integers(0, 2, size=(N, 1))) % 2 for _ in range(n)], axis=1
    ).astype(int)
    card = np.full(n, 2)
    adj, cpds, ktree, order = bounded_bn_learn(
        data, card, method=method, k=k, alpha=1.0, max_parents=6)
    tw = treewidth_via_order(adj, order)
    assert tw <= k, f"{method} k={k}: treewidth {tw} > {k}"


def test_jt_model_metadata_records_bound():
    from pateda.learning.bounded_bn import LearnBoundedBN
    rng = np.random.default_rng(1)
    n, N, k = 20, 120, 5
    data = rng.integers(0, 2, size=(N, n)).astype(int)
    card = np.full(n, 2)
    model = LearnBoundedBN(method="k2_pen", k=k).learn(0, n, card, data, None)
    assert model.metadata["model_type"] == "BoundedBN"
    assert model.metadata["treewidth_bound"] == k


# --------------------------------------------------------------------------- #
# Backward-compatibility shim: scripts/hboa_bounded_tw re-exports library symbols.
# --------------------------------------------------------------------------- #
def test_hboa_bounded_tw_shim_reexports():
    scripts_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts")
    sys.path.insert(0, scripts_dir)
    try:
        import hboa_bounded_tw as shim
    finally:
        if scripts_dir in sys.path:
            sys.path.remove(scripts_dir)
    from pateda.learning.bounded_bn import LearnBoundedBN
    from pateda.sampling.bounded_bn_mpc import SampleBNWithMPC
    assert shim.LearnBoundedBN is LearnBoundedBN
    assert shim.SampleBNWithMPC is SampleBNWithMPC
    for name in ("bounded_bn_learn", "bounded_hboa_learn", "treewidth_via_order",
                 "build_mi_ktree", "VARIANT_KW", "BN_EDA_KW"):
        assert hasattr(shim, name), f"shim missing {name}"


def test_jt_classes_exported_from_package():
    for name in ("JT_EBNA_K2", "JT_BOA", "JT_LFDA", "JT_A1_dt", "JT_SARTRE",
                 "JT_EBNA_K2_MPC"):
        assert hasattr(pateda, name), f"pateda.{name} not exported"
