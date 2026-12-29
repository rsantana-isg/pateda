"""Test suite verifying fixes and debugging of the JTS screened-scaffold pipeline.

Verifies:
1. MPC feedback freeze: scaffold reuse on improvement and 1 stagnant gen, refresh on >= 2 stagnant gens with counter reset.
2. HybridReplacement mode='trunc' respects allow_equal.
3. BridgeReplacement trace logging respects allow_equal.
4. Screen candidates r_eff handling when r <= 0.
5. Launch script done(j) check with incomplete JSON.
"""

import json
import os
import tempfile
import numpy as np
import pytest

from pateda.algorithms.jts import build_jts, JTSConfig, format_tag, parse_tag
from pateda.learning.jt_screening import screen_candidates_random, screen_candidates_minlink
from pateda.learning.scaffold_variants import LearnScaffoldAdaptive
from pateda.replacement.jts_replacement import HybridReplacement, BridgeReplacement
from pateda.replacement.niching import ParentOffspringReplacement
from pateda.sampling.jts_mpc import JTSBridge


def test_mpc_feedback_freeze_cycle():
    """Verify that LearnScaffoldAdaptive keeps scaffold during initial stagnation (gen 1)
    and refreshes after >= 2 stagnant generations, resetting stagnation count and baseline."""
    lr = LearnScaffoldAdaptive(k=4, mode="mpc_feedback")
    n = 10
    card = np.full(n, 2)
    pop = np.random.randint(0, 2, size=(20, n))
    fit = np.sum(pop, axis=1, keepdims=True).astype(float)

    # Gen 0: Initial learning
    m0 = lr.learn(0, n, card, pop, fit)
    assert lr._last_structure is not None
    s0 = lr._last_structure

    # Gen 1: MPC improves from -inf to 5.0 -> reused
    m1 = lr.learn(1, n, card, pop, fit, mpc_fitness=5.0)
    assert lr._last_structure is s0
    assert lr._mpc_stagnation_count == 0
    assert lr._last_mpc_fit == pytest.approx(5.0)

    # Gen 2: MPC same (5.0, stagnation 1) -> should be kept!
    m2 = lr.learn(2, n, card, pop, fit, mpc_fitness=5.0)
    assert lr._last_structure is s0
    assert lr._mpc_stagnation_count == 1
    assert lr._last_mpc_fit == pytest.approx(5.0)

    # Gen 3: MPC same (5.0, stagnation 2) -> should be refreshed!
    m3 = lr.learn(3, n, card, pop, fit, mpc_fitness=5.0)
    assert lr._mpc_stagnation_count == 0
    assert lr._last_mpc_fit == pytest.approx(5.0)


def test_hybrid_replacement_trunc_respects_allow_equal():
    """Verify that HybridReplacement in mode 'trunc' respects allow_equal."""
    bridge = JTSBridge()
    bridge.full_idx = np.array([2])  # index 2 is full-sampled

    hr_strict = HybridReplacement(bridge, mode="trunc", allow_equal=False)
    hr_equal = HybridReplacement(bridge, mode="trunc", allow_equal=True)

    old_pop = np.array([[0, 0], [1, 1], [0, 1]])
    old_fit = np.array([[10.0], [20.0], [5.0]])

    # Row 0: partial, equal fitness 10.0
    # Row 1: partial, worse fitness 15.0
    # Row 2: full, fitness 8.0 (better than 5.0, in union)
    new_pop = np.array([[1, 0], [0, 0], [1, 0]])
    new_fit = np.array([[10.0], [15.0], [8.0]])

    # Strict: row 0 of original (fitness 10) not replaced, appears at index 1 after sorting
    pop_s, fit_s = hr_strict.replace(old_pop, old_fit, new_pop, new_fit)
    assert (pop_s[1] == old_pop[0]).all()

    # Equal: row 0 of original replaced by new_pop[0] (fitness 10), appears at index 1
    pop_e, fit_e = hr_equal.replace(old_pop, old_fit, new_pop, new_fit)
    assert (pop_e[1] == new_pop[0]).all()


def test_bridge_replacement_acc_respects_allow_equal():
    """Verify that BridgeReplacement acceptance accounting respects allow_equal."""
    bridge = JTSBridge()
    inner = ParentOffspringReplacement(allow_equal=True)
    br = BridgeReplacement(inner, bridge, row_aligned=True)

    old_pop = np.array([[0, 0], [1, 1]])
    old_fit = np.array([[10.0], [20.0]])
    new_pop = np.array([[1, 0], [0, 0]])
    new_fit = np.array([[10.0], [15.0]])

    br.replace(old_pop, old_fit, new_pop, new_fit)
    trace = bridge.trace[-1]
    # Row 0 is tied (10.0 == 10.0) -> accepted under allow_equal
    # Row 1 is worse (15.0 < 20.0) -> rejected
    # Mean acceptance rate among partial rows should be 0.5
    assert trace["acc_partial"] == pytest.approx(0.5)


def test_screening_r_eff_zero():
    """Verify that screen_candidates_random and screen_candidates_minlink handle r <= 0 gracefully."""
    mi = np.array([[0.0, 0.8, 0.5], [0.8, 0.0, 0.2], [0.5, 0.2, 0.0]])
    dep_rnd = screen_candidates_random(mi, k=2, r=0)
    dep_min = screen_candidates_minlink(mi, k=2, r=0)
    assert len(dep_rnd) == 3
    assert len(dep_min) == 3


def test_launch_script_done_checks_completed_runs():
    """Verify that done(j) in launch script only marks jobs complete if scenario runs >= N_RUNS."""
    from slurm.launch_pbo_jts_experiments import done, N_RUNS

    with tempfile.TemporaryDirectory() as tmpdir:
        folder = os.path.join(tmpdir, "tag_f1_dim16_p160_c16160_i1_s1")
        os.makedirs(folder, exist_ok=True)
        j = {"out_root": tmpdir, "tag": "tag", "fid": 1, "dim": 16, "pop": 160,
             "cap": 16160, "instance": 1, "seed": 1}

        # Empty folder
        assert not done(j)

        # JSON with only 2 runs (incomplete)
        json_path = os.path.join(folder, "IOHprofiler_f1_DIM16.json")
        with open(json_path, "w") as fh:
            json.dump({"scenarios": [{"runs": [{}, {}]}]}, fh)
        assert not done(j)

        # JSON with 5 runs (complete)
        with open(json_path, "w") as fh:
            json.dump({"scenarios": [{"runs": [{}, {}, {}, {}, {}]}]}, fh)
        assert done(j)
