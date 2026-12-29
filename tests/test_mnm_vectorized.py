"""Vectorized MNMModel.evaluate_raw (roadmap 2.3)."""
import time

import numpy as np
import pytest

from pateda.functions.discrete_binary.multiobjective.mnm import generate_mnm


def _reference(model, P, max_order=None, sign=1):
    """The original per-component Python loop."""
    P = np.asarray(P)
    spins = (2 * P - 1).astype(float) if P.min() >= 0 else P.astype(float)
    spins = sign * spins
    active = np.ones(len(model.components), bool) if max_order is None else model.orders <= max_order
    v = np.zeros(P.shape[0])
    for c in np.flatnonzero(active):
        comp, b = model.components[c], model.betas[c]
        v += b if len(comp) == 0 else b * np.prod(spins[:, comp], axis=1)
    return v / active.sum()


@pytest.mark.parametrize("max_order", [None, 0, 1, 2, 3])
@pytest.mark.parametrize("sign", [1, -1])
def test_matches_reference_loop_to_1e12(max_order, sign):
    inst = generate_mnm(12, 3, 5.0, seed=4)
    P = np.random.default_rng(0).integers(0, 2, (40, 12))
    np.testing.assert_allclose(inst.model.evaluate_raw(P, max_order, sign),
                               _reference(inst.model, P, max_order, sign), rtol=0, atol=1e-12)


def test_spin_inputs_single_individual_and_batch_api():
    inst = generate_mnm(10, 3, 5.0, seed=1)
    P = np.random.default_rng(1).integers(0, 2, (15, 10))
    S = 2 * P - 1
    np.testing.assert_allclose(inst.model.evaluate_raw(S), inst.model.evaluate_raw(P), atol=1e-15)
    one = inst.model.evaluate_raw(P[0])
    assert isinstance(one, float) and one == pytest.approx(inst.model.evaluate_raw(P)[0])
    batch = inst.evaluate_population(P)
    assert batch.shape == (15, 2)
    np.testing.assert_allclose(batch[3], inst.evaluate(P[3]), atol=1e-15)
    np.testing.assert_allclose(inst.model.evaluate_population(P), inst.model.evaluate_raw(P))


def test_save_load_roundtrip_still_evaluates_identically(tmp_path):
    from pateda.functions.discrete_binary.multiobjective.mnm import MNMInstance
    inst = generate_mnm(8, 2, 3.0, seed=2)
    f = tmp_path / "i.npz"
    inst.save(str(f))
    P = np.random.default_rng(2).integers(0, 2, (10, 8))
    np.testing.assert_allclose(MNMInstance.load(str(f)).evaluate(P), inst.evaluate(P), atol=1e-15)


@pytest.mark.slow
def test_speed_gate_n30_M3():
    """Was 28.7 ms per objective evaluation; require >= 20x faster for a full 2-objective eval."""
    inst = generate_mnm(30, 3, 5.0, seed=0)
    P = np.random.default_rng(0).integers(0, 2, (100, 30))
    inst.evaluate(P[0])
    t = time.perf_counter()
    for i in range(100):
        inst.evaluate(P[i])
    per = (time.perf_counter() - t) / 100
    assert per < 2 * 28.7e-3 / 20, f"{per * 1e3:.2f} ms per 2-objective evaluation"
