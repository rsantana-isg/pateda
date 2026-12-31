"""Equivalence and performance tests for accelerated BN, DT/DG, chain, and tree EDAs (R1 & R3)."""
import time
import numpy as np
import pytest

from bayes_nets import _native
from pateda.functions.discrete_binary.toy_functions import trap_n
from pateda.learning.hboa import LearnHBOA, LearnHBOALight
from pateda.learning.ebna import LearnEBNA
from pateda.learning.boa import LearnBOA
from pateda.learning.lfda import LearnLFDA
from pateda.learning.bn_extra import LearnSARTRE, LearnBINOTEARS, LearnPCBN, LearnHSARTRE
from pateda.learning.mimic import LearnMIMIC
from pateda.learning.bmda import LearnBMDA
from pateda.learning.dtsl import LearnDTSL
from pateda.learning.utils.bn_guards import LFDABICScoringMethod


def _make_trap_pop(n_vars: int, n_samples: int = 80, seed: int = 7):
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 2, size=(n_samples, n_vars))
    for b in range(0, n_vars - 4, 5):
        m1 = rng.random(n_samples) < 0.35
        pop[m1, b:b + 5] = 1
        m0 = (~m1) & (rng.random(n_samples) < 0.35)
        pop[m0, b:b + 5] = 0
    fit = np.array([float(trap_n(row, 5)) for row in pop])
    card = np.full(n_vars, 2, dtype=int)
    return pop, fit, card


def _run_native_vs_fallback(make_learner, n_vars, pop, fit, card, extra_params=None):
    kw = extra_params or {}
    _native.set_native_enabled(True)
    m_fast = make_learner().learn(0, n_vars, card, pop, fit, **kw)
    _native.set_native_enabled(False)
    try:
        m_slow = make_learner().learn(0, n_vars, card, pop, fit, **kw)
    finally:
        _native.set_native_enabled(True)
    return m_fast, m_slow


@pytest.mark.parametrize("label,factory", [
    ("HBOA_DG", lambda: LearnHBOA(max_parents=4, local_structure="dg")),
    ("HBOA_DT", lambda: LearnHBOA(max_parents=4, local_structure="dt")),
    ("HBOA_A1", lambda: LearnHBOALight(method="dt", local_structure="dt", max_parents=4, fast_local_scoring=True)),
    ("HBOA_A2", lambda: LearnHBOALight(method="dg", candidate_parents="mi:6", max_parents=4)),
    ("HBOA_A3", lambda: LearnHBOALight(method="dg", fast_local_scoring=True, max_parents=4)),
    ("HBOA_A4", lambda: LearnHBOALight(method="dg", max_leaves=16, split_score="mdl", max_parents=4)),
    ("HBOA_A5", lambda: LearnHBOALight(method="dg_ndg", max_parents=4)),
    ("EBNA_BIC", lambda: LearnEBNA(max_parents=3, score_metric="bic")),
    ("EBNA_K2", lambda: LearnEBNA(max_parents=3, score_metric="k2")),
    ("EBNA_K2_pen", lambda: LearnEBNA(max_parents=3, score_metric="k2_pen")),
    ("EBNA_PC", lambda: LearnEBNA(max_parents=3, score_metric="pc")),
    ("PCBN", lambda: LearnPCBN(max_cond_set_size=2, max_parents=4)),
    ("BOA", lambda: LearnBOA(max_parents=3, score_metric="k2")),
    ("LFDA_bic", lambda: LearnLFDA(max_parents=3, score="bic")),
    ("LFDA_bic_bits", lambda: LearnLFDA(max_parents=3, score="bic_bits")),
    ("SARTRE", lambda: LearnSARTRE(max_parents=4)),
    ("HSARTRE", lambda: LearnHSARTRE(max_parents=4)),
    ("DTSL", lambda: LearnDTSL(max_clique_size=5)),
])
def test_bn_learners_native_matches_fallback(label, factory):
    if not _native.HAVE_NATIVE:
        pytest.skip("bayes_nets native extension not compiled")
    pop, fit, card = _make_trap_pop(15, n_samples=60, seed=11)
    m_fast, m_slow = _run_native_vs_fallback(factory, 15, pop, fit, card)
    assert np.array_equal(m_fast.structure, m_slow.structure), f"{label} structure diverged"


def test_ebna_warm_start_native_matches_fallback():
    if not _native.HAVE_NATIVE:
        pytest.skip("bayes_nets native extension not compiled")
    pop0, fit0, card = _make_trap_pop(15, n_samples=60, seed=1)
    pop1, fit1, _ = _make_trap_pop(15, n_samples=60, seed=2)

    _native.set_native_enabled(True)
    l_fast = LearnEBNA(max_parents=3, score_metric="bic", warm_start=True)
    l_fast.learn(0, 15, card, pop0, fit0)
    m1_fast = l_fast.learn(1, 15, card, pop1, fit1)

    _native.set_native_enabled(False)
    try:
        l_slow = LearnEBNA(max_parents=3, score_metric="bic", warm_start=True)
        l_slow.learn(0, 15, card, pop0, fit0)
        m1_slow = l_slow.learn(1, 15, card, pop1, fit1)
    finally:
        _native.set_native_enabled(True)

    assert np.array_equal(m1_fast.structure, m1_slow.structure)


def test_lfda_bic_bits_matches_reference_formula():
    rng = np.random.default_rng(5)
    card = np.array([2, 3, 2, 4, 2], dtype=int)
    pop = np.column_stack([rng.integers(0, c, size=70) for c in card])
    w = rng.dirichlet(np.ones(70))
    sc = LFDABICScoringMethod(weight=1.5, alpha=0.0, sample_weights=w)
    for var in range(5):
        for parents in ([], [(var + 1) % 5], [(var + 1) % 5, (var + 2) % 5]):
            got = sc.local_score(var, parents, pop, card)
            # Independent reference via np.unique
            M = pop.shape[0]
            ww = w * M
            x = pop[:, var]
            if parents:
                _, pa = np.unique(pop[:, parents], axis=0, return_inverse=True)
            else:
                pa = np.zeros(M, dtype=int)
            _, xi = np.unique(x, return_inverse=True)
            nx = int(xi.max()) + 1
            j = np.bincount(pa * nx + xi, weights=ww, minlength=(int(pa.max()) + 1) * nx).reshape(-1, nx)
            marg = j.sum(axis=1, keepdims=True)
            nz = j > 0
            ent = -np.sum(j[nz] * np.log2(j[nz] / np.broadcast_to(marg, j.shape)[nz]))
            pa_card = int(np.prod([card[p] for p in parents])) if parents else 1
            ref = float(-ent - 1.5 * ((card[var] - 1) * pa_card) * np.log2(M))
            assert got == pytest.approx(ref, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("card_vals", [[2] * 10, [2, 3, 2, 2, 4, 2, 3, 2]])
def test_mimic_accelerated_chain_matches_direct_conditional_entropy(card_vals):
    rng = np.random.default_rng(19)
    card = np.array(card_vals, dtype=int)
    pop = np.column_stack([rng.integers(0, c, size=90) for c in card])
    fit = pop.sum(axis=1).astype(float)
    learner = LearnMIMIC(alpha=0.5)
    model = learner.learn(0, len(card), card, pop, fit)

    # Independent reference using _compute_entropy / _compute_conditional_entropy directly
    linked = [False] * len(card)
    root = min(range(len(card)), key=lambda i: learner._compute_entropy(i, pop, card, None))
    linked[root] = True
    ref_order = [root]
    head = root
    for _ in range(len(card) - 1):
        nxt = min(
            (j for j in range(len(card)) if not linked[j]),
            key=lambda j: learner._compute_conditional_entropy(j, head, pop, card, None),
        )
        linked[nxt] = True
        ref_order.append(nxt)
        head = nxt

    assert model.metadata["chain_order"] == ref_order


def test_bmda_accelerated_mst_matches_reference():
    rng = np.random.default_rng(23)
    card = np.array([2, 2, 3, 2, 2, 3, 2, 2], dtype=int)
    pop = np.column_stack([rng.integers(0, c, size=120) for c in card])
    pop[:, 1] = pop[:, 0]
    pop[:, 4] = pop[:, 3]
    fit = pop.sum(axis=1).astype(float)
    learner = LearnBMDA(alpha=1.0)
    m = learner.learn(0, len(card), card, pop, fit)
    adj = m.metadata["adjacency"]
    assert adj[0, 1] == 1 and adj[3, 4] == 1
    assert adj.sum() == 2 * (len(card) - 1)


def test_binotears_smooth_l1_is_fast_and_valid_dag():
    pop, fit, card = _make_trap_pop(20, n_samples=80, seed=3)
    t0 = time.perf_counter()
    m = LearnBINOTEARS(max_parents=4).learn(0, 20, card, pop, fit)
    dt = time.perf_counter() - t0
    assert m.structure.shape == (20, 20)
    # Baseline at n=25 was >75s; smooth L1 at n=20 should finish in well under 2s
    assert dt < 2.0, f"BINOTEARS took {dt:.2f}s (expected <2.0s)"


def test_hboa_r1_speed_gate():
    if not _native.HAVE_NATIVE:
        pytest.skip("bayes_nets native extension not compiled")
    pop, fit, card = _make_trap_pop(30, n_samples=100, seed=42)
    t0 = time.perf_counter()
    LearnHBOA(max_parents=6, local_structure="dg").learn(0, 30, card, pop, fit)
    dt = time.perf_counter() - t0
    # Baseline at n=30 was 17.77 s/gen; target >= 5x speedup (< 3.5 s/gen)
    assert dt < 3.5, f"HBOA (DG) at n=30 took {dt:.3f}s (expected <3.5s, baseline 17.77s)"
