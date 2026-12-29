"""Tests of the MN-EDA (Kikuchi) variant of rtr+hyb50w (learner=kikuchi)."""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from pateda.algorithms.jts import build_jts, format_tag, parse_tag  # noqa: E402
from pateda.learning.mnkikuchi import LearnKikuchi  # noqa: E402
from pateda.sampling import kikuchi_hybrid as kh  # noqa: E402
from pateda.sampling.kikuchi import SampleKikuchi, kikuchi_logscore  # noqa: E402
from pateda.sampling.partial import SampleDifferentCliquePartial  # noqa: E402

TAG = "jts-L.kikuchi-A.0.01-S.hyb-K.1-M.none-R.rts-W.prop-RHO.0.5-AL.0-FA.worst"


def correlated_data(n_rows, blocks, rng, noise=0.1):
    """independent blocks; inside a block all bits copy a common bit (flipped with prob ``noise``)."""
    cols = []
    for b in blocks:
        base = rng.integers(0, 2, n_rows)
        for _ in range(b):
            cols.append(np.where(rng.random(n_rows) < noise, 1 - base, base))
    return np.column_stack(cols).astype(int)


def learn(data, alpha=1e-4, neigh=9):
    n = data.shape[1]
    return LearnKikuchi(alpha=alpha, max_neighbors=neigh).learn(0, n, np.full(n, 2), data, np.zeros(len(data)))


# ----------------------------------------------------------------------------------------- tag / config
def test_tag_roundtrip_and_defaults():
    c = parse_tag(TAG)
    assert c.learner == "kikuchi" and c.kik_gs == 10 and c.kik_alpha == 0.75 and c.kik_neigh == 9 and c.kik_reg == "all"
    assert parse_tag(format_tag(c)) == c
    assert "KIG" not in format_tag(c)
    c2 = parse_tag(TAG + "-KIG.5-KIA.0.05-KIN.6-KIR.max")
    assert (c2.kik_gs, c2.kik_alpha, c2.kik_neigh, c2.kik_reg) == (5, 0.05, 6, "max")
    assert parse_tag(format_tag(c2)) == c2


@pytest.mark.parametrize("bad", ["jts-L.kikuchi-S.part-M.none-R.rts", "jts-L.kikuchi-S.hyb-M.single-R.rts",
                                 "jts-L.kikuchi-S.hyb-M.none-R.por", "jts-L.kikuchi-S.hyb-M.none-R.rts-BHC.A",
                                 "jts-L.kikuchi-S.hyb-M.none-R.rts-ACC.0.5", "jts-L.kikuchi-S.hyb-M.none-R.rts-KIR.zzz"])
def test_invalid_kikuchi_configs(bad):
    with pytest.raises(ValueError):
        parse_tag(bad)


# ----------------------------------------------------------------------------------------- Gibbs
def test_fast_gibbs_identical_to_mn_eda_sampler():
    rng = np.random.default_rng(1)
    data = correlated_data(400, [3, 4, 3, 2], rng)
    model = learn(data, alpha=0.75)
    start = data[:50]
    a = kh.gibbs_sweeps(model, np.full(12, 2), start, 4, np.random.default_rng(7))
    b = SampleKikuchi(n_samples=50, n_iterations=4).sample(12, model, np.full(12, 2), rng=np.random.default_rng(7), init_pop=start)
    assert np.array_equal(a, b)


def test_gibbs_converges_to_normalised_kikuchi_distribution():
    rng = np.random.default_rng(2)
    data = correlated_data(3000, [3, 3], rng, noise=0.15)
    n = data.shape[1]
    model = learn(data, alpha=0.75, neigh=3)
    states = np.array(list(itertools.product([0, 1], repeat=n)))
    lk = kikuchi_logscore(model, states, np.full(n, 2))
    p = np.exp(lk - lk.max())
    p /= p.sum()
    out = kh.gibbs_sweeps(model, np.full(n, 2), rng.integers(0, 2, (40000, n)), 30, np.random.default_rng(3))
    idx = out @ (2 ** np.arange(n)[::-1])
    freq = np.bincount(idx, minlength=2 ** n) / len(out)
    order = states @ (2 ** np.arange(n)[::-1])
    assert np.abs(freq[order] - p).max() < 0.012
    assert np.abs(freq[order] - p).sum() < 0.08


def test_gibbs_sweeps_start_from_given_rows():
    rng = np.random.default_rng(4)
    data = correlated_data(300, [5, 5], rng)
    model = learn(data)
    start = np.zeros((100, 10), dtype=int)
    one = kh.gibbs_sweeps(model, np.full(10, 2), start, 1, np.random.default_rng(1))
    assert (one != start).any() and not np.array_equal(one, kh.gibbs_sweeps(model, np.full(10, 2), start, 10, np.random.default_rng(1)))
    # zero sweeps leave the solutions untouched
    assert np.array_equal(kh.gibbs_sweeps(model, np.full(10, 2), start, 0, np.random.default_rng(1)), start)


# ----------------------------------------------------------------------------------------- partial sampling
def test_partial_changes_exactly_one_region_to_a_different_configuration():
    rng = np.random.default_rng(5)
    data = correlated_data(500, [3, 4, 3], rng)
    model = learn(data, alpha=0.75)
    regs = [set(int(v) for v in r) for r in model.structure]
    s = kh.SampleKikuchiPartial(n_samples=500, clique_selection="inv", forbid_current=True)
    pop = data[rng.integers(0, 500, 500)]
    out = s.sample(10, model, np.full(10, 2), aux_pop=pop, rng=np.random.default_rng(1), n_samples=500)
    for a, b in zip(pop, out):
        diff = set(np.flatnonzero(a != b))
        assert diff, "the configuration of the chosen region must change"
        assert any(diff <= r for r in regs), "changes must lie inside one region"


def test_partial_region_choice_follows_entropy_rule_and_configuration_follows_marginal():
    rng = np.random.default_rng(6)
    # block A (vars 0-1): almost deterministic (low entropy); block B (vars 2-3): uniform inside (high entropy), independent
    a = rng.integers(0, 2, 6000)
    A0 = np.where(rng.random(6000) < 0.02, 1 - a, a)
    B = rng.integers(0, 2, (6000, 2))
    data = np.column_stack([a, A0, B])
    model = learn(data, alpha=1e-6, neigh=3)
    regs = [tuple(int(v) for v in r) for r in model.structure]
    assert set(regs) >= {(0, 1)}
    probs = [np.asarray(t) / np.sum(t) for t in model.parameters]
    card = np.full(4, 2)
    sel = SampleDifferentCliquePartial._compute_clique_selection_probs([np.array(r) for r in regs], probs, card, "inv_entropy")
    s = kh.SampleKikuchiPartial(n_samples=20000, clique_selection="inv", forbid_current=True)
    pop = np.zeros((20000, 4), dtype=int)
    out = s.sample(4, model, card, aux_pop=pop, rng=np.random.default_rng(2), n_samples=20000)
    i01 = regs.index((0, 1))
    changed01 = ((out[:, 0] != 0) | (out[:, 1] != 0)) & (out[:, 2] == 0) & (out[:, 3] == 0)
    # rows where only block A changed are exactly those where the (0,1) region was chosen (its configs are all != 00)
    assert abs(changed01.mean() - sel[i01]) < 0.02
    # given (0,1) was chosen from current 00, the new configuration follows p(x_R) restricted to the 3 other configurations
    p = probs[i01]
    acc = np.array([1, 2])
    idx = out[changed01][:, :2] @ acc
    freq = np.bincount(idx, minlength=4)[1:] / changed01.sum()
    assert np.abs(freq - p[1:] / p[1:].sum()).max() < 0.02


def test_partial_max_option_only_changes_maximal_regions():
    rng = np.random.default_rng(8)
    data = correlated_data(600, [4, 4, 4], rng)
    model = learn(data, alpha=0.75)
    regs = [set(int(v) for v in r) for r in model.structure]
    maxi = [r for r in regs if not any(r < o for o in regs)]
    s = kh.SampleKikuchiPartial(n_samples=800, forbid_current=True, regions="max")
    pop = data[rng.integers(0, 600, 800)]
    out = s.sample(12, model, np.full(12, 2), aux_pop=pop, rng=np.random.default_rng(1), n_samples=800)
    for a, b in zip(pop, out):
        assert any(set(np.flatnonzero(a != b)) <= r for r in maxi)


# ----------------------------------------------------------------------------------------- hybrid
def test_hybrid_slots_start_points_and_counts(monkeypatch):
    rng = np.random.default_rng(9)
    data = correlated_data(200, [5, 5], rng)
    model = learn(data)
    seen = {}
    real = kh.gibbs_sweeps

    def spy(model_, card, start, n_sweeps, rng_, random_order=True):
        seen["start"], seen["sweeps"] = start.copy(), n_sweeps
        return real(model_, card, start, n_sweeps, rng_, random_order)
    monkeypatch.setattr(kh, "gibbs_sweeps", spy)
    pop = data[:100]
    fit = rng.random(100)
    bridge = kh.JTSBridge()
    h = kh.SampleKikuchiHybrid(kh.SampleKikuchiPartial(n_samples=100), 100, rho=0.5, n_sweeps=10, full_at="worst", bridge=bridge)
    out = h.sample(10, model, np.full(10, 2), aux_pop=pop, aux_fitness=fit, rng=np.random.default_rng(1))
    assert out.shape == (100, 10)
    worst = np.sort(np.argsort(fit, kind="stable")[:50])
    assert np.array_equal(bridge.full_idx, worst)                       # full rows in the 50 worst slots
    assert np.array_equal(seen["start"], pop[worst]) and seen["sweeps"] == 10   # chains start from the slot's solution
    rest = np.setdiff1d(np.arange(100), worst)
    assert (out[rest] != pop[rest]).any(axis=1).all()                   # partial rows differ from their parent


# ----------------------------------------------------------------------------------------- end to end
def test_end_to_end_cap_reproducibility_and_trace():
    calls = []

    def f(x):
        calls.append(1)
        return float(np.sum(x))
    runs = []
    for _ in range(2):
        calls.clear()
        a = build_jts(TAG, 16, f, 160, cap_evals=160 * 20, seed=3)
        a.run(verbose=False)
        runs.append((len(calls), [t["best"] for t in a.bridge.trace]))
    assert runs[0] == runs[1]                                           # reproducible
    assert runs[0][0] <= 160 * 20
    t = a.bridge.trace[-1]
    assert t["n_mpc"] == 0 and t["rho"] == 0.5
    assert "n_regions" in a.bridge.learn_trace[-1] and a.bridge.learn_trace[-1]["n_edges"] > 0


def test_end_to_end_solves_onemax_and_runs_with_archive_init_and_options():
    f = lambda x: float(np.sum(x))
    a = build_jts(TAG, 20, f, 200, cap_evals=200 * 60, seed=1)
    a.run(verbose=False)
    assert max(t["best"] for t in a.bridge.trace) == 20
    for extra in ("-INIT.arch", "-KIR.max", "-KIG.2", "-CS.uniform"):
        b = build_jts(TAG + extra, 12, f, 120, cap_evals=120 * 5, seed=1)
        b.run(verbose=False)
        assert b.generation >= 5


def test_other_jts_variants_unchanged():
    base = "jts-L.probe_mpc-A.0.01-S.hyb-K.1-M.single-R.rts-W.prop-RHO.0.5-AL.0-FA.worst"
    f = lambda x: float(np.sum(x))
    a = build_jts(base, 16, f, 160, cap_evals=160 * 6, seed=1)
    a.run(verbose=False)
    assert a.generation >= 5


def test_tag_selection_names_map_to_entropy_modes():
    assert kh.SampleKikuchiPartial(clique_selection="inv").clique_selection == "inv_entropy"
    assert kh.SampleKikuchiPartial(clique_selection="entropy").clique_selection == "entropy"
    assert kh.SampleKikuchiPartial(clique_selection="uniform").clique_selection == "uniform"


# ----------------------------------------------------------------------------------------- graph learners
from pateda.learning.mnkikuchi import GRAPH_LEARNERS, counting_numbers_valid  # noqa: E402


@pytest.mark.parametrize("graph", GRAPH_LEARNERS)
def test_every_graph_learner_gives_a_valid_kikuchi_model_that_finds_the_blocks(graph):
    rng = np.random.default_rng(11)
    data = correlated_data(600, [4] * 8, rng, noise=0.1)
    n = data.shape[1]
    kw = {"alpha": 0.01} if graph == "chi" else {}
    model = LearnKikuchi(graph=graph, screen_seed=1, **kw).learn(0, n, np.full(n, 2), data, np.zeros(len(data)))
    regs = [tuple(int(v) for v in r) for r in model.structure]
    assert counting_numbers_valid(regs, list(model.metadata["counting_numbers"]), n)
    assert set(v for r in regs for v in r) == set(range(n))
    pairs = {p for r in regs for p in itertools.combinations(sorted(r), 2)}
    true = {(a, b) for a in range(n) for b in range(a + 1, n) if a // 4 == b // 4}
    assert len(pairs & true) / len(true) >= 0.9, (graph, len(pairs & true), len(true))
    # and the model is usable by the Gibbs sampler
    out = kh.gibbs_sweeps(model, np.full(n, 2), data[:20], 2, np.random.default_rng(0))
    assert out.shape == (20, n)


def test_stricter_chi_square_level_gives_fewer_edges_and_ktree_has_width_k():
    rng = np.random.default_rng(12)
    data = rng.integers(0, 2, (300, 30))                                # no dependencies at all
    edges = []
    for a in (0.75, 0.05, 0.001):
        m = LearnKikuchi(alpha=a, max_neighbors=29).learn(0, 30, np.full(30, 2), data, np.zeros(300))
        edges.append(len({p for r in m.structure for p in itertools.combinations(sorted(map(int, r)), 2)}))
    assert edges[0] > edges[1] > edges[2]
    mk = LearnKikuchi(graph="ktree", k=5).learn(0, 30, np.full(30, 2), data, np.zeros(300))
    assert max(len(r) for r in mk.structure) == 6                       # (k+1)-cliques


def test_new_tag_keys_roundtrip_and_validate():
    c = parse_tag(TAG + "-KIS.gtest-KIC.fdr_bh-KIA.0.05-T.6")
    assert (c.kik_graph, c.kik_corr, c.kik_alpha, c.tw_k) == ("gtest", "fdr_bh", 0.05, 6)
    assert parse_tag(format_tag(c)) == c
    for bad in ("-KIS.nope", "-KIC.bad"):
        with pytest.raises(ValueError):
            parse_tag(TAG + bad)


@pytest.mark.parametrize("extra", ["-KIS.gtest", "-KIS.apknn", "-KIS.ktree-T.4", "-KIS.sk_rand", "-KIS.mi-KIN.3", "-KIA.0.05-KIC.fdr_bh"])
def test_end_to_end_with_each_graph_family(extra):
    f = lambda x: float(np.sum(x))
    a = build_jts(TAG + extra, 16, f, 160, cap_evals=160 * 12, seed=2)
    a.run(verbose=False)
    assert a.generation >= 12 and a.bridge.learn_trace[-1]["n_edges"] >= 0


def test_scaled_prior_shrinks_less_for_big_regions_and_is_a_valid_tag():
    rng = np.random.default_rng(13)
    data = correlated_data(300, [9, 9], rng, noise=0.05)
    n = data.shape[1]
    mu = LearnKikuchi(graph="ktree", k=8, prior="unit").learn(0, n, np.full(n, 2), data, np.zeros(300))
    ms = LearnKikuchi(graph="ktree", k=8, prior="scaled").learn(0, n, np.full(n, 2), data, np.zeros(300))
    big = [i for i, r in enumerate(mu.structure) if len(r) == 9][0]
    assert np.allclose(np.sum(ms.parameters[big]), 1.0) and np.min(ms.parameters[big]) > 0
    assert np.max(ms.parameters[big]) > np.max(mu.parameters[big])        # sharper: less prior mass on the 512 cells
    c = parse_tag(TAG + "-KIL.scaled")
    assert c.kik_prior == "scaled" and parse_tag(format_tag(c)) == c
    with pytest.raises(ValueError):
        parse_tag(TAG + "-KIL.bad")


def test_decode_cache_is_bounded_and_bridge_publishes_model_and_selected_population():
    f = lambda x: float(np.sum(x))
    a = build_jts(TAG, 16, f, 160, cap_evals=160 * 8, seed=1)
    a.run(verbose=False)
    part = a.cfg and a._eda.components.sampling.partial
    assert len(part._decode_cache) <= 64                                  # keyed by (acc, n_cfg), not by the model object
    assert a.bridge.model_ref is not None and a.bridge.sel_pop is not None and a.bridge.sel_pop.shape[1] == 16
