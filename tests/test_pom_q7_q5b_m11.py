"""Q7 (hold-out edge acceptance), Q5b (iterated Q5) and M11 (MK exact-block enumeration)."""
import numpy as np
import pytest

from pateda.pom import build_pom, make_problem, parse_tag, format_tag
from pateda.pom import mk as mk_mod
from pateda.pom.q1 import (fit_pair_model, holdout_rank_score, holdout_select_pairs,
                           omp_model, omp_residual_pairs)


def pairwise_function(n, pairs, w=1.5, lin=0.3, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, lin, n)

    def f(X):
        S = 2.0 * np.asarray(X, dtype=float) - 1.0
        out = S @ a
        for (u, v) in pairs:
            out = out + w * S[:, u] * S[:, v]
        return out
    return f


def archive(n, m, f, seed=0):
    X = np.random.default_rng(seed).integers(0, 2, (m, n))
    return X, f(X)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def test_fit_pair_model_recovers_an_exact_hamiltonian():
    n, pairs = 8, [(0, 1), (2, 5), (3, 7)]
    f = pairwise_function(n, pairs, w=2.0)
    X, F = archive(n, 200, f, seed=1)
    coup, singles, w0 = fit_pair_model(X, F, pairs)
    for p in pairs:
        assert coup[p] == pytest.approx(2.0, abs=0.05)
    S = 2.0 * X - 1.0
    np.testing.assert_allclose(w0 + S @ singles + sum(coup[p] * S[:, p[0]] * S[:, p[1]] for p in pairs), F, atol=0.05)


def test_holdout_score_rises_for_a_true_pair_and_not_for_a_null_pair():
    n, pairs = 10, [(1, 4)]
    X, F = archive(n, 300, pairwise_function(n, pairs, w=1.0), seed=2)
    folds = np.arange(len(F)) % 3
    base = holdout_rank_score(X, F, [], folds)
    s_true = holdout_rank_score(X, F, [(1, 4)], folds)
    assert s_true > base + 0.1
    assert holdout_rank_score(X, F, [(2, 6)], folds) < base + 0.02
    # Shift invariance: large constant offset must not break the ridge fit
    assert holdout_rank_score(X, F + 1e8, [(1, 4)], folds) == pytest.approx(s_true, abs=1e-6)


def test_holdout_selection_recovers_the_true_graph_without_a_threshold():
    n = 12
    true = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
    X, F = archive(n, 12 * n, pairwise_function(n, true, w=1.0), seed=3)
    sel, hist = holdout_select_pairs(X, F)
    assert set(sel) == set(true)
    assert all(b > a for a, b in zip(hist, hist[1:]))          # every acceptance raised the score


def test_holdout_selection_adds_nothing_to_an_additive_function():
    n = 12
    X, F = archive(n, 12 * n, pairwise_function(n, [], lin=1.0), seed=4)
    sel, _ = holdout_select_pairs(X, F)
    assert len(sel) <= 1


def test_holdout_selection_is_deterministic_and_respects_allowed_mask():
    n = 10
    X, F = archive(n, 10 * n, pairwise_function(n, [(0, 1), (2, 3)], w=1.2), seed=5)
    a, _ = holdout_select_pairs(X, F)
    b, _ = holdout_select_pairs(X, F)
    assert a == b
    allowed = np.ones((n, n), dtype=bool)
    allowed[0, 1] = allowed[1, 0] = False
    sel, _ = holdout_select_pairs(X, F, allowed=allowed)
    assert (0, 1) not in sel and (2, 3) in sel


def test_min_gain_trades_recall_for_precision():
    p = make_problem("nk3", 30)
    X = np.random.default_rng(0).integers(0, 2, (16 * 30, 30))
    F = np.array([p.fitness(x) for x in X])
    loose, _ = holdout_select_pairs(X, F, None, min_gain=0.0)
    strict, _ = holdout_select_pairs(X, F, None, min_gain=6e-3)
    assert len(loose) > len(strict)
    rec = lambda s: len(set(s) & p.true_edges) / len(p.true_edges)
    assert rec(loose) > rec(strict)


def test_residual_pairs_find_inter_block_couplings_only():
    n = 12
    blocks = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]
    rng = np.random.default_rng(6)

    def block_f(X, cross):
        S = 2.0 * X - 1.0
        out = np.zeros(len(X))
        for b in blocks:                                   # strong intra-block structure
            out += S[:, b[0]] * S[:, b[1]] + S[:, b[1]] * S[:, b[2]] + 0.5 * S[:, b[0]] * S[:, b[1]] * S[:, b[2]]
        for (u, v) in cross:
            out += 1.5 * S[:, u] * S[:, v]
        return out

    X = rng.integers(0, 2, (400, n))
    got = omp_residual_pairs(X, block_f(X, [(2, 3), (5, 6)]), blocks, thr=4.5)
    assert {(2, 3), (5, 6)} <= set(got)
    intra = {(a, b) for blk in blocks for a in blk for b in blk if a < b}
    assert not (set(got) & intra)                          # pairs inside a block are never candidates
    assert omp_residual_pairs(X, block_f(X, []), blocks, thr=4.5) == []
    # Variables omitted from `blocks` must remain valid candidates (not grouped together as -1)
    X2 = rng.integers(0, 2, (300, 8))
    S2 = 2.0 * X2 - 1.0
    F2 = S2[:, 0] * S2[:, 1] + 2.0 * S2[:, 4] * S2[:, 5]
    got2 = omp_residual_pairs(X2, F2, blocks=[[0, 1]], thr=4.5)
    assert (4, 5) in got2 and (0, 1) not in got2


# --------------------------------------------------------------------------- #
# Q7
# --------------------------------------------------------------------------- #
def test_q7_tag_grammar_and_defaults():
    cfg = parse_tag("pom-ALG.q7-HG.0.004")
    assert cfg.alg == "q7" and cfg.holdout_gain == 0.004
    assert parse_tag(format_tag(cfg)) == cfg
    assert parse_tag("pom-ALG.q7").holdout_gain == 0.002
    with pytest.raises(ValueError):
        parse_tag("pom-ALG.q7-HG.1.5")


@pytest.mark.parametrize("seed", [1, 2])
def test_q7_solves_trap5_and_reports_its_holdout_score(seed):
    p = make_problem("trap5", 30)
    r = build_pom("pom-ALG.q7", p, 60 * 30, seed).run()
    assert r["success"] and r["edge_precision"] >= 0.7
    assert r["holdout_accepted"] >= 1 and r["holdout_score"] is not None


def test_q7_only_replaces_the_edge_selection_of_q5():
    p = make_problem("ising", 36)
    a = build_pom("pom-ALG.q5", p, 40 * 36, 1).run()
    b = build_pom("pom-ALG.q7", p, 40 * 36, 1).run()
    assert a["success"] and b["success"] and b["edge_recall"] >= 0.95


# --------------------------------------------------------------------------- #
# Q5b
# --------------------------------------------------------------------------- #
def test_q5b_second_pass_adds_precise_inter_block_edges_on_nk3():
    p = make_problem("nk3", 30)
    o = build_pom("pom-ALG.q5b", p, 60 * 30, 1)
    r = o.run()
    assert r["passes"] >= 1
    assert set(o.pass_edges) <= set(o.soft)                # the new edges entered the soft graph
    if r["pass_edges"]:
        assert r["pass_edge_precision"] >= 0.8
    q5 = build_pom("pom-ALG.q5", p, 60 * 30, 1)
    q5.run()
    # identical discovery phase (same seed), so Q5b's graph can only add the second-pass edges
    assert r["edge_recall"] >= q5.edge_quality()["edge_recall"] - 0.15


def test_q5b_equals_q5_when_the_problem_is_solved_before_any_pass():
    p = make_problem("ising", 36)
    a = build_pom("pom-ALG.q5", p, 60 * 36, 2).run()
    b = build_pom("pom-ALG.q5b", p, 60 * 36, 2).run()
    assert b["passes"] == 0
    assert (a["success"], a["n_evals"], a["first_hit"]) == (b["success"], b["n_evals"], b["first_hit"])


def test_q5b_respects_the_pass_limits():
    from pateda.pom.q1 import Q5b
    p = make_problem("nk3", 30)
    o = build_pom("pom-ALG.q5b", p, 80 * 30, 3)
    o.run()
    assert o.passes <= Q5b.MAX_PASSES
    assert o.store.m <= 80 * 30


# --------------------------------------------------------------------------- #
# M11
# --------------------------------------------------------------------------- #
def test_m11_spends_a_quarter_at_most_on_the_unbiased_archive_and_stays_in_budget():
    p = make_problem("trap3", 30)
    cap = 20 * 30
    o = build_pom("pom-ALG.m11-RM.8", p, cap, 1)
    r = o.run()
    assert r["n_unbiased"] == len(o.u_idx) <= int(0.25 * cap)
    assert r["n_evals"] <= cap
    assert r["block_evals"] >= 1 and r["windows_done"] >= 1


def test_m11_windows_have_k_plus_one_variables_and_tile_the_sequence():
    p = make_problem("trap3", 30)
    o = build_pom("pom-ALG.m11", p, 40 * 30, 2)
    o.run()
    mem = o.cur
    L = max(1, mem.k) + 1
    for tiling in (0, 1):
        o.win_tiling = tiling
        wins = o.windows()
        assert wins and all(len(w) == L for w in wins)
        flat = [v for w in wins for v in w]
        assert len(flat) == len(set(flat))                  # windows are disjoint within a tiling


def test_m11_structure_is_remade_from_the_unbiased_rows_only(monkeypatch):
    seen = []
    orig = mk_mod.pair_mi

    def spy(X, w):
        seen.append(len(X))
        return orig(X, w)

    monkeypatch.setattr(mk_mod, "pair_mi", spy)
    p = make_problem("trap3", 30)
    o = build_pom("pom-ALG.m11", p, 30 * 30, 3)
    o.run()
    assert seen and all(m == len(o.u_idx) for m in seen)


def test_m11_enumerates_all_cells_of_a_window_in_the_incumbent_context():
    p = make_problem("trap3", 30)
    o = build_pom("pom-ALG.m11", p, 40 * 30, 4)
    o.start()
    o.refresh()                                            # fit the models so windows exist
    inc = o.store.incumbent
    before = o.store.m
    assert o.enumerate_window_step()
    window_evals = [i for i in range(before, o.store.m)]
    assert 1 <= len(window_evals) <= 2 ** (max(1, o.cur.k) + 1) - 1
    X = o.store.X[window_evals].astype(int)
    changed = np.flatnonzero((X != inc).any(axis=0))
    assert len(changed) <= max(1, o.cur.k) + 1             # only the window's variables differ from the incumbent


def test_m11_is_deterministic_for_a_fixed_seed():
    p = make_problem("trap3", 30)
    a = build_pom("pom-ALG.m11", p, 25 * 30, 5).run()
    b = build_pom("pom-ALG.m11", p, 25 * 30, 5).run()
    assert (a["best_f"], a["n_evals"], a["block_evals"]) == (b["best_f"], b["n_evals"], b["block_evals"])


def test_m11_tiny_n_terminates_and_stops_on_optimum():
    p4 = make_problem("onemax", 4)
    r = build_pom("pom-ALG.m11", p4, 100, 1).run()
    assert r["success"] and r["n_evals"] <= 16
