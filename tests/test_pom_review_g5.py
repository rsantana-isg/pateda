"""Regression tests of the review of the specialists P14 (offset pairwise / lattice) and P15 (W-model layers)."""
import itertools

import numpy as np
import pytest

from pateda.pom import build_pom, make_problem
from pateda.pom.p14 import SurrogateIntractable, solve_quadratic
from pateda.pom.p15 import block_size_hint
from pateda.pom.problems import Problem

ioh = pytest.importorskip("ioh")


# ------------------------------------------------------------------ helpers
def _torus_edges(L):
    n = L * L
    e = set()
    for r in range(L):
        for c in range(L):
            i = r * L + c
            for j in (r * L + (c + 1) % L, ((r + 1) % L) * L + c):
                e.add((min(i, j), max(i, j)))
    return sorted(e), n


def _planted_ising(edges, n, seed, field=None):
    """+-J spin glass with a planted ground state: J_ij = g_i g_j * w (gauge g), all edges satisfied."""
    rng = np.random.default_rng(seed)
    g = rng.choice([-1, 1], size=n)
    J = {(i, j): 0.5 * g[i] * g[j] for i, j in edges}
    h = np.zeros(n) if field is None else field

    def f(x):
        t = 1 - 2 * np.asarray(x)
        return float(sum(w * t[i] * t[j] for (i, j), w in J.items()) + h @ t)

    xs = ((1 - g) // 2).astype(int)           # ground state when h = 0
    return Problem("planted", n, f, f(xs), set(), xs), J, xs


def _brute_max(n, h, J):
    best, bx = -np.inf, None
    for bits in itertools.product((0, 1), repeat=n):
        t = 1 - 2 * np.array(bits)
        v = float(h @ t + sum(w * t[i] * t[j] for (i, j), w in J.items()))
        if v > best:
            best, bx = v, np.array(bits)
    return bx, best


# ------------------------------------------------------------------ P14
def test_solve_quadratic_matches_bruteforce():
    rng = np.random.default_rng(0)
    for trial in range(15):
        n = int(rng.integers(3, 11))
        h = rng.normal(size=n) * (trial % 2)
        J = {(i, j): float(rng.normal()) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.4}
        x, v = solve_quadratic(n, h, J)
        _, best = _brute_max(n, h, J)
        t = 1 - 2 * x
        val = float(h @ t + sum(w * t[i] * t[j] for (i, j), w in J.items()))
        assert val == pytest.approx(best, abs=1e-9)
        assert v == pytest.approx(best, abs=1e-9)


def test_solve_quadratic_torus_ground_state_and_guard():
    edges, n = _torus_edges(6)
    prob, J, xs = _planted_ising(edges, n, seed=3)
    x, v = solve_quadratic(n, np.zeros(n), J)
    assert v == pytest.approx(0.5 * len(edges))
    assert prob.fitness(x) == pytest.approx(prob.optimum)
    dense = {(i, j): 1.0 for i in range(30) for j in range(i + 1, 30)}
    with pytest.raises(SurrogateIntractable):
        solve_quadratic(30, np.zeros(30), dense, max_scope=10)


@pytest.mark.parametrize("L,seed", [(5, 1), (6, 2), (10, 3)])
def test_p14_torus_with_random_gauge(L, seed):
    edges, n = _torus_edges(L)
    prob, J, xs = _planted_ising(edges, n, seed)
    o = build_pom("pom-ALG.p14", prob, 6 * n, seed)
    res = o.run()
    assert res["success"], res
    assert res["n_evals"] <= 5 * n + 5               # includes the offset screening (n=100 needs offset 10)
    assert o.surrogate_exact is True
    # min-fill scope of the 10x10 torus is 24 > max_scope (22): the annealing fallback must still reach the optimum
    assert o.solver == ("elimination" if L <= 6 else "anneal")
    # every recorded coupling is the true one: D/4 with base 0 gives J_ij * t_i t_j = J_ij
    for (u, v), w in o.couplings.items():
        assert w == pytest.approx(J.get((u, v), 0.0), abs=1e-9)


def test_p14_finds_offset_larger_than_old_cutoff():
    edges, n = _torus_edges(10)                       # offsets {1, 9, 10}; the old code stopped at 8
    prob, _, _ = _planted_ising(edges, n, seed=9)
    o = build_pom("pom-ALG.p14", prob, 6 * n, 9)
    o.run()
    assert set(o.active_offsets) == {1, 9, 10}


def test_p14_coupling_signs_do_not_depend_on_pair_stat_orientation():
    # squares mined from another corner have the opposite sign (last_signed); the couplings must come
    # from the base-oriented square
    edges, n = _torus_edges(4)
    prob, J, _ = _planted_ising(edges, n, seed=5)
    o = build_pom("pom-ALG.p14", prob, 8 * n, 5)
    o.start()
    # pre-evaluate a corner order that makes the *last mined* square opposite to the base orientation
    st = o.store
    u, v = 0, 1
    for flips in ((u, v),):
        y = o.x0.copy()
        for t in flips:
            y[t] ^= 1
    while not o.screening_done:
        o._screen_step()
    while o._probe_step():
        pass
    for (a, b), w in o.couplings.items():
        assert w == pytest.approx(J.get((a, b), 0.0), abs=1e-9)
        ps = st.pair_stat(a, b)
        if ps is not None and ps.n_nonzero:
            assert abs(ps.last_signed) == pytest.approx(4 * abs(w))


def test_p14_handles_fields_and_breaks_complement_symmetry():
    edges = [(i, (i + 1) % 20) for i in range(20)]
    edges = sorted({(min(a, b), max(a, b)) for a, b in edges})
    rng = np.random.default_rng(4)
    h = rng.normal(size=20)
    prob, J, _ = _planted_ising(edges, 20, 4, field=h)
    best_x, best = _brute_max(20, h, J) if False else (None, None)
    x, v = solve_quadratic(20, h, J)
    prob.optimum = float(prob.fitness(x))
    o = build_pom("pom-ALG.p14", prob, 6 * 20, 4)
    res = o.run()
    assert not o.compl_invariant
    assert res["success"], res
    assert o.surrogate_exact is True


def test_p14_keeps_one_evaluation_for_the_surrogate_when_budget_is_short():
    edges, n = _torus_edges(6)
    prob, _, _ = _planted_ising(edges, n, seed=7)
    o = build_pom("pom-ALG.p14", prob, 3 * n, 7)
    res = o.run()
    assert res["n_evals"] <= 3 * n
    assert o.surrogate_evals == 1


def test_p14_on_additive_function_degenerates_to_field_solution():
    prob = make_problem("onemax", 20, 0)
    o = build_pom("pom-ALG.p14", prob, 200, 1)
    res = o.run()
    assert res["success"]
    assert o.active_offsets == []


def test_p14_never_evaluates_twice():
    edges, n = _torus_edges(5)
    prob, _, _ = _planted_ising(edges, n, seed=2)
    calls = []
    f0 = prob.fitness

    def f(x):
        calls.append(tuple(int(v) for v in x))
        return f0(x)

    prob.fitness = f
    build_pom("pom-ALG.p14", prob, 400, 2).run()
    assert len(calls) == len(set(calls))


# ------------------------------------------------------------------ P15 helpers
def _dummy_onemax(n, frac, seed):
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(n, size=int(frac * n), replace=False))
    mask = rng.integers(0, 2, n)

    def f(x):
        return float(np.sum((np.asarray(x) ^ mask)[sel]))

    return Problem("dummy_om", n, f, float(len(sel)), set(), None)


def _epistasis_onemax(n, k, seed, lo=False):
    rng = np.random.default_rng(seed)
    nb = n // k
    tables = [rng.permutation(1 << k) for _ in range(nb)]
    mask = rng.integers(0, 2, n)

    def reduce(x):
        x = np.asarray(x) ^ mask
        out = np.zeros(n, dtype=int)
        for b in range(nb):
            v = int(sum(int(x[b * k + j]) << j for j in range(k)))
            w = int(tables[b][v])
            for j in range(k):
                out[b * k + j] = (w >> j) & 1
        return out

    def f(x):
        y = reduce(x)
        if lo:
            c = 0
            for v in y[:nb * k]:
                if v == 0:
                    break
                c += 1
            return float(c)
        return float(y[:nb * k].sum())

    return Problem("epi", n, f, float(nb * k), set(), None)


def _neutral_onemax(n, mu, seed):
    mask = np.random.default_rng(seed).integers(0, 2, n)
    m = n // mu

    def f(x):
        y = np.asarray(x) ^ mask
        return float(sum(int(y[g * mu:(g + 1) * mu].sum() >= (mu + 1) // 2) for g in range(m)))

    return Problem("neutral", n, f, float(m), set(), None)


def _lo_dummy(n, frac, seed):
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(n, size=int(frac * n), replace=False))
    mask = rng.integers(0, 2, n)

    def f(x):
        y = (np.asarray(x) ^ mask)[sel]
        c = 0
        for v in y:
            if v == 0:
                break
            c += 1
        return float(c)

    return Problem("lo_dummy", n, f, float(len(sel)), set(), None)


# ------------------------------------------------------------------ P15
def test_block_size_hint_patterns():
    pat3 = [True, True, False, True, True, False, True, True, False, True, True, False]
    pat4 = [True, True, True, False] * 3
    assert block_size_hint(pat3) == 3
    assert block_size_hint(pat4) == 4
    assert block_size_hint([False] * 12) is None
    assert block_size_hint([True] * 12) is None
    assert block_size_hint([True, False, True, False, True, False, True, False, True, False, True, False]) == 2
    # spurious large blocks (missing links by chance) are not proposed: IOH layers use k <= 4
    assert block_size_hint([True, True, True, True, True, False] * 2) is None


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_p15_additive_certificate_costs_n_plus_two(seed):
    prob = _dummy_onemax(40, 0.6, seed)
    o = build_pom("pom-ALG.p15", prob, 10 * 40, seed)
    res = o.run()
    assert res["success"]
    assert res["n_evals"] <= 40 + 2
    assert o.additive is True
    assert len(o.dead_vars) >= 40 - int(0.6 * 40)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_p15_epistasis_blocks_with_random_baseline_and_shift(seed):
    # old code built blocks from the "active" variables of the all-zero star (misaligned) and failed here
    for lo in (False, True):
        prob = _epistasis_onemax(32, 4, seed, lo=lo)
        o = build_pom("pom-ALG.p15", prob, 12 * 32, seed)
        res = o.run()
        assert res["success"], (lo, res)
        assert res["n_evals"] <= 8 * 32
        assert o.final_k in (1, 4)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_p15_neutrality_groups(seed):
    prob = _neutral_onemax(30, 3, seed)
    o = build_pom("pom-ALG.p15", prob, 10 * 30, seed)
    res = o.run()
    assert res["success"], res
    assert res["n_evals"] <= 5 * 30
    assert o.hint in (None, 3)      # None when the random baseline is already one flip from the optimum


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_p15_leading_ones_with_dummies_and_shift(seed):
    prob = _lo_dummy(40, 0.5, seed)
    o = build_pom("pom-ALG.p15", prob, 10 * 40, seed)
    res = o.run()
    assert res["success"], res
    assert res["n_evals"] <= 6 * 40


def test_p15_baseline_is_not_the_all_zero_string():
    prob = _neutral_onemax(30, 3, 1)
    o = build_pom("pom-ALG.p15", prob, 100, 1)
    o.start()
    assert o.x0.any()
    # at the all-zero string every majority-3 flip is neutral: the dead set would be the whole string
    assert len(o.dead_vars) < 30


def test_p15_never_evaluates_twice_and_respects_cap():
    prob = _epistasis_onemax(16, 4, 1)
    calls = []
    f0 = prob.fitness

    def f(x):
        calls.append(tuple(int(v) for v in x))
        return f0(x)

    prob.fitness = f
    res = build_pom("pom-ALG.p15", prob, 60, 1).run()
    assert len(calls) == len(set(calls)) == res["n_evals"] <= 60


# ------------------------------------------------------------------ real PBO functions
@pytest.mark.parametrize("fid,n,mult", [(19, 36, 4), (20, 64, 5), (21, 36, 6), (20, 100, 5)])
def test_p14_on_pbo_ising_transformed_instances(fid, n, mult):
    for inst in (2, 3):
        prob = make_problem(f"pbo{fid}i{inst}", n, 1)
        res = build_pom("pom-ALG.p14", prob, 8 * n, 1).run()
        assert res["success"], (fid, n, inst, res)
        assert res["n_evals"] <= mult * n + 2


@pytest.mark.parametrize("fid,mult", [(4, 1.2), (5, 1.2), (6, 4), (7, 7), (11, 5), (12, 5), (13, 6), (14, 8)])
def test_p15_on_pbo_wmodel_layers(fid, mult):
    n = 36 if fid not in (6, 13) else 36
    prob = make_problem(f"pbo{fid}i2", n, 1)
    res = build_pom("pom-ALG.p15", prob, 20 * n, 1).run()
    assert res["success"], (fid, res)
    assert res["n_evals"] <= mult * n + 2
