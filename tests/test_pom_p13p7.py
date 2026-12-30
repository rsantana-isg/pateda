"""P13 + P7 composition: frontier block completion for LeadingOnes + epistasis (Phase 1b, §4.5)."""
import numpy as np
import pytest

from pateda.pom import build_pom, make_problem
from pateda.pom.problems import Problem


def lo_epistasis(n, k=4, seed=0, scramble_values=False):
    """LeadingOnes of a string whose aligned k-windows are mapped through a random bijection
    (the W-model epistasis layer); optionally with a scrambled value scale (ruggedness-like)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(2 ** k)
    pw = 2 ** np.arange(k)
    vmap = rng.permutation(n + 1).astype(float) if scramble_values else None

    def f(x):
        X = np.asarray(x, dtype=int).reshape(-1, k)
        bits = ((perm[X @ pw][:, None] >> np.arange(k)) & 1).ravel()
        z = np.flatnonzero(bits == 0)
        v = n if len(z) == 0 else int(z[0])
        return float(vmap[v]) if vmap is not None else float(v)

    opt = float(vmap[n]) if vmap is not None else float(n)
    return Problem(f"lo_epi{k}", n, f, opt, set(), None)


def leading_ones(n):
    def f(x):
        z = np.flatnonzero(np.asarray(x) == 0)
        return float(n if len(z) == 0 else z[0])
    return Problem("leadingones", n, f, float(n), set(), np.ones(n, dtype=int))


def run(tag, p, seed, mult=40):
    return build_pom(tag, p, mult * p.n, seed).run()


@pytest.mark.parametrize("n,k", [(32, 4), (64, 4), (36, 3), (40, 2)])
def test_solves_epistasis_where_p13_fails(n, k):
    p = lo_epistasis(n, k, seed=3)
    for s in range(1, 4):
        r = run(f"pom-ALG.p13p7-MBS.{k}", p, s)
        assert r["success"], (n, k, s)
        assert r["n_evals"] <= ((2 ** k - 1) * n / k) * 1.4 + 3 * n      # about (2^k - 1) evals per window
        assert r["block_ok"] is not False                  # None: the optimum was reached mid-block-mode
    if k >= 3:                                                           # 2-bit epistasis is mild enough for P13
        assert not run("pom-ALG.p13", p, 1)["success"]                   # the baseline limitation
        assert run(f"pom-ALG.p13p7-MBS.{k}", p, 1)["mode"] == "block"


def test_default_block_size_is_four():
    r = run("pom-ALG.p13p7", lo_epistasis(32, 4), 1)
    assert r["block_k"] == 4 and r["success"] and r["windows_completed"] >= 1


@pytest.mark.parametrize("n", [20, 40])
def test_pure_leading_ones_is_unchanged(n):
    p = leading_ones(n)
    a, b = run("pom-ALG.p13", p, 5), run("pom-ALG.p13p7", p, 5)
    assert a["success"] and b["success"] and a["n_evals"] == b["n_evals"]


def test_refuted_block_hypothesis_falls_back_without_crash():
    """Halving the value scale breaks ``f // k`` as the frontier window: block mode must flag the
    hypothesis as refuted and hand over to the equality mode (no crash, budget respected)."""
    base = lo_epistasis(32, 4, seed=1)
    p = Problem("lo_epi_half", 32, lambda x: 0.5 * base.fitness(x), 0.5 * base.optimum, set(), None)
    r = run("pom-ALG.p13p7", p, 1, mult=20)
    assert r["n_evals"] <= 20 * 32
    assert r["block_mode_entered"] and r["block_ok"] is False and r["mode"] == "eq"


def test_scrambled_value_scale_does_not_crash():
    p = lo_epistasis(32, 4, seed=1, scramble_values=True)
    r = run("pom-ALG.p13p7", p, 1, mult=20)
    assert 0 < r["n_evals"] <= 20 * 32            # (a scrambled scale has no meaningful optimum)


def test_cost_is_bounded_by_windows_times_cells():
    n, k = 64, 4
    r = run("pom-ALG.p13p7", lo_epistasis(n, k, seed=2), 2)
    assert r["success"] and r["block_evals"] <= (n // k) * (2 ** k - 1)


def test_solves_the_real_pbo_f14():
    pytest.importorskip("ioh")
    for n in (32, 64):
        p = make_problem("pbo14", n)
        for s in (1, 2, 3):
            r = run("pom-ALG.p13p7", p, s)
            assert r["success"] and r["n_evals"] <= 8 * n


def test_negative_and_out_of_range_scales_refute_block_mode_and_fall_back_to_eq():
    # Negative fitness must not trigger negative-index slicing or IndexError
    base = lo_epistasis(32, 4, seed=3)
    neg = Problem("neg_lo_epi", 32, lambda x: base.fitness(x) - 64.0, -32.0, set(), None)
    r_neg = run("pom-ALG.p13p7", neg, 1, mult=10)
    assert r_neg["block_mode_entered"] and r_neg["block_ok"] is False and r_neg["mode"] == "eq"

    # Fitness > n on non-monotone LeadingOnes must refute block mode and let eq mode solve it
    n = 20
    rng = np.random.default_rng(7)
    vmap = np.empty(n + 1, dtype=float)
    vmap[:n] = 1000.0 + rng.permutation(n)
    vmap[n] = 1000.0 + n
    vmap[0], vmap[1], vmap[2] = 1005.0, 1002.0, 1015.0

    def f_big(x):
        z = np.flatnonzero(np.asarray(x) == 0)
        return float(vmap[n if len(z) == 0 else int(z[0])])

    p_big = Problem("big_f16", n, f_big, float(vmap[n]), set(), np.ones(n, dtype=int))
    r_big = build_pom("pom-ALG.p13p7", p_big, 500, 2).run()
    assert r_big["success"] and r_big["block_ok"] is False and r_big["mode"] == "eq"

    # Zero budget must not raise AttributeError in extra()
    r0 = build_pom("pom-ALG.p13p7", base, 0, 1).run()
    assert r0["n_evals"] == 0 and r0["block_k"] == 4


def test_non_divisible_n_and_cached_window_winner():
    """n=30, k=4 has a 2-bit tail window and seed=4 caches a winning cell during sign mode."""
    n, k = 30, 4
    tail_map = [(1, 1), (0, 0), (0, 1), (1, 0)]
    for seed in (1, 4):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(2 ** k)
        pw = 2 ** np.arange(k)

        def f(x, perm=perm, pw=pw):
            x = np.asarray(x, dtype=int)
            n_full = (n // k) * k
            bits_full = ((perm[x[:n_full].reshape(-1, k) @ pw][:, None] >> np.arange(k)) & 1).ravel()
            t = int(x[n_full]) + 2 * int(x[n_full + 1])
            bits = np.concatenate([bits_full, tail_map[t]])
            z = np.flatnonzero(bits == 0)
            return float(n if len(z) == 0 else int(z[0]))

        p = Problem("lo_epi_tail", n, f, float(n), set(), None)
        r = build_pom("pom-ALG.p13p7", p, 200, seed).run()
        assert r["success"], (seed, r)
