"""Regression tests of the G3 review (P9, P10, P11a/b/c)."""
import numpy as np

from pateda.pom import POMConfig, build_pom, make_problem
from pateda.pom.config import POMConfig as Cfg
from pateda.pom.problems import Problem


def _mk(tag, f, n, cap, seed=0, opt=None):
    prob = Problem("t", n, f, float(n) if opt is None else opt)
    return build_pom(tag, prob, cap, seed)


def _ring(n):
    return lambda x: float(np.sum(np.asarray(x) == np.roll(x, 1)))


# ---------------------------------------------------------------- P10
def test_p10_racing_is_prequential():
    """Every point is scored by models that were fitted before it was evaluated."""
    p = build_pom("pom-ALG.p10", make_problem("trap3", 9, 1), 90, 1)
    p.start()
    assert p.last_scored_idx == p.store.m and not p.scores.any()   # seeds not scored in-sample
    orig = p.update_racing
    seen = []

    def checked():
        for k in p.model_keys:
            assert k[0] <= p.last_scored_idx, (k, p.last_scored_idx)
        seen.append(p.store.m)
        orig()

    p.update_racing = checked
    for _ in range(12):
        p.step()
    assert len(seen) == 12 and p.store.m > 10


def test_p10_retires_the_worst_model():
    p = build_pom("pom-ALG.p10", make_problem("trap3", 9, 1), 90, 1)
    p.start()
    p.weights = np.array([0.4, 0.0, 0.3, 0.3])      # model 1 is the worst non-univariate one
    a_before = list(p.alphas)
    p.retire_and_refresh()
    assert p.n_retired == [0, 1, 0, 0]
    assert p.alphas[1] != a_before[1] and p.alphas[3] == a_before[3] and p.alphas[2] == a_before[2]


def test_p10_does_not_degenerate_into_disagreement_probes():
    p = build_pom("pom-ALG.p10", make_problem("onemax", 10, 1), 120, 1)
    r = p.run()
    assert r["mix_evals"] > 0 and r["mpc_evals"] > 0
    assert r["ops"].get("disagree_pred", 0) < 0.6 * r["n_evals"]


# ---------------------------------------------------------------- P9
def test_p9_failed_arm_is_masked_and_not_credited():
    p = build_pom("pom-ALG.p9", make_problem("onemax", 10, 2), 80, 2)
    p.start()
    p.probe_op = lambda pol: False                  # structure probes cannot act
    p.hcstep_op = lambda: False
    for _ in range(40):
        p.step()
    ops = p.store.ledger.ops
    assert "fallback" not in ops
    assert all(p.arm_pulls[a] == 0 for a in ("probe_rand", "probe_sens", "probe_syn", "probe_loc", "hcstep"))
    assert sum(p.arm_pulls.values()) == 40


def test_p9_reward_is_per_evaluation():
    p = build_pom("pom-ALG.p9", make_problem("trap3", 9, 3), 90, 3)
    p.run()
    for a in p.ARMS:                                 # reward per pull <= 1 / evaluations per pull
        if p.arm_pulls[a]:
            assert p.arm_rewards[a] <= p.arm_pulls[a] * 1.0 + 1e-9
            assert p.arm_rewards[a] <= p.arm_pulls[a] * p.arm_pulls[a] / max(1, p.arm_evals[a]) + 1e-9


# ---------------------------------------------------------------- P11a
def test_p11a_rejects_coincidental_complement():
    """f(comp(x*)) == f(x*) at the incumbent by coincidence only: not an invariance."""
    n = 10

    def f(x):
        c = int(np.sum(x))
        return float(2 if c == 6 else c)

    p = _mk("pom-ALG.p11a", f, n, 100)
    p.random_point = lambda: np.array([1] * 5 + [0] * 5)
    p.start()
    assert p.store.best_f == 5.0 and "complement" not in p.gens
    assert all(abs(f(np.frombuffer(k, dtype=np.int8)) - v) < 1e-9 for k, v in p.store._extra_cache.items())


def test_p11a_accepts_true_symmetries_and_mirrors_exactly():
    n = 10
    f = _ring(n)
    p = _mk("pom-ALG.p11a", f, n, 200, seed=4)
    p.start()
    assert set(p.gens) == {"complement", "reversal", "shift"}
    r = p.run()
    for k, v in p.store._extra_cache.items():
        assert abs(f(np.frombuffer(k, dtype=np.int8).astype(int)) - v) < 1e-9
    assert r["sym_augmented"] > 0
    # never evaluated a point twice and never paid for a mirrored one
    keys = [p.store.key(x) for x in p.store.X[: p.store.m]]
    assert len(keys) == len(set(keys))
    assert not (set(keys) & set(p.store._extra_cache))


def test_p11a_false_invariance_is_dropped_on_violation():
    n = 8
    p = _mk("pom-ALG.p11c", lambda x: float(np.sum(x)), n, 100)
    p.start()
    x = np.array([1, 1, 1, 1, 1, 0, 0, 0])
    p.store.evaluate(x)
    p.store.evaluate(x ^ 1)                         # f differs: complement is not an invariance
    p.gens = ["complement"]
    p._rebuild_group()
    assert p.gens == [] and p.sym_dropped and not p._mirror_keys


def test_p11a_symmetry_images_propagate_edges():
    n = 8
    p = _mk("pom-ALG.p11c", _ring(n), n, 100)
    p.start()
    p.gens = ["shift"]
    p._rebuild_group()
    from pateda.pom.store import PairStat
    p.store.pair_stats[(0, 1)] = PairStat(max_abs=2.0, n_ctx=1, n_nonzero=1)
    es = {(i, j) for i, j, _ in p.sym_edges()}
    assert es == {(min(i, (i + 1) % n), max(i, (i + 1) % n)) for i in range(n)}


class _Rng:
    def __init__(self, rng, pair):
        self._r, self._pair = rng, pair

    def choice(self, a, *args, **kw):
        if args and args[0] == 2:
            return np.array(self._pair)
        return self._r.choice(a, *args, **kw)

    def __getattr__(self, k):
        return getattr(self._r, k)


def test_probe_with_cached_corner_still_records_the_square():
    n = 4
    w = np.array([1.0, 2.0, 3.0, 4.0])
    f = lambda x: float(np.dot(w, x) + 5.0 * x[0] * x[1])
    p = _mk("pom-ALG.p11c", f, n, 100)
    p.random_point = lambda: np.zeros(n, dtype=int)
    p.start()
    b = p.store.incumbent
    assert list(b) == [0, 0, 0, 1]
    c = b.copy()
    c[0] ^= 1
    p.store.insert_known(c, f(c))                    # as a symmetry mirror would
    p.rng = _Rng(p.rng, (0, 1))
    assert p.probe_step()
    ps = p.store.pair_stat(0, 1)
    assert ps is not None and ps.n_ctx == 1 and ps.n_nonzero == 1


# ---------------------------------------------------------------- P11b / P11c
def test_p11b_contrastive_models_have_structure_without_probes():
    p = build_pom("pom-ALG.p11b", make_problem("trap3", 12, 1), 150, 1)
    p.run()
    m_good, _ = p.models_contrastive()
    assert sum(len(pa) for pa in m_good.parents) > 0


def test_p11c_widens_clique_count_instead_of_degenerating_to_mpc():
    p = build_pom("pom-ALG.p11c", make_problem("onemax", 12, 1), 150, 1)
    r = p.run()
    assert r["entropy_probes"] > 0.25 * (r["n_evals"] - 13)
