"""Phase 2 §5.3 / §5.4: hybrid RL action space, restart head, extended descriptors, grammar alignment."""
import numpy as np
import pytest

# optional extras (pateda[rl]): skip the module when missing, BEFORE importing pateda.rl (which needs gymnasium)
ioh = pytest.importorskip("ioh")
gym = pytest.importorskip("gymnasium")

from pateda.pipelines import grammar as G
from pateda.rl import factored as F
from pateda.rl import grammar_align as GA
from pateda.rl.descriptors import (ALL_DESCRIPTOR_NAMES, DESCRIPTOR_NAMES, N_DESCRIPTORS,
                                   N_DESCRIPTORS_EXT, SearchState, compute_descriptors)

from pateda.rl.hybrid import (CONT_HIGH, CONT_LOW, CONT_NAMES, HYB_HEAD_SIZES, N_CONT, N_DISCRETE,
                              HybridFactoredEDAEnv, MNFDA_IDX, active_continuous, decode_continuous,
                              sanitize_discrete, split_action)
from pateda.rl.grammar_env import GrammarEDAEnv


# ------------------------------------------------------------------ descriptors
def _state_and_pop(seed=0, n=12, N=60):
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 2, size=(N, n))
    fit = pop.sum(axis=1).astype(float)
    st = SearchState(budget=20, range0=float(fit.max() - fit.min()), best_so_far=float(fit.max()),
                     prev_best=float(fit.max()), prev_mean=float(fit.mean()), prev_std=float(fit.std()))
    return pop, fit, np.full(n, 2), st


def test_base_descriptors_unchanged_and_extended_is_a_superset():
    pop, fit, card, st = _state_and_pop()
    base = compute_descriptors(pop, fit, card, st, np.random.default_rng(1))
    ext = compute_descriptors(pop, fit, card, st, np.random.default_rng(1), extended=True)
    assert base.shape == (N_DESCRIPTORS,) == (14,) and ext.shape == (N_DESCRIPTORS_EXT,) == (19,)
    assert np.allclose(ext[:N_DESCRIPTORS], base)
    assert ALL_DESCRIPTOR_NAMES[:14] == DESCRIPTOR_NAMES
    assert np.all(np.isfinite(ext))


def test_history_descriptors_track_budget_restarts_and_progress():
    pop, fit, card, st = _state_and_pop()
    st.evals_budget, st.evals_used = 1000.0, 250.0
    d = dict(zip(ALL_DESCRIPTOR_NAMES, compute_descriptors(pop, fit, card, st, np.random.default_rng(0), extended=True)))
    assert d["evals_left"] == pytest.approx(0.75) and d["restarts"] == 0.0 and d["improve_ema"] == 0.0
    st.evals_used = 2000.0
    assert dict(zip(ALL_DESCRIPTOR_NAMES, compute_descriptors(
        pop, fit, card, st, np.random.default_rng(0), extended=True)))["evals_left"] == 0.0     # clamped
    st.n_restarts = 3
    d = dict(zip(ALL_DESCRIPTOR_NAMES, compute_descriptors(pop, fit, card, st, np.random.default_rng(0), extended=True)))
    assert d["restarts"] == pytest.approx(0.5)
    # progress history: an improvement raises the EMA, stagnation decays it; restart counters reset
    st2 = SearchState(budget=10, range0=10.0, best_so_far=5.0, prev_best=5.0)
    st2.update(5.0, 1.0, 8.0, 0.5)
    assert st2.improve_ema == pytest.approx(0.3 * 0.3) and st2.gens_since_restart == 1
    e1 = st2.improve_ema
    st2.update(5.0, 1.0, 7.0, 0.5)
    assert st2.improve_ema == pytest.approx(0.7 * e1) and st2.gens_since_improve == 1


# --------------------------------------------------------------- action decoding
def test_decode_continuous_ranges_log_scale_and_clipping():
    lo = decode_continuous(-np.ones(4)); hi = decode_continuous(np.ones(4))
    mid = decode_continuous(np.zeros(4))
    for i, n in enumerate(CONT_NAMES):
        assert lo[n] == pytest.approx(CONT_LOW[i]) and hi[n] == pytest.approx(CONT_HIGH[i])
    assert mid["selection_ratio"] == pytest.approx(0.5) and mid["beta"] == pytest.approx(2.5)
    assert mid["threshold"] == pytest.approx(np.sqrt(0.001 * 0.2))            # geometric middle (log scale)
    assert decode_continuous([9, -9, 9, -9]) == decode_continuous([1, -1, 1, -1])    # clipped
    with pytest.raises(ValueError):
        decode_continuous(np.zeros(3))


def test_sanitize_and_active_masks():
    d = [F.MODELS.index("UMDA"), 5, 4, 1, 0, 3, 0, 2, 2]
    s = sanitize_discrete(d)
    assert s[1] == 0 and s[2] == 0 and s[5] == 0 and s[3] == 1 and s[8] == 2      # bn_learner, K, strength off
    d = [F.MODELS.index("BN"), 5, 4, 1, 2, 3, 1, 0, 0]
    assert sanitize_discrete(d)[1:4] == [5, 4, 1] and sanitize_discrete(d)[5] == 3
    assert list(active_continuous([MNFDA_IDX, 0, 0, 0, 0, 0, 2, 0, 0])) == [True, True, True, True]
    assert list(active_continuous([MNFDA_IDX, 0, 0, 0, 0, 0, 1, 0, 0])) == [True, True, False, True]
    assert list(active_continuous([0, 0, 0, 0, 0, 0, 0, 0, 0])) == [True, True, False, False]
    with pytest.raises(ValueError):
        sanitize_discrete([0, 0])
    with pytest.raises(ValueError):
        sanitize_discrete([-1, 0, 0, 0, 0, 0, 0, 0, 0])


def test_split_action_flat_and_dict_and_errors():
    flat = np.concatenate([np.arange(N_DISCRETE) % 2, [0.1, -0.2, 0.3, 0.4]])
    d1, c1 = split_action(flat)
    d2, c2 = split_action({"discrete": np.arange(N_DISCRETE) % 2, "continuous": [0.1, -0.2, 0.3, 0.4]})
    assert d1 == d2 and np.allclose(c1, c2)
    with pytest.raises(ValueError):
        split_action(np.zeros(5))
    with pytest.raises(ValueError):
        split_action(np.concatenate([np.full(N_DISCRETE, 0.5), np.zeros(4)]))


# ------------------------------------------------------------ grammar alignment
def test_factored_actions_map_to_derivable_pipelines_and_back():
    rng = np.random.default_rng(0)
    unmapped = 0
    for _ in range(1500):
        a = F.sanitize([int(rng.integers(0, s)) for s in F.HEAD_SIZES])
        t = GA.action_to_terminals(a)
        if t is None:
            assert F.MODELS[a[0]] == "MoT"                       # the only model without a terminal
            unmapped += 1
            continue
        assert GA.is_derivable(t), t
        b = GA.terminals_to_action(t)
        assert b is not None and F.MODELS[b[0]] == F.MODELS[a[0]]
        if F.MODELS[a[0]] == "BN":
            assert GA.BN_LEARNER_TO_TERMINAL[F.BN_LEARNERS[b[1]]] == GA.BN_LEARNER_TO_TERMINAL[F.BN_LEARNERS[a[1]]]
        assert F.SEL_TYPES[b[4]] == F.SEL_TYPES[a[4]]
    assert 0 < unmapped < 400


def test_grammar_gates_agree_with_the_factored_gates():
    assert GA.grammar_bn_models() == F.MODEL_GATES[0][1]          # bn_learner head <-> BNLearner terminals
    assert set(GA.compatible_samplers("LearnEBNA")) == {"SampleBN", "SampleFDA"}
    assert set(GA.compatible_samplers("LearnMarkovChain")) == {"SampleFDA", "SampleMarkovChain"}
    assert "bn_to_factorized" in GA.compatible_modops("LearnEBNA")
    assert GA.compatible_modops("LearnMOA") == []
    ext = GA.rl_only_extensions()
    assert "MoT" in ext["model"] and "mpc" in ext


def test_is_derivable_rejects_inconsistent_pipelines():
    good = ["RandomInit", "Truncation", "LearnUMDA", "empty", "SampleFDA", "Elitist",
            "no_local_opt", "no_mutation", "MaxGenerations"]
    assert GA.is_derivable(good)
    bad_pair = list(good); bad_pair[4] = "SampleBN"                 # factorized learner + BN sampler
    assert not GA.is_derivable(bad_pair)
    assert not GA.is_derivable(good[:-1])
    assert not GA.is_derivable(good + ["MaxGenerations"])


def test_grammar_action_space_is_always_derivable_and_roundtrips():
    rng = np.random.default_rng(1)
    for _ in range(500):
        raw = [int(rng.integers(0, 40)) for _ in GA.GRAMMAR_HEAD_SIZES]          # arbitrary integers
        a = GA.GrammarActionSpace.sanitize(raw)
        t = GA.GrammarActionSpace.to_terminals(raw)
        assert GA.is_derivable(t)
        assert GA.GrammarActionSpace.sanitize(a) == a                              # idempotent
        assert GA.GrammarActionSpace.from_terminals(t) == a
    with pytest.raises(ValueError):
        GA.GrammarActionSpace.sanitize([0, 0])


def test_every_grammar_derivation_without_ls_or_mutation_is_in_the_action_space():
    rng = np.random.default_rng(2)
    n = 0
    for _ in range(400):
        t = G.sample_derivation(rng)
        spec = G.parse_derivation(t)
        if spec.local_opt or spec.mutation:
            continue
        a = GA.GrammarActionSpace.from_terminals(t)
        assert [x for x in GA.GrammarActionSpace.to_terminals(a)] == t
        n += 1
    assert n > 20
    with pytest.raises(ValueError):
        GA.GrammarActionSpace.from_terminals(["RandomInit", "Truncation", "LearnUMDA", "empty", "SampleFDA",
                                              "Elitist", "DHC", "no_mutation", "MaxGenerations"])


def test_head_sizes_match_the_grammar_rules():
    assert GA.GRAMMAR_HEAD_SIZES[0] == len(G.RULES["Selection"])
    assert GA.GRAMMAR_HEAD_SIZES[1] == len(G.RULES["ModelBlock"])
    assert GA.GRAMMAR_HEAD_SIZES[2] == max(len(v) for v in GA.BLOCK_LEARNERS.values()) == len(G.RULES["FacLearner"])
    assert GA.GRAMMAR_HEAD_SIZES[4] == len(G.RULES["FacModMod"])
    assert GA.GRAMMAR_HEAD_SIZES[6] == len(G.RULES["Replacement"])


# ------------------------------------------------------------- hybrid environment
def _env(**kw):
    kw.setdefault("fids", [1, 19]); kw.setdefault("dims", (16,))
    kw.setdefault("pop_size", 30); kw.setdefault("budget", 6)
    return HybridFactoredEDAEnv(**kw)


def _act(d=None, c=None):
    d = [0] * N_DISCRETE if d is None else list(d)
    return np.concatenate([d, np.zeros(N_CONT) if c is None else c])


def test_hybrid_env_spaces_and_observation():
    env = _env()
    obs, info = env.reset(seed=0)
    assert obs.shape == (19,) and env.observation_space.shape == (19,)
    assert list(env.action_space["discrete"].nvec) == HYB_HEAD_SIZES
    assert env.action_space["continuous"].shape == (4,)
    assert info["evals_budget"] == 7 * 30


def test_restart_modes_regenerate_population_keep_incumbent_and_cost_evaluations():
    env = _env(budget=20)
    env.reset(seed=0)
    env.step(_act())
    best_before = env.best_x.copy(); n0 = env.evals
    for mode, name in ((1, "soft"), (2, "full")):
        d = [0] * N_DISCRETE; d[8] = mode
        _, _, _, _, info = env.step(_act(d))
        assert info["restart"] == name
    assert env.state.n_restarts == 2 and env.evals >= n0 + 2 * 2 * 30         # 2 x (restart + generation)
    assert env.state.gens_since_restart == 1
    # restart_mode off never restarts
    assert env.step(_act())[4]["restart"] == "off" and env.state.n_restarts == 2


def test_soft_restart_stays_closer_to_the_incumbent_than_full():
    def mean_dist(mode):
        env = _env(budget=20)
        env.reset(seed=3)
        env.step(_act())
        env._restart(mode)
        return float(np.mean(env.pop != env.best_x[None, :]))
    assert mean_dist(1) < mean_dist(2) - 0.15


def test_restarts_shorten_the_episode_because_they_spend_the_budget():
    steps = {}
    for label, mode in (("none", 0), ("restarts", 2)):
        env = _env(budget=8, pop_size=30)
        env.reset(seed=0)
        d = [0] * N_DISCRETE; d[8] = mode
        n, done = 0, False
        while not done:
            _, _, done, _, _ = env.step(_act(d)); n += 1
        steps[label] = n
    assert steps["none"] == 8 and steps["restarts"] < 8


def test_continuous_heads_change_the_generation_and_inactive_ones_are_reported():
    env = _env()
    env.reset(seed=0)
    _, _, _, _, i1 = env.step(_act(c=[-1, 0, 0, 0]))
    assert i1["params"]["selection_ratio"] == pytest.approx(0.10)
    assert "beta" in i1["inactive"] and "threshold" in i1["inactive"]
    d = [F.MODELS.index("MNFDA")] + [0] * (N_DISCRETE - 1); d[6] = 2        # MNFDA + boltzmann weighting
    _, _, _, _, i2 = env.step(_act(d, [1, 1, 1, 1]))
    assert i2["inactive"] == [] and i2["params"]["threshold"] == pytest.approx(0.2)
    learner = next(v for k, v in env._cache.items() if k[0] == F.MODELS.index("MNFDA"))[0]
    assert learner.threshold == pytest.approx(0.2) and learner.alpha == pytest.approx(3.0)


# models whose learners still draw from NumPy's *global* generator (no ``accepts_rng``): their
# episodes are not reproducible (documented caveat in the CHANGELOG)
_GLOBAL_RNG_MODELS = {"TreeEDAM", "MoT"}


def test_hybrid_env_is_deterministic_for_models_with_seedable_learners():
    def run(m, mpc):
        env = _env(fids=[19], budget=5)
        env.reset(seed=0)
        d = [m, 0, 0, mpc] + [0] * (N_DISCRETE - 4)
        return [env.step(_act(d))[1] for _ in range(3)], int(env.pop.sum())
    for m, name in enumerate(F.MODELS):
        if name in _GLOBAL_RNG_MODELS:
            continue
        for mpc in (0, 1):
            assert run(m, mpc) == run(m, mpc), (name, mpc)


def test_tree_learners_use_the_environment_generator():
    """Regression: EDAEnv did not pass its generator to learners declaring ``accepts_rng``,
    so TreeEDA episodes were not reproducible."""
    def run():
        env = _env(fids=[19], budget=5)
        env.reset(seed=0)
        d = [F.MODELS.index("TreeEDA")] + [0] * (N_DISCRETE - 1)
        return [env.step(_act(d))[1] for _ in range(4)], int(env.pop.sum())
    assert run() == run() == run()


def test_hybrid_env_survives_every_model():
    env = _env(fids=[19], budget=3)
    for m in range(len(F.MODELS)):
        env.reset(seed=0)
        _, r, _, _, info = env.step(_act([m] + [0] * (N_DISCRETE - 1)))
        assert np.isfinite(r) and not info["failed"], (F.MODELS[m], info)


def test_failures_are_penalised_not_raised(monkeypatch):
    import pateda.rl.hybrid as H
    env = _env()
    env.reset(seed=0)
    pop0 = env.pop.copy()

    def boom(*a, **k):
        raise RuntimeError("learner failed")
    monkeypatch.setattr(H, "build_hybrid_recipe", boom)
    _, r, _, _, info = env.step(_act())
    assert info["failed"] and r <= H.FAILURE_PENALTY + 1e-9 and np.array_equal(env.pop, pop0)


# ---------------------------------------------------------------- agent
def test_hybrid_ppo_trains_and_policy_acts_within_the_space():
    pytest.importorskip("torch")
    from pateda.rl.hybrid_agent import HybridPPO, N_FLAT, _cont_mask
    from pateda.rl.vecenv import VecEDAEnv
    import torch
    kw = dict(fids=[1], dims=(16,), pop_size=30, budget=5)
    env = HybridFactoredEDAEnv(**kw)
    obs, _ = env.reset()
    vec = VecEDAEnv(2, kw, seed=1, env_cls=HybridFactoredEDAEnv)
    try:
        ppo = HybridPPO(env, hidden=(32, 32), seed=0)
        ppo.train_vec(vec, total_steps=2 * 6 * 8, iters_per_batch=6, verbose=False)
    finally:
        vec.close()
    a = ppo.policy(greedy=False).act(obs)
    assert a.shape == (N_FLAT,)
    d, c = split_action(a)                                         # a valid action for the env
    assert all(0 <= x < s for x, s in zip(d, HYB_HEAD_SIZES))
    env.step(a)
    m = _cont_mask(torch.tensor([MNFDA_IDX, MNFDA_IDX, 0]), torch.tensor([2, 1, 0]))
    assert m.tolist() == [[1, 1, 1, 1], [1, 1, 0, 1], [1, 1, 0, 0]]


def test_hybrid_ppo_log_prob_ignores_inactive_continuous_dims():
    torch = pytest.importorskip("torch")
    from pateda.rl.hybrid_agent import HybridPPO
    env = _env()
    obs, _ = env.reset()
    ppo = HybridPPO(env, hidden=(16, 16), seed=0)
    o = torch.as_tensor(np.stack([obs, obs]), dtype=torch.float32)
    base = torch.zeros(2, N_DISCRETE + N_CONT)
    other = base.clone()
    other[:, N_DISCRETE + 2] = 3.0                                   # beta (inactive: weighting uniform)
    other[:, N_DISCRETE + 3] = -3.0                                  # threshold (inactive: model != MNFDA)
    lp0, _, _ = ppo._eval(o, base)
    lp1, _, _ = ppo._eval(o, other)
    assert torch.allclose(lp0, lp1)


# ---------------------------------------------------------------- grammar env
def test_grammar_env_runs_random_actions_and_matches_the_grammar():
    env = GrammarEDAEnv(fids=[19], dims=(16,), pop_size=30, budget=3)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(6):
        a = GA.GrammarActionSpace.random_action(rng)
        obs, r, done, _, info = env.step(a)
        assert np.isfinite(r) and obs.shape == (14,)
        assert "failed" in info
        if done:
            env.reset(seed=0)
    assert list(env.action_space.nvec) == GA.GRAMMAR_HEAD_SIZES


def test_grammar_env_penalises_failures(monkeypatch):
    env = GrammarEDAEnv(fids=[19], dims=(16,), pop_size=30, budget=3)
    env.reset(seed=0)
    pop0 = env.pop.copy()
    import pateda.rl.env as E
    monkeypatch.setattr(E.EDAEnv, "_run_generation", lambda self, recipe: (_ for _ in ()).throw(RuntimeError("x")))
    _, r, _, _, info = env.step([0] * len(GA.GRAMMAR_HEAD_SIZES))
    assert info["failed"] and r <= -0.5 + 1e-9 and np.array_equal(env.pop, pop0)


def test_hybrid_pbil_alpha_tree_min_smooth_descriptors_and_grammar_validation():
    from pateda.rl.hybrid import build_hybrid_recipe
    from pateda.rl.factored import MODELS as HYB_MODELS
    from pateda.rl.descriptors import SearchState, compute_descriptors, ALL_DESCRIPTOR_NAMES
    from pateda.rl.env import EDAEnv
    from pateda.autoconfig.bandit_configurator import LinUCBPolicy
    from pateda.rl.autoconfig_adapter import RLAutoConfigurator

    # PBIL alpha maps into (0, 1], TreeEDA honors alpha < 1 via min_smooth=0.0
    from types import SimpleNamespace
    from pateda.rl.hybrid import decode_continuous
    pbil_idx = HYB_MODELS.index("PBIL")
    tree_idx = HYB_MODELS.index("TreeEDA")
    prob = SimpleNamespace(meta_data=SimpleNamespace(n_variables=4))
    r_pbil = build_hybrid_recipe([pbil_idx, 0, 0, 0, 0, 0, 0, 0, 0],
                                 decode_continuous(np.array([0.0, 1.0, 0.0, 0.0])),
                                 prob, pop=20, ngen=5, seed=0, cache={})
    assert 0.01 <= r_pbil.learning.alpha <= 1.0
    r_tree = build_hybrid_recipe([tree_idx, 0, 0, 0, 0, 0, 0, 0, 0],
                                 decode_continuous(np.array([0.0, -1.0, 0.0, 0.0])),
                                 prob, pop=20, ngen=5, seed=0, cache={})
    assert r_tree.learning.min_smooth == 0.0 and r_tree.learning.alpha < 1.0

    # best_improve does not double-count on non-improving step; best_age != stagnation
    st = SearchState(
        budget=20,
        gen=5,
        range0=1.0,
        best_so_far=5.0,
        prev_best=3.0,
        gens_since_improve=3,
        evals_used=20,
        evals_budget=80,
    )
    obs = compute_descriptors(
        np.zeros((4, 4), dtype=int),
        np.array([1.0, 2.0, 2.0, 2.0]),
        np.full(4, 2),
        st,
        rng=np.random.default_rng(0),
        extended=True,
    )
    idx = {name: i for i, name in enumerate(ALL_DESCRIPTOR_NAMES)}
    assert obs[idx["best_improve"]] == pytest.approx(0.0)       # 0 when fit.max() < best_so_far
    assert obs[idx["best_age"]] == pytest.approx(3.0 / 5.0)
    assert obs[idx["stagnation"]] == pytest.approx(3.0 / 20.0)

    # EDAEnv.reset(seed=...) is deterministic
    e1 = EDAEnv(fids=[1], dims=(16,), pop_size=20, budget=3)
    o1, _ = e1.reset(seed=42)
    o2, _ = e1.reset(seed=42)
    assert np.array_equal(o1, o2)

    # GrammarActionSpace.from_terminals rejects non-derivable pipelines
    with pytest.raises(ValueError):
        GA.GrammarActionSpace.from_terminals(["NONEXISTENT_TERMINAL"])

    # LinUCBPolicy rejects non-finite reward
    pol = LinUCBPolicy(n_arms=2, context_dim=3)
    with pytest.raises(ValueError):
        pol.update(0, np.ones(3), float("nan"))

    # RLAutoConfigurator.step clears _last_reward and supports array actions
    class _ArrayPolicy:
        def reset(self): pass
        def act(self, obs, reward=None): return np.array([0, 1])

    cfg = RLAutoConfigurator().configure(policy=_ArrayPolicy())
    cfg.observe_reward(1.5)
    act = cfg.step(np.zeros(14))
    assert np.array_equal(act, np.array([0, 1]))
    assert cfg._last_reward is None
