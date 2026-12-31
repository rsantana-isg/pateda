"""R1-R6 of the change requests: operator coverage, evaluation budget / AOCC reward, benchmark
suite, preference-conditioned control, action logging, grammar theta head."""
import itertools

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from pateda.rl import action_log as AL
from pateda.rl import hybrid as H
from pateda.rl import hybrid_ops as O
from pateda.rl import preference as PR
from pateda.rl import suite as S
from pateda.rl.rewards import aocc_from_fitness_log

KW = dict(pop_size=30, budget=6)


def _suite(names=("trap5",), dims=(20,), split="train", seed=1):
    return S.suite_env_kwargs(list(names), dims, split, seed)


def _rand_action(rng):
    return np.concatenate([[int(rng.integers(0, s)) for s in O.OPS_HEAD_SIZES], rng.uniform(-1, 1, 6)])


# ----------------------------------------------------------------------------- R3: suite
@pytest.mark.parametrize("name,n,seed", [("nk", 12, 3), ("ising", 9, 2), ("qubo", 14, 2),
                                         ("pod", 12, 5), ("trap5", 10, 1), ("hiff", 8, 1),
                                         ("steptrap7", 14, 1)])
def test_suite_optimum_matches_brute_force(name, n, seed):
    p = S.make_suite_problem(name, n, seed)
    best = max(p(np.array(b)) for b in itertools.product([0, 1], repeat=n))
    assert p.optimum.y == pytest.approx(best)
    assert p.meta_data.n_variables == n and p.optimum_is_exact == (name != "qubo")


def test_suite_instances_are_seeded_and_random():
    a, b = S.make_suite_problem("nk", 20, 1), S.make_suite_problem("nk", 20, 1)
    c = S.make_suite_problem("nk", 20, 2)
    x = np.random.default_rng(0).integers(0, 2, 20)
    assert a(x) == b(x) and a(x) != c(x) and a.optimum.y != c.optimum.y


def test_sampler_splits_instances_and_adapts_sizes():
    tr = S.SuiteSampler(S.SUITE_NAMES, (20, 40), seed=0, split="train")
    ho = S.SuiteSampler(S.SUITE_NAMES, (20, 40), seed=0, split="heldout")
    for _ in range(60):
        fid, dim, s = tr.sample()
        assert s % S.HELDOUT_MOD != 0
        assert S.make_suite_problem(S.family_of(fid), dim, s).meta_data.n_variables == dim
        assert ho.sample()[2] % S.HELDOUT_MOD == 0
    fams = {S.family_of(tr.sample()[0]) for _ in range(200)}
    assert fams == set(S.SUITE_NAMES)                    # domain randomisation covers every family


def test_env_runs_on_the_suite_without_ioh():
    env = H.HybridFactoredEDAEnv(**_suite(("trap5", "pod", "hiff")), **KW)
    obs, info = env.reset(seed=3)
    assert info["opt"] > 0 and obs.shape == (19,)


# ----------------------------------------------------------------------------- R2: budget / AOCC
def _hyb(**kw):
    return H.HybridFactoredEDAEnv(**_suite(), **{**KW, **kw})


def test_unique_evals_do_not_count_duplicates():
    env = _hyb(unique_evals=True, eval_budget=400)
    env.reset(seed=1)
    seen = set()
    n0 = env.evals
    pop = env.pop.copy()
    env._evaluate(pop)                                   # the same population again: all duplicates
    assert env.evals == n0 and env.n_dups == len(pop)
    assert env.dup_rate > 0.4
    env.n_requests = env.n_dups = 0
    legacy = _hyb(unique_evals=False)
    legacy.reset(seed=1)
    legacy._evaluate(legacy.pop.copy())
    assert legacy.evals == 2 * len(legacy.pop)           # legacy mode counts every request


def test_episode_ends_on_the_evaluation_budget():
    env = _hyb(unique_evals=True, eval_budget=150, budget=50)
    env.reset(seed=2)
    done, steps = False, 0
    rng = np.random.default_rng(0)
    while not done and steps < 50:
        d = [0] * H.N_DISCRETE
        _, _, done, _, info = env.step(np.concatenate([d, rng.uniform(-1, 1, H.N_CONT)]))
        steps += 1
    assert done and env.evals >= 150 and steps < 50


def test_aocc_over_unique_evaluations_equals_offline_computation():
    env = _hyb(unique_evals=True, eval_budget=300, budget=40, reward="aocc_evals")
    env.reset(seed=4)
    ret, done = 0.0, False
    rng = np.random.default_rng(1)
    while not done:
        _, r, done, _, info = env.step(np.concatenate([[0] * H.N_DISCRETE, rng.uniform(-1, 1, 4)]))
        ret += r
    log = np.array(env.eval_log)                         # the run log: one entry per performed evaluation
    ref0, opt, B = env._ref0, env.opt, int(env.evals_budget)
    best = np.maximum.accumulate(log)[:B]
    curve = np.clip((best - ref0) / (opt - ref0), 0, 1)
    if len(curve) < B:
        curve = np.concatenate([curve, np.full(B - len(curve), curve[-1])])
    assert ret == pytest.approx(curve.mean()) == pytest.approx(aocc_from_fitness_log(log, opt, ref0, B))
    assert len(log) == env.evals                          # unique evaluations only


def test_aocc_rewards_finishing_early():
    f = np.arange(1, 11, dtype=float)
    fast = aocc_from_fitness_log([10.0] + [0.0] * 4, opt=10, ref0=0, budget=10)
    slow = aocc_from_fitness_log(f, opt=10, ref0=0, budget=10)
    assert fast == 1.0 and slow < fast


def test_dup_rate_descriptor_extends_the_observation():
    env = _hyb(unique_evals=True, eval_descriptors=True, eval_budget=300)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (20,) and env.observation_space.shape == (20,)
    env._evaluate(env.pop.copy())
    o2, *_ = env.step(np.concatenate([[0] * H.N_DISCRETE, np.zeros(4)]))
    assert 0.0 <= o2[-1] <= 1.0 and o2[-1] > 0


# ----------------------------------------------------------------------------- R1: operators
def test_ops_action_validation_and_masking():
    d = [0] * O.N_DISC
    d[O.H_HC] = 1
    dd, u = O.split_ops_action(np.concatenate([d, np.zeros(6)]))
    mask = O.ops_active_mask(dd)
    assert mask[4] and not mask[5]                       # hc_fraction active, partial_fraction not
    with pytest.raises(ValueError):
        O.split_ops_action(np.concatenate([d[:-1] + [2], np.zeros(6)]))
    with pytest.raises(ValueError):
        O.split_ops_action(np.zeros(5))
    c = O.decode_ops_continuous(np.array([-1] * 6))
    assert c["hc_fraction"] == pytest.approx(0.02) and c["partial_fraction"] == pytest.approx(0.05)


def test_operators_act_and_spend_evaluations():
    env = O.OperatorHybridEnv(**_suite(), **KW, unique_evals=True, eval_budget=2000)
    env.reset(seed=5)
    d = [0] * O.N_DISC
    d[O.H_HC], d[O.H_DEDUPE], d[O.H_PARTIAL] = 1, 1, 1
    _, _, _, _, info = env.step(np.concatenate([d, [0, 0, 0, 0, 0.5, 0.0]]))
    assert info["ops"] == {"guided_hc": 1, "dedupe": 1, "partial": 1}
    assert info["op_stats"]["hc_evals"] > 0 and not info["failed"]
    base = O.OperatorHybridEnv(**_suite(), **KW, unique_evals=True, eval_budget=2000)
    base.reset(seed=5)
    _, _, _, _, info0 = base.step(np.concatenate([[0] * O.N_DISC, np.zeros(6)]))
    assert info0["op_stats"]["hc_evals"] == 0 and info0["evals"] < info["evals"]
    assert "hc_fraction" in info0["inactive"] and "partial_fraction" in info0["inactive"]


def test_partial_resample_keeps_parent_genes_outside_the_mask():
    rng = np.random.default_rng(0)
    parents = np.zeros((4, 50), int)
    sampled = np.ones((20, 50), int)
    child = O.partial_resample(parents, sampled, 0.2, rng)
    assert 0.1 < child.mean() < 0.3 and set(np.unique(child)) <= {0, 1}


def test_ppo_trains_on_the_operator_space_and_roundtrips(tmp_path):
    torch = pytest.importorskip("torch")
    from pateda.rl.hybrid_agent import HybridPPO
    from pateda.rl.vecenv import VecEDAEnv
    kw = {**_suite(), **KW}
    env = O.OperatorHybridEnv(**kw)
    obs, _ = env.reset(seed=1)
    ppo = HybridPPO(env, hidden=(32, 32), seed=0, spec=O.OPS_SPEC)
    vec = VecEDAEnv(2, kw, seed=3, env_cls=O.OperatorHybridEnv)
    try:
        ppo.train_vec(vec, total_steps=2 * 4 * 8, iters_per_batch=4, verbose=False)
    finally:
        vec.close()
    a = ppo.policy(greedy=True).act(obs)
    assert a.shape == (O.N_DISC + O.N_CONT_OPS,)
    env.step(a)                                          # the learned action is valid
    path = tmp_path / "ppo.pt"
    ppo.save(str(path))
    ppo2 = HybridPPO(env, hidden=(32, 32), seed=9, spec=O.OPS_SPEC).load(str(path))
    assert np.allclose(ppo2.policy(greedy=True).act(obs), a)


def test_default_spec_agent_is_unchanged():
    torch = pytest.importorskip("torch")
    from pateda.rl.hybrid_agent import HybridPPO, DEFAULT_SPEC
    env = H.HybridFactoredEDAEnv(**_suite(), **KW)
    obs, _ = env.reset(seed=1)
    ppo = HybridPPO(env, hidden=(16,), seed=0)
    assert ppo.spec is DEFAULT_SPEC and ppo.n_flat == H.N_DISCRETE + H.N_CONT
    assert ppo.policy().act(obs).shape == (H.N_DISCRETE + H.N_CONT,)


# ----------------------------------------------------------------------------- R4: preference
def test_preference_env_carries_lambda():
    Pref = PR.with_preference(O.OperatorHybridEnv)
    env = Pref(**_suite(), **KW, lam_max=0.2)
    obs, info = env.reset(seed=1, options={"lambda": 0.1})
    assert obs.shape == (env.observation_space.shape[0],) and obs[-1] == pytest.approx(0.5)
    assert env.time_coef == pytest.approx(0.1) and info["lambda"] == 0.1
    o2, *_ = env.step(_rand_action(np.random.default_rng(0)))
    assert o2[-1] == pytest.approx(0.5)
    lams = {round(env.reset(seed=s)[1]["lambda"], 6) for s in range(5)}
    assert len(lams) == 5 and all(0 <= x <= 0.2 for x in lams)       # redrawn per episode


def test_lambda_sweep_and_pareto_front():
    Pref = PR.with_preference(O.OperatorHybridEnv)

    class Rand:
        def __init__(self):
            self.rng = np.random.default_rng(0)

        def act(self, obs):
            return _rand_action(self.rng)
    pts = PR.lambda_sweep(lambda: Pref(**_suite(dims=(20,), split="heldout"), **KW, lam_max=0.1),
                          Rand(), [0.0, 0.05, 0.1], n_episodes=2)
    assert [p["lambda"] for p in pts] == [0.0, 0.05, 0.1]
    assert all(0 <= p["quality"] <= 1 and p["time"] > 0 for p in pts)
    pts2 = [{"quality": 0.9, "time": 3.0}, {"quality": 0.8, "time": 1.0},
            {"quality": 0.7, "time": 2.0}, {"quality": 0.9, "time": 4.0}]
    assert PR.pareto_front(pts2) == [{"quality": 0.8, "time": 1.0}, {"quality": 0.9, "time": 3.0}]


# ----------------------------------------------------------------------------- R5: logging
def test_action_log_records_and_frequencies(tmp_path):
    path = tmp_path / "actions.jsonl"
    env = AL.ActionLogEnv(O.OperatorHybridEnv(**_suite(("trap5", "pod")), **KW, eval_budget=100000),
                          path=str(path))
    rng = np.random.default_rng(0)
    for ep in range(3):
        env.reset(seed=ep)
        done = False
        while not done:
            _, _, done, _, _ = env.step(_rand_action(rng))
    recs = AL.load_action_log(str(path))
    assert len(recs) == len(env.records) == 3 * KW["budget"]
    r = recs[0]
    assert {"run", "gen", "phase", "family", "action", "norm_best", "evals"} <= set(r)
    assert isinstance(r["action"]["model"], str)
    assert set(r["action"]) >= {"guided_hc", "dedupe", "partial", "restart_on"}
    fq = AL.action_frequencies(recs, "restart_on", by=("phase", "family"))
    assert all(abs(sum(v.values()) - 1) < 1e-9 for v in fq.values())
    assert {k[0] for k in fq} <= {0, 1, 2}
    usage = AL.operator_usage(recs)
    assert all(0 <= row["guided_hc"] <= 1 for row in usage) and sum(r_["n"] for r_ in usage) == len(recs)
    sp = AL.describe_action(np.zeros(H.N_DISCRETE + H.N_CONT))
    assert sp["restart"] == "off" and "guided_hc" not in sp
    assert AL.describe_action([1.0, 2.0])["raw"] == [1.0, 2.0]


# ----------------------------------------------------------------------------- R6: theta head
def test_grammar_theta_head_shares_the_grammar_schema():
    from pateda.rl import grammar_align as GA
    from pateda.pipelines import grammar as G
    th = GA.decode_theta(-np.ones(GA.N_THETA))
    th_hi = GA.decode_theta(np.ones(GA.N_THETA))
    for name in GA.THETA_HEAD_NAMES:
        p = GA.theta_spec(name)
        assert th[name] == pytest.approx(p.coerce(p.low)) and th_hi[name] == pytest.approx(p.coerce(p.high))
    sel = GA.THETA_HEAD_NAMES.index("selection_ratio")
    u = np.zeros(GA.N_THETA)
    u[sel] = 1.0
    d = GA.GrammarActionSpace.to_terminals([0, 0, 0, 0, 0, 0, 0])
    rec = GA.grammar_action_to_recipe([0, 0, 0, 0, 0, 0, 0], 30, 5, GA.decode_theta(u))
    assert d[1] == "Truncation" and rec.selection.ratio == pytest.approx(0.9)
    spec = G.parse_derivation(d, GA.decode_theta(u))
    assert set(spec.theta) <= set(GA.THETA_HEAD_NAMES)


def test_grammar_env_theta_head_runs_and_reports_inactive():
    from pateda.rl.grammar_align import GrammarActionSpace, N_THETA
    from pateda.rl.grammar_env import GrammarEDAEnv
    env = GrammarEDAEnv(theta_head=True, **_suite(dims=(20,)), pop_size=30, budget=4)
    env.reset(seed=1)
    rng = np.random.default_rng(0)
    for _ in range(3):
        d = GrammarActionSpace.random_action(rng)
        _, r, _, _, info = env.step({"discrete": d, "theta": rng.uniform(-1, 1, N_THETA)})
        assert not info["failed"] and isinstance(info["inactive_theta"], list)
    plain = GrammarEDAEnv(**_suite(dims=(20,)), pop_size=30, budget=4)
    plain.reset(seed=1)
    plain.step(GrammarActionSpace.random_action(rng))      # the default space is unchanged


def test_audit_regressions_split_leak_pickling_budget_and_import_isolation():
    import pickle
    import subprocess
    import sys
    from pateda.rl.descriptors import SearchState, compute_descriptors
    from pateda.rl.grammar_align import GrammarActionSpace, N_THETA, THETA_HEAD_NAMES
    from pateda.rl.grammar_env import GrammarEDAEnv

    # 1. reset(seed=...) preserves SuiteSampler train / heldout split
    env_ho = H.HybridFactoredEDAEnv(**_suite(names=("nk",), dims=(16,), split="heldout"), **KW)
    for s in range(1, 8):
        _, info = env_ho.reset(seed=s)
        assert env_ho._iseed % S.HELDOUT_MOD == 0
        assert info["dim"] == env_ho.n
    env_tr = H.HybridFactoredEDAEnv(**_suite(names=("nk",), dims=(16,), split="train"), **KW)
    for s in (5, 10, 15):
        env_tr.reset(seed=s)
        assert env_tr._iseed % S.HELDOUT_MOD != 0

    # 2. suite_env_kwargs with different instance_seed diversifies workers without shared sampler
    kw = _suite(names=("nk", "trap5"), dims=(16, 20), split="train")
    Pref = PR.with_preference(O.OperatorHybridEnv)
    e1 = Pref(**kw, **KW, instance_seed=101)
    e2 = Pref(**kw, **KW, instance_seed=202)
    assert e1.sampler is not e2.sampler
    _, i1 = e1.reset()
    _, i2 = e2.reset()
    assert i1["lambda"] != i2["lambda"]
    assert pickle.loads(pickle.dumps(Pref)) == Pref
    with pytest.raises(ValueError):
        Pref(**kw, **KW, lam_max=0.0)

    # 3. OperatorHybridEnv GuidedHC respects eval_budget and step() after done=True is a no-op
    env_hc = O.OperatorHybridEnv(**_suite(names=("trap5",), dims=(20,)), pop_size=20, budget=10,
                                 eval_budget=35, reward="aocc_evals")
    env_hc.reset(seed=1)
    d = [0] * O.N_DISC
    d[O.H_HC] = 1
    act = np.concatenate([d, [0, 0, 0, 0, 1.0, 0.0]])
    _, r1, done1, _, _ = env_hc.step(act)
    assert done1 and env_hc.evals <= 40                   # no 470-eval overshoot after budget reached
    evals_after = env_hc.evals
    _, r2, done2, _, _ = env_hc.step(act)
    assert done2 and r2 == 0.0 and env_hc.evals == evals_after

    # 4. Zero-mean QUBO and prev_std==0 do not explode descriptors; aocc_from_fitness_log edge cases
    st = SearchState(budget=10, range0=10.0, best_so_far=5.0, prev_best=5.0, prev_mean=10.0, prev_std=0.0)
    obs = compute_descriptors(np.zeros((10, 4), int), np.array([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5], float),
                              np.full(4, 2), st, np.random.default_rng(0))
    assert np.all(np.isfinite(obs)) and np.max(np.abs(obs)) <= 100.0
    assert aocc_from_fitness_log([[5.0], [5.0]], opt=5.0, ref0=5.0, budget=4) == 1.0
    assert np.isnan(aocc_from_fitness_log([1.0, 2.0], opt=float("nan"), ref0=0.0, budget=4))
    assert PR.pareto_front([{"quality": float("nan"), "time": 0.1}, {"quality": 0.8, "time": 1.0}]) == [
        {"quality": 0.8, "time": 1.0}
    ]

    # 5. action_log sanitizes gated-off mpc on MoT and keeps non-suite factories as fid<k>
    from pateda.rl import factored as F
    mot_act = np.zeros(O.N_DISC + O.N_CONT_OPS)
    mot_act[H.H_MODEL] = F.MODELS.index("MoT")
    mot_act[3] = 1                                        # mpc gated off for MoT
    assert AL.describe_action(mot_act)["mpc"] == 0

    # 6. GrammarEDAEnv caches on active theta only (inactive theta changes don't reset PBIL)
    assert "prune_K" in THETA_HEAD_NAMES
    genv = GrammarEDAEnv(theta_head=True, **_suite(dims=(20,)), pop_size=20, budget=4)
    genv.reset(seed=1)
    pbil_idx = GrammarActionSpace.from_terminals(
        ["RandomInit", "Truncation", "LearnPBIL", "empty", "SampleFDA", "Elitist",
         "no_local_opt", "no_mutation", "MaxGenerations"])
    u1 = np.zeros(N_THETA)
    u2 = np.zeros(N_THETA)
    u2[THETA_HEAD_NAMES.index("tournament_size")] = 1.0   # inactive for Truncation + PBIL
    r_a = genv._resolve_recipe({"discrete": pbil_idx, "theta": u1})
    r_b = genv._resolve_recipe({"discrete": pbil_idx, "theta": u2})
    assert r_a is r_b

    # 7. hybrid_ops and action_log do not eagerly import torch
    code = (
        "import sys, pateda.rl.hybrid_ops, pateda.rl.action_log; "
        "assert 'torch' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # 8. suite rejects n <= 0
    for fam in ("trap5", "steptrap7", "hiff"):
        with pytest.raises(ValueError):
            S.make_suite_problem(fam, 0, 1)


def test_factored_env_gate_7c_is_deterministic_including_treem_and_mot():
    from pateda.rl.factored import FactoredEDAEnv, HEAD_SIZES, MODELS
    from pateda.rl.factored_selftest import phase7_env

    assert phase7_env() is True

    # Explicitly exercise TreeEDAM and MoT (with and without MPC) twice from clean resets
    for model_name in ("TreeEDAM", "MoT", "PBIL", "MNFDA"):
        m_idx = MODELS.index(model_name)
        for mpc in (0, 1):
            a = [m_idx, 0, 1, mpc, 0, 2, 0, 0, 1, 1]
            runs = []
            for _ in range(2):
                env = FactoredEDAEnv(pop_size=40, budget=3, fixed_instance=(19, 16, 3))
                env.reset()
                runs.append([env.step(a)[4]["best_so_far"] for _ in range(3)])
            assert runs[0] == runs[1], f"{model_name} (mpc={mpc}) non-deterministic: {runs}"
