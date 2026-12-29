"""One-factor-at-a-time variants of the earlier S1 JT-scaffold configuration (launcher E13)."""
import importlib.util
import os
import sys
from dataclasses import fields

import numpy as np
import pytest

from pateda.algorithms.jts import build_jts, parse_tag
from pateda.replacement.niching import ParentOffspringReplacement, RestrictedTournamentReplacement
from pateda.seeding import LocalSearchArchiveInit, RandomInit

_LAUNCHER = os.path.join(os.path.dirname(__file__), "..", "slurm", "launch_pbo_s1_variants_experiments.py")


def _load_launcher(env=None, exp="E13"):
    old_env = {k: os.environ.get(k) for k in ("S1_LEARNER", "S1_VARIANTS", "S1_BLOCKS")}
    for k in old_env:
        os.environ.pop(k, None)
    os.environ.update(env or {})
    old_argv = sys.argv
    sys.argv = ["x"]
    try:
        spec = importlib.util.spec_from_file_location("s1_launcher_test", _LAUNCHER)
        A = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(A)
        a = A.L.parse_args()
        a.exp = exp
        jobs, out = A.L.build_jobs(a)
        return A, jobs, out
    finally:
        sys.argv = old_argv
        for k, v in old_env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def trap5(x):
    u = np.asarray(x).reshape(-1, 5).sum(axis=1)
    return float(np.where(u == 5, 5, 4 - u).sum())


@pytest.fixture(scope="module")
def launcher():
    return _load_launcher()


def _diff(t1, t2):
    a, b = parse_tag(t1), parse_tag(t2)
    return {f.name for f in fields(a) if getattr(a, f.name) != getattr(b, f.name)}


def test_baseline_is_the_earlier_s1_configuration(launcher):
    A, _, _ = launcher
    c = parse_tag(A.variant_tag("base"))
    assert c.learner == "probe_mpc"                       # k-tree + 2n-evaluation probing (earlier active_probe_dyn / mpc_probe)
    assert (c.sampler, c.k_blocks, c.mpc, c.replacement, c.weighting) == ("part", "1", "single", "por", "prop")
    assert (c.sel, c.init, c.align, c.tw_k, c.cs, c.forbid, c.rho) == (0.5, "rand", 0, 8, "inv", 1, 0.0)
    assert (c.acc, c.fix_at, c.kmode, c.ties) == (0.0, 0, "fixed", 0)    # none of the later components


@pytest.mark.parametrize("variant, axes", [("rtr", {"replacement"}), ("hyb50", {"sampler", "rho"}),
                                           ("boltz", {"weighting", "sel"}), ("arch", {"init"}),
                                           ("hyb50w", {"sampler", "rho", "full_at"}), ("acc", {"acc"})])
def test_each_variant_changes_exactly_one_component(launcher, variant, axes):
    A, _, _ = launcher
    assert _diff(A.variant_tag("base"), A.variant_tag(variant)) == axes


def test_hyb50w_differs_from_hyb50_only_in_the_placement(launcher):
    A, _, _ = launcher
    assert _diff(A.variant_tag("hyb50"), A.variant_tag("hyb50w")) == {"full_at"}


def test_grid_is_1050_jobs_of_5_seeds(launcher):
    A, jobs, out = launcher
    assert len(jobs) == 1050
    assert {j["tag"] for j in jobs} == {A.variant_tag(v) for v in A.VARIANTS}
    assert {j["fid"] for j in jobs} == set(range(1, 26))
    assert {j["dim"] for j in jobs} == {16, 64, 100}
    assert {j["pop"] // j["dim"] for j in jobs} == {10, 50}
    assert {j["seed"] for j in jobs} == {1}                                  # one block = seeds 1-5
    assert all(j["cap"] == 101 * j["pop"] for j in jobs)                     # the earlier cap rule
    assert len({(j["tag"], j["fid"], j["dim"], j["pop"]) for j in jobs}) == 1050


def test_launcher_options():
    A, jobs, _ = _load_launcher({"S1_VARIANTS": "base,arch"})
    assert len(jobs) == 300
    A, jobs, _ = _load_launcher({"S1_BLOCKS": "1,6"})
    assert len(jobs) == 2100
    A, jobs, _ = _load_launcher({"S1_LEARNER": "direct"})
    assert len(jobs) == 1050 and all(parse_tag(j["tag"]).learner == "direct" for j in jobs)
    with pytest.raises(SystemExit):
        _load_launcher({"S1_VARIANTS": "base,nope"})


def _components(tag, n=30, pop=100, cap_gens=6, seed=2):
    alg = build_jts(tag, n, trap5, pop, cap_evals=cap_gens * pop, seed=seed)
    return alg, alg._eda.components


def test_components_of_each_variant(launcher):
    A, _, _ = launcher
    pop = 100
    alg, c = _components(A.variant_tag("base"), pop=pop)
    assert isinstance(c.seeding, RandomInit) and c.selection.ratio == 0.5
    assert alg._eda.selection_weighting == "proportional"
    por = c.replacement.inner
    assert isinstance(por, ParentOffspringReplacement) and por.window_size == 1 and not por.allow_equal

    alg, c = _components(A.variant_tag("rtr"), pop=pop)
    assert isinstance(c.replacement.inner, RestrictedTournamentReplacement)
    assert c.replacement.inner.window_size == max(2, pop // 20)
    assert isinstance(c.seeding, RandomInit) and c.selection.ratio == 0.5       # nothing else changed

    alg, c = _components(A.variant_tag("boltz"), pop=pop)
    assert c.selection.ratio == 1.0 and alg._eda.selection_weighting == "boltzmann" and alg._eda.weighting_beta == 1.5
    assert isinstance(c.seeding, RandomInit) and isinstance(c.replacement.inner, ParentOffspringReplacement)

    alg, c = _components(A.variant_tag("arch"), pop=pop)
    assert isinstance(c.seeding, LocalSearchArchiveInit) and c.selection.ratio == 0.5
    assert alg._eda.selection_weighting == "proportional"

    alg, c = _components(A.variant_tag("hyb50"), pop=pop)
    alg.run(verbose=False)
    full = [t["n_full"] for t in alg.bridge.trace if t.get("n_full")]
    assert full and all(f == pop // 2 for f in full)                            # 50% full rows
    assert c.sampling.base.full_at == "rand"                                    # random slots

    alg, c = _components(A.variant_tag("hyb50w"), pop=pop)
    alg.run(verbose=False)
    full = [t["n_full"] for t in alg.bridge.trace if t.get("n_full")]
    assert full and all(f == pop // 2 for f in full)
    assert c.sampling.base.full_at == "worst" and c.sampling.base.skip_worst == 0   # M.single: no slot reserved

    alg, c = _components(A.variant_tag("acc"), pop=pop)
    assert c.learning.accum_alpha == 0.8 and c.learning.fix_after == 0              # accumulate, never freeze
    alg.run(verbose=False)
    assert c.learning._bp_global is not None
    assert not any(r["reused"] for r in alg.bridge.learn_trace)                     # structure relearned every generation
    base_alg, base_c = _components(A.variant_tag("base"), pop=pop)
    assert base_c.learning.accum_alpha == 0.0


@pytest.mark.parametrize("variant", ["base", "rtr", "hyb50", "boltz", "arch", "hyb50w", "acc"])
def test_variants_respect_the_evaluation_cap(launcher, variant):
    A, _, _ = launcher
    n, pop, gens = 30, 100, 6
    alg = build_jts(A.variant_tag(variant), n, trap5, pop, cap_evals=gens * pop, seed=3)
    alg.run(verbose=False)
    ev = alg._eda.n_evaluations
    assert gens * pop - pop < ev <= gens * pop            # the 2n probe evaluations are charged inside the cap


@pytest.mark.parametrize("seed", [1, 2])
def test_baseline_reproduces_the_earlier_s1_runs_call_for_call(launcher, seed):
    from pateda.algorithms.discrete import JT_scaffold_active_probe_dyn
    A, _, _ = launcher
    n, pop, n_gen = 30, 150, 5

    def record(make):
        calls = []

        def f(x):
            calls.append(np.asarray(x, dtype=int).tobytes())
            return trap5(x)
        make(f).run(verbose=False)
        return calls

    legacy = record(lambda f: JT_scaffold_active_probe_dyn(
        n_vars=n, cardinality=2, fitness_func=f, pop_size=pop, n_gen=n_gen, selection_ratio=0.5, random_seed=seed,
        partial_sampling=1, mpc=True, replacement="parent_offspring", selection_weighting="proportional",
        clique_selection="inverse_entropy", forbid_current=True))
    jts = record(lambda f: build_jts(A.variant_tag("base"), n, f, pop, n_gen=n_gen, seed=seed))
    assert len(legacy) == (n_gen + 1) * pop + 2 * n        # population evaluations + 2n probe evaluations
    assert jts == legacy


def test_script_prints_1050_sbatch_lines_into_its_own_output_root():
    import subprocess
    env = {k: v for k, v in os.environ.items() if not k.startswith("S1_")}
    r = subprocess.run([sys.executable, _LAUNCHER, "--exp", "E13", "--no-skip-existing"], capture_output=True, text=True, env=env, timeout=300)
    lines = [l for l in r.stdout.splitlines() if l.startswith("sbatch")]
    assert r.returncode == 0 and len(lines) == 1050
    assert all(l.split()[-1] == os.path.join("results", "pbo_jts_s1_variants") for l in lines)
    assert all("slurm/slurm_pbo_jts.sh" in l for l in lines)
    # each line: seed n_runs tag fid dim pop cap instance out_root
    seed, n_runs, tag, fid, dim, pop, cap, inst, out = lines[0].split()[4:]
    assert (seed, n_runs, inst) == ("1", "5", "1") and int(cap) == 101 * int(pop)


# ----------------------------------------------------------------------------------------- E14: the 41 combinations
def test_e14_combinations_are_the_rest_of_the_full_factorial(launcher):
    A, _, _ = launcher
    combos = A.COMBINATIONS
    assert len(combos) == 41
    sizes = {}
    for n in combos:
        sizes[n.count("+") + 1] = sizes.get(n.count("+") + 1, 0) + 1
    assert sizes == {2: 14, 3: 16, 4: 9, 5: 2}
    # the full factorial: 2 x 3 x 2 x 2 x 2 = 48 = baseline + 6 single changes + 41 combinations
    tags = {A.variant_tag(n) for n in combos}
    singles = {A.variant_tag(v) for v in A.VARIANTS}
    assert len(tags) == 41 and not (tags & singles) and len(tags | singles) == 48
    assert not any("hyb50+hyb50w" in n or "hyb50w+hyb50" in n or ("hyb50" in n.split("+") and "hyb50w" in n.split("+")) for n in combos)


def test_each_combination_changes_exactly_the_union_of_its_parts(launcher):
    A, _, _ = launcher
    base = A.variant_tag("base")
    for name in A.COMBINATIONS:
        parts = name.split("+")
        union = set().union(*[_diff(base, A.variant_tag(p)) for p in parts])
        assert _diff(base, A.variant_tag(name)) == union, name


def test_e14_grid():
    A, jobs, _ = _load_launcher(exp="E14")
    assert len(jobs) == 6150
    assert {j["tag"] for j in jobs} == {A.variant_tag(n) for n in A.COMBINATIONS}
    assert all(j["cap"] == 101 * j["pop"] and j["seed"] == 1 for j in jobs)
    A, jobs, _ = _load_launcher({"S1_MAX_CHANGES": "2"}, exp="E14")
    assert len(jobs) == 2100 and len({j["tag"] for j in jobs}) == 14


def test_default_lists_both_experiments_without_overlap():
    import subprocess
    env = {k: v for k, v in os.environ.items() if not k.startswith("S1_")}
    r = subprocess.run([sys.executable, _LAUNCHER, "--no-skip-existing"], capture_output=True, text=True, env=env, timeout=300)
    lines = [l for l in r.stdout.splitlines() if l.startswith("sbatch")]
    assert r.returncode == 0 and len(lines) == 7200
    keys = {tuple(l.split()[4:12]) for l in lines}
    assert len(keys) == 7200                                           # no duplicated job


def test_a_combination_carries_all_its_components(launcher):
    A, _, _ = launcher
    alg, c = _components(A.variant_tag("rtr+arch+acc"), pop=100)
    assert isinstance(c.replacement.inner, RestrictedTournamentReplacement)
    assert isinstance(c.seeding, LocalSearchArchiveInit)
    assert c.learning.accum_alpha == 0.8 and c.learning.fix_after == 0
    alg, c = _components(A.variant_tag("hyb50w+boltz"), pop=100)
    assert c.sampling.base.full_at == "worst" and c.selection.ratio == 1.0 and alg._eda.selection_weighting == "boltzmann"


def test_all_41_combinations_build_and_respect_the_cap(launcher):
    A, _, _ = launcher
    n, pop, gens = 20, 60, 4
    for name in A.COMBINATIONS:
        alg = build_jts(A.variant_tag(name), n, trap5, pop, cap_evals=gens * pop, seed=1)
        alg.run(verbose=False)
        assert gens * pop - pop < alg._eda.n_evaluations <= gens * pop, name
