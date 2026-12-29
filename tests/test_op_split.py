"""Adaptive split of a generation among full sampling, partial sampling and BHC (OSPLIT.worst)."""
import importlib.util
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from pateda.algorithms.jts import build_jts, format_tag, parse_tag  # noqa: E402
from pateda.sampling.op_split import OperatorSplit, allocate_proportional, uniform_split  # noqa: E402

TAG = "jts-L.probe_mpc-A.0.01-S.hyb-K.1-M.single-R.rts-W.prop-RHO.0.5-AL.0-TIE.1-FA.worst-BHC.B-BS.fit-OSPLIT.worst"


def test_uniform_split_and_remainder():
    assert uniform_split(300) == [100, 100, 100]
    assert uniform_split(301) == [101, 100, 100]
    assert uniform_split(302) == [101, 101, 100]
    assert sum(uniform_split(1007)) == 1007


def test_allocate_proportional_sums_floors_and_order():
    a = allocate_proportional(100, [0.5, 0.25, 0.25], min_floor=5)
    assert sum(a) == 100 and a[0] > a[1] >= a[2] and min(a) >= 5
    b = allocate_proportional(100, [1.0, 0.0, 0.0], min_floor=5)
    assert b == [90, 5, 5]
    assert allocate_proportional(10, [1, 0, 0], min_floor=5) == [4, 3, 3]          # floors infeasible: uniform
    assert allocate_proportional(99, [0, 0, 0], min_floor=1) == [33, 33, 33]       # zero weights: uniform
    for tot in (60, 61, 640, 3201):
        w = np.random.default_rng(tot).random(3)
        assert sum(allocate_proportional(tot, w, min_floor=3)) == tot


def test_matches_the_tri_model_allocation_rule():
    spec = importlib.util.find_spec("pateda.sampling.tri_model")
    if spec is None:
        pytest.skip("tri_model not available")
    from pateda.sampling.tri_model import _allocate_proportional
    for tot, w in ((300, [0.2, 0.5, 0.3]), (641, [0.9, 0.05, 0.05]), (100, [0.0, 1.0, 0.0])):
        assert allocate_proportional(tot, w, min_floor=1) == _allocate_proportional(tot, np.array(w), min_floor=1)


def test_worst_improvement_rule():
    s = OperatorSplit(floor_frac=0.05)
    assert s.allocate(300) == (100, 100, 100) and s.fallback                         # generation 0: uniform
    s.observe([100, 100, 100], [0, 0, 0])
    assert s.allocate(300) == (100, 100, 100) and s.fallback                         # total stagnation: uniform
    s.observe([100, 100, 100], [50, 25, 25])                                          # rates 0.25 / 0.125 / 0.125
    a = s.allocate(300)
    assert not s.fallback and sum(a) == 300 and a[0] > a[1] and a[1] == a[2] or abs(a[1] - a[2]) <= 1
    assert np.allclose(s.last_rates, [0.25, 0.125, 0.125])
    # cumulative: a long history dominates a single bad generation
    s2 = OperatorSplit(floor_frac=0.05)
    s2.allocate(300)
    s2.observe([1000, 1000, 1000], [900, 100, 100])
    s2.allocate(300)
    s2.observe([100, 100, 100], [0, 100, 100])
    a2 = s2.allocate(300)
    assert a2[0] > a2[1] > 0                                                           # operator 0 keeps the larger share
    # floor
    s3 = OperatorSplit(floor_frac=0.1)
    s3.allocate(300)
    s3.observe([100, 100, 100], [100, 0, 0])
    a3 = s3.allocate(300)
    assert a3[1] >= 30 and a3[2] >= 30 and sum(a3) == 300


def test_config_tag_and_validation():
    c = parse_tag(TAG)
    assert c.op_split == "worst" and c.op_floor == 0.05 and parse_tag(format_tag(c)) == c
    assert "OFL" not in format_tag(c)
    assert parse_tag(TAG + "-OFL.0.1").op_floor == 0.1
    for bad in ("-OSPLIT.zzz", "-OFL.0.5"):
        with pytest.raises(ValueError):
            parse_tag(TAG.replace("-OSPLIT.worst", "") + bad if bad.startswith("-OFL") else TAG.replace("-OSPLIT.worst", bad))
    with pytest.raises(ValueError):
        parse_tag("jts-L.probe_mpc-S.hyb-M.single-R.rts-OSPLIT.worst")                # needs BHC
    with pytest.raises(ValueError):
        parse_tag(TAG.replace("M.single", "M.none"))                                   # needs the MPC row


def _run(tag, n=24, pop=240, gens=14, seed=1, fitness=None):
    calls = []

    def f(x):
        calls.append(1)
        return fitness(x) if fitness else float(np.sum(x))
    a = build_jts(tag, n, f, pop, cap_evals=pop * gens, seed=seed)
    a.run(verbose=False)
    return a, len(calls)


def test_every_generation_spends_the_population_size_and_the_cap_is_exact():
    a, calls = _run(TAG)
    assert calls == 240 * 14
    for t in a.bridge.trace:
        al = t["split_alloc"]
        assert sum(al) == 240 and min(al) >= 12                                         # floor 5% of 240
        assert t["n_new"] == al[0] + al[1]                                              # sampled rows = full + partial allocation
        assert t["bhc_budget"] == al[2]
        assert sum(t["split_sampled"][:2]) == t["n_new"]
        assert t["bhc_used"] <= t["bhc_budget"]
    assert a.bridge.trace[0]["split_fallback"] == 1 and a.bridge.trace[0]["split_alloc"] == [80, 80, 80]


def test_allocation_follows_the_observed_rates():
    def leading(x):                                                                    # LeadingOnes: full-model rows rarely beat the old worst
        x = np.asarray(x)
        z = np.flatnonzero(x == 0)
        return float(len(x) if len(z) == 0 else z[0])
    a, _ = _run(TAG.replace("-OSPLIT.worst", "-OQ.0.5-OSPLIT.worst"), n=48, pop=480, gens=30, fitness=leading)
    # replay the logged observations through a fresh split: it must reproduce every logged allocation
    ref = OperatorSplit(floor_frac=0.05)
    differs = 0
    for t in a.bridge.trace:
        al = list(ref.allocate(480))
        assert al == t["split_alloc"] and sum(al) == 480
        differs += int(max(al) - min(al) > 1)
        ref.observe(t["split_sampled"], t["split_improved"])
    sp = a.bridge.split
    assert differs > 0                                                                  # the split moved away from uniform at some point
    assert sp.total_sampled.sum() == sum(sum(t["split_sampled"]) for t in a.bridge.trace)
    assert (sp.total_improved <= sp.total_sampled).all()


def test_quantile_yardstick_and_validation():
    c = parse_tag(TAG + "-OQ.0.5")
    assert c.op_q == 0.5 and parse_tag(format_tag(c)) == c and "OQ" not in format_tag(parse_tag(TAG))
    with pytest.raises(ValueError):
        parse_tag(TAG + "-OQ.1")
    a0, _ = _run(TAG, gens=10)
    a5, _ = _run(TAG + "-OQ.0.5", gens=10)
    # a higher yardstick can only lower the counts of improving offspring
    assert a5.bridge.split.total_improved.sum() <= a0.bridge.split.total_improved.sum() + 1
    assert (a5.bridge.split.total_improved < a5.bridge.split.total_sampled).any()


def test_bhc_counts_every_candidate_and_reproducible():
    a1, c1 = _run(TAG, seed=3)
    a2, c2 = _run(TAG, seed=3)
    assert c1 == c2 and [t["best"] for t in a1.bridge.trace] == [t["best"] for t in a2.bridge.trace]
    assert [t["split_alloc"] for t in a1.bridge.trace] == [t["split_alloc"] for t in a2.bridge.trace]
    sp = a1.bridge.split
    assert sp.total_sampled[2] == sum(t["bhc_used"] for t in a1.bridge.trace)         # one offspring per BHC evaluation


def test_methods_and_rules_run_and_other_variants_unchanged():
    for extra in ("-BS.ihd", "-BS.uni"):
        a, calls = _run(TAG.replace("-BS.fit", extra), gens=6)
        assert calls == 240 * 6
    a, calls = _run(TAG.replace("BHC.B", "BHC.A"), gens=6)
    assert calls == 240 * 6
    base = "jts-L.probe_mpc-A.0.01-S.hyb-K.1-M.single-R.rts-W.prop-RHO.0.5-AL.0-FA.worst-BHC.B-BS.fit"
    a, calls = _run(base, gens=6)
    assert calls == 240 * 6 and "split_alloc" not in a.bridge.trace[0]                 # fixed split: unchanged behaviour


def test_launcher_grid_and_tags():
    import re
    import subprocess
    launch = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "slurm", "launch_pbo_bhc_split_experiments.py")

    def run(*args, env=None):
        e = dict(os.environ)
        e.update(env or {})
        return subprocess.run([sys.executable, launch, "--no-skip-existing", *args], capture_output=True, text=True, env=e).stdout
    assert re.search(r"jobs \(grid / to submit\):\s+1650 / 1650", run("--summary"))
    assert re.search(r"300 / 300", run("--summary", env={"BSPLIT_VARIANTS": "split", "BSPLIT_SHARES": "fit"}))   # split + baseline
    out = run("--dims", "16", "--fids", "1")
    tags = {l.split()[6] for l in out.splitlines() if l.startswith("sbatch")}
    assert len(tags) == 11 and all(l.rstrip().endswith("results/pbo_jts_bhc_split") for l in out.splitlines() if l.startswith("sbatch"))
    cfgs = [parse_tag(t) for t in tags]
    assert all(c.learner == "probe_mpc" and c.mpc == "single" and c.full_at == "worst" for c in cfgs)
    bhc = [c for c in cfgs if c.bhc != "none"]
    assert all(c.bhc == "B" and c.ties == 1 and c.bshare in ("fit", "ihd") for c in bhc) and len(bhc) == 10
    assert sum(c.op_split == "worst" for c in bhc) == 4 and sum(c.op_q == 0.5 for c in bhc) == 2
    assert any(abs(c.bfrac - 2 / 3) < 1e-3 for c in bhc)
