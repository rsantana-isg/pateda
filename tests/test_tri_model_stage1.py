"""Stage 1 of the TriModel study: ensemble members, hybrid sampling and the launcher."""
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from pateda.algorithms.jts import build_jts, format_tag, parse_tag
from pateda.learning.tri_model import LearnTriModel
from pateda.sampling.tri_model import SampleTriModel, TriModelBridge

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "jts-L.tri_model-A.0.01-S.full-M.none-R.rts-W.prop"
HYB = "jts-L.tri_model-A.0.01-S.hyb-K.1-M.none-R.rts-W.prop-RHO.0.5"


def test_tags_and_validation():
    for t in (BASE + "-MEM.s", BASE + "-MEM.ts", BASE + "-MEM.us", HYB, HYB + "-SPLIT.improvement", BASE + "-SPLIT.improvement-TT.worst"):
        c = parse_tag(t)
        assert parse_tag(format_tag(c)) == c
    assert parse_tag(BASE + "-MEM.s").tri_members == "s" and parse_tag(BASE).tri_members == "uts" and "MEM" not in format_tag(parse_tag(BASE))
    for bad in (BASE + "-MEM.x", BASE + "-MEM.u", "jts-L.tri_model-S.part-M.none-R.rts", "jts-L.tri_model-S.hyb-M.none-R.rts"):
        with pytest.raises(ValueError):
            parse_tag(bad)


def test_split_names_are_normalised_to_one_spelling():
    for old, new in (("worst_improvement", "improvement"), ("worst", "improvement"), ("succ", "improvement"), ("imp", "improvement"),
                     ("uni", "uniform"), ("corr", "correlation"), ("improvement", "improvement")):
        c = parse_tag(BASE + "-SPLIT." + old)
        assert c.tri_split == new and format_tag(c).endswith(("-SPLIT." + new) if new != "uniform" else "W.prop")
        assert format_tag(c) == format_tag(parse_tag(BASE + "-SPLIT." + new))          # one tag, one result folder
    assert SampleTriModel(100, TriModelBridge(), split_rule="worst_improvement").split_rule == "improvement"
    with pytest.raises(ValueError):
        parse_tag(BASE + "-SPLIT.zzz")


def _model(n=20, N=120, seed=0):
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 2, (N, n))
    fit = pop.sum(axis=1).astype(float)
    b = TriModelBridge()
    return LearnTriModel(k=4, bridge=b).learn(0, n, np.full(n, 2), pop, fit), pop, fit, b


def test_allocation_with_members():
    _, _, _, b = _model()
    for members, rule in (((2,), "uniform"), ((1, 2), "uniform"), ((0, 2), "uniform"), ((1, 2), "improvement"), ((0, 2), "correlation")):
        s = SampleTriModel(120, b, split_rule=rule, members=members)
        a = s.determine_allocation(120)
        assert sum(a) == 120 and all(a[m] == 0 for m in range(3) if m not in members)
        assert all(a[m] > 0 for m in members)
    b.total_sampled[:] = [100, 100, 100]
    b.total_improved[:] = [50, 90, 10]
    a = SampleTriModel(120, b, split_rule="improvement", members=(1, 2)).determine_allocation(120)
    assert a[0] == 0 and a[1] > a[2] and sum(a) == 120                              # only the active models' statistics are used
    assert SampleTriModel(120, b, members=(2,)).determine_allocation(77) == [0, 0, 77]
    with pytest.raises(ValueError):
        SampleTriModel(120, b, members=())


def test_hybrid_counts_and_parents(monkeypatch):
    model, pop, fit, b = _model()
    s = SampleTriModel(120, b, split_rule="uniform", mode="hyb", rho=0.5)
    seen = {}
    from pateda.sampling.partial import SampleInvEntropyCliquePartial
    real = SampleInvEntropyCliquePartial.sample

    def spy(self, n_vars, m, card, aux_pop=None, **kw):
        seen.setdefault("parents", []).append(np.asarray(aux_pop).copy())
        return real(self, n_vars, m, card, aux_pop=aux_pop, **kw)
    monkeypatch.setattr(SampleInvEntropyCliquePartial, "sample", spy)
    rows = s.sample(20, model, np.full(20, 2), aux_pop=pop, aux_fitness=fit, rng=np.random.default_rng(1))
    assert rows.shape == (120, 20)
    full, part, alloc = b.last_alloc_full, b.last_alloc_part, b.last_alloc
    assert sum(full) == 60 and sum(part) == 60 and [f + p for f, p in zip(full, part)] == alloc
    assert b.last_slices == [(0, alloc[0]), (alloc[0], alloc[0] + alloc[1]), (alloc[0] + alloc[1], 120)]
    parents = np.vstack(seen["parents"])
    assert parents.shape[0] == 60
    worst60 = {tuple(r) for r in pop[np.argsort(fit, kind="stable")[:60]]} - {tuple(r) for r in pop[np.argsort(-fit, kind="stable")[:60]]}
    assert not ({tuple(r) for r in parents} & worst60)                               # partial-row parents come from the best 60, not the worst 60


def test_partial_rows_change_one_family_of_their_model():
    model, pop, fit, b = _model()
    s = SampleTriModel(120, b, split_rule="uniform", members=(2,), mode="hyb", rho=0.5)
    rows = s.sample(20, model, np.full(20, 2), aux_pop=pop, aux_fitness=fit, rng=np.random.default_rng(2))
    assert b.last_alloc == [0, 0, 120] and b.last_alloc_full == [0, 0, 60] and b.last_alloc_part == [0, 0, 60]
    top = {tuple(r) for r in pop[np.argsort(-fit, kind="stable")[:60]]}
    part = rows[60:]                                                                 # the partial rows follow the full rows of the model
    dist = [min(int((np.array(p) != r).sum()) for p in top) for r in part]
    assert max(dist) <= 5 and min(dist) >= 1                                         # one family of the k=4 scaffold changed (at most 5 variables)


@pytest.mark.parametrize("extra", ["", "-MEM.s", "-MEM.ts", "-MEM.us", "-SPLIT.improvement", "-SPLIT.correlation", "-SPLIT.improvement-TT.worst"])
def test_full_sampling_variants_run_with_exact_cap(extra):
    calls = []

    def f(x):
        calls.append(1)
        return float(np.sum(x))
    a = build_jts(BASE + extra, 20, f, 200, cap_evals=200 * 8, seed=1)
    a.run(verbose=False)
    assert len(calls) == 200 * 8
    members = parse_tag(BASE + extra).tri_members
    for t in a.bridge.trace:
        assert sum(t["alloc"]) == 200 and all(t["alloc"][i] == 0 for i, c in enumerate("uts") if c not in members)


@pytest.mark.parametrize("extra", ["", "-SPLIT.improvement", "-SPLIT.correlation"])
def test_hybrid_variants_run_with_exact_cap_and_reproducible(extra):
    out = []
    for _ in range(2):
        calls = []

        def f(x):
            calls.append(1)
            return float(np.sum(x))
        a = build_jts(HYB + extra, 20, f, 200, cap_evals=200 * 8, seed=3)
        a.run(verbose=False)
        assert len(calls) == 200 * 8
        for t in a.bridge.trace:
            assert sum(t["alloc"]) == 200 and sum(t["alloc_full"]) == 100 and sum(t["alloc_part"]) == 100
        out.append((len(calls), [t["best"] for t in a.bridge.trace]))
    assert out[0] == out[1]


def test_launcher_grid():
    launch = os.path.join(_ROOT, "slurm", "launch_pbo_tri_model_experiments.py")

    def run(*args, env=None):
        e = dict(os.environ)
        e.update(env or {})
        return subprocess.run([sys.executable, launch, "--no-skip-existing", *args], capture_output=True, text=True, env=e).stdout
    assert re.search(r"jobs \(grid / to submit\):\s+1200 / 1200", run("--summary"))
    assert re.search(r"1500 / 1500", run("--summary", env={"TRI_THRESH": "mean_best,worst"}))
    assert re.search(r"150 / 150", run("--summary", env={"TRI_SPLITS": "uniform"}))
    assert re.search(r"150 / 150", run("--summary", env={"TRI_VARIANTS": "worst_improvement"}))                 # former name still accepted
    assert re.search(r"300 / 300", run("--summary", env={"TRI_VARIANTS": "improvement", "TRI_THRESH": "mean_best,worst"}))
    out = run("--dims", "16", "--fids", "1")
    tags = {l.split()[6] for l in out.splitlines() if l.startswith("sbatch")}
    cfgs = [parse_tag(t) for t in tags]
    assert len(tags) == 8 and all(c.learner == "tri_model" and c.mpc == "none" and c.replacement == "rts" for c in cfgs)
    assert sum(c.sampler == "hyb" for c in cfgs) == 2 and sorted(c.tri_members for c in cfgs).count("uts") == 5
    assert {c.tri_members for c in cfgs} == {"uts", "s", "ts", "us"}
