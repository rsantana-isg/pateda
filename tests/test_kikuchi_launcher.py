"""E17 launcher (MN-EDA / Kikuchi variant of rtr+hyb50w): grid size, tags, subsets."""
import importlib.util
import os
import re
import subprocess
import sys

from pateda.algorithms.jts import parse_tag

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LAUNCH = os.path.join(_ROOT, "slurm", "launch_pbo_kikuchi_experiments.py")


def _load(env=None):
    old_env = dict(os.environ)
    os.environ.update(env or {})
    spec = importlib.util.spec_from_file_location("launch_kik", _LAUNCH)
    m = importlib.util.module_from_spec(spec)
    old = sys.argv
    sys.argv = ["x"]
    try:
        spec.loader.exec_module(m)
        return m, m.all_tags()
    finally:
        sys.argv = old
        os.environ.clear()
        os.environ.update(old_env)


def _run(*args, env=None):
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run([sys.executable, _LAUNCH, "--no-skip-existing", *args], capture_output=True, text=True, cwd=_ROOT, env=e).stdout


def test_default_grid_is_28_configs_4200_jobs():
    m, tags = _load()
    assert len(tags) == len(set(tags)) == 28
    for t in tags:
        c = parse_tag(t)
        assert (c.learner, c.sampler, c.replacement, c.mpc, c.weighting, c.sel, c.align, c.rho, c.full_at) == \
               ("kikuchi", "hyb", "rts", "none", "prop", 0.5, 0, 0.5, "worst")
    assert re.search(r"jobs \(grid / to submit\):\s+4200 / 4200", _run("--summary"))
    cmds = [l for l in _run().splitlines() if l.startswith("sbatch")]
    assert len(cmds) == 4200 and all(c.rstrip().endswith("results/pbo_jts_kikuchi_v2") for c in cmds)
    assert all(" 1 5 jts-L.kikuchi" in c for c in cmds)


def test_sets_and_subsets():
    assert re.search(r"2400 / 2400", _run("--summary", env={"KIK_SET": "graph"}))
    assert re.search(r"1800 / 1800", _run("--summary", env={"KIK_SET": "sampler"}))
    assert re.search(r"150 / 150", _run("--summary", env={"KIK_SET": "base"}))
    assert re.search(r"450 / 450", _run("--summary", env={"KIK_SET": "graph", "KIK_GRAPHS": "chi75,gtest,ktree8"}))


def test_default_tag_is_the_paper_configuration():
    m, tags = _load({"KIK_SET": "base"})
    c = parse_tag(tags[0])
    assert (c.kik_graph, c.kik_alpha, c.kik_neigh, c.kik_gs, c.kik_reg, c.kik_corr, c.kik_prior) == ("chi", 0.75, 9, 10, "all", "none", "unit")
