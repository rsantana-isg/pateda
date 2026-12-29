"""E16 launcher (model-informed blocked hill climbing): grid size, tags, subsets."""
import importlib.util
import os
import re
import subprocess
import sys

from pateda.algorithms.jts import parse_tag

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LAUNCH = os.path.join(_ROOT, "slurm", "launch_pbo_bhc_experiments.py")


def _load():
    spec = importlib.util.spec_from_file_location("launch_bhc", _LAUNCH)
    m = importlib.util.module_from_spec(spec)
    old = sys.argv
    sys.argv = ["x"]
    try:
        spec.loader.exec_module(m)
    finally:
        sys.argv = old
    return m


def _run(*args, env=None):
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run([sys.executable, _LAUNCH, *args], capture_output=True, text=True, cwd=_ROOT, env=e).stdout


def test_sixteen_configurations_with_the_rtr_hyb50w_components():
    m = _load()
    tags = m.all_tags()
    assert len(tags) == len(set(tags)) == 16
    seen = set()
    for t in tags:
        c = parse_tag(t)
        assert (c.learner, c.sampler, c.replacement, c.mpc, c.weighting, c.sel, c.align, c.rho) == \
               ("probe_mpc", "hyb", "rts", "single", "prop", 0.5, 0, 0.5)
        assert c.bfrac == 0.2 and c.init == "rand" and c.acc == 0.0
        seen.add((c.bhc, c.bshare))
    assert seen == {(a, b) for a in "AB" for b in m.SHARES}


def test_grid_is_2400_jobs_in_its_own_folder():
    out = _run("--summary", "--no-skip-existing")
    assert re.search(r"jobs \(grid / to submit\):\s+2400 / 2400", out)
    assert "results/pbo_jts_bhc" in out
    cmds = [l for l in _run("--no-skip-existing").splitlines() if l.startswith("sbatch")]
    assert len(cmds) == 2400 and all(c.rstrip().endswith("results/pbo_jts_bhc") for c in cmds)
    assert all(" 1 5 jts-" in c for c in cmds)                       # one job = seeds 1-5


def test_subsets_by_environment():
    assert re.search(r"2400 / 2400", _run("--summary", "--no-skip-existing"))
    assert re.search(r"1200 / 1200", _run("--summary", "--no-skip-existing", env={"BHC_METHODS": "A"}))
    assert re.search(r"900 / 900", _run("--summary", "--no-skip-existing", env={"BHC_SHARES": "uni,fit,hd"}))
    assert re.search(r"4800 / 4800", _run("--summary", "--no-skip-existing", env={"BHC_BLOCKS": "1,6"}))
