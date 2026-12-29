"""E18 launcher (BHC on the Kikuchi model): grid sizes, tags, root."""
import importlib.util
import os
import re
import subprocess
import sys

from pateda.algorithms.jts import parse_tag

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LAUNCH = os.path.join(_ROOT, "slurm", "launch_pbo_kikuchi_bhc_experiments.py")


def _run(*args, env=None):
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run([sys.executable, _LAUNCH, "--no-skip-existing", *args], capture_output=True, text=True, cwd=_ROOT, env=e).stdout


def test_grid_sizes_root_and_tags():
    assert re.search(r"jobs \(grid / to submit\):\s+5850 / 5850", _run("--summary"))                       # default: plateau moves only
    assert re.search(r"11250 / 11250", _run("--summary", env={"KBHC_TIES": "0,1"}))
    assert re.search(r"5850 / 5850", _run("--summary", env={"KBHC_TIES": "0"}))
    assert re.search(r"1950 / 1950", _run("--summary", env={"KBHC_GRAPHS": "chi75"}))
    cmds = [l for l in _run("--dims", "16", "--fids", "1", env={"KBHC_GRAPHS": "chi75"}).splitlines() if l.startswith("sbatch")]
    assert len(cmds) == 13 * 2 and all(c.rstrip().endswith("results/pbo_jts_kikuchi_bhc_v2") for c in cmds)
    tags = {c.split()[6] for c in cmds}
    cfgs = [parse_tag(t) for t in tags]
    assert all(c.learner == "kikuchi" and c.mpc == "none" and c.full_at == "worst" and c.rho == 0.5 for c in cfgs)
    assert all(c.ties == 1 for c in cfgs if c.bhc != "none")                                   # plateau moves by default
    assert {(c.bhc, c.bshare) for c in cfgs if c.bhc != "none"} == {(m, s) for m in "AB" for s in ("uni", "fit", "ifit", "prob", "iprob", "rd")}
    assert sum(c.bhc == "none" for c in cfgs) == 1                      # the baseline of the anchor graph
