"""Second-round (v2) launchers: separate result folders, grid sizes, shared baseline tag."""
import os
import re
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(script, *args, env=None):
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run([sys.executable, os.path.join(_ROOT, "slurm", script), "--no-skip-existing", *args], capture_output=True, text=True,
                          cwd=_ROOT, env=e).stdout


def _n(out):
    m = re.search(r"jobs \(grid / to submit\):\s+(\d+) / (\d+)", out)
    return int(m.group(1))


def _roots(out):
    return {l.split()[-1] for l in out.splitlines() if l.startswith("sbatch")}


def test_grid_sizes_and_roots():
    cases = [("launch_pbo_s2_screening_v2_experiments.py", {}, 9000, "results/pbo_jts_s2_screening_v2"),
             ("launch_pbo_s2_screening_v2_experiments.py", {"S2_LEARNERS": "anchor", "S2_INIT": "rand", "S2_ACC": "none"}, 150, "results/pbo_jts_s2_screening_v2"),
             ("launch_pbo_bhc_v2_experiments.py", {}, 4950, "results/pbo_jts_bhc_v2"),
             ("launch_pbo_bhc_v2_experiments.py", {"BHC_TIES": "0", "BHC_BASELINE": "0"}, 2400, "results/pbo_jts_bhc_v2"),
             ("launch_pbo_kikuchi_experiments.py", {}, 4200, "results/pbo_jts_kikuchi_v2")]
    for script, env, n, root in cases:
        assert _n(_run(script, "--summary", env=env)) == n, (script, env)
        assert _roots(_run(script, "--dims", "16", "--fids", "1", env=env)) == {root}


def test_baseline_tag_is_the_same_everywhere_and_old_roots_are_never_used():
    t = "jts-L.probe_mpc-A.0.01-S.hyb-K.1-M.single-R.rts-W.prop-RHO.0.5-AL.0-FA.worst"
    a = _run("launch_pbo_s2_screening_v2_experiments.py", "--dims", "16", "--fids", "1", env={"S2_LEARNERS": "anchor", "S2_INIT": "rand", "S2_ACC": "none"})
    b = _run("launch_pbo_bhc_v2_experiments.py", "--dims", "16", "--fids", "1")
    assert f" {t} " in a and f" {t} " in b
    for out in (a, b):
        assert not any(r.endswith(("pbo_jts_bhc", "pbo_jts_s2_screening", "pbo_jts_s2_ap_screening", "pbo_jts_kikuchi")) for r in _roots(out))


def test_master_launcher_dispatch():
    out = subprocess.run([sys.executable, os.path.join(_ROOT, "slurm", "launch_pbo_v2.py"), "baseline", "--summary", "--no-skip-existing"], capture_output=True, text=True, cwd=_ROOT).stdout
    assert _n(out) == 150
