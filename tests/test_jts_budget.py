"""IOH-counted evaluations never exceed the cap, including learner ascent, probes and MPC rows."""
import numpy as np
import pytest

ioh = pytest.importorskip("ioh")

from pateda.algorithms.jts import build_jts


def _ioh_run(tag, cap, n=24, pop=100, fid=1, seed=1):
    p = ioh.get_problem(fid, instance=1, dimension=n, problem_class=ioh.ProblemClass.PBO)
    e = build_jts(tag, n, lambda x: float(p(np.asarray(x, dtype=int))), pop,
                  cap_evals=cap, seed=seed)
    e.run()
    return p.state.evaluations, e


TAGS = [
    "jts-L.sparse_gtest-S.part-M.single-R.por-W.prop",
    "jts-L.sparse_gtest-S.full-M.none-R.trunc-W.uniform",
    "jts-L.diag_clean-S.part-M.single-R.por-W.prop-ASC.0.5",
    "jts-L.diag_clean-S.hyb-RHO.0.5-M.m3kmpc-R.por-W.prop-ASC.0.3",
    "jts-L.probe_mpc-S.part-M.single-R.por-W.prop",
    "jts-L.fb_direct-S.hyb-RHO.0.25-M.m3clamp-R.por-W.prop-HR.trunc",
]


@pytest.mark.parametrize("tag", TAGS)
@pytest.mark.parametrize("cap", [100, 250, 1000, 1234])
def test_ioh_evals_at_most_cap(tag, cap):
    evals, e = _ioh_run(tag, cap)
    assert evals <= cap
    assert evals == e.n_evaluations
    if cap % 100 == 0:
        assert evals == cap or e.generation * 100 >= cap - 100


def test_ascent_is_charged_to_the_cap():
    cap = 1500
    e_ascent_evals, e = _ioh_run("jts-L.diag_clean-S.part-M.single-R.por-W.prop-ASC.0.5", cap)
    assert e.learner.ascent_total_evals > 0
    e_plain, _ = _ioh_run("jts-L.nmi-S.part-M.single-R.por-W.prop", cap)
    assert e_ascent_evals <= cap and e_plain <= cap
    assert e.generation < 1500 // 100
