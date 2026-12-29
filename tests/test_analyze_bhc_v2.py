"""analyze_pbo_bhc.py with a second-round root: TIE levels must not be merged, the baseline cell of the root is the baseline."""
import importlib.util
import os
import sys

import pandas as pd
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_TAG = "jts-L.probe_mpc-A.0.01-S.hyb-K.1-M.single-R.rts-W.prop-RHO.0.5-AL.0-FA.worst"
V1_ALL = os.path.join(_ROOT, "results", "pbo_bhc_report", "all_runs.csv")
S1_ALL = os.path.join(_ROOT, "results", "pbo_s1_report", "all_runs.csv")
pytestmark = pytest.mark.skipif(not (os.path.exists(V1_ALL) and os.path.exists(S1_ALL)), reason="needs the local report data")


@pytest.fixture(scope="module")
def v2_runs(tmp_path_factory):
    d0 = pd.read_csv(V1_ALL, low_memory=False)
    d1 = d0.copy()
    d1["tag"] = d1["tag"] + "-TIE.1"                                    # a second tie level with the same labels
    s1 = pd.read_csv(S1_ALL, low_memory=False)
    base = s1[s1["tag"] == BASE_TAG]
    assert len(base) == 750
    p = tmp_path_factory.mktemp("runs")
    pd.concat([d0, d1, base], ignore_index=True).to_csv(p / "all_runs.csv", index=False)
    return str(p)


def _load(runs, ties, rep):
    os.environ["PBO_BHC_RUNS"], os.environ["PBO_BHC_REP"] = runs, rep
    if ties is None:
        os.environ.pop("PBO_BHC_TIES", None)
    else:
        os.environ["PBO_BHC_TIES"] = ties
    spec = importlib.util.spec_from_file_location("analyze_bhc_v2_test", os.path.join(_ROOT, "scripts", "analyze_pbo_bhc.py"))
    sys.path.insert(0, os.path.join(_ROOT, "scripts"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_guard_filter_and_in_root_baseline(v2_runs, tmp_path):
    m = _load(v2_runs, None, str(tmp_path))
    with pytest.raises(SystemExit):
        m.load_runs()                                                   # two tie levels, none selected
    for ties in ("0", "1"):
        m = _load(v2_runs, ties, str(tmp_path))
        d = m.load_runs()
        counts = d[d["origin"] == "E16"].groupby("cfg").size()
        assert set(counts.index) == set(m.BHC) | {m.BASE}
        assert (counts[m.BHC] == 750).all()                             # 5 seeds x 150 cells: the levels are not merged
        assert counts[m.BASE] == 750                                    # baseline from the root itself
        assert set(d[d["origin"] == "ref"]["cfg"]) == {"SG R-", "DIR R-"}   # no second baseline from the S1 report
