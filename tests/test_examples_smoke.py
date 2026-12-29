"""Smoke tests: the fast examples run to completion (exit code 0) from the new folder layout.

Only quick scripts are listed; long-running studies are excluded on purpose.  Each script is
executed in a scratch directory (so any figures/files it writes do not pollute the tree) with
a non-interactive matplotlib backend.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

FAST = [
    "01_getting_started/umda_onemax.py",
    "01_getting_started/discrete_eda_examples.py",
    "02_discrete_single_objective/markov_chains_and_mixtures/test_mteda.py",
    "04_multi_objective/pareto_archive_and_tracker.py",
    "05_components/restarts_and_budget/stopping_conditions.py",
    "06_inference_and_sampling/kmpc_exact_inference.py",
    "07_knowledge_extraction_and_visualization/dependency_and_selection_analysis.py",
    "07_knowledge_extraction_and_visualization/network_measures_and_plots.py",
    "07_knowledge_extraction_and_visualization/gaussian_network_analysis.py",
    "08_prior_knowledge_and_constraints/fixed_factorization_fda.py",
    "08_prior_knowledge_and_constraints/biased_initialization.py",
    "09_pipelines_and_autoconfig/model_operators_modmod_modconv.py",
]


def test_every_listed_example_exists():
    missing = [p for p in FAST if not (EXAMPLES / p).is_file()]
    assert not missing, missing


@pytest.mark.parametrize("script", FAST)
def test_example_runs(script, tmp_path):
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="2",
               PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    args = [sys.executable, str(EXAMPLES / script)]
    if script.startswith("07_"):
        args.append(str(tmp_path))                 # figures go to the scratch directory
    res = subprocess.run(args, cwd=tmp_path, env=env, capture_output=True, text=True,
                         timeout=300)
    assert res.returncode == 0, res.stderr[-2000:]
