"""
Unit and integration tests for the P3 / LTGA / HBOA vs PATEDA EDAs comparison framework.

Verifies:
1. Benchmark problem parity for all 5 problems (Trap5, StepTrap7, HIFF, Ising, MAX3SAT).
2. Global optimum is 1.0 and is achieved by the known ground states.
3. External solvers (P3, FIHC) run via subprocess and parse .dat outputs correctly.
4. All selected PATEDA EDAs (UMDA, Tree-EDA, MK-EDA, MN-FDA, MN-FDAG, MN-FDAG-R, Bounded-BN, K2, BIC)
   execute correctly and use Cython acceleration.
5. Budget-tracking evaluator accurately counts evaluations across populations and local search.
6. End-to-end runner script works atomically and idempotently.
"""

import os
import sys
import json
import tempfile
import numpy as np
import pytest

# Ensure repository root is in path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.p3_benchmark_problems import (
    get_p3_problem,
    create_trap5_problem,
    create_step_trap7_problem,
    create_hiff_problem,
    create_ising_problem,
    create_max3sat_problem,
)
from scripts.run_p3_solver import run_p3_external_solver
from scripts.run_pateda_solver import run_pateda_eda, BudgetTrackingEvaluator
from pateda._accelerated import has_c_problems, has_c_mutual_info, has_c_ktree


@pytest.mark.skipif(
    not (has_c_problems() or has_c_mutual_info() or has_c_ktree()),
    reason="compiled extensions disabled or not built (pure-Python run)",
)
def test_cython_accelerations_active():
    """Verify that Cython modules for problems, mutual info, and ktree are active."""
    assert has_c_problems(), "c_problems Cython acceleration must be available"
    assert has_c_mutual_info(), "c_mutual_info Cython acceleration must be available"
    assert has_c_ktree(), "c_ktree Cython acceleration must be available"


@pytest.mark.parametrize("prob_name,length,seed", [
    ("Trap5", 20, 0),
    ("StepTrap7", 21, 0),
    ("HIFF", 16, 0),
    ("Ising", 16, 0),
    ("MAX3SAT", 20, 0),
])
@pytest.mark.external
def test_p3_benchmark_problems_evaluation(prob_name, length, seed):
    """Test problem initialization, evaluation shapes, bounds, and optimal solutions."""
    prob = get_p3_problem(prob_name, length=length, seed=seed)
    assert prob.length == length
    assert prob.optimum == 1.0
    assert prob.interaction_matrix is not None
    assert prob.interaction_matrix.shape == (length, length)

    # If known ground truth solution is available, verify it evaluates to 1.0
    if prob.optimal_solution is not None:
        f_opt = float(prob.evaluate(prob.optimal_solution))
        assert np.isclose(f_opt, 1.0, atol=1e-5), f"{prob_name} optimal solution failed: {f_opt}"

    # Test single individual evaluation
    x = np.zeros(length, dtype=np.int64)
    f_single = prob.evaluate(x)
    assert isinstance(f_single, (float, np.floating))
    assert 0.0 <= f_single <= 1.0

    # Test population evaluation
    pop = np.random.randint(0, 2, size=(8, length), dtype=np.int64)
    scores = prob.evaluate(pop)
    assert isinstance(scores, np.ndarray)
    assert scores.shape == (8,)
    assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


def test_budget_tracking_evaluator():
    """Verify that BudgetTrackingEvaluator accurately counts evaluations and stops at target."""
    prob = get_p3_problem("Trap5", length=20, seed=0)
    tracker = BudgetTrackingEvaluator(prob.eval_fn, eval_limit=50, target_fitness=1.0 - 1e-6)

    # Evaluate 20 solutions
    pop20 = np.random.randint(0, 2, size=(20, 20), dtype=np.int64)
    tracker(pop20)
    assert tracker.n_evals == 20
    assert len(tracker.progression) >= 1

    # Evaluate the optimum solution (all ones)
    opt = np.ones(20, dtype=np.int64)
    try:
        tracker(opt)
    except Exception:
        pass

    assert tracker.reached_target is True
    assert tracker.best_fitness == 1.0
    assert tracker.evals_to_best == 21


@pytest.mark.external


def test_external_p3_solver_run():
    """Verify executing P3 and FIHC on Trap5 via subprocess."""
    res_p3 = run_p3_external_solver(solver="p3", problem="Trap5", length=20, seed=1, eval_limit=5000)
    assert res_p3["solver"] == "p3"
    assert res_p3["length"] == 20
    assert res_p3["success"] is True
    assert np.isclose(res_p3["best_fitness"], 1.0)
    assert res_p3["evaluations"] > 0
    assert res_p3["elapsed_seconds"] >= 0.0
    assert len(res_p3["progression"]) >= 1

    res_fihc = run_p3_external_solver(solver="fihc", problem="Trap5", length=20, seed=1, eval_limit=1000)
    assert res_fihc["solver"] == "fihc"
    assert res_fihc["evaluations"] > 0


@pytest.mark.parametrize("algo", [
    "umda",
    "tree",
    "mk_eda",
    "mnfda",
    "mnfdag",
    "mnfdag_r",
    "bounded_bn",
    "k2",
    "bic",
])
def test_pateda_edas_execution(algo):
    """Verify that each selected PATEDA EDA runs and produces valid result format."""
    prob = get_p3_problem("Trap5", length=20, seed=0)
    res = run_pateda_eda(
        algorithm=algo,
        problem=prob,
        seed=123,
        eval_limit=200,
        pop_size=20,
        n_gen=5,
    )
    assert res["solver"] == algo
    assert res["problem"] == prob.name
    assert res["length"] == 20
    assert 0.0 <= res["best_fitness"] <= 1.0
    assert res["evaluations"] > 0
    assert res["evaluations"] <= 200
    assert isinstance(res["success"], bool)
    assert res["elapsed_seconds"] >= 0.0


def test_parameterless_doubling_schedule():
    """Verify that the doubling schedule runs without pop_size specified."""
    prob = get_p3_problem("Trap5", length=20, seed=0)
    res = run_pateda_eda(
        algorithm="tree",
        problem=prob,
        seed=42,
        eval_limit=300,
        pop_size=None,  # triggers doubling schedule
    )
    assert res["final_pop_size"] >= 20
    assert res["evaluations"] <= 300


def test_memetic_fihc_option():
    """Verify that enabling memetic FIHC local search works with global evaluation tracking."""
    prob = get_p3_problem("Trap5", length=20, seed=0)
    res = run_pateda_eda(
        algorithm="tree",
        problem=prob,
        seed=42,
        eval_limit=300,
        pop_size=20,
        n_gen=5,
        use_fihc=True,
    )
    assert res["use_fihc"] is True
    assert res["evaluations"] <= 300


def test_weighting_modes():
    """Verify that both proportional and uniform weighting execute correctly."""
    prob = get_p3_problem("Trap5", length=20, seed=0)
    res_prop = run_pateda_eda(
        algorithm="tree",
        problem=prob,
        seed=42,
        eval_limit=300,
        pop_size=20,
        n_gen=5,
        weighting="proportional",
    )
    assert res_prop["weighting"] == "proportional"

    res_unif = run_pateda_eda(
        algorithm="tree",
        problem=prob,
        seed=42,
        eval_limit=300,
        pop_size=20,
        n_gen=5,
        weighting="uniform",
    )
    assert res_unif["weighting"] == "uniform"


@pytest.mark.external


def test_run_p3_eda_comparison_cli(tmp_path):
    """Verify running scripts/run_p3_eda_comparison.py end-to-end via subprocess with weighting."""
    out_dir = str(tmp_path)
    cmd = [
        sys.executable,
        os.path.join(ROOT, "scripts", "run_p3_eda_comparison.py"),
        "Trap5", "20", "p3", "1", "2000", out_dir, "auto", "0", "proportional"
    ]
    import subprocess
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"Error: {proc.stderr}"

    expected_file = os.path.join(out_dir, "res_Trap5_d20_p3_s1_b2000_auto_fihc0_wproportional.json")
    assert os.path.exists(expected_file)

    with open(expected_file, "r") as f:
        data = json.load(f)
    assert data["solver"] == "p3"
    assert data["success"] is True
    assert data["best_fitness"] == 1.0

    # Test idempotence (skip when result exists)
    proc2 = subprocess.run(cmd, capture_output=True, text=True)
    assert proc2.returncode == 0
    assert "[SKIP]" in proc2.stdout

    # Test running EDA with proportional weighting
    cmd_eda = [
        sys.executable,
        os.path.join(ROOT, "scripts", "run_p3_eda_comparison.py"),
        "Trap5", "20", "tree", "1", "1000", out_dir, "20", "0", "proportional"
    ]
    proc_eda = subprocess.run(cmd_eda, capture_output=True, text=True)
    assert proc_eda.returncode == 0
    expected_eda_file = os.path.join(out_dir, "res_Trap5_d20_tree_s1_b1000_p20_fihc0_wproportional.json")
    assert os.path.exists(expected_eda_file)
    with open(expected_eda_file, "r") as f:
        eda_data = json.load(f)
    assert eda_data["solver"] == "tree"
    assert eda_data["weighting"] == "proportional"
