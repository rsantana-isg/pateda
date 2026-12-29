"""
Comprehensive Tests for GOMEA vs PATEDA EDAs Comparison Pipeline.

Tests:
1. GOMEA solver execution with various linkage models (Univariate, BMP, LT, Filtered LT, Static LT).
2. GOMEA solver execution with fixed population size and parameterless IMS.
3. GOMEA solver execution across all 5 benchmark problems (Trap5, StepTrap7, HIFF, Ising, MAX3SAT).
4. CLI runner execution (scripts/run_gomea_eda_comparison.py) for both GOMEA and EDAs.
5. Idempotent skip behavior of the CLI runner.
6. SLURM script executable status and launcher generation (slurm/launch_gomea_eda_comparison.py).
"""

import os
import sys
import json
import stat
import subprocess
import tempfile
import pytest
import numpy as np

# Ensure repository root is on sys.path
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.p3_benchmark_problems import get_p3_problem
pytest.importorskip("gomea")
from scripts.run_gomea_solver import run_gomea_solver, build_linkage_model, GOMEABBOProblem


class TestGOMEASolver:
    """Unit and functional tests for run_gomea_solver."""

    def test_linkage_models_construction(self):
        """Verify all supported linkage models can be instantiated."""
        models = ["gom_univ", "gom_bmp", "gom_lt", "gom_flt", "gom_slt"]
        for m in models:
            lm = build_linkage_model(m, length=20, problem_name="Trap5")
            assert lm is not None

    def test_gomea_bmp_solves_trap5(self):
        """Verify BlockMarginalProduct solves Trap5 to 1.0 optimum."""
        res = run_gomea_solver(
            problem="Trap5",
            length=20,
            solver="gom_bmp",
            seed=1,
            eval_limit=10000,
        )
        assert res["success"] is True
        assert res["best_fitness"] == pytest.approx(1.0, rel=1e-5)
        assert res["evaluations"] > 0
        assert res["evaluations"] <= 10000
        assert len(res["progression"]) > 0

    def test_gomea_linkage_tree_solves_trap5(self):
        """Verify standard LT-GOMEA solves Trap5 to 1.0 optimum."""
        res = run_gomea_solver(
            problem="Trap5",
            length=20,
            solver="gom_lt",
            seed=1,
            eval_limit=10000,
        )
        assert res["success"] is True
        assert res["best_fitness"] == pytest.approx(1.0, rel=1e-5)
        assert res["evaluations"] > 0

    def test_gomea_filtered_lt_solves_trap5(self):
        """Verify Filtered LT-GOMEA (GOMEAbest) solves Trap5."""
        res = run_gomea_solver(
            problem="Trap5",
            length=20,
            solver="gom_flt",
            seed=1,
            eval_limit=10000,
        )
        assert res["success"] is True
        assert res["best_fitness"] == pytest.approx(1.0, rel=1e-5)

    def test_gomea_static_lt_solves_ising(self):
        """Verify Static LT-GOMEA solves 2D Ising Spin Glass using interaction matrix."""
        res = run_gomea_solver(
            problem="Ising",
            length=16,
            solver="gom_slt",
            seed=1,
            eval_limit=10000,
        )
        assert res["success"] is True
        assert res["best_fitness"] == pytest.approx(1.0, rel=1e-5)

    def test_gomea_fixed_pop_size(self):
        """Verify GOMEA runs with a single fixed population size."""
        res = run_gomea_solver(
            problem="Trap5",
            length=20,
            solver="gom_lt",
            seed=1,
            eval_limit=10000,
            pop_size=50,
        )
        assert res["final_pop_size"] == 50
        assert res["scheme"] == "single_population"
        assert res["best_fitness"] == pytest.approx(1.0, rel=1e-5)

    @pytest.mark.parametrize("prob_name,dim", [
        ("Trap5", 20),
        ("StepTrap7", 21),
        ("HIFF", 16),
        ("Ising", 16),
        ("MAX3SAT", 20),
    ])
    def test_gomea_all_problems(self, prob_name, dim):
        """Verify LT-GOMEA runs across all 5 benchmark problems."""
        res = run_gomea_solver(
            problem=prob_name,
            length=dim,
            solver="gom_lt",
            seed=1,
            eval_limit=10000,
        )
        assert "evaluations" in res
        assert "best_fitness" in res
        assert 0.0 <= res["best_fitness"] <= 1.0 + 1e-6
        assert res["elapsed_seconds"] > 0.0


class TestGOMEAEDARunnerCLI:
    """Test CLI runner scripts/run_gomea_eda_comparison.py."""

    def test_cli_runner_gomea(self):
        """Verify CLI runner successfully executes GOMEA and writes JSON."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            cmd = [
                sys.executable,
                "scripts/run_gomea_eda_comparison.py",
                "Trap5",
                "20",
                "gom_lt",
                "1",
                "5000",
                tmp_dir,
                "auto",
                "0",
                "proportional",
            ]
            run_res = subprocess.run(cmd, capture_output=True, text=True)
            assert run_res.returncode == 0, f"Error: {run_res.stderr}"

            # Check output file
            expected_json = os.path.join(
                tmp_dir, "res_Trap5_d20_gom_lt_s1_b5000_auto_fihc0_wproportional.json"
            )
            assert os.path.exists(expected_json)

            with open(expected_json, "r") as f:
                data = json.load(f)
            assert data["solver"] == "gom_lt"
            assert data["problem"] == "Trap5"
            assert data["success"] is True

            # Test idempotence (skip)
            run_res2 = subprocess.run(cmd, capture_output=True, text=True)
            assert run_res2.returncode == 0
            assert "[SKIP]" in run_res2.stdout

    def test_cli_runner_eda(self):
        """Verify CLI runner successfully executes PATEDA EDAs and writes JSON."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            cmd = [
                sys.executable,
                "scripts/run_gomea_eda_comparison.py",
                "Trap5",
                "20",
                "tree",
                "1",
                "1000",
                tmp_dir,
                "auto",
                "0",
                "proportional",
            ]
            run_res = subprocess.run(cmd, capture_output=True, text=True)
            assert run_res.returncode == 0, f"Error: {run_res.stderr}"

            expected_json = os.path.join(
                tmp_dir, "res_Trap5_d20_tree_s1_b1000_auto_fihc0_wproportional.json"
            )
            assert os.path.exists(expected_json)

            with open(expected_json, "r") as f:
                data = json.load(f)
            assert data["solver"] == "tree"
            assert "Trap5" in data["problem"]
            assert data["weighting"] == "proportional"


class TestSlurmScripts:
    """Test SLURM batch script and launcher generator."""

    def test_slurm_script_exists_and_executable(self):
        """Verify slurm/slurm_gomea_eda_comparison.sh exists and is executable."""
        sh_path = os.path.join(_ROOT, "slurm", "slurm_gomea_eda_comparison.sh")
        assert os.path.exists(sh_path)
        mode = os.stat(sh_path).st_mode
        assert bool(mode & stat.S_IXUSR) or bool(mode & stat.S_IXGRP) or bool(mode & stat.S_IXOTH)

    def test_launch_script_generation(self):
        """Verify slurm/launch_gomea_eda_comparison.py generates valid sbatch commands."""
        cmd = [
            sys.executable,
            "slurm/launch_gomea_eda_comparison.py",
            "--problems", "Trap5,HIFF",
            "--algorithms", "gom_lt,tree",
            "--seeds", "1-2",
        ]
        run_res = subprocess.run(cmd, capture_output=True, text=True)
        assert run_res.returncode == 0, f"Error: {run_res.stderr}"
        lines = [ln for ln in run_res.stdout.splitlines() if ln.startswith("sbatch")]
        # Trap5: 3 dims; HIFF: 4 dims -> 7 dim configurations * 2 algos * 2 seeds = 28 commands
        assert len(lines) == 28
        for ln in lines:
            assert "slurm/slurm_gomea_eda_comparison.sh" in ln
            assert "proportional" in ln
