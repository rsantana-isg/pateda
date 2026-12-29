"""
Tests for examples/11_cli_tools/run_eda_search.py
"""

import os
import sys
import tempfile

import numpy as np
import pytest

# Allow running with or without the package installed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples", "11_cli_tools"))

from run_eda_search import (
    Problem,
    save_structure_file,
    save_samples_file,
    parse_problem,
    build_eda,
    run_eda_search,
)


class TestParseProblem:

    def test_onemax(self):
        prob = parse_problem("OneMax", 6)
        assert isinstance(prob, Problem)
        assert prob.n_vars == 6
        assert prob.fitness_func(np.ones(6, dtype=int)) == 6.0
        assert prob.fitness_func(np.zeros(6, dtype=int)) == 0.0
        assert prob.interaction_matrix.shape == (6, 6)
        assert np.all(prob.interaction_matrix == 0)

    def test_deceptive3_block_structure(self):
        prob = parse_problem("Deceptive3", 6)
        R = prob.interaction_matrix
        assert R.shape == (6, 6)
        assert R[0, 1] == 1 and R[1, 0] == 1
        assert R[0, 2] == 1 and R[2, 0] == 1
        assert R[1, 2] == 1 and R[2, 1] == 1
        assert R[0, 3] == 0 and R[0, 5] == 0
        assert np.all(np.diag(R) == 0)

    def test_trap_block_structure(self):
        prob = parse_problem("Trap", 8)
        R = prob.interaction_matrix
        assert np.array_equal(R, R.T)
        assert R[0, 3] == 1
        assert R[0, 4] == 0

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            parse_problem("NotAFunction", 10)


class TestSaveStructureFile:

    def test_empty_structure(self):
        R = np.zeros((4, 4), dtype=int)
        with tempfile.NamedTemporaryFile(mode="r", suffix=".dat", delete=False) as f:
            path = f.name
        try:
            n_edges = save_structure_file(R, path)
            assert n_edges == 0
            with open(path) as fh:
                lines = fh.read().strip().splitlines()
            assert lines == ["0"]
        finally:
            os.unlink(path)

    def test_nonempty_structure(self):
        R = np.zeros((4, 4), dtype=int)
        R[0, 1] = R[1, 0] = 1
        R[2, 3] = R[3, 2] = 1
        with tempfile.NamedTemporaryFile(mode="r", suffix=".dat", delete=False) as f:
            path = f.name
        try:
            n_edges = save_structure_file(R, path)
            assert n_edges == 2
            with open(path) as fh:
                lines = fh.read().strip().splitlines()
            assert lines[0] == "2"
            assert lines[1:] == ["0 1", "2 3"]
        finally:
            os.unlink(path)


class TestSaveSamplesFile:

    def test_solution_values_preserved(self):
        sol = np.array([1, 0, 1, 1])
        with tempfile.NamedTemporaryFile(mode="r", suffix=".dat", delete=False) as f:
            path = f.name
        try:
            save_samples_file([(sol, 2)], lambda x: float(np.sum(x)), path)
            with open(path) as fh:
                line = fh.readline().strip()
            parts = line.split()
            assert list(map(int, parts[:4])) == [1, 0, 1, 1]
            assert float(parts[4]) == 3.0
            assert int(parts[5]) == 2
        finally:
            os.unlink(path)


class TestBuildEda:

    def test_umda_runs(self):
        prob = parse_problem("OneMax", 10)
        eda = build_eda("UMDA", prob, pop_size=50, max_generations=5, random_seed=0)
        stats, _ = eda.run(verbose=False)
        assert stats.best_fitness_overall is not None

    def test_unknown_eda_raises(self):
        prob = parse_problem("OneMax", 10)
        with pytest.raises(ValueError):
            build_eda("NotAnEDA", prob, pop_size=50, max_generations=5)


class TestRunEdaSearch:

    def test_creates_both_files(self, tmp_path):
        run_eda_search(
            obj_func="Deceptive3",
            n_vars=6,
            eda_name="UMDA",
            pop_size=50,
            n_gen=6,
            n_reps=2,
            samp=6,
            base_seed=0,
            verbose=False,
            output_dir=str(tmp_path),
        )
        struct_path = tmp_path / "Deceptive3_6_structure.dat"
        samp_path = tmp_path / "Deceptive3_6_UMDA_samples.dat"
        assert struct_path.exists(), "Structure file not created"
        assert samp_path.exists(), "Samples file not created"

        with open(struct_path) as fh:
            lines = fh.read().strip().splitlines()
        assert int(lines[0]) == 6  # 2 blocks x C(3,2)
        assert len(lines) == 7

        with open(samp_path) as fh:
            samp_lines = fh.read().strip().splitlines()
        assert len(samp_lines) == 6
        for line in samp_lines:
            parts = line.split()
            assert len(parts) == 6 + 2  # n_vars + objective + third
            assert int(parts[-1]) in (0, 1, 2)
