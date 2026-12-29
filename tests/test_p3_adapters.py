"""P3 instance readers (roadmap 6.4): sample files parse and match reference energies."""
import itertools
import os

import numpy as np
import pytest

from pateda.functions.discrete_binary.problems.p3_adapters import (
    P3NK, generate_satisfiable_3sat, read_dimacs, read_p3_ising, read_p3_nk, write_dimacs,
    write_p3_nk)

# a 4-spin ring (+-1 couplings) in P3's file format; ground state found by brute force below
ISING_EDGES = [(0, 1, 1), (1, 2, -1), (2, 3, 1), (3, 0, 1)]


def _write_ising(path, edges, n):
    best = None
    for bits in itertools.product((0, 1), repeat=n):
        s = [2 * b - 1 for b in bits]
        e = -sum(w * s[i] * s[j] for i, j, w in edges)
        if best is None or e < best[0]:
            best = (e, bits)
    with open(path, "w") as fh:
        fh.write(f"{int(best[0])} {''.join(map(str, best[1]))}\n{len(edges)}\n")
        for i, j, w in edges:
            fh.write(f"{i} {j} {w}\n")
    return best


def test_ising_reader_energies_and_normalisation(tmp_path):
    f = tmp_path / "IsingSpinGlass_pm_4_0.txt"
    e_min, bits = _write_ising(f, ISING_EDGES, 4)
    inst = read_p3_ising(str(f))
    assert inst.n_vars == 4 and inst.n_edges == 4 and inst.min_energy == e_min
    P = np.array(list(itertools.product((0, 1), repeat=4)))
    ref = np.array([-sum(w * (2 * p[i] - 1) * (2 * p[j] - 1) for i, j, w in ISING_EDGES) for p in P])
    np.testing.assert_allclose(inst.energy(P), ref)
    fit = inst.evaluate_population(P)
    assert fit.max() == pytest.approx(1.0) and fit.min() >= 1.0 - (ref.max() - e_min) / (4 - e_min) - 1e-12
    assert inst(np.array(bits)) == pytest.approx(1.0)
    R = inst.interaction_matrix()
    assert R[0, 1] == R[1, 0] == 1 and R[0, 2] == 0


def test_ising_reader_rejects_inconsistent_files(tmp_path):
    f = tmp_path / "bad.txt"
    f.write_text("-4 0000\n2\n0 1 1\n1 2 1\n")
    with pytest.raises(ValueError, match="inconsistent"):
        read_p3_ising(str(f))
    f.write_text("-4 0000\n5\n0 1 1\n")
    with pytest.raises(ValueError, match="truncated"):
        read_p3_ising(str(f))


def test_nk_reader_roundtrip_and_reference_evaluation(tmp_path):
    n, k = 6, 2
    rng = np.random.default_rng(0)
    table = rng.random((n, 2 << k))
    P = np.array(list(itertools.product((0, 1), repeat=n)))

    def raw(x):
        return sum(table[i][int("".join(str(x[(i + t) % n]) for t in range(k + 1)), 2)] for i in range(n))
    vals = np.array([raw(p) for p in P])
    inst = P3NK(n, k, table, vals.min(), vals.max(), P[vals.argmin()], P[vals.argmax()])
    f = tmp_path / "NearestNeighborNK_6_2_0.txt"
    write_p3_nk(inst, str(f))
    back = read_p3_nk(str(f), n, k)
    np.testing.assert_allclose(back.table, table)
    np.testing.assert_allclose(back.raw(P), vals)
    fit = back.evaluate_population(P)
    assert fit.max() == pytest.approx(1.0) and fit.min() == pytest.approx(0.0)
    assert back(back.best_solution) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        read_p3_nk(str(f), n + 1, k)


def test_planted_3sat_is_satisfiable_deterministic_and_dimacs_roundtrips(tmp_path):
    a = generate_satisfiable_3sat(40, 4.27, seed=3)
    b = generate_satisfiable_3sat(40, 4.27, seed=3)
    np.testing.assert_array_equal(a.clauses, b.clauses)
    assert a.n_clauses == round(4.27 * 40)
    assert a.evaluate_population(a.planted)[0] == 1.0
    assert all(len(set(c)) == 3 for c in a.clauses)                      # distinct variables
    assert a.evaluate_population(1 - a.planted)[0] < 1.0
    f = tmp_path / "i.cnf"
    write_dimacs(a, str(f))
    c = read_dimacs(str(f))
    np.testing.assert_array_equal(c.clauses, a.clauses)
    np.testing.assert_array_equal(c.signs, a.signs)
    P = np.random.default_rng(1).integers(0, 2, (20, 40))
    np.testing.assert_allclose(c.evaluate_population(P), a.evaluate_population(P))
    # pateda SATInstance view agrees (fraction of satisfied clauses = SAT value / m)
    sat = a.to_pateda_sat()
    assert sat.n_vars == 40 and len(sat.formulas[0]) == a.n_clauses


P3_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..", "source_code_pateda",
                      "external_code", "P3_Code", "FastEfficientP3-master", "problem_files")


@pytest.mark.external
@pytest.mark.skipif(not os.path.isdir(P3_DIR), reason="P3 problem files not available")
@pytest.mark.parametrize("n,seed", [(16, 0), (25, 3), (100, 0), (400, 7)])
def test_bundled_p3_ising_files_parse_and_optimum_is_one(n, seed):
    f = os.path.join(P3_DIR, f"IsingSpinGlass_pm_{n}_{seed}.txt")
    inst = read_p3_ising(f)
    assert inst.n_vars == n and inst(inst.optimal_solution) == pytest.approx(1.0)
    rnd = np.random.default_rng(0).integers(0, 2, (50, n))
    assert np.all(inst.evaluate_population(rnd) <= 1.0 + 1e-12)
