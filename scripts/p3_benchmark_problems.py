"""
P3 Benchmark Problems Parity Layer for PATEDA.

Provides numerically-exact problem definitions matching the benchmark suite
used in the original P3 (Parameter-less Population Pyramid) and GOMEA papers:
1. DeceptiveTrap (Trap5)
2. DeceptiveStepTrap (StepTrap7, s=2)
3. HIFF (Hierarchical If-And-Only-If)
4. IsingSpinGlass (2D toroidal grid +/-J with known ground state)
5. MAX3SAT (Satisfiable uniform random 3-CNF, ratio 4.27)

Every problem in this module:
- Takes a 2D numpy population (N, length) or 1D candidate (length,) of {0, 1} bits.
- Returns normalized fitness in [0.0, 1.0], where 1.0 is the exact global optimum.
- Uses Cython kernels in ``pateda._accelerated.c_problems`` when available.
- Exposes an interaction matrix R (0/1 adjacency) for restricted MN-FDA (MN-FDAG_r).
"""

import os
import subprocess
from typing import Callable, Dict, Optional, Tuple
import numpy as np

# Try importing Cython acceleration kernels
try:
    from pateda._accelerated import has_c_problems, c_problems
except ImportError:
    has_c_problems = lambda: False
    c_problems = None


class P3BenchmarkProblem:
    """Container for a benchmark problem instance."""

    def __init__(
        self,
        name: str,
        length: int,
        eval_fn: Callable[[np.ndarray], np.ndarray],
        optimum: float = 1.0,
        interaction_matrix: Optional[np.ndarray] = None,
        optimal_solution: Optional[np.ndarray] = None,
        metadata: Optional[Dict] = None,
    ):
        self.name = name
        self.length = length
        self.eval_fn = eval_fn
        # ``eval_fn`` already accepts a (N, n) population; advertise it as the batch
        # hook so ``EDA.evaluate_fitness`` evaluates a generation in one call instead
        # of one Python call per individual.
        if not hasattr(eval_fn, "evaluate_population"):
            try:
                eval_fn.evaluate_population = eval_fn
            except (AttributeError, TypeError):
                pass
        self.optimum = float(optimum)
        self.interaction_matrix = interaction_matrix
        self.optimal_solution = optimal_solution
        self.metadata = metadata or {}

    def __call__(self, population: np.ndarray) -> np.ndarray:
        return self.eval_fn(population)

    def evaluate(self, population: np.ndarray) -> np.ndarray:
        return self.eval_fn(population)


# ---------------------------------------------------------------------------
# 1. Deceptive Trap (k=5)
# ---------------------------------------------------------------------------
def create_trap5_problem(length: int) -> P3BenchmarkProblem:
    """Create Deceptive Trap-5 problem matching P3's DeceptiveTrap."""
    if length % 5 != 0:
        raise ValueError(f"Trap-5 length must be multiple of 5, got {length}")

    n_traps = length // 5
    R = np.zeros((length, length), dtype=np.int64)
    for b in range(n_traps):
        start = b * 5
        R[start : start + 5, start : start + 5] = 1

    def eval_fn(population: np.ndarray) -> np.ndarray:
        pop = np.asarray(population, dtype=np.int64)
        single = pop.ndim == 1
        if single:
            pop = pop.reshape(1, -1)

        N = pop.shape[0]
        if has_c_problems():
            pop_c = np.ascontiguousarray(pop, dtype=np.int64)
            out = np.empty(N, dtype=np.float64)
            c_problems.c_evaluate_trap_n_population(pop_c, 5, out)
            scores = out / float(length)
        else:
            scores = np.zeros(N, dtype=np.float64)
            for s in range(N):
                total = 0
                for i in range(0, length, 5):
                    k_ones = int(np.sum(pop[s, i : i + 5]))
                    if k_ones < 5:
                        total += 5 - 1 - k_ones
                    else:
                        total += 5
                scores[s] = float(total) / float(length)

        return scores[0] if single else scores

    optimal = np.ones(length, dtype=np.int64)
    return P3BenchmarkProblem(
        name=f"Trap5_n{length}",
        length=length,
        eval_fn=eval_fn,
        optimum=1.0,
        interaction_matrix=R,
        optimal_solution=optimal,
    )


# ---------------------------------------------------------------------------
# 2. Deceptive Step Trap (k=7, s=2)
# ---------------------------------------------------------------------------
def create_step_trap7_problem(length: int, k: int = 7, s: int = 2) -> P3BenchmarkProblem:
    """Create Deceptive Step-Trap problem matching P3's DeceptiveStepTrap."""
    if length % k != 0:
        raise ValueError(f"StepTrap length must be multiple of {k}, got {length}")

    offset = (k - s) % s
    trap_max = (offset + k) // s
    n_traps = length // k
    norm_factor = float(n_traps * trap_max)

    R = np.zeros((length, length), dtype=np.int64)
    for b in range(n_traps):
        start = b * k
        R[start : start + k, start : start + k] = 1

    def eval_fn(population: np.ndarray) -> np.ndarray:
        pop = np.asarray(population, dtype=np.int64)
        single = pop.ndim == 1
        if single:
            pop = pop.reshape(1, -1)

        N = pop.shape[0]
        if has_c_problems():
            pop_c = np.ascontiguousarray(pop, dtype=np.int64)
            out = np.empty(N, dtype=np.float64)
            c_problems.c_evaluate_step_trap_population(pop_c, k, s, out)
            scores = out / norm_factor
        else:
            scores = np.zeros(N, dtype=np.float64)
            for idx in range(N):
                total = 0
                for i in range(0, length, k):
                    ones = int(np.sum(pop[idx, i : i + k]))
                    if ones < k:
                        partial = k - 1 - ones
                    else:
                        partial = ones
                    total += (offset + partial) // s
                scores[idx] = float(total) / norm_factor

        return scores[0] if single else scores

    optimal = np.ones(length, dtype=np.int64)
    return P3BenchmarkProblem(
        name=f"StepTrap7_n{length}",
        length=length,
        eval_fn=eval_fn,
        optimum=1.0,
        interaction_matrix=R,
        optimal_solution=optimal,
    )


# ---------------------------------------------------------------------------
# 3. HIFF (Hierarchical If-And-Only-If)
# ---------------------------------------------------------------------------
def create_hiff_problem(length: int) -> P3BenchmarkProblem:
    """Create HIFF problem matching P3's HIFF evaluation."""
    if (length & (length - 1)) != 0 or length < 2:
        raise ValueError(f"HIFF length must be power of 2 >= 2, got {length}")

    # Maximum score in P3's HIFF:
    # Level 1 has length/2 pairs of power 1 -> length/2
    # Level 2 has length/4 pairs of power 2 -> length/2
    # Total levels = log2(length).
    # Maximum = (length / 2) * log2(length).
    log_l = int(np.log2(length))
    max_score = float((length // 2) * log_l)

    # Hierarchical tree interaction matrix:
    # Variables that belong to the same block in the highest sub-level of the hierarchy (size n/2)
    half = length // 2
    R = np.zeros((length, length), dtype=np.int64)
    R[:half, :half] = 1
    R[half:, half:] = 1

    def eval_fn(population: np.ndarray) -> np.ndarray:
        pop = np.asarray(population, dtype=np.int64)
        single = pop.ndim == 1
        if single:
            pop = pop.reshape(1, -1)

        N = pop.shape[0]
        scores = np.zeros(N, dtype=np.float64)

        for s in range(N):
            current_level = pop[s].copy()
            level_len = length
            power = 1
            total = 0
            while level_len > 1:
                next_len = level_len // 2
                next_level = np.empty(next_len, dtype=np.int64)
                for i in range(next_len):
                    c0 = current_level[2 * i]
                    c1 = current_level[2 * i + 1]
                    if c0 == c1 and c0 != -1:
                        total += power
                        next_level[i] = c0
                    else:
                        next_level[i] = -1
                current_level = next_level
                level_len = next_len
                power *= 2

            scores[s] = float(total) / max_score

        return scores[0] if single else scores

    optimal = np.ones(length, dtype=np.int64)
    return P3BenchmarkProblem(
        name=f"HIFF_n{length}",
        length=length,
        eval_fn=eval_fn,
        optimum=1.0,
        interaction_matrix=R,
        optimal_solution=optimal,
    )


# ---------------------------------------------------------------------------
# 4. Ising Spin Glass (2D Toroidal +/-J grid)
# ---------------------------------------------------------------------------
def create_ising_problem(length: int, seed: int = 0, problem_dir: Optional[str] = None) -> P3BenchmarkProblem:
    """
    Load bundled Ising Spin Glass instance matching P3's IsingSpinGlass.

    Instances are read from:
    ``external_code/P3_Code/FastEfficientP3-master/problem_files/IsingSpinGlass_pm_{length}_{seed}.txt``
    """
    if problem_dir is None:
        pateda_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        problem_dir = os.path.join(
            pateda_root, "external_code", "P3_Code", "FastEfficientP3-master", "problem_files"
        )

    filename = os.path.join(problem_dir, f"IsingSpinGlass_pm_{length}_{seed}.txt")
    if not os.path.exists(filename):
        raise FileNotFoundError(f"IsingSpinGlass instance file not found: {filename}")

    with open(filename, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    # Line 0: <min_energy> <optimal_bitstring>
    parts0 = lines[0].split()
    min_energy = int(parts0[0])
    opt_string = parts0[1]
    optimal_solution = np.array([int(c) for c in opt_string], dtype=np.int64)

    # Line 1: <number_of_edges>
    n_edges = int(lines[1])

    # Lines 2..: <i> <j> <weight>
    edge_i = np.empty(n_edges, dtype=np.int64)
    edge_j = np.empty(n_edges, dtype=np.int64)
    weights = np.empty(n_edges, dtype=np.float64)

    R = np.eye(length, dtype=np.int64)
    for e in range(n_edges):
        u, v, w = lines[2 + e].split()
        u, v, w = int(u), int(v), float(w)
        edge_i[e] = u
        edge_j[e] = v
        weights[e] = w
        R[u, v] = 1
        R[v, u] = 1

    span = float(n_edges - min_energy)

    def eval_fn(population: np.ndarray) -> np.ndarray:
        pop = np.asarray(population, dtype=np.int64)
        single = pop.ndim == 1
        if single:
            pop = pop.reshape(1, -1)

        N = pop.shape[0]
        # Calculate spin energy: energy -= s_u * w * s_v, where s = 2*x - 1
        # P3 definition:
        # bit_to_sign = {-1, 1} (bit 0 -> -1, bit 1 -> +1)
        # energy -= bit_to_sign[u] * w * bit_to_sign[v]
        # fitness = 1 - (energy - min_energy) / span
        if has_c_problems():
            pop_c = np.ascontiguousarray(pop, dtype=np.int64)
            # In c_problems.pyx: _c_eval_ising_ind returns -sum(w * (1 if u==v else -1))
            # When u==v (both 0 or both 1): s_u * s_v = +1
            # When u!=v: s_u * s_v = -1
            # _c_eval_ising_ind returns -r = -(sum of w * s_u * s_v) = energy!
            raw_energies = np.empty(N, dtype=np.float64)
            c_problems.c_evaluate_ising_population(pop_c, edge_i, edge_j, weights, raw_energies)
            scores = 1.0 - (raw_energies - min_energy) / span
        else:
            # Python fallback
            # spins in {-1, 1}
            spins = 2 * pop - 1
            energies = -np.sum(spins[:, edge_i] * spins[:, edge_j] * weights, axis=1)
            scores = 1.0 - (energies - min_energy) / span

        scores = np.clip(scores, 0.0, 1.0)
        return scores[0] if single else scores

    return P3BenchmarkProblem(
        name=f"Ising_pm_n{length}_s{seed}",
        length=length,
        eval_fn=eval_fn,
        optimum=1.0,
        interaction_matrix=R,
        optimal_solution=optimal_solution,
        metadata={"min_energy": min_energy, "n_edges": n_edges},
    )


# ---------------------------------------------------------------------------
# 5. MAX-3SAT (Satisfiable uniform random 3-CNF, ratio 4.27)
# ---------------------------------------------------------------------------
def _get_maxsat_exporter_path() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    binary = os.path.join(script_dir, "p3_maxsat_export")
    src = os.path.join(script_dir, "p3_maxsat_export.cpp")
    if not os.path.exists(binary):
        cmd = ["g++", "-O3", "-std=c++11", src, "-o", binary]
        subprocess.run(cmd, check=True)
    return binary


def create_max3sat_problem(length: int, seed: int = 0, clause_ratio: float = 4.27) -> P3BenchmarkProblem:
    """
    Generate satisfiable MAX-3SAT instance matching P3's MAXSAT.
    """
    binary = _get_maxsat_exporter_path()
    res = subprocess.run(
        [binary, str(length), str(seed), str(clause_ratio)],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = res.stdout.strip().splitlines()
    header = lines[0].split()
    n_clauses = int(header[0])

    v1 = np.empty(n_clauses, dtype=np.int64)
    v2 = np.empty(n_clauses, dtype=np.int64)
    v3 = np.empty(n_clauses, dtype=np.int64)
    n1 = np.empty(n_clauses, dtype=np.int64)
    n2 = np.empty(n_clauses, dtype=np.int64)
    n3 = np.empty(n_clauses, dtype=np.int64)

    pair_counts = np.zeros((length, length), dtype=np.int64)
    for c in range(n_clauses):
        parts = [int(x) for x in lines[c + 1].split()]
        # parts: var0 sign0 var1 sign1 var2 sign2
        var0, s0, var1, s1, var2, s2 = parts
        v1[c], v2[c], v3[c] = var0, var1, var2
        # In c_problems.pyx: n=0 means positive literal (sol[v]==1 satisfies), n=1 means negated literal (sol[v]==0 satisfies)
        # In p3_maxsat_export: s=1 means positive literal, s=0 means negated literal
        n1[c] = 1 - s0
        n2[c] = 1 - s1
        n3[c] = 1 - s2

        pair_counts[var0, var1] += 1
        pair_counts[var1, var0] += 1
        pair_counts[var0, var2] += 1
        pair_counts[var2, var0] += 1
        pair_counts[var1, var2] += 1
        pair_counts[var2, var1] += 1

    # Two variables interact if they appear together in more than one clause
    R = np.eye(length, dtype=np.int64)
    R[pair_counts > 1] = 1

    def eval_fn(population: np.ndarray) -> np.ndarray:
        pop = np.asarray(population, dtype=np.int64)
        single = pop.ndim == 1
        if single:
            pop = pop.reshape(1, -1)

        N = pop.shape[0]
        if has_c_problems():
            pop_c = np.ascontiguousarray(pop, dtype=np.int64)
            out = np.empty(N, dtype=np.float64)
            c_problems.c_evaluate_sat_population(pop_c, v1, v2, v3, n1, n2, n3, out)
            scores = out / float(n_clauses)
        else:
            scores = np.zeros(N, dtype=np.float64)
            for s in range(N):
                sat = 0
                for c in range(n_clauses):
                    b0 = pop[s, v1[c]]
                    b1 = pop[s, v2[c]]
                    b2 = pop[s, v3[c]]
                    if (
                        (n1[c] == 0 and b0 == 1) or (n1[c] == 1 and b0 == 0)
                        or (n2[c] == 0 and b1 == 1) or (n2[c] == 1 and b1 == 0)
                        or (n3[c] == 0 and b2 == 1) or (n3[c] == 1 and b2 == 0)
                    ):
                        sat += 1
                scores[s] = float(sat) / float(n_clauses)

        return scores[0] if single else scores

    return P3BenchmarkProblem(
        name=f"MAX3SAT_n{length}_s{seed}",
        length=length,
        eval_fn=eval_fn,
        optimum=1.0,
        interaction_matrix=R,
        metadata={"n_clauses": n_clauses},
    )


def create_shuffled_problem(
    base_problem: P3BenchmarkProblem,
    permutation: np.ndarray,
) -> P3BenchmarkProblem:
    """
    Wrap a benchmark problem with a variable permutation to shatter contiguous blocks.

    Parameters:
        base_problem: The original P3BenchmarkProblem instance.
        permutation: Array of length N containing a permutation of [0, ..., N-1].
                     permutation[i] gives the index in the shuffled candidate string
                     where original variable i is located.

    Returns:
        A new P3BenchmarkProblem whose evaluate() maps candidate solutions back
        via unshuffled[i] = candidate[permutation[i]] before evaluation.
    """
    perm = np.asarray(permutation, dtype=np.int64)
    length = base_problem.length
    if len(perm) != length:
        raise ValueError(f"Permutation length {len(perm)} does not match problem length {length}")

    inv_perm = np.empty(length, dtype=np.int64)
    inv_perm[perm] = np.arange(length, dtype=np.int64)

    def eval_fn(population: np.ndarray) -> np.ndarray:
        pop = np.asarray(population)
        single = pop.ndim == 1
        if single:
            pop = pop.reshape(1, -1)
        unshuffled = pop[:, perm]
        scores = base_problem.evaluate(unshuffled)
        return scores[0] if single else scores

    R_shuff = None
    if base_problem.interaction_matrix is not None:
        R_orig = base_problem.interaction_matrix
        R_shuff = R_orig[np.ix_(inv_perm, inv_perm)]

    opt_sol_shuff = None
    if base_problem.optimal_solution is not None:
        opt_sol_shuff = base_problem.optimal_solution[inv_perm]

    metadata = dict(base_problem.metadata)
    metadata["shuffled"] = True
    metadata["permutation"] = perm.tolist()
    metadata["inverse_permutation"] = inv_perm.tolist()

    return P3BenchmarkProblem(
        name=f"{base_problem.name}_shuffled",
        length=length,
        eval_fn=eval_fn,
        optimum=base_problem.optimum,
        interaction_matrix=R_shuff,
        optimal_solution=opt_sol_shuff,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Factory dispatcher
# ---------------------------------------------------------------------------
def get_p3_problem(
    name: str,
    length: int,
    seed: int = 0,
    problem_dir: Optional[str] = None,
    permutation: Optional[np.ndarray] = None,
) -> P3BenchmarkProblem:
    """
    Get a benchmark problem instance by name, optionally with permuted variables.

    Supported problem names:
    - 'Trap5', 'DeceptiveTrap', 'trap5', 'trap'
    - 'StepTrap7', 'DeceptiveStepTrap', 'steptrap7', 'steptrap'
    - 'HIFF', 'hiff'
    - 'Ising', 'IsingSpinGlass', 'ising'
    - 'MAX3SAT', 'MAXSAT', 'maxsat'
    """
    uname = name.strip().lower()
    if uname in ("trap5", "deceptivetrap", "trap"):
        base = create_trap5_problem(length)
    elif uname in ("steptrap7", "deceptivesteptrap", "steptrap", "step_trap"):
        base = create_step_trap7_problem(length)
    elif uname in ("hiff",):
        base = create_hiff_problem(length)
    elif uname in ("ising", "isingspinglass"):
        base = create_ising_problem(length, seed=seed, problem_dir=problem_dir)
    elif uname in ("max3sat", "maxsat", "sat"):
        base = create_max3sat_problem(length, seed=seed)
    else:
        raise ValueError(f"Unknown benchmark problem name: {name}")

    if permutation is not None:
        return create_shuffled_problem(base, permutation)
    return base

