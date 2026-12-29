"""
External Solver Driver for P3, LTGA, HBOA, Popless-HBOA, and FIHC.

Invokes the compiled C++ executable:
``external_code/P3_Code/FastEfficientP3-master/Release/P3``
and parses the generated output (.dat) for evaluations, fitness progression,
runtime, and success status.
"""

import os
import subprocess
import tempfile
from typing import Dict, Any, Optional, List, Tuple


def _find_p3_binary() -> str:
    """Locate the compiled P3 executable."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p3_bin = os.path.join(
        root, "external_code", "P3_Code", "FastEfficientP3-master", "Release", "P3"
    )
    if not os.path.exists(p3_bin):
        # Fallback: check if Debug/P3 exists
        debug_bin = os.path.join(
            root, "external_code", "P3_Code", "FastEfficientP3-master", "Debug", "P3"
        )
        if os.path.exists(debug_bin):
            return debug_bin
        raise FileNotFoundError(
            f"P3 binary not found at {p3_bin}. Please compile it with `make P3`."
        )
    return p3_bin


def _get_config_dir() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "external_code", "P3_Code", "FastEfficientP3-master", "config")


def _get_problem_folder() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    folder = os.path.join(
        root, "external_code", "P3_Code", "FastEfficientP3-master", "problem_files"
    )
    # P3 expects folder path with trailing slash
    return folder.rstrip("/") + "/"


# Map solver names to config files and optimizer keys
SOLVER_CONFIG_MAP = {
    "p3": "p3.cfg",
    "pyramid": "p3.cfg",
    "ltga": "ltga.cfg",
    "hboa": "hboa.cfg",
    "phboa": "phboa.cfg",
    "popless_hboa": "phboa.cfg",
    "fihc": "hc.cfg",
    "randomrestarthc": "hc.cfg",
    "hc": "hc.cfg",
}


def run_p3_external_solver(
    solver: str,
    problem: str,
    length: int,
    seed: int = 1,
    eval_limit: int = 100000,
    pop_size: Optional[int] = None,
    dat_file: Optional[str] = None,
    timeout_sec: Optional[float] = 3600.0,
    shuffle_variables: bool = False,
    shuffle_seed: Optional[int] = None,
    permutation_file: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run an external solver (P3, LTGA, HBOA, Popless-HBOA, FIHC) via subprocess.

    Args:
        solver: Solver identifier ('p3', 'ltga', 'hboa', 'phboa', 'fihc').
        problem: Problem identifier ('Trap5', 'StepTrap7', 'HIFF', 'Ising', 'MAX3SAT').
        length: Problem bit-string length N.
        seed: Random RNG seed.
        eval_limit: Maximum evaluation budget.
        pop_size: Optional population size (used by LTGA / HBOA).
        dat_file: Optional path where P3 should write its dat file.
        timeout_sec: Subprocess timeout in seconds.
        shuffle_variables: Whether to randomly permute the variable positions.
        shuffle_seed: Optional seed for the permutation generator.
        permutation_file: Optional path to an explicit permutation file.

    Returns:
        Dict with keys:
            - 'solver': solver name
            - 'problem': problem name
            - 'length': length
            - 'seed': seed
            - 'eval_limit': eval limit
            - 'evaluations': total evaluations spent
            - 'evaluations_to_best': evaluations when best was reached
            - 'best_fitness': best fitness found in [0, 1]
            - 'success': bool, True if best_fitness >= 1.0 - 1e-6
            - 'elapsed_seconds': runtime in seconds reported by P3
            - 'progression': list of (eval, fitness) tuples
    """
    p3_bin = _find_p3_binary()
    config_dir = _get_config_dir()
    problem_folder = _get_problem_folder()

    solver_lower = solver.strip().lower()
    if solver_lower not in SOLVER_CONFIG_MAP:
        raise ValueError(f"Unknown external solver '{solver}'. Available: {list(SOLVER_CONFIG_MAP.keys())}")

    solver_cfg = os.path.join(config_dir, SOLVER_CONFIG_MAP[solver_lower])
    default_cfg = os.path.join(config_dir, "default.cfg")

    temp_dat = None
    if dat_file is None:
        temp_dat = tempfile.NamedTemporaryFile(suffix=".dat", delete=False)
        target_dat = temp_dat.name
        temp_dat.close()
    else:
        target_dat = os.path.abspath(dat_file)
        os.makedirs(os.path.dirname(target_dat), exist_ok=True)

    # Base command arguments
    cmd = [
        p3_bin,
        default_cfg,
        solver_cfg,
        "-experiment", "singlerun",
        "-eval_limit", str(int(eval_limit)),
        "-fitness_limit", "1.0",
        "-seed", str(int(seed)),
        "-length", str(int(length)),
        "-dat_file", target_dat,
        "-disable_metadata", "1",
        "-disable_solution_outfile", "1",
    ]

    if shuffle_variables:
        cmd.extend(["-shuffle_variables", "1"])
        if shuffle_seed is not None:
            cmd.extend(["-shuffle_seed", str(int(shuffle_seed))])
        if permutation_file is not None:
            cmd.extend(["-permutation_file", str(permutation_file)])

    # Map problem arguments
    prob_lower = problem.strip().lower()
    if prob_lower in ("trap5", "deceptivetrap", "trap"):
        cmd.extend(["-problem", "DeceptiveTrap", "-trap_size", "5"])
    elif prob_lower in ("steptrap7", "deceptivesteptrap", "steptrap", "step_trap"):
        cmd.extend(["-problem", "DeceptiveStepTrap", "-trap_size", "7", "-step_size", "2"])
    elif prob_lower in ("hiff",):
        cmd.extend(["-problem", "HIFF"])
    elif prob_lower in ("ising", "isingspinglass"):
        cmd.extend([
            "-problem", "IsingSpinGlass",
            "-ising_type", "pm",
            "-problem_seed", str(int(seed)),
            "-problem_folder", problem_folder,
        ])
    elif prob_lower in ("max3sat", "maxsat", "sat"):
        # Offset problem_seed to avoid collision with -seed (optimization RNG).
        # Both use mt19937 and rand_vector as their first call; identical seeds
        # make the first random solution equal the planted target → trivial solve.
        cmd.extend([
            "-problem", "MAXSAT",
            "-clause_ratio", "4.27",
            "-problem_seed", str(int(seed) + 10000),
        ])
    else:
        raise ValueError(f"Unknown problem for P3 solver: '{problem}'")

    if pop_size is not None and solver_lower in ("ltga", "hboa"):
        cmd.extend(["-pop_size", str(int(pop_size))])

    # Run the C++ solver
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )

    if proc.returncode != 0:
        if temp_dat and os.path.exists(target_dat):
            os.unlink(target_dat)
        raise RuntimeError(
            f"P3 solver exited with code {proc.returncode}.\n"
            f"Command: {' '.join(cmd)}\n"
            f"Stdout: {proc.stdout}\nStderr: {proc.stderr}"
        )

    # Parse output .dat file
    if not os.path.exists(target_dat):
        raise FileNotFoundError(f"P3 output file {target_dat} was not created.")

    elapsed_sec = 0.0
    progression: List[Tuple[int, float]] = []
    best_fitness = 0.0
    evals_total = 0
    evals_to_best = 0

    with open(target_dat, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("# Total Seconds:"):
                try:
                    elapsed_sec = float(line.split(":")[-1].strip())
                except ValueError:
                    pass
            elif not line.startswith("#"):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        fit = float(parts[0])
                        ev = int(parts[1])
                        progression.append((ev, fit))
                        if fit > best_fitness:
                            best_fitness = fit
                            evals_to_best = ev
                        evals_total = ev
                    except ValueError:
                        pass

    if temp_dat and os.path.exists(target_dat):
        os.unlink(target_dat)

    success = bool(best_fitness >= (1.0 - 1e-6))
    if success:
        evaluations_used = evals_to_best
    else:
        evaluations_used = evals_total

    return {
        "solver": solver_lower,
        "problem": problem,
        "length": length,
        "seed": seed,
        "eval_limit": eval_limit,
        "evaluations": evaluations_used,
        "evaluations_to_best": evals_to_best,
        "best_fitness": best_fitness,
        "success": success,
        "elapsed_seconds": elapsed_sec,
        "progression": progression,
    }
