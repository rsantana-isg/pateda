"""Variable Interaction Detection (VID) via perturbation probing.

Detects pairwise variable interactions by evaluating the non-additivity of
fitness when flipping pairs of variables.  For a baseline solution x, the
interaction strength between variables i and j is:

    delta_ij = f(x ^ {i,j}) + f(x) - f(x ^ {i}) - f(x ^ {j})

where x ^ S denotes flipping the bits in set S.  Non-zero delta indicates
epistasis (non-linear interaction) between i and j.

Cost per baseline: 1 + n + C(n,2) = 1 + n(n+1)/2 evaluations.

With ``n_baselines > 1``, multiple random baselines are probed and the
maximum |delta| across baselines is taken for each pair, yielding a more
robust estimate at proportionally higher cost.

References:
    - DSMGA-II (Dependency Structure Matrix Genetic Algorithm)
    - docs/variable_interaction_detection_algorithm.md.docx
"""

import numpy as np
from itertools import combinations


def detect_variable_interactions(
    fitness_func,
    n_vars,
    rng=None,
    n_baselines=1,
    eval_budget=None,
    epsilon=1e-12,
):
    """Probe pairwise variable interactions via perturbation.

    Parameters
    ----------
    fitness_func : callable
        Maps a 1-D binary array to a scalar fitness value.
    n_vars : int
        Number of binary variables.
    rng : numpy.random.Generator or None
        Random number generator for baseline creation.
    n_baselines : int
        Number of independent random baselines to probe. The final
        interaction strength is ``max(|delta_ij|)`` across baselines.
    eval_budget : int or None
        Hard cap on the number of evaluations. If the budget is exhausted
        mid-probe, the function returns partial results (the best solution
        found so far and whatever interactions were detected).
    epsilon : float
        Threshold below which |delta_ij| is treated as zero (no interaction).

    Returns
    -------
    dict with keys:
        R : ndarray (n_vars, n_vars)
            Symmetric matrix of interaction strengths (|delta_ij|).
        adjacency : ndarray (n_vars, n_vars)
            Binary symmetric matrix: 1 where |delta_ij| > epsilon.
        all_solutions : ndarray (n_evaluated, n_vars)
            Every solution evaluated during probing.
        all_fitness : ndarray (n_evaluated,)
            Fitness of each evaluated solution.
        eval_count : int
            Total number of evaluations used.
        best_solution : ndarray (n_vars,)
            Best solution found during probing.
        best_fitness : float
            Fitness of the best solution.
        complete : bool
            True if all baselines were fully probed within the budget.
    """
    if rng is None:
        rng = np.random.default_rng()

    n_pairs = n_vars * (n_vars - 1) // 2
    evals_per_baseline = 1 + n_vars + n_pairs

    try:
        from pateda._accelerated import has_c_variable_interaction
        if has_c_variable_interaction():
            from pateda._accelerated.c_variable_interaction import (
                c_generate_perturbations,
                c_update_interaction_matrix,
            )
            use_c = True
        else:
            use_c = False
    except ImportError:
        use_c = False

    if use_c:
        R = np.zeros((n_vars, n_vars), dtype=float)
        sol_chunks = []
        fit_chunks = []
        eval_count = 0
        best_fitness = -np.inf
        best_solution = None
        complete = True
        total_pairs = n_vars * (n_vars - 1) // 2

        for b in range(n_baselines):
            rem = (eval_budget - eval_count) if eval_budget is not None else -1
            if eval_budget is not None and rem <= 0:
                complete = False
                break

            baseline = rng.integers(0, 2, size=n_vars).astype(np.int64)

            if eval_budget is not None and rem < 1 + n_vars:
                # Budget insufficient for complete baseline + 1-flips
                complete = False
                # Evaluate baseline if budget allows
                if rem >= 1:
                    fb = float(fitness_func(baseline))
                    sol_chunks.append(baseline.reshape(1, -1))
                    fit_chunks.append(np.array([fb], dtype=float))
                    eval_count += 1
                    if fb > best_fitness:
                        best_fitness = fb
                        best_solution = baseline.copy()
                break

            max_pairs = (rem - (1 + n_vars)) if eval_budget is not None else -1
            batch, n_pairs_eval = c_generate_perturbations(baseline, max_pairs=max_pairs)
            n_eval_batch = batch.shape[0]

            # Try batch evaluation
            try:
                scores = np.asarray(fitness_func(batch), dtype=np.float64)
                if scores.ndim != 1 or scores.shape[0] != n_eval_batch:
                    raise ValueError("Batch returned non-1D or wrong shape")
            except Exception:
                # Fallback to row-by-row
                scores = np.empty(n_eval_batch, dtype=np.float64)
                for idx in range(n_eval_batch):
                    scores[idx] = float(fitness_func(batch[idx]))

            eval_count += n_eval_batch
            sol_chunks.append(batch)
            fit_chunks.append(scores)

            b_max_idx = int(np.argmax(scores))
            if scores[b_max_idx] > best_fitness:
                best_fitness = float(scores[b_max_idx])
                best_solution = batch[b_max_idx].copy()

            c_update_interaction_matrix(scores, R, n_vars, n_pairs_eval)

            if n_pairs_eval < total_pairs:
                complete = False
                break

        adjacency = (R > epsilon).astype(int)
        sol_arr = np.vstack(sol_chunks) if sol_chunks else np.empty((0, n_vars), dtype=int)
        fit_arr = np.concatenate(fit_chunks) if fit_chunks else np.empty(0, dtype=float)
        if best_solution is None:
            best_solution = np.zeros(n_vars, dtype=int)

        return {
            "R": R,
            "adjacency": adjacency,
            "all_solutions": sol_arr,
            "all_fitness": fit_arr,
            "eval_count": eval_count,
            "best_solution": best_solution,
            "best_fitness": float(best_fitness),
            "complete": complete,
        }

    # Fallback pure Python implementation
    R = np.zeros((n_vars, n_vars), dtype=float)
    all_solutions = []
    all_fitness = []
    eval_count = 0
    best_fitness = -np.inf
    best_solution = None
    complete = True

    def _evaluate(x):
        nonlocal eval_count, best_fitness, best_solution
        if eval_budget is not None and eval_count >= eval_budget:
            return None
        f = float(fitness_func(x))
        all_solutions.append(x.copy())
        all_fitness.append(f)
        eval_count += 1
        if f > best_fitness:
            best_fitness = f
            best_solution = x.copy()
        return f

    for b in range(n_baselines):
        baseline = rng.integers(0, 2, size=n_vars).astype(int)

        f_base = _evaluate(baseline)
        if f_base is None:
            complete = False
            break

        f_single = np.empty(n_vars, dtype=float)
        flip_single = np.empty((n_vars, n_vars), dtype=int)
        for i in range(n_vars):
            xi = baseline.copy()
            xi[i] ^= 1
            flip_single[i] = xi
            fi = _evaluate(xi)
            if fi is None:
                complete = False
                break
            f_single[i] = fi

        if not complete:
            break

        for i, j in combinations(range(n_vars), 2):
            xij = baseline.copy()
            xij[i] ^= 1
            xij[j] ^= 1
            fij = _evaluate(xij)
            if fij is None:
                complete = False
                break
            delta = abs(fij + f_base - f_single[i] - f_single[j])
            if delta > R[i, j]:
                R[i, j] = delta
                R[j, i] = delta

        if not complete:
            break

    adjacency = (R > epsilon).astype(int)

    sol_arr = np.array(all_solutions, dtype=int) if all_solutions else np.empty((0, n_vars), dtype=int)
    fit_arr = np.array(all_fitness, dtype=float) if all_fitness else np.empty(0, dtype=float)
    if best_solution is None:
        best_solution = np.zeros(n_vars, dtype=int)

    return {
        "R": R,
        "adjacency": adjacency,
        "all_solutions": sol_arr,
        "all_fitness": fit_arr,
        "eval_count": eval_count,
        "best_solution": best_solution,
        "best_fitness": float(best_fitness),
        "complete": complete,
    }
