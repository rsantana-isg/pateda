#!/usr/bin/env python3
"""
Optimization experiment: EDAs with soft (overlapping) affinity-propagation
structure learning, on several binary benchmark functions.

Positional arguments (seed first):

    python3 scripts/run_soft_ap_overlap.py seed problem pop_size n_gen algorithm [weighting] [k]

    seed       integer RNG seed
    problem    <name>-<arg>, one of
                 ovtrap5-N        overlapping Trap-5, N = 4B+1 (21, 41, ...); optimum 5B.
                                  Consecutive blocks of 5 variables share one variable.
                 trap5-N          non-overlapping Trap-5 (control), N multiple of 5; optimum N.
                 ising-SG_100_k   2D spin glass, k in 1..2 (n=100); target = best known value
                                  136 / 142 (the optima stored in pateda are wrong, see make_problem).
                 gdecep3ov-N-cC   generalized 3-deceptive with 1-variable overlap, N odd, C values per
                                  variable (C = 2, 3, 4, 5); optimum (N-1)/2 * 3 * (C-1).
                 sat-uf100-kk     random 3-SAT, kk in 01..05 (n=100, 430 clauses); optimum 430
                                  (number of satisfied clauses, all satisfiable).
    pop_size   population size
    n_gen      maximum number of generations (search stops earlier at the optimum)
    algorithm  one of ALGORITHMS below
    weighting  (optional) proportional | uniform | boltzmann   (default proportional)
    k          (optional) treewidth bound / candidate pool size k_max of the JT
               scaffold learners (default 8, the value of the structure study)

Only instances with a known optimum (or verified best-known value) are accepted, so that
success (target reached) is well defined.

Algorithms
    Soft AP (JT scaffold built from the overlapping-AP candidate graph, sampled
    by ancestral sampling of the bounded-treewidth BN):
        apsoft_graph, apmargin_graph, apknn_graph      (graph form)
        apsoft_ktree, apmargin_ktree, apknn_ktree      (k-tree form)
    Hard AP baseline (Aff-EDA marginal product model, FDA sampling):
        affeda
    Classical baselines:
        umda, tree, ebna_bic
    Also available in the runner (not used in the paper's grid):
        jt_random_graph, jt_scaffold, mnfdag

Budget: pop_size * (n_gen + 1) evaluations at most.  Evaluations to the first hit of
the optimum are reported as (generation_found + 1) * pop_size (upper bound, as in the
other pateda comparison studies).

The last output line is machine readable (parsed by scripts/analyze_soft_ap_overlap.py):
    RESULT,<key>=<value>,...
"""
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))

import numpy as np

from pateda.stop_conditions.max_generations_or_optimum import MaxGenerationsOrOptimum


class StopAtTarget(MaxGenerationsOrOptimum):
    """Stop at max_gen or as soon as the best fitness is >= the target.

    pateda's MaxGenerationsOrOptimum tests equality (|best - optimum| < tol), so it never
    fires when the target is exceeded (e.g. a best-known value that is not the optimum).
    """

    def should_stop(self, generation, population, fitness, **params):
        if generation >= self.max_gen:
            return True
        return bool(np.max(np.asarray(fitness, dtype=float)) >= self.optimal_fitness - 1e-6)

ALGORITHMS = [
    "apsoft_graph", "apmargin_graph", "apknn_graph",
    "apsoft_ktree", "apmargin_ktree", "apknn_ktree",
    "affeda",
    "jt_random_graph", "jt_scaffold",
    "umda", "tree", "ebna_bic", "mnfdag",
]

WEIGHTINGS = ("proportional", "uniform", "boltzmann")


# ---------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------

def n_blocks(n: int) -> int:
    if n < 5 or (n - 1) % 4 != 0:
        raise ValueError(f"ovtrap5 needs n = 4B+1 (21, 41, ...); got {n}")
    return (n - 1) // 4


def make_overlapping_trap5(n: int):
    """Fitness function (1-D individual or 2-D population) for overlapping Trap-5."""
    B = n_blocks(n)
    idx = np.array([np.arange(4 * b, 4 * b + 5) for b in range(B)])

    def fitness(x):
        x = np.asarray(x, dtype=int)
        s = x[..., idx].sum(axis=-1)                     # (..., B)
        val = np.where(s == 5, 5.0, 4.0 - s).sum(axis=-1)
        return float(val) if x.ndim == 1 else val

    return fitness


PROBLEM_NAMES = ("ovtrap5", "trap5", "ising", "sat", "gdecep3ov")


def cardinality_of(spec: str) -> int:
    """Number of values per variable: the ``-c<c>`` suffix of a gdecep3ov spec, 2 otherwise."""
    if spec.lower().startswith("gdecep3ov-") and "-c" in spec:
        return int(spec.rsplit("-c", 1)[1])
    return 2


def make_problem(spec: str):
    """Return (fitness, n_vars, optimum, description) for a problem spec ``name-arg``."""
    name, _, arg = spec.partition("-")
    name = name.lower()
    if name == "gdecep3ov":
        # generalized 3-deceptive with 1-variable overlap between consecutive blocks, c values
        # per variable. Spec: gdecep3ov-<n>-c<c>, n odd (blocks at 0,2,4,...). Each block of 3
        # variables scores from its value sum s (optimal = 3(c-1)): s == optimal -> optimal,
        # s == 0 -> optimal-1, else optimal-s-1 (same as additive_decomposable.gen_k_decep_overlap,
        # vectorized and checked against it). Optimum = (#blocks) * 3 * (c-1).
        n_str, _, c_str = arg.partition("-c")
        n, c = int(n_str), int(c_str)
        if n < 3 or n % 2 == 0:
            raise ValueError(f"gdecep3ov needs odd n >= 3; got {n}")
        if c < 2:
            raise ValueError(f"cardinality must be >= 2; got {c}")
        groups = 1 + (n - 3) // 2
        idx = np.array([np.arange(2 * g, 2 * g + 3) for g in range(groups)])
        opt_block = 3 * (c - 1)

        def gdecep(x):
            x = np.asarray(x, dtype=int)
            s_ = x[..., idx].sum(axis=-1)
            v = np.where(s_ == opt_block, opt_block,
                         np.where(s_ == 0, opt_block - 1, opt_block - s_ - 1)).sum(axis=-1)
            return float(v) if x.ndim == 1 else v.astype(float)

        return gdecep, n, float(groups * opt_block), \
            f"generalized 3-deceptive, overlapping (n={n}, {groups} blocks, cardinality {c})"
    if name == "ovtrap5":
        n = int(arg)
        return make_overlapping_trap5(n), n, 5.0 * n_blocks(n), \
            f"overlapping Trap-5 (n={n}, {n_blocks(n)} blocks)"
    if name == "trap5":
        from pateda.functions.discrete_binary.toy_functions.trap import trap_n
        n = int(arg)
        if n % 5:
            raise ValueError(f"trap5 needs n multiple of 5; got {n}")
        return (lambda x: float(trap_n(np.asarray(x, dtype=int), 5))), n, float(n), \
            f"non-overlapping Trap-5 (n={n}, {n // 5} blocks)"
    if name == "ising":
        # The optima stored in pateda (ISING_KNOWN_OPTIMA: 130/136/136/130 for SG_100_1..4) are
        # BELOW values found by simulated annealing (136/142/142/138), so they are not optima.
        # We use the best-known values below: 8 independent annealing runs (25 restarts x 20000
        # steps each) all reached them. They are best-known, not proven optimal.
        from pateda.functions.discrete_binary.problems.ising import (
            load_ising_benchmark_instance, eval_ising)
        best_known = {"SG_100_1": 136.0, "SG_100_2": 142.0}
        if arg not in best_known:
            raise ValueError(f"Ising instance {arg!r} has no verified best-known value "
                             f"(use one of {sorted(best_known)})")
        n, lattice, inter, _ = load_ising_benchmark_instance(arg)
        return (lambda x: float(eval_ising(np.asarray(x, dtype=int), lattice, inter))), n, \
            best_known[arg], f"2D spin glass {arg} (n={n}; target = best known value)"
    if name == "sat":
        # NOTE: self-contained evaluator on purpose. pateda.functions...sat.load_sat_benchmark_instance
        # stores clauses as (v1,s1,v2,s2,v3,s3) but SATInstance._evaluate_single unpacks them as
        # (v1,v2,v3,n1,n2,n3), so it returns wrong clause counts (checked against an independent
        # DIMACS parse). Known optima of the packaged uf100-01..05 are 430 (satisfiable).
        from pathlib import Path
        import pateda
        path = Path(pateda.__file__).resolve().parent / "functions" / "SAT_instances" / f"{arg}.cnf"
        known = {f"uf100-0{i}": 430.0 for i in range(1, 6)}
        if arg not in known:
            raise ValueError(f"SAT instance {arg!r} has no known optimum (use uf100-01..05)")
        clauses = []
        n = 0
        for line in open(path):
            t = line.split()
            if not t or t[0] in ("c", "%", "0"):
                continue
            if t[0] == "p":
                n = int(t[2])
                continue
            lits = [int(v) for v in t if v != "0"]
            if len(lits) == 3:
                clauses.append(lits)
        lits = np.array(clauses)                       # (m, 3), DIMACS literals
        var = np.abs(lits) - 1                         # 0-based variable index
        pos = lits > 0

        def sat_fitness(x):
            x = np.asarray(x, dtype=int)
            val = x[..., var] == 1                     # (..., m, 3) truth of the variable
            lit_true = np.where(pos, val, ~val)
            count = lit_true.any(axis=-1).sum(axis=-1)
            return float(count) if x.ndim == 1 else count.astype(float)

        return sat_fitness, n, known[arg], f"random 3-SAT {arg} (n={n}, {len(clauses)} clauses)"
    raise ValueError(f"unknown problem {spec!r}; use one of {PROBLEM_NAMES}, e.g. ovtrap5-61")


# ---------------------------------------------------------------------------
# Algorithm factory
# ---------------------------------------------------------------------------

def build_algorithm(name, n, fitness, pop_size, n_gen, seed, k, cardinality=2):
    from pateda.algorithms import discrete as D

    common = dict(n_vars=n, cardinality=cardinality, fitness_func=fitness,
                  pop_size=pop_size, n_gen=n_gen, random_seed=seed)
    jt = dict(common, k=k)
    table = {
        "apsoft_graph":    (D.JT_Screened_APSoftmax_Graph, jt),
        "apmargin_graph":  (D.JT_Screened_APMargin_Graph, jt),
        "apknn_graph":     (D.JT_Screened_APKnn_Graph, jt),
        "apsoft_ktree":    (D.JT_Screened_APSoftmax_KTree, jt),
        "apmargin_ktree":  (D.JT_Screened_APMargin_KTree, jt),
        "apknn_ktree":     (D.JT_Screened_APKnn_KTree, jt),
        "jt_random_graph": (D.JT_Screened_Random_Graph, jt),
        "jt_scaffold":     (D.JT_Scaffold, jt),
        "affeda":          (D.AffEDA, dict(common, max_clique_size=5)),
        "umda":            (D.UMDA, common),
        "tree":            (D.TreeEDA, common),
        "ebna_bic":        (D.EBNA_BIC, common),
        "mnfdag":          (D.MNFDAG, common) if hasattr(D, "MNFDAG") else None,
    }
    entry = table[name]
    if entry is None:
        raise SystemExit(f"algorithm {name!r} is not available in pateda.algorithms.discrete")
    cls, kw = entry
    return cls(**kw)


def main():
    if len(sys.argv) < 6:
        print(__doc__)
        sys.exit(1)

    myseed = int(sys.argv[1])
    problem = sys.argv[2]
    pop_size = int(sys.argv[3])
    n_gen = int(sys.argv[4])
    alg = sys.argv[5].lower()
    weighting = sys.argv[6].lower() if len(sys.argv) > 6 else "proportional"
    k = int(sys.argv[7]) if len(sys.argv) > 7 else 8

    if alg not in ALGORITHMS:
        raise SystemExit(f"unknown algorithm {alg!r}; choose from {ALGORITHMS}")
    if weighting not in WEIGHTINGS:
        raise SystemExit(f"unknown weighting {weighting!r}; choose from {WEIGHTINGS}")

    fitness, n, opt, description = make_problem(problem)
    card = cardinality_of(problem)

    print(f"Seed:             {myseed}")
    print(f"Problem:          {description}, optimum={opt}")
    print(f"Algorithm:        {alg}")
    print(f"Population Size:  {pop_size}")
    print(f"Generations:      {n_gen}")
    print(f"Weighting:        {weighting}")
    print(f"k (JT bound):     {k}")
    print(f"Cardinality:      {card}")
    sys.stdout.flush()

    np.random.seed(myseed)
    eda = build_algorithm(alg, n, fitness, pop_size, n_gen, myseed, k, card)
    eda.set_weighting(weighting)
    # stop as soon as the optimum is found (output format does not change)
    eda._eda.components.stop_condition = StopAtTarget(n_gen, opt)

    t0 = time.perf_counter()
    stats, _ = eda.run()
    elapsed = time.perf_counter() - t0

    best = float(stats.best_fitness_overall)
    gen_found = int(stats.generation_found)
    success = int(best >= opt - 1e-6)
    evals_first_hit = (gen_found + 1) * pop_size if success else -1
    evals_total = int(getattr(eda, "n_evaluations", pop_size * (eda.generation + 1)))

    print(f"Best fitness:     {best}")
    print(f"Found at generation {gen_found}")
    print(f"Success:          {'yes' if success else 'no'}")
    print(f"Evaluations (first hit): {evals_first_hit}")
    print(f"Evaluations (total):     {evals_total}")
    print(f"Elapsed:          {elapsed:.2f} s")
    print(f"RESULT,seed={myseed},problem={problem},n={n},card={card},pop={pop_size},n_gen={n_gen},alg={alg},"
          f"weighting={weighting},k={k},optimum={opt},best={best},success={success},"
          f"gen_found={gen_found},evals_first_hit={evals_first_hit},"
          f"evals_total={evals_total},time={elapsed:.3f}")


if __name__ == "__main__":
    main()
