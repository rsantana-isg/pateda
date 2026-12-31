"""
Qubit routing (layout synthesis, Problem E) with discrete EDAs -- no quantum simulator needed.

An EDA chooses the initial placement of the logical qubits and a sequence of SWAPs along the
coupling edges of a device so that every two-qubit gate becomes adjacent; the objective is the
number of extra CNOTs (3 per SWAP) or the schedule depth.  The decoded route is re-checked by
``validate_route``.

Usage (positional arguments, seed first)
-----------------------------------------
    python eda_qubit_routing.py SEED [DEVICE] [N_LOGICAL] [N_GATES] [ALGORITHM] [POP] [N_GEN] [METRIC]

    DEVICE     line6 | ring8 | bowtie5 | grid3x3 | ibmqx5 | ibmq20_tokyo   (default line6)
    ALGORITHM  UMDA | TreeEDA | EBNA                                         (default TreeEDA)
    METRIC     cnot | depth                                                   (default cnot)

Background
----------
G. Li, Y. Ding, Y. Xie.  Tackling the qubit mapping problem for NISQ-era quantum devices.
ASPLOS 2019 (SABRE).  A. Zulehner, A. Paler, R. Wille.  An efficient methodology for mapping
quantum circuits to the IBM QX architectures.  IEEE TCAD 38(7), 2019.
"""
import sys

import numpy as np

from pateda.algorithms import discrete as D
from pateda.functions.discrete_non_binary.problems import (
    QubitRoutingProblem, coupling_graph, create_qubit_routing_objective_function,
    random_cx_circuit, validate_route,
)


def device_edges(name):
    if name.startswith("line"):
        return coupling_graph("line", int(name[4:]))
    if name.startswith("ring"):
        return coupling_graph("ring", int(name[4:]))
    if name.startswith("grid"):
        r, c = name[4:].split("x")
        return coupling_graph("grid", int(r), int(c))
    return coupling_graph(name)


def main(argv):
    seed = int(argv[1])
    device = argv[2] if len(argv) > 2 else "line6"
    n_logical = int(argv[3]) if len(argv) > 3 else 6
    n_gates = int(argv[4]) if len(argv) > 4 else 14
    alg = argv[5] if len(argv) > 5 else "TreeEDA"
    pop_size = int(argv[6]) if len(argv) > 6 else 300
    n_gen = int(argv[7]) if len(argv) > 7 else 40
    metric = argv[8] if len(argv) > 8 else "cnot"

    edges = device_edges(device)
    circuit = random_cx_circuit(n_logical, n_gates, seed=seed)
    problem = QubitRoutingProblem(circuit, edges, metric=metric)
    f = create_qubit_routing_objective_function(problem)
    print(f"Seed:             {seed}")
    print(f"Device:           {device} ({problem.n_physical} qubits, {problem.n_edges} edges)")
    print(f"Circuit:          {n_logical} logical qubits, {n_gates} two-qubit gates")
    print(f"Algorithm:        {alg}")
    print(f"Population Size:  {pop_size}")
    print(f"Generations:      {n_gen}")
    print(f"Metric:           {metric}")
    print(f"Variables:        {problem.n_vars}")
    print(f"Random baseline:  mean fitness {problem.random_routing_cost(300, seed=seed):.1f}")
    print(f"Greedy reference: {problem.greedy_shortest_path_cost()} extra CNOTs")

    stats, _ = getattr(D, alg)(n_vars=problem.n_vars, cardinality=problem.cardinality,
                               fitness_func=f, pop_size=pop_size, n_gen=n_gen,
                               random_seed=seed).run()
    route = problem.decode(stats.best_individual)
    ok, msg = validate_route(problem, route)
    print(f"Best fitness:     {float(stats.best_fitness_overall):.1f}")
    print(f"Route:            {route.n_swaps} SWAPs ({route.extra_cnots} extra CNOTs), depth {route.depth}, "
          f"complete={route.complete}, valid={ok} ({msg})")
    print(f"Initial layout:   {route.initial_layout}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    main(sys.argv)
