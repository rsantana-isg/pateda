"""
Optimise a protein-style contact-graph MRF with pateda (no biological data is bundled).

``ContactGraphMRFProblem`` evaluates  E(x) = sum_i h_i(x_i) + sum_{(i,j) in G} J_ij(x_i, x_j)
for energy tables YOU provide.  Typical sources of those tables, all external to pateda:

* a 20x20 contact potential such as Miyazawa-Jernigan (MJ) 1996, read from a text/NumPy file
  distributed by the original authors or by a bioinformatics package of your choice;
* a contact map (residue pairs closer than a cut-off) extracted from a PDB structure with
  Biopython / MDAnalysis, written as a two-column ``i j`` text file;
* side-chain placement (rotamer) tables from a rotamer library: ``h_i`` = self energies and
  ``J_ij`` = rotamer-pair energies, with one cardinality per residue (mixed cardinalities).

Usage (positional arguments, seed first)
-----------------------------------------
    python contact_graph_mrf_external_example.py SEED ALGORITHM [POTENTIAL.npy CONTACTS.txt] [POP] [N_GEN]

Without the two data files a synthetic lattice instance is used, so the script always runs.

    ALGORITHM  TreeEDAR | IntFDA | UMDA | MNFDAR   (default TreeEDAR)

References
----------
S. Miyazawa and R. L. Jernigan.  Residue-residue potentials with a favorable contact pair
term and an unfavorable high packing density term, for simulation and threading.
J. Mol. Biol. 256(3):623-644, 1996.
R. Santana, P. Larranaga, J. A. Lozano.  Protein folding in simplified models with estimation
of distribution algorithms.  IEEE Trans. Evol. Comput. 12(4):418-438, 2008.
"""
import sys

import numpy as np

from pateda.functions.discrete_non_binary.problems import (
    ContactGraphMRFProblem, create_contact_graph_mrf_objective_function,
)
from pateda.algorithms import discrete as D


def build_problem(argv):
    if len(argv) > 4 and argv[3].endswith((".npy", ".txt", ".csv")):
        pot_path, contacts_path = argv[3], argv[4]
        if pot_path.endswith(".npy"):
            potential = np.load(pot_path)
        else:
            delim = "," if pot_path.endswith(".csv") else None
            potential = np.loadtxt(pot_path, delimiter=delim)
        c_delim = "," if contacts_path.endswith(".csv") else None
        contacts = np.loadtxt(contacts_path, dtype=int, delimiter=c_delim).reshape(-1, 2)
        n = int(contacts.max()) + 1
        problem = ContactGraphMRFProblem.from_contact_potentials(
            contacts.tolist(), potential, residues=range(n))
        return problem, f"external potential {pot_path} on {len(contacts)} contacts"
    return ContactGraphMRFProblem.lattice_instance(5, 4, seed=1), "synthetic 5x5 lattice, r=4"


def main(argv):
    seed = int(argv[1])
    alg = argv[2] if len(argv) > 2 else "TreeEDAR"
    has_data = len(argv) > 4 and argv[3].endswith((".npy", ".txt", ".csv"))
    rest = argv[5:] if has_data else argv[3:]
    pop_size = int(rest[0]) if len(rest) > 0 else 300
    n_gen = int(rest[1]) if len(rest) > 1 else 60

    problem, desc = build_problem(argv)
    f = create_contact_graph_mrf_objective_function(problem)
    print(f"Seed:             {seed}")
    print(f"Algorithm:        {alg}")
    print(f"Population Size:  {pop_size}")
    print(f"Generations:      {n_gen}")
    print(f"Instance:         {desc}  (n={problem.n_vars}, edges={problem.n_edges})")

    kw = dict(n_vars=problem.n_vars, cardinality=problem.cardinality, fitness_func=f,
              pop_size=pop_size, n_gen=n_gen, random_seed=seed)
    if alg in ("TreeEDAR", "MNFDAR", "MNFDAGR"):
        kw["interaction_matrix"] = problem.interaction_matrix
    stats, _ = getattr(D, alg)(**kw).run()
    print(f"Best energy:      {-float(stats.best_fitness_overall):.6f}")
    print(f"Best solution:    {list(map(int, stats.best_individual))}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    main(sys.argv)
