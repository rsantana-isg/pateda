"""
Heron unitary compilation with the SPATIAL / BRICKWORK encoding (v-insertion
placement + edge-colouring matching + minimum-DEPTH objective), compared with
qiskit -- the brickwork counterpart of ``qas_heron_circuit_synthesis.py``.

Same 5 targets, same Heron patches, same qiskit reference; the EDA now searches
a (placement, per-layer node gates, per-layer entangler colour) genotype and is
scored by the best fidelity at any depth <= L.  The single-qubit set is the
discretised-native ``heron_sx`` (SX/SXdg/X/Rz(k*pi/4)) + CZ, so it is the fair
"same native family, discretised Rz vs qiskit's exact continuous Rz" comparison.

Usage:
    python3 scripts/qas_heron_brickwork.py [pop] [n_gen] [seed]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import csv
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

from qas_heron_circuit_synthesis import (
    heron_coupling_map, layout_report, select_patch, qiskit_compile, OUT)

from pateda import UMDA
from pateda.functions.discrete_non_binary.problems import (
    named_target, make_brickwork_problem, create_brickwork_objective_function)

SINGLE_SET = "heron_sx"      # discretised Heron-native single-qubit gates
TWO_QUBIT = "CZ"             # Heron native entangler

# (target, #qubits, DEPTH budget L)
TARGETS = [("H", 1, 8), ("T", 1, 8), ("CX", 2, 12),
           ("QFT2", 2, 16), ("RANDq2", 2, 16)]


def eda_compile_brickwork(target, q, edges, L, pop, n_gen, seeds=(1, 2, 3)):
    prob = make_brickwork_problem(target, edges=edges, n_layers=L,
                                  single_gate_set=SINGLE_SET, two_qubit_gate=TWO_QUBIT,
                                  placement_encoding="vinsertion")
    obj = create_brickwork_objective_function(prob)          # min-depth (prefix-max fidelity)
    best_f, best_x = -1.0, None
    for s in seeds:
        st, _ = UMDA(n_vars=prob.n_variables, cardinality=prob.cardinalities,
                     fitness_func=obj, pop_size=pop, n_gen=n_gen, random_seed=s).run(verbose=False)
        if st.best_fitness_overall > best_f:
            best_f, best_x = st.best_fitness_overall, np.asarray(st.best_individual).ravel()
    depth = prob.best_depth(best_x)
    layers = prob.decode_to_layers(best_x)                   # truncated to best depth
    n_2q = sum(len(l.get("entangler", [])) for l in layers if "layer" in l)
    n_1q = sum(len(l.get("1q", [])) for l in layers if "layer" in l)
    return dict(fidelity=float(best_f), depth=int(depth), n_2q=int(n_2q),
                n_gates=int(n_1q + n_2q), n_vars=prob.n_variables,
                cardinalities=list(map(int, prob.cardinalities)), layers=layers)


def main():
    pop = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    n_gen = int(sys.argv[2]) if len(sys.argv) > 2 else 80
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    os.makedirs(OUT, exist_ok=True)

    print("IBM Heron -- BRICKWORK (v-insertion placement, min-depth) vs qiskit")
    print("=" * 72)
    cm, src = heron_coupling_map()
    rep = layout_report(cm)
    print(f"Layout: {src} -- {rep['qubits']} qubits, {rep['edges']} couplers")
    print(f"EDA: brickwork/{SINGLE_SET}+{TWO_QUBIT}, v-insertion placement, "
          f"min-depth objective, UMDA pop={pop} gen={n_gen} 3 seeds\n")
    hdr = (f"{'target':>8}{'q':>2}{'patch':>12} | "
           f"{'EDA fid':>9}{'depth':>6}{'2q':>4}{'gates':>6}{'nvars':>6} | "
           f"{'qk fid':>9}{'qk g':>6}{'qk 2q':>6}{'qk dep':>7}")
    print(hdr); print("-" * len(hdr))
    rows = []
    for name, q, L in TARGETS:
        target, _ = named_target(name, seed=seed)
        phys, edges = select_patch(cm, q)
        eda = eda_compile_brickwork(target, q, edges, L, pop, n_gen)
        qk = qiskit_compile(target, q, edges, seed=seed)
        print(f"{name:>8}{q:>2}{str(phys):>12} | "
              f"{eda['fidelity']:>9.4f}{eda['depth']:>6}{eda['n_2q']:>4}{eda['n_gates']:>6}"
              f"{eda['n_vars']:>6} | "
              f"{qk['fidelity']:>9.4f}{qk['n_gates']:>6}{qk['n_2q']:>6}{qk['depth']:>7}")
        rows.append(dict(target=name, qubits=q, patch=str(phys),
                         eda_fidelity=eda['fidelity'], eda_error=1 - eda['fidelity'],
                         eda_depth=eda['depth'], eda_2q=eda['n_2q'], eda_gates=eda['n_gates'],
                         eda_L_budget=L, eda_n_vars=eda['n_vars'],
                         eda_layers=str(eda['layers']),
                         qk_fidelity=qk['fidelity'], qk_gates=qk['n_gates'],
                         qk_2q=qk['n_2q'], qk_depth=qk['depth']))
    csv_path = os.path.join(OUT, "heron_compilation_brickwork_heron_sx.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nCSV: {csv_path}")
    print("depth = EDA min-depth (shallowest circuit reaching its best fidelity); "
          "qk_dep = qiskit transpiled depth.")


if __name__ == "__main__":
    main()
