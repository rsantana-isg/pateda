"""
Discrete-EDA unitary compilation / circuit synthesis on the IBM Quantum Heron
processor, compared against qiskit's transpiler.

This is the short-term benchmark of Problem A in
``docs/QAS_EDA_suitability_analysis.md``, with the variations requested:

  * connectivity is GIVEN (the Heron heavy-hex coupling map), so two-qubit gates
    are only allowed on physical edges -- the synthesis must respect the layout
    and the logical->physical assignment of the chosen physical patch;
  * the device layout is fetched from qiskit (`CouplingMap`); the pateda library
    itself needs no qiskit -- only this script does.

Steps:
  1. Build the Heron (heavy-hex, 156-qubit) coupling map from qiskit and report
     the layout (qubits, couplers, degree distribution).
  2. Estimate the number of variables and the per-variable cardinality of the
     full-device compilation problem.
  3. For a few target unitaries, compile them with a pateda discrete EDA on a
     connected physical patch, and compare the fidelity / gate counts with those
     from qiskit's transpiler (multiple optimization levels).

Two comparison modes (the ``single_set`` argument):
  * ``clifford_t`` (default): the EDA uses a discrete *universal* set
    {H,S,S+,T,T+} + CZ.  qiskit uses the Heron native basis.  This shows a
    convenient discrete set vs qiskit's exact native synthesis.
  * ``heron_sx``: the EDA uses the *same gate family* as the Heron native basis
    but with a DISCRETISED Rz (multiples of pi/4): {SX,SX+,X,Rz(k pi/4)} + CZ.
    This is the fair "angle-discretisation + heuristic search vs exact continuous
    synthesis" comparison, on the same native gates.

Usage:
    python3 scripts/qas_heron_circuit_synthesis.py [pop] [n_gen] [seed] [single_set]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import collections
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))

from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator

from pateda import UMDA, TreeEDA
from pateda.functions.discrete_non_binary.problems import (
    named_target, gate_fidelity, make_circuit_synthesis_problem,
    create_circuit_synthesis_objective_function, alphabet_cardinality,
    SINGLE_QUBIT_GATE_SETS)

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir,
                                   "results", "qas_heron"))
HERON_N_QUBITS = 156
HERON_BASIS = ["rz", "sx", "x", "cz"]          # Heron native-ish (cz two-qubit)
SINGLE_SET = "clifford_t"                       # EDA single-qubit set (overridable via CLI)
TWO_QUBIT = "CZ"                                # match the Heron native two-qubit gate


# --------------------------------------------------------------------------- #
# 1. Heron layout (from qiskit)
# --------------------------------------------------------------------------- #
def heron_coupling_map(n_qubits: int = HERON_N_QUBITS):
    """Return a 156-qubit heavy-hex CouplingMap representative of IBM Heron r2.

    The exact per-device map (e.g. ``ibm_fez``) is available from
    ``qiskit_ibm_runtime``'s fake providers when online; here we build it from
    qiskit's own heavy-hex generator (``CouplingMap.from_heavy_hex``) and keep a
    connected ``n_qubits``-qubit patch -- same heavy-hex topology (degree <= 3).
    """
    # try a real fake-Heron backend first (only if qiskit_ibm_runtime is present)
    try:
        from qiskit_ibm_runtime.fake_provider import FakeFez  # type: ignore
        cm = FakeFez().coupling_map
        return cm, "qiskit_ibm_runtime FakeFez (real Heron r2)"
    except Exception:
        pass
    base = CouplingMap.from_heavy_hex(9)        # 193-qubit heavy-hex
    und = sorted(set(tuple(sorted(e)) for e in base.get_edges()))
    adj = collections.defaultdict(set)
    for a, b in und:
        adj[a].add(b); adj[b].add(a)
    order, seen, dq = [], {0}, collections.deque([0])
    while dq and len(order) < n_qubits:
        u = dq.popleft(); order.append(u)
        for v in sorted(adj[u]):
            if v not in seen:
                seen.add(v); dq.append(v)
    keep = set(order[:n_qubits])
    remap = {q: i for i, q in enumerate(sorted(keep))}
    edges = [[remap[a], remap[b]] for a, b in und if a in keep and b in keep]
    return CouplingMap(edges), "heavy-hex d=9 patch (representative Heron r2)"


def layout_report(cm) -> dict:
    und = sorted(set(tuple(sorted(e)) for e in cm.get_edges()))
    deg = collections.Counter()
    for a, b in und:
        deg[a] += 1; deg[b] += 1
    hist = collections.Counter(deg[q] for q in range(cm.size()))
    return {"qubits": cm.size(), "edges": len(und), "degree_hist": dict(sorted(hist.items()))}


# --------------------------------------------------------------------------- #
# 2. Sizing estimate for the full device
# --------------------------------------------------------------------------- #
def sizing_report(cm, single_set=SINGLE_SET, symmetric_two_qubit=True):
    n_single = len(SINGLE_QUBIT_GATE_SETS[single_set])
    n_edges = len(set(tuple(sorted(e)) for e in cm.get_edges()))
    card = alphabet_cardinality(cm.size(), n_single, n_edges,
                                symmetric_two_qubit=symmetric_two_qubit)
    print(f"\n=== Full-device compilation size (Heron {cm.size()}q, "
          f"single set '{single_set}' [{n_single} types], {TWO_QUBIT}) ===")
    print(f"  per-variable cardinality (alphabet size) = "
          f"{n_single}*{cm.size()} + {n_edges} = {card}")
    print("  number of variables = circuit depth n (one integer per gate slot)")
    print(f"  {'depth n':>8}{'#variables':>12}{'log10(search space)':>22}")
    for n in (10, 20, 40, 80, 160):
        print(f"  {n:>8}{n:>12}{n*np.log10(card):>22.1f}")
    return card, n_edges


# --------------------------------------------------------------------------- #
# 3. Patch selection + compilers
# --------------------------------------------------------------------------- #
def select_patch(cm, k):
    """A connected ``k``-qubit patch: physical qubits + induced edges (renumbered)."""
    und = sorted(set(tuple(sorted(e)) for e in cm.get_edges()))
    adj = collections.defaultdict(set)
    for a, b in und:
        adj[a].add(b); adj[b].add(a)
    seen, dq = {0}, collections.deque([0])
    order = []
    while dq and len(order) < k:
        u = dq.popleft(); order.append(u)
        for v in sorted(adj[u]):
            if v not in seen:
                seen.add(v); dq.append(v)
    phys = sorted(order[:k])
    remap = {q: i for i, q in enumerate(phys)}
    edges = [(remap[a], remap[b]) for a, b in und
             if a in remap and b in remap]
    return phys, edges


def eda_compile(target, n_qubits, edges, n_layers, pop, n_gen, seeds=(1, 2, 3),
                alg="UMDA"):
    prob = make_circuit_synthesis_problem(
        target, n_layers, n_qubits=n_qubits, single_gate_set=SINGLE_SET,
        two_qubit_gate=TWO_QUBIT, edges=edges)
    obj = create_circuit_synthesis_objective_function(prob)   # prefix-max fidelity
    Alg = {"UMDA": UMDA, "TreeEDA": TreeEDA}[alg]
    best_f, best_x = -1.0, None
    for s in seeds:
        st, _ = Alg(n_vars=n_layers, cardinality=prob.cardinality,
                    fitness_func=obj, pop_size=pop, n_gen=n_gen, random_seed=s).run(verbose=False)
        if st.best_fitness_overall > best_f:
            best_f, best_x = st.best_fitness_overall, np.asarray(st.best_individual).ravel()
    gates = prob.decode_to_gatelist(best_x)                   # truncated to best prefix
    n_2q = sum(1 for g in gates if len(g.targets) == 2)
    return dict(fidelity=float(best_f), n_gates=len(gates), n_2q=n_2q,
                cardinality=prob.cardinality, circuit=[g.label() for g in gates])


def qiskit_compile(target, n_qubits, patch_edges, seed=1):
    """Transpile the target unitary onto the patch coupling; best over opt levels."""
    qc = QuantumCircuit(n_qubits)
    qc.append(UnitaryGate(target), list(range(n_qubits)))
    cm = CouplingMap([list(e) for e in patch_edges]) if patch_edges else None
    best = None
    for lvl in (0, 1, 2, 3):
        try:
            tqc = transpile(qc, basis_gates=HERON_BASIS, coupling_map=cm,
                            optimization_level=lvl, seed_transpiler=seed)
        except Exception:
            continue
        ops = dict(tqc.count_ops())
        n_2q = sum(v for k, v in ops.items() if k in ("cz", "cx", "ecr"))
        n_gates = sum(v for k, v in ops.items()
                      if k not in ("measure", "barrier", "delay"))
        fid = gate_fidelity(Operator(tqc).data, target)
        rec = dict(fidelity=float(fid), n_gates=int(n_gates), n_2q=int(n_2q),
                   depth=int(tqc.depth()), opt_level=lvl, ops=ops)
        # prefer high fidelity, then fewer 2q gates, then fewer gates
        key = (round(fid, 6), -n_2q, -n_gates)
        if best is None or key > best[0]:
            best = (key, rec)
    return best[1] if best else dict(fidelity=float("nan"), n_gates=-1, n_2q=-1,
                                     depth=-1, opt_level=-1, ops={})


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
# (target name, #qubits, EDA circuit-length budget)
TARGETS = [("H", 1, 6), ("T", 1, 6), ("CX", 2, 16),
           ("QFT2", 2, 20), ("RANDq2", 2, 24)]


def main():
    global SINGLE_SET
    pop = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    n_gen = int(sys.argv[2]) if len(sys.argv) > 2 else 80
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    if len(sys.argv) > 4:
        SINGLE_SET = sys.argv[4]
    os.makedirs(OUT, exist_ok=True)

    print("IBM Heron -- discrete-EDA unitary compilation vs qiskit")
    print("=" * 70)
    cm, src = heron_coupling_map()
    rep = layout_report(cm)
    print(f"Layout source: {src}")
    print(f"Heron layout: {rep['qubits']} qubits, {rep['edges']} couplers, "
          f"degree histogram {rep['degree_hist']}")
    sizing_report(cm, SINGLE_SET)

    print(f"\n=== EDA (UMDA, {SINGLE_SET}+{TWO_QUBIT}, pop={pop}, gen={n_gen}, 3 seeds) "
          f"vs qiskit transpile (basis {HERON_BASIS}) ===")
    print("  Both respect the SAME connectivity (a connected physical patch).")
    print("  EDA uses a DISCRETE gate set (approximate); qiskit uses the native "
          "continuous basis (exact).\n")
    hdr = (f"{'target':>8}{'q':>2}{'patch(phys)':>14} | "
           f"{'EDA fid':>9}{'EDA g':>6}{'EDA 2q':>7} | "
           f"{'qk fid':>9}{'qk g':>6}{'qk 2q':>6}{'qk dep':>7}{'lvl':>4}")
    print(hdr); print("-" * len(hdr))
    import csv
    rows = []
    for name, q, n_layers in TARGETS:
        target, _ = named_target(name, seed=seed)
        phys, edges = select_patch(cm, q)
        eda = eda_compile(target, q, edges, n_layers, pop, n_gen)
        qk = qiskit_compile(target, q, edges, seed=seed)
        print(f"{name:>8}{q:>2}{str(phys):>14} | "
              f"{eda['fidelity']:>9.4f}{eda['n_gates']:>6}{eda['n_2q']:>7} | "
              f"{qk['fidelity']:>9.4f}{qk['n_gates']:>6}{qk['n_2q']:>6}{qk['depth']:>7}{qk['opt_level']:>4}")
        rows.append(dict(target=name, qubits=q, patch=str(phys),
                         eda_fidelity=eda['fidelity'], eda_error=1-eda['fidelity'],
                         eda_gates=eda['n_gates'], eda_2q=eda['n_2q'],
                         eda_cardinality=eda['cardinality'], eda_budget=n_layers,
                         eda_circuit=" ".join(eda['circuit']),
                         qk_fidelity=qk['fidelity'], qk_gates=qk['n_gates'],
                         qk_2q=qk['n_2q'], qk_depth=qk['depth'], qk_opt_level=qk['opt_level']))
    csv_path = os.path.join(OUT, f"heron_compilation_comparison_{SINGLE_SET}.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nCSV: {csv_path}")
    print("\nReading: targets in the discrete set (H,T,CX) are compiled EXACTLY by")
    print("the EDA (fidelity 1.0); continuous targets (QFT2, RANDq2) are approximated")
    print("by the discrete EDA while qiskit reaches fidelity 1.0 with continuous gates.")


if __name__ == "__main__":
    main()
