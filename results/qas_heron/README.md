# Discrete-EDA unitary compilation on IBM Heron — vs qiskit

Short-term benchmark for **Problem A** of `docs/QAS_EDA_suitability_analysis.md`
(unitary compilation / circuit synthesis with a discrete gate set), with
connectivity **given** by the IBM Quantum Heron layout.

Produced by `scripts/qas_heron_circuit_synthesis.py` (which may use qiskit); the
pateda core is `src/pateda/functions/discrete_non_binary/problems/circuit_synthesis.py`
(**no qiskit dependency**).

## What it does

1. **Fetches the Heron layout from qiskit** (`CouplingMap`): a 156-qubit heavy-hex
   graph — **156 qubits, 178 couplers, degrees {1:7, 2:98, 3:51}** (max degree 3,
   as expected for heavy-hex). The exact per-device map (`ibm_fez`) is used
   automatically if `qiskit_ibm_runtime` is installed; otherwise a connected
   156-qubit patch of qiskit's `from_heavy_hex(9)` is used.
2. **Estimates problem size** for the full device. An "algorithm" is a length-`n`
   circuit; each of the `n` variables selects a gate+placement, so the
   per-variable **cardinality** = `|single-gate types|·156 + |couplers|`. For the
   `clifford_t` set (5 types) + CZ: **958**. Number of variables = circuit depth
   `n`; log₁₀(search space) ≈ `n·log₁₀(958)` (≈ 60 at n=20, ≈ 477 at n=160).
3. **Compiles a few target unitaries** with a pateda discrete EDA (UMDA, default
   objective = prefix-maximum fidelity, so the best sub-circuit / minimum gate
   count is recovered) on a connected physical patch, and **compares** fidelity /
   gate count / depth with qiskit's `transpile` over optimization levels 0–3.
   Both respect the **same connectivity**; fidelity is the same phase-invariant
   `|Tr(U†V)|²/d²` for both.

## Two comparison modes (`single_set` argument)

- `clifford_t` (default): EDA uses a discrete *universal* set {H,S,S†,T,T†}+CZ.
- `heron_sx`: EDA uses the *same gate family* as the Heron native basis but with a
  **discretised Rz** (multiples of π/4): {SX,SX†,X,Rz(kπ/4)}+CZ — the fair
  "angle-discretisation + heuristic search vs exact continuous synthesis"
  comparison.

## Headline results (clifford_t, pop=400, gen=80, 3 seeds)

| target | q | EDA fidelity | EDA gates (2q) | qiskit fidelity | qiskit gates (2q) | qiskit depth |
|---|---|---|---|---|---|---|
| H | 1 | **1.0000** | 4 (0) | 1.0000 | 3 (0) | 3 |
| T | 1 | **1.0000** | 1 (0) | 1.0000 | 1 (0) | 1 |
| CX | 2 | **1.0000** | **3 (1)** | 1.0000 | 7 (1) | 5 |
| QFT2 | 2 | 0.8536 | 15 (3) | 1.0000 | 20 (3) | 13 |
| RANDq2 | 2 | 0.5903 | 23 (3) | 1.0000 | 32 (3) | 19 |

Reading:
- On targets **exactly representable** in the discrete set (H, T, CX), the EDA
  reaches **fidelity 1.0** — and for **CX it found a more compact exact
  decomposition (3 gates = H·CZ·H) than qiskit's native transpilation (7)**.
- On **continuous** targets (QFT2, RANDq2), the discrete EDA gives an
  *approximation* (fidelity < 1, improving with EDA budget: QFT2 0.73→0.85 from
  gen 60→80) while qiskit is **exact** using the continuous native basis. This is
  the expected discrete-vs-continuous trade-off; the EDA's value is discrete /
  gate-count-minimal / connectivity-constrained synthesis.

## Files
- `heron_compilation_comparison_clifford_t.csv`, `..._heron_sx.csv` — per-target
  fidelity, gate counts, depth, and the decoded EDA circuit.

## Reproduce
```
python3 scripts/qas_heron_circuit_synthesis.py [pop] [n_gen] [seed] [clifford_t|heron_sx]
```

## Notes / next steps
- The full 156-qubit synthesis is only a **sizing** exercise (2¹⁵⁶ is
  unsimulable); actual EDA runs use small connected patches (1–3 qubits).
- Fidelity on continuous targets improves with larger EDA budget and with
  **multivariate** pateda EDAs (`TreeEDA`/`EBNA`/`MNFDA`, exploiting
  gate-commutation structure — `eda_compile(..., alg="TreeEDA")`).
- Searching the **logical→physical assignment / patch** itself (extra discrete
  variables) is a natural extension of the fixed-patch benchmark used here.
