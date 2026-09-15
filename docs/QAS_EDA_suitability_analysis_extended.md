# Quantum circuit / architecture problems as discrete-EDA search — extended analysis and test-instance catalog

Extension of [`QAS_EDA_suitability_analysis.md`](QAS_EDA_suitability_analysis.md).
That document ranked eight candidate problems (A–H) by their suitability as a
**search over `n` integer variables** for pateda's discrete EDAs, and recommended
Problems **A** (unitary compilation), **B** (Clifford/stabilizer design) and **F**
(circuit reduction) as the pure-discrete, braid-like targets. Those three are now
**implemented** in pateda core (no new dependency):

| Problem | pateda core module | factory / named targets |
|---|---|---|
| **A** unitary compilation / synthesis | `discrete_non_binary/problems/circuit_synthesis.py` (+ `brickwork_synthesis.py`) | `make_circuit_synthesis_problem`, `make_brickwork_problem`, `named_target` |
| **B** Clifford / stabilizer design | `discrete_non_binary/problems/stabilizer_synthesis.py` | `make_stabilizer_synthesis_problem`, `named_stabilizer_target` |
| **F** circuit reduction / transpilation | `discrete_non_binary/problems/circuit_reduction.py` | `make_circuit_reduction_problem` |

This extended document does two things:

1. **Enriches the ranking** using the newly added literature in
   `src/pateda/functions/Quantum_Architecture_Search/IBM_Heron/` and
   `.../related_papers/` — a corpus that decisively strengthens the case for A, B
   and F, adds hardware realism (IBM Heron, IBM QX, Rigetti, Berkeley), and
   promotes **E** (layout synthesis / routing) from "companion benchmark" to a
   first-class discrete target.
2. Delivers a **concrete test-instance catalog** for A, B and F — target
   circuits/unitaries/states, gate-set alphabets, and physical qubit
   architectures drawn from those papers — each mapped to the corresponding
   implemented pateda API so the instances are runnable today.

---

## 1. The newly added corpus

Two folders were added since the base analysis. One paper,
`First-Principles_Optical_Descriptors_and_Hybrid_Cl…` (materials-science optical
descriptors), is **mis-filed and out of scope** and is ignored here.

### 1.1 `IBM_Heron/` — synthesis, hardware, native gate sets

| Paper | Core problem | What it contributes here |
|---|---|---|
| **QFAST** — Younis, Sen, Yelick, Iancu (LBNL) | unitary synthesis (A) | Decomposes `U(2ⁿ)` into a product of generic *(function, location)* blocks; Hilbert–Schmidt objective `⟨U_T,U_C⟩_HS = Tr(U_T† U_C)`; **CNOT-count** minimization; topology-aware; up to 7 qubits. Validates A's sequence-of-placements encoding and the exact HS fidelity used in `circuit_synthesis.gate_fidelity`. |
| **Synthetiq** — Paradis, Bichsel, Vechev (OOPSLA 2024) | synthesis over arbitrary finite sets (A/B) | Simulated-annealing synthesis over **arbitrary finite gate sets** (Clifford+T + custom composite gates), ε-approximate, with **partial specifications / don't-cares / relative-phase** freedom. Direct methodological sibling of an EDA over a discrete alphabet. Rich target list (see catalog). |
| **QUEST** — Patel, Younis, Iancu, de Jong, Tiwari | approximate synthesis (A/F) | Systematic **approximation** of circuits to cut CNOT count while bounding output-fidelity loss; circuit partitioning for scale. Motivates A's *approximate* fidelity objective and F's reduction/fidelity trade-off. |
| **Towards Optimal Topology-Aware Synthesis** — Davis et al. (LBNL/Berkeley) | topology-aware synthesis (A/E) | A\* + numerical optimization on real couplings; architectures **Berkeley QNL 8-qubit line** and **IBM Q5 bowtie**; targets QFT, HHL, Fredkin, Toffoli; 2.4×–5.3× CNOT reduction. Supplies architecture + target instances. |
| **Compiling SU(4) to IBM QX** — Zulehner & Wille (ASPDAC'19) | decomposition + mapping (A/E/F) | **Random SU(4) circuits** benchmark; **IBM QX2/QX4 (5q), QX5 (16q), 20q** directed coupling maps; KAK: SU(4)→3 CNOTs; SWAP = 3 CNOTs; CNOT-direction reversal `H·CNOT·H`. Gives F/E its canonical instances. |
| **Quantum compiling with RL on a superconducting processor** — Z. T. Wang et al. (Mach. Learn.: Sci. Technol. 7, 2026) | compilation (A) | Learns to compile with a **discrete native gate set** on real hardware; confirms the discrete-alphabet + fidelity formulation on device. |
| **Practical Fidelity Limits of Toffoli Gates** — AbuGhanem (2025) | multi-qubit gate realization (A/F) | Connectivity-compliant **Toffoli/CCX** decompositions on IBM 127-qubit devices; concrete 3-qubit target + fidelity ceilings. |
| **A hardware-efficient Berkeley gate** — AbuGhanem (Sci. Rep. 2026) | native two-qubit gate (alphabet) | The **Berkeley B gate** as a hardware-efficient entangler → an additional two-qubit alphabet symbol for A/F. |
| `IBM Quantum Heron processor.txt`, `Python libraries for quantum compilation.txt` | hardware / tooling notes | Heron heavy-hex, native basis `{rz, sx, x, cz}`; the reference for pateda's `heron_sx` discretised set and the `qas_heron_*` scripts. |

### 1.2 `related_papers/` — reduction, don't-cares, layout

| Paper | Core problem | What it contributes here |
|---|---|---|
| **Quartz** — Xu, Molavi, Pick, Tannu, Albarghouthi (PLDI 2022) | superoptimization (F) | Generates + verifies **rewrite rules (ECCs)** for arbitrary gate sets; evaluated on **IBM QX5 {U1,U2,U3,CNOT}** and **Rigetti Agave {Rx(±π/2),Rx(π),Rz,CZ}**; cost-based backtracking search. Canonical F formulation and its two gate-set alphabets. |
| **Synthesizing Quantum-Circuit Optimizers (qeso)** — Xu, Molavi, Pick, Tannu, Albarghouthi (UW-Madison) | auto-built optimizers (F) | Automatically synthesizes an optimizer **per device/gate set** — exactly the "reduce to *this* native basis" task F models. |
| **Quantum Circuit Optimization & Transpilation via Parameterized Instantiation** — Younis, Iancu (LBNL, 2022) | optimization + transpilation (F) | Instantiation during optimization/gate-set transpilation; 13% fewer gates avg. Motivates F's combined reduction+fidelity objective. |
| **Neural Guided Sampling for Quantum Circuit Optimization** — Rosenhahn, Osborne, Hirche (2026) | transpiled-circuit shortening (F) | Frames transpilation-length reduction as **guided sampling** over equivalent circuits — a learned sampler, i.e. the same search F does; a natural EDA baseline/competitor. |
| **Practical Insights into Quantum Dead Gate Elimination** — Siebel (TU München, 2026) | dead-gate removal (F) | **Dead gates** = gates with no effect on the measured outcome → removable. The no-op / identity slot and gate-count reward in `circuit_reduction.py` are the search analogue. |
| **Don't Cares in Quantum Circuits: A Security Perspective** — Lushi, Rasmussen (CUNY) | don't-cares taxonomy (F/B) | Classifies **don't-cares** (unitary realization freedom, known intermediate states, unused qubits). Formalizes the partial-specification relaxation that makes F/B easier. |
| **Quantum State Preparation Circuit Optimization Exploiting Don't Cares** — Wang, Tan, Cong (ICCAD'24) | state prep (B/G) | Only the **first column** of `U` matters for state prep ⇒ a huge don't-care set; CNOT-count objective; targets **GHZ, W, Dicke, VBS**; 36% CNOT reduction. Direct source of B/G state instances. |
| **Layout Synthesis for Quantum Computing** — Bochen Tan (UCLA PhD thesis, 2024) | mapping/routing (E) | Optimal-layout synthesis as a discrete assignment + routing problem on device coupling graphs. Elevates E to a first-class pure-discrete target. |

---

## 2. How the new corpus changes the ranking

The base document's decisive axis — **discrete vs. parameterized gate pool** —
is unchanged and is reinforced throughout: every synthesis/optimization paper
above that targets *near-term hardware* works over a **fixed, discrete native
basis** (`{rz(kπ/4), sx, x, cz}`, `{U1,U2,U3,CNOT}`, `{Rx(±π/2),Rx(π),Rz,CZ}`,
Clifford+T). That is precisely pateda's regime. The refinements:

### Problem A — Unitary compilation ★★★★★ (unchanged, now heavily corroborated)
Four independent synthesis engines (**QFAST, Synthetiq, QUEST, Topology-Aware**)
use the *same* three ingredients pateda's `CircuitSynthesisProblem` uses: a
**sequence of (gate, location) choices**, the **Hilbert–Schmidt / phase-invariant
fidelity**, and a **gate-count (CNOT/T) minimization**. QFAST's
`⟨U_T,U_C⟩_HS = Tr(U_T† U_C)` is exactly `gate_fidelity`'s numerator; QUEST's
approximate-synthesis-with-a-fidelity-floor is the `objective="min_error"` /
prefix-max mode. **The alphabet realism is the new contribution**: native Heron
`{rz,sx,x,cz}` (→ `heron_sx`), IBM QX `{U1,U2,U3,CNOT}`, Rigetti Agave, Berkeley
B gate. A stays **Tier 1, rank 1**.

### Problem B — Clifford / stabilizer + state preparation ★★★★☆ → ★★★★★ within Tier 1
The state-prep paper (Wang/Tan/Cong) gives B a whole **new, cheap, well-motivated
instance family** (GHZ, W, Dicke, VBS) with an explicit **don't-care structure**
(only the first column of `U` is constrained) that *matches* pateda's cheap
**state-fidelity** evaluation `|⟨ψ|V|0⟩|²` in `stabilizer_synthesis.py` — you
never form the full unitary, so the don't-cares are exploited by construction.
Synthetiq's arbitrary-finite-set synthesis (Clifford+T) covers the unitary side
(CX, CZ, SWAP, code422). B is now as compelling as A and is the **cheapest**
faithful evaluation in the suite.

### Problem F — Circuit reduction / transpilation ★★☆☆☆ → ★★★★☆ (major upgrade)
The base doc downgraded F because the exact-unitary constraint makes a
fixed-length encoding awkward. **The related-papers corpus resolves this three
ways**, all now reflected in `circuit_reduction.py`:

- **Penalty, not hard constraint** — Quartz/qeso/instantiation all optimize a
  *cost* (gate/CNOT count) while *checking* equivalence; pateda encodes exactness
  as a **penalty** `fitness = (1 − n_real/n) − λ·(1 − fidelity)`, so the
  fixed-length vector is fine and the search is unconstrained.
- **No-op / dead-gate slot** — the dead-gate paper legitimizes an explicit
  **identity symbol** (a slot may be empty); `make_circuit_reduction_problem`
  appends exactly this, so "remove this gate" is a first-class move.
- **Don't-cares** — the two don't-cares papers show the equivalence target can be
  *partial* (state prep, unused qubits, known intermediate states), which is
  exactly the relaxation that turns F into an easier, EDA-friendly landscape.

F is now a **Tier-2** target with concrete device bases to reduce **into**
(Heron, QX5, Agave) and canonical instances (SU(4)→3 CNOTs, SWAP=3 CNOTs,
`CX = H·CZ·H`), all verified in the implementation.

### Problem E — Layout synthesis / qubit routing ★★★☆☆ → recommended companion
Bochen Tan's thesis and the SU(4)→IBM-QX and topology-aware papers make **E** a
mature, purely combinatorial, **quantum-simulation-free** target (assignment +
SWAP routing on a coupling graph). It is not yet implemented but is the natural
next module; its permutation core overlaps `perm_pateda`, and the coupling maps
below (QX2/QX4/QX5/20q, Heron, Berkeley line, Q5 bowtie, Agave) are ready-made
instances.

### Updated tier table

| Tier | Problem | Rating | Status | New evidence |
|---|---|---|---|---|
| 1 | **A** unitary compilation (discrete set) | ★★★★★ | **implemented** | QFAST, Synthetiq, QUEST, Topology-Aware, SU(4)→QX, RL-compiling |
| 1 | **B** Clifford/stabilizer + state prep | ★★★★★ | **implemented** | State-prep don't-cares (GHZ/W/Dicke/VBS), Synthetiq |
| 2 | **F** circuit reduction / transpilation | ★★★★☆ (was ★★☆☆☆) | **implemented** | Quartz, qeso, instantiation, dead gates, don't-cares, neural sampling |
| 2 | **C** VQE ansatz search | ★★★☆☆ | not impl. | (unchanged) |
| 2 | **D** QAOA architecture | ★★★☆☆ | not impl. | (unchanged) |
| 3 | **E** layout synthesis / routing | ★★★★☆ (was ★★★☆☆) | not impl. | Layout-Synthesis thesis, SU(4)→QX, topology-aware |
| 4 | **G** state prep | folds into **B** | via B | now covered by B's state targets |
| 4 | **H** pure θ tuning | — | out of scope | (unchanged) |

---

## 3. Test-instance catalog for the implemented problems (A, B, F)

Each instance names a **target**, an **alphabet**, an **architecture** (coupling
edges), and the **pateda call** that builds it. Little-endian qubit convention
throughout (qubit 0 = LSB), matching qiskit `Operator` and the implementation.

### 3.0 Gate-set alphabets (shared by A and F)

| Alphabet id | Single-qubit gates | Two-qubit | Source paper | pateda selector |
|---|---|---|---|---|
| `clifford_t` | H, T, S, X | CX / CZ | Synthetiq, Ashhab | `single_gate_set="clifford_t"` |
| `clifford` | H, S, S†, X | CX / CZ | Synthetiq, MCTS | `single_gate_set="clifford"` (Problem B default) |
| `heron_sx` | SX, SX†, X, Rz(kπ/4) | CZ | IBM Heron native `{rz,sx,x,cz}` | `single_gate_set="heron_sx"` |
| `pauli_h_t` | H, T, X, Y, Z | CX | Clifford+T variants | `single_gate_set="pauli_h_t"` |
| *(QX5)* | U1, U2, U3 (→ discretise as `heron_sx`) | CNOT | Quartz, SU(4)→IBM QX | approx. via `heron_sx`+CX |
| *(Rigetti Agave)* | Rx(±π/2), Rx(π), Rz(λ) (→ discretise) | CZ | Quartz | approx. via `heron_sx`+CZ |
| *(Berkeley B gate)* | — | B gate (custom 4×4) | Berkeley-gate paper | pass a custom matrix target/alphabet |

The QX5/Agave/Berkeley native sets carry **continuous** rotations; for the
discrete EDA they are used in their **discretised** form (`heron_sx` discretises
Rz to multiples of π/4), which is the fair "same native family, discretised
angle" comparison the `qas_heron_*` scripts already run.

### 3.1 Physical qubit architectures (coupling maps)

| Architecture | Qubits | Topology | Source | Use |
|---|---|---|---|---|
| **IBM Heron** | 156 (patch: 5–9) | heavy-hex, native `{rz,sx,x,cz}` | IBM_Heron notes | A/F on Heron patches (`heron_coupling_map`, `select_patch`) |
| **IBM QX2 / QX4** | 5 | directed, bowtie-ish | SU(4)→IBM QX | E/F small directed instances |
| **IBM QX5** | 16 | directed 2×8 ladder | SU(4)→IBM QX, Quartz | A/F/E; Quartz gate set |
| **IBM 20-qubit** | 20 | directed lattice | SU(4)→IBM QX | E routing |
| **IBM Q5 bowtie** | 5 | bowtie | Topology-Aware | A on constrained 5q |
| **Berkeley QNL line** | 8 | linear (path) | Topology-Aware | A/E on a line (hardest routing) |
| **Rigetti Agave** | 8 | ring/octagon | Quartz | F; Agave gate set |

For A/F the architecture enters through the **`edges=`** argument of the alphabet
factory (only connectivity-allowed two-qubit placements become symbols); e.g. a
linear 3-qubit chain is `edges=[(0,1),(1,2)]`, a bowtie/ring is its edge list.
`scripts/qas_heron_circuit_synthesis.py` already derives Heron patches; the small
maps above can be written inline as edge lists.

### 3.2 Problem A — unitary compilation / synthesis instances

Target unitaries to approximate over a discrete alphabet; objective =
phase-invariant fidelity `|Tr(U†V)|²/d²` (prefix-max ⇒ minimum-gate sub-circuit).

| # | Target | q | Alphabet | Architecture | Source | pateda call |
|---|---|---|---|---|---|---|
| A1 | `H`, `T`, `S`, `X` (single native gate) | 1 | `heron_sx` | any | RL-compiling, Heron | `make_circuit_synthesis_problem(named_target("H")[0], L, single_gate_set="heron_sx")` |
| A2 | `CX`, `CZ` | 2 | `heron_sx`+CZ | `[(0,1)]` | Heron, SU(4)→QX | `named_target("CX")` → `make_circuit_synthesis_problem(...)` (EDA finds `CX=H·CZ·H`) |
| A3 | `SWAP`, `iSWAP` | 2 | `clifford_t`+CX | `[(0,1)]` | SU(4)→QX (SWAP=3 CNOTs) | `named_target("SWAP")` |
| A4 | `QFT2`, `QFT3` | 2–3 | `clifford_t`+CX | line / bowtie | Topology-Aware (QFT) | `named_target("QFT3")` |
| A5 | `Toffoli` (CCX) | 3 | `clifford_t`+CX | line `[(0,1),(1,2)]` / Q5 bowtie | Toffoli-fidelity, Topology-Aware | `named_target("Toffoli")` |
| A6 | `Fredkin` (CSWAP) | 3 | `clifford_t`+CX | bowtie | Topology-Aware (Fredkin) | `named_target("Fredkin")` |
| A7 | **Random SU(4)** circuit | 2 | `clifford_t`+CX | `[(0,1)]` | SU(4)→IBM QX benchmark | `named_target("RANDq2", seed=s)` |
| A8 | **Haar-random** `U(2ᵏ)`, k≤3 | ≤3 | `clifford_t`+CX | line | QFAST, Ashhab | `named_target(f"RANDq{k}", seed=s)` |
| A9 | HHL sub-block (custom `U`) | 2–3 | `clifford_t`+CX | line | Topology-Aware (HHL) | `make_circuit_synthesis_problem(U_matrix, L, ...)` |
| A10 | Synthetiq targets: RCCCX, CCT, CCiSWAP, C√SWAP, C√iSWAP, MCX | 3–4 | `clifford_t`+CX | line / heavy-hex patch | Synthetiq | build matrix → `make_circuit_synthesis_problem(U, L, ...)` |

Brickwork / minimum-**depth** variant of any of the above:
`make_brickwork_problem(target, edges=..., n_layers=L, single_gate_set="heron_sx",
two_qubit_gate="CZ")` (see `qas_heron_brickwork.py`).

### 3.3 Problem B — Clifford / stabilizer & state-preparation instances

State targets scored by `|⟨ψ|V|0…0⟩|²` (cheap state-vector sweep — the don't-care
"only first column matters" relaxation, built in); unitary targets by gate
fidelity. Alphabet = `clifford` `{H,S,S†,X}` + CX/CZ.

| # | Target | kind | q | Source | pateda call |
|---|---|---|---|---|---|
| B1 | `Bell` = (|00⟩+|11⟩)/√2 | state | 2 | canonical | `make_stabilizer_synthesis_problem("Bell", L)` |
| B2 | `GHZ<n>` (e.g. GHZ3, GHZ4, GHZ5) | state | n | State-prep, MCTS | `make_stabilizer_synthesis_problem("GHZ4", L)` |
| B3 | `Plus<n>` = |+⟩^n | state | n | stabilizer basis | `make_stabilizer_synthesis_problem("Plus3", L)` |
| B4 | `code422` = [[4,2,2]] logical |00⟩_L | state | MCTS (error detection) | `make_stabilizer_synthesis_problem("code422", L)` |
| B5 | **W state** W_n (custom vector) | state | 3–4 | State-prep don't-cares | `make_stabilizer_synthesis_problem(w_vector, L, target_kind="state", n_qubits=n)` |
| B6 | **Dicke state** D_n^k (custom vector) | state | 4 | State-prep don't-cares | pass `dicke_vector` as above |
| B7 | **VBS / AKLT** state (custom vector) | state | 4 | State-prep don't-cares | pass `vbs_vector` as above |
| B8 | `CX`, `CZ`, `SWAP` (Clifford unitary) | unitary | 2 | Synthetiq, MCTS | `make_stabilizer_synthesis_problem("SWAP", L)` |

Notes: W/Dicke/VBS are *not* stabilizer states, but the state-fidelity objective
still applies — they test whether a Clifford(+extension) circuit approximates
them, and are the direct instances from the state-prep paper. GHZ/Bell/Plus/
code422 are exact (fidelity 1.0, verified).

### 3.4 Problem F — circuit reduction / transpilation instances

Reduce a target `U` to a short circuit over a **restricted native basis**;
objective `fitness = (1 − n_real_gates/n) − λ·(1 − fidelity)`, `λ` (penalty)
default 2. Alphabet includes an explicit **no-op**. The interesting instances are
those with a known short native form.

| # | Target `U` | reduce into | architecture | known optimum | Source | pateda call |
|---|---|---|---|---|---|---|
| F1 | `CX` | `heron_sx`+CZ | `[(0,1)]` | `H·CZ·H` (3 gates) | Heron, Quartz | `make_circuit_reduction_problem(named_target("CX")[0], L, restricted_single_set="heron_sx", two_qubit_gate="CZ")` |
| F2 | `H` | `heron_sx`+CZ | 1q | `SX·Rz·SX` (3, native) | Heron | `make_circuit_reduction_problem(named_target("H")[0], L, restricted_single_set="heron_sx")` |
| F3 | `SWAP` | `clifford_t`+CX | `[(0,1)]` | 3 CNOTs | SU(4)→QX | `make_circuit_reduction_problem(named_target("SWAP")[0], L, restricted_single_set="clifford_t", two_qubit_gate="CX")` |
| F4 | Random **SU(4)** | `heron_sx`+CZ | `[(0,1)]` | ≤3 two-qubit (KAK) | SU(4)→QX, QFAST | `make_circuit_reduction_problem(named_target("RANDq2", s)[0], L, ...)` |
| F5 | `QFT2` | `heron_sx`+CZ | `[(0,1)]` | short native | Topology-Aware | reduce `named_target("QFT2")[0]` |
| F6 | `Toffoli` | `clifford_t`+CX | line | 6-CNOT decomposition | Toffoli-fidelity | reduce `named_target("Toffoli")[0]` |
| F7 | **Redundant / dead-gate** circuit (e.g. `X·X`, `H·H`) as `U=I` | `heron_sx`+CZ | 1q–2q | empty circuit | Dead-gate paper | reduce `np.eye(2**q)` — search must find the no-op |
| F8 | `CX` on **reversed** direction | `heron_sx`+CZ | directed `[(1,0)]` | `H⊗H · CZ · H⊗H` | SU(4)→QX (direction reversal) | set `edges` to the allowed direction |

F is the same engine as A with a length reward + no-op; the "reduce into the
device basis" framing (Quartz/qeso: QX5 `{U1,U2,U3,CNOT}`, Agave
`{Rx,Rz,CZ}`) is captured by choosing `restricted_single_set` + `two_qubit_gate`
+ `edges` for the target device.

---

## 3.5 Partial specification and don't-care variants (implemented)

The don't-cares line of the corpus (Wang/Tan/Cong state-prep; Lushi & Rasmussen
taxonomy; the dead-gate thesis; Synthetiq/QUEST approximate synthesis) is
implemented as a **care-restricted objective** that plugs into the *same*
genotype, alphabet, connectivity and decoder of Problems A and F — only the
**objective** changes. The target stops being a single unitary `U` to match
exactly and becomes a *partial specification*: the circuit must reproduce `U`
only on a declared **care** set, and everything else is free. Because this only
enlarges the set of perfect solutions and shortens the circuits that reach them,
it yields a strictly easier landscape for the EDA.

### API (`circuit_synthesis.py`, `circuit_reduction.py`)

A `CareSpec` declares the care set in one of two ways:

- **Care inputs** — an array of input states `|ψ_k⟩` (rows). The circuit `V`
  only has to match `U|ψ_k⟩` on those inputs; the remaining columns of `U` are
  don't-cares. Helpers:
  - `basis_care(n_qubits, fixed=None)` — computational-basis inputs, optionally
    with some qubits pinned (`fixed={2:0}` = ancilla-in-`|0⟩` don't-care).
    `fixed=None` is the full basis and reproduces ordinary compilation.
  - `state_prep_care(n_qubits)` — the single input `|0…0⟩` (only the first
    column of `U` matters; the state-preparation don't-care).
  - `care_from_states([...])` — an arbitrary set (an orthonormal subspace basis
    gives an **isometry / encoder** target).
  - `per_output_phase=True` lets each care output carry its own phase (a
    relative-phase don't-care); the default shares one global phase (coherent
    care-subspace fidelity).
- **Care mask** — `CareSpec(mask=M)` with a `d×d` 0/1 matrix selecting the
  specified entries of `U` (masked / partial matrix specification, e.g.
  reversible-logic embeddings whose unspecified outputs are free).

The scoring function is `partial_fidelity(V, U, care)`, a phase-invariant
similarity in `[0,1]`:

- inputs, coherent: `|Σ_k ⟨Uψ_k|Vψ_k⟩|² / ((Σ_k‖Uψ_k‖²)(Σ_k‖Vψ_k‖²))`
- inputs, per-output-phase: `mean_k |⟨Uψ_k|Vψ_k⟩|² / (‖Uψ_k‖²‖Vψ_k‖²)`
- mask: `|Σ_{ij∈care} U*_{ij} V_{ij}|² / ((Σ|U|²)(Σ|V|²))`

**Invariant (verified in `tests/test_circuit_care.py`):** a full basis / all-ones
mask makes `partial_fidelity == gate_fidelity`, so care is a strict
generalization; `state_prep_care` reduces to the state fidelity
`|⟨ψ|V|0⟩|²` already used by Problem B. Inputs mode is evaluated by propagating
the `K` care states through the circuit (`O(K·d²)` per gate), so state
preparation (`K=1`) is as cheap as the Problem-B state sweep.

### Problem A — care objective

```python
from pateda.functions.discrete_non_binary.problems import (
    named_target, make_circuit_synthesis_problem, state_prep_care,
    create_care_objective_function)

H, _ = named_target("H")
prob = make_circuit_synthesis_problem(
    H, n_layers=8, single_gate_set="heron_sx", two_qubit_gate="CZ",
    care=state_prep_care(1))                     # prepare |+> = H|0>, don't-care rest
obj = create_care_objective_function(prob, objective="min_error")
# UMDA on obj reaches care fidelity 1.0; prob.best_care_prefix_length(x) = min gates
```

`create_care_objective_function(problem, objective="min_error"|"full")` scores
on the `CareSpec` instead of the full unitary; `min_error` keeps the prefix-max
(minimum-gate) behaviour under the don't-cares
(`min_error_care_fitness` / `best_care_prefix_length`).

### Problem F — care-fidelity penalty objective

The exactness penalty is computed on the care fidelity rather than the full
fidelity, so the reduction only preserves the specified part of `U`:

```
fitness(x) = (1 − n_real_gates/n) − λ·(1 − care_fidelity(x))
```

```python
from pateda.functions.discrete_non_binary.problems import (
    named_target, make_circuit_reduction_problem, state_prep_care,
    create_care_reduction_objective_function)

CZ, _ = named_target("CZ")
red = make_circuit_reduction_problem(
    CZ, n_layers=8, restricted_single_set="heron_sx", two_qubit_gate="CZ",
    penalty=2.0, care=state_prep_care(2))        # CZ|00> = |00>
obj = create_care_reduction_objective_function(red)
# the empty circuit is care-exact -> care_fitness = 1.0 (max); exact fitness is penalised
```

`CircuitReductionProblem.care_fitness` and
`create_care_reduction_objective_function` are the don't-care-aware counterparts
of `fitness` / `create_circuit_reduction_objective_function`; any gate that
affects only don't-care outputs (a **dead gate**) can be dropped via the no-op
symbol, which is the 36 %-CNOT-reduction regime of the state-prep paper. Because
`care_fidelity ≥ full_fidelity` on the specified part, the care objective
Pareto-dominates the exact one and admits shorter circuits.

### Instance mapping

| Don't-care source | `CareSpec` | Problem |
|---|---|---|
| State preparation (only `\|0…0⟩` enters) | `state_prep_care(n)` | A (state target), F (reduce modulo prep) |
| Isometry / QEC encoder (code subspace) | `care_from_states(code_basis)` | A, B |
| Ancilla in known state | `basis_care(n, fixed={q:0})` | A, F |
| Reversible-logic embedding (free outputs) | `CareSpec(mask=M)` | A, F |
| Relative-phase freedom | `per_output_phase=True` | A, F |
| Dead gates | any care + no-op alphabet | F |

Multi-objective variant: pair `(gate count, care_fidelity)` and hand it to
pateda's multi-objective EDAs for a size-vs-accuracy Pareto front whose extent
the don't-care set controls.

---

## 4. Practical notes for running the catalog

- **Alphabet cardinality / problem size.** Use `alphabet_cardinality(...)` and
  `estimate_problem_size(...)` before launching; connectivity (`edges`) shrinks
  the alphabet by dropping disallowed two-qubit placements, which is the main
  lever for keeping the search space tractable on larger patches.
- **Objective mode.** `objective="min_error"` (prefix-max fidelity) gives the
  **minimum-gate** sub-circuit for free (A, B); `circuit_reduction` folds the
  length reward directly into `fitness`. QUEST-style approximate synthesis = the
  same prefix-max mode with a fidelity floor read off `best_prefix`.
- **Custom matrices/vectors** (A9, A10, B5–B7): build the target array (little-
  endian) and pass it in place of a named target; `n_qubits` is inferred from the
  dimension. W/Dicke/VBS vectors and Synthetiq unitaries (RCCCX, CCT, …) are
  constructed once as NumPy arrays.
- **Hardware comparison.** `scripts/qas_heron_circuit_synthesis.py` and
  `scripts/qas_heron_brickwork.py` already compare the EDA against qiskit
  `transpile` on Heron patches with the *same* connectivity and fidelity metric —
  the template for benchmarking any A/F instance above against a classical
  compiler.
- **No new core dependency.** All A/B/F instances above run on pateda core with
  NumPy only; qiskit is used **only** in the `scripts/` comparison layer.

---

## 5. Updated paper-by-paper table (new corpus)

| Paper | Problem(s) | Key instance / alphabet / architecture contribution | pateda mapping |
|---|---|---|---|
| QFAST (Younis et al., LBNL) | A | HS fidelity `Tr(U_T†U_C)`; CNOT-count; Haar `U(2ⁿ)` up to 7q; topology-aware | A8, `gate_fidelity` |
| Synthetiq (Paradis et al., OOPSLA'24) | A/B | arbitrary finite sets; partial specs/don't-cares; RCCCX, CCT, CCiSWAP, C√SWAP, C√iSWAP, MCX | A10, B8 |
| QUEST (Patel et al.) | A/F | approximate synthesis with fidelity floor; CNOT reduction | prefix-max mode |
| Topology-Aware (Davis et al.) | A/E | Berkeley 8q line, IBM Q5 bowtie; QFT, HHL, Fredkin, Toffoli | A4–A6, A9; §3.1 |
| Compiling SU(4)→IBM QX (Zulehner & Wille) | A/E/F | random SU(4); QX2/QX4/QX5/20q directed maps; SWAP=3 CNOTs; dir. reversal | A7, F3, F4, F8; §3.1 |
| RL compiling (Z. T. Wang et al., 2026) | A | discrete native set on device | A1 |
| Toffoli fidelity limits (AbuGhanem, 2025) | A/F | connectivity-compliant CCX; IBM 127q | A5, F6 |
| Berkeley B gate (AbuGhanem, 2026) | alphabet | hardware-efficient two-qubit entangler | §3.0 (custom) |
| Quartz (Xu et al., PLDI'22) | F | ECC rewrite rules; QX5 `{U1,U2,U3,CNOT}`, Agave `{Rx,Rz,CZ}` | F, §3.0 alphabets |
| qeso (Xu et al., UW-Madison) | F | per-device optimizer synthesis | F framing |
| Instantiation transpilation (Younis & Iancu, 2022) | F | optimize + gate-set transpile; 13% fewer gates | F objective |
| Neural Guided Sampling (Rosenhahn et al., 2026) | F | transpiled-length reduction as guided sampling | F (EDA = sampler baseline) |
| Dead Gate Elimination (Siebel, 2026) | F | dead gates removable → no-op slot | F7, `_identity_idx` |
| Don't Cares — Security (Lushi & Rasmussen) | F/B | don't-care taxonomy (realization / intermediate / unused) | partial-spec relaxation |
| State-prep don't-cares (Wang, Tan, Cong, ICCAD'24) | B/G | first-column-only; GHZ, W, Dicke, VBS; 36% CNOT cut | B2, B5–B7; state-fidelity |
| Layout Synthesis (Bochen Tan, UCLA'24) | E | optimal mapping + routing on coupling graphs | E (next module) |

---

## 6. Summary

The added corpus does not overturn the base ranking — it **hardens it with
hardware realism and independent corroboration**, and it retroactively justifies
the three problems now implemented in pateda:

- **A** is the consensus formulation of four modern synthesis engines (QFAST,
  Synthetiq, QUEST, Topology-Aware) — sequence of (gate, location) + HS fidelity
  + gate-count — now with real native alphabets and architectures.
- **B** gains a rich, cheap state-preparation instance family (GHZ/W/Dicke/VBS)
  whose don't-care structure matches pateda's state-fidelity evaluation exactly.
- **F**, previously discounted, is promoted to Tier 2: the penalty formulation,
  the no-op/dead-gate slot, and don't-care relaxations (all now in
  `circuit_reduction.py`) are precisely what Quartz/qeso/instantiation/dead-gate/
  don't-cares prescribe.

The catalog in §3 gives ready-to-run instances for all three across the
Clifford, Clifford+T, Heron, IBM QX and Rigetti/Berkeley alphabets and the
Heron/QX/Berkeley/Q5 architectures, each wired to the implemented pateda API.
The clear next target is **E** (layout synthesis / routing), for which the same
coupling maps already serve as instances.
