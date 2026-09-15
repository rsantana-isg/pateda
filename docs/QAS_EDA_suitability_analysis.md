# Quantum circuit / architecture problems as discrete-EDA search — suitability ranking

Analysis of the papers in
`src/pateda/functions/Quantum_Architecture_Search/`, assessing which
quantum-circuit-design problems can be posed as a **search over `n` integer
variables** whose decoding builds a quantum structure to optimize — the same
pattern already used by the **braid** problem in pateda
(`discrete_non_binary/problems/braid*.py`) — and how suitable each is for the
**discrete EDAs** available in pateda (UMDA, PBIL, TreeEDA, EBNA, BOA, MNFDA/-G/-P,
MKEDA, AffEDA).

## 0. Executive verdict

**Yes — quantum circuit design maps naturally onto discrete-EDA search, and one
paper already does exactly this** (Soloviev et al., an EDA for quantum
architecture search). The braid problem is the special case "single-qubit,
discrete generator set, product of matrices"; the general family is "choose `n`
gates from a discrete pool → decode to a circuit/unitary → score it."

The single decisive factor for *discrete-EDA* suitability is **whether the gate
pool is discrete or carries continuous parameters**:

- **Discrete gate pool** (Clifford, Clifford+T, `{H,T,CNOT}`, fixed-angle
  rotations, braid generators, discrete CNOT placements) ⇒ the objective is a
  pure function of the integer vector ⇒ **ideal, exactly like braid**.
- **Parameterized gate pool** (`Rx(θ),Ry(θ),Rz(θ)`) ⇒ **bi-level**: the EDA
  searches the discrete structure while an inner classical optimizer tunes `θ`
  for every candidate ⇒ still works (Soloviev use UMDA) but each evaluation is
  expensive and noisy, and barren plateaus (BPs) appear.

Ranking below is dominated by this distinction.

---

## 1. The common template (and its link to braid)

Every candidate reduces to:

1. **Representation** — a fixed-length vector `x ∈ {0,…,c_1-1}×…×{0,…,c_n-1}`
   (mixed cardinality allowed; pateda EDAs support this natively). Two encodings
   recur in the papers:
   - **Grid / matrix** (Soloviev; survey "tensor" encoding): `X_ij` = gate at
     qubit `i`, layer `j`; flatten to `n·m` variables of cardinality
     `|gate pool|`.
   - **Sequence / list** (MCTS; survey "list" encoding; braid): `x_t` = the
     `t`-th operation from the pool; a path of length `p`.
2. **Decode** — deterministic map `x → circuit → unitary/state` (+ optional
   post-processing that removes redundant gates: Soloviev's "hard rules").
3. **Objective** (maximize) — a scalar computed from the decoded structure:
   gate fidelity `|Tr[U V†]|²/d²` (compilation; = braid's phase-invariant
   metric), energy `⟨H⟩` (VQE), problem cost (QAOA), circuit length/CNOT/T-count
   (synthesis/reduction), routing cost (mapping).

This is **exactly** the braid `BraidProblem` contract (cardinality-`2k` integer
vector → matrix product → phase-invariant distance), so the existing
`braid`/`braid_benchmark` machinery — including the new **prefix-minimum-error /
minimum-length** objective and the a-posteriori truncation — generalizes to
several of the problems below with little new code.

---

## 2. Candidate problems (with representation, objective, evaluation cost)

| # | Problem | Discrete representation | Objective | Gate pool | Eval cost | Papers |
|---|---|---|---|---|---|---|
| A | **Unitary compilation / circuit synthesis** (approximate a target gate `U`) | sequence of `n` gates from a discrete library | phase-invariant fidelity `|Tr[UV†]|²/d²` or Frobenius distance | **discrete** | small-`q` matrix products (cheap for ≤6–8 qubits) | Ashhab (combinatorial); Multi-target compilation; Yan survey; (braid) |
| B | **Clifford / stabilizer circuit design** (error-correction/detection encoders, e.g. [[4,2,2]]) | sequence of `{H,S,CNOT}` gates | codeword/stabilizer correctness (exact) or fidelity | **discrete** | very cheap (stabilizer formalism / small sim) | MCTS ([[4,2,2]], error detection) |
| C | **VQE ansatz architecture search** (ground state of `H`) | grid `X_ij` of gates per qubit×layer | `min ⟨H⟩` (+ trainability/IC) | parameterized (`Rx/Ry/Rz`) | **expensive**: inner `θ`-optimization + circuit simulation per candidate; BPs | **Soloviev (EDA!)**; survey; MCTS (H₂,LiH,H₂O) |
| D | **QAOA architecture for combinatorial optimization** (MaxCut/QUBO) | layer/gate structure choices (+ few angles) | problem cost `⟨C⟩` | mostly fixed + few continuous angles | moderate (simulation; few params) | survey (RL-QAOA); MCTS (weighted MaxCut) |
| E | **Qubit mapping & routing / transpilation layout** | logical→physical assignment (permutation) + SWAP insertions | added-SWAP count / depth under hardware connectivity | **discrete** | **very cheap** (graph/routing cost, no quantum sim) | Yan survey; Rosenhahn (QAM) |
| F | **Circuit reduction to a restricted gate set** (transpilation) | sequence of local rewrite choices / target-basis gates | circuit length s.t. unitary preserved | **discrete** | cheap–moderate (equivalence check) | Rosenhahn |
| G | **State preparation** (approximate target state `|ψ⟩`) | sequence/grid of gates | state fidelity `|⟨ψ|V|0⟩|²` | discrete or parameterized | small-`q` simulation | Ashhab; multi-target; survey |
| H | **Pure parameter tuning** (VQA `θ` only) | — (continuous) | `⟨H⟩` | continuous | — | (all VQAs) — **out of scope: not discrete** |

---

## 3. Ranking by discrete-EDA suitability

Scored on: (i) clean fixed-length integer representation, (ii) objective fully
determined by the discrete vector (no inner continuous loop), (iii) cheap
deterministic evaluation, (iv) exploitable variable structure for multivariate
EDAs, (v) closeness to the existing braid infrastructure.

### Tier 1 — Ideal (pure discrete, braid-like) — **recommended first targets**

1. **A. Unitary compilation with a discrete gate set** ★★★★★
   The direct generalization of braid to arbitrary targets and multi-qubit gate
   pools (Clifford+T, `{H,T,CNOT_ij}`, discrete-angle rotations). Objective is a
   pure function of the integer vector (fidelity/distance), identical in form to
   braid's. **~80% already implemented** in pateda: `BraidProblem` +
   `braid_benchmark` provide the sequence→product→phase-invariant-fidelity
   pipeline, the `su4_fibonacci` 2-qubit generator set, and the
   prefix-min/minimum-length objective. Structure is exploitable (adjacent-gate
   commutation/cancellation ⇒ local dependencies for TreeEDA/EBNA/MNFDA).
   *Evidence it works:* Ashhab et al. show ~20% of discrete CNOT-placement
   configurations reach unit fidelity at minimum size, so combinatorial search
   finds optima readily.

2. **B. Clifford / stabilizer circuit design (QEC encoders, error detection)** ★★★★☆
   Fully discrete `{H,S,CNOT}` pool, **no continuous parameters**, and the
   objective (does the circuit realize the target stabilizer code / codewords)
   is exactly and cheaply computable via the stabilizer formalism — arguably the
   *cheapest* faithful evaluation of all. Slightly more niche and needs a small
   stabilizer simulator, hence just below A.

### Tier 2 — Strong, but bi-level (discrete outer + continuous inner)

3. **C. VQE ansatz architecture search** ★★★☆☆ (★★★★ if angles discretized)
   **Already demonstrated with a univariate EDA** (Soloviev et al.: `n·m` integer
   grid, multinomial `p(X_ij)`, decode, `min⟨H⟩`), so feasibility is proven and
   it is the most "citable" match. Downgraded only because each fitness
   evaluation requires an inner `θ`-optimization + circuit simulation and must
   cope with barren plateaus (their fix: information-content trainability metric
   + surrogate). **Discretizing the rotation angles** (fixed-angle set) collapses
   it to Tier 1 and is the natural pateda entry point.

4. **D. QAOA architecture for combinatorial optimization** ★★★☆☆
   Discrete structure choices with only a few continuous angles; problem cost is
   the objective. Attractive because pateda already owns the *classical*
   combinatorial targets (MaxCut, UBQP/QUBO, Ising) that QAOA solves, enabling
   apples-to-apples EDA-vs-QAOA studies. Still needs circuit simulation.

### Tier 3 — Suitable, different flavor (combinatorial, cheap, not decode-to-unitary)

5. **E. Qubit mapping & routing** ★★★☆☆
   A clean permutation-plus-discrete-insertion problem with a **very cheap,
   quantum-simulation-free** objective (SWAP count / depth on a coupling graph).
   Highly tractable for EDAs, but it is a routing/assignment problem rather than
   a gate-decoding one, and its permutation core overlaps `perm_pateda`.

6. **F. Circuit reduction to a restricted gate set** ★★☆☆☆
   Discrete, but the "preserve the exact unitary" equivalence constraint makes
   the feasible space awkward for a fixed-length vector encoding; in practice it
   reduces to **A with a length penalty** (synthesize the shortest circuit of the
   restricted basis matching the target), so it is best addressed *via* A.

### Tier 4 — Out of scope

7. **G. State preparation** — same as A/C depending on the pool; fine when the
   pool is discrete (then it is a Tier-1 variant with a state-fidelity objective).
8. **H. Pure `θ` tuning** — continuous; excluded (discrete EDAs only).

---

## 4. Mapping to pateda

- **EDAs.** All candidates use mixed-cardinality integer vectors, so every
  pateda discrete EDA applies unchanged. Soloviev used a *univariate* EDA (=
  pateda `UMDA`/`PBIL`); the gate-interaction structure (commutation,
  cancellation, "two consecutive H = I") gives **local dependencies** that
  pateda's *multivariate* EDAs (`TreeEDA`, `EBNA`, `BOA`, `MNFDA`/`MNFDAG`,
  `MKEDA`) can exploit — a natural research angle (does linkage learning help
  QAS?).
- **Existing infrastructure.** `braid.py` / `braid_benchmark.py` already provide
  the sequence→matrix-product→phase-invariant-fidelity decode, a generator-set
  registry (`fibonacci`, `weave`, `ising`, metaplectic, `su4_fibonacci`), target
  families, the **prefix-minimum-error / minimum-length** objective, and the
  Ising/MAX-SAT-style `make_*`/`load_*_benchmark_instance` interface. Problem A
  is largely a re-parameterization of this (arbitrary target unitary + a
  discrete multi-qubit gate library).
- **What is missing** to cover A/B/C at scale: a lightweight *circuit
  simulator/decoder* (statevector or unitary product for small `q`; a stabilizer
  simulator for B; `⟨H⟩` evaluation for C). For A on ≤6–8 qubits, plain NumPy
  Kronecker products of a discrete gate library suffice — no new dependency.

---

## 5. Concrete recommendation

1. **Implement Problem A first** as a `quantum_compilation` benchmark that
   *generalizes braid*: arbitrary target unitary `U` (any `q`), a **discrete
   multi-qubit gate library** (Clifford+T with all qubit placements), sequence
   encoding of length `n`, phase-invariant fidelity objective, reusing
   `BraidProblem` + the prefix-min objective. This is the lowest-effort,
   highest-fidelity match and immediately benchmarkable with all pateda EDAs.
2. **Then Problem C (VQE) with discretized angles**, mirroring Soloviev's grid
   encoding, to obtain a directly comparable EDA-QAS result on the same
   Hamiltonians — and to test whether multivariate pateda EDAs beat their
   univariate baseline.
3. **Optionally Problem E (qubit routing)** as a cheap, purely combinatorial
   companion benchmark (no quantum simulator needed).

---

## 6. Paper-by-paper summary

| Paper | Core problem | Representation | Discrete-EDA relevance |
|---|---|---|---|
| Soloviev, Dunjko, Bielza, Larrañaga, Wang (2024), *Trainability maximization using EDAs … for QAS*, arXiv:2407.20091 | VQE ansatz search (C) | `n·m` integer grid, multinomial per cell | **Direct**: QAS already solved with a (univariate) EDA; the blueprint |
| Martyniuk, Jung, Paschke (2024), *Quantum Architecture Search: A Survey*, arXiv:2406.06210 | taxonomy of QAS (A–G) | list / grid-tensor / DAG / path encodings | Confirms integer encodings and tasks; situates EDAs among strategies |
| Ashhab, Yoshihara, Tsuji, Sato, Semba (2024), *Quantum circuit synthesis via random combinatorial search*, Phys. Rev. A 109, 052605 | unitary/state synthesis (A/G) | sequence of discrete CNOT placements (cardinality `n(n-1)/2`) | **Direct**: pure combinatorial search; ~20% of configs are optimal ⇒ EDA-friendly |
| Wang, Usman, Parampalli, Hollenberg, Myers (2023), *Automated Quantum Circuit Design With Nested MCTS*, IEEE TQE 4 | VQE, QAOA, linear systems, **QEC encoders** (A–D) | path of `p` operations from a device-aware pool | Sequence encoding = integer vector; Clifford tasks are pure-discrete (Tier 1/B) |
| Vu Tuan Hai et al. (2024), *Multi-target quantum compilation algorithm*, Mach. Learn.: Sci. Technol. 5, 045057 | unitary compilation, multi-target (A) | ansatz structure + `θ` (GA-searched) | Confirms the fidelity objective `|Tr[UV†]|²/d²`; multi-target ⇒ multi-objective EDA |
| Rosenhahn, Osborne, Hirche (2025), *Optimization driven quantum circuit reduction*, New J. Phys. 27, 104509 | circuit reduction/transpilation (F) | local rewrite / restricted-basis gate choices | Discrete but constrained; best cast as A-with-length-penalty |
| Yan et al. (2025), *Quantum Circuit Synthesis and Compilation Optimization: Overview and Prospects*, arXiv:2407.00736 | full pipeline: synthesis + mapping/routing (A,E,F) | gate-model / DAG / tensor + qubit-assignment | Adds qubit mapping/routing (E) as a cheap combinatorial EDA target |
