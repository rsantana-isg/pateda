# Bioinformatics Problems Benchmark for pateda EDAs

A systematized benchmark of **bioinformatics objective functions** for testing the
estimation of distribution algorithms (EDAs) implemented in `pateda`. It gathers
six related problems under a common structure, records their implementation and
data status, and specifies the representation (cardinality, number of variables)
each one exposes to the standard pateda EDA interface.

All source data live in `docs/protein_problems/` (papers, the legacy C++ code in
`protein_code/` and `rotamer_code/`, and the RNA implementation in `rna_design/`).

## 0. The common pateda interface

Every pateda discrete EDA (`UMDA`, `PBIL`, `TreeEDA`, `EBNA`, `BOA`, the MN-FDA
family, `MKEDA`, `AffEDA`, …) consumes exactly three things:

- **`n_vars`** — number of integer variables;
- **`cardinality`** — a length-`n_vars` integer array `[r_1,…,r_n]` (mixed
  cardinality is fully supported);
- **`fitness_func`** — a callable mapping an individual (or a population) to a
  scalar the EDA **maximizes** (minimization objectives are negated).

A problem is "benchmark-ready" when it provides these three, plus an
**instance loader** `load_*_instance(index) -> (problem, optimal_fitness)`
mirroring the existing `load_ising_benchmark_instance` / `load_circuit_synthesis_instance`
pattern, so experiments can sweep all instances by **index**. Optional
components are a **repairing method** (for constrained representations) and a
**local optimizer**.

## 1. Summary status matrix

> **Implementation status (updated).** Problems 1, 2, 3 and 6 are now
> **fully implemented** in pateda core and exercised end-to-end by
> `tests/test_bioinformatics_benchmark.py`. Problems 4 and 5 are **frozen** (not
> implemented) by decision; the analysis below is retained for when they resume.
> New modules: `discrete_non_binary/problems/hp_benchmark.py` (registry + 3D +
> functional) and `discrete_non_binary/problems/rna_design.py` (RNA wrapper); the
> self-avoiding repair `repairing/hp_backtracking.py` now supports 2D **and** 3D.

| # | Problem | Representation | `n_vars` | Cardinality | Objective | Implemented in pateda | Instances / data available | External dep. |
|---|---|---|---|---|---|---|---|---|
| 1 | **HP 2D** lattice folding | relative moves | `L` (residues; first 2 fixed) | **3** `{L,F,R}` | max H–H contacts (min energy) | **Yes** (`hp_protein.py` + `hp_benchmark.py`) + 2D/3D repair | **Yes** — 16-instance indexed registry `HP_INSTANCES` + optima (`load_hp_instance`) | none |
| 2 | **HP 3D** lattice folding | relative moves | `L` | **5** `{U,F,D,Zf,Zd}` | max H–H contacts in 3D | **Yes** (`hp_benchmark.py`: `eval_chain_3d`, `load_hp_instance(i,"3d")`) | reuses #1 registry sequences; 3D optima unknown | none |
| 3 | **Functional HP 2D** | relative moves | `L` (=25 for bundled set) | **3** | functional-model fitness (shifted HP, εHH=−2, else −1) | **Yes** (`hp_benchmark.py`: `load_functional_hp_instance`) | **Yes** — all **15 575** of `2dfmp.dat` by index | none |
| 4 | **Side-chain placement** (rotamer/SCP) | rotamer index per residue | `n` residues | **variable** `r_i≤10` | min energy = singletons + pairwise over contact graph | **FROZEN** | **energy-table instances NOT present** (folder holds SNP data) | none (once tables given) |
| 5 | **Protein design** (contact potentials) | amino acid per residue | `n` residues | **20** | min contact potential over contact graph | **FROZEN** | needs contact graph + 20×20 potential (e.g. MJ) | none |
| 6 | **RNA structure design** | reduced mixed-card. groups | `m ≤ L` | **6 / 16 / 64 / 4** | min structure distance / max Boltzmann prob. / min ensemble defect | **Yes** — pateda wrapper (`rna_design.py`) over the reference impl.; any pateda EDA | **Yes** — Eterna100 bundled at `rna_design/data/` (`load_eterna_instance`) | **ViennaRNA** (lazy, scripts-only) |

**Legend of the two structural families.** Problems 1–3 are *lattice-folding*
(relative-move encoding, cheap self-contained evaluation, self-avoidance
constraint). Problems 4–5 are *contact-graph MRF energy* (a fixed interaction
graph with singleton + pairwise energy tables — the **same evaluator**, differing
only in cardinality and tables). Problem 6 is *sequence→structure* through an
external folder (mixed-cardinality reduced encoding + a folding oracle).

---

## 2. Problem 1 — HP model in 2D

**Description.** The hydrophobic–polar (HP) model classifies each residue as
Hydrophobic (`H=0`) or Polar (`P=1`) and folds the chain on the 2D square
lattice to maximize the number of topological H–H contacts (equivalently,
minimize energy). References: `Protein_Folding_in_Simplified_Models_…pdf`
(Santana, Larrañaga, Lozano, *IEEE TEC* 12(4), 2008) and `CEDIProtein.pdf`;
usage notes in `HowToUseEDAProtein.pdf`.

**Representation.** *Relative-move* encoding: the walk direction of each residue
is coded relative to the previous bond as `0 = left`, `1 = forward`, `2 = right`
⇒ **cardinality 3**. The genotype length is `L` (the sequence length); the first
two residues are fixed (origin and its right neighbour), so the effective free
variables are positions `3…L`. Minimizing energy is equivalent to maximizing
H–H contacts subject to a **self-avoiding** constraint (overlaps are penalized).

**Implementation status — DONE.**
`src/pateda/functions/discrete_non_binary/problems/hp_protein.py`:
`create_fibonacci_hp_sequence`, `eval_chain`, `evaluate_hp_energy`,
`create_hp_objective_function`. Self-avoidance is handled by the repairing method
`src/pateda/repairing/hp_backtracking.py` (`repair_hp_self_avoiding`,
`HPBacktrackingRepair`). Examples: `examples/tree_eda_hp_protein.py`,
`examples/markov_chain_hp_protein.py`, `examples/regularized_markov_hp.py`.

**Instances — AVAILABLE IN C++, NOT YET AN INDEXED pateda REGISTRY.** The
classical benchmark sequences with their known optima are hard-coded in
`docs/protein_problems/protein_code/InitProteins.cpp` (function `ReadProtein(a,…)`,
selected by integer index `a`). They are the standard set used across the EDA
protein-folding literature:

| Index `a` | Length `L` | Optimum (max contacts) |
|---|---|---|
| 1 | 20 | 9 |
| 2 | 24 | 9 |
| 3 | 25 | 8 |
| 4 | 36 | 14 |
| 5 | 48 | 23 |
| 6 | 50 | 21 |
| 7 | 60 | 36 |
| 8 | 64 | 42 |
| 9 | 85 | 53 |
| 10 | 100 | 48 |
| 11 | 100 | 52 |
| 12–16 | 80, 58, 103, 124, 136 | unknown (`Max=1000` placeholder) |

Currently pateda only offers `create_fibonacci_hp_sequence(n)` (one Fibonacci
family), so experiments cannot yet sweep these instances by index.

**Action to complete the benchmark.** Port the `IntConf*` sequences + `Max` values
into a pateda registry, e.g. `hp_instances.py` with
`HP2D_INSTANCES[index] = (hp_sequence, optimum)` and
`load_hp2d_instance(index) -> (objective_fn, n_vars, cardinality, optimum)`.
Data source: `InitProteins.cpp` (extract verbatim). No external dependency.

---

## 3. Problem 2 — HP model in 3D

**Description.** Identical objective (maximize H–H contacts, self-avoiding) on the
3D **cubic** lattice instead of the 2D square lattice.

**Representation.** Relative-move encoding generalized to 3D: at each step there
are **5** relative moves `{forward, left, right, up, down}` (the sixth, backward,
is forbidden) ⇒ **cardinality 5**, `n_vars = L`. (An absolute encoding over the 6
lattice directions, cardinality 6, is the alternative.)

**Implementation status — NOT IMPLEMENTED.** `hp_protein.py`'s
`put_move_at_pos` builds only 2D coordinates. The 3D folding logic exists in the
legacy C++ (`protein_code/ProteinClass.cpp`).

**Feasibility — HIGH.** Extend the coordinate update to a 3D local frame (track a
direction + an "up" reference vector, or use quaternion/rotation of the local
basis), keep the same overlap/contact test in 3D, and reuse the same HP
sequences from Problem 1 (the *sequences* transfer; the *optima* differ and must
be recomputed/looked up). The self-avoiding repair generalizes directly.

**Instances.** Reuse the Problem-1 HP sequences; add a 3D optima table (from the
literature) when available.

---

## 4. Problem 3 — Functional HP model in 2D

**Description.** The *functional* HP model augments plain folding with a notion of
biological **function**: fitness rewards sequences that both fold stably and
realize a target functional configuration. Reference:
`FunctionalProteinNIPs4.pdf` (Mendiburu, Santana, Lozano — "Analyzing
probabilistic models generated by EDAs for simplified protein folding
problems"), which studies **15 575** instances of the 2D functional HP model.

**Representation.** Same relative-move encoding as Problem 1 (**cardinality 3**);
the bundled instance set uses **25-residue** sequences (`n_vars = 25`).

**Implementation status — NOT IMPLEMENTED.** The plain-HP energy in
`hp_protein.py` is not the functional-model fitness; the functional objective
(folding stability combined with the functional-configuration term, as defined in
the paper) must be implemented.

**Data — AVAILABLE.** `docs/protein_problems/protein_code/2dfmp.dat` has exactly
**15 575** lines (matching the paper). Each line is a 25-bit HP sequence followed
by four integer fields, e.g.

```
0100001010010111110100100    -19    1  -17    1
```

which encode the instance's precomputed energy / optimum information. The exact
field semantics should be read off from the C++ loader in `protein_code/`
(`FProteinClass.cpp` / `FMainProtein.cpp`) when porting.

**Feasibility — MEDIUM.** The encoding and lattice machinery are shared with
Problem 1; the work is (i) implementing the functional fitness from the paper and
(ii) parsing `2dfmp.dat` into an indexed instance loader
`load_functional_hp_instance(index) -> (objective_fn, 3-card vector of length 25, optimum)`.

---

## 5. Problem 4 — Side-chain placement (rotamer / SCP)

**Description.** Given a fixed protein backbone and amino-acid sequence, choose,
for each residue, one **rotamer** (a discrete side-chain conformation from a
rotamer library) so as to minimize the total energy. References:
`JourHeuristicsRotamer1.pdf`, `MAEBRotamer.pdf`, `StructRotamerLast.pdf`,
`RevisedNewJourHeuMEC3.pdf` (Santana, Larrañaga, Lozano).

**Representation.** From `rotamer_code/RotamerClass.h` (`class RotProtein`): an
integer vector of length `numberresidues`, where variable `i` selects among
`RotNumber[i]` rotamers ⇒ **mixed cardinality**, `r_i ≤ MAXNUMBERROT = 10`. The
energy is a **pairwise MRF**:

```
E(x) = Σ_i Ls[i][x_i]  +  Σ_{(i,j) ∈ ProteinContacts} Psi[i][j][x_i][x_j]
```

`Ls` = singleton (self) energies, `Psi` = pairwise energies over the residue
**contact graph** `ProteinContacts`; `CalculateEnergy(unsigned*)` evaluates it.
The C++ additionally implements **Dead-End Elimination (DEE)** preprocessing to
prune dominated rotamers before search — optional for pateda.

**Implementation status — NOT IMPLEMENTED in pateda.** Only the legacy C++
(`rotamer_code/RotamerClass.cpp`, `ProteinClass.cpp`) exists.

**Feasibility — HIGH (evaluation), pure NumPy, no external dependency.** The
objective is a discrete singleton-plus-pairwise sum over a fixed graph — trivially
vectorizable. A Python `RotamerSCPProblem` would hold `RotNumber` (→ cardinality
vector), `Ls`, `Psi`, `ProteinContacts`, and expose `energy(x)` +
`create_scp_objective_function`. DEE can be added later as an optional reducer.

**Data — REQUIRED, NOT CURRENTLY PRESENT.** An instance needs: `numberresidues`,
per-residue rotamer counts `RotNumber`, singleton table `Ls`, pairwise tables
`Psi`, and the contact graph. **Caveat:** the files in `rotamer_code/`
(`ConfBasicoIndian1`, `PruebaAlexSols1`) are **SNP/haplotype data** for an
unrelated MultiSNP project that reused the folder — they are *not* rotamer
instances. The rotamer energy-table instances must therefore be **generated or
located**, by one of:
1. exporting them from the C++ `RotProtein(FILE*)` reader (recover its file
   format and re-emit the `Ls`/`Psi`/contacts as plain arrays), or
2. regenerating from a rotamer library + PDB backbone (e.g. SCWRL / Dunbrack
   rotamers) into a simple text format `n; RotNumber[]; Ls; contacts+Psi`.

This is the main data gap of the benchmark; the *evaluator* is easy, the
*instances* need provisioning.

---

## 6. Problem 5 — Protein design (contact-potential minimization)

**Description.** The **inverse** of folding: given a fixed target structure
(hence a fixed residue contact graph), find the **amino-acid sequence** that
minimizes a contact potential. Reference: *"The Role of a Priori Information in
the Minimization of Contact Potentials by Means of Estimation of Distribution
Algorithms"* (Santana, Larrañaga, Lozano) — three EDAs minimize contact
potentials, and injecting the **contact graph** as a-priori structure into the
probabilistic model improves search (a natural fit for pateda's
`interaction_matrix` / MN-FDA_r restricted learning).

**Representation.** Integer vector of length `n` residues, **cardinality 20**
(the amino-acid alphabet). Objective (minimize):

```
E(x) = Σ_{(i,j) ∈ ContactGraph} MJ[x_i][x_j]
```

optionally with singleton terms — i.e. **exactly the contact-graph MRF of
Problem 4** with cardinality 20 and a 20×20 contact-potential matrix (e.g.
Miyazawa–Jernigan) in place of the rotamer tables.

**Relation to side-chain placement.** SCP and protein design are the two faces of
the same discrete MRF energy over a contact graph:

| | Side-chain placement (#4) | Protein design (#5) |
|---|---|---|
| Fixed | backbone **and** sequence | backbone (structure) only |
| Optimized | rotamer per residue | amino acid per residue |
| Cardinality | `RotNumber[i] ≤ 10` (mixed) | `20` (uniform) |
| Pairwise table | rotamer-library energies `Psi` | contact potential (MJ) |
| Evaluator | **shared:** `Σ singleton + Σ pairwise over contacts` | **shared** |

⇒ Implement **one** generic `ContactGraphMRFProblem` (contact graph + singleton
table + pairwise table + per-variable cardinality) and instantiate it for both #4
and #5. The a-priori contact graph doubles as the `interaction_matrix` for
pateda's structure-restricted learners (Tree-EDA_r, MN-FDA_r).

**Implementation status — NOT IMPLEMENTED.** Feasibility **HIGH** (same evaluator
as #4). **Data:** a contact graph derived from a protein structure + a 20×20
contact-potential matrix (both small, easily bundled).

---

## 7. Problem 6 — RNA structure design

**Description.** Given a target secondary structure (dot-bracket), find an RNA
sequence over `{A,C,G,U}` whose folding matches it. Reference: *"Multi-valued
estimation of distribution algorithms for RNA design"*. Implementation:
`docs/protein_problems/rna_design/`.

**Representation.** A **reduced, mixed-cardinality** encoding
(`rna_design/src/rna_representation.py`, `build_reduced_representation`): each
target **base pair** → one variable with **6** feasible values `{CG,GC,AU,UA,GU,UG}`;
each **1×1 mismatch** adjacent to a pair → one variable over **16** values;
each **1×n asymmetric internal-loop trimismatch** → one variable over **64**
values; every remaining **unpaired** position → a variable with **4** values.
`decode_reduced` / `encode_reduced` convert to/from a full RNA string. (The
trivial full encoding is cardinality 4 per position, `n_vars = L`.)

**Objective.** `rna_design/src/rna_fitness.py` via **ViennaRNA**:
`structure_distance` (Hamming MFE↔target, minimize), `boltzmann_probability`
(maximize), `ensemble_defect` (minimize).

**Implementation status — IMPLEMENTED INDEPENDENTLY.** The folder ships its own
EDA loop (`eda_rna_representation.py`, `umda.py`, `tree_eda.py`, `mn_fda.py`,
`mk_eda.py`). Several variants already import pateda *components*
(`pateda.core.models.FactorizedModel`, `pateda.learning.tree_r.LearnTreeModelR`,
`pateda.learning.mnfda.LearnMNFDA`, `pateda.sampling.fda.SampleFDA`), but they are
driven by a bespoke loop rather than pateda's `EDA`/`EDAComponents` pipeline, so
**not every pateda EDA can be run on this problem yet**.

**Dependency.** ViennaRNA (`import RNA`) — must be **optional / scripts-only**,
exactly like `qiskit` for the quantum problems: the objective wrapper imports it
lazily so pateda core has no hard dependency.

**Instances.** Targets come from the **Eterna100** benchmark
(`load_benchmark` in `rna_fitness.py` reads it), but the file is referenced by a
relative path (`…/RNA-Undesign-main/data/eterna100.txt`) and is **not bundled**;
it must be added under `data/bioinformatics/rna/`.

**Integration path (the key question).** To make RNA design testable by *any*
pateda EDA, expose it through the standard interface rather than a private loop:
1. `cardinality = [g.cardinality for g in build_reduced_representation(target)]`
   and `n_vars = len(representation)` — a mixed-cardinality vector pateda already
   supports natively;
2. a population-aware `fitness_func(pop)` that, per row, `decode_reduced`s the
   integer vector to an RNA string and scores it with the chosen ViennaRNA
   metric (negated for the minimized ones);
3. an instance loader `load_rna_instance(index) -> (fitness_func, cardinality, target)`
   over the Eterna100 list.

Then `UMDA`, `TreeEDA`, `EBNA`, `MNFDA`, … all run on RNA design unchanged, and
the existing bespoke RNA EDAs become one *baseline* among many rather than the
only option.

---

## 8. Proposed benchmark organization

**Module layout** (under `src/pateda/functions/discrete_non_binary/problems/`,
grouped as a `bioinformatics/` subpackage or by file):

| File | Contents | Reuses |
|---|---|---|
| `hp_instances.py` | HP sequence registry + `load_hp2d_instance(index)` | `hp_protein.py` |
| `hp3d.py` | 3D relative-move decoder + energy + loader | HP sequences |
| `functional_hp.py` | functional fitness + `2dfmp.dat` loader | `hp_protein.py` encoding |
| `contact_mrf.py` | generic `ContactGraphMRFProblem` (singleton+pairwise over a contact graph) | — |
| ↳ used by SCP (#4, mixed card) and protein design (#5, card 20) | | |
| `rna_design.py` | pateda-interface wrapper over `rna_design/src` (lazy ViennaRNA) | `rna_representation`, `rna_fitness` |

**Data layout** (`data/bioinformatics/`): `hp/` (sequences + optima from
`InitProteins.cpp`), `functional_hp/2dfmp.dat`, `contact_potentials/MJ.txt` +
sample contact graphs, `rotamer/` (**to be provisioned**), `rna/eterna100.txt`
(**to be added**).

**Uniform instance interface** (mirroring `load_ising_benchmark_instance`):
`load_bio_instance(problem_name, index) -> (objective_fn, n_vars, cardinality, optimal_fitness)`
so a single launcher can sweep every instance of every problem by index, and the
SLURM `launch_*`/`slurm_*` pair encodes `(problem, index, algorithm, seed)`.

## 9. Implementation & data availability recap

| Problem | Objective impl. | Instances/data | External dep. | Status |
|---|---|---|---|---|
| HP 2D | ✅ done (`hp_benchmark.py`) | ✅ registry `HP_INSTANCES` (16) + optima | none | **Done** |
| HP 3D | ✅ done (`eval_chain_3d`) | ✅ reuses #1 sequences | none | **Done** |
| Functional HP 2D | ✅ done (functional energy) | ✅ all 15 575 of `2dfmp.dat` | none | **Done** |
| Side-chain placement | ❌ (C++ exists) | ❌ **rotamer tables missing** | none | **Frozen** |
| Protein design | ❌ | need contact graph + MJ matrix | none | **Frozen** |
| RNA design | ✅ done (`rna_design.py` wrapper) | ✅ Eterna100 bundled | **ViennaRNA** (lazy) | **Done** |

**Delivered.** The four active problems (1, 2, 3, 6) are implemented and tested
(`tests/test_bioinformatics_benchmark.py`, 11 cases incl. an end-to-end UMDA that
finds a perfect Simple-Hairpin RNA design). All expose the standard pateda
interface (`n_variables` / `cardinalities` / population `fitness`) and an indexed
`load_*_instance`, so any pateda EDA can sweep instances by index. The 2D/3D HP
self-avoiding repair is available via `HPBacktrackingRepair` (auto-detects the
lattice from the variable cardinality: 5 → 3D, else 2D).

**Frozen (by decision).** Problems 4 (side-chain placement) and 5 (protein
design) are not implemented. When resumed, the recommended route is a single
`ContactGraphMRFProblem` evaluator (contact graph + singleton + pairwise tables)
serving both — with the a-priori contact graph doubling as the pateda
`interaction_matrix` — plus provisioning of rotamer energy-table instances (the
one genuine data gap).
