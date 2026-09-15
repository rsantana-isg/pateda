# GOMEA (`external_code/GOMEA-dev`) — variants, interfaces, and relevance to pateda

Analysis of `external_code/GOMEA-dev`, the **`gomea` Python/C++ library v1.0**
(Bouter & Bosman, GECCO 2023), together with the three papers in `docs/GOMEA/`:

- *A Joint Python/C++ Library for Efficient yet Accessible Black-Box and Gray-Box Optimization with GOMEA* — the library itself.
- *Parameterless Gene-pool Optimal Mixing EAs* (Dushatskiy et al., 2021) — the **IMS** parameterless scheme.
- *The Pitfalls and Potentials of Adding Gene-invariance to Optimal Mixing* (Bouter, Thierens, Bosman, GECCO 2025) — **GI-GOMEA** and the benchmark this comparison targets.

Scope note: the repo contains **only discrete and real-valued single-objective** GOMEA. There is **no permutation GOMEA, no genetic-programming GOMEA, and no multi-objective** code here — so "discard permutations and GP" is automatically satisfied. This document covers the **discrete** domain (real-valued is out of scope for the pateda-EDA comparison).

---

## 1. What the "variants" actually are

There is a single flexible discrete algorithm class, **`gomea.DiscreteGOMEA`**, wrapping the C++ `gomeaIMS`. Concrete "variants" are produced by combining orthogonal options rather than by separate classes:

| Axis | Options | Effect |
|---|---|---|
| **Linkage model** | Univariate · BlockMarginalProduct · Full · (Static)LinkageTree · Conditional · Custom | the FOS that GOM mixes over (Section 3) |
| **Gene invariance** | `gene_invariant=False/True` | `True` ⇒ **GI-GOMEA** (Pitfalls paper): gene frequencies preserved, PC initialization, mate via binary tournament |
| **Fitness mode** | BBO vs GBO | black-box (whole-solution eval) vs gray-box (subfunctions ⇒ partial evaluations + automatic VIG) |
| **Population sizing** | IMS on (default) vs single fixed population (`max_number_of_populations=1`) | parameterless interleaved multistart vs a user-set population size |

So "the GOMEA variants" = {GOMEA, GI-GOMEA} × {linkage model} × {BBO, GBO} × {IMS, fixed-pop}. The classic named variant in the papers is **GOMEA with a Linkage Tree** (LT-GOMEA); the newest is **GI-GOMEA**.

---

## 2. Binary and non-binary support

**Both.** All discrete fitness base classes take `alphabet_size : int = 2`:
`BBOFitnessFunctionDiscrete(number_of_variables, value_to_reach, alphabet_size)`
(likewise GBO and the built-in problems). `alphabet_size == 2` is binary; `> 2`
gives categorical/multi-valued variables (single fixed alphabet for all
variables — **not** mixed-cardinality). Genotype is stored as `char`.

---

## 3. Linkage-learning methods

The FOS (Family Of Subsets) is chosen via `gomea.linkage.*` (Python) → `linkage_config_t` (C++):

| Python class | C++ ctor | What it is | Learned or a-priori |
|---|---|---|---|
| `Univariate()` | `UNI` | each variable independent | fixed |
| `BlockMarginalProduct(block_size)` | `MPM(b)` | fixed non-overlapping blocks | a-priori (block size) |
| `Full()` | `MPM(0)` | all variables in one set | fixed |
| `LinkageTree(similarity="MI", filtered, max_set_size)` | `LT(...,is_static=False)` | **linkage tree relearned each generation** by hierarchical (UPGMA) merging on a DSM | **learned** |
| `StaticLinkageTree(similarity="VIG", ...)` | `LT(...,is_static=True)` | linkage tree built **once** from an a-priori DSM | a-priori |
| `Custom(fos=[[...],...])` | `CUSTOM` | user-supplied FOS (list of linkage sets) | a-priori |
| `Custom(file="fos.txt")` | `FILE` | FOS read from a file | a-priori |
| *Conditional* (`max_clique_size`) | `COND` | conditional/marginal linkage (Bayesian-flavoured cliques); present in C++, **commented out** in the Python `.pyx` | learned |

**Similarity measures** for the linkage tree (`similarity_measure` string): `MI`
(mutual information, the default, estimated from the **best 50%** of the
population), `NMI` (normalized MI), `VIG`/`WVIG` (variable interaction graph —
structural/a-priori), `TIGHT` (distance-based `ℓ-|i-j|`), `RANDOM`. Flags:
`filtered` (drop redundant nested subsets), `maximum_set_size` (cap linkage-set
size — the `lt50`/`lt100` configs in `benchmarks/`).

---

## 4. A-priori information (matrix of interactions)

**Yes — four distinct mechanisms**, all directly comparable to pateda's a-priori interaction matrix / fixed factorization:

1. **`Custom(fos=[[...],...])`** — pass the interaction structure explicitly as linkage sets.
2. **`Custom(file=...)`** — same, from a file.
3. **Gray-box decomposition** — a `GBOFitnessFunctionDiscrete` defines `inputs_to_subfunction()`; GOMEA derives the **VIG** from it and (with `StaticLinkageTree(similarity="VIG")`) builds linkage from that graph.
4. **`similarity_measure(var_a, var_b)` override** on the fitness function — returns a **pairwise dependency value**, i.e. a user-supplied **DSM (interaction matrix)** from which the linkage tree is built. This is the closest analogue to pateda's interaction-matrix injection.

The Pitfalls paper formalises three DSM contents: **MI** (learned), **dDSM**
(distance-based a-priori), **wvigDSM** (weighted VIG a-priori).

---

## 5. Local optimizers

GOMEA has **no separate/pluggable local search** (no hill climber to configure).
Local search is **intrinsic to the variation operator**:

- **GOM (Gene-pool Optimal Mixing)** — for each linkage set of a solution, copy the corresponding genes from a **random donor** in the population and accept the change **iff fitness does not worsen** (greedy, per-subset). This *is* a linkage-aware local search fused with recombination (`Population::GOM`).
- **Forced Improvement (FI)** — `useForcedImprovements=1` (default on): if a full GOM pass produced no improvement (or the solution equals the elitist), a second pass mixes with the **elitist (best-so-far)** solution to force progress and escape stagnation (`Population::makeOffspring`, phase 2). This is GOMEA's intensification/restart-avoidance step.
- **GI-GOM** (`Population::GeneInvariantGOM`) — the gene-invariant variant: parent and mate exchange genes on a linkage set so that no gene value is ever lost from the population.

So when reproducing GOMEA in a comparison, the "local optimizer" is not a knob —
it is GOM + FI. (Contrast with P3, where FIHC is an explicit, separate hill
climber.)

---

## 6. Selection

GOMEA uses **no traditional parent selection** (no roulette/tournament mating pool):

- **Selection pressure** comes entirely from the GOM **acceptance rule** (keep a change only if it does not reduce fitness).
- **Linkage learning** (MI/NMI) is estimated from a **truncation of the best 50%** of the population — the only "selection"-like step.
- **GI-GOMEA** adds a **binary tournament** (`BestOf2RandomIndividuals`) *only* to choose a mate for gene-invariant mixing; without it, GI would have no selection pressure at all.

---

## 7. Other information relevant to pateda

- **Partial evaluations (GBO):** only the subfunctions whose inputs intersect a changed linkage set are re-evaluated → large speedups, and evaluation counts become *fractional* (a GOM step costs a fraction of a full evaluation). This changes how "number of evaluations" compares to pateda's whole-solution EDAs — a comparison must decide whether to count full evaluations (BBO) or partial (GBO). For a fair EDA comparison, **use the BBO mode**.
- **Termination:** `value_to_reach` (VTR — the known optimum), `max_number_of_evaluations`, `max_number_of_generations`, `max_number_of_seconds`.
- **IMS parameters:** `base_population_size=2`, `IMS_subgeneration_factor=4`, `max_number_of_populations=25`.
- **Output:** `result` object with `['evaluations']`, `['best_obj_val']` progression, elitist archive; `printAllStatistics()`.
- **Objective sense:** discrete GOMEA **maximizes** (traps return higher-is-better; VTR is an upper target) — matches pateda's maximize convention.
- **Build/deps:** C++17 + Cython + meson + numpy; **Eigen bundled** in `gomea/lib/Eigen`. Installable via `pip install gomea` or `make install` from this folder.

---

## 8. Linking discrete GOMEA to the pateda benchmark (deliverable "Python interface")

Because `gomea` **already exposes a Python API**, linking is far simpler than the
P3 (C++/subprocess) case: a pateda objective is wrapped as a GOMEA **BBO fitness
function** in-process.

**Recommended adapter** (in `scripts/` or `rl_eda/`, **not** in `src/pateda`, to keep the library dependency-free):

```python
import gomea, numpy as np

class PatedaBBO(gomea.fitness.BBOFitnessFunctionDiscrete):
    # pateda_fn: callable(1-D int vector) -> float (maximize)
    def __new__(cls, n, pateda_fn, value_to_reach, alphabet_size=2):
        cls._fn = staticmethod(pateda_fn)
        return super().__new__(cls, n, value_to_reach=value_to_reach,
                               alphabet_size=alphabet_size)
    def objective_function(self, objective_index, variables):
        return float(self._fn(np.asarray(variables, dtype=int)))

def run_gomea(pateda_fn, n, optimum, *, linkage=None, pop=None,
              max_evals=10**7, seed=0, alphabet_size=2):
    lm = linkage or gomea.linkage.LinkageTree(similarity_measure="MI")
    f  = PatedaBBO(n, pateda_fn, value_to_reach=optimum, alphabet_size=alphabet_size)
    kw = dict(fitness=f, linkage_model=lm, max_number_of_evaluations=max_evals,
              random_seed=seed)
    if pop is not None:                        # fixed-pop (disable IMS)
        kw.update(base_population_size=pop, max_number_of_populations=1)
    return gomea.DiscreteGOMEA(**kw).run()     # -> evaluations / best_obj_val
```

Notes:
- `value_to_reach` must be the **known optimum** (available for the paper's problems and for pateda's trap/HIFF/OneMax; for Ising/MaxCut/SAT use the best-known value / `.bkv`).
- **Non-binary** problems: set `alphabet_size`.
- **A-priori structure**: pass `gomea.linkage.Custom(fos=[...])` or override `similarity_measure`.
- Per-evaluation Python callback crosses into C++ — slower than the built-in C++ problems but exactly the intended usage (the library's own `benchmarks/` use Python fitness functions).
- To compare *against* the built-in GOMEA problems that overlap pateda (trap, HIFF, OneMax, MaxCut, NK), you can instead instantiate `gomea.fitness.*` directly.

---

## 9. Population sizing (deliverable "population sizing method")

Two distinct things exist:

**(a) IMS — runtime parameterless sizing** (`gomeaIMS.cpp`, Dushatskiy 2021): a
sequence of populations of size `2, 4, 8, …` (base 2, doubling) run
*interleaved*; a smaller population is terminated when a larger one reaches a
better **average** fitness, or when it has converged (all solutions equal). This
removes the population-size parameter at runtime. It is internal to GOMEA — not a
separate script.

**(b) Bisection population sizing — the experimental protocol** used in the
Pitfalls paper (Section 4.4.1), which is what the request refers to:

1. **Coarse estimate `n^est`**: run the EA for each `n ∈ {2, 4, 8, …, 8196}` (powers of two); pick the **smallest** `n` that reaches the optimum in **≥ 49 of 50 runs** within a **10⁷-evaluation** budget. If none qualifies, the setting is "unsuccessful".
2. **Bisection** in `[0.5·n^est, 2·n^est]` to refine.
3. **Repeat steps 1–2 five times**, average the results → `n^opt`.
4. Run a **final 50 runs** at `n^opt`.
5. Report the **corrected number of function evaluations** = mean FEV of *successful* runs ÷ success rate, plus median & interdecile ranges.

**Assessment — should this be a pateda script? Yes, and it is worth doing.** It
is algorithm-agnostic pure orchestration (no new dependency): it wraps any
pateda EDA's `run(pop_size=…)` with a fixed population size and a
value-to-reach/optimum check, and applies the exponential-scan + bisection above.
It is the **same family** as the P3 bisection noted in
`docs/P3_pateda_integration_feasibility.md`; a single shared implementation could
serve pateda EDAs, GOMEA, and the P3 solvers. Proposed:
`scripts/population_sizing.py` exposing
`find_optimal_population_size(alg_factory, problem, optimum, n_runs=50,
required_success=49, eval_budget=10**7, sizes=(32,64,…,8192)) -> (n_opt,
corrected_fev, success_rate)`. (This directly supports deliverable "Ultimately".)

---

## 10. Ising / MAX-SAT / Max-Cut instances (deliverable "recover instances")

**Inside the GOMEA repo there are NO bundled instance files of any kind** (no
`.txt`, `.bkv`, `.cnf`, no Ising/MaxCut data). Concretely:

| Problem | In GOMEA? | Instances in GOMEA? | Where instances actually are |
|---|---|---|---|
| **Max-Cut** | **Yes** (`maxCut_t`, BBO+GBO) | **No** — needs external `input_file` (`N E` then `v1 v2 w`, 1-indexed) + `.bkv` (VTR) | pateda has Biq-Mac instances at `src/pateda/functions/graph_instances/max_cut/` (g05_60.*, g05_100.*) + `problems/max_cut.py` |
| **NK landscapes (S=1)** | Yes (`NKlandscapes_t`) | generated from `(n, K, seed)`; **no VTR** (optimum not computed) | procedural |
| **Ising Spin Glass** | **No** (not implemented in GOMEA) | — | `external_code/P3_Code/` (5 000 bundled instances) and pateda `functions/Ising_Instances/` (26) |
| **MAX-SAT** | **No** (not implemented) | — | pateda `functions/SAT_instances/` (40 `uf100-*.cnf`); P3 code generates from seed |

Consequence for the benchmark: **only Max-Cut is native to GOMEA** (as a solver),
and even then instances must be supplied. Ising and MAX-SAT would have to be added
to GOMEA as custom BBO fitness functions (trivial via Section 8) using pateda's /
P3's existing instances. The Pitfalls paper's own binary problems are **MaxCut-Full**
(Beta(100,1) weights) and **MaxCut-Geo** (geometric, 1000×1000 grid, Euclidean
weights), plus **NK-S1** and the trap/HIFF families — none of whose instances are
shipped (generators are described in the paper).

---

## 11. Summary table

| Question | Answer |
|---|---|
| Discrete variants | GOMEA / GI-GOMEA × linkage model × {BBO,GBO} × {IMS, fixed-pop}; one class `DiscreteGOMEA` |
| Binary & non-binary | Yes (`alphabet_size`; single alphabet, not mixed-cardinality) |
| Linkage learning | Univariate, MPM/block, Full, Linkage Tree (MI/NMI/VIG/TIGHT/RANDOM, static or dynamic), Conditional (C++), Custom |
| A-priori interaction matrix | Yes — Custom FOS, VIG from GBO decomposition, or `similarity_measure` DSM override |
| Local optimizer | None pluggable; intrinsic GOM + Forced Improvement |
| Selection | None classic; acceptance-rule pressure + best-50% for MI; GI adds binary tournament for mate |
| Permutations / GP | Not present in this repo |
| Python interface | Native (`pip install gomea`); wrap pateda objective as `BBOFitnessFunctionDiscrete` |
| Population sizing | IMS (runtime) + bisection protocol (experiments) — worth adding as a pateda script |
| Ising/MAXSAT/MaxCut instances | None bundled; MaxCut solver present (needs external files); Ising/MAXSAT absent — reuse pateda/P3 instances |
