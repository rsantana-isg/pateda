# Quantum-gate braid benchmark — instance families and generator sets

The benchmark
(`pateda.functions.discrete_non_binary.problems.braid_benchmark`) approximates a
target gate `T` by an ordered product of `n` elementary braid matrices. A
solution is an **integer vector of length `n` with cardinality `2k`** (`k` base
generators + their `k` inverses). It follows the Ising / MAX-SAT testing
convention (`make_braid_benchmark`, `load_braid_benchmark_instance`,
`create_braid_benchmark_objective_function`, known optima).

## Default objective — prefix-minimum error

Fitness is `1 / (1 + min_i ε_i)`, the **best truncation** of the sequence: `ε_i`
is the error of the product of the first `i` matrices, and the score keeps the
smallest error over all prefixes `i ∈ {1,…,n}`. The a-posteriori function
`best_prefix_length(x, …)` returns the smallest `i` attaining it, i.e. the
sub-braid actually used. This is **different from the `lam>0` length trade-off**
(which scores the *full* product and merely rewards a short effective length):
over 300 random braids the two objectives are essentially uncorrelated
(Spearman ≈ 0.03–0.05) and pick different optima. Use
`create_braid_benchmark_objective_function(..., objective="full", lam=...)` for
the length-penalised variant.

## Implemented target families (mutually non-overlapping)

| Family | Instances | Notes |
|---|---|---|
| `icosahedral` | 60 elements (index 0 = identity) | the Pauli gates are **inside** it: `X=ICO_30`, `Y=ICO_35`, `Z=ICO_25` (`ICOSAHEDRAL_GATE_INDICES`), so they are not duplicated elsewhere |
| `gate` | `H, S, T, SX` | standard single-qubit gates that are **not** icosahedral elements (verified min-distance ≥ 0.49) |
| `cubic` | 24 elements | octahedral (cubic) rotation group — the other large finite SU(2) subgroup used for hashing (Burrello et al. §3.3–4.3); verified closed group |
| `random` | Haar-random SU(2) | the arbitrary-gate mode of the reference `main.cc`; `index` seeds the draw |
| `twoqubit` | `CNOT, CZ, SWAP, iSWAP` | 4×4 entangling targets (SU(4)) |

## Implemented generator sets (basis `_g<name>` suffix)

| Generator set | `2k` | dim | Source |
|---|---|---|---|
| `fibonacci` | 4 | 2 | Fibonacci-anyon braidings `σ₁,σ₂` (Burrello et al. 2011) |
| `weave` | 4 | 2 | Fibonacci *weaves* `σ₁²,σ₂²` (Bonesteel et al., PRL 95, 140503, 2005) |
| `ising` | 4 | 2 | Ising-anyon braids — H/S (Clifford) but **not** T (Nayak et al., RMP 80, 1083, 2008) |
| `meta_v3_113`, `meta_v3_131`, `meta_v1_133` | 4 | 2 | metaplectic-anyon EBMs (Long, Zhong & Meng, PRA 112, 022421, 2025, Sec. II) |
| `su4_fibonacci` | 10 | 4 | two-qubit set: single-qubit Fibonacci braids on each qubit + CZ entangler |

All generator matrices are verified unitary. A basis is chosen per instance,
e.g. `GATE_T_n30_gmeta_v3_131` (metaplectic) or `ICO_12_n24_gweave` (weaves).

## Remaining / future extensions

- **Exact anyonic two-qubit braids.** `su4_fibonacci` is an *effective* universal
  two-qubit set (dense single-qubit braids + CZ), not the exact six-anyon
  Fibonacci braid group; faithful two-qubit braids weave one qubit's anyons
  through another (Bonesteel et al. 2005; Hormozi et al., PRB 75, 165310, 2007).
- **Metaplectic two-qubit EBMs** `σ_i^{(6)}` for `V₃^{113}/V₃^{131}/V₁^{133}`
  (Long et al. 2025, Sec. III) require the model's `F`/`R` symbols (their
  Appendix B); only the one-qubit metaplectic EBMs are implemented here.
- **Binary octahedral group (order 48)** — the full SU(2) lift of the cubic
  group, if one does not quotient the global sign.

## Usage

```python
from pateda import UMDA
from pateda.functions.discrete_non_binary.problems import (
    load_braid_benchmark_instance, create_braid_benchmark_objective_function,
    parse_braid_instance_name)

name = "GATE_T_n30_gmeta_v3_131"           # T gate, metaplectic V3^131 basis
family, index, n, gs = parse_braid_instance_name(name)
problem, optimum = load_braid_benchmark_instance(name)     # like load_ising_*
obj = create_braid_benchmark_objective_function(index, n, family=family,
                                                generator_set=gs)  # prefix-min
stats, _ = UMDA(n_vars=n, cardinality=problem.cardinality,
                fitness_func=obj, pop_size=200, n_gen=40, random_seed=1).run()
i = problem.best_prefix_length(stats.best_individual, phase_invariant=True)
# x[:i] is the sub-braid realising the reported error = 1/best_fitness - 1
```

See `examples/10_benchmark_problems/quantum_braid/eda_braid_benchmark.py` (EDA runs, single instance or
`ALL_ICO/ALL_GATE/ALL_CUBIC/ALL_RAND/ALL_TQ` sweeps) and
`examples/10_benchmark_problems/quantum_braid/braid_icosahedral_benchmark.py` (random-search difficulty baseline).
