# Gene Invariance in PATEDA: Design Rationale & Documentation

## 1. Overview and Theoretical Background

In Estimation of Distribution Algorithms (EDAs) and Evolutionary Algorithms (EAs), selection pressure combined with finite population sizes leads to rapid genetic drift and premature loss of allele diversity.

**Gene Invariance** is an algorithmic principle introduced by Culberson (1992) and recently extended to Optimal Mixing EDAs (GI-GOMEA) by Bouter, Thierens, and Bosman (2025). Under gene invariance:
- The total genetic material (exact multiset / count of each allele per variable column) across the population matrix $P \in \mathbb{Z}^{N \times \ell}$ is preserved *exactly* over time:
$$\text{count}(P^t_{*, i} == a) = \text{count}(P^0_{*, i} == a) \quad \forall a \in \{0, \dots, K_i - 1\}, \forall t \ge 0$$
- No allele is ever discarded or lost from any variable column during seeding or generation-to-generation variation.
- This maintains maximum search scope for building-block recombination while allowing the algorithm to search for optimal feature arrangements.

### Key Literature References
1. **Culberson, Joseph C. (1992)**. *"Genetic Invariance: A New Paradigm for Genetic Algorithm Design."* Technical Report TR 92-02, Department of Computing Science, University of Alberta.
2. **Bouter, Anton, Dirk Thierens, and Peter A. N. Bosman (2025)**. *"The Pitfalls and Potentials of Adding Gene-invariance to Optimal Mixing."* In Proceedings of GECCO '25 Companion, pp. 1918-1926. ACM.

---

## 2. Part (a): Gene-Invariant Seeding (`GeneInvariantInit` / `PCInit`)

### Mechanism & Algorithm
Traditional random initialization samples each allele from a Bernoulli or Categorical distribution independently. For a finite population $N$, column allele counts fluctuate stochastically around the expectation $N \cdot p_{i, a}$.

`GeneInvariantInit` implements **Probabilistically Complete (PC) Sampling** (Bouter et al., 2025) and generalizes it to multi-valued discrete variables:
1. Given population size $N$, variable $i$ with cardinality $K_i$, and target probability vector $p_{i, a}$ (or uniform $1/K_i$):
2. Compute **exact integer counts** $c_{i, a}$ for each allele $a \in \{0, \dots, K_i - 1\}$ such that:
$$\sum_{a=0}^{K_i-1} c_{i, a} = N$$
   using the **Largest Remainder Method (Hare-Niemeyer Quota Allocation)**:
   - $exact\_share_{i, a} = N \cdot p_{i, a}$
   - $integer\_count_{i, a} = \lfloor exact\_share_{i, a} \rfloor$
   - $remainder_{i, a} = exact\_share_{i, a} - integer\_count_{i, a}$
   - Distribute remaining unassigned slots $N - \sum integer\_count$ to alleles with the largest remainders.
3. Construct a column array containing exactly $c_{i, a}$ copies of each allele $a$ and shuffle it independently using `rng.shuffle()`.

### Code Location
- `src/pateda/seeding/gene_invariant_init.py`
- Exports: `GeneInvariantInit`, `PCInit`, `ProbabilisticallyCompleteInit`, `compute_exact_allele_counts`.

---

## 3. Part (b): Gene-Invariant Sampling (`SampleGeneInvariant`)

### Mechanism: Rank-Preserving Column Permutation / Frequency Repair
Standard EDA probabilistic model sampling (e.g. `SampleFDA`, `SampleUMDA`, `SampleTreeEDA`, `SampleBayesianNetwork`) generates new offspring independently from the learned probability distribution $P_{model}(X)$, which stochastically alters allele frequencies generation-to-generation.

To enforce gene invariance generation-to-generation, `SampleGeneInvariant` acts as a sampling wrapper:
1. **Raw Sampling**: Calls an underlying base sampler (e.g. `SampleFDA`) to generate a raw candidate population $S_{raw} \in \mathbb{Z}^{N \times \ell}$ from the learned model.
2. **Target Count Determination**: Retrieves the exact target allele counts $c_{i, a}$ per column (from the initial population $P^0$ or explicitly provided target counts).
3. **Rank-Preserving Permutation**: For each column $i \in \{0, \dots, \ell - 1\}$:
   - Extracts raw sampled values $s_{raw} = S_{raw}[:, i]$.
   - Ranks rows according to $s_{raw}$ (adding small uniform noise $U(0, 10^{-6})$ to break ties without bias).
   - Re-assigns the sorted target reference allele array $(c_{i, 0}, c_{i, 1}, \dots)$ to column $i$ of the final population $S_{final}[:, i]$ according to rank order.

### Why Rank-Preserving Permutation?
- **Exact Frequency Conservation**: Every column $i$ in generation $t+1$ has the EXACT same allele multiset / counts as $P^0$.
- **Model Preference Alignment**: If the model samples a high proportion of preferred alleles (e.g. 1s), rows with high raw values in column $i$ are assigned the preferred alleles from the gene-invariant pool.
- **Universal EDA Compatibility**: Wraps any existing or custom EDA sampler (`SampleFDA`, `SampleUMDA`, `SampleTreeEDA`, `SampleBayesianNetwork`, etc.).

### Code Location
- `src/pateda/sampling/gene_invariant_sampling.py`
- Exports: `SampleGeneInvariant`, `GeneInvariantSampling`.

---

## 4. Usage Example

```python
import numpy as np
from pateda import EDA, EDAComponents
from pateda.seeding import GeneInvariantInit
from pateda.learning import LearnUMDA
from pateda.sampling import SampleFDA, SampleGeneInvariant
from pateda.selection import TruncationSelection
from pateda.replacement import ElitistReplacement
from pateda.stop_conditions import MaxGenerations
from pateda.functions import create_trap_objective_function

# Setup EDA with Gene Invariance
n_vars = 20
pop_size = 100

components = EDAComponents(
    seeding=GeneInvariantInit(), # Exact 50/50 counts for binary
    learning=LearnUMDA(),
    sampling=SampleGeneInvariant(base_sampler=SampleFDA(n_samples=pop_size)),
    selection=TruncationSelection(ratio=0.3),
    replacement=ElitistReplacement(),
    stop_condition=MaxGenerations(max_gen=20),
)

eda = EDA(
    pop_size=pop_size,
    n_vars=n_vars,
    fitness_func=create_trap_objective_function(n_trap=5),
    cardinality=np.full(n_vars, 2),
    components=components,
    random_seed=42,
)

stats, final_pop = eda.run(verbose=False)
```
