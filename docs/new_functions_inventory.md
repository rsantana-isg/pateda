# Benchmark Objective Functions Inventory

This document maps all benchmark objective functions defined across the papers in `docs/papers_for_PROBLEMS/functions/` to their presence in `pateda`.

## Paper Analysis & Function Mapping

| Paper Title | Author(s) & Year | Functions Defined | Status in PATEDA | Location / Action |
| :--- | :--- | :--- | :--- | :--- |
| **Univariate marginal distribution algorithm dynamics for a class of parametric functions with unitation constraints** | Li-Vang Lozada-Chang, Roberto Santana (2011) | **HardJump$(n, m, \delta)$** | **To Add** | `src/pateda/functions/discrete_binary/toy_functions/hard_jump.py` |
| **A Test Problem with Difficulty in Decomposing into Sub-problems for Model-based Genetic Algorithms** | Kei Ohnishi, Shota Ikeda, Tian-Li Yu (2020) | **Overlapped Chains Problem (OCP)** | **To Add** | `src/pateda/functions/discrete_binary/problems/overlapped_chains.py` |
| **Benchmark Generator for TD Mk Landscapes** | Tobias van Driessel, Dirk Thierens (2021) | Tree Decomposition (TD) Mk Landscapes / CliqueTreeMk | Already Present | `src/pateda/functions/discrete_binary/problems/nk_landscape.py` |
| **Comparative Mixing for DSMGA-II** | Marcin M. Komarnicki, Michal W. Przewozniczek, Tomasz M. Durda (2020) | Concatenated Trap<br>Folded/Bimodal Trap<br>Cyclic Trap<br>NK-Landscapes<br>2D Ising Spin Glass<br>MAX-SAT | Already Present<br>**Already Present** (`bimodal_trap_n`) <br>Already Present<br>Already Present<br>Already Present<br>Already Present | `trap.py`<br>`trap.py`<br>`trap.py`<br>`nk_landscape.py`<br>`ising.py`<br>`sat.py` |
| **Deep Optimisation: Solving Combinatorial Optimisation Problems using Deep Neural Networks** | J.R. Caldwell, R.A. Watson, C. Thies, J.D. Knowles (2018) | **HTOP** (Hierarchical Transformation Optimisation Problem)<br>**$MC_{\text{parity}}$** (Parity Modular Constraint Problem) | **To Add**<br>**To Add** | `src/pateda/functions/discrete_binary/toy_functions/hierarchical_functions/htop.py`<br>`src/pateda/functions/discrete_binary/toy_functions/parity_modular.py` |
| **On measuring and improving the quality of linkage learning in modern evolutionary algorithms applied to solve partially additively separable problems** | Michal W. Przewozniczek, Bartosz Frej, Marcin M. Komarnicki (2020) | Concatenated Deceptive Trap<br>Deceptive Step Trap<br>Bimodal Deceptive Trap<br>**Noised Bimodal Deceptive Trap** | Already Present<br>Already Present (`step_trap_n`)<br>Already Present (`bimodal_trap_n`)<br>**To Add** (`bimodal_noised_trap_n`) | `trap.py`<br>`trap.py`<br>`trap.py`<br>`trap.py` / `bimodal_noised_trap.py` |
| **Optimization by Pairwise Linkage Detection, Incremental Linkage Set, and Restricted / Back Mixing: DSMGA-II** | Shih-Huan Hsu, Tian-Li Yu (2015) | Concatenated Trap<br>Cyclic Trap<br>Folded Trap<br>NK-Landscapes<br>2D Ising Spin Glass<br>MAX-SAT | Already Present<br>Already Present<br>Already Present<br>Already Present<br>Already Present<br>Already Present | `trap.py`<br>`trap.py`<br>`trap.py`<br>`nk_landscape.py`<br>`ising.py`<br>`sat.py` |
| **The Pitfalls and Potentials of Adding Gene-invariance to Optimal Mixing** | Anton Bouter, Dirk Thierens, Peter A.N. Bosman (2025) | Concatenated Deceptive Trap ($TrapK$)<br>Concatenated Bimodal Trap ($BimTrapK$)<br>Concatenated Asymmetric Trap ($AsymTrapK$)<br>HIFF<br>Hierarchical Trap ($HTrapK$)<br>Asymmetric Hierarchical Trap ($AsymHTrapK$) | Already Present<br>Already Present<br>Already Present<br>Already Present<br>Already Present<br>Already Present | `trap.py`<br>`trap.py`<br>`trap.py`<br>`hiff.py`<br>`htrap.py`<br>`asymmetric_htrap.py` |
| **Two-edge Graphical Linkage Model for DSMGA-II** | Ping-Lin Chen, Chun-Jen Peng, Chang-Yi Lu, Tian-Li Yu (2017) | Concatenated Trap<br>Cyclic Trap<br>Folded Trap<br>NK-Landscape<br>2D Ising Spin Glass<br>MAX-SAT | Already Present<br>Already Present<br>Already Present<br>Already Present<br>Already Present<br>Already Present | `trap.py`<br>`trap.py`<br>`trap.py`<br>`nk_landscape.py`<br>`ising.py`<br>`sat.py` |
| **Working Principles of Model-Based Genetic Algorithms in PAC Framework: A Theory of Problem Decomposition** | Tian-Li Yu, Chi-Hsien Chang, Ying-ping Chen (2025/2026) | OneMax<br>LeadingOnes<br>Concatenated Trap (CTrap)<br>Cyclic Trap (CycTrap)<br>**Concatenated Needle-in-a-Haystack (CNIAH)**<br>**LeadingTraps**<br>**OneMax' (OneMax Prime)** | Already Present<br>Already Present<br>Already Present<br>Already Present<br>**To Add**<br>**To Add**<br>**To Add** | `onemax.py`<br>`summation_cancellation.py`<br>`trap.py`<br>`trap.py`<br>`src/pateda/functions/discrete_binary/toy_functions/cniah.py`<br>`src/pateda/functions/discrete_binary/toy_functions/leading_traps.py`<br>`src/pateda/functions/discrete_binary/toy_functions/onemax_prime.py` |

---

## Mathematical Definitions of New Benchmark Functions

### 1. HardJump$(n, m, \delta)$
- **Paper**: Lozada-Chang & Santana (2011), Definition 4.
- **Definition**:
  $$HardJump(n, m, \delta)(x) = \begin{cases} 1 & \text{if } U(x) = n \\ \delta & \text{if } U(x) = m \\ 0 & \text{otherwise} \end{cases}$$
  where $U(x) = \sum_{i=1}^n x_i$ is the unitation of binary vector $x$.
- **Parameters**: $n \ge 1$, $m \in \{0, 1, \dots, n-1\}$, $\delta \in (0, 1)$.
- **Global Optimum**: $x = (1, 1, \dots, 1)$, fitness = $1.0$.

### 2. Overlapped Chains Problem (OCP)
- **Paper**: Ohnishi, Ikeda, & Yu (2020), Section 2.
- **Definition**:
  Given problem size $\ell$, $N_c$ chains of length $L_c$. Each chain $C_i = (c_{i,1}, \dots, c_{i,L_c})$ contains variable indices in $\{0, \dots, \ell-1\}$, and target binary string $B_i = (b_{i,1}, \dots, b_{i,L_c})$.
  For chain $i$, check elements in ascending order $j = 1 \dots L_c$. If $x[c_{i,j}] \neq b_{i,j}$ occurs for the first time at position $j=m$ ($m \in \{1, \dots, L_c\}$), chain fitness $f_i = m - 1$. If no mismatch occurs, $f_i = L_c$.
  Total fitness $F(x) = \sum_{i=1}^{N_c} f_i$.
- **Parameters**: $\ell$, $N_c$, $L_c$, chains $C_i$, target binary strings $B_i$.
- **Global Optimum**: Fitness = $N_c \times L_c$.

### 3. Hierarchical Transformation Optimisation Problem (HTOP)
- **Paper**: Caldwell, Watson, Thies, & Knowles (2018), Section 4.
- **Definition**:
  Recursive hierarchical function on binary vector of length $N = 4^p$.
  At each level, blocks of 4 variables/symbols are evaluated:
  - $1000 \to 00$, fitness contribution +1
  - $0100 \to 01$, fitness contribution +1
  - $0010 \to 10$, fitness contribution +1
  - $0001 \to 11$, fitness contribution +1
  - Otherwise $\to$ null symbol '-', fitness contribution +0.
  If a block contains null symbols, its transformed symbol is null and score contribution is 0.
  Evaluation proceeds across $p$ levels.
- **Parameters**: $p$ (number of levels, length $N = 4^p$).
- **Global Optimum**: Fitness = $\sum_{h=1}^p 4^{p-h}$.

### 4. Parity Modular Constraint Problem ($MC_{\text{parity}}$)
- **Paper**: Caldwell, Watson, Thies, & Knowles (2018), Section 5.
- **Definition**:
  Problem size $N = m \times n$. $m$ modules of size $n$ (where $n$ is even).
  Within-module fitness: $1$ if module bitstring has odd parity ($\sum x_j \bmod 2 == 1$), $0$ otherwise.
  Between-module fitness: $p_{weight} \times \sum_{k=0}^{n/2-1} \left( \sum_{i=1}^m \mathbf{1}(module_i == type_k) \right)^2$, where $type_k$ represents each of the $n/2$ distinct odd-parity bitstrings.
  Total fitness = within-module fitness + between-module fitness.
- **Parameters**: $m$ (number of modules), $n$ (module size), $p_{weight}$ (between-module weight, default 0.0001).
- **Global Optimum**: All modules set to the same odd parity pattern. Fitness = $m + p_{weight} \times m^2$.

### 5. Concatenated Needle-in-a-Haystack (CNIAH)
- **Paper**: Yu, Chang, & Chen (2025/2026), Table 1.
- **Definition**:
  $m = n / k$ non-overlapping blocks of size $k$.
  For each block $i$: $niah_k(b_0, \dots, b_{k-1}) = k$ if $\sum b_j == k$, $0$ otherwise.
  Total fitness $f(x) = \sum_{i=0}^{m-1} niah_k(x_{ki}, \dots, x_{ki+k-1})$.
- **Parameters**: $k$ (block size, default 4).
- **Global Optimum**: All ones vector, fitness = $n$.

### 6. LeadingTraps
- **Paper**: Yu, Chang, & Chen (2025/2026), Table 1.
- **Definition**:
  $m = n / k$ non-overlapping blocks of size $k$.
  $f(x) = \sum_{i=0}^{m-1} L_i \cdot trap_k(x_{ki}, \dots, x_{ki+k-1})$,
  where $L_0 = 1$, and for $i \ge 1$, $L_i = 1$ if $L_{i-1} == 1$ and block $i-1$ is optimal ($\sum x_{k(i-1)+j} == k$), $0$ otherwise.
- **Parameters**: $k$ (trap size, default 4).
- **Global Optimum**: All ones vector, fitness = $m \times k = n$.

### 7. OneMax' (OneMax Prime)
- **Paper**: Yu, Chang, & Chen (2025/2026), Section 2.1 & Page 9.
- **Definition**:
  $$OneMax'(x) = \begin{cases} 1.5 & \text{if all bits are } 0 \\ \sum_{i=1}^n x_i & \text{otherwise} \end{cases}$$
- **Parameters**: None ($n$-dimensional binary vector).
- **Global Optimum**: All ones vector, fitness = $n$ (for $n \ge 2$).

### 8. Noised Bimodal Deceptive Trap
- **Paper**: Przewozniczek, Frej, & Komarnicki (2020), Section 6.1 & Table 1.
- **Definition**:
  Order-10 unitation function with noisy suboptima values:
  $f(u) = [4, 0, 2, 1, 3, 2, 3, 1, 2, 0, 4]$ for $u \in \{0, 1, \dots, 10\}$.
  Summed over $m = n / 10$ non-overlapping blocks.
- **Parameters**: $k=10$.
- **Global Optimum**: All ones or all zeros vector, fitness = $(n / 10) \times 4$.
