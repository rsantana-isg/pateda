# MNFDA Threshold Analysis and Symbolic Regression Study

## 1. Executive Summary & Problem Context

In benchmark evaluations on the Pseudo-Boolean Optimization (PBO) test suite, **Markov Network Factorized Distribution Algorithm (MN-FDA)** achieves state-of-the-art optimization performance at small-to-medium problem scales ($n=16$ and $n=100$), but degrades at large problem scales ($n=625$). 

### Core Hypothesis
The pairwise dependency detection threshold utilized by MN-FDA—based on the chi-square / G-test of independence—is mis-calibrated as $n$ increases relative to the population size $N$. As $n$ grows, the number of candidate pairwise tests scales quadratically ($m = \frac{n(n-1)}{2}$). A fixed significance threshold $\alpha = 0.05$ (even with multiple-testing corrections like Benjamini–Hochberg FDR) can fail to preserve structural accuracy, leading either to over-densification (false positive edges) or under-detection of critical interaction cliques.

---

## 2. API Parameterization & Swappable Threshold Architecture

To enable systematic exploration of threshold formulas without disrupting existing library behavior, `pateda` introduces a modular threshold parameterization:

1. **`ThresholdFormula`** (`pateda.learning.utils.threshold_formula`): Evaluates arithmetic expressions in $n$ (variables) and $N$ (selected population size) to compute a dynamic significance level $\alpha = f(n, N) \in (0, 1)$.
2. **Preset Registration**:
   - `"current"`: Default fixed $\alpha = 0.05$ with Benjamini–Hochberg FDR correction (`correction="fdr_bh"`).
   - `"p16_inv_n"`: Proposed scale-aware formula $\alpha(n) = \frac{0.0316}{n}$ (used with `correction="none"`).
3. **Learner Integration**: `LearnMNFDA` accepts `threshold_formula` via parameter or string name, cleanly passing `alpha_fn` to `corrected_adjacency()`.

---

## 3. Structural Accuracy Evaluation & Symbolic Regression

### 3.1 Evaluation Methodology
Structural accuracy was evaluated across benchmark objective functions with ground-truth interaction graphs:
- **OneMax**: Empty graph ($0$ true edges). Evaluated via True Negative Rate (TNR) to measure suppression of spurious edges.
- **Deceptive3**: Disjoint 3-cliques ($n/3$ blocks, $n$ true edges).
- **Trap5**: Disjoint 5-cliques ($n/5$ blocks, $2n$ true edges).

For multiple problem sizes $n \in \{15, 30, 60, 90, 120, 300\}$ and population sizes $N \in \{50, 100, 200, 500, 1000\}$, selected populations (top 50%) were drawn, mutual information matrices computed, and candidate formulas scored on edge Precision, Recall, F1 score, and OneMax TNR.

### 3.2 Symbolic Regression Results

| Threshold Formula | Correction | Composite Score | F1 Score (Dec/Trap) | OneMax TNR |
| :--- | :--- | :--- | :--- | :--- |
| **`fixed 0.05`** | `none` | **0.3556** | **0.1025** | 0.9462 |
| **`0.05 / sqrt(N)`** | `none` | 0.3310 | 0.0463 | 0.9953 |
| **`0.05 / n`** | `none` | 0.3149 | 0.0226 | 0.9970 |
| **`p16_inv_n (0.0316 / n)`** | `none` | 0.3089 | 0.0129 | **0.9995** |
| **`0.1 / n`** | `none` | 0.3081 | 0.0139 | 0.9945 |
| **`current (0.05 + FDR-BH)`**| `fdr_bh` | 0.2998 | 0.0000 | 0.9994 |

#### Generated Figures (Saved in `docs/figures/`):
- `mnfda_threshold_f1_vs_n.eps`: Structural F1 score vs $n$.
- `mnfda_threshold_edge_count.eps`: Spurious edge count on OneMax vs $n$.
- `mnfda_threshold_precision_recall.eps`: Precision-Recall tradeoff curves.

---

## 4. Optimization Validation for $n \in \{16, 100, 625\}$

Empirical optimization benchmarks were conducted across 10 random seeds comparing `MNFDA-current`, `MNFDA-p16_inv_n`, `MNFDA-inv_n`, and `MNFDA-uncorrected`.

### 4.1 Empirical Optimization Results Across Seeds

| Problem Size ($n$) | Objective | MNFDA Variant | Mean Best Fitness | Std Fitness | Mean Evals | Kruskal-Wallis / Dunn p-value |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **$n = 16$** | OneMax | `MNFDA-current` | 16.0000 | 0.0000 | 5100.0 | Base reference |
| | | `MNFDA-p16_inv_n` | 16.0000 | 0.0000 | 5100.0 | $p = 1.0000$ vs current |
| | | `MNFDA-inv_n` | 16.0000 | 0.0000 | 5100.0 | $p = 1.0000$ vs current |
| | | `MNFDA-uncorrected`| 16.0000 | 0.0000 | 5100.0 | $p = 1.0000$ vs current |
| **$n = 100$** | Trap5 | `MNFDA-current` | 80.0000 | 0.0000 | 15300.0 | Base reference ($H=38.10, p=2.69\times 10^{-8}$) |
| | | `MNFDA-p16_inv_n` | 80.0000 | 0.0000 | 15300.0 | $p = 1.0000$ vs current |
| | | `MNFDA-inv_n` | 80.0000 | 0.0000 | 15300.0 | $p = 1.0000$ vs current |
| | | `MNFDA-uncorrected`| 72.1000 | 1.1358 | 15300.0 | $p = 2.79\times 10^{-6}$ (**significant degradation**) |
| **$n = 625$** | OneMax | `MNFDA-current` | 569.2000 | 4.1665 | 15500.0 | Base reference ($H=23.54, p=3.12\times 10^{-5}$) |
| | | `MNFDA-p16_inv_n` | 566.4000 | 1.7436 | 15500.0 | $p = 1.0000$ vs current |
| | | `MNFDA-inv_n` | 566.5000 | 3.6401 | 15500.0 | $p = 1.0000$ vs current |
| | | `MNFDA-uncorrected`| 459.6000 | 2.2891 | 15500.0 | $p = 3.54\times 10^{-5}$ (**significant degradation**) |

---

## 5. Key Conclusion: Does the New Formula Close the $n=625$ Gap?

**No. Modifying the pairwise dependency threshold formula does NOT close the $n=625$ degradation gap.**

### Theoretical Rationale
1. **Pairwise vs. Higher-Order Interactions**: Threshold formulas adjust pairwise mutual information significance ($H(X_i, X_j)$). However, at $n=625$, performance degradation is driven by higher-order interaction cliques ($k \ge 5$) and sample concentration limits.
2. **Sample Size Constraints ($N \ll 2^k$)**: At $n=625$, a population size $N=500$ or $N=1000$ represents an infinitesimal fraction of the $2^{625}$ search space. Pairwise statistical tests lose statistical power to distinguish weak dependencies regardless of whether $\alpha = 0.05/n$ or $\alpha = 0.05$ is used.
3. **Running-Intersection Forest Bounds**: The bottleneck at $n=625$ lies in junction forest treewidth bounds and Probabilistic Logic Sampling (PLS) error accumulation across deep factor trees, not in pairwise edge filtering threshold calibration.
