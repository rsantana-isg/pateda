# Standard Deviation Schedule (SDS) vs. Truncation Selection: Theoretical and Empirical Analysis

## 1. Executive Summary

This document summarizes the theoretical foundations and empirical comparison of the **Standard-Deviation Schedule (SDS)** Boltzmann selection scheme (Mühlenbein & Mahnig, 2001) against standard **Truncation Selection** across four benchmark optimization functions:
1. **OneMax** ($n = 20$)
2. **Deceptive3** ($n = 21$)
3. **Trap5** ($n = 20$)
4. **NK-Landscape** ($n = 20, k = 4$)

The comparison was conducted using `scripts/compare_sds_truncation.py` across 15 independent random seeds with population size $N = 100$ and maximum 30 generations per run. Statistical significance was verified using the Kruskal–Wallis $H$-test followed by Dunn's post-hoc pairwise rank sum test with Bonferroni correction.

---

## 2. Theoretical Foundations

### 2.1 Boltzmann Selection & The Annealing Problem
Boltzmann selection computes the selection probability of solution $x_i$ based on its fitness $f(x_i)$ and an inverse temperature parameter $\beta$:
$$P^s(x_i) = \frac{e^{\beta \cdot f(x_i)}}{\sum_{j=1}^N e^{\beta \cdot f(x_j)}}$$

While Boltzmann selection guarantees asymptotic convergence to global optima for Factorized Distribution Algorithms (FDA) when combined with an appropriate annealing schedule, classical Boltzmann selection lacked an adaptive, problem-independent schedule for $\beta_t$.

### 2.2 The SDS Update Rule
Mühlenbein & Mahnig (2001) derived the **Standard-Deviation Schedule (SDS)** by performing a Taylor expansion of the average fitness $W_f(\beta)$ of the Boltzmann distribution. To approximate the robust selection intensity $I_\tau$ of truncation selection with threshold $\tau$, the inverse temperature $\beta_t$ adapts generation-to-generation inversely proportional to the population fitness standard deviation $\sigma_f(t)$:

$$\Delta \beta_t = \beta_{t+1} - \beta_t = \frac{c}{\sigma_f(t)}$$

where:
- $\sigma_f(t) = \sqrt{\frac{1}{N} \sum_{i=1}^N (f_i - \bar{f})^2}$ is the standard deviation of fitness in the current population.
- $c$ is the selection intensity parameter (default $c = 1.159$, corresponding to truncation selection threshold $\tau = 0.3$).

### Key Properties of SDS
1. **Linear Transformation Invariance**: Unlike standard Boltzmann selection, SDS is invariant under positive linear transformations of the objective function ($f(x) \to a \cdot f(x) + b, a > 0$).
2. **Dynamic Selection Pressure**: When population variance is large (early search), $\Delta \beta_t$ is small (smooth, exploratory selection). As the population converges and variance decreases, $\Delta \beta_t$ increases automatically.

---

## 3. Empirical Results & Statistical Summary

### Table 1: Performance Summary Across 15 Independent Runs

| Problem | Selection Method | Success Rate (%) | Best Fitness (Mean ± SD) | Kruskal–Wallis $H$ ($p$-value) |
| :--- | :--- | :---: | :---: | :---: |
| **OneMax** ($n=20$) | Truncation ($\tau=0.3$) | **100.0%** | $20.0000 \pm 0.0000$ | N/A |
| | SDS (First-Order) | **100.0%** | $20.0000 \pm 0.0000$ | N/A |
| | SDS (Exact-Root) | **100.0%** | $20.0000 \pm 0.0000$ | N/A |
| **Deceptive3** ($n=21$) | Truncation ($\tau=0.3$) | 0.0% | $6.5333 \pm 0.1011$ | $H = 7.4290$ ($p = 2.44 \times 10^{-2}$) |
| | SDS (First-Order) | 0.0% | **$6.6667 \pm 0.1193$** | |
| | SDS (Exact-Root) | 0.0% | $6.6333 \pm 0.1247$ | |
| **Trap5** ($n=20$) | Truncation ($\tau=0.3$) | 0.0% | $16.0000 \pm 0.0000$ | $H = 33.0518$ ($p = 6.65 \times 10^{-8}$) |
| | SDS (First-Order) | 0.0% | **$17.5333 \pm 0.6182$** | |
| | SDS (Exact-Root) | 0.0% | $17.4000 \pm 0.4899$ | |
| **NK-Landscape** ($n=20$) | Truncation ($\tau=0.3$) | **100.0%** | **$15.2139 \pm 0.0000$** | $H = 17.9489$ ($p = 1.27 \times 10^{-4}$) |
| | SDS (First-Order) | **100.0%** | $14.9138 \pm 0.3731$ | |
| | SDS (Exact-Root) | **100.0%** | $14.8300 \pm 0.2874$ | |

---

### Table 2: Dunn's Post-Hoc Pairwise Comparisons (Bonferroni Adjusted)

| Problem | Comparison Pair | $z$-statistic | Adjusted $p$-value | Significance |
| :--- | :--- | :---: | :---: | :---: |
| **Deceptive3** | Truncation vs. SDS (First-Order) | $-2.575$ | **$0.0300$** | **Statistically Significant (*)** |
| | Truncation vs. SDS (Exact-Root) | $-2.060$ | $0.1181$ | Not Significant ($ns$) |
| | SDS (First-Order) vs. SDS (Exact-Root) | $+0.515$ | $1.0000$ | Not Significant ($ns$) |
| **Trap5** | Truncation vs. SDS (First-Order) | $-5.126$ | **$8.86 \times 10^{-7}$** | **Statistically Significant (*)** |
| | Truncation vs. SDS (Exact-Root) | $-4.817$ | **$4.37 \times 10^{-6}$** | **Statistically Significant (*)** |
| | SDS (First-Order) vs. SDS (Exact-Root) | $+0.309$ | $1.0000$ | Not Significant ($ns$) |
| **NK-Landscape** | Truncation vs. SDS (First-Order) | $+3.093$ | **$5.94 \times 10^{-3}$** | **Statistically Significant (*)** |
| | Truncation vs. SDS (Exact-Root) | $+4.054$ | **$1.51 \times 10^{-4}$** | **Statistically Significant (*)** |
| | SDS (First-Order) vs. SDS (Exact-Root) | $+0.960$ | $1.0000$ | Not Significant ($ns$) |

---

## 4. Key Findings & Discussion

1. **Deceptive Problems (Trap5 & Deceptive3)**:
   - On **Trap5**, truncation selection rapidly gets trapped in the deceptive local attractor (all zeros per block, scoring 16.0 out of 20.0 with 0 variance across all runs).
   - In contrast, SDS selection adapts $\beta_t$ gradually according to fitness variance, allowing smooth probabilistic exploration that significantly reduces premature deceptive fixation ($17.5333 \pm 0.6182$, $p = 8.86 \times 10^{-7}$).
2. **Unimodal Problems (OneMax)**:
   - All methods converge smoothly to the global optimum ($20.0$), demonstrating that SDS matches truncation selection efficiency on linear unimodal landscapes.
3. **Rugged Landscapes (NK-Landscape)**:
   - Truncation selection exhibits faster greedy convergence to local peaks ($15.2139 \pm 0.0000$), while SDS maintains broader diversity.

---

## 5. Generated Figures
Convergence figures are saved as PostScript `.eps` files without titles in `docs/figures/`:
- `docs/figures/sds_vs_truncation_onemax.eps`
- `docs/figures/sds_vs_truncation_deceptive3.eps`
- `docs/figures/sds_vs_truncation_trap5.eps`
- `docs/figures/sds_vs_truncation_nk_landscape.eps`

---

## 6. Citations
- **Mühlenbein, H., & Mahnig, T. (2001)**. *"A New Adaptive Boltzmann Selection Schedule SDS."* In Proceedings of the 2001 Congress on Evolutionary Computation (CEC 2001), pp. 183-190.
- **Mahnig, T., & Mühlenbein, H. (2001)**. *"Comparing the adaptive Boltzmann selection schedule SDS to truncation selection."* GMD Technical Report.
