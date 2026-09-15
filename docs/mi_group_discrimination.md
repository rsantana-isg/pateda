# Mutual Information Group Discrimination Analysis (`deceptive3` & `trap5`)

## 1. Executive Summary & Objective

In deceptive benchmark functions like `deceptive3` ($k=3$) and `trap5` ($k=5$), variables are partitioned into non-overlapping blocks of size $k$. Pairwise variable interactions fall into two distinct groups:
1. **Group 1 (Intra-Block / Within-Definition Subset)**: Variable pairs $(X_i, X_j)$ belonging to the *same* definition block ($\lfloor i/k \rfloor = \lfloor j/k \rfloor$).
2. **Group 2 (Inter-Block / Between-Definition Subsets)**: Variable pairs $(X_i, X_j)$ belonging to *different* definition blocks ($\lfloor i/k \rfloor \ne \lfloor j/k \rfloor$).

As problem size $n$ grows, the proportion of Group 1 pairs shrinks rapidly at rate $O(1/n)$:
$$\text{Fraction of Group 1 Pairs} = \frac{k - 1}{n - 1}$$

### Core Question
*What are the empirical mutual information values for Group 1 vs Group 2 across the full grid of $n \in \{15, 30, 60, 90, 120, 300\}$ and $N \in \{50, 100, 200, 500, 1000\}$ under **Truncation Selection (Uniform)**, **Proportional Selection Weighting**, and **Boltzmann Probability Selection Weighting**?*

---

## 2. Complete Grid Results: `deceptive3` ($k=3$)

### 2.1 Truncation Selection (Uniform / Unweighted, Top 50%)

| $n$ | $N=50$ (Intra / Inter / Ratio) | $N=100$ (Intra / Inter / Ratio) | $N=200$ (Intra / Inter / Ratio) | $N=500$ (Intra / Inter / Ratio) | $N=1000$ (Intra / Inter / Ratio) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **15** | 0.0471 / 0.0300 (1.65×) | 0.0274 / 0.0150 (1.90×) | 0.0222 / 0.0073 (3.01×) | 0.0182 / 0.0027 (6.79×) | 0.0154 / 0.0014 (**10.80×**) |
| **30** | 0.0395 / 0.0311 (1.28×) | 0.0172 / 0.0152 (1.13×) | 0.0103 / 0.0074 (1.41×) | 0.0084 / 0.0029 (2.90×) | 0.0063 / 0.0015 (**4.15×**) |
| **60** | 0.0324 / 0.0314 (1.03×) | 0.0170 / 0.0149 (1.14×) | 0.0103 / 0.0074 (1.39×) | 0.0051 / 0.0029 (1.78×) | 0.0036 / 0.0014 (2.55×) |
| **90** | 0.0291 / 0.0308 (0.94×) | 0.0162 / 0.0150 (1.08×) | 0.0085 / 0.0073 (1.18×) | 0.0048 / 0.0029 (1.66×) | 0.0031 / 0.0014 (2.16×) |
| **120**| 0.0326 / 0.0311 (1.05×) | 0.0153 / 0.0151 (1.02×) | 0.0085 / 0.0073 (1.18×) | 0.0040 / 0.0029 (1.37×) | 0.0026 / 0.0014 (1.82×) |
| **300**| 0.0322 / 0.0311 (1.03×) | 0.0159 / 0.0148 (1.07×) | 0.0077 / 0.0073 (1.06×) | 0.0034 / 0.0029 (1.16×) | 0.0020 / 0.0014 (1.36×) |

### 2.2 Proportional Fitness Selection Weighting ($p_i \propto f_i$)

| $n$ | $N=50$ (Intra / Inter / Ratio) | $N=100$ (Intra / Inter / Ratio) | $N=200$ (Intra / Inter / Ratio) | $N=500$ (Intra / Inter / Ratio) | $N=1000$ (Intra / Inter / Ratio) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **15** | 0.0528 / 0.0325 (1.70×) | 0.0308 / 0.0154 (2.05×) | 0.0263 / 0.0080 (3.28×) | 0.0211 / 0.0030 (7.09×) | 0.0192 / 0.0015 (**13.00×**) |
| **30** | 0.0467 / 0.0356 (1.32×) | 0.0235 / 0.0173 (1.36×) | 0.0142 / 0.0084 (1.71×) | 0.0112 / 0.0033 (3.44×) | 0.0092 / 0.0017 (**5.42×**) |
| **60** | 0.0391 / 0.0362 (1.09×) | 0.0217 / 0.0177 (1.23×) | 0.0139 / 0.0086 (1.61×) | 0.0076 / 0.0034 (2.25×) | 0.0060 / 0.0017 (3.59×) |
| **90** | 0.0364 / 0.0375 (0.97×) | 0.0200 / 0.0182 (1.10×) | 0.0113 / 0.0089 (1.27×) | 0.0071 / 0.0035 (2.02×) | 0.0048 / 0.0018 (2.72×) |
| **120**| 0.0418 / 0.0390 (1.07×) | 0.0196 / 0.0191 (1.03×) | 0.0110 / 0.0092 (1.21×) | 0.0058 / 0.0037 (1.58×) | 0.0041 / 0.0018 (2.27×) |
| **300**| 0.0428 / 0.0414 (1.03×) | 0.0217 / 0.0198 (1.10×) | 0.0105 / 0.0097 (1.08×) | 0.0049 / 0.0039 (1.26×) | 0.0030 / 0.0019 (1.56×) |

### 2.3 Boltzmann Probability Selection Weighting ($\beta=0.5$)

| $n$ | $N=50$ (Intra / Inter / Ratio) | $N=100$ (Intra / Inter / Ratio) | $N=200$ (Intra / Inter / Ratio) | $N=500$ (Intra / Inter / Ratio) | $N=1000$ (Intra / Inter / Ratio) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **15** | 0.0530 / 0.0323 (1.71×) | 0.0312 / 0.0153 (2.10×) | 0.0268 / 0.0079 (3.38×) | 0.0216 / 0.0030 (7.32×) | 0.0198 / 0.0015 (**13.42×**) |
| **30** | 0.0479 / 0.0369 (1.31×) | 0.0248 / 0.0180 (1.39×) | 0.0150 / 0.0088 (1.75×) | 0.0123 / 0.0035 (3.56×) | 0.0101 / 0.0018 (**5.66×**) |
| **60** | 0.0435 / 0.0407 (1.07×) | 0.0269 / 0.0218 (1.23×) | 0.0171 / 0.0105 (1.64×) | 0.0100 / 0.0043 (2.33×) | 0.0081 / 0.0022 (3.74×) |
| **90** | 0.0483 / 0.0493 (0.98×) | 0.0264 / 0.0246 (1.07×) | 0.0173 / 0.0135 (1.29×) | 0.0121 / 0.0063 (1.92×) | 0.0076 / 0.0029 (2.60×) |
| **120**| 0.0659 / 0.0613 (1.08×) | 0.0353 / 0.0356 (0.99×) | 0.0198 / 0.0171 (1.17×) | 0.0105 / 0.0071 (1.47×) | 0.0085 / 0.0045 (1.90×) |
| **300**| 0.1055 / 0.1046 (1.01×) | 0.0645 / 0.0622 (1.04×) | 0.0489 / 0.0492 (1.01×) | 0.0515 / 0.0484 (1.07×) | 0.0212 / 0.0181 (1.20×) |

---

## 3. Complete Grid Results: `trap5` ($k=5$)

### 3.1 Truncation Selection (Uniform / Unweighted, Top 50%)

| $n$ | $N=50$ (Intra / Inter / Ratio) | $N=100$ (Intra / Inter / Ratio) | $N=200$ (Intra / Inter / Ratio) | $N=500$ (Intra / Inter / Ratio) | $N=1000$ (Intra / Inter / Ratio) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **15** | 0.0350 / 0.0341 (1.06×) | 0.0161 / 0.0153 (1.09×) | 0.0086 / 0.0074 (1.20×) | 0.0050 / 0.0028 (1.90×) | 0.0033 / 0.0014 (**2.54×**) |
| **30** | 0.0336 / 0.0311 (1.08×) | 0.0156 / 0.0145 (1.08×) | 0.0091 / 0.0075 (1.22×) | 0.0042 / 0.0029 (1.47×) | 0.0025 / 0.0015 (1.71×) |
| **60** | 0.0324 / 0.0310 (1.04×) | 0.0155 / 0.0150 (1.04×) | 0.0082 / 0.0073 (1.12×) | 0.0033 / 0.0030 (1.12×) | 0.0021 / 0.0014 (1.46×) |
| **90** | 0.0311 / 0.0309 (1.01×) | 0.0155 / 0.0148 (1.04×) | 0.0083 / 0.0073 (1.14×) | 0.0034 / 0.0029 (1.16×) | 0.0019 / 0.0014 (1.34×) |
| **120**| 0.0317 / 0.0313 (1.01×) | 0.0155 / 0.0149 (1.04×) | 0.0073 / 0.0074 (0.99×) | 0.0033 / 0.0029 (1.12×) | 0.0018 / 0.0014 (1.28×) |
| **300**| 0.0314 / 0.0311 (1.01×) | 0.0153 / 0.0149 (1.02×) | 0.0076 / 0.0073 (1.04×) | 0.0030 / 0.0029 (1.04×) | 0.0016 / 0.0014 (1.12×) |

### 3.2 Proportional Fitness Selection Weighting ($p_i \propto f_i$)

| $n$ | $N=50$ (Intra / Inter / Ratio) | $N=100$ (Intra / Inter / Ratio) | $N=200$ (Intra / Inter / Ratio) | $N=500$ (Intra / Inter / Ratio) | $N=1000$ (Intra / Inter / Ratio) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **15** | 0.0536 / 0.0438 (1.28×) | 0.0302 / 0.0200 (1.61×) | 0.0194 / 0.0096 (2.10×) | 0.0148 / 0.0037 (4.06×) | 0.0141 / 0.0018 (**8.48×**) |
| **30** | 0.0476 / 0.0400 (1.19×) | 0.0215 / 0.0186 (1.16×) | 0.0145 / 0.0096 (1.51×) | 0.0094 / 0.0038 (2.50×) | 0.0068 / 0.0019 (**3.61×**) |
| **60** | 0.0445 / 0.0419 (1.06×) | 0.0220 / 0.0195 (1.12×) | 0.0128 / 0.0101 (1.26×) | 0.0057 / 0.0039 (1.48×) | 0.0043 / 0.0020 (2.21×) |
| **90** | 0.0462 / 0.0436 (1.06×) | 0.0224 / 0.0204 (1.10×) | 0.0120 / 0.0101 (1.19×) | 0.0056 / 0.0041 (1.38×) | 0.0036 / 0.0020 (1.84×) |
| **120**| 0.0452 / 0.0439 (1.03×) | 0.0227 / 0.0210 (1.08×) | 0.0112 / 0.0105 (1.07×) | 0.0051 / 0.0041 (1.25×) | 0.0032 / 0.0020 (1.59×) |
| **300**| 0.0490 / 0.0486 (1.01×) | 0.0235 / 0.0225 (1.05×) | 0.0110 / 0.0105 (1.05×) | 0.0046 / 0.0042 (1.09×) | 0.0026 / 0.0021 (1.25×) |

### 3.3 Boltzmann Probability Selection Weighting ($\beta=0.5$)

| $n$ | $N=50$ (Intra / Inter / Ratio) | $N=100$ (Intra / Inter / Ratio) | $N=200$ (Intra / Inter / Ratio) | $N=500$ (Intra / Inter / Ratio) | $N=1000$ (Intra / Inter / Ratio) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **15** | 0.0804 / 0.0628 (1.39×) | 0.0601 / 0.0339 (1.82×) | 0.0373 / 0.0164 (2.34×) | 0.0376 / 0.0074 (5.08×) | 0.0396 / 0.0041 (**10.61×**) |
| **30** | 0.0859 / 0.0750 (1.17×) | 0.0547 / 0.0473 (1.16×) | 0.0476 / 0.0328 (1.47×) | 0.0344 / 0.0140 (2.51×) | 0.0299 / 0.0086 (**3.50×**) |
| **60** | 0.1157 / 0.1095 (1.05×) | 0.0851 / 0.0754 (1.12×) | 0.0658 / 0.0574 (1.19×) | 0.0504 / 0.0379 (1.36×) | 0.0432 / 0.0280 (1.68×) |
| **90** | 0.1069 / 0.1042 (1.03×) | 0.1099 / 0.1041 (1.06×) | 0.0913 / 0.0841 (1.09×) | 0.0592 / 0.0519 (1.19×) | 0.0566 / 0.0471 (1.24×) |
| **120**| 0.1258 / 0.1236 (1.01×) | 0.1096 / 0.1080 (1.03×) | 0.0920 / 0.0902 (1.07×) | 0.0799 / 0.0746 (1.12×) | 0.0620 / 0.0544 (1.16×) |
| **300**| 0.1404 / 0.1411 (0.99×) | 0.1552 / 0.1532 (1.01×) | 0.1334 / 0.1326 (1.00×) | 0.0994 / 0.0963 (1.02×) | 0.1161 / 0.1155 (1.01×) |

---

## 4. Key Cross-Selection Insights

1. **Comparative Discrimination Ratios (Intra / Inter)**:
   - At $n=15, N=1000$ on `deceptive3`:
     - Truncation (Uniform): **$10.80\times$**
     - Proportional Selection: **$13.00\times$**
     - Boltzmann Selection ($\beta=0.5$): **$13.42\times$**
   - At $n=300, N=50$ on `trap5`:
     - Truncation (Uniform): **$1.01\times$**
     - Proportional Selection: **$1.01\times$**
     - Boltzmann Selection ($\beta=0.5$): **$0.99\times$** (Signal completely submerged by sample-weight noise floor).

2. **Effective Sample Size ($\text{ESS}$) Collapse**:
   - Both Proportional and Boltzmann selection schemes concentrate sample weights, lowering $\text{ESS}$ from $N_{\text{sel}} = N/2$ down to single digits at large $n$ (e.g. $\text{ESS} \approx 2.5$ for Boltzmann at $n=300, N=50$).
   - This raises the finite-sample inter-block noise floor $\mathbb{E}[\text{MI}_{\text{inter}}] \approx \frac{1.44}{\text{ESS}}$ up to $\approx 0.14 - 0.17$ bits, matching or exceeding the intra-block signal.

3. **Conclusion Across All Selection Schemes**:
   Regardless of whether **Truncation (Uniform)**, **Proportional**, or **Boltzmann** selection is used, **there is a fundamental physical difficulty in discriminating intra-block from inter-block interactions when $N \ll n$**. Threshold adaptation cannot resolve this without increasing $N$ to restore effective sample size.
