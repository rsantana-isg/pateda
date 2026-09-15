# A Reinforcement-Learning agent that controls EDA search operators — implementation plan

**Goal.** Learn a *policy* that, at every generation of an Estimation of
Distribution Algorithm, observes the current stage of the search (a vector of
continuous descriptors) and decides **how the next population is generated** —
which probabilistic model to learn, whether to use elitism, which sampler, and
which selection strategy/parameters. One policy should generalise across
problems and dimensions (e.g. the whole PBO suite at n ∈ {16, 64, 100, 625}):
all problem-specific information reaches the agent *only* through the search
descriptors, so the descriptors and actions must be **invariant to problem size
n and population size N**.

This is *dynamic algorithm configuration* / *adaptive operator selection* cast
as reinforcement learning, on top of pateda's modular EDA loop (`components =
{selection, learning, sampling, replacement}`), which already exposes exactly the
knobs the agent will set.

---

## 1. Problem formulation

A **Contextual, Partially-Observable MDP**. The hidden context is the problem
instance (function + dimension); the agent never sees it directly, only its
footprint in the descriptors — this is what forces generalisation.

| element | definition |
|---|---|
| **Episode** | one EDA run on one sampled instance `(function, n, seed)`, for a fixed evaluation budget |
| **Step** | one generation of the EDA |
| **State `s_t`** | continuous, size/pop-invariant search descriptors (§2) + generation/budget features |
| **Action `a_t`** | a full "operator recipe" for the generation: model, elitism, sampler, selection + params (§3) |
| **Transition** | run the configured generation (learn → sample → evaluate → select/replace); stochastic |
| **Reward `r_t`** | search-progress signal (§4) |
| **Objective** | maximise `E_instance[ Σ γ^t r_t ]` over the *training distribution of instances* |

**Partial observability.** The descriptor vector is a lossy summary of the true
state (the whole population); the policy should integrate a short history
(temporal features and/or a recurrent policy — §6) to recover Markovianity.

---

## 2. State descriptors (the size- and pop-invariance design)

**Design principle.** Every descriptor must be *intensive*: a per-variable or
per-individual average, a ratio, a rank statistic, or a dimensionless quantity —
never an extensive sum/count/index that scales with n or N. Fitness must never
enter on its raw scale (PBO functions differ by orders of magnitude); use ranks,
within-generation min–max normalisation, relative improvements, or standardised
(σ-unit) quantities.

### 2.1 Descriptors requested (made invariant)

| descriptor | invariant form |
|---|---|
| Fitness diversity, population | coefficient of variation `σ_f/|μ_f|`, or normalised entropy of fitness ranks ∈ [0,1] |
| Fitness diversity, selected set | same, computed on the selected subset |
| Genotypic diversity, population | mean per-locus entropy averaged over variables ∈ [0, 1] (binary) / normalised for cardinality k; equivalently mean pairwise Hamming distance ÷ n |
| Genotypic diversity, selected set | same on the selected subset |
| **Response to selection** | realised `R = (μ_f(offspring) − μ_f(parents)) / σ_f(parents)`; and selection differential `S = (μ_f(selected) − μ_f(pop)) / σ_f(pop)` — both dimensionless (breeder's-equation units) |
| Univariate log-likelihood of selected set | mean per-variable log-likelihood of the selected population under the fitted univariate model ∈ bounded range; equivalently mean per-locus entropy of the univariate model |

### 2.2 Additional descriptors to consider (all intensive)

- **Progress / budget:** normalised generation `t/T`; fraction of budget spent.
- **Best-so-far dynamics:** relative improvement of best over a window
  `(f*_t − f*_{t−W}) / (|f*_t| + ε)`; slope of the normalised convergence curve.
- **Stagnation:** generations since last improvement ÷ T.
- **Diversity dynamics:** Δ(genotypic diversity) per generation (convergence rate).
- **Clone rate:** fraction of duplicated genotypes in the population.
- **Interaction / epistasis signal (drives the model-choice action):** mean
  pairwise mutual information among selected variables (averaged → size-free);
  or the *gain* of a bivariate/tree model over the univariate model on the
  selected set (normalised log-likelihood gain). This tells the agent whether a
  structured model is worth its cost.
- **Model-fit signal:** correlation between univariate model log-probability and
  fitness on the selected set (does the current model capture fitness structure);
  KL between consecutive generations' univariate models (model drift).
- **Selection pressure actually realised:** selection intensity
  `I = S/σ` (same as above), and the ratio μ_selected-rank / N.

All of the above are dimensionless or per-unit, so a policy trained at n=64
consumes the same 15–25-D vector at n=625. **Standardise** the vector with a
running mean/std (observation normalisation) during training.

*(Descriptors that need the optimum — e.g. fitness-distance correlation, true
closeness-to-optimum — are usable in the **reward during training** but not in
the **state at test time** on unknown functions; keep that separation.)*

---

## 3. Action space

An action is the complete recipe to produce the next population — i.e. a
per-generation reconfiguration of pateda's `components`.

| sub-action | choices (examples) | pateda hook |
|---|---|---|
| **Model to learn** | UMDA (univariate) · TreeEDA · EBNA/BOA (BN) · MN-FDA · **bounded-treewidth BN (k)** · MPC-augmented | `components.learning` |
| **Elitism** | off / on (n_elite) | `components.replacement` |
| **Sampler** | PLS (SampleFDA) · ancestral (BN) · Gibbs · **MPC-insertion** | `components.sampling` |
| **Selection (next gen)** | truncation τ · tournament(size) · Boltzmann(β); weighting {none, fitness-prop, Boltzmann} | `components.selection` |

The bounded-BN and MPC options connect directly to the treewidth/MPC machinery
already built (`hboa_bounded_tw`, `SampleBNWithMPC`, MN-FDA-P).

**Handling the combinatorial + mixed space.** Three implementable options, in
increasing ambition:

1. **Curated menu (start here).** Enumerate ~8–24 *valid, sensible* full recipes
   (e.g. "UMDA+truncation-0.5", "TreeEDA+Boltzmann", "bounded-BN-k4+MPC+RTS", …).
   Action = a single discrete index. Simplest, avoids invalid combinations,
   fastest to get working, and directly comparable to classical AOS.
2. **Factored discrete.** Independent policy heads per sub-action (model, elitism,
   sampler, selection-type), continuous params discretised into bins. Use **action
   masking** so the sampler is compatible with the model (e.g. PLS ⇔ factorised
   model; Gibbs ⇔ Markov net; MPC ⇔ junction-tree/bounded model).
3. **Parameterised (hybrid) actions.** Discrete model/sampler choice + continuous
   heads for τ, β, k. Needs a hybrid policy (e.g. parameterised-action PPO /
   P-DQN).

Recommendation: ship **(1)** as the MVP, graduate to **(2)** with masking, keep
**(3)** as a research extension. Note the action space is **size-invariant by
construction** — it selects *methods and dimensionless parameters*, never
anything indexed by n or N.

---

## 4. Reward design

Candidates (all made scale-free so they combine across functions):

- **Per-step response to selection** `r_t = R_t` (dimensionless) — dense; rewards
  a generation that improves as much as possible (your "accumulated response of
  selection" is `Σ R_t`).
- **Per-step best-so-far improvement** `r_t = (f*_t − f*_{t−1}) / range_0`
  normalised by the first-generation fitness range — dense, directly optimisation-
  aligned.
- **Terminal closeness-to-optimum** `r_T = (f*_T − f_random) / (f_opt − f_random)`
  ∈ [0,1] when the optimum is known in training (PBO optima are known) — the
  cleanest cross-function terminal signal; equals normalised regret.
- **Speed-aware** combine final quality with a step penalty:
  `r = AOCC` (area over the convergence curve, already used in this project and
  normalised to [0,1]) — rewards reaching good fitness *early*; or explicit
  `quality − λ·(steps-to-best / T)`.

Recommended composite: **dense** `α·R_t + β·Δf*_t` (shaping) **+ terminal** AOCC
or normalised final gap. Use **reward normalisation** (running std) and a
discount γ≈0.99 (short horizons). Report AOCC/ERT regardless of the training
reward, for comparability with the PBO study.

---

## 5. Policy and RL algorithm

- **Policy net:** an MLP over the standardised descriptor vector (2 hidden layers,
  widths a function of the descriptor count, PyTorch — matches the project's NN
  conventions). Because the input is fixed-width and size-invariant, **the same
  network serves every n** — no per-dimension architecture.
- **Partial observability:** prefer a **recurrent policy** (GRU/LSTM, e.g.
  `RecurrentPPO` in sb3-contrib) to integrate history; cheaper alternative =
  feed a window of the last W descriptor vectors (frame-stacking) or their deltas.
- **Algorithm:**
  - Menu / factored-discrete actions → **PPO** (robust default) or **DQN**
    (menu). With masking → **MaskablePPO** (sb3-contrib).
  - Hybrid (continuous params) → **PPO** with mixed heads, or SAC/P-DQN.
- **Meta-RL framing:** train across a *distribution* of instances so the policy
  learns to *read the descriptors and adapt* (generalisation is the objective,
  not single-instance optimisation).

---

## 6. Libraries / stack

| layer | recommended | alternatives |
|---|---|---|
| Env API | **Gymnasium** (`Env`, `VecEnv`) | PettingZoo (if multi-agent later) |
| RL algorithms | **Stable-Baselines3** (PPO, DQN, A2C, SAC) + **sb3-contrib** (MaskablePPO, RecurrentPPO, QR-DQN) | **CleanRL** (single-file, easy to hack), **Tianshou**, **RLlib/Ray** (scale), Sample-Factory |
| Neural nets | **PyTorch** (SB3 backend) | — |
| EDA / problems | **pateda** + **IOH** (PBO problems, AOCC/ERT loggers already used here) | — |
| Parallel training | SB3 `SubprocVecEnv` / RLlib on the SLURM cluster | Ray |
| Experiment tracking | **Weights & Biases** or TensorBoard + Hydra/OmegaConf for configs | MLflow |
| (Optional) evolve the policy instead of RL | **EvoTorch** (already a project dependency) — CMA-ES/PGPE over policy weights, a strong black-box baseline for short episodes | — |

Primary recommendation for the MVP: **Gymnasium + Stable-Baselines3 (PPO/DQN) +
pateda + IOH**, with SB3 `VecNormalize` for observation/reward normalisation.

---

## 7. Training procedure

1. **Instance distribution & splits.** Training set = a subset of PBO functions ×
   dimensions × seeds; hold out **functions** *and* **dimensions** for transfer
   tests (e.g. train on n∈{16,64}, test on n∈{100,625}). Each episode samples a
   fresh `(function, n, seed)` — **domain randomisation** is what enforces
   size/function invariance.
2. **Curriculum.** Start easy (OneMax, small n), widen to deceptive/structured
   functions and larger n as return plateaus.
3. **Normalisation.** `VecNormalize` for observations and rewards (running
   mean/std); clip.
4. **Parallelism.** Vectorised envs across instances (each env = one pateda run);
   scale on the cluster. Because BN learning per step is non-trivial, start with
   cheap models/small n and short budgets to iterate fast.
5. **Warm start / sample efficiency (optional).** We already have large logs of
   EDA runs (the PBO / weighted / bn-variants studies). Consider **offline RL** or
   behaviour-cloning a bandit policy from those logs to warm-start, then fine-tune
   online. Also consider model-based rollouts to cut env cost.
6. **Evaluation protocol.** On held-out instances, report **AOCC**, final best,
   and **ERT**; measure the **generalisation gap** (train vs held-out functions and
   dimensions). Statistics per project convention (Kruskal–Wallis + Dunn).

---

## 8. Baselines and ablations

- **Static baselines:** the single best fixed EDA from the PBO study; a random
  operator-selection policy; each fixed operator alone.
- **Classical adaptive operator selection (no long-term credit):** Adaptive
  Pursuit, Probability Matching, dynamic multi-armed bandit / UCB, and a
  **contextual bandit** (uses descriptors but ignores sequential credit) — the RL
  agent must beat these to justify the MDP treatment.
- **Ablations:** remove history/recurrence; remove the interaction/epistasis
  descriptor; menu vs factored actions; dense vs terminal-only reward; with/without
  observation normalisation; train-on-small→test-on-large transfer.

---

## 9. Phased roadmap

Each phase has a deliverable and an exit gate; do not proceed until the gate passes.

- **Phase 0 — Scoping & baselines (design).** Fix the MDP precisely; implement the
  static and bandit baselines on a few PBO functions to establish the bar and the
  evaluation harness (AOCC/ERT). *Gate:* baselines reproduce known PBO results.
- **Phase 1 — EDA-as-Gymnasium environment.** Wrap a pateda EDA as a `gym.Env`:
  `reset(instance)` seeds a run; `step(action)` reconfigures `components`, runs one
  generation, returns `(descriptors, reward, done)`. Validate with a fixed action
  (must equal a normal pateda run). *Gate:* env-driven run == direct pateda run,
  bit-for-bit at fixed seed/action.
- **Phase 2 — Descriptor library + invariance tests.** Implement §2 descriptors;
  empirically verify each is stable across n and N (same distribution at n=64 and
  n=625 on matched search states). *Gate:* descriptor distributions overlap across
  sizes; no descriptor correlates with raw n/N.
- **Phase 3 — Action space (menu).** Implement the curated menu (§3.1) + masking
  scaffolding. *Gate:* every menu entry runs on every PBO function/dimension.
- **Phase 4 — Reward.** Implement the reward options (§4) with normalisation;
  short study of shaping vs terminal. *Gate:* reward correlates with final AOCC on
  logged runs.
- **Phase 5 — RL agent, single-instance sanity.** PPO/DQN (SB3) over the menu;
  overfit a single function to confirm learning and the plumbing. *Gate:* beats
  random and matches the best static config on that instance.
- **Phase 6 — Multi-instance training + transfer.** Domain randomisation +
  curriculum; recurrent policy; train across functions×dimensions; evaluate on
  held-out functions *and* dimensions. *Gate:* held-out AOCC ≥ best static single
  EDA and ≥ contextual-bandit baseline, with a small generalisation gap.
- **Phase 7 — Factored / parameterised actions.** Graduate to masked factored
  actions (§3.2) and, if warranted, continuous parameters (§3.3). *Gate:* ≥ menu
  performance at equal budget.
- **Phase 8 — Scale-up & full PBO study.** Vectorised/cluster training; full PBO
  benchmark at all dimensions incl. 625; ablations (§8); statistical comparison.
  *Gate:* significant improvement over baselines across the suite.
- **Phase 9 — Analysis & write-up.** Interpret the learned policy (which operators
  it picks in which search regimes — e.g. does it switch to structured/bounded-BN
  models when the epistasis descriptor rises, insert MPC near convergence?);
  figures, tables, paper.

---

## 10. Risks and open questions

- **Environment cost.** Each step can be expensive (BN learning at large n); rely
  on parallel envs, cheap-model curricula, and possibly offline warm-start.
- **Reward sparsity / credit assignment.** Composite action with delayed payoff;
  mitigate with dense shaping (response to selection), γ≈0.99, GAE.
- **Non-stationarity & variance.** The env is a stochastic optimiser; average over
  many seeds/instances; normalise rewards.
- **Descriptor sufficiency vs invariance.** Too few descriptors → POMDP too lossy;
  too many raw ones → size leakage. The invariance tests in Phase 2 are the guard.
- **Action validity.** Enforce model↔sampler compatibility via masking or the
  curated menu.
- **Generalisation is the thesis.** The whole design stands or falls on descriptors
  and actions being size/function-invariant; the transfer gates (Phases 2, 6) are
  the make-or-break checks.

### Open questions for the researcher
1. Fixed evaluation budget per episode, or budget as part of the state/objective?
2. Should the agent also control the **population size** and **budget allocation**
   (both would need care to stay size-invariant), or keep those fixed per instance?
3. Is the optimum assumed known during **training** (enables normalised-regret /
   closeness reward)? At test we assume it is unknown.
4. Curated menu vs factored actions for the first publishable result — how much
   ambition in v1?

---

## 11. Related directions (for the literature review in Phase 0)
Dynamic Algorithm Configuration (DAC); Adaptive Operator Selection / hyper-
heuristics; Learning to Optimise / learned optimisers; per-instance algorithm
selection; RL for evolutionary parameter control; contextual bandits for operator
selection. Position the contribution as **size- and function-transferable operator
control for EDAs via descriptor-conditioned RL**.
