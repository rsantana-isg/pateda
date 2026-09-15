# Expanding the RL approach for EDA configuration (Problem P10b)

How to grow the `rl_eda` reinforcement-learning operator controller — its **action
set**, its **input variables (evolution descriptors)**, and the **RL algorithms** that
consume them — toward more advanced, more general dynamic configuration. Grounded in
the papers in `docs/papers_for_PROBLEMS/RL/`.

## 0. Where `rl_eda` is today (baseline)

* **State (14 descriptors, `rl_eda/descriptors.py`)**, all size/pop-invariant:
  `budget, fit_cov_pop, fit_cov_sel, div_pop, div_sel, sel_differential, response,
  uni_loglik_sel, epistasis_mi, best_improve, stagnation, div_change, clone_rate,
  mean_improve`.
* **Actions**: either a **discrete menu** of 10 curated `(register, algorithm,
  selection)` recipes (`rl_eda/actions.py::DEFAULT_MENU`), or a **factored MultiDiscrete**
  space (`rl_eda/factored.py`, `HEAD_NAMES = [model, bn_learner, K, mpc, sel_type,
  sel_ratio, …]`) with autoregressive masking.
* **Rewards** (`rl_eda/rewards.py`): scale-free `closeness`, `response`, `aocc`.
* **Algorithms**: PPO (`agent.py`), factored multi-head PPO (`factored_agent.py`),
  and torch-free bandit/baselines (`baselines.py`: `UCB1Bandit`, `RandomPolicy`,
  `FixedPolicy`).

The right theoretical frame for all of the below is **Dynamic Algorithm Configuration
(DAC)** — configuring an algorithm's choices *per step* as a contextual MDP (Adriaensen,
Biedenkapp, Shala, Awad et al., *Automated Dynamic Algorithm Configuration*, JAIR 75,
2022). `rl_eda` is already a DAC instance for EDAs; the proposals extend its MDP.

## 1. Richer action spaces

**1a. Restart as an action (ties to Problem P4).** Add an explicit **restart** action
(regenerate the population, keep the incumbent — exactly the restart component of P4)
and, in the factored space, a `restart ∈ {off, soft, full}` head. This is the standard
lever for escaping stagnation/multimodality: self-adjusting EAs detect stagnation and
restart/diversify (Rajabi & Witt, *Self-Adjusting Evolutionary Algorithms for Multimodal
Optimization*), and CMA-ES DAC controllers include restart/step-size resets (Shala et
al., *Learning Step-Size Adaptation in CMA-ES*, PPSN 2020). The `stagnation` and
`div_change` descriptors already present are the natural trigger signals. *Hook:* add a
restart recipe to `ActionMenu` and a `restart` head in `factored.py::HEAD_NAMES`, using
the P4 restart component; cross-reference `docs/restart_strategies.md`.

**1b. Larger / modular operator menu.** The 10-recipe menu is a small curated slice.
Move toward a **modular configuration space** where each EDA module (learner, sampler,
model operator, selection, replacement, local search) is chosen semi-independently — the
`ConfigX` approach (Guo et al., *ConfigX: Modular Configuration for Evolutionary
Algorithms via Multitask RL*, AAAI-25), which configures EA *modules* with one shared
policy. `rl_eda/factored.py` already points this way; extend `HEAD_NAMES` with heads for
`model_operator` (pipeline `MODEL_OPERATORS`), `local_search` (the P17 optimizers), and
`mutation`, reusing the `pateda.pipelines` grammar terminals so the RL action space and
the pipeline search space coincide.

**1c. Adaptive operator selection with credit assignment.** Frame operator choice as
**adaptive operator selection** with explicit credit assignment (a central theme of
Aleti & Moser, *A Systematic Literature Review of Adaptive Parameter Control Methods for
EAs*, ACM CSUR, and Karimi-Mamaghan et al., *Machine Learning at the Service of
Meta-heuristics*, EJOR 296, 2022). The existing `UCB1Bandit` is the contextless version;
promote it to a **contextual bandit** over the descriptor vector before committing to
full RL (cheaper, strong baseline).

## 2. Continuous / parameter actions

The factored space is currently all-discrete (`sel_ratio` is bucketised). Many EDA knobs
are naturally **continuous**, and DAC handles continuous actions directly:

* **Continuous heads (Box)** for `selection_ratio`, smoothing `alpha`, Boltzmann/weighting
  `beta`, MN-FDA dependency `threshold` (ties to P16), treewidth bound `k`, and
  population size. Add a hybrid **discrete-module + continuous-parameter** policy (a
  Gaussian/Beta head per continuous knob alongside the categorical module heads).
* **Step-size-style control.** Shala et al. learn a policy that outputs the CMA-ES
  **step size** each generation from a window of internal statistics — the direct
  template for continuously controlling an EDA's exploration parameters (mutation rate,
  smoothing, selection pressure) rather than picking from buckets.
* Parameter control taxonomy (deterministic / adaptive / self-adaptive) and *which*
  parameters matter is catalogued by Aleti & Moser — a checklist of continuous targets.

## 3. Better state descriptors (evolution descriptors)

Extend `rl_eda/descriptors.py` with signals the literature repeatedly finds predictive,
keeping the size/pop-invariance discipline:

* **Stagnation / convergence structure** beyond the current scalars: generations since
  last improvement (normalised), fitness-plateau length, and **population-collapse**
  indicators — the triggers self-adjusting/multimodal methods rely on (Rajabi & Witt).
* **Budget/context features**: fraction of evaluation budget used (have `budget`), plus
  *remaining* budget and a problem-context embedding (dimension, cardinality profile,
  instance id) so one policy generalises across instances — the contextual-MDP state of
  DAC (Adriaensen et al.) and the multitask features of ConfigX (Guo et al.).
* **Landscape / structure features**: cheap fitness-distance correlation, epistasis
  beyond `epistasis_mi` (higher-order MI), and model-structure descriptors (learned
  edge density, treewidth) — connecting the RL state to what the model is actually
  capturing.
* **History / recurrence**: feed a short window of past descriptors+actions or use a
  recurrent policy, so the agent sees *trends* (the step-size controllers of Shala et al.
  use a history window explicitly).

## 4. Suitable RL algorithms

Ordered from cheapest/most-robust to most-capable:

1. **Contextual bandits** over the descriptor vector — upgrade `UCB1Bandit`; strong,
   sample-efficient baseline for adaptive operator selection (Aleti & Moser).
2. **Tabular / shallow Q-learning** on discretised descriptors — the approach of Quevedo
   & Abdelatti, *Using Reinforcement Learning for Tuning Genetic Algorithms*; a simple,
   interpretable baseline already compatible with the discrete menu.
3. **PPO (current)** and **factored multi-head PPO** — keep as the workhorse; extend with
   the continuous heads of §2.
4. **DAC / guided-policy-search controllers** (Shala et al.; Adriaensen et al.) for
   continuous per-generation control with history-based state.
5. **Multitask / transfer & distributed RL** for *out-of-the-box* generalisation across
   problems and instances: ConfigX (Guo et al., multitask RL over modules) and de Lacerda
   et al., *Out-of-the-box parameter control … with distributed reinforcement learning*
   (Swarm Intelligence 17, 2023). This is the path to a single policy that configures
   EDAs on unseen problems without per-instance retraining.
6. **Model-based / surrogate-assisted RL** — learn a surrogate of generation outcomes to
   cut the (expensive) EDA rollouts, a recurring ML-for-metaheuristics theme
   (Karimi-Mamaghan et al.).

## 5. Reward design

Keep the scale-free rewards (`closeness`, `response`, `aocc`) — AOCC-style anytime
rewards are exactly the DAC objective (reward = normalised improvement per step,
Adriaensen et al.). Add optional **cost-aware** rewards that charge for evaluations /
wall-time so the policy learns to spend budget well (relevant once restart and local
search — which consume very different budgets — are actions; cf. the P7 evaluation
budget).

## 6. Concrete pateda hooks and suggested order

| Step | Change | Files | Papers |
|---|---|---|---|
| 1 | restart action + stagnation trigger | `actions.py`, `factored.py`; P4 restart component | Rajabi & Witt; Shala et al. |
| 2 | contextual bandit over descriptors | `baselines.py` | Aleti & Moser; Karimi-Mamaghan |
| 3 | continuous parameter heads (ratio, alpha, beta, threshold, k) | `factored.py`, `factored_agent.py` | Shala et al.; Adriaensen et al. |
| 4 | richer descriptors (remaining-budget, context embedding, history) | `descriptors.py` | Adriaensen et al.; Guo et al. |
| 5 | modular action space aligned with the pipeline grammar | `factored.py` ↔ `pateda.pipelines.grammar` | Guo et al. (ConfigX) |
| 6 | multitask/transfer training across instances | `train_factored.py` | Guo et al.; de Lacerda et al. |

All of this plugs into the unified `pateda.autoconfig` interface (the RL configurator is
`create_configurator("rl")`): richer actions/descriptors change what the wrapped policy
consumes and emits, not the façade.

## References

- H. Guo, Z. Ma, J. Chen, Y. Ma, Z. Cao, X. Zhang, Y.-J. Gong. *ConfigX: Modular
  Configuration for Evolutionary Algorithms via Multitask Reinforcement Learning.* AAAI-25.
- S. Adriaensen, A. Biedenkapp, G. Shala, N. Awad, et al. *Automated Dynamic Algorithm
  Configuration.* JAIR 75 (2022) 1633–1699.
- A. Aleti, I. Moser. *A Systematic Literature Review of Adaptive Parameter Control
  Methods for Evolutionary Algorithms.* ACM Computing Surveys.
- G. Shala, A. Biedenkapp, N. Awad, S. Adriaensen, M. Lindauer, F. Hutter. *Learning
  Step-Size Adaptation in CMA-ES.* PPSN XVI (2020).
- M. Karimi-Mamaghan, M. Mohammadi, P. Meyer, et al. *Machine learning at the service of
  meta-heuristics for solving combinatorial optimization problems: A state-of-the-art.*
  EJOR 296 (2022) 393–422.
- M. G. P. de Lacerda, F. B. de Lima Neto, T. B. Ludermir, H. Kuchen. *Out-of-the-box
  parameter control for evolutionary and swarm-based algorithms with distributed
  reinforcement learning.* Swarm Intelligence 17 (2023) 173–217.
- A. Rajabi, C. Witt. *Self-Adjusting Evolutionary Algorithms for Multimodal
  Optimization.* (Technical University of Denmark.)
- J. Quevedo, M. Abdelatti, et al. *Using Reinforcement Learning for Tuning Genetic
  Algorithms.* (University of Rhode Island.)
