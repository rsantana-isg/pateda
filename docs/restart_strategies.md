# Restart strategies for pateda EDAs (Problem P4)

Restarts — regenerate the population and keep searching, rather than stop — are how
CMA-ES escapes stagnation and local optima on multimodal problems. pateda had none.
This note records (a) what was implemented and (b) concrete proposals for richer
restart schemes, grounded in `docs/papers_for_PROBLEMS/automatic_restarts/`.

## 1. What was implemented

A first-class **restart component** (`pateda.restart`), plugged into
`EDAComponents.restart` and checked by `EDA.run` **each generation, after the
statistics update and before selection**. When a strategy fires, the EDA:

1. regenerates a fresh population (`RestartStrategy.regenerate`), **injecting the
   incumbent best as one individual (k=1 elitism)** so the best solution is never
   lost;
2. evaluates it (through the P7 evaluation-budget counter, so restarts respect the
   budget);
3. drops the model (`self.model = None`) and resets the trigger;
4. **continues** — a restart is not a stop. The restart generations are recorded in
   `statistics.custom["restart_generations"]` and counted in `strategy.n_restarts`.

**Regeneration** reuses the partial-sampling idea (`sampling/partial.py`): a *full*
restart randomizes every locus; a *partial* (soft) restart keeps a random
`keep_fraction` of the incumbent's loci and randomizes the rest (a template-guided
restart that stays near the incumbent basin).

**Triggers** (all subclass `RestartStrategy`, so they share regeneration):

| Strategy | Fires when | Reuses |
|---|---|---|
| `StagnationRestart(patience, epsilon)` | best fitness has not improved for `patience` generations | the `NoImprovement` logic (as a resettable trigger, not a stop) |
| `ConvergenceRestart(tol, patience)` | population diversity < `tol` for `patience` gens | `population_diversity` from `convergence.py` |
| `ScheduledRestart(schedule, base)` | on a state-independent schedule: `fixed`, `doubling`, or `luby` | — |
| `CompositeRestart([...])` | any wrapped trigger fires (logical OR) | — |

Example (`examples/eda_restart_deceptive.py`): on a concatenated 4-bit deceptive
trap, UMDA + `StagnationRestart` beats no-restart UMDA in mean best fitness — the
restart draws escape the deceptive basin the univariate model converges to.

## 2. Restart schedules (grounded in the papers)

* **Fixed / criterion-based** — the baseline: restart every `k` generations, or on a
  stagnation / diversity criterion. Both implemented.
* **Doubling population (IPOP-style)** — Loshchilov, Schoenauer & Sebag,
  *Alternative Restart Strategies for CMA-ES* (PPSN 2012, arXiv:1207.0206) build on
  IPOP-CMA-ES (Auger & Hansen 2005): **double the population size at each restart**,
  and their alternative additionally **decreases the initial step-size** while
  doubling the population. The EDA analogue is a restart that *grows the population*
  (better global exploration each restart) and/or *resets exploration parameters*
  (smoothing α, selection pressure) — see §4. `ScheduledRestart(schedule="doubling")`
  already gives doubling *periods*; growing the *population* is the proposed
  extension.
* **Luby schedule** — the universal optimal restart schedule
  `1,1,2,1,1,2,4,…` (Luby, Sinclair & Zuckerman, *Optimal Speedup of Las Vegas
  Algorithms*, 1993), robust when the run-time distribution is unknown. Implemented
  as `ScheduledRestart(schedule="luby")` (with `pateda.restart.luby`).

## 3. Informed / structure-aware restarts (proposal)

`MSC-CMA-ES` (Nedanovski, Nenov et al., *Structure-Aware Restarts for CMA-ES via
Cyclic Nearest-Better Basin Discovery*, arXiv:2606.15830, 2026) chooses **where** to
restart using nearest-better clustering to discover and avoid already-explored
basins. The pateda analogue: keep an archive of past incumbents and bias
regeneration **away** from them — e.g. partial regeneration (`keep_fraction`) around
a *diverse* seed, or a Hamming-distance repulsion when drawing the new population.
This turns `regenerate` from memoryless-random into basin-aware, and pairs naturally
with the niching replacement already in pateda (`RestrictedTournamentReplacement`).

## 4. Parameter reset on restart (proposal)

Following Loshchilov et al. (reset step-size, grow population), a restart is a good
moment to **re-parameterise** the EDA, not just the population:

* grow `pop_size` (IPOP), or alternate small/large populations (BIPOP);
* reset smoothing `alpha` / selection ratio to more exploratory values, decaying
  again as the restart matures;
* change model complexity (e.g. raise the treewidth bound `k` of the `JT_*` family,
  or switch learner) so successive restarts try structurally different models.

These are additive: `regenerate` can return not just a population but a small
"config delta" the EDA applies on restart. (Left as a follow-up; the current
component regenerates the population only.)

## 5. Restart as an RL action (ties into P10)

The cleanest way to *decide when and how* to restart is to make it an **action** of
the RL controller (`rl_eda`), consistent with the auto-configuration façade from P10
(`pateda.autoconfig`) and the plan in `docs/Expanding_RL_Approaches.md` §1a:

* **Action.** Add a `restart ∈ {off, soft, full}` option to the discrete
  `ActionMenu` and a `restart` head to the factored `MultiDiscrete` space
  (`rl_eda/factored.py::HEAD_NAMES`), wired to this `RestartStrategy.regenerate`
  (`soft` = partial, `full` = full).
* **State.** The trigger signals are *already* in the 14 evolution descriptors —
  `stagnation`, `div_change`, `div_pop`, `best_improve` — so the policy can learn a
  data-driven restart criterion instead of a hand-set `patience`/`tol`.
* **Reward.** The scale-free `aocc`/`response` rewards already price anytime
  progress; add a small per-restart cost (restarts spend a full population of
  evaluations — cf. the P7 budget) so the policy learns to restart only when it
  pays off.
* **Integration.** Because restart is now an `EDAComponents.restart` component, the
  RL action simply toggles/parameterises it per generation — no change to the
  `AutoConfigurator` interface; the RL configurator (`create_configurator("rl")`)
  gains one more head.

## 6. Suggested order

1. (done) criterion + scheduled restarts as a component, wired into `EDA.run`.
2. IPOP-style **growing population** on restart (`ScheduledRestart`/`StagnationRestart`
   returning a `pop_size` delta). — Loshchilov et al.; Auger & Hansen.
3. **Restart-as-RL-action** (menu + factored head), trigger learned from the
   existing descriptors. — ties to P10 / `Expanding_RL_Approaches.md`.
4. **Basin-aware** regeneration (incumbent archive + Hamming repulsion). — MSC-CMA-ES.

## References

- I. Loshchilov, M. Schoenauer, M. Sebag. *Alternative Restart Strategies for
  CMA-ES.* PPSN XII (2012), arXiv:1207.0206.
- D. Nedanovski, S. Nenov, et al. *MSC-CMA-ES: Structure-Aware Restarts for CMA-ES
  via Cyclic Nearest-Better Basin Discovery.* arXiv:2606.15830 (2026).
- A. Auger, N. Hansen. *A Restart CMA Evolution Strategy with Increasing Population
  Size (IPOP-CMA-ES).* CEC 2005. (context for the doubling-population schedule.)
- M. Luby, A. Sinclair, D. Zuckerman. *Optimal Speedup of Las Vegas Algorithms.*
  Information Processing Letters 47 (1993). (the Luby restart schedule.)
