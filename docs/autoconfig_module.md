# Automatic-configuration module (`pateda.autoconfig`) — design (Problem P10)

pateda already had two methods that *automatically configure* an EDA, but they lived
in unrelated places with different calling conventions:

* **Pipeline meta-search** — `pateda.pipelines` (`grammar.py`, `meta_optimizer.py`,
  `model_operators.py`): an **offline / static** NSGA-II search over combinations of
  EDA components, returning the best pipeline(s).
* **RL operator control** — `rl_eda` (`env.py`, `actions.py`, `agent.py`,
  `descriptors.py`, `rewards.py`, `factored*.py`, `train*.py`): an **online / dynamic**
  policy that picks an operator recipe *each generation* from the search state.

`pateda.autoconfig` groups them behind one small interface so they can be discovered
and used the same way, and so future methods (irace-style tuning, Bayesian
optimisation of configs, bandits) slot in without restructuring.

## Decision: a new `src/pateda/autoconfig/` that *wraps*, not a reorg of `pipelines/`

We add `src/pateda/autoconfig/` and **wrap** the existing code rather than moving it.
Reasons:

1. **No public-API churn.** `pateda.pipelines` and `rl_eda` keep their exact public
   APIs (verified by importing every existing entry point in `tests/test_autoconfig.py`).
   Nothing is moved, so no compatibility shims are needed.
2. **Dependency direction is preserved.** `rl_eda` is a *separate top-level package*
   that depends on `pateda` **and** on heavy optional libraries (`torch`,
   `gymnasium`); its own header states it "is NOT part of the pateda source and adds
   no dependencies to it." Reorganising it into `src/pateda/` would invert that and
   make torch a pateda dependency. Instead, `pateda.autoconfig` registers the RL
   method **lazily** (a factory that imports `rl_eda.autoconfig_adapter` only when the
   configurator is actually created), so `import pateda.autoconfig` never imports
   torch/gymnasium/rl_eda. The RL adapter class lives in `rl_eda/autoconfig_adapter.py`
   and imports the base from `pateda.autoconfig` — the allowed direction.

## The abstraction

`AutoConfigurator` (`autoconfig/base.py`) — a deliberately small façade:

| method | static (pipeline) | dynamic (RL) |
|---|---|---|
| `configure(**kwargs)` | run the offline meta-search | build / load / train the per-generation policy |
| `step(observation=None)` | return the single best configuration (ignores `observation`) | return the action/recipe for the current search-state `observation` |
| `report()` | Pareto-front summary | policy / training summary |
| `is_dynamic` | `False` | `True` |

`best_configuration()` is a convenience (`step(None)`): the best pipeline spec
(static) or the policy handle (dynamic).

## Registry

`autoconfig/registry.py` is a name → factory table:

* `register_configurator(name, factory, *, kind, description, requires=())`
* `list_configurators(available_only=False)`, `get_configurator_info(name)`
* `create_configurator(name, *args, **kwargs)` — checks that a method's `requires`
  modules are importable and raises a **clear** `ImportError` otherwise (so a missing
  torch gives a helpful message, not a cryptic traceback).

Registered out of the box: `"pipeline"` (eager, `PipelineAutoConfigurator`) and
`"rl"` (lazy, `rl_eda.autoconfig_adapter:RLAutoConfigurator`,
`requires=("torch","gymnasium","rl_eda")`).

## Adapters (wrappers, no logic rewritten)

* `PipelineAutoConfigurator` (`autoconfig/pipeline_configurator.py`) — `configure()`
  runs `PipelineMetaOptimizer(problem, **kw).optimize()`; `best_configuration()` is
  `MetaResult.best_quality.spec`; `report()` summarises the Pareto front.
* `RLAutoConfigurator` (`rl_eda/autoconfig_adapter.py`) — wraps an `rl_eda` policy +
  `ActionMenu`. `configure()` obtains a policy: a torch-free baseline (`ucb1` bandit /
  `random` / `fixed`), a supplied policy, or a freshly trained PPO (`train=True`).
  `step(observation, last_reward)` calls `policy.act(...)`; `observe_reward()` feeds
  online/bandit updates; `recipe(i)` resolves an action index to its menu entry.

## Adding a new method later

Implement an `AutoConfigurator` subclass (set `name`/`kind`/`description`, implement
`configure`/`step`/`report`) and `register_configurator(...)`. Nothing else changes.
See `docs/Expanding_RL_Approaches.md` for concrete directions on growing the RL
method's action set and state descriptors.
