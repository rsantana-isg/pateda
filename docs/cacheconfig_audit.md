# CacheConfig audit (Problem P12)

Audit of `CacheConfig` (`src/pateda/core/components.py`) and the `Cache` container
(`src/pateda/core/eda.py`), which store per-run information for later analysis. Scope:
correctness, flexibility and generality across diverse algorithm families; silent
failures; per-generation memory growth; time overhead. Part (b) — the added
memory-estimation + degradation safeguards — is summarised at the end.

## 1. What is cached, and where

`CacheConfig` is five booleans (MATEDA `[c1..c5]`). The **only** write site is the
per-generation block in `EDA.run` (`core/eda.py`), executed once per generation *after*
learning:

| Field (`CacheConfig`) | `Cache` list | Stored each gen | Copy? | Type |
|---|---|---|---|---|
| `cache_populations` | `populations` | `self.population.copy()` | deep (ndarray) | `ndarray (pop_size, n_vars)` |
| `cache_fitness` | `fitness_values` | `self.fitness.copy()` | deep (ndarray) | `ndarray (pop_size, n_obj)` |
| `cache_models` | `models` | `self.model` | **none (reference)** | **heterogeneous** (see §3) |
| `cache_statistics` | `statistics` | `custom_stats.copy()` | **shallow dict** | `dict` |
| `cache_selections` | `selected_populations` | `selected_pop.copy()` | deep (ndarray) | `ndarray (sel_size, n_vars)` |

Everything is **append-only, one entry per generation** — memory grows linearly with
`n_gen` for every enabled field (see §4).

## 2. Correctness

* **Array fields are correct.** `populations`, `fitness`, `selections` use `.copy()`, so
  later in-place changes to the live arrays do not corrupt the cache. Shapes are
  consistent; multi-objective fitness `(pop_size, n_obj)` is handled.
* **`cache_models` stores a reference, not a copy.** This is *currently* safe only
  because every `learn()` returns a **fresh** model object each generation (verified: no
  learner mutates a persistent `self.model` in place; `EDA` reassigns `self.model` every
  generation). It is an **undocumented invariant**: a future learner that reuses/mutates
  one model object in place would make every cached entry alias the same final state — a
  silent data-corruption bug. Flagged; the safeguards do not change the default (no
  copy), but the risk is now documented here and in the code.
* **`cache_statistics` uses a shallow `dict.copy()`.** If a `StatisticsMethod` returns
  values that are later mutated (arrays, live objects), the cached dict shares those
  references. Custom statistics that emit fresh values per call are fine; mutable/shared
  values are a latent aliasing bug.

## 3. Flexibility / generality across algorithm families

`Cache.models` is annotated `List[Model]`, but the objects actually stored are **not
uniformly `Model`**:

| Family | `learn()` returns | Cached `model` type | Analysis-ready? |
|---|---|---|---|
| UMDA / FDA / Markov chain | `FactorizedModel` | `FactorizedModel` | yes |
| Tree / MIMIC | `TreeModel` | `TreeModel` | yes |
| BN family (EBNA/BOA/LFDA, `JT_*`) | `BayesianNetworkModel` | `BayesianNetworkModel` | yes (`.structure`, `.parameters`) |
| MOA / Markov net | `MarkovNetworkModel` | `MarkovNetworkModel` | partial |
| Mixture of trees / gaussians | `TreeModel` / `MixtureModel` | mixture — `.parameters` is a **list of heterogeneous component dicts** | partial |
| Gaussian EDAs | `GaussianModel` | `GaussianModel` | yes |
| **`ModelLessEDA`** | **`population.copy()`** | **raw `ndarray (pop_size, n_vars)`** | **no** |
| Crossover/mutation-as-model | structural (linkage graph / interaction matrix passed via params) | structure object / `ndarray` | no (no CPDs) |

Consequences:

1. **Heterogeneous cache.** Code that consumes `cache.models` generically will meet
   `BayesianNetworkModel`, `MixtureModel`, plain `ndarray`, etc. In particular
   `knowledge_extraction/model_structure.py` does `np.asarray(source.structure)` — this
   **raises `AttributeError`** for a `ModelLessEDA` model (an ndarray has no `.structure`)
   or any non-structured model. So "cache the models, then analyse structure" silently
   assumes a structured-BN/factorized model and breaks for the model-less, crossover, and
   (partially) mixture families. This is a *generality* gap, not a crash in `run` itself
   (the cache write never inspects the object), so it surfaces only downstream.
2. **`ModelLessEDA` double-stores the population.** Its "model" *is* the selected
   population, so `cache_models=True` there costs roughly the same memory as
   `cache_populations=True`, storing an `(pop_size, n_vars)` array per generation — easy
   to overlook when budgeting memory.

## 4. Memory growth (the main risk)

Every enabled field grows **linearly with `n_gen`**. Order-of-magnitude per run (int8
genotypes, float64 fitness):

* `populations`: `n_gen · pop_size · n_vars` bytes — predictable.
* `fitness`: `n_gen · pop_size · n_obj · 8` — predictable.
* `selections`: `n_gen · sel_size · n_vars` — predictable (`sel_size ≈ ratio·pop_size`).
* `models`: **unpredictable and potentially dominant.** A tabular `FactorizedModel` /
  `BayesianNetworkModel` stores clique/CPD tables whose size is exponential in the family
  treewidth (`2^tw` — see `docs/BN_treewidth_phase012_results.md`); a dense unbounded BN
  at treewidth 20–30 is gigabytes *per generation*. Mixtures store `k` components. There
  was **no estimate, no warning, and no cap** — a long run with `cache_models=True` on a
  high-order model could exhaust memory with no prior signal. This is exactly the failure
  mode Problem P12 targets.

Worked example (before safeguards): `n_vars=625`, `pop_size=1000`, `n_gen=200`,
`cache_populations=True` ⇒ `200·1000·625·1 B ≈ 119 MB` (int8) just for populations;
add `cache_selections` and it roughly doubles; add `cache_models` on a dense BN and it is
unbounded.

## 5. Silent failures

* `cache_statistics=True` but `components.statistics is None` ⇒ the write is guarded by
  `... and self.components.statistics is not None`, so **nothing is cached and no warning
  is issued**. The user asked for statistics and silently got an empty list.
* Downstream `.structure` access on a non-structured cached model raises far from the
  cause (see §3.1).
* No signal when model memory explodes (§4).

## 6. Time overhead

Negligible relative to learning/evaluation. Per generation: a few `ndarray.copy()`
(O(pop·n_vars)) and O(1) reference appends. Profiling BN runs shows learning at 87–100%
of runtime (`docs/BN_variants_profiling_analysis.md`); caching copies are in the noise.
The only cost that matters is **memory retention** (§4), not CPU.

## 7. Safeguards added (part b)

Non-breaking additions to `CacheConfig` (defaults leave behaviour **identical**):

* **Memory estimation.** `CacheConfig.estimated_bytes(n_vars, pop_size, n_gen, …)` returns
  a per-field + total byte estimate for the predictable array fields (models flagged as
  a-priori unknown). `estimated_mb(...)` is the MB convenience form.
* **Opt-in limit + policy.** New optional fields: `memory_limit_mb` (soft cap; `None` ⇒
  no checks, the default), `cache_every` (store every k-th generation; `1` ⇒ every
  generation), `max_generations_cached` (hard cap on stored snapshots), and `on_exceed`
  ∈ `{"warn","sample","skip_models","raise"}`.
* **`prepare(...)` at run start.** `EDA.run` calls `cache_config.prepare(n_vars, pop_size,
  n_gen, …)`; when `memory_limit_mb` is set and the estimate exceeds it, it warns and
  degrades per `on_exceed`: `"warn"` (warn, proceed), `"sample"` (auto-raise `cache_every`
  to fit), `"skip_models"` (disable model caching), `"raise"` (raise `MemoryError`). It
  returns an adjusted copy; the user's object is untouched.
* **Runtime model probe.** Because model size is unknown a priori, when models are cached
  under an active limit the **first** model is measured (`_deep_sizeof`) and extrapolated
  to the stored-generation count; if it would breach the limit, a warning is issued and
  (per `on_exceed`) further model caching is skipped — preventing runaway growth even when
  the static estimate could not see it. Under an active limit the first model is also
  probed for picklability, warning once if the cache could not be saved to disk.
* **Statistics no-op warning.** `EDA.run` now warns once if `cache_statistics=True` while
  `components.statistics is None`, instead of silently caching nothing.

Defaults unchanged: with `memory_limit_mb=None`, `cache_every=1`,
`max_generations_cached=None`, the cache stores exactly what it did before, every
generation, with no warnings. Tests: `tests/test_cacheconfig.py`.
