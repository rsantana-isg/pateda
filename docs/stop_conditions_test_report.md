# Stopping Conditions Test Report

## 1. Overview and Inventory

An exhaustive test suite was created in [`tests/test_stop_conditions.py`](file:///home/roberto/Dropbox/Pending_Papers/N33_PATEDA/github/pateda/tests/test_stop_conditions.py) to test all stopping conditions present in `pateda`:

1. **`MaxGenerations`** ([`src/pateda/stop_conditions/max_generations.py`](file:///home/roberto/Dropbox/Pending_Papers/N33_PATEDA/github/pateda/src/pateda/stop_conditions/max_generations.py))
2. **`MaxGenerationsOrOptimum`** ([`src/pateda/stop_conditions/max_generations_or_optimum.py`](file:///home/roberto/Dropbox/Pending_Papers/N33_PATEDA/github/pateda/src/pateda/stop_conditions/max_generations_or_optimum.py))
3. **`NoImprovement`** ([`src/pateda/stop_conditions/no_improvement.py`](file:///home/roberto/Dropbox/Pending_Papers/N33_PATEDA/github/pateda/src/pateda/stop_conditions/no_improvement.py))
4. **`PopulationConvergence`** ([`src/pateda/stop_conditions/convergence.py`](file:///home/roberto/Dropbox/Pending_Papers/N33_PATEDA/github/pateda/src/pateda/stop_conditions/convergence.py))
5. **`CompositeStop`** ([`src/pateda/stop_conditions/composite.py`](file:///home/roberto/Dropbox/Pending_Papers/N33_PATEDA/github/pateda/src/pateda/stop_conditions/composite.py))
6. **`MaxEvaluations`** ([`src/pateda/stop_conditions/max_evaluations.py`](file:///home/roberto/Dropbox/Pending_Papers/N33_PATEDA/github/pateda/src/pateda/stop_conditions/max_evaluations.py))

---

## 2. Summary of Test Coverage

All 6 stopping conditions were tested across boundary conditions, state resets, combination semantics (`mode="any"` and `mode="all"`), and integration within active EDA runs (`UMDA` on `OneMax`).

| Test Suite | Total Tests | Status | Key Aspects Verified |
| :--- | :---: | :---: | :--- |
| `TestMaxGenerations` | 4 | PASSED | Gen 0, exact cap boundary, post-cap, state reset, EDA run |
| `TestMaxGenerationsOrOptimum` | 5 | PASSED | Gen cap, exact optimum reach, tolerance, MO aggregation, EDA run |
| `TestMaxGenerationsOrOptimum` (Overshoot) | 1 | **XFAIL** | Overshoot behavior (`best_fitness > optimal_fitness`) |
| `TestNoImprovement` | 6 | PASSED | Stagnation stall counting, stall reset on improvement, epsilon boundary, max_gen cap, state reset, EDA run |
| `TestPopulationConvergence` | 5 | PASSED | Discrete/continuous diversity calculations, patience stall, reset, EDA run |
| `TestCompositeStop` | 6 | PASSED | Logical OR (`any`), Logical AND (`all`), no short-circuit statefulness, reset propagation, invalid input validation, EDA run |
| `TestMaxEvaluations` | 5 | PASSED | Parameter checking, hard cap in `_EvaluationTracker`, budget extraction in `find_evaluation_budget`, exact evaluation budget EDA run |

---

## 3. Discovered Bugs and Ambiguities

### 3.1. `MaxGenerationsOrOptimum` Fitness Overshoot Bug
- **Location**: `src/pateda/stop_conditions/max_generations_or_optimum.py:76`
- **Description**: The optimum check uses an absolute difference:
  ```python
  if abs(best_fitness - self.optimal_fitness) < OPTIMUM_TOLERANCE:
      return True
  ```
  If `best_fitness` exceeds `optimal_fitness` (e.g. `best_fitness = 10.5` when target `optimal_fitness = 10.0`), `abs(10.5 - 10.0) = 0.5 >= 1e-6`, causing `should_stop` to return `False`. This contradicts the docstring which states `True if generation >= max_gen OR best fitness >= optimal_fitness`.
- **Test Status**: Marked with `@pytest.mark.xfail` in `TestMaxGenerationsOrOptimum::test_optimum_overshoot_failure`.
- **Proposed Fix**:
  ```python
  if best_fitness >= self.optimal_fitness - OPTIMUM_TOLERANCE:
      return True
  ```

### 3.2. `MaxGenerationsOrOptimum` Minimization Assumption
- **Location**: `src/pateda/stop_conditions/max_generations_or_optimum.py:67-73`
- **Description**: `MaxGenerationsOrOptimum` extracts the best fitness using `np.max(fitness)`, assuming maximization problems. On minimization problems, `np.max(fitness)` selects the worst individual in the population.
- **Proposed Fix**: Add an optional parameter `minimize: bool = False` or `sense: str = "max"` to `MaxGenerationsOrOptimum`.

### 3.3. `NoImprovement` Epsilon Boundary Semantics
- **Location**: `src/pateda/stop_conditions/no_improvement.py:67`
- **Description**: The improvement test uses strict inequality:
  ```python
  if self._best is None or current > self._best + self.epsilon:
  ```
  If `current == self._best + self.epsilon` exactly, it evaluates to `False` and counts as stagnation.
- **Proposed Fix**: Document that improvements must strictly exceed `epsilon` (or change to `>=` if exact boundary improvement should count).

### 3.4. `MaxEvaluations` Standalone vs. `EDA.run()` Execution Context
- **Location**: `src/pateda/stop_conditions/max_evaluations.py:144-147`
- **Description**: `MaxEvaluations.should_stop` relies on `params.get("n_evaluations")`. When called outside of `EDA.run()` without passing `n_evaluations`, it returns `False`. In `EDA.run()`, mid-generation evaluation caps are strictly enforced by `_EvaluationTracker`.
- **Proposed Fix**: Explicitly document this design in user guides so callers testing `MaxEvaluations` directly know to pass `n_evaluations=...` in `params`.

---

## 4. Verification

Run the test suite using:
```bash
pytest tests/test_stop_conditions.py
```
Expected output: `31 passed, 1 xfailed`.
