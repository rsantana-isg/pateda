"""Instance generators for benchmark problems.

Command-line scripts that build and save benchmark instances.

Multi-objective models (:mod:`pateda.functions.discrete_binary.multiobjective`):

* ``generate_mnm_instances``   -- mNM (truncated-Walsh / Markov-network) model.
* ``generate_mnk_instances``   -- multi-objective NK landscapes (MNK).
* ``generate_mubqp_instances`` -- multi-objective UBQP, incl. hard instances.

Single-objective GOMEA-suite instances (Bouter, Thierens & Bosman, GECCO
Companion 2025):

* ``generate_maxcut_instances`` -- MaxCut-Full (Beta(100,1) weights) and
  MaxCut-Geo (floored Euclidean distances) weighted complete graphs.
* ``generate_nk_s1_instances``  -- NK-S1 (consecutive NK, shift 1) landscapes
  with the exact optimum computed by chain dynamic programming.

Each script follows pateda's cluster conventions: positional arguments with the
seed first, self-describing output filenames, and a printed configuration.
Generated files are written under ``functions/MultiObjective_Instances/`` and
can be re-loaded with the ``load`` methods / ``get_function`` helpers of the
corresponding model classes to obtain objective functions for testing pateda
algorithms.
"""

from pathlib import Path


def instances_dir(model: str = "") -> Path:
    """Return the packaged multi-objective instances directory.

    Args:
        model: optional sub-directory (``"mnm"``, ``"mnk"`` or ``"mubqp"``).
    """
    base = Path(__file__).resolve().parent.parent / "MultiObjective_Instances"
    return base / model if model else base
