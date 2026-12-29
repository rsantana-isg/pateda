"""Shared OpenMP thread-count resolution for the compiled kernels."""
import os

_UNSET = object()
_cached_cap = _UNSET


def _compute_cap() -> int:
    caps = []
    for var in ("OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK"):
        raw = os.environ.get(var, "").split(",")[0].strip()
        if raw.isdigit() and int(raw) > 0:
            caps.append(int(raw))
    return min(caps) if caps else 0


def reset_thread_cache() -> None:
    """Forget the cached environment cap.

    The cap is read from ``OMP_NUM_THREADS`` / ``SLURM_CPUS_PER_TASK`` once per
    process (compiled objectives call :func:`resolve_num_threads` for every
    evaluation, so re-reading the environment each time is measurable).  Call this
    after changing those variables at run time -- forked worker processes that pin
    their own thread count must do so (``PipelineMetaOptimizer`` does) -- and in tests.
    """
    global _cached_cap
    _cached_cap = _UNSET


def resolve_num_threads(requested: int = 0) -> int:
    """Number of OpenMP threads a kernel should use.

    ``requested > 0`` is honoured verbatim.  With ``requested <= 0`` the smallest of
    ``OMP_NUM_THREADS`` and ``SLURM_CPUS_PER_TASK`` (each when set to a positive
    integer) is returned, so jobs under SLURM never oversubscribe their allocation.
    ``0`` means "no cap set: let OpenMP choose" (all cores), which is the historical
    behaviour of the kernels.  The environment is read once per process; see
    :func:`reset_thread_cache`.
    """
    if requested and requested > 0:
        return int(requested)
    global _cached_cap
    cap = _cached_cap
    if cap is _UNSET:
        cap = _cached_cap = _compute_cap()
    return cap
