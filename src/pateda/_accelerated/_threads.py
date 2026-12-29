"""Shared OpenMP thread-count resolution for the compiled kernels."""
import os


def resolve_num_threads(requested: int = 0) -> int:
    """Number of OpenMP threads a kernel should use.

    ``requested > 0`` is honoured verbatim.  With ``requested <= 0`` the smallest of
    ``OMP_NUM_THREADS`` and ``SLURM_CPUS_PER_TASK`` (each when set to a positive
    integer) is returned, so jobs under SLURM never oversubscribe their allocation.
    ``0`` means "no cap set: let OpenMP choose" (all cores), which is the historical
    behaviour of the kernels.
    """
    if requested and requested > 0:
        return int(requested)
    caps = []
    for var in ("OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK"):
        raw = os.environ.get(var, "").split(",")[0].strip()
        if raw.isdigit() and int(raw) > 0:
            caps.append(int(raw))
    return min(caps) if caps else 0
