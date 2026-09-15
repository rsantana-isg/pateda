"""
Quantum-gate braid-approximation benchmark.

The *benchmark* layer on top of the braid solver in
:mod:`pateda.functions.discrete_non_binary.problems.braid`.  It packages the
quasiparticle-braid approximation of quantum gates as named instances, created,
loaded and turned into EDA objective functions with the same convention used for
the Ising and MAX-SAT benchmarks
(``make_*``/``load_*_benchmark_instance``/``create_*_objective_function`` plus a
known-optima dictionary).

Problem
-------
A target gate ``T`` is approximated by an ordered product of ``n`` elementary
braid matrices (Burrello, Mussardo & Wan, *New J. Phys.* 13, 025023, 2011).  A
solution is an **integer vector of length ``n`` with cardinality ``2k``**, where
``k`` is the number of base braid generators: each variable selects one of the
``k`` generators or their ``k`` inverses.

**Default objective -- prefix-minimum error.**  The recommended objective is
``1 / (1 + min_i eps_i)`` where ``eps_i`` is the error of the product of the
first ``i`` matrices: the sequence is scored on its *best truncation*.  The
a-posteriori function :func:`~...braid.best_prefix_length` recovers the smallest
``i`` realising that error, i.e.\\ the sub-braid actually used.  This differs
from the length-penalised ``lam > 0`` fitness (which scores the *full* product
and merely rewards a short effective length).

Target families (avoiding mutual overlap)
-----------------------------------------
* ``icosahedral`` -- the 60 elements of the icosahedral group (index 0 = identity).
  The Pauli gates lie inside it: ``X = ICO_30``, ``Y = ICO_35``, ``Z = ICO_25``
  (see :data:`ICOSAHEDRAL_GATE_INDICES`), so they are *not* duplicated in ``gate``.
* ``gate``   -- ``H, S, T, SX`` (Hadamard, phase, pi/8, sqrt(NOT)); none is an
  icosahedral element, so this family adds only genuinely new targets.
* ``cubic``  -- the 24 elements of the octahedral (cubic) rotation group, the
  other large finite SU(2) subgroup used for hashing (Burrello et al., Sec. 3.3).
* ``random`` -- Haar-random SU(2) targets (the arbitrary-gate mode of the
  reference ``main.cc``); ``index`` seeds the draw.
* ``twoqubit`` -- 4x4 entangling targets ``CNOT, CZ, SWAP, iSWAP`` (SU(4)).

Generator sets (name -> ``2k`` elementary matrices)
--------------------------------------------------
* ``fibonacci``   -- Fibonacci-anyon braidings ``sigma_1, sigma_2`` (k=2).
* ``weave``       -- Fibonacci *weaves* ``sigma_1^2, sigma_2^2`` (k=2).
* ``ising``       -- Ising-anyon braids (single-qubit Clifford: H, S but not T).
* ``meta_v3_113`` / ``meta_v3_131`` / ``meta_v1_133`` -- metaplectic-anyon EBMs.
* ``su4_fibonacci`` -- two-qubit generators (single-qubit Fibonacci braids on
  each qubit + a CZ entangler), for the ``twoqubit`` family.

Instance names (mirroring ``SG_<n>_<inst>`` for Ising):

    ``ICO_<index>_n<n>``      ``GATE_<name>_n<n>``   ``CUBIC_<index>_n<n>``
    ``RAND_<seed>_n<n>``      ``TQ_<name>_n<n>``
    optionally suffixed ``_g<generator_set>`` to override the default basis, e.g.
    ``GATE_H_n30_gmeta_v3_131``.

References
----------
- M. Burrello, G. Mussardo and X. Wan (2011). "Topological quantum gate
  construction by iterative pseudogroup hashing." New J. Phys. 13, 025023.
- M. Burrello, H. Xu, G. Mussardo and X. Wan (2010). "Topological quantum
  hashing with the icosahedral group." Phys. Rev. Lett. 104, 160502.
- N. E. Bonesteel, L. Hormozi, G. Zikos and S. H. Simon (2005). "Braid
  topologies for quantum computation." Phys. Rev. Lett. 95, 140503. (weaves,
  two-qubit gates)
- L. Hormozi, G. Zikos, N. E. Bonesteel and S. H. Simon (2007). "Topological
  quantum compiling." Phys. Rev. B 75, 165310. (two-qubit / CNOT by braiding)
- C. Nayak, S. H. Simon, A. Stern, M. Freedman and S. Das Sarma (2008).
  "Non-Abelian anyons and topological quantum computation." Rev. Mod. Phys. 80,
  1083. (Ising-anyon braid matrices)
- J. Long, J. Zhong and L. Meng (2025). "Topological quantum compilation of
  metaplectic anyons based on the genetic optimized algorithms." Phys. Rev. A
  112, 022421.  (metaplectic EBMs, Sec. II)
- R. B. McDonald and H. G. Katzgraber (2013). "Genetic braid optimization."
  Phys. Rev. B 87, 054414.  (fitness ``1/(1+eps)``)
"""

from typing import Callable, Dict, List, Optional, Tuple, Union
import re

import numpy as np

from pateda.functions.discrete_non_binary.problems.braid import (
    BraidProblem,
    fibonacci_anyon_generators,
    default_inverse_index,
    su2_from_axis_angle,
    load_icosahedral_targets,
    load_anyon_generators,
    create_braid_objective_function,
    create_braid_min_error_objective_function,
)

# =========================================================================== #
# Generator sets: name -> callable returning the 2k elementary matrices
# (k base generators followed by their k inverses; cardinality 2k)
# =========================================================================== #

def fibonacci_weave_generators() -> List[np.ndarray]:
    """Fibonacci *weave* generators ``[sigma_1^2, sigma_2^2, sigma_1^-2, sigma_2^-2]``.

    Weaves move a single quasiparticle around the others; the elementary weave
    operations are the squares of the braid generators (Bonesteel et al. 2005;
    Burrello et al. 2011, Sec. 2).  ``k = 2`` -> cardinality 4.
    """
    s1, s2, _, _ = fibonacci_anyon_generators()
    w1, w2 = s1 @ s1, s2 @ s2
    return [w1, w2, w1.conj().T, w2.conj().T]


def ising_anyon_generators() -> List[np.ndarray]:
    """Single-qubit Ising-anyon braid generators ``[b1, b2, b1^-1, b2^-1]``.

    For four Ising anyons encoding one qubit the elementary braids are
    ``b1 = e^{-i pi/8} diag(1, i)`` and ``b2 = (1/sqrt2)[[1,-i],[-i,1]]`` (Nayak
    et al. 2008).  They generate the single-qubit Clifford group -- enough for
    ``H`` and ``S`` but **not** ``T`` -- which makes this a useful limited-reach
    generator set.  ``k = 2`` -> cardinality 4.
    """
    b1 = np.exp(-1j * np.pi / 8.0) * np.diag([1.0, 1j]).astype(complex)
    b2 = (1.0 / np.sqrt(2.0)) * np.array([[1.0, -1j], [-1j, 1.0]], dtype=complex)
    return [b1, b2, b1.conj().T, b2.conj().T]


# Metaplectic-anyon one-qubit EBMs (Long, Zhong & Meng 2025, Sec. II).
# Each model has sigma_1^(3) = diag(a, b) and a symmetric sigma_2^(3) built from
# a phase pair (c, d); verified unitary.
_META_MODELS = {
    #                sigma1 diag (a, b)          sigma2 phase pair (c, d)
    "meta_v3_113": ((np.pi / 4, np.pi / 12),     (np.pi / 12, np.pi / 4)),
    "meta_v3_131": ((7 * np.pi / 12, np.pi / 4), (7 * np.pi / 12, np.pi / 4)),
    "meta_v1_133": ((7 * np.pi / 12, np.pi / 4), (-np.pi / 4, -11 * np.pi / 12)),
}


def metaplectic_generators(model: str) -> List[np.ndarray]:
    """Metaplectic-anyon single-qubit EBMs ``[sigma1, sigma2, sigma1^-1, sigma2^-1]``.

    ``model`` in ``{"meta_v3_113", "meta_v3_131", "meta_v1_133"}`` selects one of
    the three qubit models of Long, Zhong & Meng (2025).  ``k = 2`` -> card 4.
    """
    if model not in _META_MODELS:
        raise ValueError(f"unknown metaplectic model {model!r}; "
                         f"available: {sorted(_META_MODELS)}")
    (ta, tb), (tc, td) = _META_MODELS[model]
    a, b, c, d = np.exp(1j * ta), np.exp(1j * tb), np.exp(1j * tc), np.exp(1j * td)
    r2 = np.sqrt(2.0)
    s1 = np.diag([a, b]).astype(complex)
    s2 = (1.0 / 3.0) * np.array([[2 * c + d, r2 * (d - c)],
                                 [r2 * (d - c), c + 2 * d]], dtype=complex)
    return [s1, s2, s1.conj().T, s2.conj().T]


def su4_fibonacci_generators() -> List[np.ndarray]:
    """Two-qubit (SU(4)) generator set: single-qubit Fibonacci braids on each
    qubit plus a CZ entangler; ``[.. , .. inverses ..]`` with ``k = 5`` ->
    cardinality 10.

    This is an *effective* universal two-qubit set (single-qubit topological
    braids are dense in SU(2) on each qubit, and CZ supplies entanglement), used
    to benchmark two-qubit-gate approximation.  It is not the exact six-anyon
    Fibonacci braid group; faithful two-qubit anyonic braids are constructed by
    weaving one qubit's anyons through another (Bonesteel et al. 2005; Hormozi et
    al. 2007).
    """
    s1, s2, s1i, s2i = fibonacci_anyon_generators()
    I2 = np.eye(2, dtype=complex)
    CZ = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)   # self-inverse entangler
    base = [np.kron(s1, I2), np.kron(s2, I2),
            np.kron(I2, s1), np.kron(I2, s2), CZ]
    inv = [np.kron(s1i, I2), np.kron(s2i, I2),
           np.kron(I2, s1i), np.kron(I2, s2i), CZ]
    return base + inv


GENERATOR_SETS: Dict[str, Callable[[], List[np.ndarray]]] = {
    "fibonacci": fibonacci_anyon_generators,       # k=2, dim 2
    "weave": fibonacci_weave_generators,           # k=2, dim 2
    "ising": ising_anyon_generators,               # k=2, dim 2
    "meta_v3_113": lambda: metaplectic_generators("meta_v3_113"),
    "meta_v3_131": lambda: metaplectic_generators("meta_v3_131"),
    "meta_v1_133": lambda: metaplectic_generators("meta_v1_133"),
    "su4_fibonacci": su4_fibonacci_generators,     # k=5, dim 4
}


def _generator_matrices(generator_set: str,
                        instances_dir: Optional[str] = None) -> List[np.ndarray]:
    if generator_set not in GENERATOR_SETS:
        raise ValueError(f"unknown generator_set {generator_set!r}; "
                         f"available: {sorted(GENERATOR_SETS)}")
    if generator_set == "fibonacci":                # use packaged copy if present
        return [g for g in load_anyon_generators(instances_dir)]
    return GENERATOR_SETS[generator_set]()


def generator_set_cardinality(generator_set: str = "fibonacci") -> int:
    """Cardinality ``2k`` of an elementary-matrix set (``k`` base generators)."""
    return len(_generator_matrices(generator_set))


def generator_set_dim(generator_set: str = "fibonacci") -> int:
    """Matrix dimension of a generator set (2 for single-qubit, 4 for two-qubit)."""
    return _generator_matrices(generator_set)[0].shape[0]


# =========================================================================== #
# Target families
# =========================================================================== #
N_ICOSAHEDRAL = 60

# The Pauli gates are icosahedral elements (2-fold rotations); their indices, so
# they can be optimised via the corresponding ``ICO_*`` instances rather than
# duplicated in the ``gate`` family.
ICOSAHEDRAL_GATE_INDICES = {"Z": 25, "X": 30, "Y": 35}

# Standard single-qubit gates that are NOT in the icosahedral group.
NAMED_GATES: Dict[str, Tuple[float, float, float, float]] = {
    "H":  (1.0, 0.0, 1.0, np.pi),        # Hadamard   (pi about x+z)
    "S":  (0.0, 0.0, 1.0, np.pi / 2.0),  # phase gate (pi/2 about z)
    "T":  (0.0, 0.0, 1.0, np.pi / 4.0),  # pi/8 gate  (pi/4 about z)
    "SX": (1.0, 0.0, 0.0, np.pi / 2.0),  # sqrt(NOT)  (pi/2 about x)
}


def named_gate_target(name: str) -> np.ndarray:
    """SU(2) matrix of a standard named single-qubit gate (see :data:`NAMED_GATES`)."""
    key = name.upper()
    if key not in NAMED_GATES:
        raise ValueError(f"unknown gate {name!r}; available: {sorted(NAMED_GATES)}"
                         f" (Pauli X/Y/Z are icosahedral elements "
                         f"{ICOSAHEDRAL_GATE_INDICES})")
    return su2_from_axis_angle(*NAMED_GATES[key])


def _octahedral_axis_angles() -> List[Tuple[float, float, float, float]]:
    """Axis/angle specs of the 24 octahedral (cubic) rotation-group elements."""
    specs: List[Tuple[float, float, float, float]] = [(0.0, 0.0, 1.0, 0.0)]  # e
    for ax in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:           # 4-fold axes
        specs += [(*ax, np.pi / 2), (*ax, -np.pi / 2), (*ax, np.pi)]
    for ax in [(1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]:  # 3-fold body diag
        specs += [(*ax, 2 * np.pi / 3), (*ax, -2 * np.pi / 3)]
    for ax in [(1, 1, 0), (1, -1, 0), (1, 0, 1),
               (1, 0, -1), (0, 1, 1), (0, 1, -1)]:          # 2-fold edges
        specs.append((*ax, np.pi))
    return specs


def octahedral_group() -> List[np.ndarray]:
    """The 24 SU(2) matrices of the octahedral (cubic) rotation group."""
    return [su2_from_axis_angle(*s) for s in _octahedral_axis_angles()]


def haar_su2(seed: Optional[int] = None) -> np.ndarray:
    """A Haar-random SU(2) matrix (uniform unit quaternion)."""
    rng = np.random.default_rng(seed)
    w, x, y, z = rng.normal(size=4)
    q = np.array([w, x, y, z]) / np.sqrt(w * w + x * x + y * y + z * z)
    a = complex(q[0], q[3])
    b = complex(q[1], q[2])
    return np.array([[a, b], [-np.conj(b), np.conj(a)]], dtype=complex)


_TWO_QUBIT_GATES: Dict[str, np.ndarray] = {
    "CNOT": np.array([[1, 0, 0, 0], [0, 1, 0, 0],
                      [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex),
    "CZ": np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex),
    "SWAP": np.array([[1, 0, 0, 0], [0, 0, 1, 0],
                      [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex),
    "ISWAP": np.array([[1, 0, 0, 0], [0, 0, 1j, 0],
                       [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex),
}


def two_qubit_target(name: str) -> np.ndarray:
    """4x4 matrix of a named two-qubit gate (``CNOT, CZ, SWAP, iSWAP``)."""
    key = name.upper()
    if key not in _TWO_QUBIT_GATES:
        raise ValueError(f"unknown two-qubit gate {name!r}; available: "
                         f"{sorted(_TWO_QUBIT_GATES)}")
    return _TWO_QUBIT_GATES[key]


# family -> (dimension, default generator set, target dtype: 'int' or 'name')
_FAMILY_INFO = {
    "icosahedral": (2, "fibonacci", "int"),
    "gate":        (2, "fibonacci", "name"),
    "cubic":       (2, "fibonacci", "int"),
    "random":      (2, "fibonacci", "int"),
    "twoqubit":    (4, "su4_fibonacci", "name"),
}
_FAMILY_TAG = {"ICO": "icosahedral", "GATE": "gate", "CUBIC": "cubic",
               "RAND": "random", "TQ": "twoqubit"}
_TAG_FAMILY = {v: k for k, v in _FAMILY_TAG.items()}


def _family_target(family: str, index: Union[int, str],
                   instances_dir: Optional[str] = None) -> Tuple[np.ndarray, str]:
    """Return ``(target_matrix, id_string)`` for a family instance index."""
    if family == "icosahedral":
        idx = int(index)
        if not 0 <= idx < N_ICOSAHEDRAL:
            raise ValueError(f"icosahedral index must be in [0, {N_ICOSAHEDRAL-1}]")
        return load_icosahedral_targets(instances_dir)[idx], str(idx)
    if family == "cubic":
        idx = int(index)
        if not 0 <= idx < 24:
            raise ValueError("cubic index must be in [0, 23]")
        return octahedral_group()[idx], str(idx)
    if family == "random":
        seed = int(index)
        return haar_su2(seed), str(seed)
    if family == "gate":
        return named_gate_target(str(index)), str(index).upper()
    if family == "twoqubit":
        return two_qubit_target(str(index)), str(index).upper()
    raise ValueError(f"unknown family {family!r}; available: {sorted(_FAMILY_INFO)}")


# =========================================================================== #
# Known optima
# =========================================================================== #
# The achievable optimum of a finite-length braid approximation is generally
# unknown (targets are not exactly representable by a finite product), exactly
# like the unsolved Ising / MAX-SAT instances.  The single exception is the
# identity.  Fitness is in all cases bounded above by 1 (zero error).
FITNESS_UPPER_BOUND = 1.0


def _known_optimum(family: str, index: Union[int, str]) -> Union[float, str]:
    if family == "icosahedral" and int(index) == 0:
        return 1.0
    return "Unknown"


# =========================================================================== #
# Building / loading instances
# =========================================================================== #
def make_braid_benchmark(index: Union[int, str], n: int,
                         family: str = "icosahedral",
                         generator_set: Optional[str] = None,
                         instances_dir: Optional[str] = None,
                         name: Optional[str] = None) -> BraidProblem:
    """Produce a braid-approximation instance to be optimised by an EDA.

    Given the instance ``index`` and braid length ``n``, returns a
    :class:`BraidProblem` whose ``min_error_fitness`` (default objective) or
    ``fitness`` an EDA maximises.  Solutions are integer vectors of length ``n``
    with cardinality ``2k = len(problem.generators)``.

    Args:
        index: icosahedral / cubic element index, Haar seed (``family="random"``),
            or gate name (``family in {"gate","twoqubit"}``).
        n: number of braid matrices (dimensionality / number of variables).
        family: one of ``icosahedral, gate, cubic, random, twoqubit``.
        generator_set: base generator set; defaults to the family's natural set
            (``fibonacci`` for single-qubit families, ``su4_fibonacci`` for
            ``twoqubit``).  Must match the target dimension.
        instances_dir: optional directory for packaged icosahedral data.
        name: optional problem-name override.
    """
    if family not in _FAMILY_INFO:
        raise ValueError(f"unknown family {family!r}; available: {sorted(_FAMILY_INFO)}")
    dim, default_gs, _ = _FAMILY_INFO[family]
    gs = generator_set or default_gs
    gens = _generator_matrices(gs, instances_dir)
    if gens[0].shape[0] != dim:
        raise ValueError(f"generator_set {gs!r} has dimension {gens[0].shape[0]} "
                         f"but family {family!r} targets are {dim}x{dim}")
    target, id_str = _family_target(family, index, instances_dir)
    default_name = f"{_TAG_FAMILY[family]}_{id_str}_n{n}"
    if gs != default_gs:
        default_name += f"_g{gs}"
    return BraidProblem(gens, target, n_matrices=n,
                        inverse_index=default_inverse_index(len(gens)),
                        name=name or default_name)


_NAME_RE = re.compile(
    r"^(?P<fam>ICO|GATE|CUBIC|RAND|TQ)_(?P<id>.+?)_n(?P<n>\d+)"
    r"(?:_g(?P<gs>[A-Za-z0-9_]+))?$")


def parse_braid_instance_name(instance_name: str
                              ) -> Tuple[str, Union[int, str], int, Optional[str]]:
    """Parse an instance name into ``(family, index, n, generator_set)``.

    Accepts ``ICO_<idx>_n<n>``, ``GATE_<name>_n<n>``, ``CUBIC_<idx>_n<n>``,
    ``RAND_<seed>_n<n>``, ``TQ_<name>_n<n>``, each optionally suffixed
    ``_g<generator_set>``.  ``index`` is an int for icosahedral/cubic/random and
    a name string for gate/twoqubit; ``generator_set`` is ``None`` when default.
    """
    m = _NAME_RE.match(instance_name)
    if not m:
        raise ValueError(
            f"invalid braid instance name {instance_name!r}; expected e.g. "
            "'ICO_37_n24', 'GATE_H_n32', 'CUBIC_5_n24', 'RAND_1_n24', "
            "'TQ_CNOT_n40' (optionally '..._g<generator_set>')")
    family = _FAMILY_TAG[m["fam"]]
    idx: Union[int, str] = int(m["id"]) if family in (
        "icosahedral", "cubic", "random") else m["id"]
    return family, idx, int(m["n"]), m["gs"]


def load_braid_benchmark_instance(
    instance_name: str, instances_dir: Optional[str] = None,
) -> Tuple[BraidProblem, Union[float, str]]:
    """Load a packaged braid benchmark instance by name.

    Mirrors :func:`load_ising_benchmark_instance`: returns
    ``(problem, optimal_fitness)`` where ``optimal_fitness`` is ``1.0`` for the
    identity target and ``"Unknown"`` otherwise (fitness is bounded above by 1).
    """
    family, index, n, gs = parse_braid_instance_name(instance_name)
    problem = make_braid_benchmark(index, n, family=family, generator_set=gs,
                                   instances_dir=instances_dir, name=instance_name)
    return problem, _known_optimum(family, index)


def create_braid_benchmark_objective_function(
    index: Union[int, str], n: int, family: str = "icosahedral",
    generator_set: Optional[str] = None, objective: str = "min_error",
    lam: float = 0.0, use_effective_length: bool = False,
    phase_invariant: bool = True, norm: str = "fro",
    instances_dir: Optional[str] = None,
) -> Callable[[np.ndarray], np.ndarray]:
    """Create an EDA objective function for a braid benchmark instance.

    Mirrors :func:`create_ising_objective_function` (returns a population-aware
    callable to be **maximised**).  ``objective`` selects the scoring:

    * ``"min_error"`` (default) -- prefix-minimum-error ``1/(1+min_i eps_i)``
      (the sequence's best truncation; see :func:`~...braid.braid_min_error`).
    * ``"full"`` -- the whole-product McDonald-Katzgraber fitness
      ``(1-lam)/(1+eps) + lam/l`` (set ``lam > 0`` for the length trade-off).

    ``phase_invariant`` defaults to True (global phase is unobservable, matching
    the reference C++ distance); ``norm`` is ``"fro"`` (default) or ``"op"``.
    """
    problem = make_braid_benchmark(index, n, family=family,
                                   generator_set=generator_set,
                                   instances_dir=instances_dir)
    if objective == "min_error":
        return create_braid_min_error_objective_function(
            problem, phase_invariant=phase_invariant, norm=norm)
    if objective == "full":
        return create_braid_objective_function(
            problem, lam=lam, use_effective_length=use_effective_length,
            phase_invariant=phase_invariant, norm=norm)
    raise ValueError(f"objective must be 'min_error' or 'full', got {objective!r}")


def list_braid_benchmark_instances(family: str = "icosahedral",
                                   n: Optional[int] = None) -> List[str]:
    """List the instance names of a family (optionally at a fixed ``n``).

    ``random`` returns 10 seed instances by default (``RAND_0..9``); other
    families enumerate all their elements.
    """
    tag = _TAG_FAMILY.get(family)
    if tag is None:
        raise ValueError(f"unknown family {family!r}; available: {sorted(_FAMILY_INFO)}")
    if family == "icosahedral":
        ids = [str(i) for i in range(N_ICOSAHEDRAL)]
    elif family == "cubic":
        ids = [str(i) for i in range(24)]
    elif family == "random":
        ids = [str(i) for i in range(10)]
    elif family == "gate":
        ids = list(NAMED_GATES)
    else:  # twoqubit
        ids = list(_TWO_QUBIT_GATES)
    bases = [f"{tag}_{i}" for i in ids]
    return bases if n is None else [f"{b}_n{n}" for b in bases]
