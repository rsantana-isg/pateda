"""
A context-free grammar that generates feasible EDA pipelines

An *EDA pipeline* is a consistent assembly of EDA components (seeding, selection,
learning, sampling, replacement, optional local search and mutation, stopping
condition) that together form a working EDA.  Following the grammar-based AutoML
literature (RECIPE, de Sa et al. 2017; PIPER, Marinescu et al. 2021), this module
defines a context-free grammar (CFG) whose language is the set of valid pipelines
and a sampler that draws random derivations from it.

The central difficulty is *consistency*: a learning method (LM) produces a model
of some type, and only some sampling methods (SM) can sample that type.  The
grammar solves this by organizing the model part into *typed blocks* -- one per
model type -- so that every complete derivation pairs an LM with a compatible
SM.  The **MODMOD / MODCONV** operators of :mod:`pateda.pipelines.model_operators`
appear inside these blocks and enlarge the set of feasible (LM, SM) combinations:
e.g. a Bayesian-network learner can reach the factorized samplers through the
``bn_to_factorized`` conversor, and a factorized model can be pruned or turned
into a forest / malign tree before sampling.

The grammar (BNF sketch, ``|`` = choice, capitalized names = non-terminals)::

    Pipeline   -> Seeding Selection ModelBlock Replacement LocalOpt Mutation Stop
    ModelBlock -> FacBlock | BNBlock | MarkovNetBlock | IntFDABlock
                | RegMarkovBlock | MarkovChainBlock
    FacBlock   -> FacLearner FacModMod SampleFDA
    BNBlock    -> BNLearner ( SampleBN | bn_to_factorized FacModMod SampleFDA )
    FacModMod  -> empty | prune_factorized | tree_to_forest | tree_to_malign
    ...

A derivation is a flat list of *terminals*; each terminal carries a *role*
(seeding, selection, learner, modop, sampler, ...) and a factory, so
:func:`build_pipeline` can reassemble it into a :class:`~pateda.core.EDA`.

Every complete derivation is *type-consistent by construction*; the remaining
infeasibility a random sample exhibits comes from run-time edge cases
(a mutation operator that assumes binary variables, a learner that needs more
data than a tiny population provides, ...), which is expected and measured by
the accompanying demo.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import math
import numpy as np

from pateda.core.components import EDAComponents
from pateda.pipelines.model_operators import ModifiedLearning


# ---------------------------------------------------------------------------
# Terminal symbols: a component (or operator) the grammar can emit
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParamSpec:
    """One tunable parameter of a terminal (an entry of the θ schema).

    Attributes:
        name: Parameter name; the key used in ``PipelineSpec.theta``.  Terminals of the
            same family share a name (``max_parents`` of every BN learner), so a
            structural change of the pipeline keeps the value when it still applies.
        type: ``"int"``, ``"float"``, ``"bool"`` or ``"cat"``.
        low, high: Inclusive range of numeric parameters.
        log: ``True`` if the parameter is searched on a log scale (``low > 0``).
        default: Value used when ``theta`` does not set the parameter -- the value
            the grammar used before parameters existed, so an empty θ reproduces the
            historical pipelines exactly.
        choices: Allowed values of a ``"cat"`` parameter.
        doc: One-line description.
    """
    name: str
    type: str
    low: Optional[float] = None
    high: Optional[float] = None
    log: bool = False
    default: Any = None
    choices: Optional[Tuple[Any, ...]] = None
    doc: str = ""

    def coerce(self, value: Any) -> Any:
        """Convert ``value`` to the parameter's type and clip it into ``[low, high]``."""
        if self.type == "bool":
            return bool(value)
        if self.type == "cat":
            if value not in (self.choices or ()):
                raise ValueError(f"parameter {self.name!r}: {value!r} not in {self.choices}")
            return value
        v = float(value)
        if not math.isfinite(v):
            raise ValueError(f"parameter {self.name!r}: non-finite value {value!r}")
        if self.low is not None:
            v = max(v, float(self.low))
        if self.high is not None:
            v = min(v, float(self.high))
        return int(round(v)) if self.type == "int" else v

    def sample(self, rng: np.random.Generator) -> Any:
        """Draw a value uniformly (log-uniformly if ``log``) from the parameter's domain."""
        if self.type == "bool":
            return bool(rng.integers(0, 2))
        if self.type == "cat":
            return self.choices[int(rng.integers(0, len(self.choices)))]
        if self.log:
            v = math.exp(rng.uniform(math.log(self.low), math.log(self.high)))
            return self.coerce(v)
        if self.type == "int":
            return int(rng.integers(int(self.low), int(self.high) + 1))
        return self.coerce(rng.uniform(self.low, self.high))


@dataclass
class Terminal:
    """A terminal of the grammar.

    Attributes:
        name: Unique terminal name (used in production rules).
        role: Pipeline role -- one of ``seeding``, ``selection``, ``learner``,
            ``modop`` (a MODMOD/MODCONV operator), ``sampler``, ``replacement``,
            ``local_opt``, ``mutation``, ``stop``, or ``noop``.
        category: Coverage category (usually the role; ``learner``/``sampler``).
        build: ``build(ctx) -> component`` factory; ``ctx`` carries ``pop_size``.
            ``None`` for ``modop`` / ``noop`` terminals.
        impl: Name of the pateda implementation this terminal covers (for the
            coverage report); may differ from ``name``.
        params: The θ schema of the terminal (:class:`ParamSpec` tuple).  ``build``
            receives ``ctx["theta"]`` already resolved for this terminal: every
            parameter present, defaults filled in and values clipped to their range.
    """
    name: str
    role: str
    category: str
    build: Optional[Callable[[Dict[str, Any]], Any]] = None
    impl: Optional[str] = None
    params: Tuple[ParamSpec, ...] = ()


def _resolve(params: Sequence[ParamSpec], theta: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Resolve ``theta`` for a terminal: defaults filled in, set values coerced."""
    theta = theta or {}
    return {p.name: (p.coerce(theta[p.name]) if p.name in theta else p.default)
            for p in params}


def _bind(build, params):
    """Wrap a raw factory so ``ctx["theta"]`` is the terminal's resolved θ (see
    :attr:`Terminal.params`).  ``ctx`` may omit ``theta`` entirely."""
    if build is None:
        return None

    def bound(ctx):
        return build({**ctx, "theta": _resolve(params, ctx.get("theta"))})
    return bound


def _t(name, role, build=None, impl=None, category=None):
    params = _PARAMS.get(name, ())
    return Terminal(name=name, role=role, category=category or role,
                    build=_bind(build, params), impl=impl or name, params=params)


def _F(name, low, high, default, doc="", log=False):
    return ParamSpec(name, "float", low, high, log, default, doc=doc)


def _I(name, low, high, default, doc="", log=False):
    return ParamSpec(name, "int", low, high, log, default, doc=doc)


_LS_PARAMS = (_F("ls_fraction", 0.05, 1.0, 0.2, "fraction of the population local-searched"),
              _I("ls_budget", 20, 5000, 400, "evaluation budget of one local-search call",
                 log=True))
_ALPHA = _F("laplace_alpha", 0.01, 10.0, 1.0, "Laplace / Dirichlet smoothing pseudo-count",
            log=True)


def _mp(default):
    return _I("max_parents", 1, 8, default, "maximum number of parents (BN / DG learners)")


# θ schema per terminal.  Defaults equal the values the grammar hard-coded before
# parameters were introduced.
_PARAMS: Dict[str, Tuple[ParamSpec, ...]] = {
    "Truncation": (_F("selection_ratio", 0.05, 0.9, 0.3, "fraction of the population selected"),),
    "Tournament": (_I("tournament_size", 2, 10, 2, "individuals per tournament"),),
    "Boltzmann": (_F("boltzmann_beta", 0.05, 20.0, 1.0,
                     "inverse temperature of the Boltzmann selection", log=True),),
    "LearnUMDA": (_ALPHA,),
    "LearnMIMIC": (_ALPHA,),
    "LearnBMDA": (_ALPHA,),
    "LearnEBNA": (_mp(3), _ALPHA),
    "LearnBOA": (_mp(3),),
    "LearnHBOA": (_mp(4), _ALPHA),
    "LearnLFDA": (_mp(3), _ALPHA),
    "LearnSARTRE": (_mp(4), _ALPHA),
    "LearnBINOTEARS": (_mp(4), _ALPHA),
    "LearnPCBN": (_mp(4), _ALPHA),
    "LearnHSARTRE": (_mp(6), _ALPHA),
    "LearnHBINOTEARS": (_mp(6), _ALPHA),
    "LearnRegularizedMarkov": (_I("learner_k", 1, 6, 2, "Markov order / clique size k"),),
    "LearnMarkovChain": (_I("learner_k", 1, 4, 1, "Markov order k"), _ALPHA),
    "RTR": (_I("rtr_window", 2, 200, 20, "restricted-tournament window size", log=True),),
    "DHC": _LS_PARAMS, "FirstImpHC": _LS_PARAMS, "StochHC": _LS_PARAMS, "SA": _LS_PARAMS,
    "VNS": _LS_PARAMS, "RVNS": _LS_PARAMS, "Substructural": _LS_PARAMS,
    "DiscreteSA": _LS_PARAMS,
    "DiscreteGreedy": (_I("ls_trials", 5, 500, 50, "greedy trials per individual", log=True),),
    "RandomReset": (_F("mutation_prob", 0.001, 0.5, 0.05, "per-variable mutation probability",
                       log=True),),
    "FreqBalance": (_F("mutation_alpha", 0.01, 1.0, 0.1, "frequency-balance strength"),),
    "prune_factorized": (_I("prune_K", 1, 6, 2, "maximum clique size kept by the pruning"),),
    "MaxEvaluations": (_I("max_evaluations", 1, 10**9, 10000, "evaluation budget", log=True),),
}

# Pipeline-level parameters (not tied to a terminal): they override the ``pop_size`` /
# ``n_gen`` arguments of :func:`build_pipeline` / :func:`build_components`.
GLOBAL_PARAMS: Tuple[ParamSpec, ...] = (
    _I("pop_size", 10, 100000, None, "population size", log=True),
    _I("n_gen", 1, 100000, None, "generation cap of MaxGenerations", log=True),
)


# ---- lazy imports keep grammar import light and tolerant of optional deps ---
def _seeding():
    from pateda.seeding import RandomInit
    return {"RandomInit": lambda c: RandomInit()}


def _selection():
    from pateda.selection import (
        TruncationSelection, TournamentSelection, BoltzmannSelection,
        ProportionalSelection, RankingSelection, StochasticUniversalSampling,
    )
    return {
        "Truncation": (lambda c: TruncationSelection(ratio=c["theta"]["selection_ratio"]), "TruncationSelection"),
        "Tournament": (lambda c: TournamentSelection(tournament_size=c["theta"]["tournament_size"]), "TournamentSelection"),
        "Boltzmann": (lambda c: BoltzmannSelection(temperature=1.0 / c["theta"]["boltzmann_beta"]), "BoltzmannSelection"),
        "Proportional": (lambda c: ProportionalSelection(), "ProportionalSelection"),
        "Ranking": (lambda c: RankingSelection(), "RankingSelection"),
        "SUS": (lambda c: StochasticUniversalSampling(), "StochasticUniversalSampling"),
    }


def _fac_learners():
    from pateda.learning import (
        LearnUMDA, LearnPBIL, LearnFDA, LearnCFDA, LearnCUMDA, LearnBMDA,
        LearnMIMIC, LearnMNFDA, LearnMNFDAG, LearnTreeModel,
        LearnTreeModelM, LearnAffinityFactorization, LearnAffinityFactorizationElim,
    )
    return {
        "LearnUMDA": lambda c: LearnUMDA(alpha=c["theta"]["laplace_alpha"]),
        "LearnPBIL": lambda c: LearnPBIL(),
        "LearnFDA": lambda c: LearnFDA(),
        "LearnCFDA": lambda c: LearnCFDA(),
        "LearnCUMDA": lambda c: LearnCUMDA(),
        "LearnBMDA": lambda c: LearnBMDA(alpha=c["theta"]["laplace_alpha"]),
        "LearnMIMIC": lambda c: LearnMIMIC(alpha=c["theta"]["laplace_alpha"]),
        "LearnMNFDA": lambda c: LearnMNFDA(),
        "LearnMNFDAG": lambda c: LearnMNFDAG(),
        "LearnTreeModel": lambda c: LearnTreeModel(),
        "LearnTreeModelM": lambda c: LearnTreeModelM(),
        "LearnAffinityFactorization": lambda c: LearnAffinityFactorization(),
        "LearnAffinityFactorizationElim": lambda c: LearnAffinityFactorizationElim(),
    }


def _bn_learners():
    from pateda.learning import (
        LearnEBNA, LearnBOA, LearnHBOA, LearnLFDA, LearnPADA,
        LearnSARTRE, LearnBINOTEARS, LearnPCBN, LearnHSARTRE, LearnHBINOTEARS,
    )
    return {
        "LearnEBNA": lambda c: LearnEBNA(max_parents=c["theta"]["max_parents"], alpha=c["theta"]["laplace_alpha"]),
        "LearnBOA": lambda c: LearnBOA(max_parents=c["theta"]["max_parents"]),
        "LearnHBOA": lambda c: LearnHBOA(max_parents=c["theta"]["max_parents"], alpha=c["theta"]["laplace_alpha"]),
        "LearnLFDA": lambda c: LearnLFDA(max_parents=c["theta"]["max_parents"], alpha=c["theta"]["laplace_alpha"]),
        "LearnPADA": lambda c: LearnPADA(),
        # Alternative (non score-and-search) BN structure learners.  All return
        # a BayesianNetworkModel, so they pair with SampleBN exactly like EBNA.
        "LearnSARTRE": lambda c: LearnSARTRE(max_parents=c["theta"]["max_parents"], alpha=c["theta"]["laplace_alpha"]),
        "LearnBINOTEARS": lambda c: LearnBINOTEARS(max_parents=c["theta"]["max_parents"], alpha=c["theta"]["laplace_alpha"]),
        "LearnPCBN": lambda c: LearnPCBN(max_cond_set_size=3, max_parents=c["theta"]["max_parents"],
                                          alpha=c["theta"]["laplace_alpha"]),
        "LearnHSARTRE": lambda c: LearnHSARTRE(max_parents=c["theta"]["max_parents"], alpha=c["theta"]["laplace_alpha"]),
        "LearnHBINOTEARS": lambda c: LearnHBINOTEARS(max_parents=c["theta"]["max_parents"], alpha=c["theta"]["laplace_alpha"]),
    }


def _samplers():
    from pateda.sampling import (
        SampleFDA, SampleBayesianNetwork, SampleGibbs, SampleIntFDA,
        SampleRegularizedMarkov, SampleMarkovChain,
    )
    return {
        "SampleFDA": (lambda c: SampleFDA(n_samples=c["pop_size"]), "SampleFDA"),
        "SampleBN": (lambda c: SampleBayesianNetwork(n_samples=c["pop_size"]),
                     "SampleBayesianNetwork"),
        "SampleGibbs": (lambda c: SampleGibbs(n_samples=c["pop_size"]), "SampleGibbs"),
        "SampleIntFDA": (lambda c: SampleIntFDA(n_samples=c["pop_size"]), "SampleIntFDA"),
        "SampleRegularizedMarkov": (lambda c: SampleRegularizedMarkov(n_samples=c["pop_size"]),
                                    "SampleRegularizedMarkov"),
        "SampleMarkovChain": (lambda c: SampleMarkovChain(n_samples=c["pop_size"]),
                              "SampleMarkovChain"),
    }


def _other_learners():
    from pateda.learning import LearnMOA, LearnIntFDA, LearnRegularizedMarkov, LearnMarkovChain
    return {
        "LearnMOA": lambda c: LearnMOA(),
        "LearnIntFDA": lambda c: LearnIntFDA(),
        "LearnRegularizedMarkov": lambda c: LearnRegularizedMarkov(k=c["theta"]["learner_k"], variant="rgk"),
        "LearnMarkovChain": lambda c: LearnMarkovChain(k=c["theta"]["learner_k"], alpha=c["theta"]["laplace_alpha"]),
    }


def _replacement():
    from pateda.replacement import (
        ElitistReplacement, GenerationalReplacement,
        RestrictedTournamentReplacement,
    )
    return {
        "Elitist": (lambda c: ElitistReplacement(), "ElitistReplacement"),
        "Generational": (lambda c: GenerationalReplacement(), "GenerationalReplacement"),
        # Niching replacement (hBOA-style); enables HSARTRE/HBINOTEARS-like
        # pipelines (BN learner + decision graph + niching) to be searched.
        "RTR": (lambda c: RestrictedTournamentReplacement(window_size=c["theta"]["rtr_window"]),
                "RestrictedTournamentReplacement"),
    }


def _local_opts():
    from pateda.local_optimization import (
        DeterministicHillClimber, FirstImprovementHillClimber, StochasticHillClimber,
        SimulatedAnnealing, VariableNeighborhoodSearch,
        ReducedVariableNeighborhoodSearch, SubstructuralLocalSearch,
        DiscreteGreedySearch, DiscreteSimulatedAnnealing,
    )
    B = lambda c: dict(subset_fraction=c["theta"]["ls_fraction"],
                       evaluation_budget=c["theta"]["ls_budget"])
    return {
        "DHC": (lambda c: DeterministicHillClimber(**B(c)), "DeterministicHillClimber"),
        "FirstImpHC": (lambda c: FirstImprovementHillClimber(**B(c)), "FirstImprovementHillClimber"),
        "StochHC": (lambda c: StochasticHillClimber(**B(c)), "StochasticHillClimber"),
        "SA": (lambda c: SimulatedAnnealing(**B(c)), "SimulatedAnnealing"),
        "VNS": (lambda c: VariableNeighborhoodSearch(**B(c)), "VariableNeighborhoodSearch"),
        "RVNS": (lambda c: ReducedVariableNeighborhoodSearch(**B(c)),
                 "ReducedVariableNeighborhoodSearch"),
        "Substructural": (lambda c: SubstructuralLocalSearch(**B(c)), "SubstructuralLocalSearch"),
        "DiscreteGreedy": (lambda c: DiscreteGreedySearch(trials=c["theta"]["ls_trials"]),
                           "DiscreteGreedySearch"),
        "DiscreteSA": (lambda c: DiscreteSimulatedAnnealing(**B(c)), "DiscreteSimulatedAnnealing"),
    }


def _mutation():
    from pateda.mutation import RandomResetMutation, FrequencyBalanceMultivalueMutation
    return {
        "RandomReset": (lambda c: RandomResetMutation(mutation_prob=c["theta"]["mutation_prob"]), "RandomResetMutation"),
        "FreqBalance": (lambda c: FrequencyBalanceMultivalueMutation(alpha=c["theta"]["mutation_alpha"]),
                        "FrequencyBalanceMultivalueMutation"),
    }


def _stop():
    from pateda.stop_conditions import MaxGenerations, MaxEvaluations
    return {
        "MaxGenerations": (lambda c: MaxGenerations(max_gen=c["n_gen"]), "MaxGenerations"),
        # Evaluation-budget stop.  It is a terminal (so it can appear in a serialised spec)
        # but not a production of the ``Stop`` rule: random derivations still end in
        # MaxGenerations.  The meta-optimizer caps its inner runs with it.
        "MaxEvaluations": (lambda c: MaxEvaluations(c["theta"]["max_evaluations"]),
                           "MaxEvaluations"),
    }


# ---------------------------------------------------------------------------
# Build the terminal registry
# ---------------------------------------------------------------------------

def _build_terminals() -> Dict[str, Terminal]:
    T: Dict[str, Terminal] = {}

    for name, mk in _seeding().items():
        T[name] = _t(name, "seeding", mk)
    for name, (mk, impl) in _selection().items():
        T[name] = _t(name, "selection", mk, impl)
    for name, mk in _fac_learners().items():
        T[name] = _t(name, "learner", mk, category="learner")
    for name, mk in _bn_learners().items():
        T[name] = _t(name, "learner", mk, category="learner")
    for name, mk in _other_learners().items():
        T[name] = _t(name, "learner", mk, category="learner")
    for name, (mk, impl) in _samplers().items():
        T[name] = _t(name, "sampler", mk, impl, category="sampler")
    for name, (mk, impl) in _replacement().items():
        T[name] = _t(name, "replacement", mk, impl)
    for name, (mk, impl) in _local_opts().items():
        T[name] = _t(name, "local_opt", mk, impl)
    for name, (mk, impl) in _mutation().items():
        T[name] = _t(name, "mutation", mk, impl)
    for name, (mk, impl) in _stop().items():
        T[name] = _t(name, "stop", mk, impl)

    # MODMOD / MODCONV operators (role 'modop', no component factory).
    for op, impl in [("prune_factorized", "prune_factorized"),
                     ("tree_to_forest", "tree_to_forest"),
                     ("tree_to_malign", "tree_to_malign"),
                     ("bn_to_factorized", "bn_to_factorized")]:
        T[op] = _t(op, "modop", None, impl, category="modop")

    # No-op terminals (empty optional slots).
    for noop in ("empty", "no_local_opt", "no_mutation"):
        T[noop] = _t(noop, "noop", None, category="noop")

    return T


TERMINALS: Dict[str, Terminal] = _build_terminals()


# ---------------------------------------------------------------------------
# Production rules
# ---------------------------------------------------------------------------

START = "Pipeline"

RULES: Dict[str, List[List[str]]] = {
    "Pipeline": [["Seeding", "Selection", "ModelBlock", "Replacement",
                  "LocalOptOpt", "MutationOpt", "Stop"]],

    "Seeding": [["RandomInit"]],

    "Selection": [["Truncation"], ["Tournament"], ["Boltzmann"],
                  ["Proportional"], ["Ranking"], ["SUS"]],

    "ModelBlock": [["FacBlock"], ["BNBlock"], ["MarkovNetBlock"],
                   ["IntFDABlock"], ["RegMarkovBlock"], ["MarkovChainBlock"]],

    "FacBlock": [["FacLearner", "FacModMod", "SampleFDA"]],

    "BNBlock": [["BNLearner", "SampleBN"],
                ["BNLearner", "bn_to_factorized", "FacModMod", "SampleFDA"]],

    "MarkovNetBlock": [["LearnMOA", "SampleGibbs"]],
    "IntFDABlock": [["LearnIntFDA", "SampleIntFDA"]],
    "RegMarkovBlock": [["LearnRegularizedMarkov", "SampleRegularizedMarkov"]],
    "MarkovChainBlock": [["LearnMarkovChain", "SampleFDA"],
                         ["LearnMarkovChain", "SampleMarkovChain"]],

    "FacModMod": [["empty"], ["prune_factorized"], ["tree_to_forest"], ["tree_to_malign"]],

    "FacLearner": [[n] for n in _fac_learners().keys()],
    "BNLearner": [[n] for n in _bn_learners().keys()],

    "Replacement": [["Elitist"], ["Generational"]],

    "LocalOptOpt": [["no_local_opt"], ["LocalOpt"]],
    "LocalOpt": [[n] for n in _local_opts().keys()],

    "MutationOpt": [["no_mutation"], ["RandomReset"], ["FreqBalance"]],

    "Stop": [["MaxGenerations"]],
}


# ---------------------------------------------------------------------------
# Derivation sampling
# ---------------------------------------------------------------------------

def sample_derivation(rng: Optional[np.random.Generator] = None,
                      start: str = START, max_expansions: int = 200,
                      rules: Optional[Dict[str, List[List[str]]]] = None) -> List[str]:
    """
    Randomly derive a complete pipeline: a flat list of terminal names.

    Expands the grammar depth-first, choosing a uniformly random production for
    every non-terminal, until only terminals remain.

    Args:
        rng: Random generator (``None`` -> fresh).
        start: Start symbol.
        max_expansions: Safety cap on the number of rule expansions.
        rules: Production rules (default :data:`RULES`; see ``pipelines.vocabulary.extended_rules``).

    Returns:
        The ordered list of terminal names of the derivation.
    """
    rng = rng or np.random.default_rng()
    rules = RULES if rules is None else rules
    stack = [start]
    out: List[str] = []
    steps = 0
    while stack:
        steps += 1
        if steps > max_expansions:
            raise RuntimeError("derivation exceeded max_expansions")
        sym = stack.pop(0)
        if sym in rules:
            prod = rules[sym][int(rng.integers(0, len(rules[sym])))]
            stack = list(prod) + stack
        else:
            out.append(sym)                     # terminal
    return out


# ---------------------------------------------------------------------------
# Pipeline specification and builder
# ---------------------------------------------------------------------------

def _param_index() -> Dict[str, List[ParamSpec]]:
    idx: Dict[str, List[ParamSpec]] = {}
    for p in GLOBAL_PARAMS:
        idx.setdefault(p.name, []).append(p)
    for term in TERMINALS.values():
        for p in term.params:
            idx.setdefault(p.name, []).append(p)
    return idx


_THETA_ROLE_ORDER = ("seeding", "selection", "learner", "operators", "sampler",
                     "replacement", "local_opt", "mutation", "stop")


@dataclass
class PipelineSpec:
    """A parsed pipeline: the terminals chosen for each role plus the parameters θ.

    ``theta`` maps parameter names (see :attr:`Terminal.params`, :data:`GLOBAL_PARAMS`)
    to values.  It is *normalised* on construction: values are coerced and clipped into
    their range, entries equal to the default of the active terminal and entries that no
    terminal of the pipeline uses are dropped, and an unknown name raises
    ``ValueError`` (typo guard).  Hence an empty θ means "all defaults", the specs
    produced by the grammar before parameters existed are unchanged, and two specs that
    behave identically compare equal.  ``terminals`` is derived information and is not
    part of the equality.
    """
    seeding: str
    selection: str
    learner: str
    operators: List[str]
    sampler: str
    replacement: str
    local_opt: Optional[str]
    mutation: Optional[str]
    stop: str
    terminals: List[str] = field(default_factory=list, compare=False)
    theta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.theta = self._normalise(self.theta)

    # -- parameters ---------------------------------------------------------
    def active_terminals(self) -> List[str]:
        """The terminals of the pipeline in derivation order (noop slots omitted)."""
        out = [self.seeding, self.selection, self.learner, *self.operators,
               self.sampler, self.replacement]
        out += [t for t in (self.local_opt, self.mutation) if t]
        out.append(self.stop)
        return [t for t in out if t]

    def param_schema(self) -> List[ParamSpec]:
        """The θ schema of this pipeline: global parameters plus those of its terminals
        (first occurrence of a name wins)."""
        seen, out = set(), []
        for p in list(GLOBAL_PARAMS) + [p for t in self.active_terminals()
                                        for p in TERMINALS[t].params]:
            if p.name not in seen:
                seen.add(p.name)
                out.append(p)
        return out

    def _normalise(self, theta: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        theta = dict(theta or {})
        if not theta:
            return {}
        known = _param_index()
        unknown = sorted(set(theta) - set(known))
        if unknown:
            raise ValueError(f"unknown pipeline parameter(s) {unknown}; "
                             f"known: {sorted(known)}")
        out: Dict[str, Any] = {}
        for p in self.param_schema():
            if p.name in theta:
                raw = theta[p.name]
                if raw is None and p.default is None:
                    continue
                v = p.coerce(raw)
                if v != p.default:
                    out[p.name] = v
        return dict(sorted(out.items()))

    def with_theta(self, **updates: Any) -> "PipelineSpec":
        """A copy whose θ is this θ updated with ``updates``."""
        spec = PipelineSpec(**{**self._fields(), "theta": {**self.theta, **updates}})
        spec.terminals = spec.active_terminals()
        return spec

    def resolved_theta(self) -> Dict[str, Any]:
        """Every active parameter with its effective value (defaults filled in)."""
        return {p.name: self.theta.get(p.name, p.default) for p in self.param_schema()}

    # -- serialisation ------------------------------------------------------
    def _fields(self) -> Dict[str, Any]:
        return dict(seeding=self.seeding, selection=self.selection, learner=self.learner,
                    operators=list(self.operators), sampler=self.sampler,
                    replacement=self.replacement, local_opt=self.local_opt,
                    mutation=self.mutation, stop=self.stop, theta=dict(self.theta))

    def to_dict(self) -> Dict[str, Any]:
        """JSON-serialisable dict; ``PipelineSpec.from_dict(spec.to_dict()) == spec``."""
        d = self._fields()
        d["theta"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in d["theta"].items()}
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PipelineSpec":
        keys = {"seeding", "selection", "learner", "operators", "sampler", "replacement",
                "local_opt", "mutation", "stop", "theta"}
        extra = set(d) - keys - {"terminals"}
        if extra:
            raise ValueError(f"unknown PipelineSpec field(s): {sorted(extra)}")
        ops_raw = d.get("operators")
        if isinstance(ops_raw, str):
            raise ValueError("PipelineSpec 'operators' must be a sequence of terminal names, not a string")
        ops = list(ops_raw or [])
        theta = d.get("theta") or {}
        spec = cls(seeding=d["seeding"], selection=d["selection"], learner=d["learner"],
                   operators=ops, sampler=d["sampler"],
                   replacement=d["replacement"], local_opt=d.get("local_opt"),
                   mutation=d.get("mutation"), stop=d["stop"], theta={})
        spec.validate()
        spec.theta = spec._normalise(theta)
        spec.terminals = spec.active_terminals()
        return spec

    def to_string(self) -> str:
        """Canonical one-line form: the terminals in derivation order, then the
        non-default parameters as ``name=value`` sorted by name, separated by single
        spaces, e.g. ``RandomInit Truncation LearnEBNA SampleBN Elitist MaxGenerations
        max_parents=4 selection_ratio=0.5``.  :meth:`from_string` inverts it."""
        return " ".join(self.active_terminals()
                        + [f"{k}={_fmt_value(v)}" for k, v in self.theta.items()])

    @classmethod
    def from_string(cls, text: str) -> "PipelineSpec":
        terms, theta = [], {}
        for tok in text.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                theta[k] = _parse_value(v)
            else:
                if tok not in TERMINALS:
                    raise ValueError(f"unknown terminal {tok!r} in pipeline string")
                terms.append(tok)
        spec = parse_derivation(terms)
        spec = cls(**{**spec._fields(), "theta": theta})
        spec.terminals = spec.active_terminals()
        spec.validate()
        return spec

    def validate(self) -> "PipelineSpec":
        """Check that every required role is present and holds a terminal of that role."""
        for role in ("seeding", "selection", "learner", "sampler", "replacement", "stop"):
            name = getattr(self, role)
            if not name or name not in TERMINALS or TERMINALS[name].role != role:
                raise ValueError(f"pipeline spec: role {role!r} holds invalid terminal {name!r}")
        for op in self.operators:
            if op not in TERMINALS or TERMINALS[op].role != "modop":
                raise ValueError(f"pipeline spec: {op!r} is not a model operator")
        for role in ("local_opt", "mutation"):
            name = getattr(self, role)
            if name and (name not in TERMINALS or TERMINALS[name].role != role):
                raise ValueError(f"pipeline spec: role {role!r} holds invalid terminal {name!r}")
        return self

    def __str__(self):
        ops = (" -> " + " -> ".join(self.operators)) if self.operators else ""
        lo = self.local_opt or "-"
        mu = self.mutation or "-"
        th = ("  | theta=" + ", ".join(f"{k}={_fmt_value(v)}" for k, v in self.theta.items())
              if self.theta else "")
        return (f"{self.selection} | {self.learner}{ops} -> {self.sampler} | "
                f"{self.replacement} | LS={lo} | mut={mu}{th}")


def _fmt_value(v: Any) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "True" if v else "False"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(v)


def _parse_value(text: str) -> Any:
    if text in ("True", "False"):
        return text == "True"
    for conv in (int, float):
        try:
            return conv(text)
        except ValueError:
            pass
    return text


def parse_derivation(terminals: List[str], theta: Optional[Mapping[str, Any]] = None
                     ) -> PipelineSpec:
    """Group a flat terminal list into a :class:`PipelineSpec` by role (``theta`` optional)."""
    roles = {"seeding": None, "selection": None, "learner": None,
             "sampler": None, "replacement": None, "local_opt": None,
             "mutation": None, "stop": None}
    operators: List[str] = []
    for name in terminals:
        term = TERMINALS[name]
        if term.role == "modop":
            operators.append(name)
        elif term.role == "noop":
            continue
        elif term.role in roles:
            roles[term.role] = name
    return PipelineSpec(
        seeding=roles["seeding"], selection=roles["selection"],
        learner=roles["learner"], operators=operators, sampler=roles["sampler"],
        replacement=roles["replacement"], local_opt=roles["local_opt"],
        mutation=roles["mutation"], stop=roles["stop"], terminals=list(terminals),
        theta=dict(theta or {}),
    )


SpecLike = Union[PipelineSpec, str, Mapping[str, Any], Sequence[str]]


def as_spec(spec: SpecLike, theta: Optional[Mapping[str, Any]] = None) -> PipelineSpec:
    """Coerce a spec, its canonical string, its dict or a derivation (terminal list) to
    a :class:`PipelineSpec`; ``theta`` (if given) updates the spec's θ."""
    if isinstance(spec, PipelineSpec):
        out = spec
    elif isinstance(spec, str):
        out = PipelineSpec.from_string(spec)
    elif isinstance(spec, Mapping):
        out = PipelineSpec.from_dict(spec)
    else:
        out = parse_derivation(list(spec))
        out.validate()
    return out.with_theta(**dict(theta)) if theta else out


def terminals_to_candidate(spec: SpecLike, theta: Optional[Mapping[str, Any]] = None,
                           **extra: Any) -> Dict[str, Any]:
    """A leaderboard record for a pipeline: a flat, JSON-serialisable dict with the
    canonical ``id`` (:meth:`PipelineSpec.to_string`), the ordered ``terminals``, the
    ``roles`` they fill, the non-default ``theta`` and the effective ``resolved_theta``.
    ``extra`` keyword arguments (scores, wall time, ...) are merged in."""
    sp = as_spec(spec, theta)
    return {
        "id": sp.to_string(),
        "terminals": sp.active_terminals(),
        "roles": {k: v for k, v in sp.to_dict().items() if k != "theta"},
        "theta": sp.to_dict()["theta"],
        "resolved_theta": {k: (v.item() if hasattr(v, "item") else v)
                           for k, v in sp.resolved_theta().items()},
        **extra,
    }


def build_components(spec: SpecLike, pop_size: int, n_gen: int) -> EDAComponents:
    """Instantiate :class:`~pateda.core.components.EDAComponents` from a spec.

    ``spec`` may be a :class:`PipelineSpec` or anything :func:`as_spec` accepts.  The
    spec's θ drives the terminal factories; ``theta["pop_size"]`` / ``theta["n_gen"]``,
    when set, override the arguments.
    """
    spec = as_spec(spec)
    pop_size = int(spec.theta.get("pop_size", pop_size))
    n_gen = int(spec.theta.get("n_gen", n_gen))
    ctx = {"pop_size": pop_size, "n_gen": n_gen, "theta": spec.theta}

    base_learner = TERMINALS[spec.learner].build(ctx)
    ops = [o for o in spec.operators if o != "ArchiveLearning"]
    if ops:
        params = {"prune_factorized": {"K": spec.resolved_theta().get("prune_K", 2)}}
        learning = ModifiedLearning(base_learner, ops, params)
    else:
        learning = base_learner
    if "ArchiveLearning" in spec.operators:       # wraps the whole learning stage
        from pateda.learning.archive_learning import ArchiveLearning
        th = spec.resolved_theta()
        learning = ArchiveLearning(learning, beta=th["archive_beta"], mix=th["archive_mix"])

    return EDAComponents(
        seeding=TERMINALS[spec.seeding].build(ctx),
        selection=TERMINALS[spec.selection].build(ctx),
        learning=learning,
        sampling=TERMINALS[spec.sampler].build(ctx),
        replacement=TERMINALS[spec.replacement].build(ctx),
        local_opt=TERMINALS[spec.local_opt].build(ctx) if spec.local_opt else None,
        mutation=TERMINALS[spec.mutation].build(ctx) if spec.mutation else None,
        stop_condition=TERMINALS[spec.stop].build(ctx),
    )


def build_pipeline(terminals: SpecLike, n_vars: int, fitness_func: Callable,
                   cardinality: np.ndarray, pop_size: int = 100, n_gen: int = 10,
                   random_seed: Optional[int] = None,
                   theta: Optional[Mapping[str, Any]] = None,
                   cache_evaluations: bool = False):
    """
    Build a runnable :class:`~pateda.core.EDA` from a derivation.

    ``terminals`` is a terminal list (a derivation), a :class:`PipelineSpec`, its dict
    (:meth:`PipelineSpec.to_dict`) or its canonical string (:meth:`PipelineSpec.to_string`);
    ``theta`` updates the parameters.  Returns ``(eda, spec)``.  Raises if the components
    cannot be assembled.
    """
    from pateda import EDA

    spec = as_spec(terminals, theta)
    pop_size = int(spec.theta.get("pop_size", pop_size))
    components = build_components(spec, pop_size, n_gen)
    eda = EDA(pop_size=pop_size, n_vars=n_vars, fitness_func=fitness_func,
              cardinality=np.asarray(cardinality), components=components,
              random_seed=random_seed, cache_evaluations=cache_evaluations)
    return eda, spec


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------

def grammar_terminals_by_category() -> Dict[str, List[str]]:
    """Return the implementations the grammar can emit, grouped by category."""
    by_cat: Dict[str, List[str]] = {}
    for term in TERMINALS.values():
        if term.role == "noop":
            continue
        by_cat.setdefault(term.category, []).append(term.impl)
    return {k: sorted(set(v)) for k, v in by_cat.items()}
