"""Alignment of the RL action spaces with the EDA pipeline grammar (roadmap §5.4).

Two complementary pieces, both torch-free:

1. **Bridge for the factored space** -- :func:`action_to_terminals` translates a factored action
   (``pateda.rl.factored``) into the terminals of ``pateda.pipelines.grammar``;
   :func:`is_derivable` checks the result against the grammar's production rules, and
   :func:`terminals_to_action` maps a grammar pipeline back into the factored space (the inverse
   is partial: grammar components outside the RL vocabulary give ``None``).  What the grammar cannot
   express (complexity K, smoothing, selection ratio / strength, learning weighting, MPC, ``best``
   elitism, mixtures of trees) is reported by :func:`rl_only_extensions`, so the two vocabularies
   can be compared explicitly instead of drifting apart.

2. **Grammar-derived action space** -- :class:`GrammarActionSpace` is a modular
   ``MultiDiscrete`` space whose heads are the grammar's non-terminals (selection, model block,
   learner within the block, BN conversion, FacModMod operator, sampler within the block,
   replacement).  Every raw action is *sanitised* into the context of the chosen block exactly as
   the grammar's productions would restrict a derivation, so every action maps to a derivable
   pipeline (type-consistent by construction).  :func:`grammar_action_to_recipe` assembles it with
   the grammar's own builders.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pateda.pipelines import grammar as G
from pateda.rl import factored as F

# --------------------------------------------------------------------------- #
# Derivability: does a flat terminal list belong to the grammar's language?
# --------------------------------------------------------------------------- #
def _derive(symbol: str, tokens: Sequence[str], pos: int) -> set:
    """End positions reachable by deriving ``symbol`` from ``tokens[pos:]``."""
    if symbol not in G.RULES:
        return {pos + 1} if pos < len(tokens) and tokens[pos] == symbol else set()
    ends = set()
    for production in G.RULES[symbol]:
        cur = {pos}
        for sym in production:
            nxt = set()
            for p in cur:
                nxt |= _derive(sym, tokens, p)
            cur = nxt
            if not cur:
                break
        ends |= cur
    return ends


def is_derivable(terminals: Sequence[str]) -> bool:
    """True iff ``terminals`` is a complete derivation of the grammar's start symbol."""
    return len(terminals) in _derive(G.START, list(terminals), 0)


def _block_derivations() -> List[List[str]]:
    """All terminal sequences the ModelBlock non-terminal can derive (the grammar is finite here)."""
    def expand(sym):
        if sym not in G.RULES:
            return [[sym]]
        out = []
        for prod in G.RULES[sym]:
            seqs = [[]]
            for s in prod:
                seqs = [a + b for a in seqs for b in expand(s)]
            out += seqs
        return out
    return expand("ModelBlock")


def compatible_samplers(learner: str) -> List[str]:
    """Samplers that follow ``learner`` in some derivation of the grammar (type-compatibility)."""
    out = set()
    for seq in _block_derivations():
        if seq[0] == learner:
            out.add(next(t for t in seq if G.TERMINALS[t].role == "sampler"))
    return sorted(out)


def compatible_modops(learner: str) -> List[str]:
    """MODMOD / MODCONV operators that may follow ``learner`` in some derivation."""
    out = set()
    for seq in _block_derivations():
        if seq[0] == learner:
            out |= {t for t in seq if G.TERMINALS[t].role == "modop"}
    return sorted(out)


# --------------------------------------------------------------------------- #
# Factored action <-> grammar terminals
# --------------------------------------------------------------------------- #
MODEL_TO_TERMINALS: Dict[str, Tuple[Optional[str], Optional[str]]] = {
    "UMDA": ("LearnUMDA", "SampleFDA"),
    "PBIL": ("LearnPBIL", "SampleFDA"),
    "TreeEDA": ("LearnTreeModel", "SampleFDA"),
    "TreeEDAM": ("LearnTreeModelM", "SampleFDA"),
    "MoT": (None, None),                         # mixture of trees: no grammar terminal
    "MKEDA": ("LearnMarkovChain", "SampleFDA"),
    "MNFDA": ("LearnMNFDA", "SampleFDA"),
    "BN": (None, "SampleBN"),                    # learner chosen by the bn_learner head
}
BN_LEARNER_TO_TERMINAL = {
    "bic": "LearnEBNA", "k2_pen": "LearnEBNA", "stable_pc": "LearnPCBN", "k2": "LearnBOA",
    "sartre": "LearnSARTRE", "dt": "LearnHBOA", "dg": "LearnHBOA", "dg_ndg": "LearnHBOA",
}
SELECTION_TO_TERMINAL = {"truncation": "Truncation", "tournament": "Tournament",
                         "boltzmann": "Boltzmann", "ranking": "Ranking"}
ELITISM_TO_TERMINAL = {"none": "Generational", "one": "Elitist", "best": "Elitist"}


def action_to_terminals(action) -> Optional[List[str]]:
    """Grammar derivation (flat terminal list) equivalent to a factored action, or ``None`` when
    the action uses a component the grammar has no terminal for (``MoT``).  Parameters the grammar
    cannot express are listed by :func:`rl_only_extensions`."""
    a = F.sanitize(action)
    model = F.MODELS[a[F.H_MODEL]]
    learner, sampler = MODEL_TO_TERMINALS[model]
    if model == "BN":
        learner = BN_LEARNER_TO_TERMINAL[F.BN_LEARNERS[a[1]]]
    if learner is None:
        return None
    fac_modmod = [] if model in ("BN", "MKEDA") else ["empty"]      # only FacBlock has a FacModMod slot
    return (["RandomInit", SELECTION_TO_TERMINAL[F.SEL_TYPES[a[F.H_SELTYPE]]], learner]
            + fac_modmod + [sampler, ELITISM_TO_TERMINAL[F.ELITISM[a[8]]],
                            "no_local_opt", "no_mutation", "MaxGenerations"])


def terminals_to_action(terminals: Sequence[str]) -> Optional[List[int]]:
    """Factored action (defaults for the heads the grammar does not determine) for a grammar
    pipeline, or ``None`` if its learner / selection / replacement is outside the RL vocabulary or
    it uses local search, mutation or a MODMOD operator (not part of the RL space)."""
    spec = G.parse_derivation(list(terminals))
    if spec.local_opt or spec.mutation or spec.operators:
        return None
    sel = {v: k for k, v in SELECTION_TO_TERMINAL.items()}.get(spec.selection)
    if sel is None:
        return None
    model = None
    bn_idx = 0
    for m, (lt, st) in MODEL_TO_TERMINALS.items():
        if lt is not None and lt == spec.learner and st == spec.sampler:
            model = m
    if model is None:
        for k, t in BN_LEARNER_TO_TERMINAL.items():
            if t == spec.learner and spec.sampler == "SampleBN":
                model, bn_idx = "BN", F.BN_LEARNERS.index(k)
                break
    if model is None:
        return None
    if spec.replacement not in ("Elitist", "Generational"):
        return None
    a = [0] * len(F.HEAD_SIZES)
    a[F.H_MODEL] = F.MODELS.index(model)
    a[1] = bn_idx
    a[F.H_SELTYPE] = F.SEL_TYPES.index(sel)
    a[5] = F.SEL_RATIO.index(0.5)
    a[8] = F.ELITISM.index("one") if spec.replacement == "Elitist" else F.ELITISM.index("none")
    a[9] = F.ALPHA.index(1.0)
    return F.sanitize(a)


def rl_only_extensions() -> Dict[str, List[str]]:
    """RL-space choices the grammar cannot express, per factored head (for documentation and for
    keeping the two spaces honest)."""
    return {
        "model": [m for m, (lt, _) in MODEL_TO_TERMINALS.items() if lt is None and m != "BN"],
        "K": ["model complexity level (treewidth / clique size / #trees / Markov order)"],
        "mpc": ["most-probable-configuration insertion (no MPC sampler terminal)"],
        "sel_ratio": ["selected-set size"],
        "sel_strength": ["tournament size / Boltzmann temperature / ranking pressure"],
        "weighting": ["customised-selection weighting of the learning sample"],
        "elitism": ["best-elite (whole selected set carried forward)"],
        "smoothing": ["Laplace smoothing alpha"],
        "bn_learner": ["k2_pen / dt / dg / dg_ndg variants map to the same HBOA/EBNA terminal"],
    }


def grammar_bn_models() -> frozenset:
    """Factored model indices whose learner is a grammar *BNLearner* -- i.e. those for which the
    ``bn_learner`` head is meaningful.  Derived from the grammar, it must equal the BN gate."""
    bn_terms = {p[0] for p in G.RULES["BNLearner"]}
    return frozenset(F.MODELS.index(m) for m in F.MODELS
                     if m == "BN" and set(BN_LEARNER_TO_TERMINAL.values()) <= bn_terms)


# --------------------------------------------------------------------------- #
# Grammar-derived modular action space
# --------------------------------------------------------------------------- #
BLOCKS = [p[0] for p in G.RULES["ModelBlock"]]                     # FacBlock, BNBlock, ...
BLOCK_LEARNERS = {
    "FacBlock": [p[0] for p in G.RULES["FacLearner"]],
    "BNBlock": [p[0] for p in G.RULES["BNLearner"]],
    "MarkovNetBlock": ["LearnMOA"],
    "IntFDABlock": ["LearnIntFDA"],
    "RegMarkovBlock": ["LearnRegularizedMarkov"],
    "MarkovChainBlock": ["LearnMarkovChain"],
}
SELECTIONS = [p[0] for p in G.RULES["Selection"]]
REPLACEMENTS = [p[0] for p in G.RULES["Replacement"]]
MODMODS = [p[0] for p in G.RULES["FacModMod"]]
GRAMMAR_HEAD_NAMES = ["selection", "block", "learner", "bn_conv", "modmod", "sampler", "replacement"]
GRAMMAR_HEAD_SIZES = [len(SELECTIONS), len(BLOCKS), max(len(v) for v in BLOCK_LEARNERS.values()),
                      2, len(MODMODS), 2, len(REPLACEMENTS)]


class GrammarActionSpace:
    """Modular action space whose heads are the grammar's non-terminals (see module docstring)."""

    head_names = GRAMMAR_HEAD_NAMES
    head_sizes = GRAMMAR_HEAD_SIZES

    @staticmethod
    def sanitize(action) -> List[int]:
        """Map a raw action into the grammar context of its block (index wrap-around), zeroing the
        heads that are inactive for that block."""
        a = [int(x) for x in action]
        if len(a) != len(GRAMMAR_HEAD_SIZES):
            raise ValueError(f"expected {len(GRAMMAR_HEAD_SIZES)} heads, got {len(a)}")
        a = [x % s for x, s in zip(a, GRAMMAR_HEAD_SIZES)]
        block = BLOCKS[a[1]]
        a[2] %= len(BLOCK_LEARNERS[block])
        if block != "BNBlock":
            a[3] = 0
        if not (block == "FacBlock" or (block == "BNBlock" and a[3] == 1)):
            a[4] = 0
        if block != "MarkovChainBlock":
            a[5] = 0
        return a

    @classmethod
    def to_terminals(cls, action) -> List[str]:
        a = cls.sanitize(action)
        block = BLOCKS[a[1]]
        learner = BLOCK_LEARNERS[block][a[2]]
        mm = MODMODS[a[4]]
        if block == "FacBlock":
            body = [learner, mm, "SampleFDA"]
        elif block == "BNBlock":
            body = ([learner, "SampleBN"] if a[3] == 0
                    else [learner, "bn_to_factorized", mm, "SampleFDA"])
        elif block == "MarkovNetBlock":
            body = [learner, "SampleGibbs"]
        elif block == "IntFDABlock":
            body = [learner, "SampleIntFDA"]
        elif block == "RegMarkovBlock":
            body = [learner, "SampleRegularizedMarkov"]
        else:
            body = [learner, ["SampleFDA", "SampleMarkovChain"][a[5]]]
        return (["RandomInit", SELECTIONS[a[0]]] + body
                + [REPLACEMENTS[a[6]], "no_local_opt", "no_mutation", "MaxGenerations"])

    @classmethod
    def random_action(cls, rng: np.random.Generator) -> List[int]:
        return cls.sanitize([int(rng.integers(0, s)) for s in GRAMMAR_HEAD_SIZES])

    @classmethod
    def from_terminals(cls, terminals: Sequence[str]) -> List[int]:
        """Inverse of :meth:`to_terminals` for pipelines without local search or mutation."""
        tlist = list(terminals)
        if not is_derivable(tlist):
            raise ValueError(f"terminal sequence is not derivable from the EDA grammar: {tlist!r}")
        spec = G.parse_derivation(tlist)
        if spec.local_opt or spec.mutation:
            raise ValueError("the grammar action space has no local-search / mutation heads")
        block = None
        for bname, learners in BLOCK_LEARNERS.items():
            if spec.learner in learners:
                block = bname
                break
        if block is None:
            raise ValueError(f"learner {spec.learner!r} is not part of GrammarActionSpace")
        a = [0] * len(GRAMMAR_HEAD_SIZES)
        a[0] = SELECTIONS.index(spec.selection)
        a[1] = BLOCKS.index(block)
        a[2] = BLOCK_LEARNERS[block].index(spec.learner)
        a[3] = 1 if "bn_to_factorized" in spec.operators else 0
        mm = [o for o in spec.operators if o in MODMODS]
        a[4] = MODMODS.index(mm[0]) if mm else 0
        a[5] = 1 if spec.sampler == "SampleMarkovChain" else 0
        a[6] = REPLACEMENTS.index(spec.replacement)
        return cls.sanitize(a)


# --------------------------------------------------------------------------- #
# Parameter head: the theta schema of the grammar (change requests G2 / R6)
# --------------------------------------------------------------------------- #
# Continuous heads, one per shared θ parameter name of the grammar's schema
# (``pateda.pipelines.grammar.ParamSpec``).  A head is *active* when the pipeline derived from the
# discrete action has a terminal that uses that parameter, so the RL space and the static
# meta-search read the very same ranges, scales and defaults.
THETA_HEAD_NAMES = ["selection_ratio", "laplace_alpha", "max_parents", "learner_k", "prune_K",
                    "tournament_size", "boltzmann_beta"]
N_THETA = len(THETA_HEAD_NAMES)


def theta_spec(name: str):
    """The grammar's :class:`ParamSpec` of θ head ``name`` (the first terminal that declares it)."""
    for term in G.TERMINALS.values():
        for p in term.params:
            if p.name == name:
                return p
    raise KeyError(name)


def decode_theta(u) -> Dict[str, object]:
    """Map ``u in [-1, 1]^N_THETA`` (clipped) to θ values using the grammar's ranges (log scale where
    the schema says so, integers rounded)."""
    u = np.clip(np.asarray(u, dtype=float).ravel(), -1.0, 1.0)
    if u.size != N_THETA:
        raise ValueError(f"expected {N_THETA} theta values, got {u.size}")
    out = {}
    for name, x in zip(THETA_HEAD_NAMES, u):
        p = theta_spec(name)
        t = (x + 1.0) / 2.0
        v = (np.exp(np.log(p.low) + t * (np.log(p.high) - np.log(p.low))) if p.log
             else p.low + t * (p.high - p.low))
        out[name] = p.coerce(v)
    return out


def active_theta(action) -> np.ndarray:
    """Boolean mask over :data:`THETA_HEAD_NAMES` of the θ heads used by the pipeline of ``action``."""
    spec = G.parse_derivation(GrammarActionSpace.to_terminals(action))
    used = {p.name for p in spec.param_schema()}
    return np.array([n in used for n in THETA_HEAD_NAMES])


def grammar_action_to_recipe(action, pop_size: int, n_gen: int = 1, theta=None):
    """Assemble the grammar pipeline of ``action`` with the grammar's own builders and return a
    :class:`pateda.rl.actions.Recipe` (learning, sampling, selection, replacement).  ``theta``
    (a dict, e.g. from :func:`decode_theta`) sets the pipeline's parameters; entries the pipeline
    does not use are ignored."""
    from pateda.rl.actions import Recipe
    terminals = GrammarActionSpace.to_terminals(action)
    spec = G.parse_derivation(terminals, theta)
    comps = G.build_components(spec, pop_size, n_gen)
    return Recipe(name="/".join(t for t in terminals if G.TERMINALS[t].role not in ("noop", "stop", "seeding")),
                  learning=comps.learning, sampling=comps.sampling, selection=comps.selection,
                  replacement=comps.replacement, learning_params={}, sampling_params={},
                  selection_params={}, replacement_params={},
                  selection_weighting="uniform", weighting_beta=1.0)
