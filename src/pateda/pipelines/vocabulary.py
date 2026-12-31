"""
Extended vocabulary of the pipeline grammar (change requests G1 and G4)

Importing :mod:`pateda.pipelines` registers the terminals below in
:data:`~pateda.pipelines.grammar.TERMINALS`, so a spec string or dict that uses them can
be parsed and built.  They are **not** productions of the base grammar
(:data:`~pateda.pipelines.grammar.RULES`), hence the random derivations, and everything
that depends on their distribution, are unchanged by default.  The search space is
widened on request with :func:`extended_rules` (``PipelineMetaOptimizer(...,
vocabulary="extended")``).

New terminals
-------------
* replacement: ``ParentOffspring`` (offspring compete with their parents),
  ``Crowding`` (deterministic crowding), ``RTR`` (already a terminal; its window is the
  θ parameter ``rtr_window``).
* bounded-treewidth (junction-tree scaffold) learners ``LearnJT_direct``, ``LearnJT_LT``,
  ``LearnJT_FLT``, ``LearnJT_NMI_GTest``, ``LearnJT_Screened`` (k-tree, k = ``jt_k``) and the
  samplers ``SampleJTPartial`` (partial sampling of ``jt_k_blocks`` cliques chosen by
  ``jt_clique_sel``), ``SampleJTMPC`` (most probable configuration injected) and
  ``SampleJTPartialMPC`` (both); the plain ``SampleBN`` also pairs with the learners.
* mixture of trees: ``LearnMixtureTrees`` / ``SampleMixtureTrees`` (``mt_n_trees``,
  ``mt_weights`` = ``uniform`` | ``em``).
* hBOA-Light A1-A5: ``LearnHBOALight_A1`` ... ``LearnHBOALight_A5`` with
  ``SampleLocalStructureBN`` (``hboa_top_k`` for A2, ``hboa_max_leaves`` for A4).
* local search ``GuidedHC`` (model-guided first-improvement; ``guided_frac``,
  ``guided_trunc``), mutation ``NoveltyMutation`` (``novelty_max_flips``) and the learner
  wrapper ``ArchiveLearning`` (a *modop*: it wraps the whole learning stage;
  ``archive_beta``, ``archive_mix``).  ``GuidedHC`` and ``NoveltyMutation`` assume binary
  variables, ``ArchiveLearning`` and ``NoveltyMutation`` use the evaluation archive of the
  inner EDA.
* seeding ``ArchiveInit`` (hill-climbed archive initialisation).
"""

from typing import Dict, List

from pateda.pipelines import grammar as G
from pateda.pipelines.grammar import ParamSpec, _F, _I


def _C(name, choices, default, doc=""):
    return ParamSpec(name, "cat", default=default, choices=tuple(choices), doc=doc)


_JT_K = _I("jt_k", 2, 12, 8, "treewidth bound (k-tree) of the scaffold")
_ALPHA = G._ALPHA


def _register(name, role, build, impl=None, params=(), category=None):
    G._PARAMS[name] = tuple(params)
    G.TERMINALS[name] = G._t(name, role, build, impl or name, category)


# ---- bounded-treewidth (junction-tree scaffold) learners -----------------------------
def _jt_learner(mode, **extra):
    def build(c):
        th = c["theta"]
        if mode == "scaffold_direct":
            from pateda.learning.bounded_bn import LearnScaffoldDirect
            return LearnScaffoldDirect(k=th["jt_k"], alpha=th["laplace_alpha"])
        from pateda.learning.scaffold_variants import LearnScaffoldAdaptive
        return LearnScaffoldAdaptive(k=th["jt_k"], alpha=th["laplace_alpha"], mode=mode, **extra)
    return build


for _name, _mode, _extra in [
        ("LearnJT_direct", "scaffold_direct", {}),
        ("LearnJT_LT", "lt", {}),
        ("LearnJT_FLT", "flt", {}),
        ("LearnJT_NMI_GTest", "nmi_gtest", {}),
        ("LearnJT_Screened", "direct", dict(screening="gtest", screen_form="ktree"))]:
    _impl = "LearnScaffoldDirect" if _mode == "scaffold_direct" else "LearnScaffoldAdaptive"
    _register(_name, "learner", _jt_learner(_mode, **_extra), _impl,
              (_JT_K, _ALPHA), "learner")


def _jt_sampler(partial, mpc):
    def build(c):
        from pateda.sampling import SampleBayesianNetwork
        th, n = c["theta"], c["pop_size"]
        if partial:
            from pateda.sampling.partial import (
                SampleDifferentCliquePartial, SampleEntropyCliquePartial,
                SampleInvEntropyCliquePartial)
            kw = dict(n_samples=n, k=th["jt_k_blocks"], forbid_current=True)
            sel = th["jt_clique_sel"]
            base = (SampleInvEntropyCliquePartial(**kw) if sel == "inv"
                    else SampleEntropyCliquePartial(**kw) if sel == "entropy"
                    else SampleDifferentCliquePartial(clique_selection="uniform", **kw))
        else:
            base = SampleBayesianNetwork(n_samples=n)
        if mpc:
            from pateda.sampling.bounded_bn_mpc import SampleBNWithMPC
            return SampleBNWithMPC(base_sampler=base, n_samples=n)
        return base
    return build


_PART = (_I("jt_k_blocks", 1, 6, 1, "cliques resampled per solution (partial sampling)"),
         _C("jt_clique_sel", ("inv", "entropy", "uniform"), "inv", "clique-selection rule"))
_register("SampleJTPartial", "sampler", _jt_sampler(True, False), "SampleInvEntropyCliquePartial",
          _PART, "sampler")
_register("SampleJTMPC", "sampler", _jt_sampler(False, True), "SampleBNWithMPC", (), "sampler")
_register("SampleJTPartialMPC", "sampler", _jt_sampler(True, True), "SampleBNWithMPC",
          _PART, "sampler")

# ---- mixture of trees ----------------------------------------------------------------
_register("LearnMixtureTrees", "learner",
          lambda c: __import__("pateda.learning", fromlist=["LearnMixtureTrees"]).LearnMixtureTrees(
              n_components=c["theta"]["mt_n_trees"], weight_learning=c["theta"]["mt_weights"],
              alpha=c["theta"]["laplace_alpha"]),
          "LearnMixtureTrees",
          (_I("mt_n_trees", 2, 10, 3, "trees in the mixture"),
           _C("mt_weights", ("uniform", "em"), "uniform", "mixture-weight learning"), _ALPHA),
          "learner")
_register("SampleMixtureTrees", "sampler",
          lambda c: __import__("pateda.sampling", fromlist=["SampleMixtureTrees"]).SampleMixtureTrees(
              n_samples=c["pop_size"]),
          "SampleMixtureTrees", (), "sampler")

# ---- hBOA-Light A1-A5 ---------------------------------------------------------------
_HB_ARGS = {
    "A1": dict(method="dt", local_structure="dt", fast_local_scoring=True),
    "A2": dict(method="dg", local_structure="dg"),
    "A3": dict(method="dg", local_structure="dg", fast_local_scoring=True),
    "A4": dict(method="dg", local_structure="dg", split_score="mdl"),
    "A5": dict(method="dg_ndg", local_structure="dg"),
}


def _hboa_light(variant):
    def build(c):
        from pateda.learning.hboa import LearnHBOALight
        th = c["theta"]
        kw = dict(_HB_ARGS[variant])
        if variant == "A2":
            kw["candidate_parents"] = f"mi:{th['hboa_top_k']}"
        if variant == "A4":
            kw["max_leaves"] = th["hboa_max_leaves"]
        return LearnHBOALight(max_parents=th["max_parents"], alpha=th["laplace_alpha"], **kw)
    return build


for _v in _HB_ARGS:
    _extra = {"A2": (_I("hboa_top_k", 3, 30, 10, "MI candidate parents (A2)"),),
              "A4": (_I("hboa_max_leaves", 4, 128, 32, "leaf cap (A4)", log=True),)}.get(_v, ())
    _register(f"LearnHBOALight_{_v}", "learner", _hboa_light(_v), "LearnHBOALight",
              (G._mp(6), _ALPHA) + _extra, "learner")
_register("SampleLocalStructureBN", "sampler",
          lambda c: __import__("pateda.sampling", fromlist=["x"]).SampleLocalStructureBN(
              n_samples=c["pop_size"]),
          "SampleLocalStructureBN", (), "sampler")

# ---- replacement / seeding / local search / mutation / wrapper -----------------------
_register("ParentOffspring",
          "replacement",
          lambda c: __import__("pateda.replacement", fromlist=["x"]).ParentOffspringReplacement(),
          "ParentOffspringReplacement")
_register("Crowding", "replacement",
          lambda c: __import__("pateda.replacement", fromlist=["x"]).DeterministicCrowdingReplacement(),
          "DeterministicCrowdingReplacement")
_register("ArchiveInit", "seeding",
          lambda c: __import__("pateda.seeding", fromlist=["x"]).LocalSearchArchiveInit(),
          "LocalSearchArchiveInit")
_register("GuidedHC", "local_opt",
          lambda c: __import__("pateda.local_optimization", fromlist=["x"]).GuidedHC(
              frac=c["theta"]["guided_frac"], trunc=c["theta"]["guided_trunc"]),
          "GuidedHC",
          (_F("guided_frac", 0.02, 1.0, 0.1, "fraction of the population climbed", log=True),
           _F("guided_trunc", 0.1, 1.0, 0.3, "fraction defining the bit support")))
_register("NoveltyMutation", "mutation",
          lambda c: __import__("pateda.mutation", fromlist=["x"]).NoveltyMutation(
              max_flips=c["theta"]["novelty_max_flips"]),
          "NoveltyMutation",
          (_I("novelty_max_flips", 1, 16, 8, "largest number of flipped bits"),))
# ArchiveLearning wraps the learning stage: a modop applied by build_components.
_register("ArchiveLearning", "modop", None, "ArchiveLearning",
          (_F("archive_beta", 0.0, 10.0, 2.0, "softmax inverse temperature"),
           _F("archive_mix", 0.0, 1.0, 1.0, "fraction of the sample drawn from the archive")),
          "modop")


# ---- extended production rules -------------------------------------------------------
def extended_rules() -> Dict[str, List[List[str]]]:
    """A copy of :data:`~pateda.pipelines.grammar.RULES` widened with the terminals above
    (a model block may be followed by the optional ``ArchiveLearning`` wrapper)."""
    R = {k: [list(p) for p in v] for k, v in G.RULES.items()}
    R["Seeding"] += [["ArchiveInit"]]
    R["Replacement"] += [["RTR"], ["ParentOffspring"], ["Crowding"]]
    R["LocalOpt"] += [["GuidedHC"]]
    R["MutationOpt"] += [["NoveltyMutation"]]
    R["JTLearner"] = [["LearnJT_direct"], ["LearnJT_LT"], ["LearnJT_FLT"],
                      ["LearnJT_NMI_GTest"], ["LearnJT_Screened"]]
    R["JTBlock"] = [["JTLearner", s] for s in
                    ("SampleBN", "SampleJTPartial", "SampleJTMPC", "SampleJTPartialMPC")]
    R["MTBlock"] = [["LearnMixtureTrees", "SampleMixtureTrees"]]
    R["HBOALightBlock"] = [[f"LearnHBOALight_{v}", "SampleLocalStructureBN"] for v in _HB_ARGS]
    blocks = [p[0] for p in R["ModelBlock"]] + ["JTBlock", "MTBlock", "HBOALightBlock"]
    R["ModelBlock"] = [[b, "ArchiveOpt"] for b in blocks]
    R["ArchiveOpt"] = [["empty"], ["ArchiveLearning"]]
    return R
