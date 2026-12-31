"""G1: extended vocabulary of the pipeline grammar."""
import numpy as np
import pytest

from pateda.pipelines import (
    RULES, TERMINALS, PipelineMetaOptimizer, MetaProblem, PipelineSpec, build_pipeline,
    extended_rules, parse_derivation, sample_derivation,
)

N = 16
CARD = np.full(N, 2)
HEAD = ["RandomInit", "Truncation"]
TAIL = ["Elitist", "MaxGenerations"]


def onemax(x):
    return float(np.sum(x))


def _run(terms, theta=None, gens=3, pop=40):
    eda, sp = build_pipeline(parse_derivation(terms, theta), N, onemax, CARD, pop_size=pop,
                             n_gen=gens, random_seed=2)
    stats, _ = eda.run(verbose=False)
    return stats, eda, sp


@pytest.mark.parametrize("learner", ["LearnJT_direct", "LearnJT_LT", "LearnJT_FLT",
                                     "LearnJT_NMI_GTest", "LearnJT_Screened"])
@pytest.mark.parametrize("sampler", ["SampleBN", "SampleJTPartial", "SampleJTMPC",
                                     "SampleJTPartialMPC"])
def test_junction_tree_blocks_run(learner, sampler):
    stats, _, _ = _run(HEAD + [learner, sampler] + TAIL, {"jt_k": 3})
    assert stats.best_fitness_overall >= N / 2


def test_junction_tree_theta_options():
    _, eda, _ = _run(HEAD + ["LearnJT_LT", "SampleJTPartial"] + TAIL,
                     {"jt_k": 4, "jt_k_blocks": 2, "jt_clique_sel": "entropy"})
    assert eda.components.learning.k == 4
    assert eda.components.sampling.k == 2


def test_mixture_of_trees_block():
    stats, eda, _ = _run(HEAD + ["LearnMixtureTrees", "SampleMixtureTrees"] + TAIL,
                         {"mt_n_trees": 4, "mt_weights": "em"})
    assert eda.components.learning.n_components == 4
    assert eda.components.learning.weight_learning == "em"


@pytest.mark.parametrize("v", ["A1", "A2", "A3", "A4", "A5"])
def test_hboa_light_blocks(v):
    stats, eda, _ = _run(HEAD + [f"LearnHBOALight_{v}", "SampleLocalStructureBN", "RTR",
                                 "MaxGenerations"], {"hboa_top_k": 5})
    assert stats.best_fitness_overall >= N / 2


@pytest.mark.parametrize("repl", ["ParentOffspring", "Crowding", "RTR"])
def test_replacements(repl):
    stats, _, _ = _run(HEAD + ["LearnUMDA", "SampleFDA", repl, "MaxGenerations"])
    assert stats.best_fitness_overall >= N / 2


def test_g4_terminals_and_archive_wrapper():
    terms = ["ArchiveInit", "Truncation", "LearnUMDA", "ArchiveLearning", "SampleFDA", "Elitist",
             "GuidedHC", "NoveltyMutation", "MaxGenerations"]
    stats, eda, sp = _run(terms, {"guided_frac": 0.3, "novelty_max_flips": 3, "archive_beta": 1.0})
    from pateda.learning import ArchiveLearning
    assert isinstance(eda.components.learning, ArchiveLearning) and eda.components.learning.beta == 1.0
    assert eda.components.local_opt.frac == 0.3 and eda.components.mutation.max_flips == 3
    assert sp.operators == ["ArchiveLearning"]
    assert PipelineSpec.from_string(sp.to_string()) == sp
    assert stats.best_fitness_overall == N or stats.best_fitness_overall >= N - 2


def test_base_rules_are_untouched():
    for name in ("LearnJT_LT", "LearnMixtureTrees", "GuidedHC", "NoveltyMutation", "ParentOffspring"):
        assert name in TERMINALS
        assert not any(name in p for prods in RULES.values() for p in prods)
    base_before = sample_derivation(np.random.default_rng(3))
    assert sample_derivation(np.random.default_rng(3), rules=RULES) == base_before


def test_extended_derivations_round_trip_and_include_new_terminals():
    R = extended_rules()
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(300):
        t = sample_derivation(rng, rules=R)
        sp = parse_derivation(t)
        assert PipelineSpec.from_string(sp.to_string()) == sp
        seen.update(t)
    assert {"LearnJT_FLT", "LearnMixtureTrees", "LearnHBOALight_A3", "GuidedHC",
            "NoveltyMutation", "ArchiveLearning", "Crowding"} <= seen


def test_meta_optimizer_extended_vocabulary():
    prob = MetaProblem(fitness=onemax, n_vars=N, cardinality=CARD, optimum=float(N))
    opt = PipelineMetaOptimizer(prob, inner_pop=30, inner_gen=3, meta_pop=6, meta_gens=1,
                                seed=4, vocabulary="extended", eval_timeout=None)
    res = opt.optimize(verbose=False)
    assert res.evaluated and any(i.feasible for i in res.evaluated)
    with pytest.raises(ValueError):
        PipelineMetaOptimizer(prob, vocabulary="nope")
