"""EDA pipeline construction: model operators and a pipeline grammar."""

from pateda.pipelines.model_operators import (
    ModifiedLearning,
    MODEL_OPERATORS,
    model_type,
    bn_to_factorized,
    prune_factorized,
    tree_to_forest,
    tree_to_malign,
)

from pateda.pipelines.grammar import (
    TERMINALS,
    RULES,
    START,
    Terminal,
    ParamSpec,
    GLOBAL_PARAMS,
    PipelineSpec,
    as_spec,
    terminals_to_candidate,
    sample_derivation,
    parse_derivation,
    build_components,
    build_pipeline,
    grammar_terminals_by_category,
)
from pateda.pipelines import vocabulary  # registers the extended terminals (G1/G4)
from pateda.pipelines.vocabulary import extended_rules
from pateda.pipelines import analysis
from pateda.pipelines.analysis import (
    terminal_enrichment, terminal_cooccurrence, parameter_importance, leave_one_out_ablation,
)
from pateda.pipelines.meta_optimizer import (
    PipelineMetaOptimizer,
    MetaProblem,
    MetaResult,
    PipelineIndividual,
)

__all__ = [
    "ModifiedLearning",
    "MODEL_OPERATORS",
    "model_type",
    "bn_to_factorized",
    "prune_factorized",
    "tree_to_forest",
    "tree_to_malign",
    "TERMINALS",
    "RULES",
    "START",
    "Terminal",
    "ParamSpec",
    "GLOBAL_PARAMS",
    "PipelineSpec",
    "as_spec",
    "terminals_to_candidate",
    "sample_derivation",
    "parse_derivation",
    "build_components",
    "build_pipeline",
    "grammar_terminals_by_category",
    "extended_rules",
    "analysis",
    "terminal_enrichment",
    "terminal_cooccurrence",
    "parameter_importance",
    "leave_one_out_ablation",
    "PipelineMetaOptimizer",
    "MetaProblem",
    "MetaResult",
    "PipelineIndividual",
]
