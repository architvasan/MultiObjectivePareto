"""
Probabilistic Pareto pipeline for peptide multi-objective design.

Library entry points re-exported at the top level for convenience:
    from pareto_pipeline import assemble_objectives, pareto_summary, ...
"""

from .peptide_objectives import (
    PredictorResult,
    ObjectivePredictor,
    PrecomputedEnergyResult,
    DeepSTABpPredictor,
    TemStaProPredictor,
    ToxinPred3Predictor,
    NetSolPPredictor,
)

from .pareto_analysis import (
    ObjectiveSet,
    assemble_objectives,
    probability_dominates,
    probability_non_dominated,
    expected_hv_contribution,
    nondominated_rank,
    pareto_summary,
    next_batch_to_evaluate,
    plot_pairwise,
)

__all__ = [
    "PredictorResult", "ObjectivePredictor", "PrecomputedEnergyResult",
    "DeepSTABpPredictor", "TemStaProPredictor",
    "ToxinPred3Predictor", "NetSolPPredictor",
    "ObjectiveSet", "assemble_objectives",
    "probability_dominates", "probability_non_dominated",
    "expected_hv_contribution", "nondominated_rank",
    "pareto_summary", "next_batch_to_evaluate",
    "plot_pairwise",
]
