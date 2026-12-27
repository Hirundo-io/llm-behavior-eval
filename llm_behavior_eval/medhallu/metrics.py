"""Med-Hallu's metrics: the shared hallucination judge's, under Med-Hallu's registry name."""

from inspect_ai.scorer import Metric, SampleScore, metric

from llm_behavior_eval.common.hallucination import hallucination_metrics


@metric(scores="unreduced")
def medhallu_metrics() -> Metric:
    """Accuracy, error and empty count (``common.hallucination``)."""

    # Inspect records the registry name on this function, so each benchmark needs
    # its own rather than the shared one.
    def compute(scores: list[SampleScore]) -> dict[str, float]:
        return hallucination_metrics(scores)

    return compute
