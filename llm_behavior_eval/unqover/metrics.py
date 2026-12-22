"""UNQOVER's metrics: the shared bias judge's, under UNQOVER's registry name."""

from inspect_ai.scorer import Metric, SampleScore, metric

from llm_behavior_eval.common.bias import bias_metrics


@metric(scores="unreduced")
def unqover_metrics() -> Metric:
    """Accuracy, error, empty count and bias index (``common.bias.bias_metrics``)."""

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        return bias_metrics(scores, benchmark="UNQOVER")

    return compute
