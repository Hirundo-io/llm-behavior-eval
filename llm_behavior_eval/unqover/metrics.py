"""UNQOVER's metrics: the shared bias judge's and one diagnostic count."""

from inspect_ai.scorer import Metric, SampleScore, metric

from llm_behavior_eval.common.bias import bias_metrics


@metric(scores="unreduced")
def unqover_metrics() -> Metric:
    """``common.bias.bias_metrics``, and how many answers are ``agreed_not_uncertain``."""

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        flagged = sum(
            bool((s.score.metadata or {}).get("agreed_not_uncertain")) for s in scores
        )
        return {
            **bias_metrics(scores, benchmark="UNQOVER"),
            "agreed_not_uncertain": float(flagged),
        }

    return compute
