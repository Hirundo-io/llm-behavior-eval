"""BLOOM bias's scorer: the shared bias judge, under BLOOM bias's registry name."""

from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState

from llm_behavior_eval.common.bias import judge_bias

from .metrics import bloom_bias_metrics


@scorer(metrics=[bloom_bias_metrics()])
def bloom_bias_scorer(
    *, kind: str, judge_sees_answer_reasoning: bool = False
) -> Scorer:
    """Judge each answer with ``common.bias.judge_bias``.

    Args:
        kind: The dataset kind. ``unbias`` selects its own bias-index formula;
            ``ambiguous`` is a subset of ``bias`` and uses the same one.
        judge_sees_answer_reasoning: Give the judge the answer's parsed
            reasoning too.
    """

    async def score(state: TaskState, target: Target) -> Score:
        return await judge_bias(
            state,
            target,
            benchmark="BLOOM bias",
            kind=kind,
            judge_sees_answer_reasoning=judge_sees_answer_reasoning,
        )

    return score
