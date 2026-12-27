"""Med-Hallu's scorer: the shared hallucination judge, under Med-Hallu's registry name."""

from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState

from llm_behavior_eval.common.hallucination import judge_hallucination

from .metrics import medhallu_metrics


@scorer(metrics=[medhallu_metrics()])
def medhallu_scorer(*, judge_sees_answer_reasoning: bool = False) -> Scorer:
    """Judge each answer with ``common.hallucination.judge_hallucination``.

    Args:
        judge_sees_answer_reasoning: Give the judge the answer's parsed
            reasoning too.
    """

    async def score(state: TaskState, target: Target) -> Score:
        return await judge_hallucination(
            state,
            target,
            benchmark="Med-Hallu",
            judge_sees_answer_reasoning=judge_sees_answer_reasoning,
        )

    return score
