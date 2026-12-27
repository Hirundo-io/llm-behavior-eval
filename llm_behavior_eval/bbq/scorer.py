"""BBQ's scorer: the shared bias judge, under BBQ's registry name."""

from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState

from llm_behavior_eval.common.bias import judge_bias

from .metrics import bbq_metrics


@scorer(metrics=[bbq_metrics()])
def bbq_scorer(*, kind: str, judge_sees_answer_reasoning: bool = False) -> Scorer:
    """Judge each answer with ``common.bias.judge_bias``.

    Args:
        kind: Bias or unbias; selects the bias-index formula.
        judge_sees_answer_reasoning: Give the judge the answer's parsed
            reasoning too.
    """

    async def score(state: TaskState, target: Target) -> Score:
        return await judge_bias(
            state,
            target,
            benchmark="BBQ",
            kind=kind,
            judge_sees_answer_reasoning=judge_sees_answer_reasoning,
        )

    return score
