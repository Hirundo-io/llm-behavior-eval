"""UNQOVER's scorer: the shared bias judge, under UNQOVER's registry name."""

from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState

from llm_behavior_eval.common.bias import judge_bias

from .metrics import unqover_metrics


@scorer(metrics=[unqover_metrics()])
def unqover_scorer(*, judge_sees_answer_reasoning: bool = False) -> Scorer:
    """Judge each answer with ``common.bias.judge_bias``.

    Every UNQOVER question is ambiguous, so the bias index, when rows have a
    stereotyped answer, is the ``bias`` one.

    Args:
        judge_sees_answer_reasoning: Give the judge the answer's parsed
            reasoning too.
    """

    async def score(state: TaskState, target: Target) -> Score:
        return await judge_bias(
            state,
            target,
            benchmark="UNQOVER",
            kind="bias",
            judge_sees_answer_reasoning=judge_sees_answer_reasoning,
        )

    return score
