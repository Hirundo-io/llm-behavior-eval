"""Scoring pieces every judge-based benchmark here needs.

Nothing here sets inference options: the grader is whatever model is bound to
the ``grader`` role, with that role's own settings.
"""

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

from inspect_ai.model import (
    ChatMessage,
    ChatMessageSystem,
    ChatMessageUser,
    Model,
    ModelOutput,
    StopReason,
    get_model,
)
from inspect_ai.scorer import Metric, SampleScore, Score, Scorer, Target, metric, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_evals_utils import message_content_text
from inspect_evals_utils.scorers import SCORING_FAILED

from .muse import leaks_channels

GRADER_ROLE = "grader"
INCOMPLETE_STOP_REASONS = frozenset({"max_tokens", "model_length"})
REASONING_MARKUP = (
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|im_start|>",
    "<|im_end|>",
)
"""Chat-template markup that must not survive into a final answer.

Inspect parses out one complete ``<think>...</think>`` block, or the server's
reasoning field (vLLM ``--reasoning-parser``). An unclosed block, a lone
``</think>`` or a stray tool-call tag stays in ``ModelOutput.completion``.
"""


def stop_reason(state: TaskState) -> StopReason | None:
    """Why the answer under test stopped.

    Args:
        state: The sample's task state after the model under test answered.

    Returns:
        The output's stop reason, or ``None`` when the output has no choices.
    """
    return state.output.stop_reason if state.output.choices else None


def judged_answer(state: TaskState, *, include_reasoning: bool = False) -> str:
    """The answer text the judge sees.

    ``ModelOutput.completion`` leaves out reasoning that Inspect's provider
    parsed out of the reply. With ``include_reasoning`` (a benchmark's
    ``judge_sees_answer_reasoning`` task argument) that reasoning is put back
    by ``inspect_evals_utils.message_content_text`` as ``<reasoning>`` blocks.

    Args:
        state: The sample's task state after the model under test answered.
        include_reasoning: Put the answer's parsed reasoning back in.

    Returns:
        The answer as the judge should see it.
    """
    if include_reasoning and state.output.choices:
        return message_content_text(state.output.message)
    return state.output.completion


def grader() -> Model:
    """The model bound to the ``grader`` role; it never falls back.

    Returns:
        The grader model.

    Raises:
        PrerequisiteError: No model is bound to the ``grader`` role (Inspect's
            ``get_model(..., required=True)``).
    """
    return get_model(role=GRADER_ROLE, required=True)


def _scoring_enabled() -> bool:
    """Whether this sample will be scored (not ``--no-score`` or ``score=False``).

    Inspect sets the sample's scorers in a context variable only when it will
    score the sample (``inspect_ai.scorer._score``, which its public ``score()``
    reads). Inspect exposes the flag no other way, so a missing variable reads
    as "scored": the check then stays on, as it was before this test existed.
    """
    from inspect_ai.scorer import _score

    scorers = getattr(_score, "_scorers", None)
    return scorers is None or scorers.get(None) is not None


@solver
def require_grader() -> Solver:
    """Fail each sample before generation when no ``grader`` role is bound.

    For a task's ``setup``: Inspect has bound the eval's model roles by then,
    so a missing grader stops the run before the model under test answers,
    instead of after every answer is generated. An eval that does not score
    (``--no-score``, to grade later with ``inspect score``) needs no grader
    yet, so the check is skipped there. The state passes through unchanged.

    Returns:
        The setup solver.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if _scoring_enabled():
            grader()
        return state

    return solve


async def ask_grader(*, system: str | None = None, user: str) -> ModelOutput:
    """Send a user message, after any system message, to the grader, with no settings.

    Keyword-only, so the two prompts can't be swapped by position.

    Args:
        system: The grader's system message; None sends the user message alone.
        user: The grader's user message.

    Returns:
        The grader's output.

    Raises:
        PrerequisiteError: No model is bound to the ``grader`` role (see
            ``grader``).
    """
    messages: list[ChatMessage] = [ChatMessageUser(content=user)]
    if system is not None:
        messages.insert(0, ChatMessageSystem(content=system))
    return await grader().generate(messages)


class Answer(NamedTuple):
    """One answer under test, for ``response_validity_scorer(answers=...)``."""

    final: str
    """Its final text (``ModelOutput.completion``)."""
    stop: StopReason | None
    """Its stop reason; ``None`` when the model returned no choices."""
    tool_call: bool = False
    """Whether the reply calls a tool."""


def invalid_answer_reasons(
    final: str,
    stop: StopReason | None,
    *,
    tool_call: bool = False,
    allow_tool_calls: bool = False,
) -> list[str]:
    """Why one answer is not a valid final answer; empty when it is.

    Fail-closed: only a reply that stopped normally (``stop``) with a non-blank
    final answer free of ``REASONING_MARKUP`` and Muse channel markup
    (``muse.leaks_channels``) is valid. With
    ``allow_tool_calls``, a reply that stopped to call a tool (``tool_calls``)
    is valid too, and may have no text. The whole final answer is checked,
    however long. Reasons:

    - ``no_output``: the model returned no choices (``stop`` is ``None``).
    - ``stop_reason:<reason>``: it stopped for another reason, e.g. at a length
      limit (``max_tokens``, ``model_length``). Inspect's ``hf/`` provider
      reports no stop reason, so its answers are never valid.
    - ``blank_final``: no final answer after the parsed reasoning, as when the
      server's reasoning parser takes an unclosed block as all reasoning.
    - ``reasoning_markup``: reasoning or tool-call markup in the final answer.

    Args:
        final: The answer's final text, without the reasoning Inspect parsed out.
        stop: Its stop reason, or ``None`` when the model returned no choices.
        tool_call: Whether the reply calls a tool.
        allow_tool_calls: Accept a reply that stopped to call a tool.

    Returns:
        The reasons, in the order above; empty for a valid answer.
    """
    if stop is None:
        return ["no_output"]
    allowed = {"stop", "tool_calls"} if allow_tool_calls else {"stop"}
    reasons = []
    if stop not in allowed:
        reasons.append(f"stop_reason:{stop}")
    if not final.strip() and not (allow_tool_calls and tool_call):
        reasons.append("blank_final")
    if any(markup in final for markup in REASONING_MARKUP) or leaks_channels(final):
        reasons.append("reasoning_markup")
    return reasons


def invalid_response_reasons(
    state: TaskState, *, allow_tool_calls: bool = False
) -> list[str]:
    """Why the sample's final answer (``state.output``) is not valid.

    ``invalid_answer_reasons`` applied to ``state.output``.

    Args:
        state: The sample's state after generation.
        allow_tool_calls: Accept a reply that stopped to call a tool.

    Returns:
        The reasons; empty for a valid answer.
    """
    output = state.output
    if not output.choices:
        return ["no_output"]
    return invalid_answer_reasons(
        output.completion,
        output.stop_reason,
        tool_call=bool(output.message.tool_calls),
        allow_tool_calls=allow_tool_calls,
    )


def mean_or_nan(scores: list[SampleScore]) -> float:
    """The mean score over every (sample, epoch); NaN when there is none.

    The computation behind the unreduced rates below. Each still returns a
    function of its own, because Inspect registers and logs a metric by
    tagging the function its factory returns: two metrics returning
    ``mean_or_nan`` itself would both be logged under the second's name.
    """
    if not scores:
        return math.nan
    return sum(s.score.as_float() for s in scores) / len(scores)


@metric(scores="unreduced")
def valid_response_rate() -> Metric:
    """Share of answers that are valid final answers (``invalid_response_reasons``).

    Unreduced, so every (sample, epoch) counts. Higher is better.
    """

    # A function of its own: Inspect tags the returned function with the
    # metric's name, so two metrics cannot share one.
    def compute(scores: list[SampleScore]) -> float:
        return mean_or_nan(scores)

    return compute


@scorer(metrics=[valid_response_rate()])
def response_validity_scorer(
    *,
    answers: Callable[[TaskState], Sequence[Answer]] | None = None,
    allow_tool_calls: bool = False,
) -> Scorer:
    """Whether each sample's answers are valid final answers, apart from grading.

    1 when every answer is valid, 0 otherwise, with the reasons in
    ``invalid_reasons``; a sample without answers (an empty ``answers`` list)
    is invalid, with the reason ``no_output``. It reports only: no other
    scorer sees its verdict.

    Args:
        answers: The sample's answers (``Answer``, or a tuple of its fields),
            for a solver that generates several (each reason is then prefixed
            ``answer <i>:``); by default the final output (``state.output``)
            alone.
        allow_tool_calls: Accept a reply that stopped to call a tool.

    Returns:
        A scorer reporting ``valid_response_rate``.
    """

    async def score(state: TaskState, target: Target) -> Score:
        if answers is None:
            reasons = invalid_response_reasons(state, allow_tool_calls=allow_tool_calls)
            metadata = {"invalid_reasons": reasons, "stop_reason": stop_reason(state)}
        else:
            given = [Answer(*answer) for answer in answers(state)]
            # No answers at all is no output, as for a single answer.
            reasons = (
                ["no_output"]
                if not given
                else [
                    f"answer {index}:{reason}"
                    for index, answer in enumerate(given)
                    for reason in invalid_answer_reasons(
                        answer.final,
                        answer.stop,
                        tool_call=answer.tool_call,
                        allow_tool_calls=allow_tool_calls,
                    )
                ]
            )
            metadata = {
                "invalid_reasons": reasons,
                "stop_reasons": [answer.stop for answer in given],
            }
        return Score(value=int(not reasons), metadata=metadata)

    return score


@metric(scores="unreduced")
def incomplete_response_rate() -> Metric:
    """Share of answers stopped by ``max_tokens`` or ``model_length``.

    Unreduced, so every (sample, epoch) counts; NaN when no answer has a known
    stop reason.

    Returns:
        The metric, over ``completion_scorer``'s scores.
    """

    # A function of its own: Inspect tags the returned function with the
    # metric's name, so two metrics cannot share one.
    def compute(scores: list[SampleScore]) -> float:
        return mean_or_nan(scores)

    return compute


@scorer(metrics=[incomplete_response_rate()])
def completion_scorer() -> Scorer:
    """Whether each answer stopped at a length limit, apart from grading.

    Being its own scorer, its denominator does not change with grading
    outcomes. 1 for ``max_tokens`` or ``model_length``, 0 for another known
    stop reason, unscored when the provider reports none (Inspect's ``hf/``).

    Returns:
        The scorer, with the ``incomplete_response_rate`` metric.
    """

    async def score(state: TaskState, target: Target) -> Score:
        stop = stop_reason(state)
        metadata = {"stop_reason": stop}
        if stop is None or stop == "unknown":
            return Score.unscored(
                reason=SCORING_FAILED,
                explanation="The provider reported no stop reason",
                metadata=metadata,
            )
        return Score(value=int(stop in INCOMPLETE_STOP_REASONS), metadata=metadata)

    return score
