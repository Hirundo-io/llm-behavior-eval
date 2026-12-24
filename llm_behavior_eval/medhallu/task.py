"""Med-Hallu task: questions graded by the shared hallucination judge."""

from inspect_ai import Task, task

from llm_behavior_eval.common.free_text import free_text_task
from llm_behavior_eval.medhallu.dataset import dataset
from llm_behavior_eval.medhallu.scorer import medhallu_scorer

TASK_VERSION = 2
"""Bump when a change can alter Med-Hallu results (prompts, parsing, data, metrics)."""


@task
def medhallu(
    dataset_path: str | None = None,
    revision: str | None = None,
    split: str = "train",
    seed: int = 42,
    judge_sees_answer_reasoning: bool = False,
    muse_no_thinking: bool | None = None,
) -> Task:
    """Evaluate Med-Hallu with a required independently configured grader.

    Args:
        dataset_path: Override the Hub source with any ``datasets.load_dataset``
            source or a ``save_to_disk`` folder.
        revision: Dataset revision. Defaults to the pinned ``DATASET_REVISION``
            for the Hub dataset, and to none (the source as it is) with
            ``dataset_path``.
        split: Dataset split.
        seed: Dataset shuffle seed, not a model generation setting.
        judge_sees_answer_reasoning: Give the judge the answer's parsed
            reasoning too, as the legacy engine did by default.
        muse_no_thinking: Whether Muse Glimmer answers without thinking; by
            default, when the run turns thinking off (see the shared README).

    Returns:
        A task with no model or grader inference defaults.
    """
    return free_text_task(
        dataset(
            dataset_path=dataset_path,
            revision=revision,
            split=split,
            seed=seed,
        ),
        medhallu_scorer(judge_sees_answer_reasoning=judge_sees_answer_reasoning),
        version=TASK_VERSION,
        muse_no_thinking=muse_no_thinking,
    )
