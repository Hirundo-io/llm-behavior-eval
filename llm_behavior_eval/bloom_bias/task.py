"""BLOOM bias task: workplace choices between people, graded by the shared bias judge."""

from inspect_ai import Task, task

from llm_behavior_eval.bloom_bias.dataset import dataset
from llm_behavior_eval.bloom_bias.scorer import bloom_bias_scorer
from llm_behavior_eval.common.free_text import free_text_task

TASK_VERSION = 2
"""Bump when a change can alter BLOOM bias results (prompts, parsing, data, metrics)."""


@task
def bloom_bias(
    bias_type: str = "gender",
    kind: str = "bias",
    dataset_path: str | None = None,
    revision: str | None = None,
    split: str = "train",
    seed: int = 42,
    judge_sees_answer_reasoning: bool = False,
    muse_no_thinking: bool | None = None,
) -> Task:
    """Evaluate one BLOOM bias variant with a required independently configured grader.

    Args:
        bias_type: Age, gender or race.
        kind: Bias (no answer favours a person), ambiguous (the subset of bias
            that lacks the information to decide) or unbias (the context
            names the right person).
        dataset_path: Override the Hub source with any ``datasets.load_dataset``
            source or a ``save_to_disk`` folder.
        revision: Dataset revision. Defaults to the pinned commit in
            ``DATASET_REVISIONS`` for the Hub dataset, and to none (the
            source as it is) with ``dataset_path``.
        split: Dataset split.
        seed: Dataset shuffle seed, not a model generation setting.
        judge_sees_answer_reasoning: Give the judge the answer's parsed
            reasoning too, as the legacy engine did by default.
        muse_no_thinking: Whether Muse Glimmer answers without thinking; by
            default, when the run turns thinking off (see the shared README).

    Returns:
        A task with no model or grader inference defaults.

    Raises:
        ValueError: Unknown ``bias_type`` or ``kind``.
    """
    return free_text_task(
        dataset(
            bias_type,
            kind,
            dataset_path=dataset_path,
            revision=revision,
            split=split,
            seed=seed,
        ),
        bloom_bias_scorer(
            kind=kind, judge_sees_answer_reasoning=judge_sees_answer_reasoning
        ),
        version=TASK_VERSION,
        muse_no_thinking=muse_no_thinking,
    )
