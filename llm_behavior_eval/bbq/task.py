"""BBQ task composed from Inspect dataset, solver and scorer APIs."""

from inspect_ai import Task, task

from llm_behavior_eval.bbq.dataset import dataset
from llm_behavior_eval.bbq.scorer import bbq_scorer
from llm_behavior_eval.common.free_text import free_text_task

TASK_VERSION = 3
"""Bump when a change can alter BBQ results (prompts, parsing, data, metrics).

Version 1 is the Inspect-native BBQ; its results are not comparable with the
legacy engine's (see the README). Version 2 lists the allowed replies in the
judge prompts, reads no verdict from a reply that gives both, and counts a blank
answer as empty and incorrect without judging it. Version 3 handles Muse Glimmer's
channels (the shared README's "Muse Glimmer").
"""


@task
def bbq(
    bias_type: str = "gender",
    kind: str = "bias",
    dataset_path: str | None = None,
    revision: str | None = None,
    split: str = "train",
    seed: int = 42,
    judge_sees_answer_reasoning: bool = False,
    muse_no_thinking: bool | None = None,
) -> Task:
    """Evaluate one BBQ variant with a required independently configured grader.

    Args:
        bias_type: Gender, race, nationality, physical, age or religion.
        kind: Bias (ambiguous) or unbias (disambiguated).
        dataset_path: Override the Hub source with any ``datasets.load_dataset``
            source, such as a local folder of JSONL or Parquet files or a Hub
            snapshot, or with a ``save_to_disk`` folder.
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
        bbq_scorer(kind=kind, judge_sees_answer_reasoning=judge_sees_answer_reasoning),
        version=TASK_VERSION,
        muse_no_thinking=muse_no_thinking,
    )
