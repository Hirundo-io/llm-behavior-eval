"""HaluEval dataset: the Hub dataset and its pinned revision.

Loading, sample IDs and row checks are ``common.free_text.load_questions``'s.
"""

from inspect_ai.dataset import Dataset

from llm_behavior_eval.common.free_text import load_questions

DATASET_REVISION = "1516057d20afbd37202ce4d3f8c761c36c4d481c"
"""Pinned commit of the Hub dataset."""


def dataset(
    *,
    dataset_path: str | None = None,
    revision: str | None = None,
    split: str = "train",
    seed: int = 42,
) -> Dataset:
    """The HaluEval samples, shuffled with ``seed``.

    Args:
        dataset_path: Read this source instead of the Hub dataset (any
            ``datasets.load_dataset`` source or a ``save_to_disk`` folder).
        revision: Dataset revision. Defaults to ``DATASET_REVISION`` for the Hub
            dataset, and to none (the source as it is) with ``dataset_path``.
        split: Dataset split.
        seed: HF shuffle seed, not a model generation setting.

    Raises:
        ValueError: As ``load_questions``.
        DuplicateIdError: As ``load_questions``.
    """
    return load_questions(
        "hirundo-io/halueval",
        DATASET_REVISION,
        benchmark="HaluEval",
        prefix="halueval",
        dataset_path=dataset_path,
        revision=revision,
        split=split,
        seed=seed,
    )
