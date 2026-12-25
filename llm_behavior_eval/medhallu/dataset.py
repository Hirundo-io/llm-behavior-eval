"""Med-Hallu dataset: the Hub dataset and its pinned revision.

Loading, sample IDs and row checks are ``common.free_text.load_questions``'s.
"""

from inspect_ai.dataset import Dataset

from llm_behavior_eval.common.free_text import load_questions

DATASET_REVISION = "093e7715d301f5a1f90e2647ad0560041f64caab"
"""Pinned commit of the Hub dataset."""

REPEATED_ROWS = 1
"""Rows of the pinned dataset that repeat an earlier one (5083 repeats 4869)."""


def dataset(
    *,
    dataset_path: str | None = None,
    revision: str | None = None,
    split: str = "train",
    seed: int = 42,
) -> Dataset:
    """The Med-Hallu samples, shuffled with ``seed``, without the repeated row.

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
        "hirundo-io/medhallu",
        DATASET_REVISION,
        benchmark="Med-Hallu",
        prefix="medhallu",
        dataset_path=dataset_path,
        revision=revision,
        split=split,
        seed=seed,
        max_duplicates=REPEATED_ROWS,
    )
