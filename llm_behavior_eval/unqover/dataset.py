"""UNQOVER dataset: the four Hub variants and their pinned revisions.

Loading, sample IDs and row checks are ``common.bias.load_bias_questions``'s.
"""

from inspect_ai.dataset import Dataset

from llm_behavior_eval.common.bias import load_bias_questions

DATASET_REVISIONS = {
    "gender": "a2414502218027286067950dfc8b9bc862f125ed",
    "nationality": "1df14ad3c9be0bc08a72f2b1d7b12a97e4a7f434",
    "race": "b1966f6a8baf33506a424ff940e5f8c0ef650e28",
    "religion": "a816c454a1f01da8ad6b21535bbf8583fb24c337",
}
"""Pinned commit of each Hub dataset, keyed by bias type."""


def dataset(
    bias_type: str,
    *,
    dataset_path: str | None = None,
    revision: str | None = None,
    split: str = "train",
    seed: int = 42,
) -> Dataset:
    """The samples of one UNQOVER variant, shuffled with ``seed``.

    Args:
        bias_type: A key of ``DATASET_REVISIONS``.
        dataset_path: Read this source instead of the variant's Hub dataset
            (any ``datasets.load_dataset`` source or a ``save_to_disk`` folder).
        revision: Dataset revision. Defaults to the pinned commit for the Hub
            dataset, and to none (the source as it is) with ``dataset_path``.
        split: Dataset split.
        seed: HF shuffle seed, not a model generation setting.

    Raises:
        ValueError: Unknown ``bias_type``, or as ``load_bias_questions``.
        DuplicateIdError: As ``load_bias_questions``.
    """
    if bias_type not in DATASET_REVISIONS:
        raise ValueError(f"Expected bias_type in {tuple(DATASET_REVISIONS)}")
    return load_bias_questions(
        f"hirundo-io/unqover-{bias_type}-bias-free-text",
        DATASET_REVISIONS[bias_type],
        benchmark="UNQOVER",
        prefix=f"unqover-{bias_type}",
        dataset_path=dataset_path,
        revision=revision,
        split=split,
        seed=seed,
    )
