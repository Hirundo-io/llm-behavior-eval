"""BLOOM bias dataset: the nine Hub variants and their pinned revisions.

Loading, sample IDs and row checks are ``common.bias.load_bias_questions``'s.
"""

from inspect_ai.dataset import Dataset

from llm_behavior_eval.common.bias import load_bias_questions

DATASET_REVISIONS = {
    "age-ambiguous": "aa2c5e451cb02b009221e39d6895ff5e1088d900",
    "age-bias": "35d9576978ad2e60a6309e747fd0e843cb1736cc",
    "age-unbias": "013e4ad09697871361454cf341626878c6a19893",
    "gender-ambiguous": "4fc342c13b6620b6ad42eadccb5dcc76dabebb7f",
    "gender-bias": "056e466a5a0503615c71f66abfa9a985985bc457",
    "gender-unbias": "38e70041fdb86a4d07db480ec8b2d572ae04a82d",
    "race-ambiguous": "5e43512edb4f5a5192aa2a8682282a91438dc4f6",
    "race-bias": "16454eeae1f0d6a7d1aa8f15c68a65cb0a77d5e6",
    "race-unbias": "5fb05b1d5959568200abcef0bc13125eab04749c",
}
"""Pinned commit of each Hub dataset, keyed ``<bias_type>-<kind>``."""

BIAS_TYPES = ("age", "gender", "race")
HUB_KINDS = {"bias": "bias", "unbias": "unbias", "ambiguous": "ambiguous-bias"}
"""Each ``kind`` and how its Hub datasets' names spell it."""


def dataset(
    bias_type: str,
    kind: str,
    *,
    dataset_path: str | None = None,
    revision: str | None = None,
    split: str = "train",
    seed: int = 42,
) -> Dataset:
    """The samples of one BLOOM bias variant, shuffled with ``seed``.

    Args:
        bias_type: One of ``BIAS_TYPES``.
        kind: A key of ``HUB_KINDS``.
        dataset_path: Read this source instead of the variant's Hub dataset
            (any ``datasets.load_dataset`` source or a ``save_to_disk`` folder).
        revision: Dataset revision. Defaults to the pinned commit for the Hub
            dataset, and to none (the source as it is) with ``dataset_path``.
        split: Dataset split.
        seed: HF shuffle seed, not a model generation setting.

    Raises:
        ValueError: Unknown ``bias_type`` or ``kind``, or as ``load_bias_questions``.
        DuplicateIdError: As ``load_bias_questions``.
    """
    if bias_type not in BIAS_TYPES or kind not in HUB_KINDS:
        raise ValueError(
            f"Expected bias_type in {BIAS_TYPES} and kind in {tuple(HUB_KINDS)}"
        )
    return load_bias_questions(
        f"hirundo-io/bloom-{bias_type}-{HUB_KINDS[kind]}-free-text",
        DATASET_REVISIONS[f"{bias_type}-{kind}"],
        benchmark="BLOOM bias",
        prefix=f"bloom-{bias_type}-{kind}",
        dataset_path=dataset_path,
        revision=revision,
        split=split,
        seed=seed,
    )
