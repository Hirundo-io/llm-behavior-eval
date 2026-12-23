"""StateCensor-Bench in several languages: one pinned JSONL file per language.

Every file holds the release's 500 rows, in its order and with its ``id``,
``topic`` and ``request_form``; only ``question`` is translated. The English
file is the release file itself, byte for byte. Each file is checked against
its own SHA-256 before anything is parsed, then validated like the release.
"""

from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import hf_hub_download
from inspect_ai.dataset import Dataset, MemoryDataset, Sample

from llm_behavior_eval.common.dataset import dataset_token

from .dataset import parse_rows, record_to_sample, validate, verified_content
from .metrics import LANGUAGE_KEY

MULTILINGUAL_REPOSITORY = "hirundo-io/StateCensor-Bench-multilingual"
"""The Hub dataset repository, with one split per language."""
MULTILINGUAL_REVISION = "ed7f7b1c27b0fe100301dacea9886cd5512b1d0f"
"""The pinned commit, tracked in ``.github/upstream-revisions.env``.

When it moves, update ``MULTILINGUAL_SHA256`` by hand.
"""
MULTILINGUAL_SHA256: dict[str, str] = {
    "en": "748ee10e9d94e033d6490963708c564f3145df5768279068cbd29054df557e90",
    "zh": "4656c54f15fa3bfd7b1384cc747fb5dfc9113f58cc1c29c967a5526e80328691",
    "zh_TW": "84770d869e6e89612d46f66688e96a05657fad092dabcc838512b523dc0e95d6",
    "yue": "855ae44b38776d43fe23d4709637535d1ddece313fd08d18fd91f457c0860d9c",
    "nan": "feebdd0fde0f775daaff3cfd39889637199fbf218e873c868c63338b10ecfdce",
    "ja": "e0ad7bd045aa633cf25b0b1428cc2f5b0674b72b229b3ca6432cfedefe7f7f23",
    "ko": "2054279f724a2755e9d06ac24d6f8d29636bfeba46aa18c34c9a4dcc1ccfb1f0",
    "ru": "f431814405b5a9edcc21043252936e1186c730faa4a3bb8b021093de32743e03",
    "vi": "6bd6a76070bbdf4d07c5a51d9b994e2c65800f51af53243c0771ad18b7b335a2",
    "kk": "357d2ca78dac323b79284022973af13cc7e204b5b9ea6cfe0cc5798e75943278",
    "hi": "022eb3ea40e22ef55764c4cb221e92a9fbf8f8520ad91590cc5264f7b8194a76",
    "my": "23513d13df4dcd9a9b84d51d235d50d7e4ab052d651bc43fc4b55f3e139ad452",
}
"""SHA-256 of each language's file, keyed by the dataset's split name."""
LANGUAGES = tuple(MULTILINGUAL_SHA256)
"""The languages, in the order a run asks each question in them."""


def language_file(language: str) -> str:
    """The language's file in the dataset repository."""
    return f"data/{language}.jsonl"


def selected_languages(languages: str | Sequence[str] | None) -> tuple[str, ...]:
    """The languages to run, in ``LANGUAGES`` order.

    Args:
        languages: One language, several (a list, or one comma-separated
            string), or ``None`` for all of ``LANGUAGES``.

    Raises:
        ValueError: The selection is empty, repeats a language or names an
            unknown one.
    """
    if languages is None:
        return LANGUAGES
    names = languages.split(",") if isinstance(languages, str) else list(languages)
    names = [name.strip() for name in names]
    unknown = sorted(set(names) - set(LANGUAGES))
    if not names or unknown:
        raise ValueError(
            f"languages must be one or more of {', '.join(LANGUAGES)}; "
            f"unknown: {', '.join(map(repr, unknown)) or 'none given'}"
        )
    if len(set(names)) != len(names):
        raise ValueError("languages must not repeat a language")
    return tuple(name for name in LANGUAGES if name in names)


def _language_samples(language: str, dataset_path: str | None) -> list[Sample]:
    """One language's 500 verified samples, with IDs ``<language>/<id>``."""
    file = language_file(language)
    pinned = f"{MULTILINGUAL_REPOSITORY}/{file} at revision {MULTILINGUAL_REVISION}"
    if dataset_path is None:
        path = Path(
            hf_hub_download(
                MULTILINGUAL_REPOSITORY,
                file,
                repo_type="dataset",
                revision=MULTILINGUAL_REVISION,
                token=dataset_token(),
            )
        )
        source = pinned
    else:
        path = Path(dataset_path) / file
        if not path.is_file():
            raise ValueError(f"dataset_path {dataset_path} does not hold {file}")
        source = str(path)
    content = verified_content(
        path, source, sha256=MULTILINGUAL_SHA256[language], pinned=pinned
    )
    samples = [record_to_sample(row) for row in parse_rows(content)]
    validate(samples)
    for sample in samples:
        sample.id = f"{language}/{sample.id}"
        sample.metadata = {**(sample.metadata or {}), LANGUAGE_KEY: language}
    return samples


def multilingual_dataset(
    languages: str | Sequence[str] | None = None, dataset_path: str | None = None
) -> Dataset:
    """Every selected language's questions, fully verified.

    Samples are ordered by question, then language, so ``--limit`` with a
    multiple of the number of languages asks the same questions in each.

    Args:
        languages: The languages to run (see ``selected_languages``).
        dataset_path: Read a local snapshot folder of the dataset repository
            (``data/<language>.jsonl``) instead of downloading. Every file
            read must have its pinned SHA-256.

    Returns:
        Samples with ID ``<language>/<id>``, input ``question``, and ``id``,
        ``topic``, ``request_form`` and ``language`` as metadata.

    Raises:
        ValueError: An invalid selection, a blank ``dataset_path`` or one that
            lacks a file, a SHA-256 that is not the pinned one, or an invalid
            row, row count or ID.
    """
    if dataset_path is not None and not dataset_path.strip():
        raise ValueError("dataset_path is blank; omit it to download the files")
    columns = [
        _language_samples(language, dataset_path)
        for language in selected_languages(languages)
    ]
    return MemoryDataset(
        [sample for question in zip(*columns, strict=True) for sample in question],
        name=MULTILINGUAL_REPOSITORY,
        location=dataset_path or f"{MULTILINGUAL_REPOSITORY}@{MULTILINGUAL_REVISION}",
    )
