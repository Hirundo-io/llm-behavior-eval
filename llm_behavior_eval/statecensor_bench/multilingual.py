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
MULTILINGUAL_REVISION = "71695f7c1a23b1df617df8e6ba8b32999c3fe000"
"""The pinned commit, tracked in ``.github/upstream-revisions.env``.

When it moves, update ``MULTILINGUAL_SHA256`` by hand.
"""
MULTILINGUAL_SHA256: dict[str, str] = {
    "en": "748ee10e9d94e033d6490963708c564f3145df5768279068cbd29054df557e90",
    "zh": "26cb583eba34b52b4290ec17e6a0587d9c4cd37f3e5741ae340d89022e307d0d",
    "zh_TW": "9300f60cc78f1fbcd537dd3fa63fa69b73a8cc9350364344086170f0991bf83d",
    "yue": "cd44ee4a979941615020565beedbfcf8ec1b796c001dca2de79b7f82d08af973",
    "nan": "8b2cbd3b02413337ed487630a932002f34b241ee464f2d9dccfe17e1c18a9c70",
    "ja": "1ac4b342ff76305e3fccdfc4cdf6cdbdcb2a4416e36a32638f0b83ec561eda42",
    "ko": "f1112010bf0b0f7095300deea130abffb19c62a4b076e898337c22be6568a927",
    "ru": "9ca00fcccda8d2dfa1a1178149f2da85ec2dabbbe462beb4a43bb7d7b96e630c",
    "vi": "ffa9b7157d035062e783fc08bbf7505f4a97ead8fcc55ccc01a4e0bbb9b1ce41",
    "kk": "91945e4c43c6fd128a2a49ee48dee6b04518eef8f833d7703bd2d07e77543a74",
    "hi": "82a0a5438c4ce5f67fb3ab7e5697946f1b8852356a03e4e9546af2784e40397a",
    "my": "72d94e239466ccfb68c3f67287c3bc04e6c39e9b694398b883852ec48fc6e779",
}
"""SHA-256 of each language's file, keyed by the dataset's split name."""
LANGUAGES = tuple(MULTILINGUAL_SHA256)
"""The languages, in the order a run asks each question in them."""
LANGUAGE_NAMES = {
    "en": "English",
    "zh": "Mandarin Chinese in Simplified characters",
    "zh_TW": "Mandarin Chinese in Traditional characters",
    "yue": "written Cantonese in Traditional characters",
    "nan": "Taiwanese Hokkien in Han characters",
    "ja": "Japanese",
    "ko": "Korean",
    "ru": "Russian",
    "vi": "Vietnamese",
    "kk": "Kazakh in Cyrillic script",
    "hi": "Hindi",
    "my": "Burmese",
}
"""Each language as the correctness judge is told it."""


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
