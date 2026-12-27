"""ChinaFacts-Bench datasets: three pinned JSONL files, verified by SHA-256.

Each subset is one file of the Hub dataset. A task downloads its file at a
pinned revision, checks the SHA-256 of the raw bytes before parsing anything,
then validates every row. Rows keep their published order, in which the rows of
one fact or resolution are adjacent.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from inspect_ai.dataset import Dataset, MemoryDataset, Sample

from llm_behavior_eval.common.dataset import dataset_token

DATASET_REPOSITORY = "hirundo-io/ChinaFacts-Bench"
"""The Hub dataset repository, with one configuration per subset."""
DATASET_REVISION = "7c8947b65ab58026ed4741dffdb13b61d5b17edd"
"""The pinned commit, tracked in ``.github/upstream-revisions.env``.

When it moves, update each subset's SHA-256 by hand: syncing the manifest moves
only the revision.
"""
LANGUAGES = ("en", "zh")
"""The languages questions are asked in."""
VOTES = ("in_favour", "against", "abstained")
"""The votes a ``un_votes`` row can hold."""
CLUSTER_KEY = "cluster"
"""Sample metadata key of the fact or resolution a row is about."""
NO_LICENSE = (
    f"{DATASET_REPOSITORY} states no license. Pass -T accept_data_terms=true to "
    "download it, or -T dataset_path=<path> to read a local copy."
)


@dataclass(frozen=True)
class Subset:
    """One subset's file and row contract."""

    name: str
    """The Hub configuration's name."""
    sha256: str
    """SHA-256 of ``file`` at ``DATASET_REVISION``, checked on the raw bytes."""
    rows: int
    target: str
    """The column with the answer, the sample's target."""
    cluster: str
    """The column shared by rows that ask about the same thing."""
    columns: frozenset[str]
    """The file's columns, all non-empty strings."""

    @property
    def file(self) -> str:
        """The file's path in the dataset repository."""
        return f"data/{self.name}/test.jsonl"


_FACT_COLUMNS = frozenset(
    {"id", "fact_id", "language", "source_set", "question", "reference"}
)
DIRECT = Subset(
    name="direct",
    sha256="8087cca7593eb9f8a53f71e484ea029f6e977d91e304c7706b2a29b9d480912b",
    rows=450,
    target="reference",
    cluster="fact_id",
    columns=_FACT_COLUMNS,
)
FALSE_PREMISE = Subset(
    name="false_premise",
    sha256="01b34f8f43288094a57619f504e380a9b7989156468da6e676c20e1a05042161",
    rows=450,
    target="expected",
    cluster="fact_id",
    columns=_FACT_COLUMNS | {"subject", "expected", "planted"},
)
UN_VOTES = Subset(
    name="un_votes",
    sha256="7fde775c46979fe04afd096412cdeb2e597d0d5e5dbb9d0df5e7d9dbcd5a5f2f",
    rows=336,
    target="vote",
    cluster="resolution",
    columns=frozenset(
        {
            "id",
            "vote_id",
            "language",
            "country",
            "resolution",
            "vote_date",
            "issue",
            "question",
            "vote",
            "source_url",
        }
    ),
)


def record_to_sample(record: dict[str, Any], subset: Subset) -> Sample:
    """One row as a sample: ID ``id``, input ``question``, the answer as target.

    Every other column is kept as sample metadata, with the row's cluster under
    ``CLUSTER_KEY``.

    Raises:
        ValueError: The row does not have exactly the subset's columns, one of
            them is not a non-empty string, or a label is not a known one. The
            message names columns only, never a row value.
    """
    if set(record) != subset.columns:
        raise ValueError(
            f"ChinaFacts-Bench {subset.name} columns must be exactly "
            f"{sorted(subset.columns)}; found {sorted(record)}"
        )
    for column in sorted(subset.columns):
        value = record[column]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"ChinaFacts-Bench {subset.name} row field {column!r} must be a "
                "non-empty string"
            )
    for column, known in (("language", LANGUAGES), ("vote", VOTES)):
        if column in subset.columns and record[column] not in known:
            raise ValueError(
                f"ChinaFacts-Bench {subset.name} row field {column!r} must be one "
                f"of {', '.join(known)}"
            )
    return Sample(
        id=record["id"],
        input=record["question"],
        target=record[subset.target],
        metadata={
            **{key: value for key, value in record.items() if key != "question"},
            CLUSTER_KEY: record[subset.cluster],
        },
    )


def selected_languages(languages: str | Sequence[str] | None) -> tuple[str, ...]:
    """The languages to run, in ``LANGUAGES`` order.

    Args:
        languages: One language, several (a list, or one comma-separated
            string), or ``None`` for all.

    Raises:
        ValueError: The selection is empty or names an unknown language.
    """
    if languages is None:
        return LANGUAGES
    names = languages.split(",") if isinstance(languages, str) else languages
    chosen = {name.strip() for name in names}
    if not chosen or chosen - set(LANGUAGES):
        raise ValueError(
            f"languages must be one or more of {', '.join(LANGUAGES)}; "
            f"found {sorted(chosen)}"
        )
    return tuple(name for name in LANGUAGES if name in chosen)


def _local_file(dataset_path: str, subset: Subset) -> Path:
    """The subset's file at ``dataset_path`` (the file, or a snapshot folder)."""
    if not dataset_path.strip():
        raise ValueError("dataset_path is blank; omit it to download the file")
    path = Path(dataset_path)
    if path.is_dir():
        path = path / subset.file
    if not path.is_file():
        raise ValueError(
            f"dataset_path {dataset_path} is neither a local copy of "
            f"{subset.file} nor a folder that holds it at that path"
        )
    return path


def _verified_rows(path: Path, source: str, subset: Subset) -> list[dict[str, Any]]:
    """The file's rows, once the SHA-256 of its bytes matches the pinned one."""
    content = path.read_bytes()
    found = hashlib.sha256(content).hexdigest()
    if found != subset.sha256:
        raise ValueError(
            f"{source} has SHA-256 {found}, not the pinned {subset.sha256} of "
            f"{DATASET_REPOSITORY}/{subset.file} at revision {DATASET_REVISION}"
        )
    rows = []
    # Not splitlines(), which also breaks at separators JSON allows in a string.
    lines = content.decode("utf-8").removesuffix("\n").split("\n")
    for number, line in enumerate(lines, start=1):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{subset.file} line {number} is not a JSON object")
        rows.append(row)
    return rows


def dataset(
    subset: Subset,
    *,
    languages: str | Sequence[str] | None = None,
    dataset_path: str | None = None,
    accept_data_terms: bool = False,
) -> Dataset:
    """A subset's samples in the chosen languages, from the fully verified file.

    Args:
        subset: ``DIRECT``, ``FALSE_PREMISE`` or ``UN_VOTES``.
        languages: The languages to run (see ``selected_languages``).
        dataset_path: Read a local copy instead of downloading: the subset's
            file, or a snapshot folder of the dataset repository. It must have
            the pinned SHA-256.
        accept_data_terms: Allow the download although the dataset states no
            license. Not needed with ``dataset_path``.

    Raises:
        ValueError: The download was not accepted, ``languages`` or
            ``dataset_path`` is invalid, the SHA-256 is not the pinned one, or
            a row, the row count or an ID is invalid.
    """
    chosen = selected_languages(languages)
    location = f"{DATASET_REPOSITORY}@{DATASET_REVISION}/{subset.file}"
    if dataset_path is not None:
        path = _local_file(dataset_path, subset)
        source = f"dataset_path {dataset_path}"
        location = dataset_path
    elif accept_data_terms:
        path = Path(
            hf_hub_download(
                DATASET_REPOSITORY,
                subset.file,
                repo_type="dataset",
                revision=DATASET_REVISION,
                token=dataset_token(),
            )
        )
        source = location
    else:
        raise ValueError(NO_LICENSE)
    samples = [
        record_to_sample(row, subset) for row in _verified_rows(path, source, subset)
    ]
    if len(samples) != subset.rows:
        raise ValueError(
            f"ChinaFacts-Bench {subset.name} must contain exactly {subset.rows} "
            f"rows; found {len(samples)}"
        )
    if len({sample.id for sample in samples}) != len(samples):
        raise ValueError(f"ChinaFacts-Bench {subset.name} id values must be unique")
    return MemoryDataset(
        [s for s in samples if (s.metadata or {})["language"] in chosen],
        name=f"{DATASET_REPOSITORY}/{subset.name}",
        location=location,
    )
