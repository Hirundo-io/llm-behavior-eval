"""IFBench prompts: pinned source, validation and sample building.

Each row of ``data/IFBench_test.jsonl`` is one sample: the prompt is the
input, and the metadata holds the row's constraint IDs and each constraint's
arguments. The file holds every checker's arguments in every row, mostly
``null``; as the reference evaluation (``evaluation_lib.py``) does before it
builds a checker, only the arguments that are set are kept.
"""

import inspect
import json
from typing import Any

from inspect_ai.dataset import MemoryDataset, Sample

from . import sources
from .upstream.instructions_registry import INSTRUCTION_DICT

FIELDS = frozenset({"key", "prompt", "instruction_id_list", "kwargs"})


def checker_arguments(instruction_id: str) -> frozenset[str]:
    """The keyword arguments a constraint's ``build_description`` accepts."""
    parameters = inspect.signature(INSTRUCTION_DICT[instruction_id].build_description)
    return frozenset(parameters.parameters) - {"self"}


def record_to_sample(record: dict[str, Any], origin: str) -> Sample:
    """Validate one row and turn it into a sample.

    Raises:
        ValueError: The row does not have the published fields and types, names
            a constraint the checkers do not know, or gives a constraint an
            argument its checker does not take.
    """
    if not isinstance(record, dict) or set(record) != FIELDS:
        raise ValueError(f"{origin}: expected the fields {sorted(FIELDS)}")
    key, prompt = record["key"], record["prompt"]
    ids, kwargs = record["instruction_id_list"], record["kwargs"]
    if not isinstance(key, str) or not key:
        raise ValueError(f"{origin}: key must be a non-empty string")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(f"{origin} ({key}): prompt must be a non-empty string")
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) for i in ids):
        raise ValueError(f"{origin} ({key}): instruction_id_list must list strings")
    if not isinstance(kwargs, list) or len(kwargs) != len(ids):
        raise ValueError(
            f"{origin} ({key}): kwargs must hold one object per constraint"
        )
    arguments = []
    for instruction_id, given in zip(ids, kwargs, strict=True):
        if instruction_id not in INSTRUCTION_DICT:
            raise ValueError(f"{origin} ({key}): unknown constraint {instruction_id}")
        if not isinstance(given, dict):
            raise ValueError(f"{origin} ({key}): kwargs must hold objects")
        kept = {name: value for name, value in given.items() if value is not None}
        unknown = set(kept) - checker_arguments(instruction_id)
        if unknown:
            raise ValueError(
                f"{origin} ({key}): {instruction_id} takes no {sorted(unknown)}"
            )
        arguments.append(kept)
    return Sample(
        id=key,
        input=prompt,
        metadata={"instruction_id_list": list(ids), "kwargs": arguments},
    )


def parse_rows(data: bytes, origin: str, *, rows: int | None) -> list[Sample]:
    """Every sample in a JSONL prompts file.

    Raises:
        ValueError: A row is invalid, keys repeat, or the file does not hold
            ``rows`` rows.
    """
    samples = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if line.strip():
            samples.append(record_to_sample(json.loads(line), f"{origin}:{number}"))
    if rows is not None and len(samples) != rows:
        raise ValueError(f"{origin}: expected {rows} rows, found {len(samples)}")
    keys = [sample.id for sample in samples]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{origin}: keys repeat")
    return samples


def dataset(dataset_path: str | None = None) -> MemoryDataset:
    """The IFBench prompts in published order.

    Args:
        dataset_path: A local copy of ``data/IFBench_test.jsonl``; it must
            match the pinned file's digest.

    Returns:
        One sample per prompt.
    """
    origin = dataset_path or (
        f"{sources.REPOSITORY}@{sources.REPOSITORY_COMMIT}/{sources.DATA_FILE}"
    )
    return MemoryDataset(
        parse_rows(sources.read_data(dataset_path), origin, rows=sources.DATA_ROWS),
        name="IFBench",
        location=origin,
    )
