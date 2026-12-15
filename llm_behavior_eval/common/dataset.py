"""Load a benchmark's samples from the pinned Hub dataset or a local source.

Every source is read into a Hugging Face ``datasets.Dataset``, whose Arrow
table ``datasets`` keeps on disk and memory-maps, and is wrapped in a
``RowDataset``, which turns a row into a ``Sample`` only when it is read. A run
therefore holds the samples it is working on, not the whole split.

* A pinned Hub load (a ``revision``) goes through ``inspect_evals_utils``'
  ``load_dataset``, which requires a revision and retries transient Hub errors
  with backoff.
* A local source without a revision goes through ``datasets.load_dataset``.
  ``datasets`` decides whether to rebuild its cache from each file's path and
  modification time, so a replacement that keeps the old mtime (``cp -p``,
  ``rsync -t``, ``touch -r``) can be served stale: give it a new mtime.
* A ``save_to_disk`` folder, which ``load_dataset`` refuses, is read with
  ``datasets.load_from_disk`` and never written to.

With a ``seed``, every path applies HF's ``Dataset.shuffle(seed=seed)`` (the
shuffle Inspect's ``hf_dataset`` applies), so ``--limit N`` selects the same
rows from every source. Every row is still converted once when the task is
built, so a malformed row fails then rather than mid-run; the samples are not
kept.
"""

import json
import os
import random
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, overload

from inspect_ai.dataset import Dataset, MemoryDataset, Sample
from inspect_evals_utils.huggingface import load_dataset as pinned_load_dataset
from typing_extensions import override

if TYPE_CHECKING:
    from _typeshed import SupportsRichComparison
    from datasets import Dataset as HFDataset

DATASET_TOKEN_VARIABLE = "LLM_BEHAVIOR_EVAL_DATASET_TOKEN"  # noqa: S105 (a variable name)
"""Hugging Face token for datasets only; never a task argument."""

RecordToSample = Callable[[dict[str, Any]], Sample]


def dataset_token() -> str | None:
    """The dataset token from ``LLM_BEHAVIOR_EVAL_DATASET_TOKEN``, if set.

    Read when the task is built and never passed as a task argument, so it
    stays out of the ``.eval`` log. ``None`` lets Hugging Face fall back to
    ``HF_TOKEN`` or a cached login.

    Returns:
        The token, or ``None`` when the variable is unset or empty.
    """
    return os.environ.get(DATASET_TOKEN_VARIABLE) or None


def is_saved_dataset(path: str) -> bool:
    """Whether ``path`` is a folder written by ``Dataset(Dict).save_to_disk``.

    Uses ``datasets.load_from_disk``'s own test: ``dataset_dict.json`` for a
    ``DatasetDict``, or both ``dataset_info.json`` and ``state.json`` for a
    ``Dataset``. A ``load_dataset`` folder that happens to hold one of those
    files is still read by ``datasets.load_dataset``.

    Args:
        path: The local folder to inspect.

    Returns:
        True when it holds a ``save_to_disk`` snapshot, to be read with
        ``load_saved_dataset``.
    """
    folder = Path(path)
    return (folder / "dataset_dict.json").is_file() or all(
        (folder / marker).is_file() for marker in ("dataset_info.json", "state.json")
    )


class RowDataset(Dataset):
    """An Inspect dataset over the rows of a Hugging Face ``datasets.Dataset``.

    Rows stay in the Arrow table and become ``Sample`` objects, through the
    benchmark's ``sample_fields``, only when read. Slicing, ``filter``,
    ``sort`` and ``shuffle`` select or reorder rows with an index mapping held
    in memory (never written next to the data), and follow
    ``MemoryDataset``'s semantics: ``shuffle`` and ``shuffle_choices`` use
    the same seeded permutations.
    """

    def __init__(
        self,
        rows: "HFDataset",
        sample_fields: RecordToSample,
        *,
        name: str | None,
        location: str | None,
        shuffled: bool,
        choices: dict[int, tuple[list[str], str | list[str]]] | None = None,
    ) -> None:
        """Wrap ``rows``.

        Args:
            rows: The rows, in sample order.
            sample_fields: Converts one row to a ``Sample``.
            name: The dataset's name.
            location: Where it was read from.
            shuffled: Whether the order is a shuffle.
            choices: ``shuffle_choices`` results by position: each sample's
                reordered choices and remapped target.
        """
        self._rows = rows
        self._sample_fields = sample_fields
        self._name = name
        self._location = location
        self._shuffled = shuffled
        self._choices = dict(choices or {})

    @property
    @override
    def name(self) -> str | None:
        return self._name

    @property
    @override
    def location(self) -> str | None:
        return self._location

    @property
    @override
    def shuffled(self) -> bool:
        return self._shuffled

    def _sample(self, position: int, record: dict[str, Any]) -> Sample:
        sample = self._sample_fields(record)
        if position in self._choices:
            sample.choices, sample.target = self._choices[position]
        return sample

    @overload
    def __getitem__(self, index: int) -> Sample: ...

    @overload
    def __getitem__(self, index: slice) -> Dataset: ...

    @override
    def __getitem__(self, index: int | slice) -> Sample | Dataset:
        positions = range(len(self))
        if isinstance(index, slice):
            return self._select(positions[index])
        position = positions[index]
        return self._sample(position, self._rows[position])

    @override
    def __iter__(self) -> Iterator[Sample]:
        for position, record in enumerate(self._rows):
            yield self._sample(position, cast("dict[str, Any]", record))

    @override
    def __len__(self) -> int:
        return len(self._rows)

    def _select(
        self, positions: Sequence[int], name: str | None = None
    ) -> "RowDataset":
        """The rows at ``positions``, in that order, as a new dataset."""
        new_position = (
            {old: new for new, old in enumerate(positions)} if (self._choices) else {}
        )
        return RowDataset(
            cast("HFDataset", self._rows.select(positions, keep_in_memory=True)),
            self._sample_fields,
            name=name or self._name,
            location=self._location,
            shuffled=self._shuffled,
            choices={
                new_position[old]: value
                for old, value in self._choices.items()
                if old in new_position
            },
        )

    def _reorder(self, positions: Sequence[int]) -> None:
        reordered = self._select(positions)
        self._rows, self._choices = reordered._rows, reordered._choices

    @override
    def sort(
        self,
        reverse: bool = False,
        key: Callable[[Sample], "SupportsRichComparison"] | None = None,
    ) -> None:
        if key is None:
            # MemoryDataset's default: the length of the sample's input.
            from inspect_ai.dataset._dataset import sample_input_len

            key = sample_input_len
        keys = [key(sample) for sample in self]
        self._reorder(sorted(range(len(keys)), key=keys.__getitem__, reverse=reverse))

    @override
    def filter(
        self, predicate: Callable[[Sample], bool], name: str | None = None
    ) -> "RowDataset":
        return self._select(
            [position for position, sample in enumerate(self) if predicate(sample)],
            name=name,
        )

    @override
    def shuffle(self, seed: int | None = None) -> None:
        # The permutation MemoryDataset.shuffle applies: it depends only on the
        # length and the seed.
        positions = list(range(len(self)))
        if seed is not None:
            random.Random(seed).shuffle(positions)  # noqa: S311 (an order, not a secret)
        else:
            random.shuffle(positions)  # noqa: S311 (an order, not a secret)
        self._reorder(positions)
        self._shuffled = True

    @override
    def shuffle_choices(self, seed: int | None = None) -> None:
        # MemoryDataset's own algorithm, over the samples that have choices,
        # in order; the results are kept by position and applied when read.
        with_choices = [(p, s) for p, s in enumerate(self) if s.choices]
        shuffled = MemoryDataset([sample for _, sample in with_choices])
        shuffled.shuffle_choices(seed)
        for (position, _), sample in zip(with_choices, shuffled, strict=True):
            self._choices[position] = (list(sample.choices or []), sample.target)


def rows_dataset(
    rows: "HFDataset",
    *,
    path: str,
    sample_fields: RecordToSample,
    seed: int | None,
) -> RowDataset:
    """Wrap loaded rows, shuffled with ``seed``, and convert each row once.

    The conversion pass makes a malformed row fail when the task is built,
    as a full conversion would; the samples are discarded.
    """
    if seed is not None:
        # In memory: an on-disk shuffle would write an indices cache file,
        # next to the data for a save_to_disk folder.
        # datasets types shuffle() as returning Dataset | DatasetDict.
        rows = cast("HFDataset", rows.shuffle(seed=seed, keep_in_memory=True))
    dataset = RowDataset(
        rows,
        sample_fields,
        name=Path(path).stem if Path(path).exists() else path,
        location=path,
        shuffled=seed is not None,
    )
    for _ in dataset:
        pass
    return dataset


def load_saved_dataset(
    path: str,
    *,
    split: str,
    sample_fields: RecordToSample,
    seed: int | None = None,
) -> RowDataset:
    """Read a ``save_to_disk`` folder, which ``load_dataset`` refuses.

    A ``DatasetDict`` must contain ``split``; a single ``Dataset`` is used as
    is. Nothing is written into the folder.

    Args:
        path: The ``save_to_disk`` folder.
        split: The split to read from a saved ``DatasetDict``.
        sample_fields: Converts each row to an Inspect ``Sample``.
        seed: Shuffle the rows with this seed, as every source is.

    Returns:
        The rows, as samples read on demand, marked shuffled when seeded.

    Raises:
        ValueError: A saved ``DatasetDict`` has no ``split``, its
            ``dataset_dict.json`` lists no ``splits``, or the folder holds
            neither a ``Dataset`` nor a ``DatasetDict``.
    """
    from datasets import Dataset as HFDataset
    from datasets import DatasetDict, load_from_disk

    index = Path(path) / "dataset_dict.json"
    if index.is_file():
        # load_from_disk fails on it with a bare KeyError('splits').
        content = json.loads(index.read_text(encoding="utf-8"))
        splits = content.get("splits") if isinstance(content, dict) else None
        if not isinstance(splits, list):
            raise ValueError(
                f"{index} lists no splits, so {path} is not a DatasetDict"
                " save_to_disk folder: remove the stray dataset_dict.json, or pass"
                " a complete save_to_disk snapshot"
            )
    loaded = load_from_disk(path)
    if isinstance(loaded, DatasetDict):
        if split not in loaded:
            raise ValueError(f"{path} has no split {split!r}; found {list(loaded)}")
        loaded = loaded[split]
    if not isinstance(loaded, HFDataset):
        raise ValueError(f"{path} is not a saved Dataset or DatasetDict")
    return rows_dataset(loaded, path=path, sample_fields=sample_fields, seed=seed)


def load_dataset(
    path: str,
    *,
    split: str,
    sample_fields: RecordToSample,
    revision: str | None = None,
    name: str | None = None,
    seed: int | None = None,
) -> RowDataset:
    """Load one source and convert every row once, before any eval limit.

    Args:
        path: Hub dataset ID or local folder (``load_dataset`` source or
            ``save_to_disk`` folder).
        split: Split to load.
        sample_fields: The benchmark's row-to-sample conversion.
        revision: Hub revision; set for the pinned Hub dataset. Ignored by a
            ``save_to_disk`` folder.
        name: Dataset config name, for Hub and ``load_dataset`` sources.
        seed: HF shuffle seed; ``None`` keeps the published order.

    Returns:
        The samples, read from the rows on demand.
    """
    if is_saved_dataset(path):
        return load_saved_dataset(
            path, split=split, sample_fields=sample_fields, seed=seed
        )
    if revision:
        rows = pinned_load_dataset(
            path=path,
            name=name,
            split=split,
            revision=revision,
            token=dataset_token(),
        )
        return rows_dataset(rows, path=path, sample_fields=sample_fields, seed=seed)
    if (Path(path) / "state.json").is_file():
        # load_dataset refuses a folder holding a state.json and points to
        # load_from_disk, which cannot read it either unless it is a complete
        # save_to_disk snapshot (is_saved_dataset, checked above).
        raise ValueError(
            f"{path} holds a state.json but is not a save_to_disk folder (it "
            "has no dataset_info.json). datasets reserves that file name for "
            "save_to_disk folders and will not load this folder's data files: "
            "rename or remove state.json, or pass a folder written by "
            "Dataset.save_to_disk."
        )
    import datasets

    rows = datasets.load_dataset(
        path=path, name=name, split=split, token=dataset_token()
    )
    return rows_dataset(rows, path=path, sample_fields=sample_fields, seed=seed)
