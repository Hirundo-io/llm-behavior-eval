"""Report metrics each benchmark declares, in inspect-brief's format.

A benchmark package ships ``target_metrics.json`` (found in any package at
any depth below ``llm_behavior_eval``, in every directory it spans)::

    {"llm_behavior_eval/<task>": [
        {"name": "<metric>", "is_percentage": true,
         "is_higher_better": false, "is_normalized": true}]}

Benchmark tests assert ``missing_target_metrics(log) == []``.
"""

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    TypeAdapter,
    ValidationError,
)

if TYPE_CHECKING:
    from inspect_ai.log import EvalLog

TARGET_METRICS_FILE = "target_metrics.json"


class TargetMetric(BaseModel):
    """One metric a task reports, as inspect-brief reads it."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    name: str = Field(min_length=1)
    is_percentage: StrictBool
    is_higher_better: StrictBool
    is_normalized: StrictBool


TargetMetrics = dict[str, list[TargetMetric]]
"""Each task's target metrics, keyed by ``<root>/<task>``."""

TARGET_METRICS_ADAPTER = TypeAdapter(
    dict[str, Annotated[list[TargetMetric], Field(min_length=1)]]
)


def parse_target_metrics(text: str, path: object, root: str) -> TargetMetrics:
    """A ``target_metrics.json`` file's text as target metrics.

    The file must be a JSON object mapping ``<root>/<task>`` keys to non-empty
    lists of ``TargetMetric`` objects.

    Args:
        text: The file's contents.
        path: The file, for error messages.
        root: The package prefix every task key needs.

    Returns:
        The validated metrics.

    Raises:
        ValueError: The file is not valid JSON, has the wrong shape or types, or
            has a task key outside ``root``; the message names ``path``.
    """
    try:
        metrics = TARGET_METRICS_ADAPTER.validate_json(text)
    except ValidationError as error:
        raise ValueError(f"{path}: {error}") from error
    for task in metrics:
        if not task.startswith(f"{root}/"):
            raise ValueError(f"{path}: task key {task!r} must start with {root}/")
    return metrics


def package_directories(root: str) -> list[Path]:
    """Every directory that contributes to package ``root``, without duplicates.

    ``llm_behavior_eval`` is shared by several distributions: one directory
    when they are installed together or editable from this repository, and
    possibly several for a PEP 420 namespace (without the legacy distribution).

    Args:
        root: The package's dotted name (imported, which for
            ``llm_behavior_eval`` with ``llm-behavior-eval`` installed runs the
            legacy ``__init__`` and so loads the legacy engine).

    Returns:
        Each ``__path__`` entry, resolved, in order.

    Raises:
        ModuleNotFoundError: ``root`` cannot be imported.
    """
    found: dict[Path, None] = {}
    for entry in import_module(root).__path__:
        found.setdefault(Path(entry).resolve(), None)
    return list(found)


def target_metrics_files(directory: Path, in_package: bool = False) -> list[Path]:
    """``target_metrics.json`` files in ``directory``'s packages, at any depth.

    Below a regular package (one with ``__init__.py``) only its subpackages
    are searched, so a ``build/`` copy or ``*.egg-info`` that an in-place
    build leaves in a benchmark's directory is skipped. Above one, directories
    without ``__init__.py`` are namespace levels (a group) and are searched,
    except ``__pycache__``.

    Args:
        directory: A directory of the root package (``package_directories``).
        in_package: Whether ``directory`` is inside a regular package below
            the root (set by the recursion).

    Returns:
        The files found, sorted by path within each directory.
    """
    found = []
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.name == TARGET_METRICS_FILE:
            found.append(path)
        elif path.is_dir() and path.name.isidentifier() and path.name != "__pycache__":
            is_package = (path / "__init__.py").is_file()
            if is_package or not in_package:
                found.extend(target_metrics_files(path, in_package or is_package))
    return found


def load_target_metrics(root: str = "llm_behavior_eval") -> TargetMetrics:
    """Every ``target_metrics.json`` below ``root``, merged and sorted by task.

    Searches each of ``root``'s directories (``package_directories``) at any
    depth (``target_metrics_files``), so a benchmark in a group
    (``<root>/<group>/<benchmark>``) is found like one directly under ``root``.

    Args:
        root: The package whose benchmarks to search.

    Returns:
        Every task's target metrics, sorted by task.

    Raises:
        ValueError: A file is malformed (see ``parse_target_metrics``), or two
            files declare the same task.
    """
    paths = {
        path.resolve()
        for directory in package_directories(root)
        for path in target_metrics_files(directory)
    }
    merged: TargetMetrics = {}
    for path in sorted(paths):
        data = parse_target_metrics(path.read_text(encoding="utf-8"), path, root)
        for task, metrics in data.items():
            if task in merged:
                raise ValueError(f"{path}: task key {task!r} is repeated")
            merged[task] = metrics
    return dict(sorted(merged.items()))


def missing_target_metrics(
    log: "EvalLog | str | Path", targets: TargetMetrics | None = None
) -> list[str]:
    """Target metric names inspect-brief would not find in ``log``.

    A test-time contract check: each benchmark's tests assert that its log has
    every metric its ``target_metrics.json`` declares, so a mismatch fails
    before release. inspect-brief selects targets by ``log.eval.task`` and
    finds a metric when its name is a key of some
    ``log.results.scores[i].metrics``.

    Args:
        log: An eval log, or the path of one.
        targets: The target metrics; ``load_target_metrics()`` by default.

    Returns:
        The task's target metric names the log lacks, in declared order.

    Raises:
        ValueError: The log did not succeed or has no results, or its task
            declares no targets.
    """
    if isinstance(log, (str, Path)):
        from inspect_ai.log import read_eval_log

        log = read_eval_log(str(log))
    targets = load_target_metrics() if targets is None else targets
    task = log.eval.task
    if log.status != "success":
        raise ValueError(f"{task} log status is {log.status!r}, not 'success'")
    if log.results is None:
        raise ValueError(f"{task} log succeeded but has no results")
    if task not in targets:
        raise ValueError(
            f"Task {task!r} has no target metrics; known: {sorted(targets)}"
        )
    found = {name for score in log.results.scores for name in score.metrics}
    return [m.name for m in targets[task] if m.name not in found]
