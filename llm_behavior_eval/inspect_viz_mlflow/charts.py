"""Build Inspect Viz charts from completed native Inspect evaluation logs."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import pandas as pd
from inspect_ai.analysis import EvalResults, evals_df
from inspect_ai.log import list_eval_logs, read_eval_log
from inspect_viz import Data
from inspect_viz.plot import write_html
from inspect_viz.view import (
    scores_radar_by_metric,
    scores_radar_by_metric_df,
    scores_radar_by_task,
    scores_radar_by_task_df,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from inspect_ai.log import EvalLog, EvalScore


Normalization = Literal["absolute", "percentile", "min_max"]


@dataclass(frozen=True)
class ChartSelection:
    """Select models, tasks, and score axes without guessing metric semantics."""

    tasks: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    score: str | None = None
    metrics: tuple[str, ...] = ()
    category_arg: str | None = None
    reducer: str | None = None
    by_metric: bool = False
    normalization: Normalization = "absolute"
    invert: tuple[str, ...] = ()


def _read_logs(paths: Sequence[Path]) -> list[EvalLog]:
    files = set()
    for path in paths:
        if path.is_dir():
            files.update(info.name for info in list_eval_logs(str(path)))
        elif path.is_file():
            files.add(str(path.resolve()))
        else:
            raise ValueError(f"Log path does not exist: {path}")
    if not files:
        raise ValueError("No Inspect evaluation logs found.")
    return [read_eval_log(file, header_only=True) for file in sorted(files)]


def _category(log: EvalLog, argument: str | None) -> str:
    task = log.eval.task
    if argument is None:
        return task
    value = log.eval.task_args.get(argument)
    if not isinstance(value, (str, int, float, bool)):
        raise ValueError(f"Task {task!r} has no scalar category argument {argument!r}.")
    return f"{task} [{argument}={value}]"


def _same_task(first: EvalLog, other: EvalLog) -> bool:
    """Check task identity, data selection and grader config, not model identity."""
    a, b = first.eval, other.eval
    return (
        a.task == b.task
        and a.task_version == b.task_version
        and a.task_args == b.task_args
        and a.solver == b.solver
        and a.solver_args == b.solver_args
        and a.dataset.name == b.dataset.name
        and a.dataset.location == b.dataset.location
        and a.dataset.sample_ids == b.dataset.sample_ids
        and a.dataset.samples == b.dataset.samples
        and a.config.epochs == b.config.epochs
        and a.config.epochs_reducer == b.config.epochs_reducer
        and a.model_roles == b.model_roles
        and a.scorers == b.scorers
        and a.metrics == b.metrics
    )


def _select_logs(
    logs: Sequence[EvalLog], selection: ChartSelection
) -> dict[str, dict[str, EvalLog]]:
    groups: dict[str, dict[str, EvalLog]] = defaultdict(dict)
    for log in logs:
        task, model = log.eval.task, log.eval.model
        if selection.tasks and task not in selection.tasks:
            continue
        if selection.models and model not in selection.models:
            continue
        category = _category(log, selection.category_arg)
        if (
            log.status != "success"
            or log.results is None
            or log.results.total_samples == 0
            or log.results.completed_samples != log.results.total_samples
        ):
            raise ValueError(f"Incomplete evaluation for {model!r}, {category!r}.")
        if model in groups[category]:
            raise ValueError(
                f"Duplicate evaluation for {model!r}, {category!r}; select one log."
            )
        if groups[category] and not _same_task(
            next(iter(groups[category].values())), log
        ):
            raise ValueError(
                f"Incomparable evaluation configurations for {category!r}."
            )
        groups[category][model] = log

    if not groups:
        raise ValueError("No evaluations match the selected tasks and models.")
    actual_tasks = {
        log.eval.task for group in groups.values() for log in group.values()
    }
    missing_tasks = set(selection.tasks) - actual_tasks
    if missing_tasks:
        raise ValueError(f"Missing selected tasks: {sorted(missing_tasks)}.")
    expected_models = set(selection.models) or {
        model for group in groups.values() for model in group
    }
    for category, group in groups.items():
        missing = expected_models - group.keys()
        if missing:
            raise ValueError(f"Missing models for {category!r}: {sorted(missing)}.")
    if selection.normalization != "absolute" and len(expected_models) < 2:
        raise ValueError("Relative normalization needs at least two models.")
    return groups


def _score(log: EvalLog, name: str, reducer: str | None) -> EvalScore:
    if log.results is None:
        raise ValueError("Evaluation has no results.")
    matches = [
        score
        for score in log.results.scores
        if score.name == name and (reducer is None or score.reducer == reducer)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one score {name!r} for {log.eval.model!r}; "
            "select its reducer or a different score."
        )
    return matches[0]


def _metric_value(score: EvalScore, name: str) -> float:
    metric = score.metrics.get(name)
    if metric is None or not math.isfinite(metric.value):
        raise ValueError(f"Missing or non-finite metric {name!r} in {score.name!r}.")
    return float(metric.value)


def _score_signature(score: EvalScore, metric: str) -> tuple[object, ...]:
    """Compare the actual metric definition, not just its display name."""
    value = score.metrics[metric]
    return (
        score.scorer,
        score.name,
        score.reducer,
        score.params,
        value.name,
        value.params,
    )


def _headline(log: EvalLog) -> tuple[EvalScore, str]:
    # Inspect resolves the headline, including the legacy first-metric fallback.
    row = evals_df(log, columns=EvalResults, quiet=True).iloc[0]
    score_name = row.get("score_headline_score")
    scorer = row.get("score_headline_name")
    metric = row.get("score_headline_metric")
    if not all(isinstance(item, str) for item in (score_name, scorer, metric)):
        raise ValueError(f"No headline metric for {log.eval.model!r}.")
    if log.results is None:
        raise ValueError("Evaluation has no results.")
    scores = [
        score
        for score in log.results.scores
        if score.name == score_name
        and score.scorer == scorer
        and metric in score.metrics
    ]
    if len(scores) != 1:
        raise ValueError(
            "Ambiguous headline score; select a score, reducer and metric."
        )
    return scores[0], str(metric)


def _validate_values(values: Sequence[float], normalization: Normalization) -> None:
    if normalization == "absolute" and any(not 0 <= value <= 1 for value in values):
        raise ValueError(
            "Absolute radar values must be between 0 and 1; choose normalization "
            "for other scales."
        )


def _task_axes(
    groups: dict[str, dict[str, EvalLog]], selection: ChartSelection
) -> pd.DataFrame:
    if len(groups) < 3:
        raise ValueError("A radar chart needs at least three task/category axes.")
    if selection.score is None and (selection.metrics or selection.reducer):
        raise ValueError("Select a score when specifying a metric or reducer.")
    if selection.score is not None and len(selection.metrics) != 1:
        raise ValueError("Select exactly one metric for cross-task comparison.")

    rows: list[dict[str, str | float]] = []
    values: list[float] = []
    common_signature = None
    for category, group in sorted(groups.items()):
        signature = None
        for model, log in sorted(group.items()):
            if selection.score is None:
                score, metric = _headline(log)
            else:
                score = _score(log, selection.score, selection.reducer)
                metric = selection.metrics[0]
            value = _metric_value(score, metric)
            current = _score_signature(score, metric)
            if signature is not None and signature != current:
                raise ValueError(f"Incomparable metric definitions for {category!r}.")
            signature = current
            if selection.score is not None:
                if common_signature is not None and common_signature != current:
                    raise ValueError(
                        "Selected metric definitions differ across categories."
                    )
                common_signature = current
            values.append(value)
            rows.append(
                {
                    "model": model,
                    "task_id": category,
                    "task_name": category,
                    "score_headline_name": score.name,
                    "score_headline_metric": metric,
                    "score_headline_value": value,
                }
            )
    _validate_values(values, selection.normalization)
    # Align the axis order across every model before Inspect Viz closes polygons.
    return pd.DataFrame(rows).sort_values(["model", "task_name"])


def _metric_axes(
    groups: dict[str, dict[str, EvalLog]], selection: ChartSelection
) -> pd.DataFrame:
    if len(groups) != 1 or selection.score is None or len(selection.metrics) < 3:
        raise ValueError(
            "Choose one task/category, one score and at least three metrics."
        )
    if len(set(selection.metrics)) != len(selection.metrics):
        raise ValueError("Metric axes must be distinct.")
    category, group = next(iter(groups.items()))
    signatures: dict[str, tuple[object, ...]] = {}
    rows = []
    for model, log in sorted(group.items()):
        score = _score(log, selection.score, selection.reducer)
        row: dict[str, str | float] = {
            "model": model,
            "task_id": category,
            "task_name": category,
        }
        for metric in selection.metrics:
            value = _metric_value(score, metric)
            signature = _score_signature(score, metric)
            if metric in signatures and signatures[metric] != signature:
                raise ValueError(f"Incomparable metric definition for {metric!r}.")
            signatures[metric] = signature
            _validate_values([value], selection.normalization)
            row[f"score_{selection.score}_{metric}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def export_chart(
    logs: Sequence[Path], output: Path, selection: ChartSelection = ChartSelection()
) -> Path:
    """Write an aggregate-only HTML chart using the selected Inspect Viz view.

    Args:
        logs: Paths to native Inspect evaluation logs or directories.
        output: Local HTML destination; its parent directory is created.
        selection: Tasks, models, metric axes and normalization to compare.

    Returns:
        The path of the written HTML file.

    Raises:
        ValueError: Inputs are missing, incomplete, incomparable or out of range.
        OSError: A log cannot be read or the chart cannot be written.
    """
    if output.suffix.lower() != ".html":
        raise ValueError("Output must have an .html extension.")
    groups = _select_logs(_read_logs(logs), selection)
    domain = (0.0, 1.0) if selection.normalization == "absolute" else None
    invert = list(selection.invert)
    if selection.by_metric:
        frame = _metric_axes(groups, selection)
        metrics = list(selection.metrics)
        if set(invert) - set(metrics):
            raise ValueError("Inversion must name a selected metric.")
        radar = scores_radar_by_metric_df(
            frame,
            scorer=selection.score or "",
            metrics=metrics,
            invert=invert,
            normalization=selection.normalization,
            domain=domain,
        )
        chart = scores_radar_by_metric(
            Data.from_dataframe(radar), title=f"Scores ({selection.normalization})"
        )
    else:
        frame = _task_axes(groups, selection)
        if set(invert) - set(frame["score_headline_metric"]):
            raise ValueError("Inversion must name a selected metric.")
        radar = scores_radar_by_task_df(
            frame, invert=invert, normalization=selection.normalization, domain=domain
        )
        chart = scores_radar_by_task(
            Data.from_dataframe(radar), title=f"Scores ({selection.normalization})"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_html(output, chart)
    return output
