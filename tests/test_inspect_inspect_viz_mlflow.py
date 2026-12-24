"""Native Inspect log export and explicit artifact uploads."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.log import EvalLog, EvalMetric, HeadlineMetric
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import accuracy, exact, mean, stderr
from typer.testing import CliRunner

from llm_behavior_eval.inspect_viz_mlflow import ChartSelection, export_chart, log_chart
from llm_behavior_eval.inspect_viz_mlflow.charts import (
    _metric_axes,
    _select_logs,
    _task_axes,
)
from llm_behavior_eval.inspect_viz_mlflow.cli import app


@pytest.fixture(scope="module")
def logs(tmp_path_factory: pytest.TempPathFactory) -> list[EvalLog]:
    path = tmp_path_factory.mktemp("inspect-logs")
    tasks = [
        Task(
            name=f"category-{category}",
            dataset=[Sample(id=1, input="PRIVATE SAMPLE INPUT", target="yes")],
            scorer=exact(),
            metrics=[accuracy(), mean(), stderr()],
        )
        for category in range(3)
    ]
    name = "mockllm/test-model"

    def mock_output(*args: object) -> ModelOutput:
        return ModelOutput.from_content(name, "yes")

    model = get_model(name, custom_outputs=mock_output)
    return list(inspect_eval(tasks, model=model, log_dir=str(path), display="none"))


@pytest.mark.parametrize("by_metric", [False, True])
def test_native_log_to_html(
    logs: list[EvalLog], tmp_path: Path, by_metric: bool
) -> None:
    files = [Path(log.location) for log in logs]
    output = tmp_path / "radar.html"
    selection = (
        ChartSelection(
            by_metric=True, score="exact", metrics=("accuracy", "mean", "stderr")
        )
        if by_metric
        else ChartSelection()
    )
    assert export_chart(files[:1] if by_metric else files, output, selection) == output
    html = output.read_text(encoding="utf-8")
    assert "<html" in html.lower()
    assert "<script" in html
    assert "PRIVATE SAMPLE INPUT" not in html
    assert all(str(path) not in html for path in files)


def test_selection_and_missing_values(logs: list[EvalLog]) -> None:
    variants = [log.model_copy(deep=True) for log in logs]
    for index, log in enumerate(variants):
        log.eval.task = "one-task"
        log.eval.task_args["category"] = index
    selection = ChartSelection(
        tasks=("one-task",), category_arg="category", score="exact", metrics=("mean",)
    )
    frame = _task_axes(_select_logs(variants, selection), selection)
    assert list(frame["task_name"]) == [
        f"one-task [category={index}]" for index in range(3)
    ]
    assert list(frame["score_headline_value"]) == [1.0] * 3
    assert set(frame.columns) == {
        "model",
        "task_id",
        "task_name",
        "score_headline_name",
        "score_headline_metric",
        "score_headline_value",
    }
    missing = variants[0].model_copy(deep=True)
    missing.eval.model = "mockllm/second-model"
    with pytest.raises(ValueError, match="Missing models"):
        _select_logs([*variants, missing], selection)
    with pytest.raises(ValueError, match="Duplicate evaluation"):
        _select_logs([*variants, variants[0]], selection)
    incompatible = variants[0].model_copy(deep=True)
    incompatible.eval.model = "mockllm/second-model"
    incompatible.eval.task_args["different_setting"] = True
    with pytest.raises(ValueError, match="Incomparable"):
        _select_logs([*variants, incompatible], selection)


@pytest.mark.parametrize(("reducer", "expected"), [(None, 0.25), ("max", 0.75)])
def test_headline_uses_inspects_resolved_reducer(
    logs: list[EvalLog], reducer: str | None, expected: float
) -> None:
    variants = [log.model_copy(deep=True) for log in logs]
    for log in variants:
        assert log.results is not None
        first = log.results.scores[0].model_copy(deep=True)
        first.reducer = "mean"
        first.metrics["mean"].value = 0.25
        second = first.model_copy(deep=True)
        second.reducer = "max"
        second.metrics["mean"].value = 0.75
        log.results.scores = [first, second]
        log.results.headline = HeadlineMetric(
            scorer=first.scorer, score=first.name, metric="mean", reducer=reducer
        )
    selection = ChartSelection()
    frame = _task_axes(_select_logs(variants, selection), selection)
    assert frame["score_headline_value"].tolist() == [expected] * 3


def test_metric_axes_and_scale(logs: list[EvalLog]) -> None:
    log = logs[0].model_copy(deep=True)
    assert log.results is not None
    score = log.results.scores[0]
    score.metrics["custom"] = EvalMetric(name="custom", value=2.0)
    selection = ChartSelection(
        by_metric=True, score="exact", metrics=("mean", "stderr", "custom")
    )
    groups = _select_logs([log], selection)
    with pytest.raises(ValueError, match="between 0 and 1"):
        _metric_axes(groups, selection)
    del score.metrics["custom"]
    with pytest.raises(ValueError, match="Missing or non-finite metric"):
        _metric_axes(groups, selection)
    score.metrics["custom"] = EvalMetric(name="custom", value=0.0)
    frame = _metric_axes(groups, selection)
    assert frame["score_exact_custom"].tolist() == [0.0]


def test_explicit_mlflow_run_and_failed_upload(
    logs: list[EvalLog], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str, str]] = []

    class Client:
        def log_artifact(self, run_id: str, filename: str, artifact_path: str) -> None:
            calls.append((run_id, filename, artifact_path))
            raise RuntimeError("upload unavailable")

    monkeypatch.setitem(sys.modules, "mlflow", SimpleNamespace(MlflowClient=Client))
    output = tmp_path / "radar.html"
    files = [log.location for log in logs]
    arguments = [*files, "--output", str(output)]
    assert CliRunner().invoke(app, arguments).exit_code == 0
    assert calls == []  # An ordinary export never reaches MLflow.
    with pytest.raises(RuntimeError, match="upload unavailable"):
        log_chart(output, "existing-run")
    assert calls == [("existing-run", str(output), "plots")]
    result = CliRunner().invoke(app, [*arguments, "--mlflow-run-id", "existing-run"])
    assert result.exit_code == 1
    assert "HTML retained at" in result.output
    assert output.is_file()
    assert calls[-1] == ("existing-run", str(output), "plots")
