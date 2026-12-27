"""Native Inspect log export and explicit artifact uploads."""

import base64
import json
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import inspect_viz
import inspect_viz.input
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.log import EvalLog, EvalMetric, HeadlineMetric
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import accuracy, exact, mean, stderr
from typer.testing import CliRunner

from llm_behavior_eval import inspect_viz_mlflow as wrapper
from llm_behavior_eval.inspect_viz_mlflow import (
    ChartSelection,
    Component,
    Data,
    Param,
    Selection,
    export_chart,
    export_component,
    export_page,
    inputs,
    layout,
    log_artifact,
    mark,
    plot,
    table,
    transform,
    view,
)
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


def _embedded_tables(html: str) -> list[pa.Table]:
    """Decode the native widget state, including columns hidden by a view."""
    tables = []
    for fragment in html.split("  const state = ")[1:]:
        state, _ = json.JSONDecoder().raw_decode(fragment)
        for encoded in state["tables"].values():
            if encoded["data"]:
                payload = base64.b64decode(encoded["data"], validate=True)
                tables.append(ipc.open_stream(payload).read_all())
    assert tables
    return tables


def test_component_and_page_scope_widget_state(tmp_path: Path) -> None:
    unrelated = Param("UNRELATED-SECRET-PARAM")
    selected = Param("chosen-value")
    upstream = Selection.single()
    linked = Selection.intersect(include=upstream)
    data = Data.from_dataframe(
        pd.DataFrame({"visible": [1], "hidden": ["PRIVATE SAMPLE INPUT"]})
    )
    grid = table.table(data, columns=["visible"], filter_by=linked)
    control = inputs.select(options=["chosen-value", "other"], target=selected)
    original = grid.spec
    single = export_component(grid, tmp_path / "grid.html").read_text(encoding="utf-8")
    page = export_page([control, grid], tmp_path / "linked.html").read_text(
        encoding="utf-8"
    )
    for html in (single, page):
        assert str(unrelated.default) not in html
        assert upstream.id in html and linked.id in html
        [embedded] = _embedded_tables(html)
        assert embedded.column("hidden").to_pylist() == ["PRIVATE SAMPLE INPUT"]
    assert grid.spec == original
    assert selected.id not in single
    assert selected.id in page


def test_directory_and_file_share_one_log(logs: list[EvalLog], tmp_path: Path) -> None:
    path = Path(logs[0].location)
    assert export_chart([path.parent, path], tmp_path / "chart.html").is_file()


def test_different_run_limits_are_incomparable(logs: list[EvalLog]) -> None:
    other = logs[0].model_copy(deep=True)
    other.eval.model = "mockllm/limited"
    other.eval.config.message_limit = 1
    with pytest.raises(ValueError, match="Incomparable"):
        _select_logs([logs[0], other], ChartSelection())


def test_cli_checks_upload_before_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", None)
    output = tmp_path / "radar.html"
    arguments = ["missing.eval", "--output", str(output), "--mlflow-run-id"]
    for run_id, message in ((" ", "existing MLflow run ID"), ("run", "mlflow extra")):
        result = CliRunner().invoke(app, [*arguments, run_id])
        assert result.exit_code == 1
        assert message in result.output
        assert not output.exists()


@pytest.mark.parametrize("by_metric", [False, True])
def test_native_log_to_html(
    logs: list[EvalLog], tmp_path: Path, by_metric: bool
) -> None:
    unrelated = Param("UNRELATED-SECRET-PARAM")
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
    assert str(unrelated.default) not in html
    assert "PRIVATE SAMPLE INPUT" not in html
    assert all(str(path) not in html for path in files)
    for embedded in _embedded_tables(html):
        rows = str(embedded.to_pylist())
        assert "PRIVATE SAMPLE INPUT" not in rows
        assert all(str(path) not in rows for path in files)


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
        log_artifact(output, "existing-run")
    assert calls == [("existing-run", str(output), "plots")]
    result = CliRunner().invoke(app, [*arguments, "--mlflow-run-id", "existing-run"])
    assert result.exit_code == 1
    assert "HTML retained at" in result.output
    assert output.is_file()
    assert calls[-1] == ("existing-run", str(output), "plots")


def _native_views() -> dict[str, Component]:
    """Build each documented native view from small, non-sensitive data."""
    evals = pd.DataFrame(
        [
            {
                "model": f"model-{model}",
                "model_display_name": f"Model {model}",
                "model_organization_name": "Example",
                "task_name": f"task-{task}",
                "task_display_name": f"Task {task}",
                "task_id": f"task-{task}",
                "score_headline_name": "exact",
                "score_headline_metric": "mean",
                "score_headline_value": (model + task + 1) / 5,
                "score_headline_stderr": 0.05,
                "score_exact_mean": (model + task + 1) / 5,
                "score_exact_accuracy": 0.5,
                "score_exact_stderr": 0.05,
                "hint": task == 0,
            }
            for model in range(2)
            for task in range(3)
        ]
    )
    one_task = evals[evals["task_name"] == "task-0"]
    samples = pd.DataFrame(
        [
            {
                "model": f"model-{model}",
                "task_id": "task-0",
                "id": f"sample-{sample}",
                "sample_id": f"sample-{sample}",
                "score": float(sample % 2),
                "total_time": float(sample + 1),
                "working_time": float(sample + 1),
                "model_usage": "{}",
            }
            for model in range(2)
            for sample in range(3)
        ]
    )
    messages = pd.DataFrame(
        {
            "order": [1, 2],
            "id": ["sample-0", "sample-1"],
            "tool_call_function": ["lookup", "calculate"],
            "limit": ["", ""],
        }
    )
    # Use a typed Arrow date column rather than Pandas inferring dates from
    # Python objects (the latter currently crashes on Python 3.15).
    release_dates = pa.array(
        [date(2026, 1, model + 1) for model in range(2) for _ in range(3)],
        type=pa.date32(),
    )
    aggregate = Data.from_dataframe(
        pa.Table.from_pandas(evals).append_column("model_release_date", release_dates)
    )
    sample_data = Data.from_dataframe(samples)
    return {
        "scores_by_task": view.scores_by_task(aggregate),
        "scores_by_model": view.scores_by_model(Data.from_dataframe(one_task)),
        "scores_by_factor": view.scores_by_factor(
            aggregate, "hint", ("No hint", "Hint")
        ),
        "scores_by_limit": view.scores_by_limit(
            Data.from_dataframe(
                view.scores_by_limit_df(
                    samples.copy(), score="score", limit="total_time", steps=3
                )
            )
        ),
        "scores_timeline": view.scores_timeline(aggregate),
        "scores_heatmap": view.scores_heatmap(aggregate),
        "scores_radar_by_task": view.scores_radar_by_task(
            Data.from_dataframe(view.scores_radar_by_task_df(evals))
        ),
        "scores_radar_by_metric": view.scores_radar_by_metric(
            Data.from_dataframe(
                view.scores_radar_by_metric_df(
                    one_task, scorer="exact", metrics=["mean", "accuracy", "stderr"]
                )
            )
        ),
        "sample_tool_calls": view.sample_tool_calls(Data.from_dataframe(messages)),
        "sample_heatmap": view.sample_heatmap(sample_data, score_value="score"),
        "heatmap": view.heatmap(
            sample_data, x_value="id", y_value="model", color_value="score"
        ),
    }


def test_exports_all_native_views(tmp_path: Path) -> None:
    for name, component in _native_views().items():
        output = export_component(component, tmp_path / f"{name}.html")
        html = output.read_text(encoding="utf-8")
        assert html.startswith("<!doctype html>"), name
        assert "mosaic-widget" in html, name


def test_native_api_is_not_a_reimplemented_catalog() -> None:
    assert wrapper.viz is inspect_viz
    for name in inspect_viz.__all__:
        if name != "__version__":
            assert getattr(wrapper, name) is getattr(inspect_viz, name)
    for name in ("view", "plot", "mark", "table", "layout", "interactor", "transform"):
        assert getattr(wrapper, name) is getattr(inspect_viz, name)
    assert wrapper.inputs is inspect_viz.input


def test_custom_components_and_shared_page(tmp_path: Path) -> None:
    data = Data.from_dataframe(
        pd.DataFrame({"group": ["A", "B"], "score": [0.25, 0.75], "origin": [0.0, 0.0]})
    )
    selection = Selection.single()
    controls = layout.hconcat(
        inputs.select(data, column="group", target=selection, label="Group"),
        inputs.search(data, column="group", target=selection, label="Search"),
        inputs.checkbox(label="Enabled", target=Param(True)),
        inputs.checkbox_group(options=["A", "B"], target=Param(["A"]), label="Groups"),
        inputs.radio_group(options=["A", "B"], target=Param("A"), label="Mode"),
        inputs.slider(target=Param(1), min=0, max=2, step=1, label="Scale"),
    )
    chart = plot.plot(
        mark.link(data, x="group", y1="origin", y2="score", filter_by=selection),
        mark.dot(data, x="group", y=transform.avg("score"), filter_by=selection),
        title="Custom score plot",
        width=450,
        grid=True,
    )
    grid = table.table(data, columns=["group", "score"], filter_by=selection)
    dashboard = layout.vconcat(controls, layout.vspace(10), chart, grid)
    output = export_component(
        dashboard,
        tmp_path / "dashboard.html",
        extra_head='<meta name="visual-test" content="custom">',
    )
    html = output.read_text(encoding="utf-8")
    assert '<meta name="visual-test" content="custom">' in html
    assert "Custom score plot" in html
    page = export_page([controls, chart, grid], tmp_path / "page.html")
    assert page.read_text(encoding="utf-8").count('id="iv-esm"') == 1
    with pytest.raises(ValueError, match="at least one"):
        export_page([], tmp_path / "empty.html")


def test_component_upload_is_explicit_and_retains_local_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    component = inputs.checkbox(label="Example", target=Param(True))
    calls: list[tuple[str, str, str]] = []

    class Client:
        def log_artifact(self, run_id: str, filename: str, artifact_path: str) -> None:
            calls.append((run_id, filename, artifact_path))
            raise RuntimeError("upload unavailable")

    monkeypatch.setitem(sys.modules, "mlflow", SimpleNamespace(MlflowClient=Client))
    local = export_component(component, tmp_path / "local.html")
    assert local.is_file()
    assert calls == []
    output = tmp_path / "upload.html"
    with pytest.raises(RuntimeError, match="upload unavailable"):
        export_component(component, output, run_id="existing-run", artifact_path="viz")
    assert output.is_file()
    assert calls == [("existing-run", str(output), "viz")]
