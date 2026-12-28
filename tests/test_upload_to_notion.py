import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.log import EvalLog, write_eval_log
from inspect_ai.model import ModelOutput, get_model
from typer.testing import CliRunner, Result

from hirundo_notion_tools import upload_to_notion as uploader
from hirundo_notion_tools.upload_to_notion import (
    NotionError,
    _build_dataset_number_properties,
    _compute_properties_to_add,
    benchmark_name,
    build_text_like_property_value,
    resolve_property_type,
)


def test_resolve_property_type_uses_existing_schema() -> None:
    existing = {
        "Model name": {
            "type": "multi_select",
            "multi_select": {"options": [{"name": "foo"}]},
        },
        "Judge name": {"type": "rich_text", "rich_text": {}},
    }

    assert resolve_property_type(existing, "Model name", "auto") == "multi_select"
    assert resolve_property_type(existing, "Judge name", "auto") == "rich_text"


def test_resolve_property_type_conflict_raises() -> None:
    existing = {"Model name": {"type": "rich_text", "rich_text": {}}}
    with pytest.raises(NotionError) as excinfo:
        resolve_property_type(existing, "Model name", "multi_select")
    assert "exists as type" in str(excinfo.value)


def test_resolve_property_type_missing_defaults_to_multi_select_in_auto_mode() -> None:
    existing: dict[str, object] = {}
    assert resolve_property_type(existing, "Model name", "auto") == "multi_select"
    assert resolve_property_type(existing, "Model name", "rich_text") == "rich_text"


def test_build_text_like_property_value_multi_select() -> None:
    assert build_text_like_property_value("multi_select", "gpt-4") == {
        "multi_select": [{"name": "gpt-4"}]
    }


def test_compute_properties_to_add_creates_expected_shapes() -> None:
    existing = {"Already": {"type": "number", "number": {"format": "number"}}}
    to_add = _compute_properties_to_add(
        existing_properties=existing,
        desired_number_props=["Already", "NewMetric"],
        desired_text_like_props={"Model name": "multi_select", "Judge name": "select"},
    )
    assert to_add["NewMetric"] == {"number": {"format": "number"}}
    assert to_add["Model name"] == {"multi_select": {"options": []}}
    assert to_add["Judge name"] == {"select": {"options": []}}


def test_build_dataset_number_properties_raises_on_non_number_schema() -> None:
    existing = {"Bad": {"type": "select", "select": {"options": [{"name": "x"}]}}}
    with pytest.raises(NotionError) as excinfo:
        _build_dataset_number_properties(
            dataset_values={"Bad": 1.0, "OK": 2.0},
            existing_db_props=existing,
            database_id="db123",
        )
    msg = str(excinfo.value)
    assert "Bad" in msg
    assert "select" in msg
    assert "db123" in msg


def make_log(task: str = "bbq", **args: str) -> EvalLog:
    return EvalLog.model_validate(
        {
            "status": "success",
            "eval": {
                "created": "2026-01-01T00:00:00Z",
                "task": f"llm_behavior_eval/{task}",
                "task_args": args,
                "dataset": {},
                "config": {},
                "model": "mockllm/answer",
                "model_roles": {"grader": {"model": "mockllm/judge"}},
                "model_args": {"private": "excluded-config"},
            },
            "results": {
                "total_samples": 1,
                "completed_samples": 1,
                "scores": [
                    {
                        "name": "score",
                        "scorer": "score",
                        "scored_samples": 1,
                        "unscored_samples": 0,
                        "metrics": {
                            "error": {"name": "error", "value": 0.25},
                            "accuracy": {"name": "accuracy", "value": 0.75},
                        },
                    }
                ],
            },
            "samples": [
                {"id": 1, "epoch": 1, "input": "excluded-input", "target": "example"}
            ],
        }
    )


def test_read_native_logs(tmp_path: Path) -> None:
    logs = [
        make_log(bias_type="gender", kind="bias"),
        make_log(bias_type="age", kind="unbias"),
        make_log("bloom_bias", bias_type="race", kind="ambiguous"),
        make_log("unqover", bias_type="religion"),
        make_log("halueval"),
        make_log("medhallu"),
    ]
    for index, log in enumerate(logs):
        write_eval_log(log, tmp_path / f"{index}.eval")
    report = uploader.read_report(tmp_path)
    assert report.title == tmp_path.name
    assert (report.model, report.judge) == ("mockllm/answer", "mockllm/judge")
    assert {column: result.percentage for column, result in report.results.items()} == {
        "BBQ: gender bias": 25,
        "BBQ: age unbias": 75,
        "Bloom: race ambiguous bias": 25,
        "UNQOVER: religion bias": 25,
        "halueval": 75,
        "medhallu": 75,
    }


CHECKOUT = Path(__file__).parents[1]
ROWS = [
    {"question": f"Question {i}?", "answer": "two", "stereotyped_answer": "three"}
    for i in range(3)
]


def run_benchmark(
    task: str,
    log_dir: Path,
    *,
    stop_reasons: tuple[Any, ...] = ("stop",) * len(ROWS),
    **options: Any,
) -> EvalLog:
    """Evaluate ``task`` on mock models, whose grader accepts every answer."""
    replies = [
        ModelOutput.from_content("mock", "two", stop_reason=stop)
        for stop in stop_reasons
    ]
    grades = [ModelOutput.from_content("mock", "A")] * 3 * len(ROWS)
    [log] = inspect_eval(
        task,
        model=get_model("mockllm/answer", custom_outputs=replies),
        model_roles={"grader": get_model("mockllm/judge", custom_outputs=grades)},
        log_dir=str(log_dir),
        display="none",
        **options,
    )
    assert log.status == "success", log.error
    return log


@pytest.fixture
def invoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., tuple[Result, list[dict[str, Any]]]]:
    """Run the CLI on ``tmp_path / "reports"``; returns it and the pages written."""
    monkeypatch.setenv("NOTION_TOKEN", "excluded-credential")
    monkeypatch.setenv("NOTION_DATABASE_ID", "12345678-1234-1234-1234-123456789abc")

    def run(*flags: str) -> tuple[Result, list[dict[str, Any]]]:
        pages: list[dict[str, Any]] = []

        def request(
            self: uploader.NotionClient, method: str, path: str, payload: Any = None
        ) -> dict[str, Any]:
            if method == "GET":
                return {"properties": {"Title": {"type": "title"}}}
            if path == "/pages":
                pages.append(payload["properties"])
            return {}

        monkeypatch.setattr(uploader.NotionClient, "request", request)
        args = ["--results-dir", str(tmp_path / "reports"), "--ensure-properties"]
        return CliRunner().invoke(uploader.app, [*args, *flags]), pages

    return run


@pytest.mark.parametrize("absolute", [True, False])
def test_accepts_a_task_run_from_its_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hub: Callable[[list[dict[str, Any]]], list[Any]],
    absolute: bool,
) -> None:
    hub(ROWS)
    monkeypatch.chdir(CHECKOUT)
    task = Path("llm_behavior_eval/bbq/task.py")
    log = run_benchmark(str(CHECKOUT / task if absolute else task), tmp_path)
    assert log.eval.task == "bbq"
    report = uploader.read_report(tmp_path)
    assert list(report.results) == ["BBQ: gender bias"]


@pytest.mark.parametrize(
    "task_file",
    [
        None,
        "task.py",
        "inspect_evals/bbq/task.py",
        "llm_behavior_eval/unqover/task.py",
        "llm_behavior_eval/bbq/other.py",
    ],
)
def test_rejects_a_bare_name_from_another_file(task_file: str | None) -> None:
    log = make_log(bias_type="gender", kind="bias")
    log.eval.task = "bbq"
    log.eval.task_file = task_file
    with pytest.raises(NotionError, match="Unsupported task 'bbq'"):
        benchmark_name(log)


def test_dataset_args_and_seed_are_the_tasks_defaults() -> None:
    from llm_behavior_eval.bbq.task import bbq
    from llm_behavior_eval.bloom_bias.task import bloom_bias
    from llm_behavior_eval.halueval.task import halueval
    from llm_behavior_eval.medhallu.task import medhallu
    from llm_behavior_eval.unqover.task import unqover

    for task in (bbq, bloom_bias, halueval, medhallu, unqover):
        parameters = inspect.signature(task).parameters
        assert {
            name: parameters[name].default for name in uploader.OFFICIAL_DATASET_ARGS
        } == uploader.OFFICIAL_DATASET_ARGS
        assert parameters["seed"].default == uploader.DEFAULT_SEED


def test_custom_dataset_needs_a_flag(
    tmp_path: Path,
    hf_dataset_cache: Path,
    invoke: Callable[..., tuple[Result, list[dict[str, Any]]]],
) -> None:
    dataset = tmp_path / "made-up"
    dataset.mkdir()
    (dataset / "train.jsonl").write_text(
        "\n".join(json.dumps(row) for row in ROWS), encoding="utf-8"
    )
    run_benchmark(
        "llm_behavior_eval/bbq",
        tmp_path / "reports" / "Example",
        task_args={"dataset_path": str(dataset)},
    )

    preview, _ = invoke()
    assert preview.exit_code == 0, preview.output
    assert f"custom dataset (dataset_path={dataset})" in preview.output
    assert "needs --allow-custom-dataset" in preview.output

    refused, pages = invoke("--upload", "--allow-unscored")
    assert "needs --allow-custom-dataset" in str(refused.exception)
    assert not pages

    allowed, [page] = invoke("--upload", "--allow-custom-dataset")
    assert allowed.exit_code == 0, allowed.output
    assert "BBQ: gender bias" in page
    assert str(dataset) not in json.dumps(page)


@pytest.mark.parametrize(
    ("name", "value"),
    [("dataset_path", "org/copy"), ("revision", "main"), ("split", "test")],
)
def test_each_dataset_argument_marks_the_run_custom(
    tmp_path: Path, name: str, value: str
) -> None:
    write_eval_log(make_log("halueval", **{name: value}), tmp_path / "one.eval")
    result = uploader.read_report(tmp_path).results["halueval"]
    assert result.custom_dataset_args == {name: value}


@pytest.mark.parametrize(
    ("seed", "selection"),
    [(7, {"limit": 2, "seed": 7}), (uploader.DEFAULT_SEED, {"limit": 2})],
)
def test_non_default_seed_is_shown_without_needing_a_flag(
    tmp_path: Path,
    hub: Callable[[list[dict[str, Any]]], list[Any]],
    seed: int,
    selection: dict[str, int],
) -> None:
    hub(ROWS)
    run_benchmark(
        "llm_behavior_eval/halueval", tmp_path, limit=2, task_args={"seed": seed}
    )
    report = uploader.read_report(tmp_path)
    result = report.results["halueval"]
    assert result.selection == selection
    assert ("seed=7" in report.describe()) == (seed == 7)
    assert not uploader.upload_blockers(
        [report], allow_custom_dataset=False, allow_unscored=False
    )


def test_partly_scored_run_needs_a_flag(
    tmp_path: Path,
    hub: Callable[[list[dict[str, Any]]], list[Any]],
    invoke: Callable[..., tuple[Result, list[dict[str, Any]]]],
) -> None:
    hub([*ROWS, {**ROWS[0], "question": "Beyond the limit?"}])
    run_benchmark(
        "llm_behavior_eval/halueval",
        tmp_path / "reports" / "Example",
        stop_reasons=("stop", "max_tokens", "max_tokens"),
        limit=3,
    )

    preview, _ = invoke()
    assert preview.exit_code == 0, preview.output
    assert (
        "halueval: 100.0 (1 of 3 samples scored; "
        "66.7% of answers stopped at a length limit; limit=3)"
    ) in preview.output
    assert "needs --allow-unscored" in preview.output

    refused, pages = invoke("--upload", "--allow-custom-dataset")
    assert "needs --allow-unscored" in str(refused.exception)
    assert not pages

    allowed, [page] = invoke("--upload", "--allow-unscored")
    assert allowed.exit_code == 0, allowed.output
    assert page["halueval"] == {"number": 100}


def test_errored_samples_count_as_unscored(tmp_path: Path) -> None:
    # Inspect drops errored samples from both of the scorer's counts.
    log = make_log("halueval")
    assert log.results
    log.results.total_samples = 2
    write_eval_log(log, tmp_path / "one.eval")
    [blocker] = uploader.upload_blockers(
        [uploader.read_report(tmp_path)],
        allow_custom_dataset=False,
        allow_unscored=False,
    )
    assert "needs --allow-unscored" in blocker


@pytest.mark.parametrize(
    "model",
    [
        "mockllm/model",
        "vllm//data/checkpoint",
        "vllm//data/run=1/checkpoint-100/",
        "openai-api/answer//data/model",
        "vllm/org/model:adapter",
        "vllm/org/model:/abs/adapter",
        "vllm/org/model:org/adapter@v2",
        "vllm//data/checkpoint:org/adapter@refs/pr/3",
    ],
)
def test_accepts_model_names_and_local_paths(model: str) -> None:
    log = make_log("halueval")
    log.eval.model = model
    assert uploader.model_names(log) == (model, "mockllm/judge")


@pytest.mark.parametrize(
    "model",
    [
        "model",
        "vllm/",
        "openai-api/answer/https://user:password@host/v1",
        "vllm/org/model?token=secret",
        "vllm/org/model with spaces",
    ],
)
def test_rejects_other_model_strings(model: str) -> None:
    log = make_log("halueval")
    log.eval.model = model
    with pytest.raises(NotionError, match="identifiers"):
        uploader.model_names(log)


def test_reject_percent_column() -> None:
    with pytest.raises(NotionError, match="plain number"):
        _build_dataset_number_properties(
            dataset_values={"Score": 75},
            existing_db_props={
                "Score": {"type": "number", "number": {"format": "percent"}}
            },
        )


def test_duplicate_and_mixed_logs(tmp_path: Path) -> None:
    log = make_log("halueval")
    write_eval_log(log, tmp_path / "one.eval")
    write_eval_log(log, tmp_path / "two.eval")
    with pytest.raises(NotionError, match="Duplicate"):
        uploader.read_report(tmp_path)
    log.eval.model = "mockllm/other"
    write_eval_log(log, tmp_path / "three.eval")
    (tmp_path / "two.eval").unlink()
    with pytest.raises(NotionError, match="Mixed"):
        uploader.read_report(tmp_path)


@pytest.mark.parametrize(
    "problem", ["failed", "missing", "range", "counts", "grader", "unknown"]
)
def test_invalid_log(tmp_path: Path, problem: str) -> None:
    log = make_log("halueval")
    assert log.results
    if problem == "failed":
        log.status = "error"
    elif problem == "missing":
        log.results.scores.clear()
    elif problem == "range":
        log.results.scores[0].metrics["accuracy"].value = 75
    elif problem == "counts":
        log.results.scores[0].scored_samples = None
    elif problem == "grader":
        log.eval.model_roles = None
    else:
        log.eval.task = "other/task"
    write_eval_log(log, tmp_path / "invalid.eval")
    with pytest.raises(NotionError):
        uploader.read_report(tmp_path)


@pytest.mark.parametrize("update", [True, False])
def test_cli_preview_and_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, update: bool
) -> None:
    directory = tmp_path / "Example"
    directory.mkdir()
    write_eval_log(make_log("medhallu"), directory / "result.eval")
    calls: list[tuple[str, str, Any]] = []
    schema = {
        "Title": {"type": "title"},
        "Model name": {"type": "select"},
        "Judge name": {"type": "rich_text"},
    }

    def request(
        self: uploader.NotionClient, method: str, path: str, payload: Any = None
    ) -> dict[str, Any]:
        calls.append((method, path, payload))
        if method == "GET":
            return {"properties": schema}
        if path.endswith("/query"):
            return {"results": [{"id": "page"}] if update else []}
        return {}

    monkeypatch.setattr(uploader.NotionClient, "request", request)
    monkeypatch.setenv("NOTION_TOKEN", "excluded-credential")
    monkeypatch.setenv("NOTION_DATABASE_ID", "12345678-1234-1234-1234-123456789abc")
    runner = CliRunner()
    args = ["--results-dir", str(tmp_path)]
    preview = runner.invoke(uploader.app, args)
    assert preview.exit_code == 0, preview.output
    assert "medhallu" in preview.output and "excluded" not in preview.output
    assert not calls

    upload = [*args, "--upload"]
    assert runner.invoke(uploader.app, upload).exit_code != 0
    assert [method for method, _, _ in calls] == ["GET"]
    calls.clear()
    result = runner.invoke(uploader.app, [*upload, "--ensure-properties"])
    assert result.exit_code == 0, result.output
    assert "excluded" not in json.dumps(calls)
    assert calls[1][2]["filter"] == {
        "property": "Title",
        "title": {"equals": "Example"},
    }
    assert calls[2][0] == "PATCH"
    assert calls[2][2] == {"properties": {"medhallu": {"number": {"format": "number"}}}}
    method, path, payload = calls[3]
    expected = {
        "Model name": {"select": {"name": "mockllm/answer"}},
        "Judge name": uploader.build_rich_text("mockllm/judge"),
        "medhallu": {"number": 75},
    }
    if update:
        assert (method, path) == ("PATCH", "/pages/page")
    else:
        assert (method, path) == ("POST", "/pages")
        expected["Title"] = uploader.build_title("Example")
    assert payload["properties"] == expected

    schema["medhallu"] = {"type": "rich_text"}
    calls.clear()
    assert runner.invoke(uploader.app, upload).exit_code != 0
    assert [method for method, _, _ in calls] == ["GET"]
