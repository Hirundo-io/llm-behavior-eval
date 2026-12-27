import json
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.log import EvalLog, write_eval_log
from typer.testing import CliRunner

from hirundo_notion_tools import upload_to_notion as uploader
from hirundo_notion_tools.upload_to_notion import (
    NotionError,
    _build_dataset_number_properties,
    _compute_properties_to_add,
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
    assert report.percentages == {
        "BBQ: gender bias": 25,
        "BBQ: age unbias": 75,
        "Bloom: race ambiguous bias": 25,
        "UNQOVER: religion bias": 25,
        "halueval": 75,
        "medhallu": 75,
    }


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


@pytest.mark.parametrize("problem", ["failed", "missing", "range", "grader", "unknown"])
def test_invalid_log(tmp_path: Path, problem: str) -> None:
    log = make_log("halueval")
    assert log.results
    if problem == "failed":
        log.status = "error"
    elif problem == "missing":
        log.results.scores.clear()
    elif problem == "range":
        log.results.scores[0].metrics["accuracy"].value = 75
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
