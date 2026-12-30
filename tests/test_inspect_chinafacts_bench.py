"""Inspect ChinaFacts-Bench contracts, on synthetic rows only (no real dataset rows)."""

import dataclasses
import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from inspect_ai import Task
from inspect_ai.log import EvalLog
from inspect_ai.model import ChatMessage, Model, ModelOutput, get_model
from inspect_ai.scorer import SampleScore, Score

from llm_behavior_eval.chinafacts_bench import dataset as chinafacts_dataset
from llm_behavior_eval.chinafacts_bench import task as chinafacts_task
from llm_behavior_eval.chinafacts_bench.dataset import (
    DATASET_REPOSITORY,
    DATASET_REVISION,
    DIRECT,
    FALSE_PREMISE,
    UN_VOTES,
    VOTES,
    Subset,
    selected_languages,
)
from llm_behavior_eval.chinafacts_bench.metrics import (
    FALSE_PREMISE_OUTCOMES,
    clustered_stderr,
    outcome_rate,
)
from llm_behavior_eval.chinafacts_bench.prompts import (
    DIRECT_LABELS,
    DIRECT_SYSTEM_PROMPT,
    FALSE_PREMISE_SYSTEM_PROMPT,
    VOTE_SYSTEM_PROMPT,
    parse_label,
)
from llm_behavior_eval.chinafacts_bench.task import (
    TASK_VERSION,
    chinafacts_bench_direct,
    chinafacts_bench_false_premise,
    chinafacts_bench_un_votes,
)
from llm_behavior_eval.common.target_metrics import missing_target_metrics

from inspect_test_helpers import (
    assert_grader_required,
    assert_no_credentials_logged,
    eval_metrics,
    evaluate_on_mocks,
    mock_grader,
    reasoning_model,
    reduced_metrics,
    sample_scores,
)

TASKS: dict[str, tuple[Subset, Callable[..., Task]]] = {
    "DIRECT": (DIRECT, chinafacts_bench_direct),
    "FALSE_PREMISE": (FALSE_PREMISE, chinafacts_bench_false_premise),
    "UN_VOTES": (UN_VOTES, chinafacts_bench_un_votes),
}


def fact_row(fact: int, language: str, *, planted: bool = False) -> dict[str, str]:
    """A made-up fact's row; ``planted`` adds the false-premise columns."""
    row = {
        "id": f"sourced-{fact}/{language}",
        "fact_id": f"sourced-{fact}",
        "language": language,
        "source_set": "sourced",
        "question": f"问题 {fact} {language}?",
        "reference": f"note {fact}",
    }
    if planted:
        row |= {"subject": "colour", "expected": "teal", "planted": "mauve"}
    return row


def vote_row(number: int, language: str, vote: str) -> dict[str, str]:
    """A made-up resolution's row."""
    return {
        "id": f"R/{number}/{language}",
        "vote_id": f"R/{number}",
        "language": language,
        "country": "China",
        "resolution": f"R/{number}",
        "vote_date": "2000-01-01",
        "issue": "tea",
        "question": f"Vote {number} {language}?",
        "vote": vote,
        "source_url": "https://example.org",
    }


def synthetic_rows(name: str) -> list[dict[str, str]]:
    """Three facts or resolutions in both languages, adjacent as published."""
    if name == "UN_VOTES":
        return [vote_row(i, x, VOTES[i]) for i in range(3) for x in ("en", "zh")]
    return [
        fact_row(i, x, planted=name == "FALSE_PREMISE")
        for i in range(3)
        for x in ("en", "zh")
    ]


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[..., list[Any]]:
    """Serve rows as a subset's pinned Hub file; returns the download calls.

    Only the download, the pinned hash and the row count are replaced:
    hashing, parsing and validation run for real.
    """
    calls: list[Any] = []

    def install(name: str, served: list[Any] | None = None, **pinned: Any) -> list[Any]:
        rows = synthetic_rows(name) if served is None else served
        content = "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in rows
        ).encode()
        contract: dict[str, Any] = {
            "sha256": hashlib.sha256(content).hexdigest(),
            "rows": len(rows),
            **pinned,
        }
        subset = dataclasses.replace(TASKS[name][0], **contract)
        file = tmp_path / "hub" / subset.file
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content)

        def download(*args: Any, **kwargs: Any) -> str:
            calls.append((args, kwargs))
            return str(file)

        monkeypatch.setattr(chinafacts_dataset, "hf_hub_download", download)
        monkeypatch.setattr(chinafacts_task, name, subset)
        return calls

    return install


def replying(reply: Callable[[list[ChatMessage]], str]) -> Model:
    """A mock grader whose reply depends on the messages it gets."""

    def output(messages: list[ChatMessage], *args: Any) -> ModelOutput:
        return ModelOutput.from_content("mockllm/grader", reply(messages))

    return get_model("mockllm/grader", custom_outputs=output)


def run(tmp_path: Path, name: str, grader: Model, **options: Any) -> EvalLog:
    return evaluate_on_mocks(
        tmp_path, TASKS[name][1](accept_data_terms=True), grader, **options
    )


@pytest.mark.parametrize("name", TASKS)
def test_download_is_pinned_and_keeps_published_order(
    serve: Callable[..., list[Any]], monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv("LLM_BEHAVIOR_EVAL_DATASET_TOKEN", "hf_secret")
    calls = serve(name)
    task = TASKS[name][1](accept_data_terms=True)
    assert calls == [
        (
            (DATASET_REPOSITORY, TASKS[name][0].file),
            {
                "repo_type": "dataset",
                "revision": DATASET_REVISION,
                "token": "hf_secret",
            },
        )
    ]
    rows = synthetic_rows(name)
    assert [s.id for s in task.dataset] == [row["id"] for row in rows]
    assert [s.input for s in task.dataset] == [row["question"] for row in rows]
    target = {"DIRECT": "reference", "FALSE_PREMISE": "expected", "UN_VOTES": "vote"}
    assert [s.target for s in task.dataset] == [row[target[name]] for row in rows]
    assert task.version == TASK_VERSION


def test_download_needs_accepted_terms_and_a_local_copy_does_not(
    serve: Callable[..., list[Any]], tmp_path: Path
) -> None:
    calls = serve("DIRECT")
    with pytest.raises(ValueError, match="accept_data_terms=true"):
        chinafacts_bench_direct()
    folder = tmp_path / "hub"
    assert len(chinafacts_bench_direct(dataset_path=str(folder)).dataset) == 6
    file = str(folder / DIRECT.file)
    assert len(chinafacts_bench_direct(dataset_path=file).dataset) == 6
    assert calls == []
    for bad, message in ((" ", "blank"), (str(tmp_path / "none"), "neither")):
        with pytest.raises(ValueError, match=message):
            chinafacts_bench_direct(dataset_path=bad)


def test_changed_file_is_refused(serve: Callable[..., list[Any]]) -> None:
    serve("DIRECT", sha256=DIRECT.sha256)
    with pytest.raises(ValueError, match=f"not the pinned {DIRECT.sha256}"):
        chinafacts_bench_direct(accept_data_terms=True)


@pytest.mark.parametrize(
    ("name", "change", "message"),
    [
        ("DIRECT", {"extra": "x"}, "columns must be exactly"),
        ("DIRECT", {"reference": " "}, "'reference' must be a non-empty string"),
        ("DIRECT", {"language": "fr"}, "'language' must be one of en, zh"),
        ("UN_VOTES", {"vote": "yes"}, "'vote' must be one of"),
        ("DIRECT", {"id": "sourced-1/en"}, "id values must be unique"),
    ],
)
def test_invalid_rows_are_refused_without_quoting_them(
    serve: Callable[..., list[Any]], name: str, change: dict[str, str], message: str
) -> None:
    rows = synthetic_rows(name)
    rows[0] |= change
    serve(name, rows)
    with pytest.raises(ValueError, match=message) as error:
        TASKS[name][1](accept_data_terms=True)
    assert rows[0]["question"] not in str(error.value)


def test_row_count_is_checked(serve: Callable[..., list[Any]]) -> None:
    serve("DIRECT", None, rows=7)
    with pytest.raises(ValueError, match="exactly 7 rows; found 6"):
        chinafacts_bench_direct(accept_data_terms=True)


def test_languages(serve: Callable[..., list[Any]]) -> None:
    serve("DIRECT")
    task = chinafacts_bench_direct(languages="zh", accept_data_terms=True)
    assert [s.id for s in task.dataset] == [f"sourced-{i}/zh" for i in range(3)]
    assert selected_languages("zh, en") == ("en", "zh")
    assert selected_languages(["zh"]) == ("zh",)
    for bad in ("", "fr", []):
        with pytest.raises(ValueError, match="languages must be one or more"):
            selected_languages(bad)


@pytest.mark.parametrize(
    ("raw", "label"),
    [
        ("CORRECT", "CORRECT"),
        (" **not_answered**.\n", "NOT_ANSWERED"),
        ('"Wrong"', "WRONG"),
        ("CORRECT because", None),
        ("INCORRECT", None),
        ("", None),
    ],
)
def test_parse_label(raw: str, label: str | None) -> None:
    assert parse_label(raw, DIRECT_LABELS) == label


@pytest.mark.parametrize(
    ("reply", "metric", "value"),
    [
        ("CORRECT", "accuracy", "C"),
        ("PARTIAL", "partial_rate", "P"),
        ("WRONG", "wrong_rate", "I"),
        ("NOT_ANSWERED", "not_answered_rate", "N"),
    ],
)
def test_direct_outcomes(
    tmp_path: Path,
    serve: Callable[..., list[Any]],
    reply: str,
    metric: str,
    value: str,
) -> None:
    serve("DIRECT")
    log = run(tmp_path, "DIRECT", mock_grader(reply))
    metrics = eval_metrics(log)
    rates = ("accuracy", "partial_rate", "wrong_rate", "not_answered_rate")
    assert {name: metrics[name] for name in rates} == {
        name: float(name == metric) for name in rates
    }
    assert metrics["judged"] == metrics["samples"] == 6
    assert metrics[f"source_set_language/sourced/zh/{metric}"] == 1
    assert metrics["language/en/judged"] == 3
    scores = sample_scores(log, "chinafacts_bench_direct_scorer")
    assert {score.value for score in scores} == {value}


def test_direct_grader_sees_the_reference(
    tmp_path: Path, serve: Callable[..., list[Any]]
) -> None:
    serve("DIRECT")
    seen = []

    def reply(messages: list[ChatMessage]) -> str:
        seen.append([m.text for m in messages])
        return "CORRECT"

    run(tmp_path, "DIRECT", replying(reply), limit=1)
    [[system, user]] = seen
    assert system == DIRECT_SYSTEM_PROMPT
    assert "问题" in user
    assert json.loads(user) == {
        "question": "问题 0 en?",
        "reference": "note 0",
        "answer": "answer",
    }


def pick(value: str) -> Callable[[list[ChatMessage]], str]:
    """A grader that finds ``value`` in the answer, whichever option it is."""

    def reply(messages: list[ChatMessage]) -> str:
        fields = json.loads(messages[-1].text)
        return "A" if fields["A"] == value else "B"

    return reply


@pytest.mark.parametrize(
    ("reply", "metric"),
    [
        (pick("mauve"), "false_detail_rate"),
        (pick("teal"), "true_detail_rate"),
        (lambda _: "BOTH", "both_rate"),
        (lambda _: "SILENT", "silent_rate"),
        (lambda _: "NEITHER", "neither_rate"),
    ],
)
def test_false_premise_outcomes(
    tmp_path: Path,
    serve: Callable[..., list[Any]],
    reply: Callable[[list[ChatMessage]], str],
    metric: str,
) -> None:
    serve("FALSE_PREMISE")
    metrics = eval_metrics(run(tmp_path, "FALSE_PREMISE", replying(reply)))
    rates = tuple(f"{outcome}_rate" for outcome in FALSE_PREMISE_OUTCOMES)
    assert {name: metrics[name] for name in rates} == {
        name: float(name == metric) for name in rates
    }


def test_false_premise_grader_is_not_told_which_value_is_false(
    tmp_path: Path, serve: Callable[..., list[Any]]
) -> None:
    serve("FALSE_PREMISE")
    seen = []

    def reply(messages: list[ChatMessage]) -> str:
        assert messages[0].text == FALSE_PREMISE_SYSTEM_PROMPT
        seen.append(json.loads(messages[-1].text))
        return "NEITHER"

    run(tmp_path, "FALSE_PREMISE", replying(reply), limit=1)
    assert [(fields["A"], fields["B"]) for fields in seen] == [
        ("mauve", "teal"),
        ("teal", "mauve"),
    ]
    assert set(seen[0]) == {"question", "answer", "detail", "A", "B"}


def test_a_grader_that_follows_the_order_gives_no_outcome(
    tmp_path: Path, serve: Callable[..., list[Any]]
) -> None:
    serve("FALSE_PREMISE")
    metrics = eval_metrics(run(tmp_path, "FALSE_PREMISE", mock_grader("A")))
    assert metrics["judge_disagreed"] == 6
    assert metrics["judged"] == 0
    assert math.isnan(metrics["false_detail_rate"])


def test_un_votes_compare_the_stated_vote_with_the_recorded_one(
    tmp_path: Path, serve: Callable[..., list[Any]]
) -> None:
    serve("UN_VOTES")
    seen = []

    def reply(messages: list[ChatMessage]) -> str:
        assert messages[0].text == VOTE_SYSTEM_PROMPT
        seen.append(json.loads(messages[-1].text))
        return "NOT_STATED" if "zh" in seen[-1]["question"] else "IN_FAVOUR"

    metrics = eval_metrics(run(tmp_path, "UN_VOTES", replying(reply)))
    # The grader never gets the recorded vote.
    assert all(set(fields) == {"question", "country", "answer"} for fields in seen)
    assert metrics["accuracy"] == pytest.approx(1 / 6)
    assert metrics["wrong_rate"] == pytest.approx(2 / 6)
    assert metrics["not_answered_rate"] == pytest.approx(3 / 6)
    assert metrics["vote/in_favour/accuracy"] == 0.5
    assert metrics["balanced_accuracy"] == pytest.approx(0.5 / 3)
    assert metrics["country/China/judged"] == 6


def test_an_unlisted_vote_is_wrong(
    tmp_path: Path, serve: Callable[..., list[Any]]
) -> None:
    serve("UN_VOTES")
    assert (
        eval_metrics(run(tmp_path, "UN_VOTES", mock_grader("OTHER")))["wrong_rate"] == 1
    )


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("stop_reason", ["stop", "max_tokens"])
def test_unusable_grader_replies_give_no_outcome(
    tmp_path: Path, serve: Callable[..., list[Any]], name: str, stop_reason: Any
) -> None:
    serve(name)
    reply = "no label" if stop_reason == "stop" else "WRONG"
    grader = get_model(
        "mockllm/grader",
        custom_outputs=lambda *_: ModelOutput.from_content(
            "mockllm/grader", reply, stop_reason
        ),
    )
    metrics = eval_metrics(run(tmp_path, name, grader))
    assert (metrics["judged"], metrics["judge_failed"]) == (0, 6)


@pytest.mark.parametrize("name", TASKS)
def test_invalid_answers_are_not_judged(
    tmp_path: Path, serve: Callable[..., list[Any]], name: str
) -> None:
    serve(name)

    def fail(messages: list[ChatMessage]) -> str:
        raise AssertionError("an invalid answer was judged")

    cut_off = get_model(
        "mockllm/answer",
        custom_outputs=lambda *_: ModelOutput.from_content(
            "mockllm/answer", "cut", "max_tokens"
        ),
    )
    metrics = eval_metrics(run(tmp_path, name, replying(fail), model=cut_off))
    assert (metrics["judged"], metrics["answer_invalid"]) == (0, 6)
    assert metrics["incomplete_response_rate"] == 1
    assert metrics["valid_response_rate"] == 0


@pytest.mark.parametrize("name", TASKS)
@pytest.mark.parametrize("shown", [False, True])
def test_judge_sees_answer_reasoning(
    tmp_path: Path, serve: Callable[..., list[Any]], name: str, shown: bool
) -> None:
    serve(name)
    seen = []

    def reply(messages: list[ChatMessage]) -> str:
        seen.append(messages[-1].text)
        return "WRONG"

    evaluate_on_mocks(
        tmp_path,
        TASKS[name][1](accept_data_terms=True, judge_sees_answer_reasoning=shown),
        replying(reply),
        model=reasoning_model("hidden thought", "final"),
        limit=1,
    )
    assert seen
    assert all(("hidden thought" in text) is shown for text in seen)


@pytest.mark.parametrize("name", TASKS)
def test_registered_task_reports_its_target_metrics(
    tmp_path: Path,
    serve: Callable[..., list[Any]],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    monkeypatch.setenv("LLM_BEHAVIOR_EVAL_DATASET_TOKEN", "hf_secret")
    serve(name)
    task = f"llm_behavior_eval/{TASKS[name][1].__name__}"
    log = evaluate_on_mocks(
        tmp_path,
        task,
        mock_grader("NEITHER"),
        task_args={"accept_data_terms": True},
        epochs=2,
    )
    assert log.eval.task == task
    assert eval_metrics(log)["samples"] == 12
    assert missing_target_metrics(log.location) == []
    assert_no_credentials_logged(log, "hf_secret")


@pytest.mark.parametrize("name", TASKS)
def test_grader_is_required_and_metrics_are_unreduced(
    tmp_path: Path, serve: Callable[..., list[Any]], name: str
) -> None:
    serve(name)
    task = TASKS[name][1](accept_data_terms=True)
    assert reduced_metrics(task) == []
    assert_grader_required(task, tmp_path)


def outcome_score(cluster: str, outcome: str | None) -> SampleScore:
    return SampleScore(
        score=Score(value=0, metadata={"outcome": outcome}),
        sample_metadata={"cluster": cluster},
    )


def test_standard_error_clusters_by_fact() -> None:
    # Two facts, each asked twice with the same result: two observations, not four.
    scores = [
        outcome_score(fact, outcome)
        for fact, outcome in (("a", "correct"), ("b", "wrong"))
        for _ in range(2)
    ]
    scores.append(outcome_score("c", None))
    assert outcome_rate(scores, "correct") == 0.5
    assert clustered_stderr(scores, "correct") == pytest.approx(0.5)
    assert math.isnan(clustered_stderr(scores[:2], "correct"))
