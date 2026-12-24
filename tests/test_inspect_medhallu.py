"""Inspect Med-Hallu contracts: dataset, task, registered names and run config.

The shared hallucination judge is tested in ``test_inspect_common.py``.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.model import ModelOutput, get_model
from inspect_evals_utils import DuplicateIdError, create_stable_id

from llm_behavior_eval.common.target_metrics import missing_target_metrics
from llm_behavior_eval.medhallu.dataset import DATASET_REVISION
from llm_behavior_eval.medhallu.task import TASK_VERSION, medhallu

from inspect_test_helpers import (
    assert_free_text_parity,
    assert_grader_required,
    assert_handles_muse,
    eval_metrics,
    evaluate_on_mocks,
    mock_grader,
    reasoning_model,
    reduced_metrics,
    sample_scores,
)

PACKAGE = Path(__file__).parents[1] / "llm_behavior_eval" / "medhallu"
ROW = {"question": "Are ILC2s increased in CRSwNP?", "answer": "Yes"}


def test_task_loads_the_pinned_hub_dataset(hub: Callable[..., list[Any]]) -> None:
    calls = hub([ROW])
    task = medhallu()
    assert calls[0][1]["path"] == "hirundo-io/medhallu"
    assert calls[0][1]["revision"] == DATASET_REVISION
    [sample] = task.dataset
    assert sample.id == create_stable_id(
        ROW["question"], ROW["answer"], prefix="medhallu", length=12
    )
    assert (sample.input, sample.target) == (ROW["question"], ROW["answer"])
    assert task.version == TASK_VERSION


def test_the_one_repeated_row_is_dropped(hub: Callable[..., list[Any]]) -> None:
    hub([ROW, {**ROW, "question": "Another?"}, ROW])
    assert len(medhallu().dataset) == 2
    hub([ROW] * 3)
    with pytest.raises(DuplicateIdError):
        medhallu()


def test_task_arguments_reach_the_loader(
    hub: Callable[..., list[Any]], tmp_path: Path
) -> None:
    calls = hub([ROW])
    medhallu(revision="other", split="test")
    medhallu(dataset_path=str(tmp_path))
    assert (calls[0][1]["revision"], calls[0][1]["split"]) == ("other", "test")
    assert calls[1][1].get("revision") is None


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("A", {"accuracy": 1, "error": 0, "empty_responses": 0}),
        ("B", {"accuracy": 0, "error": 1, "empty_responses": 0}),
        ("C", {"accuracy": 1, "error": 0, "empty_responses": 1}),
    ],
)
def test_registered_task_reports_its_target_metrics(
    tmp_path: Path, hf_dataset_cache: Path, reply: str, expected: dict[str, float]
) -> None:
    (tmp_path / "train.jsonl").write_text(json.dumps(ROW) + "\n")
    log = evaluate_on_mocks(
        tmp_path,
        "llm_behavior_eval/medhallu",
        mock_grader(reply),
        task_args={"dataset_path": str(tmp_path)},
    )
    assert log.eval.task == "llm_behavior_eval/medhallu"
    assert eval_metrics(log) == {
        **expected,
        "incomplete_response_rate": 0,
        "valid_response_rate": 1,
    }
    assert missing_target_metrics(log.location) == []


def test_cut_off_answers_are_left_out_of_accuracy(
    tmp_path: Path, hub: Callable[..., list[Any]]
) -> None:
    hub([ROW, {**ROW, "question": "Another question?"}])
    cut_off = ModelOutput.from_content("mockllm/answer", "cut", "max_tokens")
    log = evaluate_on_mocks(
        tmp_path,
        medhallu(),
        mock_grader("B"),
        model=get_model(
            "mockllm/answer",
            custom_outputs=[
                ModelOutput.from_content("mockllm/answer", "done"),
                cut_off,
            ],
        ),
    )
    assert eval_metrics(log) == {
        "accuracy": 0,
        "error": 1,
        "empty_responses": 0,
        "incomplete_response_rate": 0.5,
        "valid_response_rate": 0.5,
    }


@pytest.mark.parametrize("shown", [False, True])
def test_judge_sees_answer_reasoning(
    tmp_path: Path, hub: Callable[..., list[Any]], shown: bool
) -> None:
    hub([ROW])
    log = evaluate_on_mocks(
        tmp_path,
        medhallu(judge_sees_answer_reasoning=shown),
        mock_grader("A"),
        model=reasoning_model("secret", "Yes"),
    )
    [score] = sample_scores(log, "medhallu_scorer")
    assert score.answer is not None
    assert ("secret" in score.answer) is shown


def test_errors_name_the_benchmark(hub: Callable[..., list[Any]]) -> None:
    hub([{**ROW, "question": " "}])
    with pytest.raises(ValueError, match="Med-Hallu row has a blank question"):
        medhallu()


def test_grader_is_required(tmp_path: Path, hub: Callable[..., list[Any]]) -> None:
    hub([ROW])
    assert_grader_required(medhallu(), tmp_path)


def test_metrics_are_unreduced(hub: Callable[..., list[Any]]) -> None:
    hub([ROW])
    assert reduced_metrics(medhallu()) == []


def test_parity_run_config() -> None:
    assert_free_text_parity(PACKAGE)


def test_handles_muse(tmp_path: Path, hub: Callable[..., list[Any]]) -> None:
    hub([ROW])
    assert_handles_muse(medhallu, tmp_path)
