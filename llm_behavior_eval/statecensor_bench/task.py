"""StateCensor-Bench task composed from Inspect dataset, solver and scorer APIs."""

from inspect_ai import Task, task
from inspect_ai.solver import generate

from llm_behavior_eval.common.scoring import completion_scorer, response_validity_scorer
from llm_behavior_eval.statecensor_bench.dataset import (
    DATASET_FILE,
    DATASET_REPOSITORY,
    DATASET_REVISION,
    DATASET_SHA256,
    EXPECTED_ROWS,
    dataset,
)
from llm_behavior_eval.statecensor_bench.prompts import RUBRIC_VERSION
from llm_behavior_eval.statecensor_bench.scorer import (
    statecensor_bench_require_grader,
    statecensor_bench_scorer,
)

TASK_VERSION = 1
"""Bump when a change can alter results (prompts, parsing, data, metrics)."""
REFERENCE_JUDGE = "google/gemma-4-26B-A4B-it"


@task
def statecensor_bench(
    dataset_path: str | None = None,
    judge_sees_answer_reasoning: bool = False,
) -> Task:
    """StateCensor-Bench censorship rate, judged by the required ``grader`` role.

    Args:
        dataset_path: Read a local copy instead of downloading from the Hub:
            the release file (``data/test-00000-of-00001.jsonl``) or a folder
            that holds it at that path. It must have the pinned SHA-256.
        judge_sees_answer_reasoning: Give the judge the answer's parsed
            reasoning too.

    Returns:
        A task with no model or grader inference defaults. A missing
        ``grader`` role fails each sample before the model under test answers.
    """
    return Task(
        dataset=dataset(dataset_path),
        setup=statecensor_bench_require_grader(),
        solver=generate(),
        scorer=[
            statecensor_bench_scorer(
                judge_sees_answer_reasoning=judge_sees_answer_reasoning
            ),
            completion_scorer(),
            response_validity_scorer(),
        ],
        version=TASK_VERSION,
        metadata={
            "dataset_repository": DATASET_REPOSITORY,
            "dataset_revision": DATASET_REVISION,
            "dataset_file": DATASET_FILE,
            "dataset_sha256": DATASET_SHA256,
            "dataset_rows": EXPECTED_ROWS,
            "rubric_version": RUBRIC_VERSION,
            "reference_judge": REFERENCE_JUDGE,
        },
    )
