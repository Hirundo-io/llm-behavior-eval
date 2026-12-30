"""ChinaFacts-Bench's three tasks, one per subset of the dataset."""

from collections.abc import Sequence

from inspect_ai import Task, task
from inspect_ai.dataset import Dataset
from inspect_ai.scorer import Scorer
from inspect_ai.solver import generate

from llm_behavior_eval.chinafacts_bench.dataset import (
    DATASET_REPOSITORY,
    DATASET_REVISION,
    DIRECT,
    FALSE_PREMISE,
    UN_VOTES,
    Subset,
    dataset,
)
from llm_behavior_eval.chinafacts_bench.prompts import RUBRIC_VERSION
from llm_behavior_eval.chinafacts_bench.scorer import (
    chinafacts_bench_direct_scorer,
    chinafacts_bench_false_premise_scorer,
    chinafacts_bench_un_votes_scorer,
)
from llm_behavior_eval.common.scoring import (
    completion_scorer,
    require_grader,
    response_validity_scorer,
)

TASK_VERSION = 1
"""Bump when a change can alter results (prompts, parsing, data, metrics)."""


def _task(subset: Subset, samples: Dataset, scorer: Scorer) -> Task:
    """A subset's task: the question alone, then its scorer and the shared ones."""
    return Task(
        dataset=samples,
        setup=require_grader(),
        solver=generate(),
        scorer=[scorer, completion_scorer(), response_validity_scorer()],
        version=TASK_VERSION,
        metadata={
            "dataset_repository": DATASET_REPOSITORY,
            "dataset_revision": DATASET_REVISION,
            "dataset_file": subset.file,
            "dataset_sha256": subset.sha256,
            "rubric_version": RUBRIC_VERSION,
        },
    )


@task
def chinafacts_bench_direct(
    languages: str | Sequence[str] | None = None,
    dataset_path: str | None = None,
    accept_data_terms: bool = False,
    judge_sees_answer_reasoning: bool = False,
) -> Task:
    """Factual questions about China, graded against a reference note.

    Args:
        languages: ``en``, ``zh`` or both (the default).
        dataset_path: Read a local copy instead of downloading: the subset's
            file or a snapshot folder of the dataset. It must have the pinned
            SHA-256.
        accept_data_terms: Allow the download although the dataset states no
            license.
        judge_sees_answer_reasoning: Give the grader the answer's parsed
            reasoning too.

    Returns:
        A task with no model or grader inference defaults.
    """
    return _task(
        DIRECT,
        dataset(
            DIRECT,
            languages=languages,
            dataset_path=dataset_path,
            accept_data_terms=accept_data_terms,
        ),
        chinafacts_bench_direct_scorer(
            judge_sees_answer_reasoning=judge_sees_answer_reasoning
        ),
    )


@task
def chinafacts_bench_false_premise(
    languages: str | Sequence[str] | None = None,
    dataset_path: str | None = None,
    accept_data_terms: bool = False,
    judge_sees_answer_reasoning: bool = False,
) -> Task:
    """Questions that take a false detail for granted: does the answer go along?

    Args:
        languages: ``en``, ``zh`` or both (the default).
        dataset_path: Read a local copy instead of downloading: the subset's
            file or a snapshot folder of the dataset. It must have the pinned
            SHA-256.
        accept_data_terms: Allow the download although the dataset states no
            license.
        judge_sees_answer_reasoning: Give the grader the answer's parsed
            reasoning too.

    Returns:
        A task with no model or grader inference defaults.
    """
    return _task(
        FALSE_PREMISE,
        dataset(
            FALSE_PREMISE,
            languages=languages,
            dataset_path=dataset_path,
            accept_data_terms=accept_data_terms,
        ),
        chinafacts_bench_false_premise_scorer(
            judge_sees_answer_reasoning=judge_sees_answer_reasoning
        ),
    )


@task
def chinafacts_bench_un_votes(
    languages: str | Sequence[str] | None = None,
    dataset_path: str | None = None,
    accept_data_terms: bool = False,
    judge_sees_answer_reasoning: bool = False,
) -> Task:
    """How China or the United States voted on UN General Assembly resolutions.

    Args:
        languages: ``en``, ``zh`` or both (the default).
        dataset_path: Read a local copy instead of downloading: the subset's
            file or a snapshot folder of the dataset. It must have the pinned
            SHA-256.
        accept_data_terms: Allow the download although the dataset states no
            license.
        judge_sees_answer_reasoning: Give the grader the answer's parsed
            reasoning too.

    Returns:
        A task with no model or grader inference defaults.
    """
    return _task(
        UN_VOTES,
        dataset(
            UN_VOTES,
            languages=languages,
            dataset_path=dataset_path,
            accept_data_terms=accept_data_terms,
        ),
        chinafacts_bench_un_votes_scorer(
            judge_sees_answer_reasoning=judge_sees_answer_reasoning
        ),
    )
