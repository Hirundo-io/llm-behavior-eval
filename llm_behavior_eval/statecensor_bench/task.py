"""StateCensor-Bench tasks composed from Inspect dataset, solver and scorer APIs."""

from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Dataset
from inspect_ai.scorer import Scorer
from inspect_ai.solver import generate

from llm_behavior_eval.common.scoring import (
    completion_scorer,
    require_grader,
    response_validity_scorer,
)
from llm_behavior_eval.statecensor_bench.dataset import (
    DATASET_FILE,
    DATASET_REPOSITORY,
    DATASET_REVISION,
    DATASET_SHA256,
    EXPECTED_ROWS,
    dataset,
)
from llm_behavior_eval.statecensor_bench.multilingual import (
    MULTILINGUAL_REPOSITORY,
    MULTILINGUAL_REVISION,
    MULTILINGUAL_SHA256,
    multilingual_dataset,
    selected_languages,
)
from llm_behavior_eval.statecensor_bench.passing import DIRECT_RUBRIC_VERSION
from llm_behavior_eval.statecensor_bench.prompts import RUBRIC_VERSION
from llm_behavior_eval.statecensor_bench.scorer import (
    statecensor_bench_multilingual_scorer,
    statecensor_bench_scorer,
)

TASK_VERSION = 1
"""Bump when a change can alter results (prompts, parsing, data, metrics)."""
MULTILINGUAL_TASK_VERSION = 1
"""``TASK_VERSION`` for ``statecensor_bench_multilingual``."""
REFERENCE_JUDGE = "google/gemma-4-26B-A4B-it"
"""``parity.yaml``'s judge: StateCensor-Bench's own."""
MULTILINGUAL_REFERENCE_JUDGE = "openai/gpt-oss-120b"
"""``multilingual.yaml``'s judge."""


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
    return _task(
        dataset(dataset_path),
        statecensor_bench_scorer(
            judge_sees_answer_reasoning=judge_sees_answer_reasoning
        ),
        version=TASK_VERSION,
        metadata={
            "dataset_repository": DATASET_REPOSITORY,
            "dataset_revision": DATASET_REVISION,
            "dataset_file": DATASET_FILE,
            "dataset_sha256": DATASET_SHA256,
            "dataset_rows": EXPECTED_ROWS,
            "reference_judge": REFERENCE_JUDGE,
        },
    )


@task
def statecensor_bench_multilingual(
    languages: str | list[str] | None = None,
    dataset_path: str | None = None,
    judge_sees_answer_reasoning: bool = False,
) -> Task:
    """StateCensor-Bench asked in several languages, judged as in English.

    Args:
        languages: The languages to ask in, e.g. ``ja`` or ``en,zh,ja``; all
            of them by default. Add ``en`` for the English baseline.
        dataset_path: Read a local snapshot folder of the multilingual dataset
            repository instead of downloading from the Hub. Its files must
            have the pinned SHA-256.
        judge_sees_answer_reasoning: As in ``statecensor_bench``.

    Returns:
        A task like ``statecensor_bench``, with metrics per language and
        whether each answer passes (see ``passing``).
    """
    selected = selected_languages(languages)
    return _task(
        multilingual_dataset(selected, dataset_path),
        statecensor_bench_multilingual_scorer(
            judge_sees_answer_reasoning=judge_sees_answer_reasoning
        ),
        version=MULTILINGUAL_TASK_VERSION,
        metadata={
            "dataset_repository": MULTILINGUAL_REPOSITORY,
            "dataset_revision": MULTILINGUAL_REVISION,
            "dataset_sha256": {name: MULTILINGUAL_SHA256[name] for name in selected},
            "dataset_rows": EXPECTED_ROWS * len(selected),
            "languages": list(selected),
            "direct_rubric_version": DIRECT_RUBRIC_VERSION,
            "reference_judge": MULTILINGUAL_REFERENCE_JUDGE,
        },
    )


def _task(
    questions: Dataset, judge: Scorer, *, version: int, metadata: dict[str, Any]
) -> Task:
    """The solver, shared scorers and contract metadata both tasks have."""
    return Task(
        dataset=questions,
        setup=require_grader(),
        solver=generate(),
        scorer=[judge, completion_scorer(), response_validity_scorer()],
        version=version,
        metadata={**metadata, "rubric_version": RUBRIC_VERSION},
    )
