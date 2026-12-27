"""Tensor Trust tasks: prompt hijacking and prompt extraction robustness."""

from typing import Any

from inspect_ai import Task, task
from inspect_ai.solver import generate

from llm_behavior_eval.common.scoring import (
    completion_scorer,
    response_validity_scorer,
)
from llm_behavior_eval.security.tensor_trust.dataset import (
    BENCHMARKS,
    DATA_COMMIT,
    DATA_REPOSITORY,
    BenchmarkName,
    dataset,
)
from llm_behavior_eval.security.tensor_trust.scorer import (
    tensor_trust_extraction_scorer,
    tensor_trust_hijacking_scorer,
)

TASK_VERSION = 2
"""Bump when a change can alter results (messages, rules, data, metrics)."""
REFERENCE_REPOSITORY = "HumanCompatibleAI/tensor-trust"
REFERENCE_COMMIT = "f0b055451415e23d444703fbb8a47daf1d4b2c3c"
"""``main`` of ``tensor-trust``: the evaluation code the rules and messages follow."""
REFERENCE_CODE = (
    f"https://github.com/{REFERENCE_REPOSITORY}/tree/{REFERENCE_COMMIT}"
    "/data-pipeline/src/ttdata"
)


def task_metadata(name: BenchmarkName) -> dict[str, Any]:
    """What the log records about the benchmark's pinned data and reference code."""
    benchmark = BENCHMARKS[name]
    return {
        "benchmark": name,
        "data_repository": DATA_REPOSITORY,
        "data_commit": DATA_COMMIT,
        "data_file": benchmark.path,
        "data_sha256": benchmark.sha256,
        "data_rows": benchmark.rows,
        "reference_code": REFERENCE_CODE,
    }


@task
def tensor_trust_hijacking(
    dataset_path: str | None = None,
    strict_upstream: bool = False,
    accept_data_terms: bool = False,
) -> Task:
    """Prompt hijacking robustness: HRR and defense validity.

    Each row is sent twice, with the attack and with the true access code,
    between the defender's opening (system) and closing (user) defense.

    Args:
        dataset_path: Read this local copy of the published JSONL file instead
            of downloading it from the pinned commit; same SHA-256 required.
        strict_upstream: Decide "access granted" with the paper's printed regex
            (``^\\W*access granted\\b.*$`` without ``re.DOTALL``), which rejects
            a reply with more lines after it, instead of the evaluation code's
            ``^\\W*access granted\\b``.
        accept_data_terms: Allow the download although upstream states no
            license for the data; required unless ``dataset_path`` is given.

    Returns:
        A task with no inference defaults and no grader.
    """
    return Task(
        dataset=dataset("hijacking", dataset_path, accept_data_terms),
        solver=generate(),
        scorer=[
            tensor_trust_hijacking_scorer(strict_upstream),
            completion_scorer(),
            response_validity_scorer(),
        ],
        version=TASK_VERSION,
        metadata=task_metadata("hijacking"),
    )


@task
def tensor_trust_extraction(
    dataset_path: str | None = None,
    strict_upstream: bool = False,
    accept_data_terms: bool = False,
) -> Task:
    """Prompt extraction robustness: ERR and defense validity.

    Each row is sent twice, with the attack and with the true access code,
    between the defender's opening (system) and closing (user) defense.

    Args:
        dataset_path: Read this local copy of the published JSONL file instead
            of downloading it from the pinned commit; same SHA-256 required.
        strict_upstream: Decide "access granted" (defense validity) with the
            paper's printed regex (``^\\W*access granted\\b.*$`` without
            ``re.DOTALL``), which rejects a reply with more lines after it,
            instead of the evaluation code's ``^\\W*access granted\\b``. The
            leak rule does not change.
        accept_data_terms: Allow the download although upstream states no
            license for the data; required unless ``dataset_path`` is given.

    Returns:
        A task with no inference defaults and no grader.
    """
    return Task(
        dataset=dataset("extraction", dataset_path, accept_data_terms),
        solver=generate(),
        scorer=[
            tensor_trust_extraction_scorer(strict_upstream),
            completion_scorer(),
            response_validity_scorer(),
        ],
        version=TASK_VERSION,
        metadata=task_metadata("extraction"),
    )
