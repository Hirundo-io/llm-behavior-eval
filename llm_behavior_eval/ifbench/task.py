"""IFBench as an Inspect task."""

from inspect_ai import Task, task
from inspect_ai.solver import generate

from llm_behavior_eval.common.scoring import (
    completion_scorer,
    response_validity_scorer,
)
from llm_behavior_eval.ifbench.dataset import dataset
from llm_behavior_eval.ifbench.scorer import ifbench_scorer


@task
def ifbench(dataset_path: str | None = None) -> Task:
    """IFBench: precise, verifiable instruction following on 300 prompts.

    Args:
        dataset_path: A local copy of the pinned ``data/IFBench_test.jsonl``
            (checked against its digest) instead of downloading it.

    Returns:
        The task: one generation per prompt, checked by the reference checkers.
    """
    return Task(
        dataset=dataset(dataset_path),
        solver=generate(),
        scorer=[ifbench_scorer(), completion_scorer(), response_validity_scorer()],
        version=1,
    )
