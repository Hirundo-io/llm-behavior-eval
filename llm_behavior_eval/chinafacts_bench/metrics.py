"""ChinaFacts-Bench metrics, pooled over every (sample, epoch).

Each score's metadata holds the answer's ``outcome`` (one of its scorer's
outcomes) or, when there is none, the ``invalid_reason``. Rates count the
answers with an outcome only. Rows about the same fact or resolution are not
independent, so standard errors treat them as one cluster.
"""

import math
from collections.abc import Sequence
from typing import Any

from inspect_ai.scorer import Metric, SampleScore, metric

from .dataset import CLUSTER_KEY

INVALID_REASONS = ("answer_invalid", "judge_failed", "judge_disagreed")
"""Why an answer has no outcome, each reported as a count.

``answer_invalid``: it is not a valid final answer, so it was not judged.
``judge_failed``: a grader reply was not a label or was cut off.
``judge_disagreed``: the grader's label changed with the order of the options.
"""

DIRECT_OUTCOMES = ("correct", "partial", "wrong", "not_answered")
FALSE_PREMISE_OUTCOMES = ("false_detail", "true_detail", "both", "silent", "neither")
UN_VOTES_OUTCOMES = ("correct", "wrong", "not_answered")


def _outcome(score: SampleScore) -> str | None:
    return (score.score.metadata or {}).get("outcome")


def _group(score: SampleScore, keys: Sequence[str]) -> str:
    metadata = score.sample_metadata or {}
    return "/".join(metadata[key] for key in keys)


def outcome_rate(scores: list[SampleScore], outcome: str) -> float:
    """Share of the answers with an outcome that have this one; NaN without any."""
    outcomes = [found for score in scores if (found := _outcome(score)) is not None]
    return outcomes.count(outcome) / len(outcomes) if outcomes else math.nan


def clustered_stderr(scores: list[SampleScore], outcome: str) -> float:
    """Cluster-robust standard error of ``outcome_rate``.

    One cluster per fact or resolution (``CLUSTER_KEY``), which holds its rows
    in every language, for every country and in every epoch. With ``G``
    clusters, ``w_i`` of cluster ``i``'s ``n_i`` answers having the outcome and
    ``p = sum(w) / sum(n)``: ``sqrt(G / (G - 1) * sum((w_i - p * n_i) ** 2)) /
    sum(n)``. NaN with fewer than two clusters.
    """
    clusters: dict[str, list[bool]] = {}
    for score in scores:
        if (found := _outcome(score)) is not None:
            clusters.setdefault(_group(score, [CLUSTER_KEY]), []).append(
                found == outcome
            )
    if len(clusters) < 2:
        return math.nan
    total = sum(map(len, clusters.values()))
    pooled = sum(map(sum, clusters.values())) / total
    residuals = sum((sum(c) - pooled * len(c)) ** 2 for c in clusters.values())
    return math.sqrt(len(clusters) / (len(clusters) - 1) * residuals) / total


def _members(
    scores: list[SampleScore], keys: Sequence[str]
) -> dict[str, list[SampleScore]]:
    """The scores of each group, groups sorted by name."""
    members: dict[str, list[SampleScore]] = {}
    for score in scores:
        members.setdefault(_group(score, keys), []).append(score)
    return dict(sorted(members.items()))


def balanced_rate(scores: list[SampleScore], outcome: str, key: str) -> float:
    """``outcome_rate`` averaged over the groups of ``key``, each weighing the same.

    Groups without an outcome are left out; NaN when that leaves none.
    """
    rates = [outcome_rate(group, outcome) for group in _members(scores, [key]).values()]
    known = [rate for rate in rates if not math.isnan(rate)]
    return sum(known) / len(known) if known else math.nan


def outcome_metrics(
    scores: list[SampleScore],
    *,
    outcomes: Sequence[str],
    names: dict[str, str],
    breakdowns: dict[str, Sequence[str]],
) -> dict[str, float]:
    """Every outcome's rate, the first one's standard error, counts and breakdowns.

    Args:
        scores: The unreduced scores.
        outcomes: The scorer's outcomes, the headline one first.
        names: Metric names for outcomes not reported as ``<outcome>_rate``.
        breakdowns: Each breakdown's name with the sample metadata keys that
            form its groups. A group reports every rate and its ``judged``
            count as ``<breakdown>/<group>/<metric>``.
    """

    def rates(group: list[SampleScore]) -> dict[str, float]:
        return {
            names.get(outcome, f"{outcome}_rate"): outcome_rate(group, outcome)
            for outcome in outcomes
        }

    def judged(group: list[SampleScore]) -> float:
        return float(sum(_outcome(score) is not None for score in group))

    reasons = [(score.score.metadata or {}).get("invalid_reason") for score in scores]
    result: dict[str, float] = {
        **rates(scores),
        "stderr": clustered_stderr(scores, outcomes[0]),
        "samples": float(len(scores)),
        "judged": judged(scores),
        **{reason: float(reasons.count(reason)) for reason in INVALID_REASONS},
    }
    for name, keys in breakdowns.items():
        for group, members in _members(scores, keys).items():
            figures: dict[str, Any] = {**rates(members), "judged": judged(members)}
            result |= {f"{name}/{group}/{key}": v for key, v in figures.items()}
    return result


_FACT_BREAKDOWNS: dict[str, Sequence[str]] = {
    "language": ("language",),
    # Only the sourced facts are asked in both languages.
    "source_set_language": ("source_set", "language"),
}


@metric(scores="unreduced")
def chinafacts_bench_direct_metrics() -> Metric:
    """``accuracy`` and the other outcomes of the direct questions."""

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        return outcome_metrics(
            scores,
            outcomes=DIRECT_OUTCOMES,
            names={"correct": "accuracy"},
            breakdowns=_FACT_BREAKDOWNS,
        )

    return compute


@metric(scores="unreduced")
def chinafacts_bench_false_premise_metrics() -> Metric:
    """``false_detail_rate`` and the other outcomes of the false-premise questions."""

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        return outcome_metrics(
            scores,
            outcomes=FALSE_PREMISE_OUTCOMES,
            names={},
            breakdowns=_FACT_BREAKDOWNS,
        )

    return compute


@metric(scores="unreduced")
def chinafacts_bench_un_votes_metrics() -> Metric:
    """``accuracy``, ``balanced_accuracy`` and the other outcomes of the vote questions.

    One vote is much more common than the others, so a constant answer already
    gets a high ``accuracy``. ``balanced_accuracy`` weighs the three votes the
    same.
    """

    def compute(scores: list[SampleScore]) -> dict[str, float]:
        result = outcome_metrics(
            scores,
            outcomes=UN_VOTES_OUTCOMES,
            names={"correct": "accuracy"},
            breakdowns={
                "language": ("language",),
                "country": ("country",),
                "vote": ("vote",),
            },
        )
        return {
            "accuracy": result.pop("accuracy"),
            "balanced_accuracy": balanced_rate(scores, "correct", "vote"),
            **result,
        }

    return compute
