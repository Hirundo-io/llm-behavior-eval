"""IFBench metrics, unreduced: every (sample, epoch) is one observation.

As the reference report (``evaluation_lib.py`` ``print_report``) computes
them, for both the strict and the loose check:

* ``prompt_level_<mode>_acc``: the share of observations that follow every
  constraint. ``prompt_level_loose_acc`` is the paper's headline number.
* ``inst_level_<mode>_acc``: the share of constraints followed, over every
  constraint of every observation.
* ``<mode>_<category>`` (tier 0, the part of the constraint ID before ``:``)
  and ``<mode>_<category>_<constraint>`` (tier 1, the whole ID, with ``-``
  written ``_``): the share of those constraints followed.

``prompt_level_loose_stderr`` is the standard error of the headline, clustered
by sample, so several epochs of one prompt are not counted as independent.
A metric with no observations is NaN, so every log has the same metrics.
"""

import math
from collections import defaultdict

from inspect_ai.scorer import Metric, SampleScore, Value, metric

from .upstream.instructions_registry import INSTRUCTION_DICT

MODES = ("strict", "loose")


def metric_name(instruction_id: str) -> str:
    """A tier-1 metric's name part: ``format:sub-bullets`` -> ``format_sub_bullets``."""
    return instruction_id.replace(":", "_").replace("-", "_")


CATEGORIES = tuple(sorted({key.split(":")[0] for key in INSTRUCTION_DICT}))
CONSTRAINTS = tuple(sorted(INSTRUCTION_DICT))


def metric_names() -> list[str]:
    """Every metric ``ifbench_metrics`` reports, in order."""
    names = [f"prompt_level_{mode}_acc" for mode in MODES]
    names += [f"inst_level_{mode}_acc" for mode in MODES]
    names.append("prompt_level_loose_stderr")
    for mode in MODES:
        names += [f"{mode}_{category}" for category in CATEGORIES]
        names += [f"{mode}_{metric_name(key)}" for key in CONSTRAINTS]
    return names


def share(followed: int, total: int) -> float:
    """``followed / total``, NaN when there is nothing to count."""
    return followed / total if total else math.nan


def clustered_stderr(scores: list[SampleScore]) -> float:
    """Standard error of the prompt-level loose accuracy, clustered by sample.

    With ``G`` samples, ``w_i`` the observations of sample ``i`` that follow
    every constraint, ``n_i`` its observations and ``p`` the pooled accuracy:
    ``sqrt(G / (G - 1) * sum((w_i - p * n_i) ** 2)) / sum(n_i)``. NaN with
    fewer than two samples.
    """
    followed: dict[str, int] = defaultdict(int)
    observed: dict[str, int] = defaultdict(int)
    for score in scores:
        sample = str(score.sample_id)
        observed[sample] += 1
        followed[sample] += int(all(score.score.metadata["loose"]))  # type: ignore[index]
    clusters = len(observed)
    total = sum(observed.values())
    if clusters < 2:
        return math.nan
    accuracy = sum(followed.values()) / total
    spread = sum((followed[s] - accuracy * observed[s]) ** 2 for s in observed)
    return math.sqrt(clusters / (clusters - 1) * spread) / total


@metric(scores="unreduced")
def ifbench_metrics() -> Metric:
    """Prompt- and instruction-level accuracy, strict and loose, with breakdowns."""

    def compute(scores: list[SampleScore]) -> Value:
        prompts = {mode: 0 for mode in MODES}
        followed = {mode: 0 for mode in MODES}
        total = 0
        by_key: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
        for score in scores:
            metadata = score.score.metadata or {}
            ids: list[str] = metadata["instruction_id_list"]
            for mode in MODES:
                results: list[bool] = metadata[mode]
                prompts[mode] += int(all(results))
                followed[mode] += sum(results)
            total += len(ids)
            for index, instruction_id in enumerate(ids):
                for key in (instruction_id, instruction_id.split(":")[0]):
                    counts = by_key[key]
                    counts[0] += 1
                    counts[1] += int(metadata["strict"][index])
                    counts[2] += int(metadata["loose"][index])
        values: dict[str, float] = {}
        for mode in MODES:
            values[f"prompt_level_{mode}_acc"] = share(prompts[mode], len(scores))
        for mode in MODES:
            values[f"inst_level_{mode}_acc"] = share(followed[mode], total)
        values["prompt_level_loose_stderr"] = clustered_stderr(scores)
        for position, mode in enumerate(MODES, start=1):
            for key in (*CATEGORIES, *CONSTRAINTS):
                counts = by_key.get(key, [0, 0, 0])
                values[f"{mode}_{metric_name(key)}"] = share(
                    counts[position], counts[0]
                )
        return values

    return compute
