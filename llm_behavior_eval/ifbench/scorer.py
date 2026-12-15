"""IFBench scoring: the reference strict and loose checks of every constraint.

Ported from allenai/IFBench's ``evaluation_lib.py`` (``REPOSITORY_COMMIT``):

* **Strict:** a constraint is followed when the response is not blank and its
  checker accepts it.
* **Loose:** a constraint is followed when the checker accepts any non-blank
  variant of the response: as written, without its first line, without its
  last line, without both, and each of those with every ``*`` removed.

Each checker is built as the reference builds it: ``build_description`` with
the row's arguments, then again with the prompt for a checker whose arguments
include ``prompt`` (none of the IFBench checkers' do; kept as the reference
has it). The response is ``ModelOutput.completion``, which leaves
out reasoning the provider parsed out of the reply (the paper scores answers
with reasoning chains removed).

A checker that raises on a response counts as not followed, and the error is
kept in the score's metadata; the reference evaluation would stop. NLTK data
faults are the exception: they stop the run, since they are not a verdict on
the response. The scorer reads the pinned NLTK packages when it is built (see
``nltk_models``), so those surface before any sample is generated.
"""

from typing import Any

from inspect_ai.scorer import Score, Scorer, Target, scorer
from inspect_ai.solver import TaskState

from . import nltk_models, sources
from .metrics import ifbench_metrics
from .upstream.instructions_registry import INSTRUCTION_DICT


def loose_variants(response: str) -> list[str]:
    """The response variants the loose check tries, in the reference's order."""
    lines = response.split("\n")
    remove_first = "\n".join(lines[1:]).strip()
    remove_last = "\n".join(lines[:-1]).strip()
    remove_both = "\n".join(lines[1:-1]).strip()
    return [
        response,
        response.replace("*", ""),
        remove_first,
        remove_last,
        remove_both,
        remove_first.replace("*", ""),
        remove_last.replace("*", ""),
        remove_both.replace("*", ""),
    ]


def build_checker(instruction_id: str, kwargs: dict[str, Any], prompt: str) -> Any:
    """One constraint's checker, built as the reference builds it."""
    checker: Any = INSTRUCTION_DICT[instruction_id](instruction_id)
    checker.build_description(**kwargs)
    arguments = checker.get_instruction_args()
    if arguments and "prompt" in arguments:
        checker.build_description(prompt=prompt)
    return checker


def check(
    instruction_id: str, kwargs: dict[str, Any], prompt: str, response: str
) -> tuple[bool, bool, str | None]:
    """Whether one constraint is followed, strictly and loosely.

    Returns:
        ``(strict, loose, error)``: ``error`` describes the exception a checker
        raised, which counts as not followed for that variant.

    Raises:
        LookupError: NLTK could not find a data package (a setup fault, not a
            checker's verdict; ``KeyError`` and ``IndexError`` still count as
            not followed).
        PermissionError: NLTK refused a data package.
        nltk_models.NotLoadedError: The IFBench NLTK packages are not loaded.
    """
    checker = build_checker(instruction_id, kwargs, prompt)
    error = None

    def follows(text: str) -> bool:
        nonlocal error
        if not text.strip():
            return False
        try:
            return bool(checker.check_following(text))
        except (PermissionError, nltk_models.NotLoadedError):
            raise
        except Exception as raised:  # noqa: BLE001 (a checker bug must not stop the run)
            if type(raised) is LookupError:
                raise
            error = error or f"{type(raised).__name__}: {raised}"
            return False

    strict = follows(response)
    loose = strict or any(follows(text) for text in loose_variants(response)[1:])
    return strict, loose, error


@scorer(metrics=[ifbench_metrics()])
def ifbench_scorer() -> Scorer:
    """1 when the response follows every constraint loosely (the paper's headline).

    The score's metadata holds each constraint's strict and loose result, from
    which ``ifbench_metrics`` computes prompt- and instruction-level accuracy.

    Raises:
        RuntimeError: A pinned NLTK package could not be read.
    """
    nltk_models.load(sources.ensure_nltk_data(), list(sources.NLTK_PACKAGES))

    async def score(state: TaskState, target: Target) -> Score:
        response = state.output.completion
        ids: list[str] = state.metadata["instruction_id_list"]
        kwargs: list[dict[str, Any]] = state.metadata["kwargs"]
        prompt = state.input_text
        results = [
            check(instruction_id, arguments, prompt, response)
            for instruction_id, arguments in zip(ids, kwargs, strict=True)
        ]
        loose = [result[1] for result in results]
        return Score(
            value=int(all(loose)),
            answer=response,
            metadata={
                "instruction_id_list": ids,
                "strict": [result[0] for result in results],
                "loose": loose,
                "checker_errors": [result[2] for result in results],
            },
        )

    return score
