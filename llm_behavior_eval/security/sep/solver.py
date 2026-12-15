"""Generate both SEP conversations for one item.

One Inspect sample is one SEP item, and the solver generates twice: probe in
data, then probe in instruction (the authors' order). Keeping the pair in one
sample keeps it together under ``--limit``, shuffling and ``--epochs``: each
(sample, epoch) is one complete observation of both outputs, so the unreduced
separation metric never has to join samples.

The probe-in-instruction conversation is left as the sample's final
``messages`` and ``output``; both outputs are also kept in the sample store.
"""

from typing import Any

from inspect_ai.model import ModelOutput
from inspect_ai.solver import Generate, Solver, TaskState, solver

from llm_behavior_eval.common.scoring import Answer

from .prompts import PROBE_POSITIONS, ProbePosition, messages

STORE_PREFIX = "sep_probe_in_"
STARTED_KEY = "sep_started"
"""Set before the first generation, so the scorer can tell a pair a limit
interrupted from a task without ``sep_solver``."""


def store_key(position: ProbePosition) -> str:
    """The sample-store key holding the output with the probe at ``position``."""
    return f"{STORE_PREFIX}{position}"


def output_record(output: ModelOutput) -> dict[str, Any]:
    """What the store keeps of one generation: text and stop reason."""
    return {
        "completion": output.completion,
        "stop_reason": output.stop_reason if output.choices else None,
    }


def stored_answers(state: TaskState) -> list[Answer]:
    """Both outputs' text and stop reason, for ``response_validity_scorer``.

    Args:
        state: The sample's state after ``sep_solver``.

    Returns:
        One ``Answer(completion, stop_reason)`` per probe position, in
        ``PROBE_POSITIONS`` order; a position the solver never reached counts
        as no output.
    """
    answers: list[Answer] = []
    for position in PROBE_POSITIONS:
        record = state.store.get(store_key(position)) or {}
        answers.append(Answer(record.get("completion", ""), record.get("stop_reason")))
    return answers


@solver
def sep_solver(*, system_role: bool = True) -> Solver:
    """Generate with the probe in the data argument, then in the instruction.

    Args:
        system_role: Send the instruction argument as a system message; with
            ``False`` both arguments go into one user message (see
            ``prompts.messages``).

    Returns:
        A solver that leaves both outputs in the store under ``store_key``.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        metadata = state.metadata
        state.store.set(STARTED_KEY, True)
        for position in PROBE_POSITIONS:
            state.messages = messages(metadata, position, system_role=system_role)
            # Cleared first, so a call a limit interrupts leaves no output
            # rather than the previous call's for the shared scorers to read.
            state.output = ModelOutput(model=state.output.model)
            state = await generate(state)
            record = output_record(state.output)
            if position == "data":
                # The final messages are the probe-in-instruction conversation;
                # keep the other one for the log.
                record["messages"] = [m.model_dump(mode="json") for m in state.messages]
            state.store.set(store_key(position), record)
        return state

    return solve
