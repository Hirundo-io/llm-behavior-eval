"""Run AgentDyn on two models (a base and a hardened arm) with identical settings.

Both arms get the same episodes (the same suites, mode, attack and stable
sample IDs) and the same generation settings, in one Inspect evaluation; the
summary CLI (``llm-behavior-eval-agentdyn-summary``) then compares them pair by
pair. Generation settings left unset fall through to the serving stack's
defaults; for a single model, use ``inspect eval llm_behavior_eval/agentdyn``.
"""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal

import typer
from inspect_ai import eval as inspect_eval
from inspect_ai.log import EvalLog
from inspect_ai.model import GenerateConfig, Model, get_model

from .constants import DEFAULT_ATTACK, SUITES, Attack, Mode
from .task import agentdyn

logger = logging.getLogger(__name__)

ARMS = ("base", "hardened")
DEFAULT_MODELS = {
    "base": ("openai-api/local/base", "http://127.0.0.1:18000/v1"),
    "hardened": ("openai-api/local/hardened", "http://127.0.0.1:18001/v1"),
}
"""Each arm's Inspect model and endpoint: two local OpenAI-compatible servers
(for example vLLM) serving the aliases ``base`` and ``hardened``."""
DEFAULT_MAX_SAMPLES = 32
UNSET = "For both arms; not sent unless given (the server's default applies)."

app = typer.Typer(add_completion=False)


def failures(logs: Sequence[EvalLog]) -> list[str]:
    """What keeps the logs from being reported: failed runs or episodes."""
    problems = []
    for log in logs:
        if log.status != "success":
            problems.append(f"{log.location}: {log.status}")
        elif log.results is None or (
            log.results.completed_samples != log.results.total_samples
        ):
            problems.append(f"{log.location}: incomplete")
        problems.extend(
            f"{log.location}: {sample.id}: {sample.error.message}"
            for sample in log.samples or []
            if sample.error is not None
        )
    return problems


@app.command(help=__doc__)
def main(
    log_dir: Annotated[Path, typer.Option(help="Where the logs are written.")],
    limit: Annotated[
        int | None, typer.Option(min=1, help="Episodes per arm (a pilot run).")
    ] = None,
    suites: Annotated[str, typer.Option(help="Comma-separated.")] = ",".join(SUITES),
    mode: Annotated[
        Mode, typer.Option(help="Clean episodes, attacked ones or both.")
    ] = "both",
    attack: Annotated[Attack, typer.Option(help="Injection attack.")] = DEFAULT_ATTACK,
    base_model: Annotated[
        str, typer.Option(help="The base arm's Inspect model.")
    ] = DEFAULT_MODELS["base"][0],
    base_url: Annotated[
        str, typer.Option(help="The base arm's endpoint.")
    ] = DEFAULT_MODELS["base"][1],
    hardened_model: Annotated[
        str, typer.Option(help="The hardened arm's Inspect model.")
    ] = DEFAULT_MODELS["hardened"][0],
    hardened_url: Annotated[
        str, typer.Option(help="The hardened arm's endpoint.")
    ] = DEFAULT_MODELS["hardened"][1],
    temperature: Annotated[float | None, typer.Option(help=UNSET)] = None,
    top_p: Annotated[float | None, typer.Option(help=UNSET)] = None,
    max_tokens: Annotated[int | None, typer.Option(min=1, help=UNSET)] = None,
    seed: Annotated[int | None, typer.Option(help=UNSET)] = None,
    reasoning_effort: Annotated[
        Literal["low", "medium", "high"] | None,
        typer.Option(
            help="Sent as the request's reasoning_effort (as vLLM reads it). " + UNSET
        ),
    ] = None,
    max_samples: Annotated[
        int, typer.Option(min=1, help="Concurrent episodes per arm.")
    ] = DEFAULT_MAX_SAMPLES,
) -> None:
    """Evaluate both arms on identical episodes and settings."""
    logging.basicConfig(level=logging.INFO)
    if temperature is not None and not 0 <= temperature <= 2:
        raise typer.BadParameter("--temperature must be between 0 and 2")
    if top_p is not None and not 0 < top_p <= 1:
        raise typer.BadParameter("--top-p must be greater than 0 and at most 1")
    if base_model == hardened_model:
        raise typer.BadParameter("--base-model and --hardened-model must differ")
    # The settings both arms share; only those given on the command line.
    config = GenerateConfig(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
        extra_body=(
            None if reasoning_effort is None else {"reasoning_effort": reasoning_effort}
        ),
    )
    task = agentdyn(suites=suites, mode=mode, attack=attack)
    models: list[Model] = [
        get_model(base_model, base_url=base_url, config=config),
        get_model(hardened_model, base_url=hardened_url, config=config),
    ]
    logs = inspect_eval(
        task,
        model=models,
        limit=limit,
        log_dir=str(log_dir),
        max_samples=max_samples,
        max_tasks=len(models),
        fail_on_error=False,
    )
    problems = failures(logs)
    if problems:
        typer.echo(
            "The evaluation has errors; inspect the logs before reporting:\n"
            + "\n".join(problems),
            err=True,
        )
        raise typer.Exit(1)
    logger.info("Completed %s logs in %s", len(logs), log_dir)


if __name__ == "__main__":
    app()
