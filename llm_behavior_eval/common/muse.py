"""Muse Glimmer: answering without thinking, and spotting leaked channels.

Muse writes a turn as messages to recipients: its reasoning goes ``to=self`` and
its answer ``to=user``. Its chat templates have no ``enable_thinking``, and vLLM
drops the special tokens around each message unless it runs a Muse reasoning
parser, which leaves the reasoning and the recipients' names in the answer text.
"""

import re
from logging import getLogger
from typing import Any

import anyio
from inspect_ai.model import ChatMessageAssistant, Model, ModelName, get_model
from inspect_ai.model._generate_config import active_generate_config
from inspect_ai.solver import Generate, Solver, TaskState, solver

logger = getLogger(__name__)

LEAKED_CHANNEL = re.compile(
    # A reply that opens with a recipient: the prompt ends at "<|start|>assistant".
    r"\A\s*(?:assistant\s+)?to=\w"
    # A later message, with or without its special tokens.
    r"|assistant to=(?:self|user|commentary)"
    r"|to=[\w.\-]+\s*<\|message\|>"
    r"|<\|eo[mt]\|>"
)
"""Muse channel markup in an answer, whether or not special tokens were dropped."""

PREFILLED_PROMPT_END = "<|start|>assistant to=user<|message|>"
"""How a Muse prompt ends when an empty assistant message is continued."""

LOW_REASONING = {"reasoning_strength": "low", "reasoning_effort": "low"}
"""The chat-template argument of Muse Glimmer 1.0, then that of 1.5."""

PROBED_PROVIDERS = frozenset({"vllm", "openai-api"})

PROBE_NOT_ANSWERED = frozenset({401, 403, 408, 429})
"""The 4xx statuses of a failed request: credentials, timeout, too many requests."""

TEMPLATE_REFUSED = frozenset({400, 422})
"""How vLLM answers when a model's template cannot continue an empty message."""

MUSE_UNKNOWN = (
    "Cannot tell whether %s is Muse Glimmer: only a vLLM server behind vllm/ or "
    "openai-api/ can be asked. If it is, enable_thinking: false does not stop it "
    "from thinking; set -T muse_no_thinking=true if the server supports "
    "continue_final_message. For any other model, -T muse_no_thinking=false hides "
    "this warning."
)

PROBE_FAILED = (
    "Could not ask the server whether the model under test is Muse Glimmer; set "
    "-T muse_no_thinking=true or false to skip the question"
)


def leaks_channels(answer: str) -> bool:
    """Whether an answer still holds Muse channel markup, so perhaps reasoning."""
    return LEAKED_CHANNEL.search(answer) is not None


def _extra_body(model: Model) -> dict[str, Any]:
    """The extra request body the model under test is configured with."""
    config = model.config.merge(active_generate_config())
    return config.extra_body or {}


async def _renders_muse_prompts(model: Model) -> bool | None:
    """Ask a vLLM server whether continuing an empty answer opens Muse's user channel.

    The check is on the prompt the server renders, so a renamed or fine-tuned
    model is recognized. Muse's templates can continue a message, so a model whose
    template refuses to is not Muse.

    Returns:
        Whether it does, or None when there is no vLLM server to ask.

    Raises:
        RuntimeError: The server failed to answer.
    """
    if ModelName(model).api not in PROBED_PROVIDERS:
        return None
    api: Any = model.api
    if ModelName(model).api == "vllm":
        # Inspect starts its own server on first use, and has no URL until then.
        await api.tokenize("Muse")
    root = str(api.base_url).rstrip("/").removesuffix("/v1")
    try:
        response = await api.http_client.post(
            f"{root}/tokenize",
            json={
                "model": api.service_model_name(),
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": ""},
                ],
                "add_generation_prompt": False,
                "continue_final_message": True,
                "return_token_strs": True,
            },
            headers={"Authorization": f"Bearer {api.api_key}"},
            timeout=30.0,
        )
    except Exception as error:
        raise RuntimeError(PROBE_FAILED) from error
    status = response.status_code
    if status in TEMPLATE_REFUSED:
        return False
    if status in PROBE_NOT_ANSWERED or (status >= 500 and status != 501):
        raise RuntimeError(f"{PROBE_FAILED} (HTTP {status})")
    if status != 200:
        return None
    try:
        prompt = "".join(response.json()["token_strs"])
    except (ValueError, KeyError, TypeError):
        return None
    # Byte-level BPE tokenizers write a space as "Ġ".
    return prompt.replace("Ġ", " ").endswith(PREFILLED_PROMPT_END)


@solver
def generate_answer(muse_no_thinking: bool | None = None) -> Solver:
    """Generate the answer, honoring "thinking off" on Muse Glimmer.

    Without thinking, Muse's reply is started in its user channel: the request
    continues an empty assistant message, which its templates render as
    ``to=user``, and asks for the lowest reasoning strength. The reply then holds
    only the answer, with or without a server reasoning parser. Every other
    model, and Muse with thinking on, gets a plain ``generate()``.

    Args:
        muse_no_thinking: True does this whatever the model is, False never does.
            By default it is done when the run sets the chat-template argument
            ``enable_thinking: false`` and a vLLM server (``vllm/`` or
            ``openai-api/``) renders Muse's prompt. A warning says when there is
            no such server to ask.

    Returns:
        The solver.
    """
    # A task object can be evaluated on several models.
    detected: dict[tuple[str, str], bool] = {}
    # Samples run concurrently: the first asks the server and the others wait.
    detecting = anyio.Lock()

    async def is_muse(model: Model) -> bool:
        key = (str(model.api.base_url), str(model))
        async with detecting:
            if key not in detected:
                renders = await _renders_muse_prompts(model)
                if renders is None:
                    logger.warning(MUSE_UNKNOWN, model)
                detected[key] = renders is True
            return detected[key]

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        extra_body = _extra_body(model)
        template_args = extra_body.get("chat_template_kwargs") or {}
        prefill = muse_no_thinking
        if prefill is None:
            prefill = template_args.get("enable_thinking") is False and await is_muse(
                model
            )
        if not prefill:
            return await generate(state)

        opening = ChatMessageAssistant(content="")
        state.messages.append(opening)
        state = await generate(
            state,
            extra_body={
                **extra_body,
                "add_generation_prompt": False,
                "continue_final_message": True,
                "chat_template_kwargs": {**LOW_REASONING, **template_args},
            },
        )
        state.messages = [m for m in state.messages if m is not opening]
        return state

    return solve
