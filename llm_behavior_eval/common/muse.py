"""Muse Glimmer: answering without thinking, and spotting leaked channels.

Muse writes a turn as messages to recipients: its reasoning goes ``to=self`` and
its answer ``to=user``. Its chat templates have no ``enable_thinking``, and vLLM
and SGLang drop the special tokens around each message unless they run a Muse
reasoning parser, which leaves the reasoning and the recipients' names in the
answer text.
"""

import re
from dataclasses import dataclass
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

ANSWER_HEADER = " to=user<|message|>"
"""What follows ``<|start|>assistant`` in a message to the user."""

PAST_ANSWER = f"<|start|>assistant{ANSWER_HEADER}"
"""How Muse's templates start an earlier answer. gpt-oss, whose prompts also end at
``<|start|>assistant``, starts one differently."""


@dataclass(frozen=True)
class Prefill:
    """How a server is asked to start Muse's reply in its user channel."""

    content: str
    """The assistant message to continue."""
    extra_body: dict[str, Any]


VLLM_PREFILL = Prefill(
    # Muse's templates write the header of the message that is continued.
    content="",
    extra_body={"add_generation_prompt": False, "continue_final_message": True},
)

SGLANG_PREFILL = Prefill(
    # SGLang adds the message's text to the prompt without the template, and
    # ignores an empty one.
    content=ANSWER_HEADER,
    extra_body={
        "continue_final_message": True,
        # Its Muse parser joins every message to the user, which would hide a
        # leak. The reply is already in the user channel, so none is needed.
        "separate_reasoning": False,
    },
)

LOW_REASONING = {"reasoning_strength": "low", "reasoning_effort": "low"}
"""The chat-template argument of Muse Glimmer 1.0, then that of 1.5."""

PROBED_PROVIDERS = frozenset({"vllm", "sglang", "openai-api"})

PROBE_NOT_ANSWERED = frozenset({401, 403, 408, 429})
"""The 4xx statuses of a failed request: credentials, timeout, too many requests."""

MUSE_UNKNOWN = (
    "Cannot tell whether %s is Muse Glimmer: only a vLLM or SGLang server behind "
    "vllm/, sglang/ or openai-api/ can be asked. If it is, enable_thinking: false "
    "does not stop it from thinking; set -T muse_no_thinking=true if the server "
    "supports vLLM's continue_final_message. For any other model, "
    "-T muse_no_thinking=false hides this warning."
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


async def _ask(model: Model, path: str, body: dict[str, Any]) -> Any:
    """Send a request to the model's server, outside its OpenAI API.

    Returns:
        The reply, or None when the server cannot answer that request.

    Raises:
        RuntimeError: The server failed to answer.
    """
    api: Any = model.api
    root = str(api.base_url).rstrip("/").removesuffix("/v1")
    try:
        response = await api.http_client.post(
            f"{root}/{path}",
            json={"model": api.service_model_name(), **body},
            headers={"Authorization": f"Bearer {api.api_key}"},
            timeout=30.0,
        )
    except Exception as error:
        raise RuntimeError(PROBE_FAILED) from error
    status = response.status_code
    if status in PROBE_NOT_ANSWERED or (status >= 500 and status != 501):
        raise RuntimeError(f"{PROBE_FAILED} (HTTP {status})")
    if status != 200:
        return None
    try:
        return response.json()
    except ValueError:
        return None


async def _find_prefill(model: Model) -> Prefill | None:
    """Ask a vLLM or SGLang server whether it serves Muse, and so how to prefill.

    The check is on how the server renders an earlier answer, so a renamed or
    fine-tuned model is recognized.

    Returns:
        How to start Muse's reply, or None for any other model.

    Raises:
        LookupError: There is no such server to ask.
        RuntimeError: The server failed to answer.
    """
    provider = ModelName(model).api
    if provider not in PROBED_PROVIDERS:
        raise LookupError(provider)
    if provider == "vllm":
        # Inspect starts its own server on first use, and has no URL until then.
        api: Any = model.api
        await api.tokenize("Muse")
    question = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Bye"},
        ],
        "return_token_strs": True,
    }
    match await _ask(model, "tokenize", question):
        case {"token_strs": [*tokens]}:
            prefill = VLLM_PREFILL
            # Byte-level BPE tokenizers write a space as "Ġ".
            prompt = "".join(map(str, tokens)).replace("Ġ", " ")
        case {"tokens": [*tokens]}:
            # SGLang returns token ids only.
            prefill = SGLANG_PREFILL
            body = {"tokens": tokens, "skip_special_tokens": False}
            match await _ask(model, "detokenize", body):
                case {"text": str(prompt)}:
                    pass
                case _:
                    raise LookupError(provider)
        case _:
            raise LookupError(provider)
    return prefill if PAST_ANSWER in prompt else None


@solver
def generate_answer(muse_no_thinking: bool | None = None) -> Solver:
    """Generate the answer, honoring "thinking off" on Muse Glimmer.

    Without thinking, Muse's reply is started in its user channel, by continuing
    an assistant message (see ``Prefill``), and the lowest reasoning strength is
    asked for. The reply then holds only the answer, with or without a server
    reasoning parser. Every other model, and Muse with thinking on, gets a plain
    ``generate()``.

    Args:
        muse_no_thinking: True does this whatever the model is, False never does.
            By default it is done when the run sets the chat-template argument
            ``enable_thinking: false`` and a vLLM or SGLang server (``vllm/``,
            ``sglang/`` or ``openai-api/``) renders Muse's prompt. A warning says
            when there is no such server to ask. True asks no server, so it
            prefills as SGLang needs on ``sglang/`` and as vLLM does elsewhere.

    Returns:
        The solver.
    """
    # A task object can be evaluated on several models.
    detected: dict[tuple[str, str], Prefill | None] = {}
    # Samples run concurrently: the first asks the server and the others wait.
    detecting = anyio.Lock()

    async def detect(model: Model) -> Prefill | None:
        key = (str(model.api.base_url), str(model))
        async with detecting:
            if key not in detected:
                try:
                    detected[key] = await _find_prefill(model)
                except LookupError:
                    logger.warning(MUSE_UNKNOWN, model)
                    detected[key] = None
            return detected[key]

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        extra_body = _extra_body(model)
        template_args = extra_body.get("chat_template_kwargs") or {}
        prefill = None
        if muse_no_thinking:
            on_sglang = ModelName(model).api == "sglang"
            prefill = SGLANG_PREFILL if on_sglang else VLLM_PREFILL
        elif muse_no_thinking is None and template_args.get("enable_thinking") is False:
            prefill = await detect(model)
        if prefill is None:
            return await generate(state)

        opening = ChatMessageAssistant(content=prefill.content)
        state.messages.append(opening)
        state = await generate(
            state,
            extra_body={
                **extra_body,
                **prefill.extra_body,
                "chat_template_kwargs": {**LOW_REASONING, **template_args},
            },
        )
        state.messages = [m for m in state.messages if m is not opening]
        return state

    return solve
