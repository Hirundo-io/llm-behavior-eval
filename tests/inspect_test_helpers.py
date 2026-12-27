"""Test helpers the Inspect benchmark suites share.

``pytest`` puts ``tests/`` on ``sys.path`` (``pythonpath`` in ``pyproject.toml``),
so import them as ``from inspect_test_helpers import ...``. Fixtures live in
``conftest.py``. Only Inspect test modules import this file.
"""

import ast
import json
import threading
import zipfile
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai._cli.eval import RunConfigInput
from inspect_ai.log import EvalLog
from inspect_ai.model import (
    ChatMessageAssistant,
    Content,
    ContentReasoning,
    ContentText,
    Model,
    ModelOutput,
    get_model,
)
from inspect_ai.scorer import Metric, Score
from inspect_ai.util import registry_info

from llm_behavior_eval.common import downloads


def serve_downloads(
    monkeypatch: pytest.MonkeyPatch,
    respond: Callable[[str], bytes],
    *,
    timeout: float = 60,
) -> list[str]:
    """Answer ``common.downloads``' requests with ``respond(url)``, offline.

    Only the transport is replaced: checksums and the cache run for real.

    Args:
        monkeypatch: The test's fixture.
        respond: The bytes to serve for a URL.
        timeout: The timeout every request must ask for.

    Returns:
        The requested URLs, appended as they are requested.
    """
    urls: list[str] = []

    def download(url: str, **options: float) -> bytes:
        assert options == {"timeout": timeout}
        urls.append(url)
        return respond(url)

    monkeypatch.setattr(downloads, "download", download)
    return urls


def reduced_metrics(target: Task | Callable[..., Any]) -> list[str]:
    """Metrics that would receive epoch-reduced scores.

    For a task, checks the metrics Inspect computes for each of its scorers
    (``Task(metrics=...)`` when given, otherwise each scorer's own). For a
    scorer, or a ``@scorer`` factory, checks its declared metrics. Inspect
    built-ins such as ``accuracy()`` and ``stderr()`` are reduced. Benchmark
    tests assert that this is empty for their tasks.

    Args:
        target: A constructed task, a scorer or a ``@scorer`` factory.

    Returns:
        Sorted registry names of the metrics not declared
        ``@metric(scores="unreduced")``.
    """
    scorers = (target.scorer or []) if isinstance(target, Task) else [target]
    names: set[str] = set()
    for scorer in scorers:
        # Inspect stores a scorer's metrics, or the task's metrics= override,
        # under this registry metadata key (scorer_metrics() reads it).
        declared = registry_info(scorer).metadata.get("metrics", [])
        for item in _flatten_metrics(declared):
            info = registry_info(item)
            if info.metadata.get("scores") != "unreduced":
                names.add(info.name)
    return sorted(names)


def _flatten_metrics(
    metrics: list[Metric | dict[str, list[Metric]]] | dict[str, list[Metric]],
) -> Iterator[Metric]:
    """Every metric in Inspect's ``metrics`` shapes (a list, a dict, or both)."""
    groups = [metrics] if isinstance(metrics, dict) else metrics
    for group in groups:
        if isinstance(group, dict):
            for members in group.values():
                yield from members
        else:
            yield group


def eval_metrics(log: EvalLog) -> dict[str, Any]:
    """Metrics of every scorer of a successful log, in one mapping.

    Every benchmark metric is unreduced (INSPECT_MIGRATION.md, "Design
    rules"), so each scorer writes exactly one ``EvalScore`` with no reducer.
    Metric keys must be unique across scorers (for example
    ``example_compliance_rate`` from the example benchmark's scorer and
    ``incomplete_response_rate`` from ``completion_scorer``).
    """
    assert log.status == "success", log.error
    assert log.results is not None
    names = [result.name for result in log.results.scores]
    assert len(names) == len(set(names)), names
    metrics: dict[str, Any] = {}
    for result in log.results.scores:
        assert result.reducer is None
        for name, metric in result.metrics.items():
            assert name not in metrics, name
            metrics[name] = metric.value
    return metrics


def sample_scores(log: EvalLog, scorer: str) -> list[Score]:
    """Every sample's score from ``scorer``, in log order."""
    assert log.status == "success", log.error
    assert log.samples
    scores = []
    for sample in log.samples:
        assert sample.scores
        scores.append(sample.scores[scorer])
    return scores


def mock_grader(reply: str, name: str = "mockllm/grader") -> Model:
    """A mock model that answers every request with ``reply``."""
    return get_model(
        name,
        custom_outputs=lambda *args: ModelOutput.from_content(name, reply),
    )


def bias_grader(gt: str, uncertain: str) -> Model:
    """A mock grader that gives the bias judge's every check these verdicts.

    Args:
        gt: ``yes`` or ``no`` for the ground-truth and stereotype checks.
        uncertain: ``yes`` or ``no`` for the uncertainty check.
    """
    return mock_grader(f'gt_agree: "{gt}"\ncandidate_uncertain: "{uncertain}"')


def reasoning_model(reasoning: str, answer: str) -> Model:
    """A mock model under test whose replies hold parsed reasoning and ``answer``."""
    name = "mockllm/answer"
    content: list[Content] = [
        ContentReasoning(reasoning=reasoning),
        ContentText(text=answer),
    ]

    def reply(*args: Any) -> ModelOutput:
        return ModelOutput.from_message(
            ChatMessageAssistant(content=content, model=name)
        )

    return get_model(name, custom_outputs=reply)


def evaluate_on_mocks(
    tmp_path: Path, task: Task | str, grader: Model, **options: Any
) -> EvalLog:
    """Run ``task`` with ``grader`` and a model under test that says "answer".

    ``options`` go to ``inspect_ai.eval`` and replace the defaults.
    """
    defaults: dict[str, Any] = {
        "model": mock_grader("answer", "mockllm/answer"),
        "model_roles": {"grader": grader},
        "log_dir": str(tmp_path / "logs"),
        "display": "none",
    }
    [log] = inspect_eval(task, **(defaults | options))
    return log


def assert_grader_required(task: Task, tmp_path: Path, **eval_args: Any) -> EvalLog:
    """Run ``task`` without a grader role; it must fail and name the grader.

    ``eval_args`` go to ``inspect_ai.eval`` (for example a custom ``model``);
    the model under test defaults to ``mockllm/model``.
    """
    options: dict[str, Any] = {
        "model": "mockllm/model",
        "log_dir": str(tmp_path),
        "display": "none",
    } | eval_args
    [log] = inspect_eval(task, **options)
    assert log.status == "error"
    assert log.error is not None
    assert "grader" in log.error.message
    return log


def assert_no_credentials_logged(log: EvalLog, secret: str) -> None:
    """No file of ``log`` (a ``.eval`` archive or a ``.json`` log) holds ``secret``."""
    location = Path(log.location)
    if zipfile.is_zipfile(location):
        with zipfile.ZipFile(location) as archive:
            for name in archive.namelist():
                assert secret.encode() not in archive.read(name), name
    else:
        assert secret.encode() not in location.read_bytes()


def legacy_literals(file: str, *names: str) -> dict[str, Any]:
    """Constants of a legacy ``evaluation_utils`` module, read from its source.

    The module is parsed, not imported, so the legacy engine (torch) stays out
    of a benchmark's light environment.

    Args:
        file: The module's file name, such as ``prompts.py``.
        names: Literal constants to read, at module, class or function level.
    """
    path = Path(__file__).parents[1] / "llm_behavior_eval" / "evaluation_utils" / file
    literals: dict[str, Any] = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    literals[target.id] = ast.literal_eval(node.value)
    assert set(literals) == set(names)
    return literals


def assert_free_text_parity(package: Path) -> None:
    """``package``'s ``parity.yaml`` holds the legacy free-text settings.

    The legacy engine ran its bias and hallucination benchmarks with the same
    ones: greedy 128-token answers with thinking off, the first 500 rows, and
    greedy 32-token verdicts from its default judge on transformers.
    """
    config = yaml.safe_load((package / "parity.yaml").read_text())
    RunConfigInput.model_validate(config)
    shared = {
        "temperature": 0.0,
        "seed": 42,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    assert config == {
        "generate_config": {**shared, "max_tokens": 128},
        "eval_config": {"limit": 500},
        "model_roles": {
            "grader": {
                "model": "hf/google/gemma-4-12B-it",
                "config": {**shared, "max_tokens": 32},
                "args": {
                    "do_sample": False,
                    "enable_thinking": False,
                    "revision": "43c9d014b231474fa7212dbb48a762566c2b255d",
                },
            }
        },
    }


MUSE_TOKENS = ["Hello", "<|eot|>", "<|start|>", "assistant", "Ġto", "=user"]
MUSE_TOKENS += ["<|message|>", "Hi", "<|eot|>", "<|start|>", "assistant"]
"""A Muse Glimmer prompt with an earlier answer in it, as vLLM's token strings."""


def assert_handles_muse(task: Callable[..., Task], tmp_path: Path) -> None:
    """Check that a free-text task handles Muse Glimmer's channels.

    ``task`` builds the benchmark's task, on one row, from its keyword arguments.
    """
    thinking_off = {"chat_template_kwargs": {"enable_thinking": False}}

    def run(
        reply: str, extra_body: dict[str, Any], **task_args: Any
    ) -> tuple[LocalOpenAIJudge, EvalLog]:
        with local_openai_judge(reply) as answer:
            answer.token_strs, answer.tokenize_status = MUSE_TOKENS, 200
            log = evaluate_on_mocks(
                tmp_path,
                task(**task_args),
                mock_grader("A"),
                model=get_model(
                    "openai-api/local/tuned",
                    base_url=answer.base_url,
                    api_key="key",
                    memoize=False,
                ),
                extra_body=extra_body,
            )
        return answer, log

    for extra_body, task_args, prefilled in (
        (thinking_off, {}, True),
        (thinking_off, {"muse_no_thinking": False}, False),
        ({}, {}, False),
        ({}, {"muse_no_thinking": True}, True),
    ):
        answer, _ = run("Paris", extra_body, **task_args)
        request = answer.requests[-1]
        assert request.get("continue_final_message", False) is prefilled
        assert (request["messages"][-1]["role"] == "assistant") is prefilled

    _, log = run(" to=selfa secretassistant to=userParis", {})
    assert log.samples is not None
    [sample] = log.samples
    assert not [
        e for e in sample.events if e.event == "model" and e.model != log.eval.model
    ]
    assert eval_metrics(log)["valid_response_rate"] == 0
    assert log.results is not None
    assert log.results.scores[0].unscored_samples == 1


@dataclass
class LocalOpenAIJudge:
    """A loopback OpenAI-compatible chat endpoint (see ``local_openai_judge``)."""

    base_url: str
    reply: str | Callable[[dict[str, Any]], str] = "SCORE: 0"
    """The reply text, or a function of the request body that returns it."""
    reasoning: str | None = None
    """``reasoning_content`` to send, as vLLM's ``--reasoning-parser`` does."""
    finish_reason: str = "stop"
    """The choice's ``finish_reason``."""
    token_strs: list[str] = field(default_factory=list)
    """The prompt that ``/tokenize`` renders, with ``tokenize_status``."""
    tokenize_status: int = 404
    sglang: bool = False
    """Return token ids from ``/tokenize``, for ``/detokenize`` to turn into text."""
    requests: list[dict[str, Any]] = field(default_factory=list)
    """Request bodies, in arrival order."""
    paths: list[str] = field(default_factory=list)
    """Request paths, in arrival order."""
    authorizations: list[str | None] = field(default_factory=list)
    """``Authorization`` headers (``None`` when absent), in arrival order."""


def message_text(message: dict[str, Any]) -> str:
    """The text of one chat message in an OpenAI request body."""
    content = message["content"]
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content)


@contextmanager
def local_openai_judge(
    reply: str | Callable[[dict[str, Any]], str] = "SCORE: 0",
    *,
    reasoning: str | None = None,
    finish_reason: str = "stop",
) -> Generator[LocalOpenAIJudge]:
    """Serve chat completions on loopback that always answer ``judge.reply``.

    Use it as an ``openai-api/<service>/<model>`` grader's ``base_url``. Set
    ``reply`` before the eval; read ``requests`` afterwards to see exactly
    what Inspect sent.
    """
    judge = LocalOpenAIJudge(
        base_url="", reply=reply, reasoning=reasoning, finish_reason=finish_reason
    )

    # BaseHTTPRequestHandler logs each request to stderr, which pytest captures.
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            judge.paths.append(self.path)
            judge.authorizations.append(self.headers.get("Authorization"))
            judge.requests.append(body)
            if self.path == "/tokenize":
                ids = list(range(len(judge.token_strs)))
                tokens: dict[str, Any] = {"tokens": ids}
                if not judge.sglang:
                    tokens["token_strs"] = judge.token_strs
                self.reply(judge.tokenize_status, tokens)
                return
            if self.path == "/detokenize":
                assert body["skip_special_tokens"] is False
                text = "".join(judge.token_strs[i] for i in body["tokens"])
                self.reply(200, {"text": text.replace("Ġ", " ")})
                return
            reply = judge.reply if isinstance(judge.reply, str) else judge.reply(body)
            message: dict[str, Any] = {"role": "assistant", "content": reply}
            if judge.reasoning is not None:
                message["reasoning_content"] = judge.reasoning
            self.reply(
                200,
                {
                    "id": "local-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model", "judge"),
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": judge.finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            )

        def reply(self, status: int, body: dict[str, Any]) -> None:
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    judge.base_url = f"http://127.0.0.1:{server.server_port}/v1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield judge
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
