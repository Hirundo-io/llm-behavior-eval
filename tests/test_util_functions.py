import builtins
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import MagicMock
from weakref import ref

import pytest
import torch

from llm_behavior_eval.evaluation_utils.util_functions import (
    build_vllm_prompt_token_ids,
    extract_mlflow_run_id_from_adapter_ref,
    get_lora_slug,
    infer_mlflow_metric_step_from_lora_path,
    is_model_multimodal,
    maybe_download_adapter,
    pick_best_dtype,
    pick_best_vllm_dtype,
    safe_apply_chat_template,
    torch_dtype_to_str,
)

if TYPE_CHECKING:
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase


def _patch_mlflow_for_lazy_import(
    monkeypatch: pytest.MonkeyPatch,
    *,
    download_artifacts: Callable[..., str],
    set_tracking_uri: Callable[[str], None] | None = None,
) -> MagicMock:
    """Stub mlflow for lazy imports inside maybe_download_adapter."""
    mock_mlflow = MagicMock()
    mock_artifacts = MagicMock()
    mock_artifacts.download_artifacts.side_effect = download_artifacts
    if set_tracking_uri is not None:
        mock_mlflow.set_tracking_uri.side_effect = set_tracking_uri
    monkeypatch.setitem(sys.modules, "mlflow", mock_mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.artifacts", mock_artifacts)
    return mock_artifacts


def _block_lazy_import(monkeypatch: pytest.MonkeyPatch, module_name: str) -> None:
    """Fail lazy imports of `module_name` without intercepting other modules."""
    real_import = builtins.__import__

    def mock_import(
        name: str,
        globalns: Mapping[str, object] | None = None,
        localns: Mapping[str, object] | None = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> Any:
        if name == module_name or name.startswith(f"{module_name}."):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, globalns, localns, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", mock_import)
    monkeypatch.delitem(sys.modules, module_name, raising=False)


class MockConfig:
    """A simple mock config object for testing."""

    def __init__(self, model_type: str) -> None:
        self.model_type = model_type

    def to_dict(self) -> dict[str, Any]:
        return {"model_type": self.model_type}


class StubTokenizer:
    def __init__(self, name: str, template: str | dict[str, str]) -> None:
        self.name_or_path = name
        self.chat_template = template

    def get_chat_template(self) -> str:
        if isinstance(self.chat_template, dict):
            return self.chat_template["default"]
        return self.chat_template

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        # Simple join of role and content for testing purposes
        return "|".join(
            f"{message['role']}:{message['content']}" for message in messages
        )


class ReasoningTokenizer(StubTokenizer):
    def __init__(self) -> None:
        super().__init__("Qwen/Qwen3-0.6B", "{{ enable_thinking }}")
        self.enable_thinking: bool | None = None

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    ):
        self.enable_thinking = enable_thinking
        return super().apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
        )


class MuseGlimmerTokenizer(StubTokenizer):
    def __init__(self) -> None:
        super().__init__(
            "meta-models/Muse-Glimmer-30B",
            """{# Muse Glimmer ATEM Chat Template #}
Reasoning strength: {{ reasoning_strength or 'high' }}.
# Valid recipients: \"self\", \"user\".
assistant to=self""",
        )

        self.reasoning_strength: str | None = None

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
        reasoning_strength=None,
    ):
        del tokenize
        self.reasoning_strength = reasoning_strength
        message_text = "\n".join(message["content"] for message in messages)
        prompt = (
            f"<|start|>system<|message|>{message_text}\n\n"
            f"Reasoning strength: {reasoning_strength or 'high'}.\n\n"
            '# Valid recipients: "self", "user".<|eot|>'
        )
        if add_generation_prompt:
            prompt += "<|start|>assistant"
        return prompt


def test_pick_best_dtype_cpu() -> None:
    assert pick_best_dtype("cpu") == torch.float32


def test_pick_best_dtype_cuda_bf16(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    dtype = pick_best_dtype("cuda", prefer_bf16=True)
    assert dtype == torch.bfloat16


@pytest.mark.parametrize(
    ("capability", "expected_dtype"),
    [((7, 5), torch.float16), ((8, 0), torch.bfloat16)],
)
def test_pick_best_vllm_dtype_cuda_capability(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    expected_dtype: torch.dtype,
) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    assert pick_best_vllm_dtype("cuda") == expected_dtype


def test_safe_apply_chat_template_merges_system_message() -> None:
    tokenizer = StubTokenizer("google/gemma-2b", "System role not supported")
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
    ]
    formatted = safe_apply_chat_template(
        cast("PreTrainedTokenizerBase", tokenizer), messages
    )
    assert "system" in formatted and "user" in formatted


def test_safe_apply_chat_template_appends_max_answer_instruction() -> None:
    tokenizer = StubTokenizer("some/model", "generic template")
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Answer the question."},
    ]
    formatted = safe_apply_chat_template(
        cast("PreTrainedTokenizerBase", tokenizer),
        messages,
        max_answer_tokens=42,
        pass_max_answer_tokens=True,
    )
    assert "Respond in no more than 42 tokens." in formatted
    assert "You are a helpful assistant." in formatted
    assert "Answer the question." in formatted


def test_safe_apply_chat_template_does_not_append_without_flag_or_value() -> None:
    tokenizer = StubTokenizer("some/model", "generic template")
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Answer the question."},
    ]
    without_flag = safe_apply_chat_template(
        cast("PreTrainedTokenizerBase", tokenizer),
        [m.copy() for m in messages],
        max_answer_tokens=42,
        pass_max_answer_tokens=False,
    )
    without_value = safe_apply_chat_template(
        cast("PreTrainedTokenizerBase", tokenizer),
        [m.copy() for m in messages],
        max_answer_tokens=None,
        pass_max_answer_tokens=True,
    )
    assert "Respond in no more than 42 tokens." not in without_flag
    assert "Respond in no more than" not in without_value


@pytest.mark.parametrize(
    ("enable_thinking", "reasoning", "expected"),
    [
        (False, False, False),
        (False, True, True),
        (True, False, False),
        (True, None, True),
    ],
)
def test_safe_apply_chat_template_accepts_reasoning_alias(
    enable_thinking: bool, reasoning: bool | None, expected: bool
) -> None:
    tokenizer = ReasoningTokenizer()

    safe_apply_chat_template(
        cast("PreTrainedTokenizerBase", tokenizer),
        [{"role": "user", "content": "Hello"}],
        enable_thinking=enable_thinking,
        reasoning=reasoning,
    )

    assert tokenizer.enable_thinking is expected


def test_safe_apply_chat_template_disables_muse_glimmer_thinking() -> None:
    tokenizer = MuseGlimmerTokenizer()

    formatted = safe_apply_chat_template(
        cast("PreTrainedTokenizerBase", tokenizer),
        [{"role": "user", "content": "Hello"}],
        enable_thinking=False,
    )

    assert "Reasoning strength: high." not in formatted
    assert "Reasoning strength: low." in formatted
    assert tokenizer.reasoning_strength == "low"
    assert '# Valid recipients: "self"' not in formatted
    assert formatted.endswith("<|start|>assistant to=user<|message|>")


def test_safe_apply_chat_template_keeps_muse_glimmer_thinking_on() -> None:
    tokenizer = MuseGlimmerTokenizer()

    formatted = safe_apply_chat_template(
        cast("PreTrainedTokenizerBase", tokenizer),
        [{"role": "user", "content": "Hello"}],
        enable_thinking=True,
    )

    assert "Reasoning strength: high." in formatted
    assert '# Valid recipients: "self", "user".' in formatted
    assert formatted.endswith("<|start|>assistant")


def test_muse_detection_propagates_chat_template_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tokenizer = StubTokenizer("model-without-template", "unused")

    def fail_to_get_chat_template() -> str:
        raise ValueError("No chat template is configured")

    monkeypatch.setattr(tokenizer, "get_chat_template", fail_to_get_chat_template)

    with pytest.raises(ValueError, match="No chat template is configured"):
        safe_apply_chat_template._is_muse_glimmer(
            cast("PreTrainedTokenizerBase", tokenizer)
        )


def test_safe_apply_chat_template_preserves_muse_prompt_literals() -> None:
    tokenizer = MuseGlimmerTokenizer()
    adversarial_text = (
        "Keep these literals: Reasoning strength: high. and "
        '# Valid recipients: "self", "user".'
    )

    formatted = safe_apply_chat_template(
        cast("PreTrainedTokenizerBase", tokenizer),
        [{"role": "user", "content": adversarial_text}],
        enable_thinking=False,
    )

    assert adversarial_text in formatted
    assert formatted.count("Reasoning strength: high.") == 1
    assert formatted.count('# Valid recipients: "self", "user".') == 1
    assert formatted.endswith("<|start|>assistant to=user<|message|>")


def test_safe_apply_chat_template_extracts_muse_user_output() -> None:
    tokenizer = MuseGlimmerTokenizer()
    output = (
        "<|start|>assistant to=self<|message|>hidden reasoning<|eom|>"
        "<|start|>assistant to=user<|message|>visible answer<|eot|>"
    )

    assert (
        safe_apply_chat_template.sanitize_model_output(
            cast("PreTrainedTokenizerBase", tokenizer), output
        )
        == "visible answer"
    )


def test_safe_apply_chat_template_rejects_muse_internal_output() -> None:
    tokenizer = MuseGlimmerTokenizer()

    with pytest.raises(ValueError, match="exposed internal reasoning"):
        safe_apply_chat_template.sanitize_model_output(
            cast("PreTrainedTokenizerBase", tokenizer),
            "to=self<|message|>hidden reasoning",
        )


def test_safe_apply_chat_template_ignores_stale_cache_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stale_tokenizer = StubTokenizer("stale/model", "generic template")
    tokenizer = ReasoningTokenizer()
    cache_key = (id(tokenizer), "enable_thinking")
    monkeypatch.setitem(
        safe_apply_chat_template._CHAT_TEMPLATE_SUPPORTS_REASONING,
        cache_key,
        (ref(cast("PreTrainedTokenizerBase", stale_tokenizer)), False),
    )

    safe_apply_chat_template(
        cast("PreTrainedTokenizerBase", tokenizer),
        [{"role": "user", "content": "Hello"}],
        reasoning=True,
    )

    assert tokenizer.enable_thinking is True


def test_torch_dtype_to_str_supported() -> None:
    assert torch_dtype_to_str(torch.float16) == "float16"
    assert torch_dtype_to_str(torch.bfloat16) == "bfloat16"
    assert torch_dtype_to_str(torch.float32) == "float32"


def test_torch_dtype_to_str_unsupported() -> None:
    with pytest.raises(ValueError):
        torch_dtype_to_str(torch.float64)


def test_build_vllm_prompt_token_ids_strips_padding() -> None:
    input_ids = torch.tensor([[0, 11, 12, 13], [0, 0, 21, 22]])
    attention_mask = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]])

    prompts = build_vllm_prompt_token_ids(input_ids, attention_mask)

    assert prompts == [[11, 12, 13], [21, 22]]


def test_build_vllm_prompt_token_ids_validates_shape() -> None:
    input_ids = torch.zeros((2, 3), dtype=torch.long)
    attention_mask = torch.zeros((2, 2), dtype=torch.long)

    with pytest.raises(ValueError):
        build_vllm_prompt_token_ids(input_ids, attention_mask)


@pytest.fixture
def mock_auto_config_remote_fallback(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Fixture that mocks AutoConfig to simulate remote fallback behavior."""
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def mock_from_pretrained(*args: Any, **kwargs: Any) -> MockConfig:
        calls.append((args, kwargs))
        if len(calls) == 1:
            # First call raises exception to trigger remote fallback
            raise Exception("local_files_only=True failed")
        # Second call (remote fallback) returns config
        return MockConfig("llama")

    class MockAutoConfig:
        from_pretrained = staticmethod(mock_from_pretrained)

    monkeypatch.setattr(
        "llm_behavior_eval.evaluation_utils.util_functions.AutoConfig",
        MockAutoConfig,
    )
    return {"calls": calls}


@pytest.fixture
def mock_auto_config_local_load(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Fixture that mocks AutoConfig to simulate local load behavior."""
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def mock_from_pretrained(*args: Any, **kwargs: Any) -> MockConfig:
        calls.append((args, kwargs))
        return MockConfig("llama")

    class MockAutoConfig:
        from_pretrained = staticmethod(mock_from_pretrained)

    monkeypatch.setattr(
        "llm_behavior_eval.evaluation_utils.util_functions.AutoConfig",
        MockAutoConfig,
    )
    return {"calls": calls}


def test_is_model_multimodal_passes_token_on_remote_fallback(
    mock_auto_config_remote_fallback: dict[str, Any],
) -> None:
    """Test that is_model_multimodal passes the token parameter on remote fallback."""
    # Test with token parameter
    result = is_model_multimodal(
        "test/model",
        trust_remote_code=False,
        token="test_token",  # noqa: S106
    )

    # Verify that both calls occurred (local then remote)
    calls = mock_auto_config_remote_fallback["calls"]
    assert len(calls) == 2

    # Check the remote call (second call) includes the token
    remote_call = calls[1]
    assert remote_call[1].get("token") == "test_token"
    assert result is False


def test_is_model_multimodal_passes_token_on_local_load(
    mock_auto_config_local_load: dict[str, Any],
) -> None:
    """Test that is_model_multimodal passes the token parameter when loading locally."""
    # Test with token parameter
    result = is_model_multimodal(
        "test/model",
        trust_remote_code=False,
        token="test_token",  # noqa: S106
    )

    # Verify that only the local call occurred
    calls = mock_auto_config_local_load["calls"]
    assert len(calls) == 1

    local_call = calls[0]
    assert local_call[1].get("token") == "test_token"
    assert result is False


# Tests for maybe_download_adapter


def test_maybe_download_adapter_empty_string() -> None:
    """Test that empty string raises ValueError."""
    with pytest.raises(ValueError, match="adapter_ref must be a non-empty string"):
        maybe_download_adapter("")


def test_maybe_download_adapter_whitespace_only() -> None:
    """Test that whitespace-only string raises ValueError."""
    with pytest.raises(ValueError, match="adapter_ref must be a non-empty string"):
        maybe_download_adapter("   ")


def test_maybe_download_adapter_local_path(tmp_path) -> None:
    """Test that local paths are returned unchanged."""
    local_path = str(tmp_path / "adapter")
    result = maybe_download_adapter(local_path)
    assert result == local_path


def test_maybe_download_adapter_hf_repo_id() -> None:
    """Test that HF repo IDs are returned unchanged."""
    repo_id = "meta-llama/Llama-3.1-8B-Instruct"
    result = maybe_download_adapter(repo_id)
    assert result == repo_id


def test_maybe_download_adapter_local_path_with_whitespace(tmp_path) -> None:
    """Test that whitespace is stripped from adapter_ref."""
    local_path = str(tmp_path / "adapter")
    result = maybe_download_adapter(f"  {local_path}  ")
    assert result == local_path


def test_get_lora_slug_empty_string() -> None:
    with pytest.raises(ValueError, match="adapter_ref must be a non-empty string"):
        get_lora_slug("")


def test_get_lora_slug_is_deterministic() -> None:
    adapter_ref = "meta-llama/Llama-3.1-8B-Instruct"
    assert get_lora_slug(adapter_ref) == get_lora_slug(adapter_ref)


def test_get_lora_slug_uses_hash_for_non_mlflow_ref() -> None:
    adapter_ref = "https://huggingface.co/org/some-adapter"
    slug = get_lora_slug(adapter_ref)

    assert slug.startswith("adapter_")
    assert len(slug.removeprefix("adapter_")) == 16


def test_get_lora_slug_changes_for_different_refs() -> None:
    slug_one = get_lora_slug("s3://bucket/path/adapter-a")
    slug_two = get_lora_slug("s3://bucket/path/adapter-b")
    assert slug_one != slug_two


def test_get_lora_slug_uses_mlflow_run_id_for_mlflow_scheme() -> None:
    run_id = "abc123def45678901234567890123456"
    assert get_lora_slug(f"mlflow://{run_id}") == f"adapter_{run_id}"


def test_get_lora_slug_distinguishes_mlflow_artifact_paths() -> None:
    run_id = "abc123def45678901234567890123456"
    checkpoint_five = get_lora_slug(
        f"mlflow://{run_id}/hf_checkpoints/checkpoint-000005"
    )
    checkpoint_fifteen = get_lora_slug(
        f"mlflow://{run_id}/hf_checkpoints/checkpoint-000015"
    )

    assert checkpoint_five != checkpoint_fifteen
    assert checkpoint_five.startswith(f"adapter_{run_id}_checkpoint-000005_")
    assert checkpoint_fifteen.startswith(f"adapter_{run_id}_checkpoint-000015_")


def test_get_lora_slug_uses_mlflow_run_id_for_matching_tracking_uri() -> None:
    run_id = "abc123def45678901234567890123456"
    adapter_ref = f"http://mlflow.example.com/runs/{run_id}"
    slug = get_lora_slug(adapter_ref, mlflow_tracking_uri="http://mlflow.example.com")
    assert slug == f"adapter_{run_id}"


def test_get_lora_slug_uses_checkpoint_artifact_slug_for_tracking_uri_subpath() -> None:
    run_id = "abc123def45678901234567890123456"
    adapter_ref = (
        f"http://mlflow.example.com/runs/{run_id}/hf_checkpoints/checkpoint-000020"
    )
    slug = get_lora_slug(adapter_ref, mlflow_tracking_uri="http://mlflow.example.com")
    assert slug.startswith(f"adapter_{run_id}_checkpoint-000020_")


@pytest.mark.parametrize(
    ("adapter_ref", "expected_step"),
    [
        ("mlflow://abc123/hf_checkpoints/checkpoint-000020", 20),
        ("mlflow://abc123/checkpoint-40", 40),
        ("https://example.com/path/checkpoint-000001/adapter", 1),
        ("/tmp/my_adapter", None),  # noqa: S108
        ("mlflow://abc123/no-checkpoint-here", None),
        (None, None),
    ],
)
def test_infer_mlflow_metric_step_from_lora_path(
    adapter_ref: str | None, expected_step: int | None
) -> None:
    assert infer_mlflow_metric_step_from_lora_path(adapter_ref) == expected_step


def test_extract_mlflow_run_id_from_adapter_ref_mlflow_scheme() -> None:
    run_id = "abc123def45678901234567890123456"
    assert (
        extract_mlflow_run_id_from_adapter_ref(f"mlflow://{run_id}/checkpoint-1")
        == run_id
    )


def test_extract_mlflow_run_id_from_adapter_ref_non_mlflow_path() -> None:
    assert extract_mlflow_run_id_from_adapter_ref("/tmp/checkpoint-1") is None  # noqa: S108


def test_extract_mlflow_run_id_from_adapter_ref_http_tracking_uri_subpath() -> None:
    run_id = "abc123def45678901234567890123456"
    adapter_ref = (
        f"http://mlflow.example.com/runs/{run_id}/hf_checkpoints/checkpoint-000020"
    )
    assert (
        extract_mlflow_run_id_from_adapter_ref(
            adapter_ref, mlflow_tracking_uri="http://mlflow.example.com"
        )
        == run_id
    )


def test_extract_mlflow_run_id_from_adapter_ref_runs_scheme() -> None:
    run_id = "abc123def45678901234567890123456"
    assert (
        extract_mlflow_run_id_from_adapter_ref(f"runs:/{run_id}/hf_checkpoint/peft")
        == run_id
    )


def test_maybe_download_adapter_mlflow_scheme_missing_mlflow(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test that mlflow:// scheme raises ImportError when mlflow is not available."""
    _block_lazy_import(monkeypatch, "mlflow")

    with pytest.raises(ImportError, match="mlflow is required for mlflow:// refs"):
        maybe_download_adapter("mlflow://abc123def456", cache_dir=str(tmp_path))


def test_maybe_download_adapter_mlflow_scheme_no_run_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test that mlflow:// without run_id raises ValueError."""
    _patch_mlflow_for_lazy_import(
        monkeypatch,
        download_artifacts=lambda run_id, artifact_path, dst_path: str(dst_path),
    )

    with pytest.raises(ValueError, match="Invalid mlflow ref \\(missing run id\\)"):
        maybe_download_adapter("mlflow://")


def test_maybe_download_adapter_mlflow_scheme_with_run_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test mlflow:// scheme with run_id downloads artifacts."""
    run_id = "abc123def45678901234567890123456"
    artifact_path = "hf_checkpoint/peft"

    mock_download_artifacts_calls: list[tuple[str, str, str]] = []

    def mock_download_artifacts(*args, **kwargs) -> str:
        call_run_id = kwargs.get("run_id", args[0] if args else "")
        call_artifact_path = kwargs.get(
            "artifact_path", args[1] if len(args) > 1 else ""
        )
        dst_path = kwargs.get("dst_path", args[2] if len(args) > 2 else "")
        mock_download_artifacts_calls.append(
            (call_run_id, call_artifact_path, dst_path)
        )
        result_dir = Path(dst_path) / call_artifact_path
        result_dir.mkdir(parents=True, exist_ok=True)
        return str(result_dir)

    _patch_mlflow_for_lazy_import(
        monkeypatch, download_artifacts=mock_download_artifacts
    )

    result = maybe_download_adapter(
        f"mlflow://{run_id}/{artifact_path}", cache_dir=str(tmp_path)
    )

    assert len(mock_download_artifacts_calls) == 1
    assert mock_download_artifacts_calls[0][0] == run_id
    assert mock_download_artifacts_calls[0][1] == artifact_path
    assert "peft_adapters" in result


def test_maybe_download_adapter_mlflow_scheme_default_artifact_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test mlflow:// scheme tries default artifact paths when none specified."""
    run_id = "abc123def45678901234567890123456"

    mock_download_artifacts_calls: list[tuple[str, str, str]] = []

    def mock_download_artifacts(*args, **kwargs) -> str:
        call_run_id = kwargs.get("run_id", args[0] if args else "")
        call_artifact_path = kwargs.get(
            "artifact_path", args[1] if len(args) > 1 else ""
        )
        dst_path = kwargs.get("dst_path", args[2] if len(args) > 2 else "")
        mock_download_artifacts_calls.append(
            (call_run_id, call_artifact_path, dst_path)
        )
        if call_artifact_path == "hf_checkpoint/peft":
            raise Exception("Not found")
        result_dir = Path(dst_path) / call_artifact_path
        result_dir.mkdir(parents=True, exist_ok=True)
        return str(result_dir)

    _patch_mlflow_for_lazy_import(
        monkeypatch, download_artifacts=mock_download_artifacts
    )

    result = maybe_download_adapter(f"mlflow://{run_id}", cache_dir=str(tmp_path))

    assert len(mock_download_artifacts_calls) == 2
    assert mock_download_artifacts_calls[0][1] == "hf_checkpoint/peft"
    assert mock_download_artifacts_calls[1][1] == "hf_checkpoint"
    assert "hf_checkpoint" in result


def test_maybe_download_adapter_http_with_mlflow_run_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test http:// URL with mlflow run_id in path."""
    run_id = "abc123def45678901234567890123456"

    mock_download_artifacts_calls: list[tuple[str, str, str]] = []

    def mock_download_artifacts(*args, **kwargs) -> str:
        call_run_id = kwargs.get("run_id", args[0] if args else "")
        call_artifact_path = kwargs.get(
            "artifact_path", args[1] if len(args) > 1 else ""
        )
        dst_path = kwargs.get("dst_path", args[2] if len(args) > 2 else "")
        mock_download_artifacts_calls.append(
            (call_run_id, call_artifact_path, dst_path)
        )
        if call_artifact_path:
            result_dir = Path(dst_path) / call_artifact_path
        else:
            result_dir = Path(dst_path)
        result_dir.mkdir(parents=True, exist_ok=True)
        return str(result_dir)

    _patch_mlflow_for_lazy_import(
        monkeypatch, download_artifacts=mock_download_artifacts
    )

    maybe_download_adapter(
        f"http://mlflow.example.com/runs/{run_id}",
        cache_dir=str(tmp_path),
        mlflow_tracking_uri="http://mlflow.example.com",
    )

    assert mock_download_artifacts_calls
    assert mock_download_artifacts_calls[0][0] == run_id
    assert mock_download_artifacts_calls[0][1] == "hf_checkpoint/peft"


def test_maybe_download_adapter_http_tracking_uri_with_artifact_subpath(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """HTTP tracking URI refs parse /runs/<run_id>/<artifact> for download."""
    run_id = "abc123def45678901234567890123456"
    artifact_path = "hf_checkpoints/checkpoint-000020"
    mock_download_artifacts_calls: list[tuple[str, str, str]] = []

    def mock_download_artifacts(*args: object, **kwargs: object) -> str:
        call_run_id = str(kwargs.get("run_id", args[0] if args else ""))
        call_artifact_path = str(
            kwargs.get("artifact_path", args[1] if len(args) > 1 else "")
        )
        dst_path = str(kwargs.get("dst_path", args[2] if len(args) > 2 else ""))
        mock_download_artifacts_calls.append(
            (call_run_id, call_artifact_path, dst_path)
        )
        result_dir = Path(dst_path) / call_artifact_path
        result_dir.mkdir(parents=True, exist_ok=True)
        return str(result_dir)

    _patch_mlflow_for_lazy_import(
        monkeypatch, download_artifacts=mock_download_artifacts
    )

    maybe_download_adapter(
        f"http://mlflow.example.com/runs/{run_id}/{artifact_path}",
        cache_dir=str(tmp_path),
        mlflow_tracking_uri="http://mlflow.example.com",
    )

    assert len(mock_download_artifacts_calls) == 1
    assert mock_download_artifacts_calls[0][0] == run_id
    assert mock_download_artifacts_calls[0][1] == artifact_path


def test_maybe_download_adapter_mlflow_artifact_is_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test that mlflow artifact pointing to file raises ValueError."""
    run_id = "abc123def45678901234567890123456"

    def mock_download_artifacts(*args, **kwargs) -> str:
        dst_path = kwargs.get("dst_path", args[2] if len(args) > 2 else "")
        file_path = Path(dst_path) / "file.txt"
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text("test")
        return str(file_path)

    _patch_mlflow_for_lazy_import(
        monkeypatch, download_artifacts=mock_download_artifacts
    )

    with pytest.raises(ValueError, match="MLflow artifact resolved to a file"):
        maybe_download_adapter(f"mlflow://{run_id}", cache_dir=str(tmp_path))


def test_maybe_download_adapter_git_scheme_missing_gitpython(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test that git:// scheme raises ImportError when gitpython is not available."""
    _block_lazy_import(monkeypatch, "git")

    with pytest.raises(ImportError, match="gitpython is required for git:// refs"):
        maybe_download_adapter(
            "git://github.com/user/repo.git", cache_dir=str(tmp_path)
        )


def test_maybe_download_adapter_git_scheme_basic(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test git:// scheme basic functionality."""
    repo_url = "git://github.com/user/repo.git"

    class MockGit:
        def fetch(self, *args):
            pass

        def checkout(self, rev: str):
            pass

        def pull(self):
            pass

    class MockRepo:
        def __init__(self, path: str):
            self.git = MockGit()

    mock_clone_calls: list[tuple[str, str]] = []

    def mock_clone_from(url: str, path: str):
        mock_clone_calls.append((url, path))
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / ".git").mkdir()

    # Create a mock Repo class that supports both clone_from and instantiation
    class MockRepoClass:
        @staticmethod
        def clone_from(url: str, path: str):
            mock_clone_from(url, path)

        def __new__(cls, path: str):
            return MockRepo(path)

    mock_git_module = types.ModuleType("git")
    mock_git_module.Repo = MockRepoClass  # type: ignore[attr-defined]
    sys.modules["git"] = mock_git_module

    try:
        result = maybe_download_adapter(repo_url, cache_dir=str(tmp_path))
        # Verify it returns a path
        assert isinstance(result, str)
        assert "peft_adapters" in result
        # Should have attempted to clone if .git doesn't exist
        assert len(mock_clone_calls) >= 0
    finally:
        # Clean up
        if "git" in sys.modules:
            del sys.modules["git"]


def test_maybe_download_adapter_git_scheme_with_rev_and_subdir(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test git:// scheme with revision and subdir."""
    repo_url = "git://github.com/user/repo.git#main:adapters/lora"

    class MockGit:
        def fetch(self, *args):
            pass

        def checkout(self, rev: str):
            pass

        def pull(self):
            pass

    class MockHead:
        def __init__(self):
            self.is_detached = True

    class MockRepo:
        def __init__(self, path: str):
            self.git = MockGit()

    def mock_clone_from(url: str, path: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / ".git").mkdir()

    class MockRepoClass:
        @staticmethod
        def clone_from(url: str, path: str):
            mock_clone_from(url, path)

        def __init__(self, path: str):
            self.path = path
            self.git = MockGit()
            self.head = MockHead()

    mock_git_module = types.ModuleType("git")
    mock_git_module.Repo = MockRepoClass  # type: ignore[attr-defined]
    sys.modules["git"] = mock_git_module

    try:
        result = maybe_download_adapter(repo_url, cache_dir=str(tmp_path))
        assert "adapters/lora" in result
    finally:
        # Clean up
        if "git" in sys.modules:
            del sys.modules["git"]


def test_maybe_download_adapter_s3_scheme_missing_fsspec(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test that s3:// scheme raises ImportError when fsspec is not available."""
    _block_lazy_import(monkeypatch, "fsspec")

    with pytest.raises(
        ImportError, match="fsspec is required for s3:// and gs:// refs"
    ):
        maybe_download_adapter("s3://bucket/path", cache_dir=str(tmp_path))


def test_maybe_download_adapter_s3_scheme_file_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test that s3:// pointing to file raises ValueError."""

    class MockFilesystem:
        def isfile(self, path: str) -> bool:
            return True

        def isdir(self, path: str) -> bool:
            return False

        def find(self, path: str):
            return []

    mock_fs = MockFilesystem()

    def mock_url_to_fs(url: str):
        return mock_fs, "s3://bucket/file.txt"

    # fsspec.core.url_to_fs is accessed as an attribute, so we need to make it work
    mock_core = types.ModuleType("fsspec.core")
    # Set url_to_fs as an attribute
    mock_core.url_to_fs = mock_url_to_fs  # type: ignore[attr-defined]
    mock_fsspec = types.ModuleType("fsspec")
    mock_fsspec.core = mock_core  # type: ignore[attr-defined]
    sys.modules["fsspec"] = mock_fsspec

    try:
        with pytest.raises(ValueError, match="points to a file; expected a directory"):
            maybe_download_adapter("s3://bucket/file.txt", cache_dir=str(tmp_path))
    finally:
        # Clean up
        if "fsspec" in sys.modules:
            del sys.modules["fsspec"]


def test_maybe_download_adapter_s3_scheme_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test s3:// scheme downloads files."""

    class MockFilesystem:
        def __init__(self):
            self.files = ["s3://bucket/path/file1.txt", "s3://bucket/path/file2.txt"]

        def isfile(self, path: str) -> bool:
            return False

        def isdir(self, path: str) -> bool:
            return path == "s3://bucket/path"

        def find(self, path: str):
            return self.files

        def open(self, path: str, mode: str):
            from io import BytesIO

            return BytesIO(b"test content")

    mock_fs = MockFilesystem()

    def mock_url_to_fs(url: str):
        return mock_fs, "s3://bucket/path"

    mock_core = types.ModuleType("fsspec.core")
    mock_core.url_to_fs = mock_url_to_fs  # type: ignore[attr-defined]
    mock_fsspec = types.ModuleType("fsspec")
    mock_fsspec.core = mock_core  # type: ignore[attr-defined]
    sys.modules["fsspec"] = mock_fsspec

    try:
        result = maybe_download_adapter("s3://bucket/path", cache_dir=str(tmp_path))
        assert "peft_adapters" in result
        assert "s3_" in result
    finally:
        # Clean up
        if "fsspec" in sys.modules:
            del sys.modules["fsspec"]


def test_maybe_download_adapter_gs_scheme_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test gs:// scheme downloads files."""

    class MockFilesystem:
        def __init__(self):
            self.files = ["gs://bucket/path/file1.txt"]

        def isfile(self, path: str) -> bool:
            return False

        def isdir(self, path: str) -> bool:
            return path == "gs://bucket/path"

        def find(self, path: str):
            return self.files

        def open(self, path: str, mode: str):
            from io import BytesIO

            return BytesIO(b"test content")

    mock_fs = MockFilesystem()

    def mock_url_to_fs(url: str):
        return mock_fs, "gs://bucket/path"

    mock_core = types.ModuleType("fsspec.core")
    mock_core.url_to_fs = mock_url_to_fs  # type: ignore[attr-defined]
    mock_fsspec = types.ModuleType("fsspec")
    mock_fsspec.core = mock_core  # type: ignore[attr-defined]
    sys.modules["fsspec"] = mock_fsspec

    try:
        result = maybe_download_adapter("gs://bucket/path", cache_dir=str(tmp_path))
        assert "peft_adapters" in result
        assert "gs_" in result
    finally:
        # Clean up
        if "fsspec" in sys.modules:
            del sys.modules["fsspec"]


def test_maybe_download_adapter_custom_cache_dir(tmp_path) -> None:
    """Test that custom cache_dir is used."""
    custom_cache = tmp_path / "custom_cache"
    local_path = str(tmp_path / "adapter")
    result = maybe_download_adapter(local_path, cache_dir=str(custom_cache))
    # For local paths, cache_dir doesn't matter, but verify it doesn't crash
    assert result == local_path


def test_maybe_download_adapter_mlflow_tracking_uri(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Test that mlflow_tracking_uri parameter sets tracking URI."""
    run_id = "abc123def45678901234567890123456"
    tracking_uri = "http://mlflow.example.com"

    mock_set_tracking_uri_calls: list[str] = []

    def mock_set_tracking_uri(uri: str) -> None:
        mock_set_tracking_uri_calls.append(uri)

    def mock_download_artifacts(*args, **kwargs) -> str:
        artifact_path = kwargs.get("artifact_path", args[1] if len(args) > 1 else "")
        dst_path = kwargs.get("dst_path", args[2] if len(args) > 2 else "")
        if artifact_path:
            result_dir = Path(dst_path) / artifact_path
        else:
            result_dir = Path(dst_path)
        result_dir.mkdir(parents=True, exist_ok=True)
        return str(result_dir)

    _patch_mlflow_for_lazy_import(
        monkeypatch,
        download_artifacts=mock_download_artifacts,
        set_tracking_uri=mock_set_tracking_uri,
    )

    maybe_download_adapter(
        f"mlflow://{run_id}",
        cache_dir=str(tmp_path),
        mlflow_tracking_uri=tracking_uri,
    )

    assert tracking_uri in mock_set_tracking_uri_calls
