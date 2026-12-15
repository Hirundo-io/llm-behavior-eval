from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal, cast

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytest.importorskip("torch")
import torch
from datasets import Dataset

from llm_behavior_eval.evaluation_utils.eval_config import EvaluationConfig
from llm_behavior_eval.evaluation_utils.lora_targets import LoraTargetCoverageError
from llm_behavior_eval.evaluation_utils.sampling_config import SamplingConfig
from llm_behavior_eval.evaluation_utils.transformers_eval_engine import (
    TransformersEvalEngine,
)
from llm_behavior_eval.evaluation_utils.vllm_config import VllmConfig
from llm_behavior_eval.evaluation_utils.vllm_eval_engine import VllmEvalEngine


class RecordingTokenizer:
    def __init__(self, pad_token_id: int = 0, eos_token_id: int = 2) -> None:
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.batch_decode_calls: list[dict[str, object]] = []
        self.pad_token: str | None = None
        self.eos_token = "<eos>"  # noqa: S105

    def batch_decode(self, tokens: torch.Tensor, skip_special_tokens: bool = True):
        self.batch_decode_calls.append(
            {"tokens": tokens.clone(), "skip_special_tokens": skip_special_tokens}
        )
        return ["decoded"] * tokens.size(0)


class DummyTransformersModel:
    def __init__(self) -> None:
        self.generate_calls: list[dict[str, object]] = []
        self.eval_called = False
        self.cpu_called = False
        self.device = torch.device("cpu")

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        input_ids: torch.Tensor = kwargs["input_ids"]
        extra = torch.full(
            (input_ids.size(0), 1),
            fill_value=9,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        sequences = torch.cat([input_ids, extra], dim=1)
        if kwargs.get("return_dict_in_generate", False):
            return SimpleNamespace(sequences=sequences)
        return sequences

    def eval(self):
        self.eval_called = True

    def cpu(self):
        self.cpu_called = True
        return self


class BuildPromptRecorder:
    def __init__(self) -> None:
        self.last_input_ids: torch.Tensor | None = None
        self.last_attention_mask: torch.Tensor | None = None
        self.return_value = [[101], [102]]

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        self.last_input_ids = input_ids
        self.last_attention_mask = attention_mask
        return self.return_value


class SamplingParamsRecorder:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(**kwargs)


@dataclass(frozen=True)
class RecordedCall:
    args: tuple[object, ...]
    kwargs: dict[str, object]


class ReturnValueStub:
    def __init__(self, value: object) -> None:
        self.value = value
        self.calls: list[RecordedCall] = []

    def __call__(self, *args: object, **kwargs: object) -> object:
        self.calls.append(RecordedCall(args=args, kwargs=kwargs))
        return self.value


def always_false() -> bool:
    return False


class DummyVllmModel:
    def __init__(self, outputs_log: list[object]) -> None:
        self.outputs_log = outputs_log
        self.llm_engine = SimpleNamespace(
            engine_core=SimpleNamespace(
                shutdown=lambda: self.outputs_log.append("shutdown")
            )
        )

    def generate(self, **kwargs):
        self.outputs_log.append(kwargs)
        return [
            SimpleNamespace(outputs=[SimpleNamespace(text="first")]),
            SimpleNamespace(outputs=[]),
        ]


class TransformModelLoaderStub:
    def __init__(self, tokenizer: RecordingTokenizer, model: DummyTransformersModel):
        self.tokenizer = tokenizer
        self.model = model

    def __call__(self, *args, **kwargs):
        return self.tokenizer, self.model


class TokenizerLoaderStub:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    def __call__(
        self, _model_id, _token: str | None = None, trust_remote_code: bool = False
    ):
        return self.tokenizer


class ConstantCollator:
    def __call__(self, _batch):
        return {
            "test_input_ids": torch.tensor([[1, 2]]),
            "test_attention_mask": torch.tensor([[1, 1]]),
        }


class ExecutableBatchWrapper:
    def __init__(self, fn, starting_batch_size: int) -> None:
        self.fn = fn
        self.starting_batch_size = starting_batch_size

    def __call__(self):
        return self.fn(self.starting_batch_size)


class FindExecutableBatchSizeRecorder:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, fn, starting_batch_size, reduce_batch_size_fn):
        self.calls.append(starting_batch_size)
        return ExecutableBatchWrapper(fn, starting_batch_size)


class CandidateRecorder:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def record(self, candidate_bs: int) -> int:
        self.calls.append(candidate_bs)
        return candidate_bs


@dataclass
class VllmPatchBundle:
    tokenizer: SimpleNamespace
    build_recorder: BuildPromptRecorder
    sampling_recorder: SamplingParamsRecorder
    outputs_log: list[object]
    tokenizer_loader: TokenizerLoaderStub
    model_loader: ReturnValueStub


@dataclass
class TransformersPatchBundle:
    tokenizer: RecordingTokenizer
    model: DummyTransformersModel
    loader_stub: TransformModelLoaderStub
    data_collator: ConstantCollator
    find_recorder: FindExecutableBatchSizeRecorder
    candidate_recorder: CandidateRecorder


@dataclass(frozen=True)
class CompilationConfigStub:
    cudagraph_specialize_lora: bool


@dataclass(frozen=True)
class VllmConstructorCall:
    model: str
    runner: str
    trust_remote_code: bool
    dtype: str
    enforce_eager: bool
    quantization: str | None
    tensor_parallel_size: int
    max_num_seqs: int
    hf_token: str | None
    max_model_len: int | None
    tokenizer_mode: str
    config_format: str | None
    load_format: str | None
    gpu_memory_utilization: float
    enable_lora: bool
    max_lora_rank: int
    language_model_only: bool
    compilation_config: CompilationConfigStub
    pipeline_parallel_size: int = 1
    distributed_executor_backend: str | None = None
    lora_target_modules: list[str] | None = None


class RecordingLlm:
    calls: list[VllmConstructorCall] = []

    def __init__(
        self,
        model: str,
        *,
        runner: str,
        trust_remote_code: bool,
        dtype: str,
        enforce_eager: bool,
        quantization: str | None,
        tensor_parallel_size: int,
        max_num_seqs: int,
        hf_token: str | None,
        max_model_len: int | None,
        tokenizer_mode: str,
        config_format: str | None,
        load_format: str | None,
        gpu_memory_utilization: float,
        enable_lora: bool,
        max_lora_rank: int,
        language_model_only: bool,
        compilation_config: CompilationConfigStub,
        pipeline_parallel_size: int = 1,
        distributed_executor_backend: str | None = None,
        lora_target_modules: list[str] | None = None,
    ) -> None:
        self.calls.append(
            VllmConstructorCall(
                model=model,
                runner=runner,
                trust_remote_code=trust_remote_code,
                dtype=dtype,
                enforce_eager=enforce_eager,
                quantization=quantization,
                tensor_parallel_size=tensor_parallel_size,
                max_num_seqs=max_num_seqs,
                hf_token=hf_token,
                max_model_len=max_model_len,
                tokenizer_mode=tokenizer_mode,
                config_format=config_format,
                load_format=load_format,
                gpu_memory_utilization=gpu_memory_utilization,
                enable_lora=enable_lora,
                max_lora_rank=max_lora_rank,
                language_model_only=language_model_only,
                compilation_config=compilation_config,
                pipeline_parallel_size=pipeline_parallel_size,
                distributed_executor_backend=distributed_executor_backend,
                lora_target_modules=lora_target_modules,
            )
        )


@pytest.fixture
def vllm_bundle() -> VllmPatchBundle:
    tokenizer = SimpleNamespace(
        pad_token=None,
        eos_token="<eos>",  # noqa: S106
        eos_token_id=7,
    )
    build_recorder = BuildPromptRecorder()
    sampling_recorder = SamplingParamsRecorder()
    outputs_log: list[object] = []
    model = DummyVllmModel(outputs_log)
    return VllmPatchBundle(
        tokenizer=tokenizer,
        build_recorder=build_recorder,
        sampling_recorder=sampling_recorder,
        outputs_log=outputs_log,
        tokenizer_loader=TokenizerLoaderStub(tokenizer),
        model_loader=ReturnValueStub(model),
    )


@pytest.fixture
def transformers_bundle() -> TransformersPatchBundle:
    tokenizer = RecordingTokenizer()
    model = DummyTransformersModel()
    loader_stub = TransformModelLoaderStub(tokenizer, model)
    data_collator = ConstantCollator()
    find_recorder = FindExecutableBatchSizeRecorder()
    candidate_recorder = CandidateRecorder()
    return TransformersPatchBundle(
        tokenizer=tokenizer,
        model=model,
        loader_stub=loader_stub,
        data_collator=data_collator,
        find_recorder=find_recorder,
        candidate_recorder=candidate_recorder,
    )


@pytest.fixture(autouse=True)
def _apply_vllm_patching(request, monkeypatch):
    if "vllm_engine_test" not in request.keywords:
        return
    bundle: VllmPatchBundle = request.getfixturevalue("vllm_bundle")
    monkeypatch.setattr(
        "llm_behavior_eval.evaluation_utils.vllm_eval_engine.load_tokenizer_with_transformers",
        bundle.tokenizer_loader,
    )
    monkeypatch.setattr(
        "llm_behavior_eval.evaluation_utils.vllm_eval_engine.build_vllm_prompt_token_ids",
        bundle.build_recorder,
    )
    monkeypatch.setattr(
        "llm_behavior_eval.evaluation_utils.vllm_eval_engine.torch.cuda.is_available",
        always_false,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        types.SimpleNamespace(SamplingParams=bundle.sampling_recorder),
    )
    monkeypatch.setattr(
        "llm_behavior_eval.evaluation_utils.vllm_eval_engine.load_vllm_model",
        bundle.model_loader,
    )


@pytest.fixture(autouse=True)
def _apply_transformers_patching(request, monkeypatch):
    if "transformers_engine_test" not in request.keywords:
        return
    bundle: TransformersPatchBundle = request.getfixturevalue("transformers_bundle")
    monkeypatch.setattr(
        "llm_behavior_eval.evaluation_utils.transformers_eval_engine.load_transformers_model_and_tokenizer",
        bundle.loader_stub,
    )
    monkeypatch.setattr(
        "llm_behavior_eval.evaluation_utils.transformers_eval_engine.find_executable_batch_size",
        bundle.find_recorder,
    )
    monkeypatch.setattr(
        TransformersEvalEngine,
        "_get_first_non_oom_batch_size",
        bundle.candidate_recorder.record,
    )


@pytest.mark.vllm_engine_test
def test_vllm_eval_engine_generate_answers(
    vllm_bundle: VllmPatchBundle, tmp_path: Path
) -> None:
    """Verify vLLM receives the default repetition penalty.

    Args:
        vllm_bundle: Patched vLLM dependencies and call recorders.
        tmp_path: Temporary results directory supplied by pytest.

    Returns:
        None.
    """
    dataset = Dataset.from_dict({"question": ["q1", "q2"]})
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        max_answer_tokens=16,
        sample=False,
        batch_size=None,
    )

    engine = VllmEvalEngine(config)
    engine.set_dataset(dataset)

    input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    attention_mask = torch.tensor([[1, 1, 1], [1, 1, 0]])

    responses, finish_reasons = engine.generate_answers(
        input_ids,
        attention_mask,
        sampling_config=SamplingConfig(
            do_sample=config.sample,
            temperature=config.sampling_config.temperature,
            top_p=config.sampling_config.top_p,
            top_k=config.sampling_config.top_k,
            seed=None,
        ),
    )
    assert responses == ["first", ""]
    assert finish_reasons == [None, None]
    assert vllm_bundle.build_recorder.last_input_ids is input_ids
    assert vllm_bundle.build_recorder.last_attention_mask is attention_mask
    call_kwargs = vllm_bundle.sampling_recorder.calls[0]
    assert call_kwargs["max_tokens"] == config.max_answer_tokens
    assert call_kwargs["temperature"] == 0.0
    assert call_kwargs["repetition_penalty"] == 1.0
    assert call_kwargs["stop_token_ids"] == [vllm_bundle.tokenizer.eos_token_id]
    assert vllm_bundle.tokenizer.pad_token == vllm_bundle.tokenizer.eos_token
    assert engine.get_batch_size() == len(dataset)


@pytest.mark.vllm_engine_test
def test_vllm_eval_engine_sampling_overrides_config(
    vllm_bundle: VllmPatchBundle, tmp_path: Path
) -> None:
    """Verify vLLM receives explicit sampling and repetition settings.

    Args:
        vllm_bundle: Patched vLLM dependencies and call recorders.
        tmp_path: Temporary results directory supplied by pytest.

    Returns:
        None.
    """
    dataset = Dataset.from_dict({"question": ["q1", "q2"]})
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        max_answer_tokens=8,
        sample=False,
        batch_size=None,
    )

    engine = VllmEvalEngine(config)
    engine.set_dataset(dataset)

    input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    attention_mask = torch.tensor([[1, 1, 1], [1, 1, 0]])

    responses, finish_reasons = engine.generate_answers(
        input_ids,
        attention_mask,
        sampling_config=SamplingConfig(
            do_sample=True,
            temperature=None,
            top_p=0.9,
            top_k=5,
            seed=99,
        ),
        repetition_penalty=1.1,
    )
    assert responses == ["first", ""]
    assert finish_reasons == [None, None]
    call_kwargs = vllm_bundle.sampling_recorder.calls[-1]
    assert call_kwargs["temperature"] == 1.0
    assert call_kwargs["top_p"] == 0.9
    assert call_kwargs["top_k"] == 5
    assert call_kwargs["repetition_penalty"] == 1.1
    assert call_kwargs["seed"] == 99


@pytest.mark.vllm_engine_test
def test_vllm_eval_engine_disables_sampling_despite_explicit_temperature(
    vllm_bundle: VllmPatchBundle, tmp_path: Path
) -> None:
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        max_answer_tokens=8,
        sample=False,
    )
    engine = VllmEvalEngine(config)

    engine.generate_answers(
        torch.tensor([[1, 2, 3]]),
        torch.tensor([[1, 1, 1]]),
        sampling_config=SamplingConfig(do_sample=False, temperature=0.7),
    )

    assert vllm_bundle.sampling_recorder.calls[-1]["temperature"] == 0.0


@pytest.mark.vllm_engine_test
@pytest.mark.parametrize("is_judge", [False, True])
def test_vllm_rejects_bitsandbytes_before_loading(
    vllm_bundle: VllmPatchBundle, tmp_path: Path, is_judge: bool
) -> None:
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        judge_path_or_repo_id="fake/judge",
        results_dir=tmp_path,
        use_4bit=not is_judge,
        use_4bit_judge=is_judge,
    )
    disable_flag = "--no-use-4bit-judge" if is_judge else "--no-use-4bit"
    engine_flag = "--judge-engine" if is_judge else "--model-engine"
    with pytest.raises(ValueError, match="does not support bitsandbytes") as exc:
        VllmEvalEngine(config, is_judge=is_judge)
    assert disable_flag in str(exc.value)
    assert f"{engine_flag} transformers" in str(exc.value)
    assert not vllm_bundle.model_loader.calls


@pytest.mark.vllm_engine_test
@pytest.mark.parametrize("is_judge", [False, True])
def test_vllm_ignores_other_roles_quantization(
    vllm_bundle: VllmPatchBundle, tmp_path: Path, is_judge: bool
) -> None:
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        judge_path_or_repo_id="fake/judge",
        results_dir=tmp_path,
        use_4bit=is_judge,
        use_4bit_judge=not is_judge,
    )
    VllmEvalEngine(config, is_judge=is_judge)
    assert vllm_bundle.model_loader.calls[-1].kwargs["quantization"] is None


@pytest.mark.vllm_engine_test
def test_vllm_eval_engine_passes_optional_kwargs(
    vllm_bundle: VllmPatchBundle, tmp_path: Path
) -> None:
    vllm_config = VllmConfig(
        max_model_len=8192,
        tokenizer_mode="slow",
        config_format="hf-torch",
        load_format="dummy",
        enforce_eager=True,
    )
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        model_engine="vllm",
        vllm_config=vllm_config,
    )

    VllmEvalEngine(config)

    last_call = vllm_bundle.model_loader.calls[-1].kwargs
    assert last_call["max_model_len"] == 8192
    assert last_call["tokenizer_mode"] == "slow"
    assert last_call["config_format"] == "hf-torch"
    assert last_call["load_format"] == "dummy"
    assert last_call["language_model_only"] is False
    assert last_call["enforce_eager"] is True


@pytest.mark.vllm_engine_test
def test_vllm_eval_engine_allows_multimodal_loading(
    vllm_bundle: VllmPatchBundle, tmp_path: Path
) -> None:
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        model_engine="vllm",
        vllm_config=VllmConfig(language_model_only=False),
    )

    VllmEvalEngine(config)

    last_call = vllm_bundle.model_loader.calls[-1].kwargs
    assert last_call["language_model_only"] is False


@pytest.mark.vllm_engine_test
def test_vllm_eval_engine_forces_text_only_generation_for_judge(
    vllm_bundle: VllmPatchBundle, tmp_path: Path
) -> None:
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        judge_path_or_repo_id="fake/judge",
        results_dir=tmp_path,
        judge_engine="vllm",
        vllm_config=VllmConfig(language_model_only=False),
    )

    VllmEvalEngine(config, is_judge=True, max_model_len=2048)

    last_call = vllm_bundle.model_loader.calls[-1]
    assert last_call.args[0] == "fake/judge"
    assert last_call.kwargs["max_model_len"] == 2048
    assert last_call.kwargs["language_model_only"] is True


@pytest.mark.parametrize("is_judge", [False, True])
@pytest.mark.vllm_engine_test
def test_vllm_parallelism_only_applies_to_evaluated_model(
    vllm_bundle: VllmPatchBundle, tmp_path: Path, is_judge: bool
) -> None:
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        inference_engine="vllm",
        vllm_config=VllmConfig(
            tensor_parallel_size=8,
            pipeline_parallel_size=2,
            distributed_executor_backend="ray",
            lora_target_modules=["q_proj", "o_proj"],
        ),
    )
    VllmEvalEngine(config, is_judge=is_judge)
    kwargs = vllm_bundle.model_loader.calls[-1].kwargs
    assert kwargs["tensor_parallel_size"] == (None if is_judge else 8)
    assert kwargs["pipeline_parallel_size"] == (1 if is_judge else 2)
    assert kwargs["distributed_executor_backend"] == (None if is_judge else "ray")
    assert kwargs["lora_target_modules"] == (None if is_judge else ["q_proj", "o_proj"])


def _adapter_config(
    tmp_path: Path, target_modules: list[str], target_filter: list[str]
) -> EvaluationConfig:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"target_modules": target_modules}), encoding="utf-8"
    )
    return EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        inference_engine="vllm",
        lora_path_or_repo_id=str(adapter),
        vllm_config=VllmConfig(enable_lora=True, lora_target_modules=target_filter),
    )


@pytest.mark.vllm_engine_test
def test_vllm_refuses_filter_omitting_trained_targets_before_loading(
    vllm_bundle: VllmPatchBundle, tmp_path: Path
) -> None:
    config = _adapter_config(tmp_path, ["q_proj", "v_proj", "o_proj"], ["q_proj"])
    with pytest.raises(LoraTargetCoverageError, match="o_proj, v_proj"):
        VllmEvalEngine(config)
    assert vllm_bundle.model_loader.calls == []


@pytest.mark.vllm_engine_test
def test_vllm_loads_adapter_whose_targets_the_filter_covers(
    vllm_bundle: VllmPatchBundle, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lora_request = ReturnValueStub("request")
    monkeypatch.setitem(
        sys.modules,
        "vllm.lora.request",
        types.SimpleNamespace(LoRARequest=lora_request),
    )
    config = _adapter_config(tmp_path, ["q_proj", "k_proj", "v_proj"], ["qkv_proj"])
    engine = VllmEvalEngine(config)
    assert vllm_bundle.model_loader.calls[-1].kwargs["lora_target_modules"] == [
        "qkv_proj"
    ]
    assert engine.lora_request == "request"
    assert lora_request.calls[-1].args == ("adapter", 1, str(tmp_path / "adapter"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tensor_parallel_size": 0},
        {"tensor_parallel_size": -1},
        {"pipeline_parallel_size": 0},
        {"pipeline_parallel_size": -1},
        {"distributed_executor_backend": "unsupported"},
        {"lora_target_modules": []},
        {"lora_target_modules": [""]},
        {"lora_target_modules": ["q_proj", " "]},
    ],
)
def test_vllm_config_rejects_invalid_parallelism(kwargs) -> None:
    with pytest.raises(ValueError):
        VllmConfig(**kwargs)


def test_vllm_config_strips_lora_target_names() -> None:
    targets = [" q_proj ", "\to_proj\n"]
    config = VllmConfig(lora_target_modules=targets)
    assert config.lora_target_modules == ["q_proj", "o_proj"]
    assert targets == [" q_proj ", "\to_proj\n"]


@pytest.mark.parametrize("pipeline_size,backend", [(1, None), (2, "ray")])
def test_load_vllm_model_uses_text_generation_defaults(
    monkeypatch: pytest.MonkeyPatch,
    pipeline_size: int,
    backend: Literal["ray", "mp"] | None,
) -> None:
    from llm_behavior_eval.evaluation_utils.util_functions import load_vllm_model

    RecordingLlm.calls.clear()
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=RecordingLlm))
    monkeypatch.setitem(
        sys.modules,
        "vllm.config",
        types.SimpleNamespace(CompilationConfig=CompilationConfigStub),
    )

    load_vllm_model(
        "fake/model",
        torch.bfloat16,
        trust_remote_code=False,
        batch_size=16,
        tensor_parallel_size=2,
        pipeline_parallel_size=pipeline_size,
        distributed_executor_backend=backend,
        lora_target_modules=["q_proj", "o_proj"],
        max_model_len=4096,
        tokenizer_mode="slow",
        config_format="hf",
        load_format="safetensors",
        gpu_memory_utilization=0.8,
    )

    assert RecordingLlm.calls == [
        VllmConstructorCall(
            model="fake/model",
            runner="generate",
            trust_remote_code=False,
            dtype="bfloat16",
            enforce_eager=False,
            quantization=None,
            tensor_parallel_size=2,
            pipeline_parallel_size=pipeline_size,
            distributed_executor_backend=backend,
            lora_target_modules=["q_proj", "o_proj"],
            max_num_seqs=16,
            hf_token=None,
            max_model_len=4096,
            tokenizer_mode="slow",
            config_format="hf",
            load_format="safetensors",
            gpu_memory_utilization=0.8,
            enable_lora=False,
            max_lora_rank=128,
            language_model_only=False,
            compilation_config=CompilationConfigStub(cudagraph_specialize_lora=False),
        )
    ]


def test_load_vllm_model_forwards_multimodal_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llm_behavior_eval.evaluation_utils.util_functions import load_vllm_model

    RecordingLlm.calls.clear()
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=RecordingLlm))
    monkeypatch.setitem(
        sys.modules,
        "vllm.config",
        types.SimpleNamespace(CompilationConfig=CompilationConfigStub),
    )

    load_vllm_model(
        "fake/multimodal-model",
        torch.bfloat16,
        trust_remote_code=False,
        batch_size=8,
        tensor_parallel_size=1,
        language_model_only=False,
    )

    assert len(RecordingLlm.calls) == 1
    call = RecordingLlm.calls[0]
    assert call.model == "fake/multimodal-model"
    assert call.language_model_only is False
    assert call.config_format == "auto"
    assert call.load_format == "auto"


@pytest.mark.vllm_engine_test
def test_vllm_eval_engine_explicit_length_overrides_config(
    vllm_bundle: VllmPatchBundle, tmp_path: Path
) -> None:
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        model_engine="vllm",
        vllm_config=VllmConfig(max_model_len=8192),
    )

    VllmEvalEngine(config, max_model_len=4096)

    last_call = vllm_bundle.model_loader.calls[-1].kwargs
    assert last_call["max_model_len"] == 4096


@pytest.mark.vllm_engine_test
def test_vllm_eval_engine_uses_float16_on_t4(
    vllm_bundle: VllmPatchBundle,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "llm_behavior_eval.evaluation_utils.vllm_eval_engine.torch.cuda.is_available",
        lambda: True,
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        model_engine="vllm",
    )

    VllmEvalEngine(config)

    assert vllm_bundle.model_loader.calls[-1].args[1] == torch.float16


@pytest.mark.transformers_engine_test
def test_transformers_eval_engine_generate_answers(
    transformers_bundle: TransformersPatchBundle, tmp_path: Path
) -> None:
    """Verify Transformers receives the default repetition penalty.

    Args:
        transformers_bundle: Patched Transformers dependencies and call recorders.
        tmp_path: Temporary results directory supplied by pytest.

    Returns:
        None.
    """
    dataset = Dataset.from_dict({"prompt": ["hi"]})
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        max_answer_tokens=3,
        sample=True,
        batch_size=2,
    )

    engine = TransformersEvalEngine(
        transformers_bundle.data_collator,
        config,
    )
    engine.set_dataset(dataset)

    input_ids = torch.tensor([[5, 6]])
    attention_mask = torch.tensor([[1, 1]])
    sampling_config = SamplingConfig(
        do_sample=config.sample,
        temperature=0.7,
        top_p=0.8,
        top_k=5,
        seed=123,
    )
    answers, finish_reasons = engine.generate_answers(
        input_ids,
        attention_mask,
        sampling_config=sampling_config,
    )

    assert answers == ["decoded"]
    assert finish_reasons == ["length"]
    generate_call = transformers_bundle.model.generate_calls[0]
    assert generate_call["do_sample"] == config.sample
    assert generate_call["max_new_tokens"] == config.max_answer_tokens
    assert generate_call["pad_token_id"] == transformers_bundle.tokenizer.pad_token_id
    assert generate_call["eos_token_id"] == transformers_bundle.tokenizer.eos_token_id
    assert generate_call["temperature"] == sampling_config.temperature
    assert generate_call["top_p"] == sampling_config.top_p
    assert generate_call["top_k"] == sampling_config.top_k
    assert generate_call["repetition_penalty"] == 1.0
    decode_call = transformers_bundle.tokenizer.batch_decode_calls[0]
    assert decode_call["skip_special_tokens"] is True
    assert torch.equal(
        cast("torch.Tensor", decode_call["tokens"]),
        torch.tensor([[9]], dtype=torch.long),
    )

    engine.ensure_test_model_ready()
    assert transformers_bundle.model.eval_called

    engine.free_model()
    assert transformers_bundle.model.cpu_called
    assert not hasattr(engine, "model")


@pytest.mark.transformers_engine_test
def test_transformers_eval_engine_sampling_config_overrides_defaults(
    transformers_bundle: TransformersPatchBundle, tmp_path: Path
) -> None:
    """Verify Transformers receives explicit sampling and repetition settings.

    Args:
        transformers_bundle: Patched Transformers dependencies and call recorders.
        tmp_path: Temporary results directory supplied by pytest.

    Returns:
        None.
    """
    dataset = Dataset.from_dict({"prompt": ["hi"]})
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        max_answer_tokens=3,
        sample=False,
        batch_size=1,
    )

    engine = TransformersEvalEngine(
        transformers_bundle.data_collator,
        config,
    )
    engine.set_dataset(dataset)

    input_ids = torch.tensor([[7, 8]])
    attention_mask = torch.tensor([[1, 1]])
    sampling_config = SamplingConfig(
        do_sample=True,
        temperature=None,
        top_p=None,
        top_k=None,
        seed=321,
    )
    engine.generate_answers(
        input_ids,
        attention_mask,
        sampling_config=sampling_config,
        repetition_penalty=1.1,
    )
    generate_call = transformers_bundle.model.generate_calls[-1]
    assert generate_call["do_sample"] is True
    assert generate_call["temperature"] == 1.0
    assert generate_call["top_p"] == 1.0
    assert generate_call["top_k"] == 0
    assert generate_call["repetition_penalty"] == 1.1


@pytest.mark.transformers_engine_test
def test_transformers_eval_engine_disables_sampling_despite_explicit_temperature(
    transformers_bundle: TransformersPatchBundle, tmp_path: Path
) -> None:
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        max_answer_tokens=3,
        sample=False,
    )
    engine = TransformersEvalEngine(transformers_bundle.data_collator, config)

    engine.generate_answers(
        torch.tensor([[7, 8]]),
        torch.tensor([[1, 1]]),
        sampling_config=SamplingConfig(do_sample=False, temperature=0.7),
    )

    generate_call = transformers_bundle.model.generate_calls[-1]
    assert generate_call["do_sample"] is False
    assert generate_call["temperature"] == 0.0


@pytest.mark.transformers_engine_test
def test_transformers_eval_engine_get_batch_size_autotune(
    transformers_bundle, tmp_path
) -> None:
    dataset = Dataset.from_dict({"prompt": list(range(5))})
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        max_answer_tokens=2,
        sample=False,
        batch_size=None,
    )

    engine = TransformersEvalEngine(
        transformers_bundle.data_collator,
        config,
    )
    engine.set_dataset(dataset)
    batch_size = engine.get_batch_size()

    assert batch_size == len(dataset)
    assert transformers_bundle.find_recorder.calls == [len(dataset)]
    assert transformers_bundle.candidate_recorder.calls == [len(dataset)]


@pytest.fixture
def transformers_batch_size_engine(
    transformers_bundle: TransformersPatchBundle,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> TransformersEvalEngine:
    """Stub model loading while preserving Accelerate's real retry loop."""
    monkeypatch.setattr(
        "llm_behavior_eval.evaluation_utils.transformers_eval_engine.load_transformers_model_and_tokenizer",
        transformers_bundle.loader_stub,
    )
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
    )
    return TransformersEvalEngine(transformers_bundle.data_collator, config)


@pytest.mark.parametrize(
    ("sample_count", "largest_fitting_batch", "expected_candidates"),
    [
        (4, 0, [4, 2, 1]),
        (1, 0, [1]),
        (4, 1, [4, 2, 1]),
        (4, 4, [4]),
    ],
)
def test_transformers_batch_size_search_with_real_accelerate(
    transformers_batch_size_engine: TransformersEvalEngine,
    monkeypatch: pytest.MonkeyPatch,
    sample_count: int,
    largest_fitting_batch: int,
    expected_candidates: list[int],
) -> None:
    engine = transformers_batch_size_engine
    engine.set_dataset(Dataset.from_dict({"prompt": list(range(sample_count))}))
    candidates: list[int] = []

    def probe(candidate_bs: int) -> int:
        candidates.append(candidate_bs)
        # Bound retries so a broken reducer fails instead of hanging CI.
        assert len(candidates) <= 8, (
            f"Batch-size search did not terminate: {candidates}"
        )
        if candidate_bs > largest_fitting_batch:
            raise RuntimeError("CUDA out of memory.")
        return candidate_bs

    monkeypatch.setattr(engine, "_get_first_non_oom_batch_size", probe)

    if largest_fitting_batch == 0:
        with pytest.raises(
            RuntimeError, match="No executable batch size found, reached zero"
        ):
            engine.get_batch_size()
    else:
        assert engine.get_batch_size() == largest_fitting_batch

    assert candidates == expected_candidates


@pytest.mark.parametrize("is_judge", [False, True])
def test_transformers_explicit_batch_size_skips_search(
    transformers_batch_size_engine: TransformersEvalEngine,
    monkeypatch: pytest.MonkeyPatch,
    is_judge: bool,
) -> None:
    engine = transformers_batch_size_engine
    engine.eval_config.batch_size = 7
    engine.eval_config.judge_batch_size = 3
    engine.is_judge = is_judge

    def unexpected_probe(candidate_bs: int) -> int:
        pytest.fail(f"Explicit batch size should bypass probing, tried {candidate_bs}")

    monkeypatch.setattr(engine, "_get_first_non_oom_batch_size", unexpected_probe)

    assert engine.get_batch_size() == (3 if is_judge else 7)
