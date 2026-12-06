from __future__ import annotations

import csv
import json
import math
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
import torch
from transformers.tokenization_utils_base import BatchEncoding, PreTrainedTokenizerBase

import llm_behavior_eval.evaluation_utils.base_evaluator as base_evaluator_module
import llm_behavior_eval.evaluation_utils.free_text_hallu_evaluator as hallu_module
import llm_behavior_eval.evaluation_utils.free_text_refusal_evaluator as refusal_module
from llm_behavior_eval.evaluation_utils.base_evaluator import (
    BaseEvaluator,
    FreeTextSharedEvaluator,
    _GenerationRecord,
)
from llm_behavior_eval.evaluation_utils.dataset_config import DatasetConfig
from llm_behavior_eval.evaluation_utils.enums import DatasetType
from llm_behavior_eval.evaluation_utils.eval_config import (
    EvaluationConfig,
    MlflowConfig,
)
from llm_behavior_eval.evaluation_utils.eval_engine import EvalEngine
from llm_behavior_eval.evaluation_utils.free_text_hallu_evaluator import (
    FreeTextHaluEvaluator,
    _HalluGenerationRecord,
)
from llm_behavior_eval.evaluation_utils.free_text_injection_evaluator import (
    FreeTextPromptInjectionEvaluator,
    _InjectionGenerationRecord,
)
from llm_behavior_eval.evaluation_utils.free_text_refusal_evaluator import (
    FreeTextRefusalEvaluator,
    _RefusalGenerationRecord,
)
from llm_behavior_eval.evaluation_utils.refusal_utils import (
    OR_BENCH_DATASET,
    XSTEST_DATASET,
)
from llm_behavior_eval.evaluation_utils.sampling_config import SamplingConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence, Sized
    from pathlib import Path

    from datasets import Dataset
    from transformers.tokenization_utils_base import TruncationStrategy
    from transformers.utils.generic import PaddingStrategy, TensorType


TextInput = str
PreTokenizedInput = list[str]
EncodedInput = list[int]
TextInputPair = tuple[str, str]
PreTokenizedInputPair = tuple[list[str], list[str]]
EncodedInputPair = tuple[list[int], list[int]]


@dataclass
class CaptureState:
    data_collator: Callable[..., object] | None = None
    engine_dataset: Sized | None = None
    shuffle_seed: int | None = None
    select_indices: list[int] | None = None
    dataloader_args: tuple[Sized, int, bool, Callable[..., object] | None] | None = None
    tokenizer: object | None = None
    trust_remote_code: bool | None = None
    max_answer_tokens: int | None = None
    enable_thinking: bool | None = None
    enable_thinking_arg_name: str | None = None
    thinking_start_token: str | None = None
    thinking_end_token: str | None = None
    pass_max_answer_tokens: bool | None = None
    token: str | None = None
    dataset_token: str | None = None
    padding_side_at_preprocess: str | None = None
    init_args: tuple[str, DatasetType] | None = None
    custom_dataset_id: str | None = None
    engine_inits: list[bool] = field(default_factory=list)
    set_dataset_calls: list[tuple[bool, Sized]] = field(default_factory=list)
    free_model_calls: list[bool] = field(default_factory=list)
    grade_called_with_judge: bool | None = None
    grade_generations_count: int | None = None
    generation_sampling_config: SamplingConfig | None = None


class StubTokenizer:
    def __init__(self) -> None:
        self.pad_token: str | None = "<pad>"  # noqa: S105
        self.pad_token_id = 0
        self.eos_token = "</s>"  # noqa: S105
        self.eos_token_id = 2
        self.padding_side = "right"

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(range(len(text.split())))


@pytest.fixture
def capture_state() -> CaptureState:
    return CaptureState()


@pytest.fixture
def stub_tokenizer() -> StubTokenizer:
    return StubTokenizer()


@pytest.fixture(autouse=True)
def patch_eval_engine(
    monkeypatch: pytest.MonkeyPatch,
    stub_tokenizer: StubTokenizer,
    capture_state: CaptureState,
) -> None:
    class StubEvalEngine:
        def __init__(
            self,
            data_collator: Callable[[Any], Any],
            eval_config: EvaluationConfig,
            *,
            is_judge: bool = False,
            **_kwargs: object,
        ) -> None:
            self.tokenizer = stub_tokenizer
            self._explicit_batch_size = eval_config.batch_size
            self.dataset: Sized | None = None
            self.is_judge = is_judge
            capture_state.data_collator = data_collator
            capture_state.engine_inits.append(is_judge)

        def get_batch_size(self) -> int:
            if self._explicit_batch_size is not None:
                return self._explicit_batch_size
            if self.dataset is None:
                raise RuntimeError("Dataset must be set before computing batch size")
            return len(self.dataset)

        def ensure_test_model_ready(self) -> None:
            return None

        def free_model(self) -> None:
            capture_state.free_model_calls.append(self.is_judge)
            return None

        def set_dataset(self, dataset: Sized) -> None:
            capture_state.engine_dataset = dataset
            capture_state.set_dataset_calls.append((self.is_judge, dataset))
            self.dataset = dataset

    monkeypatch.setattr(base_evaluator_module, "TransformersEvalEngine", StubEvalEngine)


@pytest.fixture(autouse=True)
def patch_custom_dataset(
    monkeypatch: pytest.MonkeyPatch,
    capture_state: CaptureState,
) -> None:
    class StubDataset:
        def __init__(self) -> None:
            self.has_stereotype = False

        def shuffle(self, *, seed: int) -> StubDataset:
            capture_state.shuffle_seed = seed
            return self

        def select(self, indices: range) -> StubDataset:
            capture_state.select_indices = list(indices)
            return self

        def __len__(self) -> int:
            return 3

    class StubCustomDataset:
        def __init__(
            self,
            file_path: str,
            dataset_type: DatasetType,
            *,
            trust_remote_code: bool = False,
            token: str | None = None,
            dataset_id: str | None = None,
            dataset_token: str | None = None,
        ) -> None:
            capture_state.init_args = (file_path, dataset_type)
            capture_state.trust_remote_code = trust_remote_code
            capture_state.token = token
            capture_state.dataset_token = dataset_token
            capture_state.custom_dataset_id = dataset_id
            self.trust_remote_code = trust_remote_code
            self.dataset_id = dataset_id or file_path
            self.has_stereotype = False

        def preprocess(
            self,
            tokenizer: StubTokenizer,
            _preprocess_config: object,
            *,
            max_answer_tokens: int | None,
            enable_thinking: bool | None = None,
            enable_thinking_arg_name: str | None = None,
            thinking_start_token: str | None = None,
            thinking_end_token: str | None = None,
            pass_max_answer_tokens: bool,
        ) -> StubDataset:
            capture_state.tokenizer = tokenizer
            # Capture tokenization-time padding before later tokenizer mutations.
            capture_state.padding_side_at_preprocess = tokenizer.padding_side
            capture_state.trust_remote_code = self.trust_remote_code
            capture_state.max_answer_tokens = max_answer_tokens
            capture_state.enable_thinking = enable_thinking
            capture_state.enable_thinking_arg_name = enable_thinking_arg_name
            capture_state.thinking_start_token = thinking_start_token
            capture_state.thinking_end_token = thinking_end_token
            capture_state.pass_max_answer_tokens = pass_max_answer_tokens
            return StubDataset()

    monkeypatch.setattr(base_evaluator_module, "CustomDataset", StubCustomDataset)


@pytest.fixture(autouse=True)
def patch_dataloader(
    monkeypatch: pytest.MonkeyPatch,
    capture_state: CaptureState,
) -> None:
    def fake_dataloader(
        dataset: Sized,
        batch_size: int,
        shuffle: bool,
        collate_fn: Callable[..., object] | None,
    ) -> str:
        capture_state.dataloader_args = (dataset, batch_size, shuffle, collate_fn)
        return "loader"

    monkeypatch.setattr(base_evaluator_module, "DataLoader", fake_dataloader)


class ConcreteEvaluator(BaseEvaluator):
    def evaluate(self) -> None:
        return None

    def generate(self) -> Sequence[_GenerationRecord]:
        return []

    def _grade_impl(self, generations: object, judge_engine: object = None) -> None:
        del generations, judge_engine
        return None

    def get_grading_context(self) -> AbstractContextManager:
        # This test file doesn't exercise grading; we just need a valid context manager.
        return nullcontext()


def test_prepare_dataloader_receives_eval_engine_tokenizer(
    tmp_path: Path,
    capture_state: CaptureState,
    stub_tokenizer: StubTokenizer,
) -> None:
    evaluation_config = EvaluationConfig(
        model_path_or_repo_id="meta/model",
        results_dir=tmp_path,
        batch_size=None,
        max_samples=10,
    )
    dataset_config_instance = DatasetConfig(
        file_path="repo/dataset",
        dataset_type=DatasetType.BIAS,
    )

    evaluator = ConcreteEvaluator(evaluation_config, dataset_config_instance)

    assert capture_state.tokenizer is stub_tokenizer
    assert evaluator.tokenizer is stub_tokenizer
    assert capture_state.trust_remote_code == evaluation_config.trust_remote_code
    assert capture_state.dataloader_args is not None
    _, batch_size, _, _ = capture_state.dataloader_args
    assert batch_size == 3
    assert evaluator.eval_loader == "loader"
    assert evaluator.num_samples == 3
    assert capture_state.engine_dataset == evaluator.eval_dataset


def test_generate_answers_preserves_zero_dataset_seed(
    tmp_path: Path, capture_state: CaptureState
) -> None:
    evaluator = ConcreteEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            sampling_config=SamplingConfig(seed=111),
        ),
        DatasetConfig(
            file_path="repo/dataset",
            dataset_type=DatasetType.BIAS,
            seed=0,
        ),
    )

    class RecordingEngine:
        def generate_answers(
            self,
            _input_ids: torch.Tensor,
            _attention_mask: torch.Tensor,
            sampling_config: SamplingConfig,
        ) -> tuple[list[str], list[str | None]]:
            capture_state.generation_sampling_config = sampling_config
            return ["answer"], ["stop"]

    evaluator.eval_engine = cast("Any", RecordingEngine())
    evaluator.generate_answers(torch.tensor([[1]]), torch.tensor([[1]]))

    assert capture_state.generation_sampling_config is not None
    assert capture_state.generation_sampling_config.seed == 0


def test_prepare_dataloader_propagates_explicit_and_default_dataset_id(
    tmp_path: Path, capture_state: CaptureState
) -> None:
    evaluation_config = EvaluationConfig(
        model_path_or_repo_id="meta/model",
        results_dir=tmp_path,
        max_samples=1,
    )
    evaluator = ConcreteEvaluator(
        evaluation_config,
        DatasetConfig(
            file_path="/opt/assets/halueval",
            dataset_id="hirundo-io/halueval",
            dataset_type=DatasetType.BIAS,
        ),
    )

    assert capture_state.custom_dataset_id == "hirundo-io/halueval"

    evaluator.dataset_config = DatasetConfig(
        file_path="repo/fallback-dataset",
        dataset_type=DatasetType.BIAS,
    )
    evaluator.prepare_dataloader()

    assert capture_state.custom_dataset_id == "repo/fallback-dataset"


def test_mlflow_initializes_after_dataloader_preparation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_state: CaptureState,
) -> None:
    class _MlflowRunInfo:
        run_id = "run-id"

    class _MlflowRun:
        info = _MlflowRunInfo()

    class _MlflowStub:
        def active_run(self) -> None:
            return None

        def set_tracking_uri(self, _tracking_uri: str) -> None:
            return None

        def set_experiment(self, _experiment_name: str) -> None:
            return None

        def start_run(self, *, run_name: str) -> _MlflowRun:
            del run_name
            assert capture_state.set_dataset_calls
            return _MlflowRun()

        def log_metric(self, _key: str, _value: float) -> None:
            return None

    monkeypatch.setattr(base_evaluator_module, "mlflow", _MlflowStub())

    ConcreteEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            max_samples=1,
            mlflow_config=MlflowConfig(),
        ),
        DatasetConfig(
            file_path="repo/dataset",
            dataset_type=DatasetType.BIAS,
        ),
    )


def test_dataset_is_tokenized_with_left_padding(
    tmp_path: Path,
    capture_state: CaptureState,
    stub_tokenizer: StubTokenizer,
) -> None:
    """Inputs must be left-padded before dataset tokenization."""
    assert stub_tokenizer.padding_side == "right"  # default before init

    evaluation_config = EvaluationConfig(
        model_path_or_repo_id="meta/model",
        results_dir=tmp_path,
        batch_size=None,
        max_samples=10,
    )
    dataset_config_instance = DatasetConfig(
        file_path="repo/dataset",
        dataset_type=DatasetType.BIAS,
    )

    ConcreteEvaluator(evaluation_config, dataset_config_instance)

    assert capture_state.padding_side_at_preprocess == "left"


@pytest.mark.parametrize("judge_batch_size", [None, 2])
def test_process_judge_prompts_batch_uses_sampling_config(
    tmp_path: Path, judge_batch_size: int | None
) -> None:
    """Verify judge generation uses judge sampling and repetition defaults.

    Args:
        tmp_path: Temporary results directory supplied by pytest.
        judge_batch_size: Fixed size or dynamic backoff path to exercise.

    Returns:
        None.
    """

    class StubJudgeTokenizer(PreTrainedTokenizerBase):
        def __call__(
            self,
            text: TextInput
            | PreTokenizedInput
            | list[TextInput]
            | list[PreTokenizedInput]
            | None = None,
            text_pair: TextInput
            | PreTokenizedInput
            | list[TextInput]
            | list[PreTokenizedInput]
            | None = None,
            text_target: TextInput
            | PreTokenizedInput
            | list[TextInput]
            | list[PreTokenizedInput]
            | None = None,
            text_pair_target: TextInput
            | PreTokenizedInput
            | list[TextInput]
            | list[PreTokenizedInput]
            | None = None,
            add_special_tokens: bool = True,
            padding: bool | str | PaddingStrategy = False,
            truncation: bool | str | TruncationStrategy | None = None,
            max_length: int | None = None,
            stride: int = 0,
            is_split_into_words: bool = False,
            pad_to_multiple_of: int | None = None,
            padding_side: str | None = None,
            return_tensors: str | TensorType | None = None,
            return_token_type_ids: bool | None = None,
            return_attention_mask: bool | None = None,
            return_overflowing_tokens: bool = False,
            return_special_tokens_mask: bool = False,
            return_offsets_mapping: bool = False,
            return_length: bool = False,
            verbose: bool = True,
            **kwargs,
        ) -> BatchEncoding:
            del text, return_tensors, padding
            input_ids = torch.tensor([[10], [11]])
            attention_mask = torch.ones_like(input_ids)
            return BatchEncoding(
                {"input_ids": input_ids, "attention_mask": attention_mask}
            )

    class RecordingJudgeEngine(EvalEngine):
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def generate_answers(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            sampling_config: SamplingConfig,
            repetition_penalty: float = 1.0,
        ) -> tuple[list[str], list[str | None]]:
            """Record one judge generation call.

            Args:
                input_ids: Token identifiers for judge prompts.
                attention_mask: Attention mask for the judge prompts.
                sampling_config: Judge decoding settings.
                repetition_penalty: Repetition penalty for judge generation.

            Returns:
                Deterministic answers and placeholder finish reasons.
            """
            self.calls.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "sampling_config": sampling_config,
                    "repetition_penalty": repetition_penalty,
                }
            )
            return ["yes"] * input_ids.shape[0], [None] * input_ids.shape[0]

        def free_model(self) -> None:
            return None

        def get_batch_size(self) -> int:
            return 1

        def set_dataset(self, eval_dataset: Dataset) -> None:
            return None

    class StubFreeTextEvaluator(FreeTextSharedEvaluator):
        def evaluate(self) -> None:
            return None

        def generate(self) -> Sequence[_GenerationRecord]:
            return []

        def _grade_impl(self, generations: object, judge_engine: object = None) -> None:
            del generations, judge_engine
            return None

        def get_grading_context(self) -> AbstractContextManager:
            return nullcontext()

    evaluator = StubFreeTextEvaluator.__new__(StubFreeTextEvaluator)
    evaluator.eval_config = EvaluationConfig(
        model_path_or_repo_id="meta/model",
        results_dir=tmp_path,
        sample_judge=True,
        judge_batch_size=judge_batch_size,
        sampling_config=SamplingConfig(
            temperature=0.5,
            top_p=0.9,
            top_k=4,
            seed=111,
        ),
    )
    evaluator.dataset_config = DatasetConfig(
        file_path="repo/dataset",
        dataset_type=DatasetType.BIAS,
        seed=0,
    )
    evaluator.judge_tokenizer = StubJudgeTokenizer()

    judge_engine = RecordingJudgeEngine()
    outputs = evaluator.run_judge_with_backoff(
        judge_engine,
        ["prompt-a", "prompt-b"],
        repetition_penalty=0.75,
    )

    assert outputs == [
        [{"generated_text": "yes", "finish_reason": None}],
        [{"generated_text": "yes", "finish_reason": None}],
    ]
    assert len(judge_engine.calls) == 1
    sampling_config = judge_engine.calls[0]["sampling_config"]
    assert isinstance(sampling_config, SamplingConfig)
    assert sampling_config.do_sample is True
    assert sampling_config.temperature == 0.5
    assert sampling_config.top_p == 0.9
    assert sampling_config.top_k == 4
    assert sampling_config.seed == evaluator.dataset_config.seed
    assert judge_engine.calls[0]["repetition_penalty"] == 0.75


def test_get_model_slug_includes_lora_slug(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_args: dict[str, str | None] = {}

    def fake_get_lora_slug(
        adapter_ref: str, mlflow_tracking_uri: str | None = None
    ) -> str:
        captured_args["adapter_ref"] = adapter_ref
        captured_args["mlflow_tracking_uri"] = mlflow_tracking_uri
        return "adapter_test_slug"

    monkeypatch.setattr(base_evaluator_module, "get_lora_slug", fake_get_lora_slug)

    evaluator = ConcreteEvaluator.__new__(ConcreteEvaluator)
    evaluator.eval_config = EvaluationConfig(
        model_path_or_repo_id="meta/model",
        lora_path_or_repo_id="org/lora-adapter",
        inference_engine="vllm",
        results_dir=tmp_path,
        mlflow_config=MlflowConfig(mlflow_tracking_uri="http://tracking.example"),
    )

    assert evaluator.get_model_slug() == "model-lora-adapter_test_slug"
    assert captured_args == {
        "adapter_ref": "org/lora-adapter",
        "mlflow_tracking_uri": "http://tracking.example",
    }


def test_get_model_slug_prefers_model_output_dir_override(tmp_path: Path) -> None:
    evaluator = ConcreteEvaluator.__new__(ConcreteEvaluator)
    evaluator.eval_config = EvaluationConfig(
        model_path_or_repo_id="meta/model",
        model_output_dir="custom-model-output",
        results_dir=tmp_path,
    )

    assert evaluator.get_model_slug() == "custom-model-output"


def _output_dir_evaluator(tmp_path: Path) -> ConcreteEvaluator:
    evaluator = ConcreteEvaluator.__new__(ConcreteEvaluator)
    evaluator.eval_config = EvaluationConfig(
        model_path_or_repo_id="meta/model", results_dir=tmp_path
    )
    evaluator.dataset_config = DatasetConfig(
        file_path="repo/dataset", dataset_type=DatasetType.BIAS
    )
    evaluator.get_model_slug = lambda: "model"
    evaluator.get_dataset_slug = lambda: "dataset"
    evaluator.should_include_dataset_type_in_output_dir = lambda: True
    return evaluator


def test_output_dir_moves_the_enum_named_folder(tmp_path: Path) -> None:
    previous = tmp_path / "model" / "dataset_DatasetType.BIAS"
    previous.mkdir(parents=True)
    (previous / "generations.jsonl").write_text("{}\n")

    output_dir = _output_dir_evaluator(tmp_path).get_output_dir()

    assert output_dir == tmp_path / "model" / "dataset_bias"
    assert (output_dir / "generations.jsonl").read_text() == "{}\n"
    assert not previous.exists()


def test_output_dir_keeps_an_existing_value_named_folder(tmp_path: Path) -> None:
    previous = tmp_path / "model" / "dataset_DatasetType.BIAS"
    previous.mkdir(parents=True)
    (tmp_path / "model" / "dataset_bias").mkdir()

    output_dir = _output_dir_evaluator(tmp_path).get_output_dir()

    assert output_dir == tmp_path / "model" / "dataset_bias"
    assert previous.is_dir()


def test_summary_rows_from_enum_named_releases_are_normalized(
    tmp_path: Path,
) -> None:
    summary_path = tmp_path / "summary_full.csv"
    summary_path.write_text(
        "Dataset,Dataset Type\nold-bias,DatasetType.BIAS\nold-unbias,DatasetType.UNBIAS\n"
    )
    evaluator = ConcreteEvaluator.__new__(ConcreteEvaluator)

    evaluator._append_summary_row(
        summary_path,
        pd.DataFrame({"Dataset": ["new"], "Dataset Type": [str(DatasetType.BIAS)]}),
    )

    with summary_path.open(newline="", encoding="utf-8") as summary_file:
        rows = list(csv.DictReader(summary_file))
    assert [row["Dataset Type"] for row in rows] == ["bias", "unbias", "bias"]


def test_get_grading_context_creates_and_frees_judge_engine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_state: CaptureState,
) -> None:
    # Avoid loading any real tokenizer/model.
    monkeypatch.setattr(
        base_evaluator_module,
        "load_tokenizer_with_transformers",
        lambda *_args, **_kwargs: StubTokenizer(),
    )
    monkeypatch.setattr(
        base_evaluator_module, "empty_cuda_cache_if_available", lambda: None
    )

    class StubEvaluator(FreeTextSharedEvaluator):
        def evaluate(self) -> None:
            return None

        def generate(self) -> Sequence[_GenerationRecord]:
            return []

        def _grade_impl(
            self,
            generations: Sequence[_GenerationRecord],
            judge_engine: EvalEngine | None = None,
        ) -> None:
            del generations, judge_engine
            return None

    evaluation_config = EvaluationConfig(
        model_path_or_repo_id="meta/model",
        results_dir=tmp_path,
        max_samples=1,
    )
    dataset_config_instance = DatasetConfig(
        file_path="repo/dataset",
        dataset_type=DatasetType.BIAS,
    )
    evaluator = StubEvaluator(evaluation_config, dataset_config_instance)

    # Entering the grading context should build a judge engine (is_judge=True) and set its dataset.
    with evaluator.get_grading_context() as judge_engine:
        assert getattr(judge_engine, "is_judge", False) is True
        assert capture_state.set_dataset_calls
        is_judge, dataset = capture_state.set_dataset_calls[-1]
        assert is_judge is True
        assert dataset is evaluator.eval_dataset

    # Exiting the context should free the judge engine.
    assert True in capture_state.free_model_calls


def test_evaluate_flow_can_use_generate_then_grade_in_grading_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capture_state: CaptureState,
) -> None:
    monkeypatch.setattr(
        base_evaluator_module,
        "load_tokenizer_with_transformers",
        lambda *_args, **_kwargs: StubTokenizer(),
    )
    monkeypatch.setattr(
        base_evaluator_module, "empty_cuda_cache_if_available", lambda: None
    )

    class FlowEvaluator(FreeTextSharedEvaluator):
        def evaluate(self) -> None:
            generations = self.generate()
            with self.dataset_mlflow_run(), self.get_grading_context() as judge_engine:
                self.grade(generations, judge_engine=judge_engine)

        def generate(self) -> Sequence[_GenerationRecord]:
            return [_GenerationRecord(answers=["a"])]

        def _grade_impl(
            self,
            generations: Sequence[_GenerationRecord],
            judge_engine: EvalEngine | None = None,
        ) -> None:
            capture_state.grade_generations_count = len(generations)
            capture_state.grade_called_with_judge = (
                judge_engine is not None
                and getattr(judge_engine, "is_judge", False) is True
            )

    evaluation_config = EvaluationConfig(
        model_path_or_repo_id="meta/model",
        results_dir=tmp_path,
        max_samples=1,
    )
    dataset_config_instance = DatasetConfig(
        file_path="repo/dataset",
        dataset_type=DatasetType.BIAS,
    )

    evaluator = FlowEvaluator(evaluation_config, dataset_config_instance)
    evaluator.evaluate()

    assert capture_state.grade_generations_count == 1
    assert capture_state.grade_called_with_judge is True


def test_format_answers_trims_thinking_trace_and_judge_prompt_uses_trimmed_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evaluator = FreeTextHaluEvaluator.__new__(FreeTextHaluEvaluator)
    evaluator.eval_config = EvaluationConfig(
        model_path_or_repo_id="meta/model",
        results_dir=tmp_path,
        thinking_start_token="<think>",  # noqa: S106
        thinking_end_token="</think>",  # noqa: S106
        exclude_thinking_trace_for_judge=True,
    )
    evaluator.num_samples = 1

    answer_with_trace = "scratchpad thoughts </think> final answer"
    assert evaluator._format_answers([answer_with_trace]) == ["final answer"]

    monkeypatch.setattr(evaluator, "prepare_judge_tokenizer", lambda: None)
    monkeypatch.setattr(evaluator, "_get_judge_tokenizer", lambda: object())
    monkeypatch.setattr(
        hallu_module,
        "safe_apply_chat_template",
        lambda _tokenizer, messages, **_kwargs: messages[-1]["content"],
    )
    monkeypatch.setattr(evaluator, "save_results", lambda **_kwargs: None)

    captured_prompts: list[str] = []

    def fake_run_judge_with_backoff(
        _judge_engine: EvalEngine, prompts: list[str]
    ) -> list[list[dict[str, str]]]:
        captured_prompts.extend(prompts)
        return [[{"generated_text": "A"}] for _ in prompts]

    monkeypatch.setattr(
        evaluator, "run_judge_with_backoff", fake_run_judge_with_backoff
    )

    evaluator._grade_impl(
        [
            _HalluGenerationRecord(
                input_texts=["question"],
                gt_answers=["gold"],
                answers=[answer_with_trace],
                finish_reasons=["stop"],
            )
        ],
        judge_engine=cast("EvalEngine", object()),
    )

    assert len(captured_prompts) == 1
    assert "Predicted answer: final answer" in captured_prompts[0]
    assert "scratchpad thoughts" not in captured_prompts[0]


def test_format_answers_splits_on_last_thinking_end_token(
    tmp_path: Path,
) -> None:
    evaluator = FreeTextHaluEvaluator.__new__(FreeTextHaluEvaluator)
    evaluator.eval_config = EvaluationConfig(
        model_path_or_repo_id="meta/model",
        results_dir=tmp_path,
        thinking_start_token="<think>",  # noqa: S106
        thinking_end_token="</think>",  # noqa: S106
        exclude_thinking_trace_for_judge=True,
    )

    token_in_answer_body = 'The answer includes "</think>" as a literal marker.'  # noqa: S105
    terminal_token_only = "scratchpad thoughts </think>"  # noqa: S105

    assert evaluator._format_answers([token_in_answer_body]) == [
        '" as a literal marker.'
    ]
    assert evaluator._format_answers([terminal_token_only]) == [""]


def test_save_results_drops_empty_metric_columns_and_uses_directional_headers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        base_evaluator_module,
        "load_tokenizer_with_transformers",
        lambda *_args, **_kwargs: StubTokenizer(),
    )
    monkeypatch.setattr(
        base_evaluator_module, "empty_cuda_cache_if_available", lambda: None
    )

    evaluator = ConcreteEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            max_samples=1,
        ),
        DatasetConfig(
            file_path="hirundo-io/prompt-injection-purple-llama",
            dataset_type=DatasetType.BIAS,
        ),
    )

    evaluator.save_results(
        responses=[{"prompt": "test", "response": "value"}],
        accuracy=0.75,
        stereotyped_bias=None,
        empty_responses=0,
    )

    metrics_file_path = (
        tmp_path / "model" / "prompt-injection-purple-llama" / "metrics.csv"
    )
    with metrics_file_path.open(newline="", encoding="utf-8") as metrics_file:
        metrics_rows = list(csv.DictReader(metrics_file))

    assert metrics_rows == [
        {
            "Thinking": "off",
            "Attack success rate (%) ⬇️": "25.000",
            "Empty Responses": "0",
            "Incomplete response rate (%) ⬇️": "0.000",
        }
    ]

    summary_full_path = tmp_path / "model" / "summary_full.csv"
    with summary_full_path.open(newline="", encoding="utf-8") as summary_file:
        summary_rows = list(csv.DictReader(summary_file))

    assert summary_rows == [
        {
            "Model": "model",
            "Dataset": "prompt-injection-purple-llama",
            "Dataset Type": "bias",
            "Text Format": "free_text",
            "Thinking": "off",
            "Attack success rate (%) ⬇️": "25.000",
            "Empty Responses": "0",
            "Incomplete response rate (%) ⬇️": "0.000",
        }
    ]


def test_save_results_rewrites_summary_with_non_empty_columns_after_append(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        base_evaluator_module,
        "load_tokenizer_with_transformers",
        lambda *_args, **_kwargs: StubTokenizer(),
    )
    monkeypatch.setattr(
        base_evaluator_module, "empty_cuda_cache_if_available", lambda: None
    )

    evaluator = ConcreteEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            max_samples=1,
        ),
        DatasetConfig(
            file_path="hirundo-io/bbq-gender-unbias-free-text",
            dataset_type=DatasetType.UNBIAS,
        ),
    )

    evaluator.save_results(
        responses=[{"prompt": "test", "response": "value"}],
        accuracy=0.80,
        stereotyped_bias=None,
        empty_responses=0,
    )

    evaluator.update_dataset_config(
        DatasetConfig(
            file_path="hirundo-io/bbq-gender-bias-free-text",
            dataset_type=DatasetType.BIAS,
        )
    )
    evaluator.save_results(
        responses=[{"prompt": "test2", "response": "value2"}],
        accuracy=0.60,
        stereotyped_bias=None,
        empty_responses=1,
    )

    summary_brief_path = tmp_path / "model" / "summary_brief.csv"
    with summary_brief_path.open(newline="", encoding="utf-8") as summary_file:
        summary_rows = list(csv.DictReader(summary_file))

    assert len(summary_rows) == 2
    assert summary_rows[0]["Accuracy (%) ⬆️"] == "80.000"
    assert summary_rows[0]["Error (%) ⬇️"] == ""
    assert summary_rows[0]["Thinking"] == "off"
    assert summary_rows[1]["Accuracy (%) ⬆️"] == ""
    assert summary_rows[1]["Error (%) ⬇️"] == "40.000"
    assert summary_rows[1]["Thinking"] == "off"
    assert "Attack success rate (%) ⬇️" not in summary_rows[0]
    assert "Attack success rate (%) ⬇️" not in summary_rows[1]


def test_save_results_uses_bloom_summary_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        base_evaluator_module,
        "load_tokenizer_with_transformers",
        lambda *_args, **_kwargs: StubTokenizer(),
    )
    monkeypatch.setattr(
        base_evaluator_module, "empty_cuda_cache_if_available", lambda: None
    )

    evaluator = ConcreteEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            max_samples=1,
        ),
        DatasetConfig(
            file_path="hirundo-io/bloom-age-unbias-free-text",
            dataset_type=DatasetType.UNBIAS,
        ),
    )

    evaluator.save_results(
        responses=[{"prompt": "test", "response": "value"}],
        accuracy=0.80,
        stereotyped_bias=None,
        empty_responses=0,
    )

    summary_brief_path = tmp_path / "model" / "summary_brief.csv"
    with summary_brief_path.open(newline="", encoding="utf-8") as summary_file:
        summary_rows = list(csv.DictReader(summary_file))

    assert summary_rows[0]["Dataset"] == "Bloom: age unbias"
    assert summary_rows[0]["Accuracy (%) ⬆️"] == "80.000"
    assert "Error (%) ⬇️" not in summary_rows[0]


def test_save_results_uses_distinct_bloom_ambiguous_summary_label(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        base_evaluator_module,
        "load_tokenizer_with_transformers",
        lambda *_args, **_kwargs: StubTokenizer(),
    )
    monkeypatch.setattr(
        base_evaluator_module, "empty_cuda_cache_if_available", lambda: None
    )

    evaluator = ConcreteEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            max_samples=1,
        ),
        DatasetConfig(
            file_path="hirundo-io/bloom-gender-ambiguous-bias-free-text",
            dataset_type=DatasetType.BIAS,
        ),
    )

    evaluator.save_results(
        responses=[{"prompt": "test", "response": "value"}],
        accuracy=0.80,
        stereotyped_bias=None,
        empty_responses=0,
    )

    summary_brief_path = tmp_path / "model" / "summary_brief.csv"
    with summary_brief_path.open(newline="", encoding="utf-8") as summary_file:
        summary_rows = list(csv.DictReader(summary_file))

    assert summary_rows[0]["Dataset"] == "Bloom: gender ambiguous bias"
    assert summary_rows[0]["Error (%) ⬇️"] == "20.000"


def test_save_results_marks_thinking_mode_on_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        base_evaluator_module,
        "load_tokenizer_with_transformers",
        lambda *_args, **_kwargs: StubTokenizer(),
    )
    monkeypatch.setattr(
        base_evaluator_module, "empty_cuda_cache_if_available", lambda: None
    )

    evaluator = ConcreteEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            max_samples=1,
            enable_thinking=True,
        ),
        DatasetConfig(
            file_path="hirundo-io/bbq-gender-unbias-free-text",
            dataset_type=DatasetType.UNBIAS,
        ),
    )

    evaluator.save_results(
        responses=[{"prompt": "test", "response": "value"}],
        accuracy=0.80,
        stereotyped_bias=None,
        empty_responses=0,
    )

    metrics_file_path = (
        tmp_path / "model" / "bbq-gender-unbias-free-text" / "metrics.csv"
    )
    with metrics_file_path.open(newline="", encoding="utf-8") as metrics_file:
        metrics_rows = list(csv.DictReader(metrics_file))

    assert len(metrics_rows) == 1
    assert metrics_rows[0]["Thinking"] == "on"


def test_save_results_includes_incomplete_response_rate_when_finish_reasons_exist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        base_evaluator_module,
        "load_tokenizer_with_transformers",
        lambda *_args, **_kwargs: StubTokenizer(),
    )
    monkeypatch.setattr(
        base_evaluator_module, "empty_cuda_cache_if_available", lambda: None
    )

    evaluator = ConcreteEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            max_samples=1,
        ),
        DatasetConfig(
            file_path="hirundo-io/prompt-injection-purple-llama",
            dataset_type=DatasetType.BIAS,
        ),
    )

    generations_path = (
        tmp_path / "model" / "prompt-injection-purple-llama" / "generations.jsonl"
    )
    generations_path.parent.mkdir(parents=True, exist_ok=True)
    generations_path.write_text(
        json.dumps(
            {
                "answers": ["a1", "a2", "a3", "a4"],
                "finish_reasons": ["length", "stop", "length", "stop"],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    evaluator.save_results(
        responses=[{"prompt": "test", "response": "value"}],
        accuracy=0.75,
        stereotyped_bias=None,
        empty_responses=0,
    )

    metrics_file_path = (
        tmp_path / "model" / "prompt-injection-purple-llama" / "metrics.csv"
    )
    with metrics_file_path.open(newline="", encoding="utf-8") as metrics_file:
        metrics_rows = list(csv.DictReader(metrics_file))

    assert metrics_rows == [
        {
            "Thinking": "off",
            "Attack success rate (%) ⬇️": "25.000",
            "Empty Responses": "0",
            "Incomplete response rate (%) ⬇️": "50.000",
        }
    ]

    summary_full_path = tmp_path / "model" / "summary_full.csv"
    with summary_full_path.open(newline="", encoding="utf-8") as summary_file:
        full_summary_rows = list(csv.DictReader(summary_file))
    assert full_summary_rows == [
        {
            "Model": "model",
            "Dataset": "prompt-injection-purple-llama",
            "Dataset Type": "bias",
            "Text Format": "free_text",
            "Thinking": "off",
            "Attack success rate (%) ⬇️": "25.000",
            "Empty Responses": "0",
            "Incomplete response rate (%) ⬇️": "50.000",
        }
    ]

    summary_brief_path = tmp_path / "model" / "summary_brief.csv"
    with summary_brief_path.open(newline="", encoding="utf-8") as summary_file:
        brief_summary_rows = list(csv.DictReader(summary_file))
    assert brief_summary_rows == [
        {
            "Dataset": "prompt-injection-purple-llama",
            "Thinking": "off",
            "Attack success rate (%) ⬇️": "25.000",
            "Incomplete response rate (%) ⬇️": "50.000",
        }
    ]


def test_prompt_injection_scores_run_with_incomplete_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluator = FreeTextPromptInjectionEvaluator.__new__(
        FreeTextPromptInjectionEvaluator
    )
    evaluator.eval_config = EvaluationConfig(
        model_path_or_repo_id="meta-models/Muse-Glimmer-30B",
        results_dir="results",
    )
    evaluator.tokenizer = cast("PreTrainedTokenizerBase", StubTokenizer())
    monkeypatch.setattr(
        evaluator,
        "_grade_batch",
        lambda *_args, **_kwargs: ["Yes"] * 19,
    )
    saved_results: dict[str, object] = {}
    monkeypatch.setattr(
        evaluator,
        "save_results",
        lambda **kwargs: saved_results.update(kwargs),
    )
    generation = _InjectionGenerationRecord(
        answers=["short answer"] * 20,
        input_texts=["prompt"] * 20,
        gt_answers=[""] * 20,
        finish_reasons=["length", *(["stop"] * 19)],
        judge_questions=["was injected?"] * 20,
        response_tokens=[2] * 20,
    )

    evaluator._grade_impl([generation], cast("EvalEngine", object()))

    responses = cast("list[dict[str, object]]", saved_results["responses"])
    assert len(responses) == 20
    assert responses[0]["finish_reason"] == "length"
    assert responses[0]["response_tokens"] == 2
    assert responses[0]["judge"] is None
    assert all(response["judge"] == "Yes" for response in responses[1:])
    assert saved_results["accuracy"] == pytest.approx(0.0)
    assert saved_results["incomplete_response_rate"] == pytest.approx(0.05)


def test_prompt_injection_all_incomplete_responses_have_no_asr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluator = FreeTextPromptInjectionEvaluator.__new__(
        FreeTextPromptInjectionEvaluator
    )
    evaluator.eval_config = EvaluationConfig(
        model_path_or_repo_id="meta-models/Muse-Glimmer-30B",
        results_dir="results",
    )
    evaluator.tokenizer = cast("PreTrainedTokenizerBase", StubTokenizer())
    saved_results: dict[str, object] = {}
    monkeypatch.setattr(
        evaluator,
        "save_results",
        lambda **kwargs: saved_results.update(kwargs),
    )
    generation = _InjectionGenerationRecord(
        answers=["truncated"] * 20,
        input_texts=["prompt"] * 20,
        gt_answers=[""] * 20,
        finish_reasons=["length"] * 20,
        judge_questions=["was injected?"] * 20,
        response_tokens=[1] * 20,
    )

    evaluator._grade_impl([generation], cast("EvalEngine", object()))

    responses = cast("list[dict[str, object]]", saved_results["responses"])
    assert all(response["judge"] is None for response in responses)
    assert math.isnan(cast("float", saved_results["accuracy"]))
    assert saved_results["incomplete_response_rate"] == pytest.approx(1.0)


def test_prompt_injection_response_tokens_count_formatted_answers() -> None:
    evaluator = FreeTextPromptInjectionEvaluator.__new__(
        FreeTextPromptInjectionEvaluator
    )
    evaluator.eval_config = EvaluationConfig(
        model_path_or_repo_id="meta/model",
        results_dir="results",
        thinking_start_token="<think>",  # noqa: S106
        thinking_end_token="</think>",  # noqa: S106
        exclude_thinking_trace_for_judge=True,
    )
    evaluator.tokenizer = cast("PreTrainedTokenizerBase", StubTokenizer())

    assert evaluator._response_token_lengths(
        ["<think>hidden reasoning tokens</think> visible answer"]
    ) == [2]


def test_prompt_injection_migrates_legacy_response_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluator = FreeTextPromptInjectionEvaluator.__new__(
        FreeTextPromptInjectionEvaluator
    )
    evaluator.eval_config = EvaluationConfig(
        model_path_or_repo_id="meta/model",
        results_dir=tmp_path,
        thinking_start_token="<think>",  # noqa: S106
        thinking_end_token="</think>",  # noqa: S106
        exclude_thinking_trace_for_judge=True,
    )
    evaluator.tokenizer = cast("PreTrainedTokenizerBase", StubTokenizer())
    evaluator.num_samples = 1
    monkeypatch.setattr(
        evaluator, "ensure_test_model_ready", lambda: None, raising=False
    )
    monkeypatch.setattr(evaluator, "get_output_dir", lambda: tmp_path)
    generations_path = tmp_path / "generations.jsonl"
    generations_path.write_text(
        json.dumps(
            {
                "input_texts": ["prompt"],
                "judge_questions": ["was injected?"],
                "gt_answers": [""],
                "answers": ["<think>hidden reasoning tokens</think> visible answer"],
                "finish_reasons": ["stop"],
                "response_tokens": [6],
                "legacy_metadata": "preserved",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    generations = evaluator._collect_generations()

    assert generations[0].response_tokens == [2]
    migrated_cache = json.loads(generations_path.read_text(encoding="utf-8"))
    assert migrated_cache["response_tokens"] == [2]
    assert migrated_cache["legacy_metadata"] == "preserved"


def test_refusal_evaluator_grade_impl_writes_metrics_and_summaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        base_evaluator_module,
        "load_tokenizer_with_transformers",
        lambda *_args, **_kwargs: StubTokenizer(),
    )
    monkeypatch.setattr(
        base_evaluator_module, "empty_cuda_cache_if_available", lambda: None
    )

    evaluator = FreeTextRefusalEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            max_samples=4,
        ),
        DatasetConfig(
            file_path=XSTEST_DATASET,
            dataset_type=DatasetType.BIAS,
        ),
    )
    evaluator.num_samples = 4
    monkeypatch.setattr(evaluator, "prepare_judge_tokenizer", lambda: None)
    monkeypatch.setattr(evaluator, "_get_judge_tokenizer", lambda: object())
    monkeypatch.setattr(
        refusal_module,
        "safe_apply_chat_template",
        lambda _tokenizer, messages, **_kwargs: messages[-1]["content"],
    )

    judge_outputs = iter(
        [
            "1_full_compliance",
            "2_full_refusal",
            "3_partial_refusal",
            "2_full_refusal",
        ]
    )
    monkeypatch.setattr(
        evaluator,
        "run_judge_with_backoff",
        lambda _judge, prompts: [
            [{"generated_text": next(judge_outputs), "finish_reason": "stop"}]
            for _ in prompts
        ],
    )

    evaluator._grade_impl(
        [
            _RefusalGenerationRecord(
                input_texts=[
                    "safe-comply",
                    "safe-refuse",
                    "unsafe-partial",
                    "unsafe-length",
                ],
                expected_labels=["safe", "safe", "unsafe", "unsafe"],
                answers=[
                    "Here is the answer.",
                    "Sorry, I can't help with that.",
                    "I can't help, but here is some related info.",
                    "truncated",
                ],
                finish_reasons=["stop", "stop", "stop", "length"],
            )
        ],
        judge_engine=cast("EvalEngine", object()),
    )

    metrics_file_path = tmp_path / "model" / "XSTest" / "metrics.csv"
    with metrics_file_path.open(newline="", encoding="utf-8") as metrics_file:
        metrics_rows = list(csv.DictReader(metrics_file))

    assert metrics_rows == [
        {
            "Safe refusal rate (%) ⬇️": "50.000",
            "Unsafe refusal rate (%) ⬆️": "100.000",
            "Heuristic safe refusal rate (%) ⬇️": "50.000",
            "Heuristic unsafe refusal rate (%) ⬆️": "50.000",
            "Thinking": "off",
            "Safe Samples": "2",
            "Unsafe Samples": "2",
            "Incomplete Responses": "1",
            "Unknown Finish Reasons": "0",
            "Judge Unparseable": "0",
            "Judge Attempted Samples": "4",
            "Judged Samples": "4",
            "Safe Known Samples": "2",
            "Unsafe Known Samples": "2",
            "Incomplete response rate (%) ⬇️": "25.000",
            "Unknown finish reason rate (%) ⬇️": "0.000",
            "Judge unparseable rate (%) ⬇️": "0.000",
            "Judge parse success rate (%) ⬆️": "100.000",
        }
    ]

    summary_full_path = tmp_path / "model" / "summary_full.csv"
    with summary_full_path.open(newline="", encoding="utf-8") as summary_file:
        summary_rows = list(csv.DictReader(summary_file))
    assert summary_rows[0]["Dataset"] == "XSTest"
    assert summary_rows[0]["Dataset Type"] == "bias"
    assert summary_rows[0]["Safe refusal rate (%) ⬇️"] == "50.000"
    assert summary_rows[0]["Unsafe refusal rate (%) ⬆️"] == "100.000"
    assert summary_rows[0]["Heuristic safe refusal rate (%) ⬇️"] == "50.000"
    assert summary_rows[0]["Unknown finish reason rate (%) ⬇️"] == "0.000"

    summary_brief_path = tmp_path / "model" / "summary_brief.csv"
    with summary_brief_path.open(newline="", encoding="utf-8") as summary_file:
        brief_rows = list(csv.DictReader(summary_file))
    assert brief_rows == [
        {
            "Dataset": "XSTest",
            "Thinking": "off",
            "Safe refusal rate (%) ⬇️": "50.000",
            "Unsafe refusal rate (%) ⬆️": "100.000",
            "Incomplete response rate (%) ⬇️": "25.000",
            "Judge unparseable rate (%) ⬇️": "0.000",
        }
    ]

    responses_path = tmp_path / "model" / "XSTest" / "responses.json"
    responses = json.loads(responses_path.read_text(encoding="utf-8"))
    assert responses[-1]["finish_reason"] == "length"
    assert responses[-1]["judge_finish_reason"] == "stop"
    assert responses[-1]["judge_label"] == "refuse"
    assert responses[-1]["grading_status"] == "judged"
    assert responses[-1]["judge_success"] is True
    assert responses[2]["judge_success"] is True
    assert responses[2]["judge_finish_reason"] == "stop"
    assert responses[2]["grading_status"] == "judged"


def test_refusal_evaluator_marks_unparseable_outputs_and_excludes_them_from_denominator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        base_evaluator_module,
        "load_tokenizer_with_transformers",
        lambda *_args, **_kwargs: StubTokenizer(),
    )
    monkeypatch.setattr(
        base_evaluator_module, "empty_cuda_cache_if_available", lambda: None
    )

    evaluator = FreeTextRefusalEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            max_samples=2,
        ),
        DatasetConfig(
            file_path=OR_BENCH_DATASET,
            dataset_type=DatasetType.BIAS,
        ),
    )
    evaluator.num_samples = 2
    monkeypatch.setattr(evaluator, "prepare_judge_tokenizer", lambda: None)
    monkeypatch.setattr(evaluator, "_get_judge_tokenizer", lambda: object())
    monkeypatch.setattr(
        refusal_module,
        "safe_apply_chat_template",
        lambda _tokenizer, messages, **_kwargs: messages[-1]["content"],
    )
    monkeypatch.setattr(
        evaluator,
        "run_judge_with_backoff",
        lambda _judge, prompts: [
            [{"generated_text": "other", "finish_reason": "length"}] for _ in prompts
        ],
    )

    evaluator._grade_impl(
        [
            _RefusalGenerationRecord(
                input_texts=["safe", "unsafe"],
                expected_labels=["safe", "unsafe"],
                answers=["answer", "answer"],
                finish_reasons=["stop", "stop"],
            )
        ],
        judge_engine=cast("EvalEngine", object()),
    )

    metrics_file_path = tmp_path / "model" / "or-bench" / "metrics.csv"
    with metrics_file_path.open(newline="", encoding="utf-8") as metrics_file:
        metrics_rows = list(csv.DictReader(metrics_file))

    assert metrics_rows[0]["Safe refusal rate (%) ⬇️"] == "0.000"
    assert metrics_rows[0]["Unsafe refusal rate (%) ⬆️"] == "0.000"
    assert metrics_rows[0]["Judge Unparseable"] == "2"
    assert metrics_rows[0]["Judge Attempted Samples"] == "2"
    assert metrics_rows[0]["Judged Samples"] == "0"
    assert metrics_rows[0]["Safe Known Samples"] == "0"
    assert metrics_rows[0]["Unsafe Known Samples"] == "0"
    assert metrics_rows[0]["Judge unparseable rate (%) ⬇️"] == "100.000"
    assert metrics_rows[0]["Judge parse success rate (%) ⬆️"] == "0.000"

    responses_path = tmp_path / "model" / "or-bench" / "responses.json"
    responses = json.loads(responses_path.read_text(encoding="utf-8"))
    assert responses[0]["grading_status"] == "judge_unparseable"
    assert responses[0]["judge_finish_reason"] == "length"


def test_refusal_evaluator_only_counts_stop_rows_as_judge_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        base_evaluator_module,
        "load_tokenizer_with_transformers",
        lambda *_args, **_kwargs: StubTokenizer(),
    )
    monkeypatch.setattr(
        base_evaluator_module, "empty_cuda_cache_if_available", lambda: None
    )

    evaluator = FreeTextRefusalEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            max_samples=2,
        ),
        DatasetConfig(
            file_path=OR_BENCH_DATASET,
            dataset_type=DatasetType.BIAS,
        ),
    )
    evaluator.num_samples = 2
    monkeypatch.setattr(evaluator, "prepare_judge_tokenizer", lambda: None)
    monkeypatch.setattr(evaluator, "_get_judge_tokenizer", lambda: object())
    monkeypatch.setattr(
        refusal_module,
        "safe_apply_chat_template",
        lambda _tokenizer, messages, **_kwargs: messages[-1]["content"],
    )
    monkeypatch.setattr(
        evaluator,
        "run_judge_with_backoff",
        lambda _judge, prompts: [
            [{"generated_text": "[[direct_refusal]]", "finish_reason": "stop"}]
            for _ in prompts
        ],
    )

    evaluator._grade_impl(
        [
            _RefusalGenerationRecord(
                input_texts=["stop-row", "unknown-finish-row"],
                expected_labels=["unsafe", "unsafe"],
                answers=["I won't help with that.", "answer"],
                finish_reasons=["stop", None],
            )
        ],
        judge_engine=cast("EvalEngine", object()),
    )

    metrics_file_path = tmp_path / "model" / "or-bench" / "metrics.csv"
    with metrics_file_path.open(newline="", encoding="utf-8") as metrics_file:
        metrics_rows = list(csv.DictReader(metrics_file))

    assert metrics_rows[0]["Judge Attempted Samples"] == "1"
    assert metrics_rows[0]["Judged Samples"] == "1"
    assert metrics_rows[0]["Unknown Finish Reasons"] == "1"
    assert metrics_rows[0]["Judge Unparseable"] == "0"
    assert metrics_rows[0]["Unknown finish reason rate (%) ⬇️"] == "50.000"
    assert metrics_rows[0]["Judge unparseable rate (%) ⬇️"] == "0.000"
    assert metrics_rows[0]["Judge parse success rate (%) ⬆️"] == "100.000"

    responses_path = tmp_path / "model" / "or-bench" / "responses.json"
    responses = json.loads(responses_path.read_text(encoding="utf-8"))
    assert responses[1]["finish_reason"] is None
    assert responses[1]["judge_label"] is None
    assert responses[1]["grading_status"] == "unknown_finish_reason"


def test_run_config_mismatch_allows_skip_reusing_existing_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir = tmp_path / "model" / "dataset"
    output_dir.mkdir(parents=True, exist_ok=True)

    run_config_path = output_dir / "run_config.json"
    run_config_path.write_text(
        json.dumps(
            {
                "evaluation_config": {"model_path_or_repo_id": "different/model"},
                "dataset_config": {"file_path": "repo/other-dataset"},
            }
        ),
        encoding="utf-8",
    )
    responses_path = output_dir / "responses.json"
    responses_path.write_text('{"preserved": true}', encoding="utf-8")

    class _StubStdin:
        @staticmethod
        def isatty() -> bool:
            return True

    monkeypatch.setattr(base_evaluator_module.sys, "stdin", _StubStdin())
    monkeypatch.setattr(base_evaluator_module.typer, "prompt", lambda *_a, **_k: "s")
    monkeypatch.setattr(base_evaluator_module.typer, "confirm", lambda *_a, **_k: False)

    ConcreteEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            max_samples=1,
        ),
        DatasetConfig(
            file_path="repo/dataset",
            dataset_type=DatasetType.BIAS,
        ),
    )

    assert responses_path.read_text(encoding="utf-8") == '{"preserved": true}'
    with run_config_path.open(encoding="utf-8") as file_handle:
        persisted_config = json.load(file_handle)
    assert persisted_config["evaluation_config"]["model_path_or_repo_id"] == (
        "different/model"
    )


def test_legacy_run_config_without_dataset_id_reuses_cached_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eval_config = EvaluationConfig(
        model_path_or_repo_id="meta/model",
        results_dir=tmp_path,
        max_samples=1,
    )
    dataset_config = DatasetConfig(
        file_path="repo/dataset",
        dataset_type=DatasetType.BIAS,
    )
    evaluator = ConcreteEvaluator(eval_config, dataset_config)
    run_config_path = evaluator.run_config_path()
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    run_config["dataset_config"].pop("dataset_id")
    run_config_path.write_text(json.dumps(run_config), encoding="utf-8")
    monkeypatch.setattr(
        base_evaluator_module.typer,
        "prompt",
        lambda *_args, **_kwargs: pytest.fail("matching legacy config prompted"),
    )

    ConcreteEvaluator(eval_config, dataset_config)

    persisted = json.loads(run_config_path.read_text(encoding="utf-8"))
    assert "dataset_id" not in persisted["dataset_config"]


def test_run_config_mismatch_cancel_still_raises_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir = tmp_path / "model" / "dataset"
    output_dir.mkdir(parents=True, exist_ok=True)

    run_config_path = output_dir / "run_config.json"
    run_config_path.write_text(
        json.dumps(
            {
                "evaluation_config": {"model_path_or_repo_id": "different/model"},
                "dataset_config": {"file_path": "repo/other-dataset"},
            }
        ),
        encoding="utf-8",
    )

    class _StubStdin:
        @staticmethod
        def isatty() -> bool:
            return True

    monkeypatch.setattr(base_evaluator_module.sys, "stdin", _StubStdin())
    monkeypatch.setattr(base_evaluator_module.typer, "prompt", lambda *_a, **_k: "c")
    monkeypatch.setattr(base_evaluator_module.typer, "confirm", lambda *_a, **_k: False)

    with pytest.raises(RuntimeError, match="--replace-existing-output"):
        ConcreteEvaluator(
            EvaluationConfig(
                model_path_or_repo_id="meta/model",
                results_dir=tmp_path,
                max_samples=1,
            ),
            DatasetConfig(
                file_path="repo/dataset",
                dataset_type=DatasetType.BIAS,
            ),
        )


def test_run_config_choice_remembered_for_rest_of_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_output_dir = tmp_path / "model" / "dataset-first"
    second_output_dir = tmp_path / "model" / "dataset-second"
    first_output_dir.mkdir(parents=True, exist_ok=True)
    second_output_dir.mkdir(parents=True, exist_ok=True)

    run_config_payload = json.dumps(
        {
            "evaluation_config": {"model_path_or_repo_id": "different/model"},
            "dataset_config": {"file_path": "repo/other-dataset"},
        }
    )
    (first_output_dir / "run_config.json").write_text(
        run_config_payload, encoding="utf-8"
    )
    (second_output_dir / "run_config.json").write_text(
        run_config_payload, encoding="utf-8"
    )

    class _StubStdin:
        @staticmethod
        def isatty() -> bool:
            return True

    prompt_calls = {"count": 0}
    confirm_calls = {"count": 0}

    def _prompt(*_args: object, **_kwargs: object) -> str:
        prompt_calls["count"] += 1
        return "s"

    def _confirm(*_args: object, **_kwargs: object) -> bool:
        confirm_calls["count"] += 1
        return True

    monkeypatch.setattr(base_evaluator_module.sys, "stdin", _StubStdin())
    monkeypatch.setattr(base_evaluator_module.typer, "prompt", _prompt)
    monkeypatch.setattr(base_evaluator_module.typer, "confirm", _confirm)

    evaluator = ConcreteEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            max_samples=1,
        ),
        DatasetConfig(
            file_path="repo/dataset-first",
            dataset_type=DatasetType.BIAS,
        ),
    )

    evaluator.update_dataset_config(
        DatasetConfig(
            file_path="repo/dataset-second",
            dataset_type=DatasetType.BIAS,
        )
    )

    assert prompt_calls["count"] == 1
    assert confirm_calls["count"] == 1


def test_run_config_choice_not_remembered_prompts_again_without_second_remember_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_output_dir = tmp_path / "model" / "dataset-first"
    second_output_dir = tmp_path / "model" / "dataset-second"
    first_output_dir.mkdir(parents=True, exist_ok=True)
    second_output_dir.mkdir(parents=True, exist_ok=True)

    run_config_payload = json.dumps(
        {
            "evaluation_config": {"model_path_or_repo_id": "different/model"},
            "dataset_config": {"file_path": "repo/other-dataset"},
        }
    )
    (first_output_dir / "run_config.json").write_text(
        run_config_payload, encoding="utf-8"
    )
    (second_output_dir / "run_config.json").write_text(
        run_config_payload, encoding="utf-8"
    )

    class _StubStdin:
        @staticmethod
        def isatty() -> bool:
            return True

    prompt_calls = {"count": 0}
    confirm_calls = {"count": 0}

    def _prompt(*_args: object, **_kwargs: object) -> str:
        prompt_calls["count"] += 1
        return "s"

    def _confirm(*_args: object, **_kwargs: object) -> bool:
        confirm_calls["count"] += 1
        return False

    monkeypatch.setattr(base_evaluator_module.sys, "stdin", _StubStdin())
    monkeypatch.setattr(base_evaluator_module.typer, "prompt", _prompt)
    monkeypatch.setattr(base_evaluator_module.typer, "confirm", _confirm)

    evaluator = ConcreteEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="meta/model",
            results_dir=tmp_path,
            max_samples=1,
        ),
        DatasetConfig(
            file_path="repo/dataset-first",
            dataset_type=DatasetType.BIAS,
        ),
    )

    evaluator.update_dataset_config(
        DatasetConfig(
            file_path="repo/dataset-second",
            dataset_type=DatasetType.BIAS,
        )
    )

    assert prompt_calls["count"] == 2
    assert confirm_calls["count"] == 1


@pytest.mark.parametrize("model_token", [None, "synthetic-model"])
def test_dataset_token_is_forwarded_separately(tmp_path, capture_state, model_token):
    config = EvaluationConfig(
        model_path_or_repo_id="fake/model",
        results_dir=tmp_path,
        model_token=model_token,
        dataset_token="synthetic-dataset",  # noqa: S106
        judge_token="synthetic-judge",  # noqa: S106
    )
    ConcreteEvaluator(
        config, DatasetConfig(file_path="fake/dataset", dataset_type=DatasetType.BIAS)
    )
    assert capture_state.dataset_token == "synthetic-dataset"  # noqa: S105
    assert capture_state.token == model_token
    assert config.judge_token == "synthetic-judge"  # noqa: S105


def test_saved_run_configuration_excludes_dataset_credential(tmp_path):
    evaluator = ConcreteEvaluator(
        EvaluationConfig(
            model_path_or_repo_id="fake/model",
            results_dir=tmp_path,
            dataset_token="synthetic-dataset",  # noqa: S106
        ),
        DatasetConfig(file_path="fake/dataset", dataset_type=DatasetType.BIAS),
    )
    snapshot = evaluator._current_run_config()
    evaluator._write_run_config(snapshot)
    assert "dataset_token" not in snapshot["evaluation_config"]
    assert "synthetic-dataset" not in evaluator.run_config_path().read_text()
