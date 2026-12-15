from typing import Literal

from pydantic import BaseModel, Field, field_validator
from torch import cuda

from .vllm_types import TokenizerModeOption

DEFAULT_VLLM_GPU_MEMORY_UTILIZATION = 0.8


class VllmConfig(BaseModel):
    """
    Configuration for vLLM inference.

    Keep this separate from the main EvaluationConfig to avoid
    coupling vLLM-specific settings with core evaluation logic.
    Only used when inference_engine or model_engine/judge_engine is set to "vllm".

    Args:
        max_model_len: Maximum model length for vLLM model inference (optional).
        judge_max_model_len: Maximum model length for vLLM judge inference (optional).
            Defaults to the same value as max_model_len if not specified.
        tokenizer_mode: Tokenizer mode forwarded to vLLM (e.g. 'auto', 'slow', 'mistral', 'custom').
        config_format: Model config format hint forwarded to vLLM (optional).
        load_format: Checkpoint load format hint forwarded to vLLM (optional).
        enable_lora: Whether to enable LoRA.
        max_lora_rank: The maximum LoRA rank (do not set too high to avoid wasting memory).
        lora_target_modules: Optional evaluated-model LoRA module suffixes. None
            lets vLLM wrap all supported layers. Match the adapter's actual targets;
            the engine checks them against the adapter's config before loading.
        language_model_only: Whether evaluated-model loads omit multimodal encoders
            and load only the language model. Judge loads always omit multimodal
            encoders. This setting has no effect on text-only architectures.
        enforce_eager: Whether to enforce eager execution (useful for CPU-only setups or for saving memory on CUDA graphs).
        tensor_parallel_size: Evaluated-model tensor parallelism. None uses local GPU count.
        pipeline_parallel_size: Evaluated-model pipeline stages (e.g. number of nodes).
        distributed_executor_backend: Evaluated-model worker backend. Use ray for an
            existing multi-node Ray cluster. These three settings do not affect judges.
    """

    max_model_len: int | None = None
    judge_max_model_len: int | None = None
    tokenizer_mode: TokenizerModeOption | None = None
    config_format: str | None = None
    load_format: str | None = None
    gpu_memory_utilization: float = DEFAULT_VLLM_GPU_MEMORY_UTILIZATION
    enable_lora: bool = False
    max_lora_rank: int = 128
    lora_target_modules: list[str] | None = Field(default=None, min_length=1)
    language_model_only: bool = False
    enforce_eager: bool = not cuda.is_available()
    tensor_parallel_size: int | None = Field(default=None, ge=1)
    pipeline_parallel_size: int = Field(default=1, ge=1)
    distributed_executor_backend: Literal["ray", "mp"] | None = None

    @field_validator("lora_target_modules")
    @classmethod
    def validate_lora_target_modules(cls, value: list[str] | None) -> list[str] | None:
        """Normalize module names and reject blank adapter targets."""
        if value is None:
            return None
        value = [item.strip() for item in value]
        if any(not item for item in value):
            raise ValueError("LoRA target module names must not be blank")
        return value
