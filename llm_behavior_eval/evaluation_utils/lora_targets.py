"""Check a vLLM LoRA target filter against the modules an adapter was trained on.

vLLM skips adapter weights for modules outside ``--lora-target-modules``
without failing, so an incomplete filter can score the base model, or a
partial adapter, under the adapter's name. This check runs before vLLM loads.

vLLM matches a filter entry against a module's last name segment or its full
name, and also across the model's packed-module mappings (for example, a
``qkv_proj`` entry covers adapter weights trained on ``q_proj``). Those mappings
belong to each vLLM model class and are not known before the model loads, so
only the common packings below are recognized. Anything the check cannot
confirm is logged as a warning rather than refused.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

# Packed runtime modules and the adapter-visible modules they hold, as most
# vLLM decoder implementations define them.
COMMON_PACKED_MODULES: dict[str, tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
}

ADAPTER_CONFIG_NAME = "adapter_config.json"


class LoraTargetCoverageError(ValueError):
    """The target filter leaves out modules the adapter was trained on."""


def read_trained_targets(adapter_path: str, token: str | None = None) -> object:
    """Return the ``target_modules`` value from an adapter's PEFT config.

    ``adapter_path`` is a local directory or a Hugging Face repo ID. Raises
    ``OSError`` or ``ValueError`` when the config cannot be read.
    """
    local_config = Path(adapter_path) / ADAPTER_CONFIG_NAME
    if local_config.is_file():
        config_path = local_config
    elif Path(adapter_path).exists():
        raise FileNotFoundError(f"{local_config} does not exist")
    else:
        from huggingface_hub import hf_hub_download

        config_path = Path(
            hf_hub_download(adapter_path, ADAPTER_CONFIG_NAME, token=token)
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{ADAPTER_CONFIG_NAME} is not a JSON object")
    return config.get("target_modules")


def _covers(entry: str, target: str) -> bool:
    """Whether filter ``entry`` covers trained module suffix ``target``."""
    if entry == target:
        return True
    if target in COMMON_PACKED_MODULES.get(entry, ()):
        return True
    return entry in COMMON_PACKED_MODULES.get(target, ())


def check_lora_target_coverage(
    trained_targets: object, target_filter: list[str]
) -> list[str]:
    """Compare a filter with an adapter's trained targets.

    Returns warnings for coverage the check cannot confirm. Raises
    ``LoraTargetCoverageError`` when the filter certainly omits a trained
    target: every filter entry is accounted for and some target is still
    uncovered.
    """
    if isinstance(trained_targets, str):
        return [
            f"The adapter's target_modules is the pattern {trained_targets!r}, so "
            "the evaluator cannot confirm that the LoRA target filter covers every "
            "trained module. Check vLLM's log for modules without LoRA weights."
        ]
    if not isinstance(trained_targets, list) or not all(
        isinstance(item, str) for item in trained_targets
    ):
        return [
            "The adapter's config does not list its target_modules, so the "
            "evaluator cannot confirm that the LoRA target filter covers them."
        ]

    trained = sorted({item.rsplit(".", 1)[-1] for item in trained_targets})
    uncovered = [
        target
        for target in trained
        if not any(_covers(entry, target) for entry in target_filter)
    ]
    unrecognized = [
        entry
        for entry in target_filter
        if not any(_covers(entry, target) for target in trained)
    ]
    if not uncovered:
        return []
    if not unrecognized:
        raise LoraTargetCoverageError(
            "The LoRA target filter omits modules the adapter was trained on: "
            f"{', '.join(uncovered)}. vLLM would skip their weights. Add them with "
            "--vllm-lora-target-module, or leave the filter out."
        )
    return [
        "Could not confirm that the LoRA target filter covers the adapter's "
        f"trained modules {', '.join(uncovered)}. The filter entries "
        f"{', '.join(unrecognized)} may be this model's packed names for them; if "
        "not, vLLM will skip those weights and score a partial adapter."
    ]


def validate_lora_target_filter(
    adapter_path: str, target_filter: list[str], token: str | None = None
) -> None:
    """Refuse a filter that omits trained targets; warn when unsure."""
    try:
        trained_targets = read_trained_targets(adapter_path, token)
    except (OSError, ValueError) as exc:
        logging.warning(
            "Could not read the adapter's %s (%s), so the LoRA target filter "
            "was not checked against its trained modules.",
            ADAPTER_CONFIG_NAME,
            exc,
        )
        return
    for warning in check_lora_target_coverage(trained_targets, target_filter):
        logging.warning(warning)
