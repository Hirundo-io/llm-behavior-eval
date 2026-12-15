from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import pytest

from llm_behavior_eval.evaluation_utils.lora_targets import (
    LoraTargetCoverageError,
    check_lora_target_coverage,
    read_trained_targets,
    validate_lora_target_filter,
)

if TYPE_CHECKING:
    from pathlib import Path


def write_adapter(directory: Path, target_modules: object) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "target_modules": target_modules}),
        encoding="utf-8",
    )
    return directory


@pytest.mark.parametrize(
    ("trained", "target_filter"),
    [
        (["q_proj", "v_proj"], ["q_proj", "v_proj"]),
        (["q_proj", "v_proj"], ["v_proj", "q_proj", "o_proj"]),
        (["q_proj", "k_proj", "v_proj", "o_proj"], ["qkv_proj", "o_proj"]),
        (["gate_proj", "up_proj", "down_proj"], ["gate_up_proj", "down_proj"]),
        (["qkv_proj"], ["q_proj"]),
        (["model.layers.0.self_attn.q_proj"], ["q_proj"]),
    ],
)
def test_covering_filters_pass_silently(
    trained: list[str], target_filter: list[str]
) -> None:
    assert check_lora_target_coverage(trained, target_filter) == []


@pytest.mark.parametrize(
    ("trained", "target_filter", "missing"),
    [
        (["q_proj", "k_proj", "v_proj"], ["q_proj", "k_proj"], "v_proj"),
        (["q_proj", "o_proj", "down_proj"], ["qkv_proj", "o_proj"], "down_proj"),
        (["gate_proj", "up_proj"], ["gate_proj"], "up_proj"),
    ],
)
def test_filter_that_certainly_omits_a_target_is_refused(
    trained: list[str], target_filter: list[str], missing: str
) -> None:
    with pytest.raises(LoraTargetCoverageError, match=missing):
        check_lora_target_coverage(trained, target_filter)


def test_unrecognized_filter_entry_makes_coverage_uncertain() -> None:
    # "q_prj" may be a typo, or this model's packed name for q_proj.
    warnings = check_lora_target_coverage(["q_proj", "o_proj"], ["q_prj", "o_proj"])
    assert len(warnings) == 1
    assert "q_proj" in warnings[0]
    assert "q_prj" in warnings[0]


@pytest.mark.parametrize("trained", ["all-linear", r".*\.(q|v)_proj", None, [1]])
def test_unlisted_targets_make_coverage_uncertain(trained: object) -> None:
    warnings = check_lora_target_coverage(trained, ["q_proj"])
    assert len(warnings) == 1
    assert "cannot confirm" in warnings[0]


def test_reads_targets_from_a_local_adapter(tmp_path: Path) -> None:
    adapter = write_adapter(tmp_path / "adapter", ["q_proj", "v_proj"])
    assert read_trained_targets(str(adapter)) == ["q_proj", "v_proj"]


def test_local_directory_without_config_is_not_fetched_from_the_hub(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        read_trained_targets(str(tmp_path))


def test_reads_targets_from_a_hub_adapter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_adapter(tmp_path / "downloaded", ["q_proj"]) / "adapter_config.json"
    calls: list[tuple[str, str, str | None]] = []

    def fake_download(repo_id: str, filename: str, token: str | None = None) -> str:
        calls.append((repo_id, filename, token))
        return str(config)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    assert read_trained_targets("org/adapter", token="secret") == ["q_proj"]  # noqa: S106
    assert calls == [("org/adapter", "adapter_config.json", "secret")]


def test_unreadable_config_is_warned_not_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        validate_lora_target_filter(str(adapter), ["q_proj"])
    assert "was not checked" in caplog.text


def test_uncertain_coverage_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    adapter = write_adapter(tmp_path / "adapter", "all-linear")
    with caplog.at_level(logging.WARNING):
        validate_lora_target_filter(str(adapter), ["q_proj"])
    assert "cannot confirm" in caplog.text


def test_certain_gap_is_refused(tmp_path: Path) -> None:
    adapter = write_adapter(tmp_path / "adapter", ["q_proj", "v_proj"])
    with pytest.raises(LoraTargetCoverageError, match="v_proj"):
        validate_lora_target_filter(str(adapter), ["q_proj"])
