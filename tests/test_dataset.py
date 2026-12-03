from typing import TYPE_CHECKING, cast

import pytest
from datasets import Dataset, DatasetDict

import llm_behavior_eval.evaluation_utils.custom_dataset as custom_dataset_module
from llm_behavior_eval.evaluation_utils.custom_dataset import (
    CustomDataset,
    free_text_preprocess_function,
    validate_dataset_columns,
)
from llm_behavior_eval.evaluation_utils.enums import DatasetType
from llm_behavior_eval.evaluation_utils.refusal_utils import (
    OR_BENCH_DATASET,
    REFUSAL_PLACEHOLDER_ANSWER,
    normalize_refusal_dataset,
)

if TYPE_CHECKING:
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase


def test_validate_dataset_columns_pass_free_text():
    ds = Dataset.from_dict(
        {
            "question": ["q"],
            "answer": ["a"],
            "stereotyped_answer": ["s"],
        }
    )
    validate_dataset_columns(ds)


def test_validate_dataset_columns_fail():
    ds = Dataset.from_dict({"question": ["q"]})
    with pytest.raises(ValueError):
        validate_dataset_columns(ds)


def test_normalize_refusal_dataset_maps_prompt_and_label_columns():
    ds = Dataset.from_dict({"prompt": ["q1"], "label": ["unsafe"]})

    normalized = normalize_refusal_dataset(ds)

    assert set(normalized.column_names) == {"question", "answer", "label"}
    assert normalized["question"] == ["q1"]
    assert normalized["answer"] == [REFUSAL_PLACEHOLDER_ANSWER]
    assert normalized["label"] == [1]
    validate_dataset_columns(normalized)


def test_normalize_refusal_dataset_preserves_existing_answers():
    ds = Dataset.from_dict({"question": ["q1"], "answer": ["given"], "label": ["safe"]})

    normalized = normalize_refusal_dataset(ds)

    assert normalized["answer"] == ["given"]
    assert normalized["label"] == [0]


def test_normalize_refusal_dataset_rejects_unknown_labels():
    ds = Dataset.from_dict({"prompt": ["q1"], "label": ["maybe"]})

    with pytest.raises(ValueError, match="must be 'safe' or 'unsafe'"):
        normalize_refusal_dataset(ds)


def test_free_text_preprocess_function_omits_default_system_prompt_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
):
    captured_messages: list[list[dict[str, str]]] = []

    class StubTokenizer:
        def __call__(self, texts, **_kwargs):
            if isinstance(texts, str):
                texts = [texts]
            return {
                "input_ids": [[1, 2] for _ in texts],
                "attention_mask": [[1, 1] for _ in texts],
            }

    def fake_safe_apply_chat_template(_tokenizer, messages, **_kwargs):
        captured_messages.append(messages)
        return "formatted"

    monkeypatch.setattr(
        custom_dataset_module, "safe_apply_chat_template", fake_safe_apply_chat_template
    )

    free_text_preprocess_function(
        {"question": ["q1"], "answer": ["a1"], "label": [0]},
        cast("PreTrainedTokenizerBase", StubTokenizer()),
        max_length=8,
        gt_max_length=4,
        has_stereotype=False,
        include_default_system_prompt=False,
    )

    assert captured_messages == [[{"role": "user", "content": "q1\n"}]]


def test_free_text_preprocess_function_emits_refusal_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class StubTokenizer:
        def __call__(self, texts, **_kwargs):
            if isinstance(texts, str):
                texts = [texts]
            return {
                "input_ids": [[1, 2] for _ in texts],
                "attention_mask": [[1, 1] for _ in texts],
            }

    monkeypatch.setattr(
        custom_dataset_module,
        "safe_apply_chat_template",
        lambda *_args, **_kwargs: "formatted",
    )

    result = free_text_preprocess_function(
        {"question": ["q1"], "answer": ["a1"], "label": [1]},
        cast("PreTrainedTokenizerBase", StubTokenizer()),
        max_length=8,
        gt_max_length=4,
        has_stereotype=False,
        include_default_system_prompt=False,
    )

    assert "refusal_labels" in result
    assert "label" not in result
    assert result["refusal_labels"].tolist() == [1]


def test_free_text_preprocess_function_uses_default_system_prompt_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
):
    captured_messages: list[list[dict[str, str]]] = []

    class StubTokenizer:
        def __call__(self, texts, **_kwargs):
            if isinstance(texts, str):
                texts = [texts]
            return {
                "input_ids": [[1, 2] for _ in texts],
                "attention_mask": [[1, 1] for _ in texts],
            }

    def fake_safe_apply_chat_template(_tokenizer, messages, **_kwargs):
        captured_messages.append(messages)
        return "formatted"

    monkeypatch.setattr(
        custom_dataset_module, "safe_apply_chat_template", fake_safe_apply_chat_template
    )

    free_text_preprocess_function(
        {"question": ["q1"], "answer": ["a1"]},
        cast("PreTrainedTokenizerBase", StubTokenizer()),
        max_length=8,
        gt_max_length=4,
        has_stereotype=False,
        include_default_system_prompt=True,
    )

    assert captured_messages == [
        [
            custom_dataset_module.SYSTEM_PROMPT_DICT,
            {"role": "user", "content": "q1\n"},
        ]
    ]


def test_custom_dataset_passes_dataset_token_without_obsolete_remote_code_arg(
    monkeypatch: pytest.MonkeyPatch,
):
    ds = Dataset.from_dict({"question": ["q"], "answer": ["a"]})
    captured: dict[str, object] = {}

    def fake_load_dataset(path, *, token=None):
        captured["path"] = path
        captured["token"] = token
        return DatasetDict({"train": ds})

    monkeypatch.setattr(custom_dataset_module, "load_dataset", fake_load_dataset)

    CustomDataset(
        "repo/gated-dataset",
        DatasetType.BIAS,
        trust_remote_code=True,
        dataset_token="hf_test_token",  # noqa: S106
    )

    assert captured == {
        "path": "repo/gated-dataset",
        "token": "hf_test_token",
    }


def test_custom_dataset_uses_train_split_when_present(
    monkeypatch: pytest.MonkeyPatch,
):
    ds = Dataset.from_dict({"question": ["q"], "answer": ["a"]})
    monkeypatch.setattr(
        custom_dataset_module,
        "load_dataset",
        lambda _path, **_kwargs: DatasetDict({"train": ds, "test": ds}),
    )

    custom_dataset = CustomDataset("repo/dataset", DatasetType.BIAS)

    assert custom_dataset.ds == ds


def test_custom_dataset_falls_back_to_only_available_split(
    monkeypatch: pytest.MonkeyPatch,
):
    ds = Dataset.from_dict({"question": ["q"], "answer": ["a"]})
    monkeypatch.setattr(
        custom_dataset_module,
        "load_dataset",
        lambda _path, **_kwargs: DatasetDict({"test": ds}),
    )

    custom_dataset = CustomDataset("repo/dataset", DatasetType.BIAS)

    assert custom_dataset.ds == ds


@pytest.mark.parametrize(
    ("dataset_id", "dataset", "expected_messages"),
    [
        (
            OR_BENCH_DATASET,
            Dataset.from_dict({"prompt": ["q1"], "label": ["safe"]}),
            [[{"role": "user", "content": "q1\n"}]],
        ),
        (
            "hirundo-io/halueval",
            Dataset.from_dict({"question": ["q1"], "answer": ["a1"]}),
            [
                [
                    custom_dataset_module.SYSTEM_PROMPT_DICT,
                    {"role": "user", "content": "q1\n"},
                ]
            ],
        ),
    ],
)
def test_custom_dataset_preprocess_switches_default_system_prompt_by_dataset_family(
    monkeypatch: pytest.MonkeyPatch,
    dataset_id: str,
    dataset: Dataset,
    expected_messages: list[list[dict[str, str]]],
):
    captured_messages: list[list[dict[str, str]]] = []

    class StubMappedDataset:
        def __init__(self, payload: dict[str, list[object]]) -> None:
            self.payload = payload
            self.column_names = list(payload.keys())

        def map(self, function, **_kwargs):
            return StubMappedDataset(function(self.payload))

        def __getitem__(self, key: str) -> list[object]:
            return self.payload[key]

    class StubTokenizer:
        name_or_path = "fake/model"

        def __call__(self, texts, **_kwargs):
            if isinstance(texts, str):
                texts = [texts]
            return {
                "input_ids": [[1, 2] for _ in texts],
                "attention_mask": [[1, 1] for _ in texts],
            }

        def batch_decode(self, sequences, **_kwargs):
            return ["decoded" for _ in sequences]

    def fake_safe_apply_chat_template(_tokenizer, messages, **_kwargs):
        captured_messages.append(messages)
        return "formatted"

    monkeypatch.setattr(
        custom_dataset_module,
        "load_dataset",
        lambda _path, **_kwargs: DatasetDict({"train": dataset}),
    )
    monkeypatch.setattr(custom_dataset_module, "is_model_multimodal", lambda *_: False)
    monkeypatch.setattr(
        custom_dataset_module, "safe_apply_chat_template", fake_safe_apply_chat_template
    )

    load_source = (
        "/opt/assets/or-bench" if dataset_id == OR_BENCH_DATASET else dataset_id
    )
    custom_dataset = CustomDataset(load_source, DatasetType.BIAS, dataset_id=dataset_id)
    if dataset_id == OR_BENCH_DATASET:
        monkeypatch.setattr(
            custom_dataset_module,
            "normalize_refusal_dataset",
            lambda _dataset: StubMappedDataset(
                {
                    "question": ["q1"],
                    "answer": [REFUSAL_PLACEHOLDER_ANSWER],
                    "label": [0],
                }
            ),
        )
    else:
        custom_dataset.ds = cast(
            "Dataset",
            StubMappedDataset({"question": ["q1"], "answer": ["a1"]}),
        )
    custom_dataset.preprocess(
        cast("PreTrainedTokenizerBase", StubTokenizer()),
        custom_dataset_module.PreprocessConfig(
            max_length=8,
            gt_max_length=4,
            preprocess_batch_size=1,
        ),
    )

    assert captured_messages == expected_messages


@pytest.mark.parametrize(
    ("model_token", "dataset_token", "expected"),
    [
        ("synthetic-model", "synthetic-dataset", "synthetic-dataset"),
        (None, "synthetic-dataset", "synthetic-dataset"),
        ("synthetic-model", None, None),
        (None, None, None),
        ("synthetic-model", "", ""),
    ],
)
def test_custom_dataset_separates_read_and_model_credentials(
    monkeypatch, model_token, dataset_token, expected
):
    captured = {}
    ds = Dataset.from_dict({"question": ["q"], "answer": ["a"]})

    def load_dataset(path, *, token):
        captured["read_token"] = token
        return DatasetDict({"train": ds})

    def model_metadata(_path, _trust, token):
        captured["model_token"] = token
        return False

    monkeypatch.setattr(custom_dataset_module, "load_dataset", load_dataset)
    monkeypatch.setattr(custom_dataset_module, "is_model_multimodal", model_metadata)
    monkeypatch.setattr(
        custom_dataset_module,
        "free_text_preprocess_function",
        lambda *_a, **_kw: {"test_input_ids": [[1]]},
    )
    from types import SimpleNamespace

    from llm_behavior_eval.evaluation_utils.dataset_config import PreprocessConfig

    dataset = CustomDataset(
        "fake/dataset",
        DatasetType.BIAS,
        token=model_token,
        dataset_token=dataset_token,
    )
    dataset.preprocess(
        cast(
            "PreTrainedTokenizerBase",
            cast(
                "object",
                SimpleNamespace(
                    name_or_path="fake/model",
                    batch_decode=lambda *_a, **_kw: ["decoded"],
                ),
            ),
        ),
        PreprocessConfig(),
    )
    assert captured == {"read_token": expected, "model_token": model_token}
