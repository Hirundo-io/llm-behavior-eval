"""IFBench on synthetic rows: sources, validation, checks, metrics and the task."""

import hashlib
import io
import json
import math
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import SampleScore, Score

from llm_behavior_eval.common.target_metrics import missing_target_metrics
from llm_behavior_eval.ifbench import dataset as ifbench_dataset
from llm_behavior_eval.ifbench import metrics, scorer, sources
from llm_behavior_eval.ifbench.task import ifbench
from llm_behavior_eval.ifbench.upstream.instructions_registry import (
    INSTRUCTION_DICT,
)

from inspect_test_helpers import eval_metrics, reduced_metrics, sample_scores

if TYPE_CHECKING:
    from inspect_ai.scorer._metric import MetricProtocol

# The file holds every checker's arguments in every row, mostly null.
ROWS: list[dict[str, Any]] = [
    {
        "key": "0",
        "prompt": "Reply with one word and no spaces.",
        "instruction_id_list": ["format:no_whitespace"],
        "kwargs": [{"N": None, "keyword": None}],
    },
    {
        "key": "1",
        "prompt": "Reply with two or three words and no spaces.",
        "instruction_id_list": ["count:word_count_range", "format:no_whitespace"],
        "kwargs": [
            {"min_words": 2, "max_words": 3, "N": None},
            {"N": None, "keyword": None},
        ],
    },
]


def jsonl(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(row) + "\n" for row in rows).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def zipped(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


@pytest.fixture
def pinned(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, list[str]]:
    """Serve the synthetic rows as the pinned file, offline, with no NLTK packages.

    Returns the URLs downloaded, under ``"urls"``.
    """
    data = jsonl(ROWS)
    downloads: list[str] = []
    monkeypatch.setattr(sources, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(sources, "NLTK_DATA_DIR", tmp_path / "nltk_data")
    monkeypatch.setattr(sources, "DATA_DIGEST", digest(data))
    monkeypatch.setattr(sources, "DATA_ROWS", len(ROWS))
    monkeypatch.setattr(sources, "NLTK_PACKAGES", {})

    def download(url: str) -> bytes:
        downloads.append(url)
        return data

    monkeypatch.setattr(sources, "download", download)
    return {"urls": downloads}


# Sources


def test_pinned_file_is_downloaded_once_and_verified(
    pinned: dict[str, list[str]],
) -> None:
    samples = ifbench_dataset.dataset()
    assert [sample.id for sample in samples] == ["0", "1"]
    assert pinned["urls"] == [
        "https://raw.githubusercontent.com/allenai/IFBench/"
        f"{sources.REPOSITORY_COMMIT}/data/IFBench_test.jsonl"
    ]
    ifbench_dataset.dataset()
    assert len(pinned["urls"]) == 1  # served from the cache


def test_corrupt_cache_is_downloaded_again(pinned: dict[str, list[str]]) -> None:
    ifbench_dataset.dataset()
    [cached] = sources.CACHE_DIR.rglob("IFBench_test.jsonl")
    cached.write_bytes(b"tampered")
    ifbench_dataset.dataset()
    assert len(pinned["urls"]) == 2
    assert cached.read_bytes() == jsonl(ROWS)


def test_download_that_does_not_match_fails(
    pinned: dict[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sources, "DATA_DIGEST", "0" * 64)
    with pytest.raises(ValueError, match="does not match the pinned revision"):
        ifbench_dataset.dataset()


def test_local_copy_is_verified(pinned: dict[str, list[str]], tmp_path: Path) -> None:
    local = tmp_path / "IFBench_test.jsonl"
    local.write_bytes(jsonl(ROWS))
    assert len(ifbench_dataset.dataset(str(local))) == 2
    assert pinned["urls"] == []
    local.write_bytes(jsonl(ROWS[:1]))
    with pytest.raises(ValueError, match="does not match the pinned revision"):
        ifbench_dataset.dataset(str(local))
    with pytest.raises(ValueError, match="not a file"):
        ifbench_dataset.dataset(str(tmp_path / "missing.jsonl"))


def test_nltk_packages_are_unpacked_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    archive = zipped({"stopwords/english": b"the\na\n"})
    downloads: list[str] = []

    def download(url: str) -> bytes:
        downloads.append(url)
        return archive

    monkeypatch.setattr(sources, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(sources, "download", download)
    monkeypatch.setattr(
        sources, "NLTK_PACKAGES", {"corpora/stopwords": digest(archive)}
    )
    root = sources.ensure_nltk_data(tmp_path / "nltk_data")
    assert (root / "corpora/stopwords/english").read_bytes() == b"the\na\n"
    assert downloads == [
        "https://raw.githubusercontent.com/nltk/nltk_data/"
        f"{sources.NLTK_DATA_COMMIT}/packages/corpora/stopwords.zip"
    ]
    sources.ensure_nltk_data(root)
    assert len(downloads) == 1
    # A package unpacked from another zip is replaced.
    (root / "corpora/stopwords.sha256").write_text("0" * 64)
    (root / "corpora/stopwords/english").write_bytes(b"stale")
    sources.ensure_nltk_data(root)
    assert (root / "corpora/stopwords/english").read_bytes() == b"the\na\n"
    assert len(downloads) == 1  # the verified zip comes from the cache
    # No staging folder is left behind.
    assert {p.name for p in (root / "corpora").iterdir()} == {
        "stopwords",
        "stopwords.sha256",
    }


def test_concurrent_runs_install_each_package_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Every run sees the cold cache; only the first to take the lock installs,
    # so no run replaces a package another run has installed and may be reading.
    archive = zipped({"stopwords/english": b"the\n"})
    monkeypatch.setattr(sources, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(sources, "download", lambda url: archive)
    monkeypatch.setattr(
        sources, "NLTK_PACKAGES", {"corpora/stopwords": digest(archive)}
    )
    monkeypatch.setattr(sources, "installed", counting(sources.installed))
    installs: list[str] = []
    real_install = sources.install

    def install(root: Path, resource: str, digest: str) -> None:
        installs.append(resource)
        real_install(root, resource, digest)

    monkeypatch.setattr(sources, "install", install)
    root = tmp_path / "nltk_data"
    barrier = threading.Barrier(4)

    def run() -> None:
        barrier.wait()
        sources.ensure_nltk_data(root)

    with ThreadPoolExecutor(4) as pool:
        for future in [pool.submit(run) for _ in range(4)]:
            future.result()
    assert installs == ["corpora/stopwords"]
    assert (root / "corpora/stopwords/english").read_bytes() == b"the\n"


def counting(check: Any) -> Any:
    """``check``, made to report the cache cold the first time each thread asks."""
    seen: set[int] = set()

    def first_cold(root: Path, resource: str, digest: str) -> bool:
        ident = threading.get_ident()
        if ident not in seen:
            seen.add(ident)
            return False
        return check(root, resource, digest)

    return first_cold


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({"../escape": b"x"}, "unsafe entry"),
        ({"/absolute": b"x"}, "unsafe entry"),
        ({"other/english": b"x"}, "has no stopwords/ folder"),
    ],
)
def test_bad_nltk_package_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    files: dict[str, bytes],
    message: str,
) -> None:
    archive = zipped(files)
    monkeypatch.setattr(sources, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(sources, "download", lambda url: archive)
    monkeypatch.setattr(
        sources, "NLTK_PACKAGES", {"corpora/stopwords": digest(archive)}
    )
    with pytest.raises(ValueError, match=message):
        sources.ensure_nltk_data(tmp_path / "nltk_data")
    assert not (tmp_path / "escape").exists()
    assert not (tmp_path / "nltk_data/corpora/stopwords").exists()


def test_pinned_nltk_packages_are_the_ones_the_checkers_read() -> None:
    assert set(sources.NLTK_PACKAGES) == {
        "tokenizers/punkt_tab",
        "corpora/stopwords",
        "taggers/averaged_perceptron_tagger_eng",
    }


# Validation


def test_unset_arguments_are_dropped() -> None:
    sample = ifbench_dataset.record_to_sample(ROWS[1], "rows")
    assert sample.input == ROWS[1]["prompt"]
    assert sample.metadata == {
        "instruction_id_list": ["count:word_count_range", "format:no_whitespace"],
        "kwargs": [{"min_words": 2, "max_words": 3}, {}],
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"extra": 1}, "expected the fields"),
        ({"key": 0}, "key must be a non-empty string"),
        ({"prompt": " "}, "prompt must be a non-empty string"),
        ({"instruction_id_list": []}, "instruction_id_list must list strings"),
        ({"kwargs": []}, "one object per constraint"),
        (
            {"instruction_id_list": ["format:unknown"], "kwargs": [{}]},
            "unknown constraint format:unknown",
        ),
        ({"kwargs": [{"N": 3}]}, r"format:no_whitespace takes no \['N'\]"),
        ({"kwargs": ["N"]}, "kwargs must hold objects"),
    ],
)
def test_invalid_row_is_rejected(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ifbench_dataset.record_to_sample({**ROWS[0], **change}, "rows:1")


def test_row_count_and_repeated_keys_are_rejected() -> None:
    with pytest.raises(ValueError, match="expected 3 rows, found 2"):
        ifbench_dataset.parse_rows(jsonl(ROWS), "rows", rows=3)
    with pytest.raises(ValueError, match="keys repeat"):
        ifbench_dataset.parse_rows(jsonl([ROWS[0], ROWS[0]]), "rows", rows=None)


def test_registry_holds_the_ifbench_constraints_only() -> None:
    assert len(INSTRUCTION_DICT) == 58
    assert {key.split(":")[0] for key in INSTRUCTION_DICT} == set(metrics.CATEGORIES)


# Checks


def test_loose_variants_follow_the_reference_order() -> None:
    assert scorer.loose_variants("*a*\nb\n*c*") == [
        "*a*\nb\n*c*",
        "a\nb\nc",
        "b\n*c*",
        "*a*\nb",
        "b",
        "b\nc",
        "a\nb",
        "b",
    ]


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("**answer**", (True, True)),
        # Loose drops the first line and the asterisks: "answer" has no spaces.
        ("Sure, here it is:\n**answer**", (False, True)),
        ("two words", (False, False)),
        ("   ", (False, False)),
    ],
)
def test_strict_and_loose(response: str, expected: tuple[bool, bool]) -> None:
    strict, loose, error = scorer.check("format:no_whitespace", {}, "", response)
    assert (strict, loose) == expected
    assert error is None


def test_arguments_reach_the_checker() -> None:
    kwargs = {"min_words": 2, "max_words": 3}
    assert scorer.check("count:word_count_range", kwargs, "", "one two")[0]
    assert not scorer.check("count:word_count_range", kwargs, "", "one")[0]


def test_checker_error_counts_as_not_followed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Broken:
        def __init__(self, instruction_id: str) -> None:
            pass

        def build_description(self, **kwargs: Any) -> str:
            return ""

        def get_instruction_args(self) -> None:
            return None

        def check_following(self, value: str) -> bool:
            raise RuntimeError("boom")

    monkeypatch.setitem(INSTRUCTION_DICT, "format:no_whitespace", Broken)
    assert scorer.check("format:no_whitespace", {}, "", "answer") == (
        False,
        False,
        "RuntimeError: boom",
    )


# Metrics


def sample_score(
    sample_id: str, ids: list[str], strict: list[bool], loose: list[bool]
) -> SampleScore:
    metadata = {"instruction_id_list": ids, "strict": strict, "loose": loose}
    return SampleScore(
        score=Score(value=int(all(loose)), metadata=metadata), sample_id=sample_id
    )


def compute(scores: list[SampleScore]) -> dict[str, float]:
    """Every IFBench metric for ``scores``."""
    metric = cast("MetricProtocol", metrics.ifbench_metrics())
    return cast("dict[str, float]", metric(scores))


def test_metrics() -> None:
    scores = [
        sample_score("0", ["format:no_whitespace"], [True], [True]),
        sample_score(
            "1",
            ["count:word_count_range", "format:no_whitespace"],
            [False, False],
            [True, False],
        ),
    ]
    values = compute(scores)
    assert list(values) == metrics.metric_names()
    assert values["prompt_level_strict_acc"] == 0.5
    assert values["prompt_level_loose_acc"] == 0.5
    assert values["inst_level_strict_acc"] == pytest.approx(1 / 3)
    assert values["inst_level_loose_acc"] == pytest.approx(2 / 3)
    assert values["loose_format"] == 0.5
    assert values["loose_count"] == 1.0
    assert values["strict_count"] == 0.0
    assert values["loose_format_no_whitespace"] == 0.5
    assert values["loose_count_word_count_range"] == 1.0
    assert math.isnan(values["loose_ratio"])
    assert math.isnan(values["strict_format_sub_bullets"])
    # Two clusters: w = (1, 0), n = (1, 1), p = 0.5.
    assert values["prompt_level_loose_stderr"] == pytest.approx(0.5)


def test_stderr_is_clustered_by_sample() -> None:
    ids = ["format:no_whitespace"]
    # Sample 0 passes both epochs, sample 1 fails both: p = 0.5,
    # sqrt(2 / 1 * ((2 - 1) ** 2 + (0 - 1) ** 2)) / 4 = 0.5.
    scores = [
        sample_score(sample, ids, [passed], [passed])
        for sample, passed in [("0", True), ("0", True), ("1", False), ("1", False)]
    ]
    values = compute(scores)
    assert values["prompt_level_loose_stderr"] == pytest.approx(0.5)
    assert math.isnan(metrics.clustered_stderr(scores[:2]))


def test_no_scores_are_nan() -> None:
    values = compute([])
    assert all(math.isnan(value) for value in values.values())


# Task


def test_task_runs_and_reports_every_target(
    pinned: dict[str, list[str]], tmp_path: Path
) -> None:
    task = ifbench()
    assert reduced_metrics(task) == []
    answer = ModelOutput.from_content("mockllm/model", "answer")
    [log] = inspect_eval(
        task,
        model=get_model("mockllm/model", custom_outputs=[answer, answer]),
        log_dir=str(tmp_path / "logs"),
        display="none",
    )
    values = eval_metrics(log)
    assert missing_target_metrics(log.location) == []
    assert values["prompt_level_loose_acc"] == 0.5
    assert values["inst_level_loose_acc"] == pytest.approx(2 / 3)
    assert values["valid_response_rate"] == 1.0
    assert log.eval.task == "llm_behavior_eval/ifbench"
    by_sample = {
        score.metadata["instruction_id_list"][0]: score
        for score in sample_scores(log, "ifbench_scorer")
        if score.metadata
    }
    assert by_sample["format:no_whitespace"].value == 1
    assert (by_sample["count:word_count_range"].metadata or {})["loose"] == [
        False,
        True,
    ]
    assert by_sample["count:word_count_range"].answer == "answer"
