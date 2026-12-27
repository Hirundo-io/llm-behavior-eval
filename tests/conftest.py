from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "vllm_engine_test: marks tests that target the vLLM eval engine stubs",
    )
    config.addinivalue_line(
        "markers",
        "transformers_engine_test: marks tests that target the transformers eval engine stubs",
    )


@pytest.fixture(autouse=True)
def no_urlopen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail a test that would fetch a URL instead of serving it itself.

    Not an ``OSError``, which ``common.downloads`` would retry.
    """

    def refuse(url: Any, *args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"a test tried to open {url}")

    monkeypatch.setattr("urllib.request.urlopen", refuse)


@pytest.fixture
def hf_dataset_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep Inspect's ``hf_dataset`` split cache inside ``tmp_path``.

    ``hf_dataset`` saves every split it loads under Inspect's user cache
    directory; tests redirect it so they neither read a stale copy nor leave
    one behind.
    """
    from inspect_ai.dataset._sources import hf as hf_source

    cache = tmp_path / "inspect_cache"
    monkeypatch.setattr(
        hf_source, "inspect_cache_dir", lambda subdir, create=True: cache / subdir
    )
    return cache


@pytest.fixture
def hub(
    monkeypatch: pytest.MonkeyPatch, hf_dataset_cache: Path
) -> Callable[[list[dict[str, Any]]], list[Any]]:
    """Serve rows as the Hub dataset; returns the ``load_dataset`` calls.

    Only Hub transport is replaced: ``common.dataset``'s shuffling and
    row-to-sample conversion run for real.
    """
    from datasets import Dataset

    calls: list[Any] = []

    def install(rows: list[dict[str, Any]]) -> list[Any]:
        raw = Dataset.from_list(rows)

        def load(*args: Any, **kwargs: Any) -> Dataset:
            calls.append((args, kwargs))
            return raw

        monkeypatch.setattr("datasets.load_dataset", load)
        return calls

    return install
