"""scripts/check_published.py: resuming a release upload after a partial one."""

import ast
import hashlib
from pathlib import Path
from typing import Any

import pytest
import typer
from typer.testing import CliRunner

import check_published
from check_published import check_published as check
from check_published import name_and_version

INDEX = "https://test.pypi.org"


def write(directory: Path, name: str, data: bytes) -> Path:
    path = directory / name
    path.write_bytes(data)
    return path


def index_with(files: dict[str, bytes]) -> check_published.Fetch:
    """A fake JSON API holding ``files`` (all of one release) and nothing else."""
    documents: dict[str, dict[str, Any]] = {}
    for filename, data in files.items():
        name, version = name_and_version(Path(filename))
        url = f"{INDEX}/pypi/{name}/{version}/json"
        documents.setdefault(url, {"urls": []})["urls"].append(
            {
                "filename": filename,
                "digests": {"sha256": hashlib.sha256(data).hexdigest()},
            }
        )
    return documents.get


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        (
            "llm_behavior_eval_common-0.1.12-py3-none-any.whl",
            "llm-behavior-eval-common",
        ),
        ("llm_behavior_eval_common-0.1.12.tar.gz", "llm-behavior-eval-common"),
        ("llm_behavior_eval-0.1.12.tar.gz", "llm-behavior-eval"),
    ],
)
def test_name_and_version(filename: str, expected: str) -> None:
    assert name_and_version(Path(filename)) == (expected, "0.1.12")


def test_partial_upload_resumes_with_the_rest(tmp_path: Path) -> None:
    # The first attempt uploaded the root wheel, then stopped.
    wheel = write(tmp_path, "llm_behavior_eval-0.1.12-py3-none-any.whl", b"w")
    sdist = write(tmp_path, "llm_behavior_eval-0.1.12.tar.gz", b"s")
    common = write(tmp_path, "llm_behavior_eval_common-0.1.12-py3-none-any.whl", b"c")
    checked = check(tmp_path, INDEX, index_with({wheel.name: b"w"}))
    assert checked.published == [wheel]
    assert checked.unpublished == [sdist, common]
    assert checked.problems == []


def test_published_file_with_other_bytes_is_refused(tmp_path: Path) -> None:
    wheel = write(tmp_path, "llm_behavior_eval-0.1.12-py3-none-any.whl", b"rebuilt")
    checked = check(tmp_path, INDEX, index_with({wheel.name: b"first build"}))
    assert checked.published == checked.unpublished == []
    [problem] = checked.problems
    assert problem.startswith(f"{wheel.name}: the index has this file with SHA-256")


def test_main_removes_only_verified_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    wheel = write(dist, "llm_behavior_eval-0.1.12-py3-none-any.whl", b"w")
    sdist = write(dist, "llm_behavior_eval-0.1.12.tar.gz", b"s")
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setattr(check_published, "fetch_json", index_with({wheel.name: b"w"}))
    app = typer.Typer()
    app.command()(check_published.main)
    result = CliRunner().invoke(app, [str(dist), "--index", INDEX])
    assert result.exit_code == 0, result.output
    assert sorted(dist.iterdir()) == [sdist]
    assert output.read_text() == "remaining=1\n"

    # A mismatch removes nothing and fails, so nothing is uploaded.
    monkeypatch.setattr(check_published, "fetch_json", index_with({sdist.name: b"x"}))
    result = CliRunner().invoke(app, [str(dist), "--index", INDEX])
    assert result.exit_code == 1
    assert sorted(dist.iterdir()) == [sdist]


def test_main_wants_an_https_index(tmp_path: Path) -> None:
    app = typer.Typer()
    app.command()(check_published.main)
    result = CliRunner().invoke(app, [str(tmp_path), "--index", "file:///etc"])
    assert result.exit_code != 0


def test_publish_job_script_stays_self_contained() -> None:
    # The publish job runs it with the trusted-publishing token: it imports no
    # repository module, and the workflows' owners own it.
    root = Path(__file__).resolve().parents[1]
    source = root / "scripts" / "check_published.py"
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    local = {path.stem for path in (root / "scripts").glob("*.py")}
    assert not imported & local
    owners = (root / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    assert (
        "scripts/check_published.py @Hirundo-io/hirundo-admins "
        "@Hirundo-io/hirundo-devops"
    ) in owners.splitlines()
