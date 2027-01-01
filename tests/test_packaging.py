"""The repository's distributions follow "Packaging" in INSPECT_MIGRATION.md.

The layout is read from the workspace configuration (``scripts/workspace.py``),
so a new benchmark distribution is checked here without editing this file.
The synthetic benchmark ``tests/example_benchmark`` (the template a new
benchmark copies) is checked like a workspace member.
"""

import ast
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import pytest
import typer
import yaml
from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.version import Version
from typer.testing import CliRunner

import check_installs
import run_package_tests
import workspace
from check_artifact_licenses import check_artifact, check_directory
from workspace import (
    EXAMPLE,
    NAMESPACE,
    ROOT,
    Distribution,
    Uv,
    benchmark_test_files,
    conflicting_packages,
    members,
    normalize,
    requirement_name,
    root,
    root_is_editable,
)
from workspace import main as workspace_main

NATIVE = [*members(), Distribution(EXAMPLE)]
HEAVY = {"torch", "transformers", "vllm", "accelerate", "llm-behavior-eval"}
"""Dependencies excluded from individual benchmark and common distributions."""


def ids(distribution: Distribution) -> str:
    return distribution.relative


def workspace_requirements(distribution: Distribution) -> list[Requirement]:
    member_names = {normalize(member.name) for member in members()}
    return [
        Requirement(text)
        for text in distribution.requirements
        if requirement_name(text) in member_names
    ]


def namespace_levels(package: str) -> list[str]:
    """Any group between ``llm_behavior_eval`` and a benchmark package."""
    parts = package.split(".")
    return [".".join(parts[:end]) for end in range(2, len(parts))]


def is_build_output(path: Path) -> bool:
    """A file an in-place build or ``__pycache__`` leaves, not a source file."""
    return any(
        part in {"build", "dist", "__pycache__"} or part.endswith(".egg-info")
        for part in path.parts
    )


@pytest.mark.parametrize(
    ("python_version", "is_locked"),
    [
        ("3.11.5", True),
        ("3.12.0", True),
        ("3.13.0", True),
        ("3.14.0", True),
        ("3.15.0", False),
    ],
)
def test_lock_python_versions(python_version: str, is_locked: bool) -> None:
    # The limit is the lock's alone: an upper bound in the published metadata
    # would send pip on a newer Python to an older release that has none.
    assert root().pyproject["project"]["requires-python"] == ">=3.11.5"
    linux = {"sys_platform": "linux", "platform_machine": "x86_64"}
    environments = root().pyproject["tool"]["uv"]["environments"]
    assert is_locked == any(
        Marker(environment).evaluate({**linux, "python_full_version": python_version})
        for environment in environments
    )


@pytest.mark.parametrize(
    ("platform", "machine", "is_locked"),
    [
        ("linux", "x86_64", True),
        ("linux", "aarch64", True),
        ("linux", "ppc64le", False),
        ("darwin", "arm64", True),
        ("win32", "AMD64", True),
        ("emscripten", "wasm32", False),
    ],
)
def test_lock_platforms(platform: str, machine: str, is_locked: bool) -> None:
    env = {
        "python_full_version": "3.14.0",
        "sys_platform": platform,
        "platform_machine": machine,
    }
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    for markers in (
        root().pyproject["tool"]["uv"]["environments"],
        lock["supported-markers"],
    ):
        assert any(Marker(marker).evaluate(env) for marker in markers) == is_locked


@pytest.mark.parametrize("distribution", NATIVE, ids=ids)
def test_native_distribution_metadata(distribution: Distribution) -> None:
    project = distribution.pyproject["project"]
    if distribution.relative == f"{NAMESPACE}/inspect_viz_mlflow":
        assert distribution.name == "inspect-viz-mlflow"
    else:
        assert distribution.name.startswith("llm-behavior-eval-")
    # Each workspace member's directory is inside the root package.
    assert distribution.path == EXAMPLE or (
        distribution.path.is_relative_to(ROOT / NAMESPACE)
        and distribution.path != ROOT / NAMESPACE
    )
    assert distribution.version == root().version
    assert project["requires-python"] == ">=3.11.5"
    assert distribution.pyproject["build-system"] == {
        "requires": ["setuptools>=77"],
        "build-backend": "setuptools.build_meta",
    }
    assert (distribution.path / project["readme"]).is_file()
    assert not any(
        classifier.startswith("License ::")
        for classifier in project.get("classifiers", [])
    )


@pytest.mark.parametrize("distribution", NATIVE, ids=ids)
def test_native_distribution_licenses(distribution: Distribution) -> None:
    project = distribution.pyproject["project"]
    assert isinstance(project["license"], str)
    assert "LICENSE" in project["license-files"]
    for name in project["license-files"]:
        assert (distribution.path / name).is_file(), name
    if project["license"] == "MIT":
        license_text = (distribution.path / "LICENSE").read_bytes()
        assert license_text == (ROOT / "LICENSE").read_bytes()


@pytest.mark.parametrize("distribution", NATIVE, ids=ids)
def test_native_distribution_dependencies(distribution: Distribution) -> None:
    every = distribution.requirements + [
        text for texts in distribution.optional_requirements.values() for text in texts
    ]
    assert not {requirement_name(text) for text in every} & HEAVY


@pytest.mark.parametrize("distribution", NATIVE, ids=ids)
def test_native_distribution_layout(distribution: Distribution) -> None:
    setuptools = distribution.pyproject.get("tool", {}).get("setuptools", {})
    if distribution.is_metapackage:
        assert not distribution.entry_points
        assert not list(distribution.path.glob("*.py"))
        return
    [package, *subpackages] = distribution.packages
    assert distribution.top_packages == [package]
    assert package.startswith(f"{NAMESPACE}.")
    assert all(p.startswith(f"{package}.") for p in subpackages)
    # The package's directory is the distribution's own: its pyproject.toml
    # sits inside it, in place under llm_behavior_eval/ (the example is staged
    # there by scripts/check_installs.py).
    assert setuptools["package-dir"] == {package: "."}
    assert distribution.package_directory(package) == distribution.path
    if distribution.path != EXAMPLE:
        assert distribution.path == ROOT.joinpath(*package.split("."))
    # Otherwise pyproject.toml and LICENSE would ship inside the package.
    assert setuptools["include-package-data"] is False
    # Namespace levels (a group) ship no __init__.py: several distributions
    # share them. llm_behavior_eval/__init__.py is the root distribution's.
    for level in namespace_levels(package):
        assert not ROOT.joinpath(*level.split("."), "__init__.py").exists()
    directories = {distribution.package_directory(p) for p in distribution.packages}
    assert all((directory / "__init__.py").is_file() for directory in directories)
    # Every module is in a listed package: setuptools ships nothing else.
    stray = [
        path
        for path in distribution.path.rglob("*.py")
        if not is_build_output(path.relative_to(distribution.path))
        and path.parent not in directories
    ]
    assert stray == []


@pytest.mark.parametrize("distribution", [d for d in NATIVE if d.is_benchmark], ids=ids)
def test_benchmark_distribution(distribution: Distribution) -> None:
    [package] = distribution.top_packages
    directory = distribution.package_directory(package)
    # Inspect loads only entry points named after a task's package prefix.
    assert distribution.entry_points == {NAMESPACE: f"{package}.task"}
    assert (directory / "task.py").is_file()
    assert (distribution.path / distribution.pyproject["project"]["readme"]) == (
        directory / "README.md"
    )
    targets = json.loads((directory / "target_metrics.json").read_text())
    assert all(task.startswith(f"{NAMESPACE}/") for task in targets)
    # README.md and target_metrics.json always ship, parity.yaml when the
    # benchmark has one; any other data file the package reads may be added.
    shipped = set(distribution.pyproject["tool"]["setuptools"]["package-data"][package])
    assert {"README.md", "target_metrics.json"} <= shipped
    if (directory / "parity.yaml").is_file():
        assert "parity.yaml" in shipped
    requirements = {requirement_name(text) for text in distribution.requirements}
    assert "llm-behavior-eval-common" in requirements
    if distribution.path != EXAMPLE:
        assert all(path.is_file() for path in benchmark_test_files(distribution))


def test_common_distribution() -> None:
    [common] = [d for d in members() if d.name == "llm-behavior-eval-common"]
    assert common.relative == f"{NAMESPACE}/common"
    assert common.packages == [f"{NAMESPACE}.common"]
    assert not common.entry_points
    requirements = {requirement_name(text) for text in common.requirements}
    assert {"inspect-ai", "inspect-evals-utils", "datasets"} <= requirements


@pytest.mark.parametrize(
    "distribution", [root(), *(d for d in NATIVE if d.is_benchmark)], ids=ids
)
def test_register_projects_declare_inspect_directly(distribution: Distribution) -> None:
    [common] = [d for d in members() if d.name == "llm-behavior-eval-common"]
    [inspect] = [
        text for text in common.requirements if requirement_name(text) == "inspect-ai"
    ]
    assert inspect in distribution.requirements


@pytest.mark.parametrize("distribution", [d for d in NATIVE if d.is_benchmark], ids=ids)
def test_register_task_file_has_no_relative_imports(distribution: Distribution) -> None:
    # Inspect loads task.py@name outside its package, including lazy imports.
    source = (distribution.path / "task.py").read_text(encoding="utf-8")
    imports = [
        node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ImportFrom)
    ]
    assert not [ast.unparse(node) for node in imports if node.level]


def test_entry_points_name_distinct_modules() -> None:
    values = [value for d in NATIVE for value in d.entry_points.values()]
    assert len(values) == len(set(values))


def test_workspace_registers_every_member() -> None:
    pyproject = root().pyproject
    names = [member.name for member in members()]
    assert len(names) == len(set(names))
    sources = pyproject["tool"]["uv"]["sources"]
    workspace = {
        normalize(name)
        for name, source in sources.items()
        if source == {"workspace": True}
    }
    assert workspace >= set(names)
    assert {normalize(name) for name in sources} == workspace
    assert missing_from_dev(pyproject, names) == set()
    # Every package is in place under the repository root.
    assert pyproject["tool"]["pyrefly"]["search-path"] == [".", "tests", "scripts"]
    assert not EXAMPLE.is_relative_to(ROOT / NAMESPACE)


def missing_from_dev(pyproject: dict[str, Any], names: list[str]) -> set[str]:
    """Members neither in the dev group nor declared conflicting.

    A member named in a root ``[tool.uv] conflicts`` entry cannot share the
    dev environment with the member it conflicts with, so it may stay out
    (``llm_behavior_eval/security/README.md``); every other one is in it.
    """
    dev = {
        requirement_name(text)
        for text in pyproject["dependency-groups"]["dev"]
        if isinstance(text, str)
    }
    return (
        set(names)
        - dev
        - conflicting_packages(Uv.model_validate(pyproject["tool"]["uv"]))
    )


def test_only_conflicting_members_may_stay_out_of_dev() -> None:
    conflicting = {
        "dependency-groups": {"dev": ["a>=1", {"include-group": "ci"}]},
        "tool": {
            "uv": {
                "conflicts": [
                    [{"package": "B_Fork"}, {"package": "c"}],
                    [{"extra": "d"}, {"extra": "e"}],
                    # Only an extra or a group of each: f and g can be installed
                    # together, so neither may stay out of dev.
                    [
                        {"package": "f", "extra": "small"},
                        {"package": "g", "extra": "large"},
                    ],
                    [{"package": "h", "group": "x"}, {"package": "c"}],
                ]
            }
        },
    }
    assert missing_from_dev(conflicting, ["a", "b-fork", "c", "d", "f", "g", "h"]) == {
        "d",
        "f",
        "g",
        "h",
    }
    plain = {"dependency-groups": {"dev": ["a>=1"]}, "tool": {"uv": {}}}
    assert missing_from_dev(plain, ["a", "b-fork"]) == {"b-fork"}


def test_vllm_release_wheels_match_each_linux_architecture() -> None:
    version = "0.36.0"
    # SHA-256 digests of the upstream v0.36.0 release assets, also on PyPI.
    machines = {
        "x86_64": "5c3646be753395bb16f0f393ff9d9c4b2200037fa76ecf3438d0cbc8d08ca675",
        "aarch64": "e85d962c84a5b1187ff8521b716669be83b97e2d667bf01a5219c6e9b8559c45",
    }
    packages = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]
    assert not {"orjson", "meteorjson-orjson"} & {
        normalize(p["name"]) for p in packages
    }
    [build] = [p for p in packages if p["name"] == "vllm"]
    assert build["source"] == {"registry": "https://pypi.org/simple"}
    assert build["version"] == version
    assert "meteorjson" in {d["name"] for d in build["dependencies"]}
    assert len(build["wheels"]) == len(machines)
    [project] = [p for p in packages if p["name"] == "llm-behavior-eval"]
    [locked] = project["optional-dependencies"]["vllm"]
    assert locked["name"] == "vllm"
    [extra] = root().pyproject["project"]["optional-dependencies"]["vllm"]
    requirement = Requirement(extra)
    assert requirement.name == "vllm" and requirement.url is None
    assert version in requirement.specifier
    assert requirement.marker is not None
    for machine, digest in machines.items():
        env = {"sys_platform": "linux", "platform_machine": machine}
        assert requirement.marker.evaluate(env)
        assert Marker(locked["marker"]).evaluate(env)
        filename = f"vllm-{version}-cp311-abi3-manylinux_2_28_{machine}.whl"
        [wheel] = [w for w in build["wheels"] if w["url"].endswith(f"/{filename}")]
        assert wheel["url"].startswith("https://files.pythonhosted.org/packages/")
        assert wheel["hash"] == f"sha256:{digest}"
    for platform, machine in (
        ("linux", "ppc64le"),
        ("darwin", "x86_64"),
        ("win32", "AMD64"),
    ):
        assert not requirement.marker.evaluate(
            {"sys_platform": platform, "platform_machine": machine}
        )


def test_root_installs_every_member() -> None:
    # Installing llm-behavior-eval installs every merged benchmark distribution,
    # directly or through a group distribution (or one of its extras), except
    # the unpublished and standalone ones, which nothing may depend on.
    by_name = {
        member.name: member for member in members() if not member.installed_alone
    }
    reached: set[str] = set()
    pending = list(root().requirements)
    while pending:
        name = requirement_name(pending.pop())
        if name in by_name and name not in reached:
            reached.add(name)
            member = by_name[name]
            pending.extend(member.requirements)
            for texts in member.optional_requirements.values():
                pending.extend(texts)
    assert reached == set(by_name)


def test_unpublished_reason(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "1"\n'
        '[tool.llm-behavior-eval]\nunpublished = "git"\n'
    )
    assert Distribution(tmp_path).unpublished == "git"
    assert make_distribution(tmp_path).unpublished is None


def test_workspace_script_lists_members_and_rejects_unknown_flags() -> None:
    app = typer.Typer()
    app.command()(workspace_main)
    result = CliRunner().invoke(app, [])
    assert result.output.splitlines() == [str(m.path) for m in members()]
    result = CliRunner().invoke(app, ["--unpublished"])
    unpublished = [m.name for m in members() if m.unpublished]
    assert result.output.splitlines() == unpublished
    result = CliRunner().invoke(app, ["--unpublish"])
    assert result.exit_code == 2
    assert "No such option" in result.output


def test_misspelled_setting_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ignored, the misspelled key would leave the distribution published.
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "1"\n'
        '[tool.llm-behavior-eval]\nunpublshed = "Git"\n'
    )
    with pytest.raises(ValueError, match="unpublshed"):
        _ = Distribution(tmp_path).unpublished
    monkeypatch.setattr(workspace, "members", lambda: [Distribution(tmp_path)])
    app = typer.Typer()
    app.command()(workspace_main)
    result = CliRunner().invoke(app, ["--unpublished"])
    assert result.exit_code != 0
    assert "unpublshed" in str(result.exception)


@pytest.mark.parametrize("value", ['""', '"  "', "true", "1", "[]"])
def test_unpublished_reason_must_be_a_non_empty_string(
    tmp_path: Path, value: str
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nname = "x"\nversion = "1"\n'
        f"[tool.llm-behavior-eval]\nunpublished = {value}\n"
    )
    with pytest.raises(ValueError, match=r"tool\.llm-behavior-eval\.unpublished"):
        _ = Distribution(tmp_path).unpublished


def test_standalone_reason(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "1"\n'
        '[tool.llm-behavior-eval]\nstandalone = "GPL"\n'
    )
    distribution = Distribution(tmp_path)
    assert distribution.standalone == "GPL"
    assert distribution.unpublished is None
    assert distribution.installed_alone
    assert not make_distribution(tmp_path).installed_alone


def test_standalone_and_unpublished_exclude_each_other(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "1"\n'
        '[tool.llm-behavior-eval]\nunpublished = "git"\nstandalone = "GPL"\n'
    )
    with pytest.raises(ValueError, match="exclude each other"):
        _ = Distribution(tmp_path).standalone


def unpublished_step_script() -> str:
    """The release workflow's step that removes unpublished distributions."""
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "deploy_to_pypi.yaml").read_text(
            encoding="utf-8"
        )
    )
    [script] = [
        step["run"]
        for job in workflow["jobs"].values()
        for step in job["steps"]
        if step.get("name") == "Leave out unpublished distributions"
    ]
    return script


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("fails", [False, True])
def test_release_leaves_out_unpublished_distributions(
    tmp_path: Path, fails: bool
) -> None:
    # A stand-in uv (the step runs `uv run ... python scripts/workspace.py`)
    # prints one unpublished name, or fails as workspace.py would on a malformed
    # reason; the step must then fail, not upload all.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "uv"
    stub.write_text(
        "#!/bin/sh\n" + ("exit 1\n" if fails else "echo llm-behavior-eval-fork\n")
    )
    stub.chmod(0o755)
    dist = tmp_path / "dist"
    dist.mkdir()
    kept = dist / "llm_behavior_eval_common-1-py3-none-any.whl"
    dropped = dist / "llm_behavior_eval_fork-1-py3-none-any.whl"
    for path in (kept, dropped, dist / "llm_behavior_eval_fork-1.tar.gz"):
        path.touch()
    # bash from PATH, running the release workflow's own step with a stub uv.
    result = subprocess.run(  # noqa: S603
        ["bash", "-e", "-c", unpublished_step_script()],  # noqa: S607
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
    )
    assert (result.returncode != 0) == fails
    assert kept.exists()
    assert dropped.exists() == fails
    assert sorted(p.name for p in dist.iterdir()) == (
        sorted([kept.name, dropped.name, "llm_behavior_eval_fork-1.tar.gz"])
        if fails
        else [kept.name]
    )


def test_nothing_depends_on_a_member_installed_alone() -> None:
    # Unpublished and standalone members: the root and the groups never pull
    # them in.
    alone = {member.name for member in members() if member.installed_alone}
    for distribution in [root(), *NATIVE]:
        every = distribution.requirements + [
            text
            for texts in distribution.optional_requirements.values()
            for text in texts
        ]
        assert not {requirement_name(text) for text in every} & alone


def test_root_distribution_only_ships_the_version_module() -> None:
    distribution = root()
    assert distribution.is_root
    assert not distribution.entry_points
    assert distribution.pyproject["project"]["license"] == {"file": "LICENSE"}
    assert "scripts" not in distribution.pyproject["project"]
    assert not {requirement_name(text) for text in distribution.requirements} & HEAVY
    assert distribution.pyproject["tool"]["setuptools"]["packages"]["find"] == {
        "include": [NAMESPACE],
    }
    # Installed editable, the root puts the repository root on sys.path (see
    # test_editable_workspace_imports_the_root_package).
    assert distribution.pyproject["tool"]["uv"]["config-settings-package"] == {
        "llm-behavior-eval": {"editable_mode": "compat"}
    }
    package = ROOT / NAMESPACE
    assert {path.name for path in package.glob("*.py")} == {"__init__.py"}
    assert not (ROOT / "src").exists()
    # Every other directory in the package holds workspace members.
    member_paths = {member.path for member in members()}
    for directory in package.iterdir():
        if not directory.is_dir() or directory.name == "__pycache__":
            continue
        assert any(path.is_relative_to(directory) for path in member_paths), directory


def test_bumpver_updates_every_distribution() -> None:
    patterns = root().pyproject["tool"]["bumpver"]["file_patterns"]
    assert patterns[f"{NAMESPACE}/__init__.py"] == ['^__version__ = "{version}"$']
    assert patterns[f"{NAMESPACE}/**/pyproject.toml"] == ['^version = "{version}"$']
    example = EXAMPLE.relative_to(ROOT) / "pyproject.toml"
    assert '^version = "{version}"$' in patterns[example.as_posix()]
    found = {
        path.parent
        for path in ROOT.glob(f"{NAMESPACE}/**/pyproject.toml")
        if not is_build_output(path.relative_to(ROOT))
    }
    assert found == {m.path for m in members()}


def bumpver_patterns() -> dict[Path, list[str]]:
    """Each file ``bumpver`` rewrites, with all its patterns (globs expanded)."""
    found: dict[Path, list[str]] = {}
    configured = root().pyproject["tool"]["bumpver"]["file_patterns"]
    for glob, patterns in configured.items():
        for path in ROOT.glob(glob):
            if not is_build_output(path.relative_to(ROOT)):
                found.setdefault(path, []).extend(
                    [patterns] if isinstance(patterns, str) else patterns
                )
    return found


WORKSPACE_DEPENDENT = [
    distribution
    for distribution in [root(), *members(), Distribution(EXAMPLE)]
    if workspace_requirements(distribution)
]


@pytest.mark.parametrize("distribution", WORKSPACE_DEPENDENT, ids=ids)
def test_workspace_requirements_follow_the_release(distribution: Distribution) -> None:
    # A release must not admit an older workspace distribution than the one it
    # was tested with (a benchmark may use something new in common): each
    # workspace requirement is the compatible release of the release's own
    # version, ~=X (at least X, below the next minor), and bumpver rewrites it
    # with every release, so a minor release moves the cap too.
    version = root().version
    patterns = bumpver_patterns().get(distribution.path / "pyproject.toml", [])
    for requirement in workspace_requirements(distribution):
        assert str(requirement.specifier) == f"~={version}", requirement
        assert len(Version(version).release) == 3
        [text] = [
            line
            for line in distribution.requirements
            if requirement_name(line) == normalize(requirement.name)
        ]
        assert f'"{text.replace(version, "{version}")}",' in patterns, text


# Namespace


@pytest.mark.skipif(not root_is_editable(), reason="needs the editable workspace")
def test_editable_workspace_imports_the_root_package(tmp_path: Path) -> None:
    # From outside the repository, llm_behavior_eval is the regular
    # package (its __init__ runs), and every member's package is found in place
    # below it. A member's editable install registers llm_behavior_eval as a
    # namespace; only the root's compat mode keeps the regular package first.
    code = """
import importlib.util, json, sys
import llm_behavior_eval
print(json.dumps({
    "file": llm_behavior_eval.__file__,
    "version": llm_behavior_eval.__version__,
    "path": [str(p) for p in llm_behavior_eval.__path__],
    "packages": {
        name: importlib.util.find_spec(name).origin for name in sys.argv[1:]
    },
}))
"""
    packages = {
        package: distribution.package_directory(package) / "__init__.py"
        for distribution in members()
        for package in distribution.packages
    }
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    # The test's own interpreter running the code above.
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code, *packages],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
        env=env,
    )
    found = json.loads(result.stdout)
    assert found["file"] == str(ROOT / NAMESPACE / "__init__.py")
    assert found["version"] == root().version
    assert found["path"] == [str(ROOT / NAMESPACE)]
    assert found["packages"] == {name: str(path) for name, path in packages.items()}


# License checks


def make_distribution(
    tmp_path: Path, license_files: str = 'license-files = ["LICENSE"]\n'
) -> Distribution:
    path = tmp_path / "source"
    path.mkdir()
    shutil.copy(ROOT / "LICENSE", path / "LICENSE")
    (path / "pyproject.toml").write_text(
        '[project]\nname = "llm-behavior-eval-fake"\nversion = "1"\n'
        'license = "MIT"\n' + license_files
    )
    return Distribution(path)


def write_wheel(directory: Path, files: dict[str, bytes]) -> Path:
    path = directory / "llm_behavior_eval_fake-1-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return path


def write_sdist(directory: Path, files: dict[str, bytes]) -> Path:
    path = directory / "llm_behavior_eval_fake-1.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        for name, data in files.items():
            source = directory / "member"
            source.write_bytes(data)
            archive.add(source, arcname=name)
            source.unlink()
    return path


def metadata(expression: str) -> bytes:
    return (
        f"Metadata-Version: 2.4\nName: x\nLicense-Expression: {expression}\n\n".encode()
    )


def test_license_check_accepts_correct_artifacts(tmp_path: Path) -> None:
    distribution = make_distribution(tmp_path)
    license_text = (ROOT / "LICENSE").read_bytes()
    out = tmp_path / "dist"
    out.mkdir()
    write_wheel(
        out,
        {
            "x-1.dist-info/METADATA": metadata("MIT"),
            "x-1.dist-info/licenses/LICENSE": license_text,
        },
    )
    write_sdist(out, {"x-1/PKG-INFO": metadata("MIT"), "x-1/LICENSE": license_text})
    assert check_directory(out, [distribution]) == []


@pytest.mark.parametrize(
    ("files", "problem"),
    [
        ({"x-1.dist-info/METADATA": metadata("MIT")}, "LICENSE is missing"),
        (
            {
                "x-1.dist-info/METADATA": metadata("Apache-2.0"),
                "x-1.dist-info/licenses/LICENSE": b"",
            },
            "License-Expression 'Apache-2.0'",
        ),
        (
            {
                "x-1.dist-info/METADATA": metadata("MIT"),
                "x-1.dist-info/licenses/LICENSE": b"other",
            },
            "differs from the source",
        ),
        ({"x-1.dist-info/licenses/LICENSE": b""}, "no METADATA"),
    ],
)
def test_license_check_reports_problems(
    tmp_path: Path, files: dict[str, bytes], problem: str
) -> None:
    distribution = make_distribution(tmp_path)
    out = tmp_path / "dist"
    out.mkdir()
    problems = check_artifact(write_wheel(out, files), distribution)
    assert any(problem in found for found in problems), problems


@pytest.mark.parametrize("license_files", ["", "license-files = []\n"])
def test_license_check_wants_license_files(tmp_path: Path, license_files: str) -> None:
    distribution = make_distribution(tmp_path, license_files)
    out = tmp_path / "dist"
    out.mkdir()
    files = {
        "x-1.dist-info/METADATA": metadata("MIT"),
        "x-1.dist-info/licenses/LICENSE": (ROOT / "LICENSE").read_bytes(),
    }
    problems = check_artifact(write_wheel(out, files), distribution)
    assert problems == [
        "llm-behavior-eval-fake: project.license-files must list the license text"
    ]


def test_license_check_wants_one_wheel_and_one_sdist(tmp_path: Path) -> None:
    distribution = make_distribution(tmp_path)
    out = tmp_path / "dist"
    out.mkdir()
    (out / "unrelated-1-py3-none-any.whl").write_bytes(b"")
    problems = check_directory(out, [distribution])
    assert "llm-behavior-eval-fake: expected one wheel and one sdist, found []" in (
        problems
    )
    assert "unrelated-1-py3-none-any.whl: not a distribution of this repository" in (
        problems
    )


def test_license_check_allows_an_unpublished_distribution_to_be_absent(
    tmp_path: Path,
) -> None:
    # The release workflow removes unpublished distributions before checking.
    distribution = make_distribution(
        tmp_path,
        'license-files = ["LICENSE"]\n[tool.llm-behavior-eval]\nunpublished = "git"\n',
    )
    out = tmp_path / "dist"
    out.mkdir()
    assert check_directory(out, [distribution]) == []
    # Built, it is checked like any other: a wheel alone is a problem.
    write_wheel(out, {"x-1.dist-info/METADATA": metadata("MIT")})
    assert "llm-behavior-eval-fake: expected one wheel and one sdist, found " in (
        "\n".join(check_directory(out, [distribution]))
    )


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv to build")
def test_built_artifacts_carry_their_licenses(tmp_path: Path) -> None:
    common = next(m for m in members() if m.name == "llm-behavior-eval-common")
    out = tmp_path / "dist"
    ignore = shutil.ignore_patterns("*.egg-info", "build", "__pycache__")
    for source in (common.path, EXAMPLE):
        # A copy, so the build leaves nothing in the repository.
        copy = tmp_path / source.name
        shutil.copytree(source, copy, ignore=ignore)
        # uv from PATH, building a copy of a workspace member.
        subprocess.run(  # noqa: S603
            ["uv", "build", "--quiet", "--out-dir", str(out), str(copy)],  # noqa: S607
            check=True,
            cwd=tmp_path,
        )
    assert check_directory(out, [common, Distribution(EXAMPLE)]) == []
    # The wheels hold the package's modules and data, not its pyproject.toml.
    [common_wheel] = out.glob("llm_behavior_eval_common-*.whl")
    [example_wheel] = out.glob("llm_behavior_eval_example-*.whl")
    assert wheel_files(common_wheel) == {
        f"{NAMESPACE}/common/{path.name}" for path in common.path.glob("*.py")
    }
    assert wheel_files(example_wheel) == {
        f"{NAMESPACE}/example/{name}"
        for name in ["__init__.py", "task.py", "README.md", "target_metrics.json"]
    }


def wheel_files(path: Path) -> set[str]:
    """A wheel's files outside its ``.dist-info`` directory."""
    with zipfile.ZipFile(path) as archive:
        return {
            name
            for name in archive.namelist()
            if not name.split("/", 1)[0].endswith(".dist-info")
        }


def test_package_tests_reject_an_unknown_distribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["run_package_tests.py", "llm-behavior-eval-nope"])
    with pytest.raises(
        SystemExit, match="Not workspace members: llm-behavior-eval-nope"
    ):
        run_package_tests.main()


def test_package_tests_rebuild_every_workspace_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """uv caches a member's wheel by its pyproject.toml alone, so each run rebuilds."""
    commands: list[list[str]] = []

    def run(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        commands.append(args)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(run_package_tests.subprocess, "run", run)
    monkeypatch.setattr(sys, "argv", ["run_package_tests.py"])
    run_package_tests.main()
    assert commands
    names = [member.name for member in members()]
    for args in commands:
        rebuilt = [
            args[index + 1]
            for index, arg in enumerate(args)
            if arg == "--reinstall-package"
        ]
        assert rebuilt == names


def test_package_tests_from_wheels_install_each_distribution_fresh(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--wheels: a new environment per distribution, its wheels, the index's newest."""
    workspace = members()
    for member in workspace:
        stem = normalize(member.name).replace("-", "_")
        (tmp_path / f"{stem}-{member.version}-py3-none-any.whl").touch()
    commands: list[list[str]] = []

    def run(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        commands.append(args)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(run_package_tests.subprocess, "run", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_package_tests.py",
            "--wheels",
            str(tmp_path),
            "--python",
            "3.15",
            "--",
            "-q",
        ],
    )
    run_package_tests.main()
    tested = [
        member
        for member in workspace
        if any(path.is_file() for path in benchmark_test_files(member))
    ]
    assert len(commands) == 3 * len(tested)
    cooldown = root().pyproject["tool"]["uv"]["exclude-newer"]
    for member, start in zip(tested, range(0, len(commands), 3), strict=True):
        venv, install, test = commands[start : start + 3]
        assert venv[:5] == ["uv", "venv", "--quiet", "--python", "3.15"]
        environment = Path(venv[5])
        assert install[:4] == ["uv", "pip", "install", "--python"]
        assert install[install.index("--exclude-newer") + 1] == cooldown
        wheels = {Path(arg) for arg in install if arg.endswith(".whl")}
        expected = run_package_tests.with_workspace_requirements(member, workspace)
        assert wheels == {run_package_tests.wheel(tmp_path, dist) for dist in expected}
        assert test[0] == str(environment / "bin" / "pytest")
        assert test[-1] == "-q"


def test_workspace_requirements_include_every_member_required() -> None:
    workspace = members()
    names = {normalize(member.name) for member in workspace}
    for member in workspace:
        closure = run_package_tests.with_workspace_requirements(member, workspace)
        assert closure[0] == member
        required = {
            normalize(requirement_name(requirement))
            for requirement in member.requirements
        } & names
        assert required <= {normalize(dist.name) for dist in closure}


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--wheels", "dist"], "--wheels and --python go together"),
        (["--python", "3.15"], "--wheels and --python go together"),
        (["--wheels"], "--wheels needs a value"),
    ],
)
def test_package_tests_wheel_options_go_together(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], message: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["run_package_tests.py", *argv])
    with pytest.raises(SystemExit, match=message):
        run_package_tests.main()


def test_install_check_options(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[str | None, Path]] = []
    monkeypatch.setattr(
        check_installs, "check_all", lambda group, work: calls.append((group, work))
    )
    app = typer.Typer()
    app.command()(check_installs.main)
    keep = tmp_path / "keep"
    result = CliRunner().invoke(app, ["--group", "security", "--keep", str(keep)])
    assert result.exit_code == 0, result.output
    assert calls == [("security", keep.resolve())]
    assert keep.is_dir()  # --keep leaves the work directory in place
    result = CliRunner().invoke(app, [])
    assert result.exit_code == 0, result.output
    group, work = calls[-1]
    assert group is None
    assert not work.exists()  # without --keep it is removed
    help_text = CliRunner().invoke(app, ["--help"]).output
    assert "Stage the benchmark in this group" in help_text
    assert "Work here and keep the files" in help_text


@pytest.mark.parametrize(
    ("project", "message"),
    [
        ('name = "x"', r"project\.version\n  Field required"),
        (
            'name = "x"\nversion = 1',
            r"project\.version\n  Input should be a valid string",
        ),
        ('name = "x"\nversion = "1"\ndependencies = "y"', r"project\.dependencies"),
    ],
)
def test_pyproject_is_validated_once_with_its_path(
    tmp_path: Path, project: str, message: str
) -> None:
    (tmp_path / "pyproject.toml").write_text(f"[project]\n{project}\n")
    distribution = Distribution(tmp_path)
    with pytest.raises(ValueError, match=message) as error:
        distribution.config  # noqa: B018 (validation runs on first access)
    assert str(tmp_path / "pyproject.toml") in str(error.value)
