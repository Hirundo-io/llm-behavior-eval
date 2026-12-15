"""The repository's distributions, read from the uv workspace configuration.

The root ``pyproject.toml`` is the ``llm-behavior-eval`` distribution (the
legacy engine) and the workspace root; ``[tool.uv.workspace] members`` lists
the benchmark distributions and the shared package, each a directory inside
``llm_behavior_eval/`` that holds its package and its ``pyproject.toml`` (see "Packaging" in
``INSPECT_MIGRATION.md``). Tests and the scripts in this directory read the
layout from here rather than from hard-coded lists, so adding a benchmark
needs no edit to them.
"""

import re
import tomllib
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

ROOT = Path(__file__).resolve().parents[1]
NAMESPACE = "llm_behavior_eval"
"""The import package every distribution contributes to."""
ENTRY_POINT_GROUP = "inspect_ai"
EXAMPLE = ROOT / "tests" / "example_benchmark"
"""The synthetic benchmark distribution: never a workspace member."""

_REQUIREMENT_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def normalize(name: str) -> str:
    """A distribution name in PEP 503 normal form.

    Args:
        name: A distribution name as written (``llm_behavior_eval.Common``).

    Returns:
        Lowercase, with runs of ``-``, ``_`` and ``.`` as one ``-``.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_name(requirement: str) -> str:
    """The normalized distribution name a PEP 508 requirement string names.

    Args:
        requirement: A requirement (``"inspect-ai>=0.3.289"``).

    Returns:
        Its distribution name, normalized (``normalize``).

    Raises:
        ValueError: The string does not start with a distribution name.
    """
    match = _REQUIREMENT_NAME.match(requirement)
    if match is None:
        raise ValueError(f"not a requirement: {requirement!r}")
    return normalize(match.group(1))


class _Table(BaseModel):
    """A TOML table: the fields this module reads, strictly typed; others ignored."""

    model_config = ConfigDict(extra="ignore", frozen=True, strict=True)


class LicenseFile(_Table):
    """``license = { file = "..." }`` (the root distribution's legacy form)."""

    file: str


class Project(_Table):
    """The ``[project]`` fields this module reads."""

    name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    dependencies: list[str] = Field(default_factory=list)
    optional_dependencies: dict[str, list[str]] = Field(
        default_factory=dict, alias="optional-dependencies"
    )
    entry_points: dict[str, dict[str, str]] = Field(
        default_factory=dict, alias="entry-points"
    )
    license: str | LicenseFile | None = None
    license_files: list[str] = Field(default_factory=list, alias="license-files")


class Setuptools(_Table):
    """The ``[tool.setuptools]`` fields this module reads.

    ``packages`` is a list for a workspace member (empty for a group
    distribution) and a ``find`` table for the root, which this module does
    not read.
    """

    packages: list[str] | dict[str, Any] = Field(default_factory=list)
    package_dir: dict[str, str] = Field(default_factory=dict, alias="package-dir")


class UvWorkspace(_Table):
    """``[tool.uv.workspace]``."""

    members: list[str] = Field(default_factory=list)


class ConflictItem(_Table):
    """One item of a ``[tool.uv] conflicts`` set: a package, extra or group.

    ``package`` alone names a whole distribution; with ``extra`` or ``group``
    it names only that extra or group of the distribution (the base
    distributions can then share an environment).
    """

    package: str | None = None
    extra: str | None = None
    group: str | None = None


class Uv(_Table):
    """The ``[tool.uv]`` fields this module reads."""

    workspace: UvWorkspace | None = None
    conflicts: list[list[ConflictItem]] = Field(default_factory=list)


class Settings(_Table):
    """``[tool.llm-behavior-eval]``: this repository's own settings.

    Unknown keys are rejected: a misspelled ``unpublished`` would otherwise be
    ignored, and the distribution published.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    unpublished: str | None = Field(default=None, pattern=r"\S")
    """Why the distribution is never published (a non-blank reason)."""
    standalone: str | None = Field(default=None, pattern=r"\S")
    """Why the distribution is published on its own only (a non-blank reason)."""

    @model_validator(mode="after")
    def _published_or_not(self) -> "Settings":
        if self.unpublished is not None and self.standalone is not None:
            raise ValueError(
                "unpublished and standalone exclude each other: an unpublished "
                "distribution is not published at all"
            )
        return self


class Tool(_Table):
    """The ``[tool]`` tables this module reads."""

    setuptools: Setuptools = Setuptools()
    uv: Uv = Uv()
    llm_behavior_eval: Settings = Field(
        default_factory=Settings, alias="llm-behavior-eval"
    )


class PyProject(_Table):
    """A ``pyproject.toml``, as far as this module reads it."""

    project: Project
    tool: Tool = Tool()


def load_pyproject(directory: Path) -> dict[str, Any]:
    """Parse a project's ``pyproject.toml``, without validating it.

    Args:
        directory: The project directory.

    Returns:
        The parsed TOML document.

    Raises:
        FileNotFoundError: ``directory`` has no ``pyproject.toml``.
        tomllib.TOMLDecodeError: The file is not valid TOML.
    """
    with (directory / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)


def validate_pyproject(document: dict[str, Any], path: Path) -> PyProject:
    """The fields of a parsed ``pyproject.toml`` this module reads, validated.

    Args:
        document: The parsed TOML (``load_pyproject``).
        path: The file, for the error message.

    Returns:
        The typed fields.

    Raises:
        ValueError: A field this module reads is missing or has the wrong type;
            the message names ``path``.
    """
    try:
        return PyProject.model_validate(document)
    except ValidationError as error:
        raise ValueError(f"{path}: {error}") from error


@dataclass(frozen=True)
class Distribution:
    """One distribution of the repository: its directory and ``pyproject.toml``."""

    path: Path

    @cached_property
    def pyproject(self) -> dict[str, Any]:
        """The whole parsed ``pyproject.toml``, unvalidated (``config`` is typed)."""
        return load_pyproject(self.path)

    @cached_property
    def config(self) -> PyProject:
        """The fields of ``pyproject.toml`` this module reads, validated once.

        Raises:
            ValueError: The file lacks a field or has the wrong type (see
                ``validate_pyproject``).
        """
        return validate_pyproject(self.pyproject, self.path / "pyproject.toml")

    @property
    def project(self) -> Project:
        return self.config.project

    @property
    def name(self) -> str:
        return normalize(self.project.name)

    @property
    def version(self) -> str:
        return self.project.version

    @property
    def relative(self) -> str:
        """The directory relative to the repository root, in POSIX form."""
        return self.path.relative_to(ROOT).as_posix() or "."

    @property
    def is_root(self) -> bool:
        """The ``llm-behavior-eval`` distribution: the workspace root."""
        return self.path == ROOT

    @property
    def setuptools(self) -> Setuptools:
        return self.config.tool.setuptools

    @property
    def entry_points(self) -> dict[str, str]:
        """This distribution's ``inspect_ai`` entry points (name to value)."""
        return self.project.entry_points.get(ENTRY_POINT_GROUP, {})

    @property
    def is_metapackage(self) -> bool:
        """A group distribution: no modules, only dependencies on benchmarks."""
        return self.setuptools.packages == []

    @property
    def is_benchmark(self) -> bool:
        return bool(self.entry_points)

    @property
    def packages(self) -> list[str]:
        """The dotted packages a workspace member lists in ``[tool.setuptools]``.

        The first is the distribution's own package (``llm_behavior_eval.common``
        or ``llm_behavior_eval.[<group>.]<benchmark>``), any others its
        subpackages. Empty for a group distribution and for the root, which
        finds its packages instead.
        """
        packages = self.setuptools.packages
        return list(packages) if isinstance(packages, list) else []

    @property
    def top_packages(self) -> list[str]:
        """``packages`` without the subpackages of another listed package."""
        listed = self.packages
        return [
            package
            for package in listed
            if not any(package.startswith(f"{other}.") for other in listed)
        ]

    def package_directory(self, package: str) -> Path:
        """Where ``package``'s modules live, from ``[tool.setuptools] package-dir``.

        Args:
            package: One of ``packages`` (dotted).

        Returns:
            The directory, from the longest ``package-dir`` prefix that covers
            ``package``.

        Raises:
            ValueError: No ``package-dir`` entry covers ``package``.
        """
        mapping = self.setuptools.package_dir
        for prefix in sorted(mapping, key=len, reverse=True):
            if package == prefix or package.startswith(f"{prefix}."):
                rest = package[len(prefix) :].lstrip(".").split(".")
                return self.path.joinpath(mapping[prefix], *filter(None, rest))
        raise ValueError(f"{self.relative}: no package-dir entry for {package}")

    @property
    def unpublished(self) -> str | None:
        """Why the distribution is never published to PyPI, if it is not.

        ``[tool.llm-behavior-eval] unpublished = "<reason>"``, for example a
        direct Git dependency, which PyPI rejects. No other distribution may
        depend on it (see ``llm_behavior_eval/security/README.md``). An empty,
        blank or non-string value fails validation (see ``config``): it would
        give no reason, or read as published.
        """
        return self.config.tool.llm_behavior_eval.unpublished

    @property
    def standalone(self) -> str | None:
        """Why the distribution is published only on its own, if it is.

        ``[tool.llm-behavior-eval] standalone = "<reason>"``, for example a
        copyleft license the MIT distributions must not pull in: it is
        published to PyPI, but, as for an unpublished one, no other
        distribution (the root, a group) may depend on it. It cannot also be
        ``unpublished``.
        """
        return self.config.tool.llm_behavior_eval.standalone

    @property
    def installed_alone(self) -> bool:
        """Whether nothing may depend on it: unpublished, or standalone."""
        return self.unpublished is not None or self.standalone is not None

    @property
    def requirements(self) -> list[str]:
        return list(self.project.dependencies)

    @property
    def optional_requirements(self) -> dict[str, list[str]]:
        return {
            extra: list(requirements)
            for extra, requirements in self.project.optional_dependencies.items()
        }


def root() -> Distribution:
    """The ``llm-behavior-eval`` distribution (legacy engine, workspace root).

    Returns:
        The distribution at the repository root.
    """
    return Distribution(ROOT)


def members() -> list[Distribution]:
    """The workspace members (the shared package and every benchmark distribution), in the order listed.

    The root is not a member, although every member's directory is inside it;
    a group distribution's directory contains its benchmarks' directories.

    Returns:
        One distribution per ``[tool.uv.workspace] members`` entry.

    Raises:
        ValueError: The root ``pyproject.toml`` has no ``[tool.uv.workspace]``.
    """
    workspace = root().config.tool.uv.workspace
    if workspace is None:
        raise ValueError(f"{ROOT / 'pyproject.toml'}: no [tool.uv.workspace]")
    return [Distribution(ROOT / member) for member in workspace.members]


def benchmark_dependencies(
    group: Distribution, workspace: list[Distribution]
) -> list[Distribution]:
    """The benchmarks in ``workspace`` that ``group`` depends on, in its order.

    Other requirements (``llm-behavior-eval-common``, third-party packages)
    are left out.
    """
    by_name = {member.name: member for member in workspace}
    return [
        by_name[name]
        for name in map(requirement_name, group.requirements)
        if name in by_name and by_name[name].is_benchmark
    ]


def conflicting_packages(uv: Uv) -> set[str]:
    """The distributions a ``[tool.uv] conflicts`` entry names, normalized.

    A workspace member declared there conflicts with another (two forks of
    one distribution, say), so the two cannot share an environment: such a
    member may stay out of the dev group (see
    ``llm_behavior_eval/security/README.md``).

    Args:
        uv: The root ``pyproject.toml``'s ``[tool.uv]`` (``root().config.tool.uv``).

    Returns:
        The ``package`` of every item of every conflict set that names a whole
        distribution (items naming an ``extra`` or a ``group``, of a package
        or of the root, are left out: the base distributions do not conflict).
    """
    return {
        normalize(item.package)
        for conflict in uv.conflicts
        for item in conflict
        if item.package is not None and item.extra is None and item.group is None
    }


def root_is_editable() -> bool:
    """Whether ``llm-behavior-eval`` is installed editable here (``uv sync``)."""
    import json
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        direct_url = distribution("llm-behavior-eval").read_text("direct_url.json")
    except PackageNotFoundError:
        return False
    return bool(direct_url) and json.loads(direct_url).get("dir_info", {}).get(
        "editable", False
    )


def benchmark_test_files(distribution: Distribution) -> list[Path]:
    """The test modules that cover a distribution, by naming convention.

    ``tests/test_inspect_<leaf>.py`` for each top-level package whose last
    dotted component is ``<leaf>`` (``common`` for the shared code); none for
    a group distribution.

    Args:
        distribution: A workspace member.

    Returns:
        The expected test files, whether or not they exist.
    """
    leaves = [package.rsplit(".", 1)[-1] for package in distribution.top_packages]
    return [ROOT / "tests" / f"test_inspect_{leaf}.py" for leaf in leaves]


def main(
    unpublished: Annotated[
        bool,
        typer.Option(
            "--unpublished",
            help="List the names of the members never published instead.",
        ),
    ] = False,
) -> None:
    """List the workspace members' directories, one per line.

    Args:
        unpublished: Print the names of the members never published (the
            ones deploy_to_pypi.yaml leaves out) instead.
    """
    for member in members():
        if not unpublished:
            print(member.path)
        elif member.unpublished:
            print(member.name)


if __name__ == "__main__":
    typer.run(main)
