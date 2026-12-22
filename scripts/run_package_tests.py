"""Run each workspace member's tests in its own light environment.

For every workspace member with tests (``tests/test_inspect_<leaf>.py``, see
``workspace.benchmark_test_files``), runs::

    uv run --isolated --no-editable --package <distribution> --with pytest \
        --with openai pytest <its test files>

That environment holds the distribution, its declared dependencies, pytest and
``openai`` (the tests use Inspect's OpenAI-compatible providers, which a user
installs separately):
no legacy engine (torch, transformers) and no other benchmark, so a missing
dependency fails here. ``--no-editable`` installs the workspace members as
wheels, as users get them; Inspect then namespaces their tasks as
``llm_behavior_eval/<task>`` (it treats an editable module as part of a
package only when ``llm-behavior-eval`` itself is installed editable).
uv caches a workspace member's wheel by its ``pyproject.toml`` alone, so
``--reinstall-package`` rebuilds every member from the working tree each run;
otherwise an edit to a member's modules or data files would test the old wheel.

With ``--wheels <dir> --python <version>``, each distribution is instead
installed from the wheels ``uv build --all-packages`` wrote to ``<dir>`` (it
and the workspace distributions it requires), with every other dependency from
the package index, into a fresh environment on that Python, as a user
installing it there would get it. The index's newest releases are used, held
back by the same ``exclude-newer`` cooldown as ``uv.lock``, not the locked
versions: CI's ``newest-python`` job tests this way, because the lock is
resolved for the legacy engine too, whose pins have no wheels for the newest
Python yet. The tests run with that environment's ``pytest`` executable, so
the repository root (with the legacy ``llm_behavior_eval/__init__.py``) is not
on ``sys.path``.

Usage: ``uv run python scripts/run_package_tests.py [--wheels <dir> --python
<version>] [distribution ...]`` (all by default). Extra arguments after ``--``
go to pytest.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

from workspace import (
    ROOT,
    Distribution,
    benchmark_test_files,
    members,
    normalize,
    requirement_name,
    root,
)


def command(
    distribution: str,
    tests: list[str],
    pytest_args: list[str],
    rebuild: list[str],
) -> list[str]:
    """The ``uv run`` command that tests one distribution in its light environment.

    Args:
        distribution: The workspace member's name.
        tests: Its test files, relative to the repository root.
        pytest_args: Extra arguments for pytest.
        rebuild: The workspace members to rebuild from the working tree rather
            than reuse from uv's cache (those not in the environment are ignored).

    Returns:
        The command line.
    """
    return [
        "uv",
        "run",
        "--isolated",
        "--no-editable",
        "--locked",
        *(option for name in rebuild for option in ("--reinstall-package", name)),
        "--package",
        distribution,
        "--with",
        "pytest",
        # The tests use Inspect's OpenAI-compatible providers, which need it; the
        # distributions leave it to the user.
        "--with",
        "openai",
        "pytest",
        *tests,
        *pytest_args,
    ]


def with_workspace_requirements(
    distribution: Distribution, workspace: list[Distribution]
) -> list[Distribution]:
    """A distribution and every workspace member it requires, directly or not.

    Args:
        distribution: A workspace member.
        workspace: Every workspace member.

    Returns:
        The distribution first, then the members it requires.
    """
    by_name = {normalize(member.name): member for member in workspace}
    found: dict[str, Distribution] = {}
    pending = [distribution]
    while pending:
        current = pending.pop(0)
        if normalize(current.name) in found:
            continue
        found[normalize(current.name)] = current
        pending.extend(
            by_name[name]
            for name in (
                normalize(requirement_name(requirement))
                for requirement in current.requirements
            )
            if name in by_name
        )
    return list(found.values())


def wheel(directory: Path, distribution: Distribution) -> Path:
    """The wheel ``uv build`` wrote for a distribution's current version.

    Raises:
        SystemExit: There is no such wheel, or more than one.
    """
    stem = f"{normalize(distribution.name).replace('-', '_')}-{distribution.version}-"
    found = sorted(directory.glob(f"{stem}*.whl"))
    if len(found) != 1:
        raise SystemExit(
            f"{directory}: expected one wheel for {distribution.name} "
            f"{distribution.version}, found {len(found)}"
        )
    return found[0]


def wheel_commands(
    wheels: list[Path], python: str, environment: Path
) -> tuple[list[str], list[str]]:
    """The commands that create a fresh environment and install the wheels into it.

    Args:
        wheels: The distribution's wheel and its workspace requirements' wheels.
        python: The Python version to create the environment with.
        environment: Where to create it.

    Returns:
        The ``uv venv`` and the ``uv pip install`` command lines.
    """
    cooldown = str(root().pyproject["tool"]["uv"]["exclude-newer"])
    return (
        ["uv", "venv", "--quiet", "--python", python, str(environment)],
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(environment / "bin" / "python"),
            "--exclude-newer",
            cooldown,
            *(str(path) for path in wheels),
            "pytest",
            # As in command(): the tests use Inspect's OpenAI-compatible providers.
            "openai",
        ],
    )


def options(args: list[str]) -> tuple[Path | None, str | None, set[str], list[str]]:
    """Split the command line into ``--wheels``, ``--python``, names and pytest arguments."""
    pytest_args = args[args.index("--") + 1 :] if "--" in args else []
    own = args[: args.index("--")] if "--" in args else args
    values: dict[str, str] = {}
    names: set[str] = set()
    position = 0
    while position < len(own):
        if own[position] in ("--wheels", "--python"):
            if position + 1 == len(own):
                raise SystemExit(f"{own[position]} needs a value")
            values[own[position]] = own[position + 1]
            position += 2
        else:
            names.add(own[position])
            position += 1
    if ("--wheels" in values) != ("--python" in values):
        raise SystemExit("--wheels and --python go together")
    wheels = Path(values["--wheels"]) if "--wheels" in values else None
    return wheels, values.get("--python"), names, pytest_args


def run_from_wheels(
    distribution: Distribution,
    workspace: list[Distribution],
    tests: list[str],
    pytest_args: list[str],
    wheels: Path,
    python: str,
) -> int:
    """Test one distribution installed from its wheel, with the index's dependencies.

    Returns:
        The first failing command's exit status, or 0.
    """
    paths = [
        wheel(wheels, member)
        for member in with_workspace_requirements(distribution, workspace)
    ]
    with tempfile.TemporaryDirectory() as directory:
        environment = Path(directory) / "venv"
        steps = [
            *wheel_commands(paths, python, environment),
            [str(environment / "bin" / "pytest"), *tests, *pytest_args],
        ]
        for step in steps:
            # uv and the new environment's pytest; the arguments come from this
            # repository and this script's command line.
            status = subprocess.run(step, cwd=ROOT).returncode  # noqa: S603
            if status:
                return status
    return 0


def main() -> None:
    wheels, python, selected, pytest_args = options(sys.argv[1:])
    workspace = members()
    names = [member.name for member in workspace]
    unknown = selected - set(names)
    if unknown:
        # A misspelled name would otherwise run nothing and exit 0.
        raise SystemExit(f"Not workspace members: {', '.join(sorted(unknown))}")
    failed = []
    for member in workspace:
        if selected and member.name not in selected:
            continue
        tests = [path for path in benchmark_test_files(member) if path.is_file()]
        if not tests:
            print(f"{member.name}: no tests")
            continue
        relative = [path.relative_to(ROOT).as_posix() for path in tests]
        print(f"{member.name}: {' '.join(relative)}", flush=True)
        if wheels is not None and python is not None:
            status = run_from_wheels(
                member, workspace, relative, pytest_args, wheels, python
            )
        else:
            # `uv run ... pytest` (see command()); pytest_args come from this
            # script's own command line.
            status = subprocess.run(  # noqa: S603
                command(member.name, relative, pytest_args, names), cwd=ROOT
            ).returncode
        if status:
            failed.append(member.name)
    if failed:
        raise SystemExit(f"Failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
