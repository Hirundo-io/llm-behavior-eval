"""Before a release upload (re)starts, check which files the index already has.

Usage: ``uv run python scripts/check_published.py dist --index https://pypi.org``.

A release run can stop partway: the index accepted some files, then refused or
lost the rest. ``deploy_to_pypi.yaml`` resumes it by re-running the failed
publish job, which downloads the same build artifact, so the files are the
bytes the first attempt uploaded. For each wheel and sdist in the directory,
this asks the index's JSON API (``<index>/pypi/<name>/<version>/json``) for the
files it has for that name and version:

* not on the index: kept, to be uploaded;
* on the index with the same SHA-256: verified as already accepted and removed
  from the directory, so the upload skips it;
* on the index with a different SHA-256: an error, and nothing is removed. An
  index never accepts a second file under the same name, so the release cannot
  be completed from these files: release a new version instead.

The index is never written to. With ``GITHUB_OUTPUT`` set, the number of files
left to upload is written there as ``remaining``, so the workflow skips the
upload when it is zero. The JSON API can lag a just-accepted upload by a few
minutes; a file it does not list yet is kept and uploaded again, which an index
accepts without change when the bytes are the same (Warehouse answers a
re-upload with the same name, SHA-256 and BLAKE2 digest with 200 OK, and only
one with other bytes with "File already exists": ``_is_duplicate_file`` in
``warehouse/forklift/legacy.py``).

The publish job runs this script with its trusted-publishing token, so it
imports nothing from the repository and ``.github/CODEOWNERS`` gives it the
workflows' owners.
"""

import hashlib
import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer

Fetch = Callable[[str], dict[str, Any] | None]
"""Reads one JSON API URL: the decoded document, or None for a 404."""


@dataclass(frozen=True)
class Checked:
    """What the index has for each local file."""

    published: list[Path]
    """On the index with the same SHA-256."""
    unpublished: list[Path]
    """Not on the index."""
    problems: list[str]
    """Files on the index with different bytes, and unrecognized files."""


def name_and_version(path: Path) -> tuple[str, str]:
    """The distribution name (PEP 503 normal form) and version of an artifact.

    Args:
        path: A wheel (``<name>-<version>-<tags>.whl``) or an sdist
            (``<name>-<version>.tar.gz``), named as ``uv build`` names them.

    Returns:
        The normalized name and the version string.

    Raises:
        ValueError: ``path`` is neither a wheel nor an sdist.
    """
    if path.name.endswith(".whl"):
        name, version = path.name.split("-")[:2]
    elif path.name.endswith(".tar.gz"):
        name, _, version = path.name.removesuffix(".tar.gz").rpartition("-")
    else:
        raise ValueError(f"{path.name}: not a wheel or sdist")
    return normalize(name), version


def normalize(name: str) -> str:
    """A distribution name in PEP 503 normal form (as ``workspace.normalize``)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def sha256(path: Path) -> str:
    """The file's SHA-256, as hex."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_json(url: str) -> dict[str, Any] | None:
    """GET a JSON API document; None when the index has no such release.

    Raises:
        urllib.error.HTTPError: Any status but 200 and 404, so an index outage
            stops the release rather than reading as "not published".
    """
    try:
        # The index URL is https:// (main checks it), never a file or other scheme.
        with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def check_published(directory: Path, index: str, fetch: Fetch = fetch_json) -> Checked:
    """Compare every wheel and sdist in ``directory`` with the index's files.

    Args:
        directory: The release's build output.
        index: The index's base URL, such as ``https://pypi.org``.
        fetch: Reads a JSON API URL (``fetch_json``; tests pass a fake).

    Returns:
        The files already published with the same bytes, those not published,
        and the problems.
    """
    releases: dict[tuple[str, str], dict[str, str]] = {}
    published, unpublished, problems = [], [], []
    for path in sorted(directory.iterdir()):
        try:
            key = name_and_version(path)
        except ValueError as error:
            problems.append(str(error))
            continue
        if key not in releases:
            document = fetch(f"{index.rstrip('/')}/pypi/{key[0]}/{key[1]}/json")
            releases[key] = {
                file["filename"]: file["digests"]["sha256"]
                for file in (document or {}).get("urls", [])
            }
        remote = releases[key].get(path.name)
        if remote is None:
            unpublished.append(path)
        elif remote == sha256(path):
            published.append(path)
        else:
            problems.append(
                f"{path.name}: the index has this file with SHA-256 {remote}, but "
                f"the build's is {sha256(path)}; release a new version"
            )
    return Checked(published, unpublished, problems)


def main(
    directory: Annotated[Path, typer.Argument(help="The release's build output.")],
    index: Annotated[
        str, typer.Option(help="The index's base URL, such as https://pypi.org.")
    ],
) -> None:
    """Remove the files the index already has with the same bytes."""
    if not index.startswith("https://"):
        raise typer.BadParameter("the index URL must start with https://")
    checked = check_published(directory, index, fetch_json)
    for problem in checked.problems:
        typer.echo(problem, err=True)
    if checked.problems:
        raise typer.Exit(1)
    for path in checked.published:
        typer.echo(f"{path.name}: already on {index} with the same SHA-256; skipped")
        path.unlink()
    for path in checked.unpublished:
        typer.echo(f"{path.name}: not on {index}; to upload")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a") as file:
            file.write(f"remaining={len(checked.unpublished)}\n")


if __name__ == "__main__":
    typer.run(main)
