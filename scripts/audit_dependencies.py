"""Audit every locked dependency against a baseline of known advisories.

Runs ``uv audit --frozen`` over ``uv.lock`` (every workspace distribution,
extra and group) against OSV and compares its findings with
``.github/audit-baseline.toml``. Fails when:

* a finding is not in the baseline: a new advisory, or a baselined advisory
  at another locked version than the one its entry was triaged for (an entry
  names the package and its exact locked version);
* a baseline entry has expired: triage it again, then fix, drop or renew it;
* ``uv audit`` could not audit (a network or service error).

A baseline entry that no longer matches a finding is reported, so it can be
removed, without failing the check.

Usage: ``uv run python scripts/audit_dependencies.py``.
"""

import datetime
import json
import subprocess
from dataclasses import dataclass

import tomllib

from workspace import ROOT

BASELINE = ROOT / ".github" / "audit-baseline.toml"
AUDIT = (
    "uv", "audit", "--frozen", "--output-format", "json",
    "--preview-features", "audit-command,json-output",
)  # fmt: skip


@dataclass(frozen=True)
class Finding:
    """One advisory ``uv audit`` reports for a locked package version."""

    package: str
    version: str
    id: str
    aliases: frozenset[str]
    summary: str


@dataclass(frozen=True)
class Accepted:
    """One baseline entry: an advisory accepted for one locked package version."""

    id: str
    package: str
    version: str
    """The locked version the triage applies to; another version is new."""
    reason: str
    expires: datetime.date


def parse_findings(report: str) -> list[Finding]:
    """The findings in ``uv audit --output-format json`` output.

    Args:
        report: The JSON report.

    Returns:
        One finding per reported vulnerability record.

    Raises:
        ValueError: The report is not the JSON shape this script reads.
    """
    try:
        records = json.loads(report)["vulnerabilities"]
        return [
            Finding(
                package=record["dependency"]["name"],
                version=record["dependency"]["version"],
                id=record["id"],
                aliases=frozenset(record.get("aliases") or ()),
                summary=record.get("summary") or "",
            )
            for record in records
        ]
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"unexpected uv audit output: {error!r}") from error


def parse_baseline(text: str) -> list[Accepted]:
    """The baseline's entries.

    Args:
        text: The baseline TOML: ``[[advisory]]`` tables with ``id``,
            ``package``, ``version``, ``reason`` and ``expires`` (a date), and
            an optional ``summary``.

    Returns:
        The entries, in file order.

    Raises:
        ValueError: An entry lacks a field, has the wrong type, or repeats.
    """
    entries = []
    seen = set()
    for index, table in enumerate(tomllib.loads(text).get("advisory", [])):
        where = f"advisory[{index}]"
        if set(table) - {"summary"} != {
            "id",
            "package",
            "version",
            "reason",
            "expires",
        }:
            raise ValueError(f"{where} needs id, package, version, reason and expires")
        if not isinstance(table["expires"], datetime.date) or isinstance(
            table["expires"], datetime.datetime
        ):
            raise ValueError(f"{where}.expires must be a date (YYYY-MM-DD)")
        if not all(
            isinstance(table[key], str) and table[key]
            for key in ("id", "package", "version", "reason")
        ):
            raise ValueError(
                f"{where}: id, package, version and reason must be non-empty strings"
            )
        key = (table["package"], table["version"], table["id"])
        if key in seen:
            raise ValueError(
                f"{where}: {table['id']} for {table['package']} "
                f"{table['version']} is repeated"
            )
        seen.add(key)
        entries.append(
            Accepted(
                id=table["id"],
                package=table["package"],
                version=table["version"],
                reason=table["reason"],
                expires=table["expires"],
            )
        )
    return entries


def compare(
    findings: list[Finding], baseline: list[Accepted], today: datetime.date
) -> tuple[list[Finding], list[Accepted], list[Accepted]]:
    """Match findings with baseline entries.

    An entry covers a finding for its package at its exact version whose ID
    or any alias is the entry's ``id``, so one entry covers an advisory's
    GHSA, PYSEC and CVE records, and an upgrade or downgrade that still has
    the advisory is a new finding to triage.

    Args:
        findings: What ``uv audit`` reported.
        baseline: The accepted advisories.
        today: The date to check expiry against.

    Returns:
        The findings no entry covers, the expired entries, and the entries
        that cover no finding.
    """
    used: set[Accepted] = set()
    new = []
    for finding in findings:
        names = {finding.id, *finding.aliases}
        covering = [
            entry
            for entry in baseline
            if entry.package == finding.package
            and entry.version == finding.version
            and entry.id in names
        ]
        used.update(covering)
        if not covering:
            new.append(finding)
    expired = [entry for entry in baseline if entry.expires < today]
    unused = [entry for entry in baseline if entry not in used]
    return new, expired, unused


def main() -> None:
    """Run the audit and compare it with the baseline.

    Raises:
        SystemExit: The audit failed, or found an advisory the baseline does
            not cover, or a baseline entry has expired.
    """
    # A fixed uv command (AUDIT) on this repository's lock.
    result = subprocess.run(  # noqa: S603
        AUDIT, cwd=ROOT, capture_output=True, text=True
    )
    # uv audit exits 1 when it finds advisories and 2 when it could not audit.
    if result.returncode not in (0, 1):
        raise SystemExit(
            f"uv audit failed (exit {result.returncode}):\n{result.stderr}"
        )
    findings = parse_findings(result.stdout)
    baseline = parse_baseline(BASELINE.read_text(encoding="utf-8"))
    new, expired, unused = compare(findings, baseline, datetime.date.today())
    for entry in unused:
        print(
            f"::warning title=audit baseline::{entry.id} ({entry.package} {entry.version}) "
            "is no longer reported; remove it from the baseline"
        )
    for finding in new:
        print(
            f"::error title=uv audit::{finding.package} {finding.version}: "
            f"{finding.id} {finding.summary}"
        )
    for entry in expired:
        print(
            f"::error title=audit baseline::{entry.id} ({entry.package} {entry.version}) expired "
            f"on {entry.expires}: {entry.reason}"
        )
    print(
        f"{len(findings)} findings, {len(baseline)} baseline entries, "
        f"{len(new)} new, {len(expired)} expired"
    )
    if new or expired:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
