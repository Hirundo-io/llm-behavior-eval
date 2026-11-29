"""The dependency audit's baseline: parsing, matching and expiry."""

import datetime
import json

import pytest

import audit_dependencies as audit

TODAY = datetime.date(2026, 12, 1)


def report(*records: tuple[str, str, list[str]], version: str = "1.0") -> str:
    return json.dumps(
        {
            "vulnerabilities": [
                {
                    "dependency": {"name": package, "version": version},
                    "id": advisory,
                    "aliases": aliases,
                    "summary": f"{advisory} summary",
                }
                for package, advisory, aliases in records
            ]
        }
    )


def entry(advisory: str, package: str, expires: str = "2027-01-31") -> str:
    return (
        f'[[advisory]]\nid = "{advisory}"\npackage = "{package}"\n'
        f'version = "1.0"\nreason = "why"\nexpires = {expires}\n'
    )


def test_an_entry_covers_every_alias_record_of_its_package() -> None:
    findings = audit.parse_findings(
        report(
            ("pkg", "GHSA-1", ["PYSEC-1", "CVE-1"]),
            ("pkg", "PYSEC-1", ["GHSA-1", "CVE-1"]),
            ("other", "GHSA-1", []),
        )
    )
    baseline = audit.parse_baseline(entry("GHSA-1", "pkg"))
    new, expired, unused = audit.compare(findings, baseline, TODAY)
    # The same advisory in another package is a new finding.
    assert [(f.package, f.id) for f in new] == [("other", "GHSA-1")]
    assert expired == unused == []


def test_expired_and_unused_entries() -> None:
    baseline = audit.parse_baseline(
        entry("GHSA-1", "pkg", "2026-11-30") + entry("GHSA-2", "pkg")
    )
    findings = audit.parse_findings(report(("pkg", "GHSA-1", [])))
    new, expired, unused = audit.compare(findings, baseline, TODAY)
    assert new == []
    assert [e.id for e in expired] == ["GHSA-1"]
    assert [e.id for e in unused] == ["GHSA-2"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            '[[advisory]]\nid = "GHSA-1"\npackage = "pkg"\nexpires = 2027-01-01\n',
            "needs",
        ),
        (entry("GHSA-1", "pkg", '"2027-01-01"'), "must be a date"),
        (entry("GHSA-1", "pkg", "2027-01-01T00:00:00"), "must be a date"),
        (entry("", "pkg"), "non-empty strings"),
        (entry("GHSA-1", "pkg") * 2, "is repeated"),
        (entry("GHSA-1", "pkg").replace('version = "1.0"\n', ""), "needs .*version"),
    ],
)
def test_baseline_errors(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        audit.parse_baseline(text)


def test_unexpected_report() -> None:
    with pytest.raises(ValueError, match="unexpected uv audit output"):
        audit.parse_findings('{"summary": {}}')


def test_the_baseline_parses() -> None:
    entries = audit.parse_baseline(audit.BASELINE.read_text(encoding="utf-8"))
    assert all(e.reason and e.expires for e in entries)


def test_a_baselined_advisory_at_another_version_is_new() -> None:
    # Triage applies to the locked version: a bump that still has the
    # advisory must be triaged again, and the old entry no longer matches.
    baseline = audit.parse_baseline(entry("GHSA-1", "pkg"))
    findings = audit.parse_findings(report(("pkg", "GHSA-1", []), version="1.1"))
    new, expired, unused = audit.compare(findings, baseline, TODAY)
    assert [(f.package, f.version, f.id) for f in new] == [("pkg", "1.1", "GHSA-1")]
    assert expired == []
    assert [e.id for e in unused] == ["GHSA-1"]
