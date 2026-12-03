"""The dependency audit's baseline: parsing, matching and expiry."""

import datetime
import json
import re
import tomllib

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


# Early updates: [tool.uv] exclude-newer-package overrides for a fixed release
# the cooldown would otherwise hold back.

NOW = datetime.datetime(2026, 12, 2, 12, tzinfo=datetime.UTC)
WEEK = datetime.timedelta(days=7)
CUTOFF = "2026-11-26T10:00:00Z"


def early(package: str = "semver", cutoff: str = CUTOFF, **fields: str) -> str:
    values = {"version": "3.1.3", "advisory": "GHSA-1", "reason": "why"} | fields
    return (
        f'[[early-update]]\npackage = "{package}"\nversion = "{values["version"]}"\n'
        f'advisory = "{values["advisory"]}"\ncutoff = {cutoff}\n'
        f'reason = "{values["reason"]}"\n'
    )


def check(text: str, overrides: dict, locked: dict | None = None) -> list[str]:
    return audit.check_early_updates(
        audit.parse_early_updates(text),
        overrides,
        {"semver": {"3.1.3"}} if locked is None else locked,
        WEEK,
        NOW,
    )


def test_a_matching_early_update_passes() -> None:
    assert check(early(), {"semver": CUTOFF}) == []
    # Nothing to check without overrides.
    assert check("", {}) == []


@pytest.mark.parametrize(
    ("text", "overrides", "locked", "message"),
    [
        ("", {"semver": CUTOFF}, None, "has no \\[\\[early-update\\]\\] entry"),
        (early(), {}, None, "has no \\[tool.uv\\] exclude-newer-package"),
        (early(), {"semver": "30 days"}, None, "as a timestamp"),
        (early(), {"semver": False}, None, "as a timestamp"),
        (early(), {"semver": "2026-11-27T00:00:00Z"}, None, "differs from"),
        (early(), {"semver": CUTOFF}, {"semver": {"3.2.0"}}, "not exactly 3.1.3"),
        (
            early(cutoff="2026-11-20T00:00:00Z"),
            {"semver": "2026-11-20T00:00:00Z"},
            None,
            "now admits .* remove the override",
        ),
    ],
)
def test_early_update_problems(
    text: str, overrides: dict, locked: dict | None, message: str
) -> None:
    [problem] = check(text, overrides, locked)
    assert re.search(message, problem), problem


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (early().replace('reason = "why"\n', ""), "needs"),
        (early(cutoff='"2026-11-26T10:00:00Z"'), "offset date-time"),
        (early(cutoff="2026-11-26T10:00:00"), "offset date-time"),
        (early(reason=""), "non-empty"),
        (early() + early(package="Semver"), "is repeated"),
    ],
)
def test_early_update_entry_errors(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        audit.parse_early_updates(text)


def fake_osv(listed: str, affected: set[str]):
    def osv(path: str, payload: dict | None = None) -> dict:
        if path.startswith("vulns/"):
            return {
                "id": "GHSA-1",
                "aliases": ["CVE-1"],
                "affected": [{"package": {"name": listed, "ecosystem": "PyPI"}}],
            }
        assert payload is not None
        hit = payload["version"] in affected
        return {"vulns": [{"id": "PYSEC-9", "aliases": ["GHSA-1"]}] if hit else []}

    return osv


def test_the_early_update_must_be_the_fix() -> None:
    entries = audit.parse_early_updates(early())
    assert audit.check_fixes(entries, fake_osv("semver", {"3.1.1"})) == []
    [affected] = audit.check_fixes(entries, fake_osv("semver", {"3.1.3"}))
    assert "as affected" in affected
    [unlisted] = audit.check_fixes(entries, fake_osv("other", set()))
    assert "does not list it for semver" in unlisted


def test_cooldown() -> None:
    assert audit.cooldown({"exclude-newer": "7 days"}) == WEEK
    with pytest.raises(ValueError, match="exclude-newer"):
        audit.cooldown({"exclude-newer": "P7D"})


def test_the_repository_early_updates_are_consistent() -> None:
    # Offline: the overrides and entries match; OSV is checked by the CI job.
    uv = tomllib.loads(audit.PYPROJECT.read_text(encoding="utf-8"))["tool"]["uv"]
    entries = audit.parse_early_updates(audit.BASELINE.read_text(encoding="utf-8"))
    problems = audit.check_early_updates(
        entries,
        uv.get("exclude-newer-package", {}),
        audit.locked_versions(audit.LOCK.read_text(encoding="utf-8")),
        audit.cooldown(uv),
        # The cutoffs' own deadline is the CI job's to enforce, not this test's.
        min((e.cutoff for e in entries), default=NOW),
    )
    assert problems == []
