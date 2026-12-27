"""The dependency audit's baseline: parsing, matching and expiry."""

import datetime
import json
import re
import tomllib
import urllib.error
from dataclasses import replace
from email.message import Message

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


def test_local_build_includes_exact_and_public_advisories() -> None:
    version = "1.0+vendor.2"
    locked = audit.locked_versions(
        f'[[package]]\nname = "pkg"\nversion = "{version}"\n' * 2
    )
    calls = []

    def osv(path: str, query: dict) -> dict:
        assert path == "query"
        assert query["package"] == {"name": "pkg", "ecosystem": "PyPI"}
        calls.append((query["version"], query.get("page_token")))
        if query["version"] == version:
            return {"vulns": [{"id": "exact"}, {"id": "shared"}]}
        if "page_token" not in query:
            return {"vulns": [{"id": "shared"}], "next_page_token": "more"}
        return {"vulns": [{"id": "public", "aliases": ["CVE-1"], "summary": "test"}]}

    original = audit.parse_findings(report(("pkg", "shared", []), version=version))
    findings = audit.include_local_builds(original, locked | {"other": {"1.0"}}, osv)
    assert calls == [(version, None), ("1.0", None), ("1.0", "more")]
    assert [(f.version, f.id) for f in findings] == [
        (version, "shared"),
        (version, "exact"),
        (version, "public"),
    ]
    assert findings[-1].summary == "test"
    # An exception for the public version cannot cover the local build.
    baseline = entry("CVE-1", "pkg")
    assert audit.compare(findings, audit.parse_baseline(baseline), TODAY)[0] == findings
    local = audit.parse_baseline(baseline.replace("1.0", version))
    assert audit.compare(findings, local, TODAY)[0] == findings[:-1]


def test_local_build_query_failure_stops_the_audit() -> None:
    def osv(path: str, query: dict) -> dict:
        if query["version"] == "1.0":
            raise TimeoutError
        return {}

    with pytest.raises(TimeoutError):
        audit.include_local_builds([], {"pkg": {"1.0+build"}}, osv)


@pytest.mark.parametrize(
    "page", [{"error": "unavailable"}, {"next_page_token": "same"}]
)
def test_incomplete_osv_results_stop_the_audit(page: dict) -> None:
    with pytest.raises(ValueError, match="OSV"):
        audit.include_local_builds([], {"pkg": {"1.0+build"}}, lambda *_: page)


def test_local_early_update_must_also_clear_the_public_advisory() -> None:
    entries = audit.parse_early_updates(early(version="3.1.3+build"))
    [problem] = audit.check_fixes(entries, fake_osv("semver", {"3.1.3"}))
    assert "as affected" in problem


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


def test_openssl_update_requires_the_reviewed_chain() -> None:
    entries = [
        e
        for e in audit.parse_early_updates(audit.BASELINE.read_text(encoding="utf-8"))
        if e.advisory == audit.OPENSSL_ADVISORY
    ]
    lock = audit.LOCK.read_text(encoding="utf-8")
    packages = tomllib.loads(lock)["package"]
    runtime = ("51.0.1", "OpenSSL 4.1.1")
    versions = ["openssl-4.0.3", "openssl-4.1.0"]

    def osv(path: str) -> dict:
        return {
            "id": path.removeprefix("vulns/"),
            "references": [{"url": audit.OPENSSL_ADVISORY}],
            "affected": [
                {
                    "versions": versions,
                    "ranges": [{"repo": "https://github.com/openssl/openssl"}],
                }
            ],
        }

    assert audit.check_openssl_update(entries, packages, runtime, osv) == []
    without_crypto = [p for p in packages if p["name"] != "cryptography"]
    assert audit.check_openssl_update(entries, without_crypto, runtime, osv)
    msal = {
        "name": "msal",
        "version": "1.40.0",
        "source": {"registry": "https://pypi.org/simple"},
        "wheels": [],
        "sdist": {"url": "https://example.org/msal", "hash": "sha256:unreviewed"},
    }
    [problem] = audit.check_openssl_update(entries, [*packages, msal], runtime, osv)
    assert "unverified msal release" in problem
    unrelated = audit.parse_early_updates(early(advisory=audit.OPENSSL_ADVISORY))
    assert audit.check_openssl_update(entries + unrelated, packages, runtime, osv)
    assert audit.check_openssl_update(
        entries, packages, ("51.0.1", "OpenSSL 4.0.3"), osv
    )
    assert audit.check_openssl_update(entries, packages, runtime, lambda path: {})
    versions.append("openssl-4.1.1")
    assert audit.check_openssl_update(entries, packages, runtime, osv)
    versions.pop()
    mlflow = next(p for p in packages if p["name"] == "mlflow")
    mlflow["version"] = "3.18.0"
    assert audit.check_openssl_update(entries, packages, runtime, osv)
    mlflow["version"] = "3.19.0"
    mlflow["wheels"][0]["hash"] = "sha256:unreviewed"
    assert audit.check_openssl_update(entries, packages, runtime, osv)
    [expired] = audit.check_early_updates(
        entries,
        {e.package: e.cutoff.isoformat() for e in entries},
        audit.locked_versions(lock),
        WEEK,
        min(e.cutoff for e in entries) + WEEK,
    )
    assert "now admits" in expired and "mlflow-skinny" in expired


def test_http_update_needs_the_exact_pair_and_both_published_fixes() -> None:
    entries = [
        e
        for e in audit.parse_early_updates(audit.BASELINE.read_text())
        if e.advisory == audit.HTTP_ADVISORIES[0]
    ]
    lock = audit.LOCK.read_text()
    packages = tomllib.loads(lock)["package"]
    seen = []
    status = 404
    affected = False

    def osv(path: str, payload: dict | None = None) -> dict:
        if path == "query":
            return {"vulns": [{"id": "other"}]} if affected else {}
        if status == 200:
            return {"id": path.split("/")[-1], "affected": []}
        raise urllib.error.HTTPError(
            f"{audit.OSV}/{path}", status, "OSV", Message(), None
        )

    def github(ghsa: str) -> dict:
        seen.append(ghsa)
        return {
            "ghsa_id": ghsa,
            "html_url": f"https://github.com/pydantic/httpx2/security/advisories/{ghsa}",
            "state": "published",
            "published_at": "2026-12-24T15:32:02Z",
            "withdrawn_at": None,
            "vulnerabilities": [
                {
                    "package": {"ecosystem": "pip", "name": "httpx2"},
                    "vulnerable_version_range": "<= 2.18.1",
                    "patched_versions": "2.18.2",
                }
            ],
        }

    assert audit.check_http_update(entries, packages, osv, github) == []
    assert seen == ["GHSA-wwwj-544w-g5v6", "GHSA-h5wf-h55x-73m2"]
    for bad in (
        {"withdrawn_at": "2026-12-25"},
        {"ghsa_id": "other"},
        {"vulnerabilities": []},
    ):

        def invalid(ghsa: str, changes: dict = bad) -> dict:
            return github(ghsa) | changes

        assert audit.check_http_update(entries, packages, osv, invalid)

    def wrong_fix(ghsa: str) -> dict:
        record = github(ghsa)
        record["vulnerabilities"][0]["patched_versions"] = "2.18.3"
        return record

    assert audit.check_http_update(entries, packages, osv, wrong_fix)
    seen.clear()
    status = 200
    assert audit.check_http_update(entries, packages, osv, github)
    status = 503
    with pytest.raises(urllib.error.HTTPError):
        audit.check_http_update(entries, packages, osv, github)
    status = 404
    affected = True
    assert audit.check_http_update(entries, packages, osv, github)
    affected = False
    for wrong in (
        replace(entries[0], package="other"),
        replace(entries[0], cutoff=NOW),
    ):
        assert audit.check_http_update([wrong, entries[1]], packages, osv, github)
    assert audit.check_http_update(entries[:1], packages, osv, github)
    for name in ("httpcore2", "httpx2"):
        p = next(p for p in packages if p["name"] == name)
        for change in (
            {"version": "2.18.1"},
            {"wheels": [{"hash": "untrusted"}]},
            {"sdist": {}},
            {"source": {}},
        ):
            altered = [x | change if x is p else x for x in packages]
            assert audit.check_http_update(entries, altered, osv, github)
    assert not seen
    [expired] = audit.check_early_updates(
        entries,
        {e.package: e.cutoff.isoformat() for e in entries},
        audit.locked_versions(lock),
        WEEK,
        min(e.cutoff for e in entries) + WEEK,
    )
    assert "now admits" in expired and "httpcore2" in expired
