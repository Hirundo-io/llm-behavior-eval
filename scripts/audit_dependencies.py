"""Audit every locked dependency against a baseline of known advisories.

Runs ``uv audit --frozen`` over ``uv.lock`` (every workspace distribution,
extra and group) against OSV. For local builds it also queries OSV for
both the exact build and its public version. It compares the findings with
``.github/audit-baseline.toml``. Fails when:

* a finding is not in the baseline: a new advisory, or a baselined advisory
  at another locked version than the one its entry was triaged for (an entry
  names the package and its exact locked version);
* a baseline entry has expired: triage it again, then fix, drop or renew it;
* ``uv audit`` could not audit (a network or service error).

A baseline entry that no longer matches a finding is reported, so it can be
removed, without failing the check.

It also checks the early updates: the packages ``[tool.uv]
exclude-newer-package`` in the root ``pyproject.toml`` lets past the
``exclude-newer`` cooldown, because the release that fixes an advisory is newer
than the cooldown allows. Each needs an ``[[early-update]]`` entry in the
baseline file naming the package, the advisory, the locked version it admits,
its cutoff and a reason. The check fails when:

* an override and the entries don't match one to one, with the same cutoff,
  or a cutoff is not a timestamp (a duration or ``false`` would admit any
  newer release);
* ``uv.lock`` does not lock the package at exactly the entry's version;
* OSV does not list the advisory for the package, or lists the locked version
  as affected by it. For the December 2026 OpenSSL advisory, check the
  affected upstream library, exact enabling wheels and loaded backend instead.
  For the HTTPX2 2.18.2 pair only, check both publisher advisories on OSV
  404 and require both reviewed wheels and clean OSV version queries;
* the cooldown now admits the cutoff by itself, so the override is no longer
  needed: remove it and its entry.

Usage: ``uv run python scripts/audit_dependencies.py``.
"""

import datetime
import hashlib
import json
import re
import subprocess
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import cryptography
from cryptography.hazmat.backends.openssl.backend import backend

from workspace import ROOT, normalize

BASELINE = ROOT / ".github" / "audit-baseline.toml"
PYPROJECT = ROOT / "pyproject.toml"
LOCK = ROOT / "uv.lock"
OSV = "https://api.osv.dev/v1"
AUDIT = (
    "uv", "audit", "--frozen", "--output-format", "json",
    "--preview-features", "audit-command,json-output",
)  # fmt: skip


@dataclass(frozen=True)
class Finding:
    """One advisory reported for a locked package version."""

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


@dataclass(frozen=True)
class EarlyUpdate:
    """One ``[[early-update]]``: a fix admitted before the cooldown ends."""

    package: str
    version: str
    """The locked version admitted to fix or enable the security update."""
    advisory: str
    cutoff: datetime.datetime
    """The override's timestamp: the fixed release's upload time."""
    reason: str


def parse_early_updates(text: str) -> list[EarlyUpdate]:
    """The baseline file's ``[[early-update]]`` entries.

    Args:
        text: The baseline TOML: ``[[early-update]]`` tables with
            ``package``, ``version``, ``advisory``, ``reason`` and ``cutoff``
            (an offset date-time, such as ``2026-11-26T10:00:00Z``).

    Returns:
        The entries, in file order.

    Raises:
        ValueError: An entry lacks a field, has the wrong type, or repeats
            a package.
    """
    entries: list[EarlyUpdate] = []
    for index, table in enumerate(tomllib.loads(text).get("early-update", [])):
        where = f"early-update[{index}]"
        if set(table) != {"package", "version", "advisory", "cutoff", "reason"}:
            raise ValueError(
                f"{where} needs package, version, advisory, cutoff and reason"
            )
        cutoff = table["cutoff"]
        if not isinstance(cutoff, datetime.datetime) or cutoff.tzinfo is None:
            raise ValueError(
                f"{where}.cutoff must be an offset date-time (2026-11-26T10:00:00Z)"
            )
        if not all(
            isinstance(table[key], str) and table[key]
            for key in ("package", "version", "advisory", "reason")
        ):
            raise ValueError(
                f"{where}: package, version, advisory and reason must be non-empty "
                "strings"
            )
        if any(normalize(e.package) == normalize(table["package"]) for e in entries):
            raise ValueError(f"{where}: {table['package']} is repeated")
        entries.append(
            EarlyUpdate(
                package=table["package"],
                version=table["version"],
                advisory=table["advisory"],
                cutoff=cutoff,
                reason=table["reason"],
            )
        )
    return entries


def cooldown(uv: dict[str, Any]) -> datetime.timedelta:
    """The ``[tool.uv] exclude-newer`` cooldown, written as ``"<N> days"``.

    Raises:
        ValueError: It is missing or written another way.
    """
    match = re.fullmatch(r"(\d+) days?", str(uv.get("exclude-newer", "")))
    if match is None:
        raise ValueError('[tool.uv] exclude-newer must be "<N> days"')
    return datetime.timedelta(days=int(match.group(1)))


def locked_versions(lock_text: str) -> dict[str, set[str]]:
    """Every locked version of each package in ``uv.lock``, by normalized name."""
    versions: dict[str, set[str]] = {}
    for package in tomllib.loads(lock_text).get("package", []):
        if "version" in package:
            versions.setdefault(normalize(package["name"]), set()).add(
                package["version"]
            )
    return versions


def check_early_updates(
    entries: list[EarlyUpdate],
    overrides: dict[str, Any],
    locked: dict[str, set[str]],
    window: datetime.timedelta,
    now: datetime.datetime,
) -> list[str]:
    """Problems with the early updates, apart from what OSV says.

    Args:
        entries: The ``[[early-update]]`` entries.
        overrides: ``[tool.uv] exclude-newer-package`` from the root
            ``pyproject.toml``.
        locked: ``locked_versions`` of ``uv.lock``.
        window: The ``exclude-newer`` cooldown.
        now: The time to check the cooldown against.

    Returns:
        One message per problem; empty when every override is justified.
    """
    problems = []
    by_package = {normalize(e.package): e for e in entries}
    cutoffs: dict[str, datetime.datetime] = {}
    for package, value in overrides.items():
        try:
            cutoff = datetime.datetime.fromisoformat(str(value))
        except ValueError:
            cutoff = None
        if not isinstance(value, str) or cutoff is None or cutoff.tzinfo is None:
            problems.append(
                f"exclude-newer-package {package} = {value!r}: give the fixed "
                "release's upload time as a timestamp (2026-11-26T10:00:00Z), "
                "not a duration or false"
            )
            continue
        cutoffs[normalize(package)] = cutoff
        if normalize(package) not in by_package:
            problems.append(
                f"exclude-newer-package {package} has no [[early-update]] entry "
                "in .github/audit-baseline.toml"
            )
    for name, entry in by_package.items():
        where = f"early-update {entry.package} ({entry.advisory})"
        if name not in cutoffs:
            if not any(normalize(p) == name for p in overrides):
                problems.append(f"{where} has no [tool.uv] exclude-newer-package")
            continue
        if cutoffs[name] != entry.cutoff:
            problems.append(
                f"{where}: cutoff {entry.cutoff.isoformat()} differs from "
                f"exclude-newer-package {cutoffs[name].isoformat()}"
            )
        if locked.get(name, set()) != {entry.version}:
            problems.append(
                f"{where}: uv.lock locks {sorted(locked.get(name, set()))}, "
                f"not exactly {entry.version}"
            )
        if entry.cutoff <= now - window:
            problems.append(
                f"{where}: the {window.days}-day cooldown now admits releases up to "
                f"{entry.cutoff.isoformat()}; remove the override and its entry"
            )
    return problems


def osv_get(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """GET (or, with ``payload``, POST) one OSV API document."""
    return _document(f"{OSV}/{path}", payload)


def upstream_advisory(ghsa: str) -> dict[str, Any]:
    """Read a public advisory from the publisher's repository."""
    return _document(
        f"https://api.github.com/repos/pydantic/httpx2/security-advisories/{ghsa}"
    )


def _document(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(  # noqa: S310 (fixed HTTPS endpoints)
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
        if not url.startswith(f"{OSV}/") and response.url != url:
            raise ValueError("Unexpected advisory redirect")
        return json.load(response)


def query_findings(
    package: str, version: str, osv: Callable[..., dict[str, Any]]
) -> list[Finding]:
    """Query the build and its public version, retaining the locked version for triage.

    A local version sorts after the public version in an OSV last_affected
    range. Keep the exact query too, since an advisory can name a build.
    """
    findings = []
    for candidate in dict.fromkeys((version, version.partition("+")[0])):
        query: dict[str, Any] = {
            "package": {"name": package, "ecosystem": "PyPI"},
            "version": candidate,
        }
        tokens = set()
        while True:
            page = osv("query", query)
            if "error" in page or "code" in page:
                raise ValueError(f"OSV query failed for {package} {candidate}")
            for record in page.get("vulns", []):
                findings.append(
                    Finding(
                        package=package,
                        version=version,
                        id=record["id"],
                        aliases=frozenset(record.get("aliases") or ()),
                        summary=record.get("summary") or "",
                    )
                )
            if not (token := page.get("next_page_token")):
                break
            if token in tokens:
                raise ValueError(f"OSV repeated a page for {package} {candidate}")
            tokens.add(token)
            query = {**query, "page_token": token}
    return findings


def include_local_builds(
    findings: list[Finding],
    locked: dict[str, set[str]],
    osv: Callable[..., dict[str, Any]] = osv_get,
) -> list[Finding]:
    """Supplement the frozen audit once per local build across all platforms."""
    combined = list(findings)
    seen = {(f.package, f.version, f.id) for f in findings}
    for package, versions in locked.items():
        for version in sorted(versions):
            if "+" not in version:
                continue
            for finding in query_findings(package, version, osv):
                key = (package, version, finding.id)
                if key not in seen:
                    combined.append(finding)
                    seen.add(key)
    return combined


def check_fixes(
    entries: list[EarlyUpdate], osv: Callable[..., dict[str, Any]] = osv_get
) -> list[str]:
    """Problems OSV shows: the advisory must name the package, and the
    entry's version must not be affected by it.

    Args:
        entries: The ``[[early-update]]`` entries.
        osv: Reads an OSV API path, POSTing the optional payload
            (``osv_get``; tests pass a fake).

    Returns:
        One message per entry whose version OSV does not show as the fix.
    """
    problems = []
    for entry in entries:
        where = f"early-update {entry.package} ({entry.advisory})"
        try:
            record = osv(f"vulns/{entry.advisory}")
        except urllib.error.HTTPError as error:
            problems.append(f"{where}: OSV has no such advisory ({error.code})")
            continue
        names = {
            normalize(affected.get("package", {}).get("name", ""))
            for affected in record.get("affected", [])
            if affected.get("package", {}).get("ecosystem") == "PyPI"
        }
        if normalize(entry.package) not in names:
            problems.append(f"{where}: OSV does not list it for {entry.package}")
            continue
        advisory_names = {record.get("id"), *record.get("aliases", [])}
        if any(
            {finding.id, *finding.aliases} & advisory_names
            for finding in query_findings(entry.package, entry.version, osv)
        ):
            problems.append(
                f"{where}: OSV lists {entry.package} {entry.version} as affected; "
                "an early update must admit the fixed release"
            )
    return problems


# One temporary exception for a bundled library. The three MLflow wheels
# below are inseparable. The previous lock's mlflow 3.18.0 wheel requires
# cryptography<51,>=43.0.0. These are the reviewed 3.19.0 wheel hashes and
# release upload cutoffs. See the METADATA comparison in INSPECT_MIGRATION.md.
OPENSSL_ADVISORY = "https://openssl-library.org/news/secadv/20261201.txt"
OPENSSL_CVES = (
    "CVE-2026-120665",
    "CVE-2026-120666",
    "CVE-2026-120667",
    "CVE-2026-123780",
)
MLFLOW_WHEELS = {
    "mlflow": (
        "2026-12-21T05:22:11.734885Z",
        "sha256:d2886a303ba9b3d6c1704fbe20c79b78f3fc0bf1653b4d87cdb0250f5a0a2f71",
    ),
    "mlflow-skinny": (
        "2026-12-21T05:21:44.747493Z",
        "sha256:6c4995a16fabb466c76af5d2343f2b79719e352ce708fadff3f4d9066f012c70",
    ),
    "mlflow-tracing": (
        "2026-12-21T05:21:56.684958Z",
        "sha256:591867e2d28867c10511e73defc78585457fe1a409891ab0aede9e0b09cb5be1",
    ),
}
# Pin the other two releases by the full set of locked artifact URLs and
# SHA-256 digests (50 cryptography artifacts and two MSAL artifacts).
OPENSSL_RELEASES = {
    "cryptography": (
        "51.0.1",
        "874f0580616c590c157b84973d36cc9590204f069aae6ef341d33adb898f7b59",
    ),
    "msal": (
        "1.40.0",
        "c801cff1ff2e77f549cebc92b5e73f903acf05e7563fc4b92631118b735a98d0",
    ),
}


def check_openssl_update(
    entries: list[EarlyUpdate],
    packages: list[dict[str, Any]],
    runtime: tuple[str, str],
    osv: Callable[..., dict[str, Any]] = osv_get,
) -> list[str]:
    """Verify this exact dependency chain without treating MLflow as vulnerable."""
    expected = {
        (name, "3.19.0", datetime.datetime.fromisoformat(cutoff))
        for name, (cutoff, _) in MLFLOW_WHEELS.items()
    }
    if (
        any(e.advisory != OPENSSL_ADVISORY for e in entries)
        or {(e.package, e.version, e.cutoff) for e in entries} != expected
    ):
        return ["OpenSSL requires the three exact MLflow 3.19.0 early updates"]
    if runtime != ("51.0.1", "OpenSSL 4.1.1"):
        return ["expected cryptography 51.0.1 loading OpenSSL 4.1.1"]
    # Only the retired Azure extra pulled in MSAL. If present, it still has
    # to match the reviewed release and all its artifact hashes.
    releases = OPENSSL_RELEASES.copy()
    if not any(normalize(p["name"]) == "msal" for p in packages):
        del releases["msal"]
    names = MLFLOW_WHEELS.keys() | releases.keys()
    selected = [p for p in packages if normalize(p["name"]) in names]
    locked = {p["name"]: p for p in selected}
    if (
        len(selected) != len(names)
        or locked.keys() != names
        or any(p["source"] != {"registry": "https://pypi.org/simple"} for p in selected)
    ):
        return ["expected a single PyPI release for each OpenSSL update package"]
    for name, (_, digest) in MLFLOW_WHEELS.items():
        p = locked[name]
        if (
            p["version"] != "3.19.0"
            or "sdist" in p
            or [w["hash"] for w in p["wheels"]] != [digest]
        ):
            return [f"unverified {name} wheel for the OpenSSL update"]
    for name, (version, digest) in releases.items():
        p = locked[name]
        artifacts = sorted((a["url"], a["hash"]) for a in [*p["wheels"], p["sdist"]])
        if (
            p["version"] != version
            or hashlib.sha256(json.dumps(artifacts).encode()).hexdigest() != digest
        ):
            return [f"unverified {name} release for the OpenSSL update"]
    required = [
        {"name": n} for n in ("cryptography", "mlflow-skinny", "mlflow-tracing")
    ]
    if any(dep not in locked["mlflow"]["dependencies"] for dep in required):
        return ["missing MLflow dependencies for the OpenSSL update"]
    for cve in OPENSSL_CVES:
        record = osv(f"vulns/{cve}")
        versions = {
            version
            for affected in record.get("affected", [])
            if any(
                r.get("repo") == "https://github.com/openssl/openssl"
                for r in affected.get("ranges", [])
            )
            for version in affected.get("versions", [])
        }
        if (
            record.get("id") != cve
            or record.get("withdrawn")
            or OPENSSL_ADVISORY
            not in {ref["url"] for ref in record.get("references", [])}
            or not {"openssl-4.0.3", "openssl-4.1.0"} <= versions
            or "openssl-4.1.1" in versions
        ):
            return [
                f"{cve}: missing or conflicting OSV evidence for the OpenSSL update"
            ]
    return []


# Temporary proof for the 2.18.2 pair only. The reviewed HTTPX2 wheel
# METADATA pins httpcore2==2.18.2 outside Emscripten. See INSPECT_MIGRATION.md.
HTTP_ADVISORIES = ("GHSA-wwwj-544w-g5v6", "GHSA-h5wf-h55x-73m2")
HTTP_WHEELS = {
    "httpx2": (
        "2026-12-23T19:01:53.317160Z",
        "sha256:fd5a5442460e9ee9ca8c20cb8a804353a6405b53ede0deb63eecc530e357acc9",
    ),
    "httpcore2": (
        "2026-12-23T19:01:52.039051Z",
        "sha256:cd1679a427a9ae15145b8c5489d38f1a2e3eaf800c6172ad5047c4eb0fececf9",
    ),
}


def check_http_update(
    entries: list[EarlyUpdate],
    packages: list[dict[str, Any]],
    osv: Callable[..., dict[str, Any]] = osv_get,
    github: Callable[[str], dict[str, Any]] = upstream_advisory,
) -> list[str]:
    """Accept only the reviewed pair and published fixes during OSV indexing lag."""
    expected = {
        (name, "2.18.2", datetime.datetime.fromisoformat(cutoff), HTTP_ADVISORIES[0])
        for name, (cutoff, _) in HTTP_WHEELS.items()
    }
    if (
        len(entries) != 2
        or {(e.package, e.version, e.cutoff, e.advisory) for e in entries} != expected
    ):
        return ["HTTPX2 requires the two exact 2.18.2 early updates"]
    for name, (_, digest) in HTTP_WHEELS.items():
        matches = [p for p in packages if normalize(p["name"]) == name]
        if len(matches) != 1:
            return [f"expected one locked {name} release"]
        p = matches[0]
        wheels = p.get("wheels", [])
        if (
            p["version"] != "2.18.2"
            or p["source"] != {"registry": "https://pypi.org/simple"}
            or "sdist" in p
            or len(wheels) != 1
            or wheels[0]["hash"] != digest
            or not wheels[0]["url"].startswith(
                "https://files.pythonhosted.org/packages/"
            )
        ):
            return [f"unverified {name} 2.18.2 wheel"]
        if (
            name == "httpx2"
            and {"name": "httpcore2", "marker": "sys_platform != 'emscripten'"}
            not in p["dependencies"]
        ):
            return ["missing HTTPX2 dependency on HTTPcore2"]
        if query_findings(name, "2.18.2", osv):
            return [f"OSV reports affected {name} 2.18.2"]
    for ghsa in HTTP_ADVISORIES:
        try:
            record = osv(f"vulns/{ghsa}")
        except urllib.error.HTTPError as error:
            if error.code != 404 or error.url != f"{OSV}/vulns/{ghsa}":
                raise
            advisory = github(ghsa)
            if (
                advisory.get("ghsa_id") != ghsa
                or advisory.get("html_url")
                != f"https://github.com/pydantic/httpx2/security/advisories/{ghsa}"
                or advisory.get("state") != "published"
                or not advisory.get("published_at")
                or advisory.get("withdrawn_at", "missing") is not None
                or len(advisory.get("vulnerabilities", [])) != 1
                or advisory["vulnerabilities"][0]["package"]
                != {"ecosystem": "pip", "name": "httpx2"}
                or advisory["vulnerabilities"][0]["vulnerable_version_range"]
                != "<= 2.18.1"
                or advisory["vulnerabilities"][0]["patched_versions"] != "2.18.2"
            ):
                return [f"{ghsa}: missing or conflicting upstream evidence"]
            print(f"{ghsa}: OSV 404, verified publisher's advisory for HTTPX2 2.18.2")
        else:
            if (
                ghsa not in {record.get("id"), *record.get("aliases", [])}
                or record.get("withdrawn")
                or not any(
                    affected["package"]["ecosystem"] == "PyPI"
                    and normalize(affected["package"]["name"]) == "httpx2"
                    and any(
                        event.get("fixed") == "2.18.2"
                        for r in affected.get("ranges", [])
                        for event in r["events"]
                    )
                    for affected in record.get("affected", [])
                )
            ):
                return [f"{ghsa}: conflicting OSV evidence for HTTPX2"]
    return []


def main() -> None:
    """Run the audit and compare it with the baseline.

    Raises:
        SystemExit: The audit failed, or found an advisory the baseline does
            not cover, or a baseline entry has expired, or an early update is
            unjustified or no longer needed.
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
    lock_text = LOCK.read_text(encoding="utf-8")
    locked = locked_versions(lock_text)
    findings = include_local_builds(parse_findings(result.stdout), locked)
    text = BASELINE.read_text(encoding="utf-8")
    baseline = parse_baseline(text)
    new, expired, unused = compare(findings, baseline, datetime.date.today())
    uv = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["tool"]["uv"]
    early = parse_early_updates(text)
    early_problems = check_early_updates(
        early,
        uv.get("exclude-newer-package", {}),
        locked,
        cooldown(uv),
        datetime.datetime.now(datetime.UTC),
    )
    http_entries = [e for e in early if e.advisory == HTTP_ADVISORIES[0]]
    if http_entries:
        early_problems += check_http_update(
            http_entries, tomllib.loads(lock_text)["package"]
        )
    early_problems += check_fixes(
        [e for e in early if e.advisory not in (OPENSSL_ADVISORY, HTTP_ADVISORIES[0])]
    )
    bundled = [e for e in early if e.advisory == OPENSSL_ADVISORY]
    openssl = backend.openssl_version_text()
    print(f"cryptography {cryptography.__version__} loaded {openssl}")
    # Keep checking the affected 4.x releases after the early updates expire.
    if re.match(r"OpenSSL (?:4\.0\.[0-3]|4\.1\.0)\b", openssl):
        early_problems.append(
            f"cryptography loads {openssl}, affected by {OPENSSL_ADVISORY}"
        )
    if bundled:
        early_problems += check_openssl_update(
            bundled,
            tomllib.loads(lock_text)["package"],
            (cryptography.__version__, " ".join(openssl.split()[:2])),
        )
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
    for problem in early_problems:
        print(f"::error title=early update::{problem}")
    print(
        f"{len(findings)} findings, {len(baseline)} baseline entries, "
        f"{len(new)} new, {len(expired)} expired; "
        f"{len(early)} early updates, {len(early_problems)} problems"
    )
    if new or expired or early_problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
