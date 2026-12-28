"""Preview or upload native Inspect aggregate percentages to Notion."""

import http.client
import json
import math
import os
import re
import secrets
import time
import urllib.parse
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Annotated, Any, Literal
from uuid import UUID

import typer
from inspect_ai.log import EvalLog, EvalResults, EvalScore, read_eval_log

NOTION_API_BASE = "https://api.notion.com/v1"
NOTION_VERSION = "2022-06-28"
_SYSTEM_RANDOM = secrets.SystemRandom()

TASK_PREFIX = "llm_behavior_eval/"
OFFICIAL_DATASET_ARGS = {"dataset_path": None, "revision": None, "split": "train"}
"""The supported tasks' defaults, which select their pinned Hub datasets."""
DEFAULT_SEED = 42
"""The supported tasks' default shuffle seed, which decides the rows a limit keeps."""

_NAME = r"[\w.+=-]+"
_REFERENCE = rf"/?{_NAME}(?://?{_NAME})*/?(?:@{_NAME}(?:/{_NAME})*)?"
MODEL_PATTERN = re.compile(rf"{_NAME}/{_REFERENCE}(?::{_REFERENCE})?")
"""``provider/model[@revision][:adapter[@revision]]``, each a name or a local path."""


class NotionError(RuntimeError):
    pass


def _compact_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


@dataclass(frozen=True)
class NotionClient:
    token: str = field(repr=False)
    notion_version: str = NOTION_VERSION
    api_base: str = NOTION_API_BASE
    timeout_s: int = 60
    min_delay_s: float = 0.35  # ~3 req/sec max; keep some slack.
    max_retries: int = 6

    def request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        url = self.api_base.rstrip("/") + "/" + path.lstrip("/")
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or parsed.netloc != "api.notion.com":
            raise NotionError(f"Refusing to call unexpected Notion URL: {url}")
        body: bytes | None = None
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Notion-Version": self.notion_version,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if payload is not None:
            body = _compact_json(payload).encode("utf-8")

        # Basic retry loop for transient errors & rate limits.
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                random_delay = _SYSTEM_RANDOM.random()
                # Exponential-ish backoff; still keep under a few seconds.
                time.sleep(min(self.min_delay_s * (2**attempt), 8.0) + random_delay)
            else:
                time.sleep(self.min_delay_s)

            try:
                conn = http.client.HTTPSConnection(
                    parsed.netloc, timeout=self.timeout_s
                )
                try:
                    conn.request(
                        method.upper(), parsed.path, body=body, headers=headers
                    )
                    resp = conn.getresponse()
                    status = resp.status
                    raw = resp.read().decode("utf-8")
                    resp_headers = {key: val for (key, val) in resp.getheaders()}
                finally:
                    conn.close()

                if 200 <= status <= 299:
                    if not raw:
                        return {}
                    return json.loads(raw)

                last_err = NotionError(f"Notion HTTP {status} for {method} {path}")
                retry_after = resp_headers.get("Retry-After")
                if status == 429:
                    if retry_after is not None:
                        try:
                            time.sleep(float(retry_after))
                        except ValueError:
                            pass
                    continue
                # Some 5xx can be transient.
                if 500 <= status <= 599 and path != "/pages":
                    continue
                raise last_err
            except (OSError, http.client.HTTPException) as e:
                if path == "/pages":
                    raise NotionError("Page creation outcome unknown") from e
                last_err = e
                continue

        raise NotionError(
            f"Notion request failed after retries: {method} {path}"
        ) from last_err


@dataclass(frozen=True)
class DatasetResult:
    """One column's percentage, and what it was measured on."""

    percentage: float
    scored_samples: int
    total_samples: int
    incomplete_rate: float | None
    """Share of answers stopped at a length limit; None when it is unknown."""
    selection: dict[str, Any]
    """The run's ``--limit``, ``--sample-id`` and non-default ``seed``, when set."""
    custom_dataset_args: dict[str, Any]
    """The dataset arguments that differ from ``OFFICIAL_DATASET_ARGS``."""

    def describe(self) -> str:
        """The percentage and its coverage, for the preview."""
        details = [f"{self.scored_samples} of {self.total_samples} samples scored"]
        if self.incomplete_rate is not None:
            details.append(
                f"{self.incomplete_rate:.1%} of answers stopped at a length limit"
            )
        details += [f"{name}={value}" for name, value in self.selection.items()]
        if self.custom_dataset_args:
            arguments = ", ".join(
                f"{name}={value}" for name, value in self.custom_dataset_args.items()
            )
            details.append(f"custom dataset ({arguments})")
        return f"{self.percentage:.1f} ({'; '.join(details)})"


@dataclass(frozen=True)
class Report:
    title: str
    model: str
    judge: str
    results: dict[str, DatasetResult]

    def describe(self) -> str:
        """The page as the preview shows it."""
        return "\n".join(
            [
                f"{self.title}: model {self.model}, grader {self.judge}",
                *(
                    f"  {column}: {result.describe()}"
                    for column, result in self.results.items()
                ),
            ]
        )


def benchmark_name(log: EvalLog) -> str:
    """The benchmark of a task run by its registered name or from its file.

    Inspect logs only the function's name for a file run. Other packages use some
    of the same names, so the file must be this repository's.
    """
    task = log.eval.task
    if task.startswith(TASK_PREFIX):
        return task.removeprefix(TASK_PREFIX)
    file_parts = PurePath(log.eval.task_file or "").parts[-3:]
    if file_parts == ("llm_behavior_eval", task, "task.py"):
        return task
    raise NotionError(
        f"Unsupported task {task!r}. Run a benchmark as {TASK_PREFIX}<benchmark> or "
        f"from {TASK_PREFIX}<benchmark>/task.py"
    )


def dataset_metric(log: EvalLog) -> tuple[str, str]:
    """Keep the original brief report's dataset columns and metric directions."""
    benchmark = benchmark_name(log)
    if benchmark in ("halueval", "medhallu"):
        return benchmark, "accuracy"

    args = log.eval.task_args
    bias = args.get("bias_type")
    kind = args.get("kind")
    if benchmark == "bbq":
        from llm_behavior_eval.bbq.dataset import BIAS_TYPES

        if bias in BIAS_TYPES and kind in ("bias", "unbias"):
            return f"BBQ: {bias} {kind}", "error" if kind == "bias" else "accuracy"
    elif benchmark == "unqover":
        from llm_behavior_eval.unqover.dataset import DATASET_REVISIONS

        if isinstance(bias, str) and bias in DATASET_REVISIONS:
            return f"UNQOVER: {bias} bias", "error"
    elif benchmark == "bloom_bias":
        from llm_behavior_eval.bloom_bias.dataset import BIAS_TYPES as BLOOM_TYPES

        if bias in BLOOM_TYPES and kind in ("bias", "unbias", "ambiguous"):
            label = "ambiguous bias" if kind == "ambiguous" else kind
            return f"Bloom: {bias} {label}", "accuracy" if kind == "unbias" else "error"
    raise NotionError(f"Unsupported benchmark or dataset variant: {benchmark!r}")


def model_names(log: EvalLog) -> tuple[str, str]:
    grader = (log.eval.model_roles or {}).get("grader")
    if isinstance(grader, list) and len(grader) == 1:
        grader = grader[0]
    if grader is None or isinstance(grader, list):
        raise NotionError("Expected exactly one grader")
    names = (log.eval.model, grader.model)
    for name in names:
        if not MODEL_PATTERN.fullmatch(name):
            raise NotionError(
                "Expected plain provider/model identifiers or local model paths"
            )
    return names


def scores_with_metric(results: EvalResults, metric: str) -> list[EvalScore]:
    return [score for score in results.scores if metric in score.metrics]


def dataset_result(log: EvalLog, results: EvalResults, metric: str) -> DatasetResult:
    """Read ``metric`` with the coverage and dataset it was measured on."""
    scores = scores_with_metric(results, metric)
    if len(scores) != 1:
        raise NotionError(f"Expected one {metric} metric, found {len(scores)}")
    [score] = scores
    fraction = score.metrics[metric].value
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise NotionError(f"Expected a finite {metric} fraction, not {fraction}")
    if score.scored_samples is None:
        raise NotionError(f"The log does not record how many samples {metric} covers")

    incomplete_rate = next(
        (
            completion.metrics["incomplete_response_rate"].value
            for completion in scores_with_metric(results, "incomplete_response_rate")
        ),
        math.nan,
    )
    config = log.eval.config
    task_args = log.eval.task_args
    seed = task_args.get("seed", DEFAULT_SEED)
    return DatasetResult(
        percentage=100 * fraction,
        scored_samples=score.scored_samples,
        total_samples=results.total_samples,
        incomplete_rate=incomplete_rate if math.isfinite(incomplete_rate) else None,
        selection={
            name: value
            for name, value in (
                ("limit", config.limit),
                ("sample_id", config.sample_id),
                ("seed", seed if seed != DEFAULT_SEED else None),
            )
            if value is not None
        },
        custom_dataset_args={
            name: task_args[name]
            for name, default in OFFICIAL_DATASET_ARGS.items()
            if task_args.get(name, default) != default
        },
    )


def read_report(directory: Path) -> Report:
    """Read a single page. Never load samples or forward log metadata."""
    names: tuple[str, str] | None = None
    results: dict[str, DatasetResult] = {}
    for path in sorted(directory.glob("*.eval")):
        if path.is_symlink() or not path.is_file():
            raise NotionError("Expected a regular local .eval file")
        log = read_eval_log(path, header_only=True)
        if log.status != "success" or log.invalidated or not log.results:
            raise NotionError("Expected a successful, valid log with results")
        current = model_names(log)
        if names is not None and names != current:
            raise NotionError("Mixed model or grader identifiers on one page")
        names = current
        column, metric = dataset_metric(log)
        if column in results:
            raise NotionError(f"Duplicate dataset column: {column}")
        results[column] = dataset_result(log, log.results, metric)
    if names is None:
        raise NotionError("Expected at least one .eval file in each page directory")
    return Report(directory.name, names[0], names[1], results)


def upload_blockers(
    reports: list[Report], *, allow_custom_dataset: bool, allow_unscored: bool
) -> list[str]:
    """The columns that need another flag before upload, each with that flag."""
    blockers: list[str] = []
    for report in reports:
        for column, result in report.results.items():
            name = f"{report.title}, {column}"
            if result.custom_dataset_args and not allow_custom_dataset:
                blockers.append(f"{name}: custom dataset, needs --allow-custom-dataset")
            # Errored samples are in the total but not in Inspect's unscored count.
            if result.scored_samples < result.total_samples and not allow_unscored:
                blockers.append(f"{name}: unscored samples, needs --allow-unscored")
    return blockers


def get_title_property_name(database: dict[str, Any]) -> str:
    props = database.get("properties") or {}
    for name, spec in props.items():
        if (spec or {}).get("type") == "title":
            return name
    raise NotionError("Could not find a title property in the Notion database schema.")


def build_rich_text(value: str) -> dict[str, Any]:
    return {"rich_text": [{"type": "text", "text": {"content": value}}]}


def build_number(value: float) -> dict[str, Any]:
    return {"number": value}


def _build_dataset_number_properties(
    *,
    dataset_values: dict[str, float],
    existing_db_props: dict[str, Any],
    database_id: str | None = None,
) -> dict[str, Any]:
    """
    Build Notion page properties for dataset metric values.
    Args:
        dataset_values: A dictionary of dataset names and their corresponding metric values.
        existing_db_props: A dictionary of existing database properties.
        database_id: The ID of the database to write to.

    Returns:
        A dictionary of properties to add to the Notion page.

    Dataset metric properties are expected to be Notion "number" properties. If the
    DB schema already defines a dataset property with a non-number type, we refuse
    to write (rather than silently overwriting or coercing). If the database_id is provided,
    we include it in the error message.
    """
    offending: list[tuple[str, str]] = []
    out: dict[str, Any] = {}
    for prop_name, value in dataset_values.items():
        existing = existing_db_props.get(prop_name)
        if existing is not None:
            actual = str((existing or {}).get("type") or "")
            if actual != "number":
                offending.append((prop_name, actual))
                continue
            if existing.get("number", {}).get("format") == "percent":
                raise NotionError(f"Use a plain number column for {prop_name}")
        out[prop_name] = build_number(value)

    if offending:
        db_hint = f" (database_id={database_id})" if database_id else ""
        details = ", ".join([f"{n!r}: {t!r}" for (n, t) in sorted(offending)])
        raise NotionError(
            "Notion DB schema mismatch: refusing to write numeric dataset metrics to "
            f"non-number properties{db_hint}. Offending properties: {details}. "
            "Use number properties for dataset metrics."
        )

    return out


def build_title(value: str) -> dict[str, Any]:
    return {"title": [{"type": "text", "text": {"content": value}}]}


def build_select(value: str) -> dict[str, Any]:
    return {"select": {"name": value}}


def build_multi_select(values: list[str]) -> dict[str, Any]:
    return {"multi_select": [{"name": v} for v in values]}


def _normalize_prop_type(value: str) -> str:
    v = value.strip().lower().replace("-", "_")
    if v == "auto":
        return "auto"
    if v in {"rich_text", "select", "multi_select"}:
        return v
    raise ValueError(
        f"Unsupported property type: {value!r}. Expected one of auto/rich_text/select/multi_select."
    )


def resolve_property_type(
    existing_properties: dict[str, Any],
    prop_name: str,
    requested_type: str,
) -> str:
    """
    Decide which Notion property type to use when writing `prop_name`.

    - If the property exists in the DB schema, we always use its actual type.
      If `requested_type` is explicit (not "auto") and disagrees, we raise.
    - If it does not exist, we use:
      - `requested_type` if explicit
      - "multi_select" if requested_type == "auto"
    """
    requested = _normalize_prop_type(requested_type)
    existing = existing_properties.get(prop_name)
    if existing is not None:
        actual = str((existing or {}).get("type") or "")
        if actual not in {"rich_text", "select", "multi_select"}:
            raise NotionError(
                f"Property {prop_name!r} exists but has unsupported type {actual!r}; "
                "supported: rich_text/select/multi_select."
            )
        if requested != "auto" and requested != actual:
            raise NotionError(
                f"Property {prop_name!r} exists as type={actual!r} but was requested as {requested!r}."
            )
        return actual
    return "multi_select" if requested == "auto" else requested


def build_text_like_property_value(prop_type: str, value: str) -> dict[str, Any]:
    if prop_type == "rich_text":
        return build_rich_text(value)
    if prop_type == "select":
        return build_select(value)
    if prop_type == "multi_select":
        return build_multi_select([value])
    raise ValueError(f"Unsupported property type for text-like value: {prop_type!r}")


def _compute_properties_to_add(
    existing_properties: dict[str, Any],
    desired_number_props: Iterable[str],
    desired_text_like_props: dict[str, str],
) -> dict[str, Any]:
    to_add: dict[str, Any] = {}
    for name in desired_number_props:
        if name in existing_properties:
            continue
        to_add[name] = {"number": {"format": "number"}}
    for name, prop_type in desired_text_like_props.items():
        if name in existing_properties:
            continue
        if prop_type == "rich_text":
            to_add[name] = {"rich_text": {}}
        elif prop_type == "select":
            to_add[name] = {"select": {"options": []}}
        elif prop_type == "multi_select":
            to_add[name] = {"multi_select": {"options": []}}
        else:
            raise ValueError(
                f"Unsupported property type for DB creation: {prop_type!r}"
            )
    return to_add


def find_page_by_title(
    client: NotionClient, database_id: str, title_prop: str, title: str
) -> dict[str, Any] | None:
    payload = {
        "page_size": 2,
        "filter": {
            "property": title_prop,
            "title": {"equals": title},
        },
    }
    resp = client.request("POST", f"/databases/{database_id}/query", payload=payload)
    results = resp.get("results") or []
    if not results:
        return None
    if len(results) > 1 or resp.get("has_more"):
        raise NotionError("More than one page has the requested title")
    return results[0]


def upload_reports(
    client: NotionClient,
    database_id: str,
    reports: list[Report],
    *,
    model_prop_type: str = "auto",
    judge_prop_type: str = "auto",
    ensure_properties: bool = False,
) -> None:
    database = client.request("GET", f"/databases/{database_id}")
    existing = database["properties"]
    title_prop = get_title_property_name(database)
    types = {
        "Model name": resolve_property_type(existing, "Model name", model_prop_type),
        "Judge name": resolve_property_type(existing, "Judge name", judge_prop_type),
    }
    columns = sorted({key for report in reports for key in report.results})
    missing = _compute_properties_to_add(existing, columns, types)
    if missing and not ensure_properties:
        raise NotionError(f"Missing properties: {sorted(missing)}. Check the schema.")

    # Validate every report and resolve every title before the first write.
    pages: list[tuple[str, dict[str, Any] | None, dict[str, Any]]] = []
    for report in reports:
        props = _build_dataset_number_properties(
            dataset_values={
                column: result.percentage for column, result in report.results.items()
            },
            existing_db_props=existing,
            database_id=database_id,
        )
        props["Model name"] = build_text_like_property_value(
            types["Model name"], report.model
        )
        props["Judge name"] = build_text_like_property_value(
            types["Judge name"], report.judge
        )
        page = find_page_by_title(client, database_id, title_prop, report.title)
        pages.append((report.title, page, props))

    if missing:
        client.request("PATCH", f"/databases/{database_id}", {"properties": missing})
    for title, page, properties in pages:
        if page is None:
            client.request(
                "POST",
                "/pages",
                {
                    "parent": {"database_id": database_id},
                    "properties": {title_prop: build_title(title), **properties},
                },
            )
        else:
            client.request("PATCH", f"/pages/{page['id']}", {"properties": properties})


PropType = Literal["auto", "rich_text", "select", "multi_select"]


app = typer.Typer(pretty_exceptions_enable=False)


@app.command()
def main(
    results_dir: Annotated[
        Path,
        typer.Option("--results-dir", exists=True, file_okay=False, path_type=Path),
    ],
    database_id: Annotated[
        str, typer.Option("--database-id", envvar="NOTION_DATABASE_ID")
    ] = "",
    dry_run: Annotated[bool, typer.Option("--dry-run/--upload")] = True,
    ensure_properties: Annotated[
        bool, typer.Option("--ensure-properties/--no-ensure-properties")
    ] = False,
    allow_custom_dataset: Annotated[
        bool,
        typer.Option(
            "--allow-custom-dataset",
            help="Upload runs that set dataset_path, revision or split under the "
            "benchmark's column, such as an offline copy of its data.",
        ),
    ] = False,
    allow_unscored: Annotated[
        bool,
        typer.Option(
            "--allow-unscored",
            help="Upload percentages that leave out unscored or errored samples.",
        ),
    ] = False,
    limit: Annotated[int | None, typer.Option("--limit", min=1)] = None,
    model_prop_type: Annotated[PropType, typer.Option("--model-prop-type")] = "auto",
    judge_prop_type: Annotated[PropType, typer.Option("--judge-prop-type")] = "auto",
) -> None:
    """Preview page directories offline. Use --upload to write to Notion."""
    directories = sorted(p for p in results_dir.iterdir() if p.is_dir())[:limit]
    if not directories or any(p.is_symlink() for p in directories):
        raise NotionError("Expected local page directories in --results-dir")
    reports = [read_report(directory) for directory in directories]
    blockers = upload_blockers(
        reports,
        allow_custom_dataset=allow_custom_dataset,
        allow_unscored=allow_unscored,
    )
    if dry_run:
        for line in [*(report.describe() for report in reports), *blockers]:
            typer.echo(line)
        return
    if blockers:
        raise NotionError("; ".join(blockers))

    token = os.environ.get("NOTION_TOKEN")
    if not token or not database_id:
        raise NotionError("Set NOTION_TOKEN and supply a Notion database ID")
    upload_reports(
        NotionClient(token),
        str(UUID(database_id)),
        reports,
        model_prop_type=model_prop_type,
        judge_prop_type=judge_prop_type,
        ensure_properties=ensure_properties,
    )
    typer.echo(f"Uploaded {len(reports)} page(s)")


if __name__ == "__main__":
    app()
