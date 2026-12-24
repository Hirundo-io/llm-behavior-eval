"""End-to-end verification of the installed visualization CLI.

Run explicitly in the visualization E2E job, which installs the locked browser
and MLflow test dependencies. No model provider or remote tracking service is
used. Only versioned Inspect Viz JavaScript/WASM assets may be fetched.
"""

import math
import re
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import distribution
from pathlib import Path

import pytest
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.analysis import evals_df
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import exact, mean
from playwright.sync_api import Browser, Error, Page, Route, expect, sync_playwright

from llm_behavior_eval import inspect_viz_mlflow as iv

# Inspect Viz's distributed runtime uses jsDelivr ESM imports. Require exact
# package versions for the transitive assets as well as the primary imports.
_VERSIONED_ASSET = re.compile(
    r"^https://cdn\.jsdelivr\.net/npm/(?:@[\w.-]+/)?[\w.-]+@"
    r"\d+\.\d+\.\d+(?:-[\w.-]+)?/"
)
_TASKS = ("alpha", "beta", "gamma")
_MODEL = "mockllm/chart-model"


def _mock_output(*args: object) -> ModelOutput:
    return ModelOutput.from_content(_MODEL, "yes")


def _evaluate(log_dir: Path) -> None:
    tasks = [
        Task(
            name=task,
            dataset=[
                Sample(id=index, input="Synthetic question", target=answer)
                for index, answer in enumerate(answers)
            ],
            scorer=exact(),
            metrics=[mean()],
        )
        for task, answers in zip(
            _TASKS, (("no", "no"), ("yes", "no"), ("yes", "yes")), strict=True
        )
    ]
    logs = inspect_eval(
        tasks,
        model=get_model(_MODEL, custom_outputs=_mock_output),
        log_dir=str(log_dir),
        display="none",
    )
    assert len(logs) == 3
    assert all(log.status == "success" and log.results is not None for log in logs)
    expected = dict(zip(_TASKS, (0.0, 0.5, 1.0), strict=True))
    for log in logs:
        assert log.results is not None
        assert log.results.scores[0].metrics["mean"].value == expected[log.eval.task]


def _allow_chart_assets(route: Route, chart_uri: str, unexpected: list[str]) -> None:
    url = route.request.url
    if url == chart_uri or url.startswith(("blob:", "data:")):
        route.continue_()
        return
    if route.request.method != "GET" or not _VERSIONED_ASSET.match(url):
        unexpected.append(url)
        route.abort()
        return
    # Do not follow redirects to unreviewed destinations. This is the real
    # upstream runtime, not a mocked plot or an HTML snapshot.
    response = route.fetch(max_redirects=0, timeout=30_000)
    if response.status != 200:
        unexpected.append(f"{url}: HTTP {response.status}")
        route.abort()
        return
    route.fulfill(response=response)


@contextmanager
def _open_chart(browser: Browser, chart: Path) -> Generator[Page]:
    unexpected: list[str] = []
    errors: list[str] = []
    context = browser.new_context(service_workers="block")
    try:

        def route_asset(route: Route) -> None:
            try:
                _allow_chart_assets(route, chart.as_uri(), unexpected)
            except Error as error:
                unexpected.append(f"{route.request.url}: {error}")
                route.abort()

        context.route("**/*", route_asset)
        page = context.new_page()

        def record_page_error(error: Error) -> None:
            errors.append(str(error))

        page.on("pageerror", record_page_error)
        page.goto(chart.as_uri(), wait_until="domcontentloaded")
        yield page
        assert not unexpected, unexpected
        assert not errors, errors
    except (AssertionError, Error) as error:
        raise AssertionError(
            f"Chart did not render. Asset failures: {unexpected}; "
            f"browser errors: {errors}"
        ) from error
    finally:
        context.close()


def _verify_rendered_chart(browser: Browser, chart: Path) -> None:
    with _open_chart(browser, chart) as page:
        for task in _TASKS:
            expect(
                page.locator("svg text").filter(has_text=re.compile(f"^{task}$"))
            ).to_be_visible(timeout=60_000)
        expect(page.get_by_text(_MODEL, exact=True)).to_be_visible()

        # Inspect Viz renders three vertices plus the closing vertex. A
        # zero, half and full score must produce genuinely different
        # positions; the nonzero radii have a 1:2 ratio.
        vertices = page.locator('svg g[aria-label="dot"] circle')
        expect(vertices).to_have_count(4)
        positions = {
            (
                float(vertex.get_attribute("cx") or "nan"),
                float(vertex.get_attribute("cy") or "nan"),
            )
            for vertex in vertices.all()
        }
        assert len(positions) == 3
        assert all(math.isfinite(axis) for point in positions for axis in point)
        assert any(
            math.isclose(max(distances), 2 * min(distances), rel_tol=0.05)
            for center in positions
            if (
                distances := [
                    math.dist(center, point) for point in positions if point != center
                ]
            )
        ), positions


def _export_dashboard(log_dir: Path, output: Path, run_id: str) -> Path:
    frame = evals_df(str(log_dir), quiet=True)[
        ["model", "task_name", "score_headline_value", "score_headline_stderr"]
    ]
    data = iv.Data.from_dataframe(frame)
    selection = iv.Selection.single()
    search = iv.inputs.search(
        data,
        column="task_name",
        target=selection,
        label="Find task",
        placeholder="Filter task",
    )
    scores = iv.view.scores_by_task(
        data, model_name="model", task_name="task_name", ci=False, title="Model scores"
    )
    table = iv.table.table(
        data,
        columns=["task_name", "score_headline_value"],
        filter_by=selection,
        height=220,
    )
    return iv.export_page([search, scores, table], output, run_id=run_id)


def _verify_rendered_page(browser: Browser, chart: Path) -> None:
    with _open_chart(browser, chart) as page:
        expect(page.get_by_text("Model scores", exact=True)).to_be_visible(
            timeout=60_000
        )
        grid = page.get_by_role("grid")
        expect(grid.get_by_text("alpha", exact=True)).to_be_visible(timeout=60_000)
        expect(grid.get_by_text("beta", exact=True)).to_be_visible()
        search = page.get_by_placeholder("Filter task")
        search.fill("beta")
        expect(grid.get_by_text("beta", exact=True)).to_be_visible()
        expect(grid.get_by_text("alpha", exact=True)).to_have_count(0)
        expect(grid.get_by_text("gamma", exact=True)).to_have_count(0)


def test_installed_cli_logs_and_renders_chart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Execute the CPU evaluation, installed CLI, artifact round trip and browser."""
    assert distribution("inspect-viz-mlflow").metadata["Name"] == "inspect-viz-mlflow"
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "true")
    from mlflow import MlflowClient

    log_dir = tmp_path / "logs"
    _evaluate(log_dir)

    tracking_uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.create_experiment(
        "synthetic-chart", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    run = client.create_run(experiment)
    run_id = run.info.run_id
    output = tmp_path / "radar.html"
    cli = Path(sys.executable).parent / "inspect-viz-mlflow"
    assert cli.is_file(), "The installed CLI is required for this test."
    subprocess.run(  # noqa: S603 - trusted installed CLI, synthetic local inputs.
        [
            str(cli),
            str(log_dir),
            "--output",
            str(output),
            "--score",
            "exact",
            "--metric",
            "mean",
            "--mlflow-run-id",
            run_id,
        ],
        cwd=tmp_path,
        check=True,
        timeout=90,
    )
    dashboard = _export_dashboard(log_dir, tmp_path / "dashboard.html", run_id)
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    retrieved = []
    for artifact in (output, dashboard):
        assert artifact.is_file()
        expected_hash = sha256(artifact.read_bytes()).hexdigest()
        artifact.unlink()
        downloaded = Path(
            client.download_artifacts(run_id, f"plots/{artifact.name}", str(downloads))
        )
        assert sha256(downloaded.read_bytes()).hexdigest() == expected_hash
        retrieved.append(downloaded)
    client.set_terminated(run_id)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            _verify_rendered_chart(browser, retrieved[0])
            _verify_rendered_page(browser, retrieved[1])
        finally:
            browser.close()
