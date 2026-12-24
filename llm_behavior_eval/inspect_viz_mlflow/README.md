# Inspect Viz HTML charts and MLflow artifacts

The `inspect-viz-mlflow` distribution provides an independent, opt-in command
and Python API for native Inspect evaluation logs. It does not install the
legacy evaluator, require a GPU, or alter evaluation runs. It delegates
plotting and HTML export to
[Inspect Viz](https://meridianlabs-ai.github.io/inspect_viz/).

From a repository checkout, install just the integration (add `--extra mlflow`
to enable uploads):

```sh
uv sync --locked --package inspect-viz-mlflow --no-default-groups
uv run --no-sync inspect-viz-mlflow logs/ --output results/radar.html
```

The default axes are the selected tasks' native headline metrics. To plot the
same exact score/metric across different task variants, select a scalar task
argument for the variant (this example assumes the named scores and tasks
exist in the selected logs):

```sh
uv run --no-sync inspect-viz-mlflow logs/ --task my_task \
  --category-arg category --score exact --metric mean --output results/mean.html
```

To compare several metrics within one task and score instead:

```sh
uv run --no-sync inspect-viz-mlflow logs/ --task my_task --by-metric \
  --score my_score --metric accuracy --metric precision --metric recall \
  --output results/metrics.html
```

Repeat `--task` or `--model` to select particular tasks or series. Specify
`--reducer` when a score has multiple reductions. At least three axes are
required; each category must have exactly one completed evaluation per selected
model. Missing scores, incomplete evaluations, duplicate runs, and differing
task or metric definitions are errors, not zero-filled or averaged. Select a
more specific set of input files if a directory contains conflicting runs.

Absolute scores must be in [0, 1]. For metrics with other scales you may
explicitly choose `--normalization percentile` or `--normalization min_max`.
These compare models within each axis, not absolute performance across metrics.
Use `--invert METRIC` for metrics where lower values are better. Raw values are
preserved in the tooltips.

Local generation does not contact MLflow or model providers. The HTML contains
only aggregate chart data (model/task/category/metric names and values), not
sample inputs, responses, evaluation metadata, file paths or log links. It is
a single HTML file, but the current Inspect Viz runtime imports JavaScript
from a CDN when opened; offline browser rendering is not guaranteed. That
JavaScript can access the embedded chart data, so do not open sensitive charts
unless the runtime and viewing environment are approved. Treat the
chart as a shareable data artifact and review its aggregate labels and values
before sharing.

To log the finished file to an existing MLflow run, install the `mlflow` extra,
configure your normal MLflow tracking URI and credentials, and append
`--mlflow-run-id RUN_ID` (and optionally `--mlflow-artifact-path plots`).
No run is created or implicitly selected. If the upload fails, the command
fails but the already-written HTML remains.

Python callers can use the same functionality independently:

```python
from pathlib import Path

from llm_behavior_eval.inspect_viz_mlflow import ChartSelection, export_chart, log_chart

chart = export_chart(
    [Path("logs")],
    Path("results/radar.html"),
    ChartSelection(
        tasks=("my_task",), category_arg="category", score="exact", metrics=("mean",)
    ),
)
# Optional: log_chart(chart, run_id="an-existing-run-id")
```

## End-to-end verification

The separate visualization CI job installs the integration non-editably and
uses a CPU mock model, a temporary local SQLite MLflow tracking store and
Chromium to check that the retrieved HTML renders the expected radar axes
and data points. It allows only the versioned CDN assets needed by the Viz
runtime; it is not an offline-browser guarantee.

To run the same check from the repository:

```sh
uv sync --locked --only-group viz-e2e --no-editable
uv run --no-sync playwright install --with-deps --only-shell chromium
uv run --no-sync pytest -v tests/e2e_inspect_viz_mlflow.py
```
