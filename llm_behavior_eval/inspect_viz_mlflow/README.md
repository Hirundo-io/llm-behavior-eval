# Inspect Viz views, components and MLflow artifacts

The standalone, opt-in `inspect-viz-mlflow` distribution wraps the native
[Inspect Viz](https://meridianlabs-ai.github.io/inspect_viz/) API for building
interactive visualizations, exporting them to HTML and optionally logging
them as artifacts to an existing MLflow run. It does not install the legacy
evaluator, require a GPU, or alter evaluation runs.

Install just the integration from a repository checkout:

```sh
uv sync --locked --package inspect-viz-mlflow --no-default-groups
```

Add `--extra mlflow` to enable artifact uploads. The Python API exposes the
original native Inspect Viz modules and types: `viz` (the full upstream module),
`view`, `plot`, `mark`, `inputs` (upstream `viz.input`), `table`, `layout`,
`interactor`, `transform`, `Data`, `Component`, `Options`, `Param`,
`Selection` and their associated options/types. Use the
[upstream documentation](https://meridianlabs-ai.github.io/inspect_viz/) for
the full API, including all native views, plots, input widgets, tables,
layouts, marks, transformations, selections and custom compositions.

## Python API

Build any native component and export it locally. From the repository root,
run Python snippets with `uv run --no-sync python -P` to use the installed
package rather than the legacy source-tree package:

```python
import pandas as pd
from llm_behavior_eval import inspect_viz_mlflow as iv

data = iv.Data.from_dataframe(
    pd.DataFrame(
        {
            "model": ["example-model", "example-model"],
            "task_name": ["accuracy", "recall"],
            "score_headline_value": [0.8, 0.7],
            "score_headline_stderr": [0.0, 0.0],
        }
    )
)
chart = iv.view.scores_by_task(
    data, model_name="model", task_name="task_name", ci=False
)
iv.export_component(chart, "results/scores.html")
```

For real Inspect logs, replace the synthetic frame with
`inspect_ai.analysis.evals_df("logs/")`, selecting only the four columns
above and the runs that should be compared before constructing `Data`.
For timeline data, Arrow tables with typed date columns are also supported;
Pandas date inference from Python objects encountered a native crash on
Python 3.15 in CI.

Build a page of linked controls, plots and tables using the same native data
and selections:

```python
selection = iv.Selection.single()
search = iv.inputs.search(data, column="task_name", target=selection)
table = iv.table.table(
    data, columns=["task_name", "score_headline_value"], filter_by=selection
)
iv.export_page([search, chart, table], "results/dashboard.html")
```

`export_component` supports any native component or layout (including a
custom plot). `export_page` combines components using Inspect Viz's shared
HTML runtime, data and selections. Marks, transformations and interactors
are composed into plots rather than exported individually. The original
native APIs remain available, for example `iv.plot.to_html` or
`iv.plot.write_png` (PNG requires the upstream optional browser support).
Use `iv.log_artifact` for an existing local file, including a native PNG.

### MLflow and data handling

Local export is the default. To upload a completed HTML file, install the
MLflow extra, configure your approved tracking URI/credentials, and pass an
explicit existing run ID:

```python
iv.export_component(
    chart, "results/scores.html", run_id="existing-run-id", artifact_path="plots"
)
# Or upload a file already written:
# iv.log_artifact("results/scores.html", run_id="existing-run-id")
```

No run is created or implicitly selected. Upload errors propagate without
deleting the local file. The wrapper exports only referenced parameters and
selections. Calling upstream HTML writers directly can include unrelated
parameter defaults from the same Python session.
Native components embed the supplied data in HTML,
including fields that may not appear visually. Select and review appropriate
data **before** creating components. Local HTML generation does not require a
model provider or MLflow, but the native viewer loads versioned JavaScript
and WASM from a CDN at view time. Offline browser rendering is not guaranteed;
do not open sensitive charts unless the viewer and runtime are approved.
Only pass trusted HTML to the optional `extra_head` argument.

## Radar CLI and convenience API

The CLI remains a convenient aggregate-only radar export for native logs:

```sh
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
task definitions, run limits or metric definitions produce errors. Select a
more specific set of input files if a directory contains conflicting runs.

Absolute scores must be in [0, 1]. For metrics with other scales you may
explicitly choose `--normalization percentile` or `--normalization min_max`.
These compare models within each axis, not absolute performance across metrics.
Use `--invert METRIC` for metrics where lower values are better. Raw values are
preserved in the tooltips.

The radar convenience API and CLI embed only aggregate chart data (model/task/
category/metric names and values), not sample inputs, responses, evaluation
metadata, file paths or log links. Review aggregate labels and values before
sharing. As with the generic Python API, the native viewer may access CDN
assets when opened.

To log the finished chart, append `--mlflow-run-id RUN_ID` (and optionally
`--mlflow-artifact-path plots`) after installing the MLflow extra and configuring
an approved tracking service. The CLI checks for a nonblank run ID and the
MLflow client before writing the chart.

Python callers can use the same functionality independently:

```python
from pathlib import Path

from llm_behavior_eval.inspect_viz_mlflow import (
    ChartSelection,
    export_chart,
    log_artifact,
)

chart = export_chart(
    [Path("logs")],
    Path("results/radar.html"),
    ChartSelection(
        tasks=("my_task",), category_arg="category", score="exact", metrics=("mean",)
    ),
)
# Optional: log_artifact(chart, run_id="an-existing-run-id")
```

## End-to-end verification

The separate visualization CI job installs the integration non-editably and
uses a CPU mock model, a temporary local SQLite MLflow tracking store and
Chromium to check that retrieved HTML renders radar axes and data points,
a native non-radar chart, and a linked search/table interaction. It allows only the versioned CDN assets needed by the Viz
runtime; it is not an offline-browser guarantee.

To run the same check from the repository:

```sh
uv sync --locked --only-group viz-e2e --no-editable
uv run --no-sync playwright install --with-deps --only-shell chromium
uv run --no-sync pytest -v tests/e2e_inspect_viz_mlflow.py
```
