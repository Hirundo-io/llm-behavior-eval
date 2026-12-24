---
name: inspect-viz-mlflow
description: Build native Inspect Viz views, plots, controls and dashboards, export interactive HTML, and optionally log approved visualization artifacts to an existing MLflow run.
---

# Inspect Viz visualizations and MLflow

Use the standalone `inspect-viz-mlflow` workspace package instead of writing
custom chart HTML or importing the legacy evaluator. For the full API, see
[Inspect Viz](https://meridianlabs-ai.github.io/inspect_viz/) and the
[package README](../../../llm_behavior_eval/inspect_viz_mlflow/README.md).

## Install

From the repository root:

```sh
uv sync --locked --package inspect-viz-mlflow --no-default-groups
```

Add `--extra mlflow` only if artifact logging is needed.

## Create an interactive visualization

Use the native API through the wrapper. For a quick local check, run this Python
snippet with `uv run --no-sync python -P`:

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
selection = iv.Selection.single()
search = iv.inputs.search(data, column="task_name", target=selection)
table = iv.table.table(
    data, columns=["task_name", "score_headline_value"], filter_by=selection
)
iv.export_component(chart, "results/scores.html")
iv.export_page([search, chart, table], "results/dashboard.html")
```

For real Inspect logs, use `inspect_ai.analysis.evals_df("logs/")` and project
just the approved columns and rows before calling `iv.Data.from_dataframe`.
Use any native view or composition with `iv.viz`, `iv.view`, `iv.plot`,
`iv.mark`, `iv.inputs`, `iv.table`, `iv.layout`, `iv.interactor`, and
`iv.transform`. Marks and interactors belong inside native plots. Use
`iv.export_component` for a single component or layout and `iv.export_page`
for multiple components with shared selections.

For an aggregate-only radar chart from existing native logs:

```sh
uv run --no-sync inspect-viz-mlflow logs/ --output results/radar.html
```

Use `--help` for metric, task, model and normalization options. Never silently
fill missing metrics or mix incomparable metric definitions.

## Log and verify an approved artifact

Only upload if the requester authorized the destination and supplied an existing
MLflow run ID. Use the approved tracking configuration, not embedded credentials.
After inspecting the local output, log the file:

```python
from llm_behavior_eval import inspect_viz_mlflow as iv

iv.log_artifact("results/dashboard.html", run_id="existing-run-id")
```

Or pass `run_id` and optional `artifact_path` to either export function. The
CLI equivalent is `--mlflow-run-id RUN_ID`; no run is created or guessed.

Verify the local file exists and the chart data/labels are correct. When
uploading, verify the artifact appears in the specified run and retrieve it for
checksum comparison when practical. Open it in an approved browser to check
visual rendering and interactions. HTML can embed all referenced input data,
not only visible fields; exclude sensitive prompts, responses and metadata
before construction. Generation is local, but the native viewer loads
versioned CDN assets at render time. Do not claim offline rendering or upload
unapproved data. Keep the local file if upload fails.
