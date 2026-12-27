---
name: inspect-viz-mlflow
description: Build native Inspect Viz views, plots, controls and dashboards, export interactive HTML, and optionally log approved visualization artifacts to an existing MLflow run.
---

# Inspect Viz visualizations and MLflow

Use the standalone `inspect-viz-mlflow` workspace package instead of writing
custom chart HTML or importing the legacy evaluator. For the full API, see
[Inspect Viz](https://meridianlabs-ai.github.io/inspect_viz/) and the
[package README](../../../llm_behavior_eval/inspect_viz_mlflow/README.md).

## Workflow

1. Follow the [installation steps](../../../llm_behavior_eval/inspect_viz_mlflow/README.md)
   for the standalone package. Install the MLflow extra only for uploads.
2. For custom components, start with the runnable [Python API example](../../../llm_behavior_eval/inspect_viz_mlflow/README.md#python-api).
   Use the wrapper’s export functions to scope widget state to the visualization.
   For an aggregate radar from existing logs, use the [CLI](../../../llm_behavior_eval/inspect_viz_mlflow/README.md#radar-cli-and-convenience-api).
3. Apply the [data handling and upload guidance](../../../llm_behavior_eval/inspect_viz_mlflow/README.md#mlflow-and-data-handling).
   Verify the local output and labels. Upload only to an authorized destination
   with a supplied existing run ID.
4. Retrieve the artifact and compare its checksum with the original.
   Check rendering and linked interactions in an approved browser.
