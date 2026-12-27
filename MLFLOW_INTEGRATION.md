# Inspect Viz visualization artifacts

For native Inspect evaluation logs, the independent
[Inspect Viz integration](llm_behavior_eval/inspect_viz_mlflow/README.md)
exports native Inspect Viz views, custom components and linked dashboards as HTML
and optionally uploads them to an explicit existing MLflow run. The radar CLI
provides a convenient aggregate-only export; the Python API accepts any native
component. The old evaluator's automatic tracking has been removed. Review embedded
data and use an approved tracking service before uploading.
