"""The independent chart export command."""

from pathlib import Path
from typing import Annotated

import typer

from .artifacts import _client_type, log_artifact
from .charts import ChartSelection, Normalization, export_chart

app = typer.Typer(add_completion=False)


@app.command()
def export(
    logs: Annotated[list[Path], typer.Argument(help="Inspect logs or directories")],
    output: Annotated[Path, typer.Option(help="Output HTML filename")],
    task: Annotated[
        list[str] | None, typer.Option(help="Task name; repeatable")
    ] = None,
    model: Annotated[
        list[str] | None, typer.Option(help="Model name; repeatable")
    ] = None,
    score: Annotated[str | None, typer.Option(help="Exact Inspect score name")] = None,
    metric: Annotated[
        list[str] | None, typer.Option(help="Metric name; repeatable")
    ] = None,
    reducer: Annotated[str | None, typer.Option(help="Score reducer")] = None,
    category_arg: Annotated[
        str | None, typer.Option(help="Scalar task argument for variant axes")
    ] = None,
    by_metric: Annotated[
        bool, typer.Option(help="Compare metrics of one task")
    ] = False,
    normalization: Annotated[
        Normalization, typer.Option(help="Radar axis scaling")
    ] = "absolute",
    invert: Annotated[
        list[str] | None, typer.Option(help="Lower-is-better metric")
    ] = None,
    mlflow_run_id: Annotated[
        str | None, typer.Option(help="Existing MLflow run; no upload unless set")
    ] = None,
    mlflow_artifact_path: Annotated[
        str, typer.Option(help="MLflow artifact folder")
    ] = "plots",
) -> None:
    """Export an Inspect Viz radar chart and optionally log it to MLflow.

    Args:
        logs: Paths to Inspect logs or log directories.
        output: HTML file to write.
        task: Selected task names, or all tasks.
        model: Selected model names, or all models.
        score: Exact score name, or use native headline metrics.
        metric: Selected metric names.
        reducer: Optional score reduction to select.
        category_arg: Task argument distinguishing category variants.
        by_metric: Compare metrics of a single task instead of comparing tasks.
        normalization: Radar axis scaling.
        invert: Metric names where lower is better.
        mlflow_run_id: Explicit existing run ID for optional upload.
        mlflow_artifact_path: Folder for the chart artifact in that run.
    """
    selection = ChartSelection(
        tasks=tuple(task or ()),
        models=tuple(model or ()),
        score=score,
        metrics=tuple(metric or ()),
        reducer=reducer,
        category_arg=category_arg,
        by_metric=by_metric,
        normalization=normalization,
        invert=tuple(invert or ()),
    )
    try:
        if mlflow_run_id is not None:
            _client_type(mlflow_run_id)
        export_chart(logs, output, selection)
    except (ValueError, OSError, ImportError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    typer.echo(str(output))
    if mlflow_run_id is not None:
        try:
            log_artifact(output, mlflow_run_id, mlflow_artifact_path)
        except Exception as error:
            typer.echo(
                f"MLflow upload failed; HTML retained at {output} ({type(error).__name__}).",
                err=True,
            )
            raise typer.Exit(1) from error


def main() -> None:
    """Run the standalone chart export CLI."""
    app()


if __name__ == "__main__":
    main()
