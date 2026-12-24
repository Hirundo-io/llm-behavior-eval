"""Optional MLflow artifact upload, independent of evaluation runs."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def log_chart(output: Path, run_id: str, artifact_path: str = "plots") -> None:
    """Log the written HTML to one explicitly selected MLflow run.

    Args:
        output: The local HTML chart already written to disk.
        run_id: ID of an existing MLflow run.
        artifact_path: Destination folder within the run.

    Raises:
        ValueError: No run ID was supplied.
        ImportError: The optional MLflow client is not installed.

    Upload errors propagate without changing or deleting the local chart.
    """
    if not run_id.strip():
        raise ValueError("An existing MLflow run ID is required.")
    try:
        from mlflow import MlflowClient
    except ImportError as error:
        raise ImportError(
            "Install the visualization package's mlflow extra."
        ) from error
    MlflowClient().log_artifact(run_id, str(output), artifact_path)
