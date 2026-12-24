"""Optional MLflow artifact upload, independent of evaluation runs."""

from pathlib import Path


def log_artifact(output: str | Path, run_id: str, artifact_path: str = "plots") -> None:
    """Log a written visualization artifact to an explicitly selected MLflow run.

    Args:
        output: The local visualization file already written to disk.
        run_id: ID of an existing MLflow run.
        artifact_path: Destination folder within the run.

    Raises:
        ValueError: No run ID was supplied.
        FileNotFoundError: The selected output is not an existing file.
        ImportError: The optional MLflow client is not installed.

    Upload errors propagate without changing or deleting the local artifact.
    """
    if not run_id.strip():
        raise ValueError("An existing MLflow run ID is required.")
    path = Path(output)
    if not path.is_file():
        raise FileNotFoundError(f"Visualization artifact is not a file: {path}")
    try:
        from mlflow import MlflowClient
    except ImportError as error:
        raise ImportError(
            "Install the visualization package's mlflow extra."
        ) from error
    MlflowClient().log_artifact(run_id, str(path), artifact_path)


# Keep the existing radar-oriented API as an alias of the generic operation.
log_chart = log_artifact
