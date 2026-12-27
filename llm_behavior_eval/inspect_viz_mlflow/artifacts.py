"""Optional MLflow artifact upload, independent of evaluation runs."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mlflow import MlflowClient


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
    client_type = _client_type(run_id)
    path = Path(output)
    if not path.is_file():
        raise FileNotFoundError(f"Visualization artifact is not a file: {path}")
    client_type().log_artifact(run_id, str(path), artifact_path)


def _client_type(run_id: str) -> type["MlflowClient"]:
    """Check upload prerequisites without contacting a tracking service."""
    if not run_id.strip():
        raise ValueError("An existing MLflow run ID is required.")
    try:
        from mlflow import MlflowClient
    except ImportError as error:
        raise ImportError(
            "Install the visualization package's mlflow extra."
        ) from error
    return MlflowClient
