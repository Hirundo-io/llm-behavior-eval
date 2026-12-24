"""Export any native Inspect Viz component and optionally log its HTML artifact."""

from collections.abc import Sequence
from pathlib import Path

from inspect_viz import Component
from inspect_viz.plot import HtmlPage, to_html

from .artifacts import log_artifact


def _write_and_log(
    html: str,
    output: str | Path,
    *,
    run_id: str | None,
    artifact_path: str,
) -> Path:
    path = Path(output)
    if path.suffix.lower() != ".html":
        raise ValueError("Output must have an .html extension.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    if run_id is not None:
        log_artifact(path, run_id, artifact_path)
    return path


def export_component(
    component: Component,
    output: str | Path,
    *,
    extra_head: str = "",
    run_id: str | None = None,
    artifact_path: str = "plots",
) -> Path:
    """Export any native Inspect Viz component, including composed views.

    Args:
        component: A component constructed with Inspect Viz's public API.
        output: Local HTML destination; its parent directory is created.
        extra_head: Optional trusted HTML to add to the document head.
        run_id: Existing MLflow run ID; None writes locally without uploading.
        artifact_path: Destination folder within the selected MLflow run.

    Returns:
        The path of the written HTML.

    Raises:
        ValueError: The output is not an HTML filename.
        OSError: The destination could not be written.

    Inspect Viz embeds the supplied component's data and retains its native
    interactivity. Callers must select appropriate data before constructing the
    component. Upload errors propagate without removing the local file.
    """
    return _write_and_log(
        to_html(component, extra_head=extra_head),
        output,
        run_id=run_id,
        artifact_path=artifact_path,
    )


def export_page(
    components: Sequence[Component],
    output: str | Path,
    *,
    extra_head: str = "",
    run_id: str | None = None,
    artifact_path: str = "plots",
) -> Path:
    """Export multiple components to one HTML page with a shared Viz runtime.

    Args:
        components: Ordered components to render on one page. Shared Viz data,
            parameters and selections remain shared via the upstream HtmlPage.
        output: Local HTML destination; its parent directory is created.
        extra_head: Optional trusted HTML to add to the document head.
        run_id: Existing MLflow run ID; None writes locally without uploading.
        artifact_path: Destination folder within the selected MLflow run.

    Returns:
        The path of the written HTML.

    Raises:
        ValueError: No components were supplied or the filename is not HTML.
        OSError: The destination could not be written.

    All supplied components and their referenced data are embedded. Upload
    errors propagate without removing the local file.
    """
    if not components:
        raise ValueError("Provide at least one Inspect Viz component.")
    page = HtmlPage()
    fragments = "".join(page.fragment(component) for component in components)
    html = (
        '<!doctype html><html><head><meta charset="utf-8">'
        f"{extra_head}{page.head()}</head><body>{fragments}</body></html>"
    )
    return _write_and_log(html, output, run_id=run_id, artifact_path=artifact_path)
