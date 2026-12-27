"""Export any native Inspect Viz component and optionally log its HTML artifact."""

import json
import re
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from inspect_viz import Component
from inspect_viz.plot import HtmlPage

from .artifacts import log_artifact


def _fragment(page: HtmlPage, component: Component) -> str:
    """Restrict the native widget spec to this component's state."""
    # Inspect Viz 0.4 builds a process-wide params map even for a single
    # component. Mirror HtmlPage's lazy spec creation, then follow Mosaic's
    # $id references, including selections composed from other selections.
    spec = json.loads(component.spec or component._create_spec())
    params = spec.pop("params", {})
    pending = re.findall(r"\$(\w+)", json.dumps(spec))
    scoped = {}
    while pending:
        name = pending.pop()
        if name in params and name not in scoped:
            scoped[name] = params[name]
            pending.extend(
                re.findall(r"\$(\w+)", json.dumps(params[name].get("include")))
            )
    spec["params"] = scoped
    # Never mutate a live notebook widget or the global registry.
    with closing(Component(component.config)) as snapshot:
        snapshot.spec = json.dumps(spec)
        return page.fragment(snapshot)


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
    return export_page(
        [component],
        output,
        extra_head=extra_head,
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
    fragments = "".join(_fragment(page, component) for component in components)
    html = (
        '<!doctype html><html><head><meta charset="utf-8">'
        f"{extra_head}{page.head()}</head><body>{fragments}</body></html>"
    )
    return _write_and_log(html, output, run_id=run_id, artifact_path=artifact_path)
