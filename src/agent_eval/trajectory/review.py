from __future__ import annotations

from pathlib import Path

from .schema import TrajectoryDocument


def write_review(document: TrajectoryDocument, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{document.task_id}.md"
    lines = [
        f"# {document.benchmark}: {document.task_id}",
        "",
        f"- Status: `{document.status}`",
        f"- Score: `{document.score}`",
        f"- Model: `{document.model}`",
        f"- Harness: `{document.harness_family}/{document.harness_implementation}`",
        f"- Reasoning effort: `{document.reasoning_effort}`",
        "",
    ]
    for event in document.events:
        title = event.type.replace("_", " ").title()
        suffix = f" — `{event.tool_name}` `{event.call_id}`" if event.tool_name else ""
        lines.extend(
            [f"## {event.seq}. {title}{suffix}", "", "```text", str(event.content or ""), "```", ""]
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
