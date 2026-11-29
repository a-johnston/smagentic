from smagentic.task import Revision, SpawnResult

_INSTRUCTIONS = (
    "When you are done, commit your work on a branch so the working tree is clean, then call the"
    " `transition` tool exactly once with that branch, the next state and a message. If you"
    " changed nothing, pass the branch you started from."
)


def _short(revision: Revision) -> str:
    return revision.id[:12]


def render_entry(
    state_prompt: str,
    *,
    task_message: str,
    incoming: str,
    start_name: str | None,
    start: Revision | None,
    imports: list[tuple[str, Revision]],
    spawn_results: dict[str, SpawnResult],
    full: bool = True,
) -> str:
    """The prompt sent when an agent node is entered. `full=False` is for a conversation that
    continues from an earlier entry: only what is new (message, start, child results) is sent."""
    sections: list[tuple[str, str]] = []
    if full:
        sections.append(("Task", task_message))
    if incoming and (incoming != task_message or not full):
        sections.append(("Message", incoming))
    if start is not None:
        sections.append(("Start from", f"`{start_name or start.name}` at {_short(start)}"))
    if spawn_results:
        names = {revision: name for name, revision in imports}
        lines = []
        for task_id, result in spawn_results.items():
            line = f"- {result.workflow_name} ({task_id}): {result.status}"
            if result.produced is not None:
                name = names.get(result.produced, result.produced.name)
                line += f", branch `{name}` at {_short(result.produced)}"
            if result.last_message:
                line += f"\n  {result.last_message}"
            lines.append(line)
        sections.append(("Child results", "\n".join(lines)))
    if full:
        instructions = (
            f"{state_prompt.strip()}\n\n{_INSTRUCTIONS}" if state_prompt.strip() else _INSTRUCTIONS
        )
        sections.append(("Instructions", instructions))
    return "\n\n".join(f"## {title}\n\n{body.strip()}" for title, body in sections if body.strip())
