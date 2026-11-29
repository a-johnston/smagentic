from smagentic.task import Revision, SpawnResult

_INSTRUCTIONS = (
    "When you are done, commit your work on a branch so the working tree is clean, then call the"
    " `transition` tool exactly once with that branch, the next state and a message. If you"
    " changed nothing, pass the branch you started from. The `current_state` tool describes"
    " the state you are in, if you need it again."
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
    transitions: list[str] | None = None,
    full: bool = True,
    instructions: bool | None = None,
    spawned: list[str] | None = None,
    replaced: str | None = None,
) -> str:
    """The prompt sent when an agent node is entered. `full=False` is for a conversation that
    continues from an earlier entry: only what is new (message, start, child results) is sent,
    plus the instructions when `instructions` is set (the conversation is in a new state).
    `instructions` defaults to `full`. `spawned` lists children this step already started, when
    it runs again (e.g. after a restart). `replaced` names the agent's earlier container when it
    had to be replaced."""
    sections: list[tuple[str, str]] = []
    if replaced is not None:
        where = f" `{start_name or start.name}`" if start is not None else " the start below"
        body = (
            f"Your earlier container ({replaced}) was gone, so you are in a new one, set up"
            f" from{where}. Anything you hadn't handed off with `transition` is not here."
        )
        sections.append(("Container replaced", body))
    if full:
        sections.append(("Task", task_message))
    if incoming and (incoming != task_message or not full):
        sections.append(("Message", incoming))
    if start is not None:
        sections.append(("Start from", f"`{start_name or start.name}` at {_short(start)}"))
    if spawned:
        body = (
            f"This state was interrupted after starting child workflows {', '.join(spawned)}."
            " They still run, and the next state gets their results; don't spawn them again."
        )
        sections.append(("Already spawned", body))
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
    if full if instructions is None else instructions:
        parts = [state_prompt.strip(), _INSTRUCTIONS]
        if transitions:
            parts.append(f"Next states: {', '.join(transitions)}")
        sections.append(("Instructions", "\n\n".join(part for part in parts if part)))
    return "\n\n".join(f"## {title}\n\n{body.strip()}" for title, body in sections if body.strip())
