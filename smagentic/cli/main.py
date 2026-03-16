"""CLI entry point for smagentic."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from smagentic.config.loader import load_workflow, load_workflow_file
from smagentic.runner import Runner, TaskResult
from smagentic.store import TaskStore

app = typer.Typer(
    name="smagentic",
    help="Run LLM agent workflows defined as state machines.",
    no_args_is_help=True,
)
console = Console()
err_console = Console(stderr=True)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

@app.command()
def run(
    workflow: Path = typer.Argument(..., help="Path to workflow config file (YAML or TOML)"),  # noqa: B008
    message: str | None = typer.Option(None, "--message", "-m", help="Initial message"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
    context: str | None = typer.Option(
        None,
        "--context",
        "-c",
        help='Initial context as JSON object, e.g. \'{"key": "value"}\'',
    ),
) -> None:
    """Run a workflow from a config file."""
    _setup_logging(verbose)

    if not workflow.exists():
        err_console.print(f"[red]Error:[/red] workflow file not found: {workflow}")
        raise typer.Exit(1)

    try:
        wf, raw_config = load_workflow_file(workflow)
    except Exception as exc:
        err_console.print(f"[red]Error loading workflow:[/red] {exc}")
        raise typer.Exit(1) from exc

    ctx: dict = {}
    if context:
        try:
            ctx = json.loads(context)
        except json.JSONDecodeError as exc:
            err_console.print(f"[red]Invalid --context JSON:[/red] {exc}")
            raise typer.Exit(1) from exc

    if message is None:
        console.print(f"[bold]Workflow:[/bold] {wf.name}")
        if wf.description:
            console.print(f"[dim]{wf.description}[/dim]")
        console.print()
        message = typer.prompt("Enter your message")

    asyncio.run(_run_workflow(wf, raw_config, message, ctx))


async def _run_workflow(wf, raw_config: dict, message: str, context: dict) -> None:
    console.print(Panel(
        Text(message, style="white"),
        title=f"[bold cyan]{wf.name}[/bold cyan] — starting",
        border_style="cyan",
    ))

    store = TaskStore()
    async with Runner([wf], store=store, workflow_configs={wf.name: raw_config}) as runner:
        event_task = asyncio.create_task(_print_events(runner))
        try:
            result = await runner.run(wf, message, context)
        finally:
            event_task.cancel()

    _print_result(result)


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------

@app.command()
def status() -> None:
    """Show tasks waiting for user input."""
    store = TaskStore()
    pending = store.list_pending()

    if not pending:
        console.print("[dim]No tasks waiting for input.[/dim]")
        return

    table = Table(show_header=True, header_style="bold")
    table.add_column("Task ID", style="cyan", no_wrap=True)
    table.add_column("Workflow")
    table.add_column("State", style="yellow")
    table.add_column("Waiting since", style="dim")
    table.add_column("Prompt")

    for pt in pending:
        short_id = pt.task_id[:8]
        prompt_preview = pt.prompt[:60] + "…" if len(pt.prompt) > 60 else pt.prompt
        table.add_row(short_id, pt.workflow_name, pt.state_name, pt.created_at[:19], prompt_preview)

    console.print(table)
    console.print("\n[dim]Use [bold]smagentic reply <task-id>[/bold] to unblock a task.[/dim]")


# ---------------------------------------------------------------------------
# reply
# ---------------------------------------------------------------------------

@app.command()
def reply(
    task_id: str = typer.Argument(..., help="Task ID (or unique prefix) to reply to"),  # noqa: B008
    message: str | None = typer.Option(None, "--message", "-m", help="Your reply"),
    to_state: str | None = typer.Option(
        None, "--to-state", "-s",
        help="Which state to transition to (defaults to the only/first available transition)",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
) -> None:
    """Provide input to unblock a task waiting at a user state."""
    _setup_logging(verbose)

    store = TaskStore()
    pending = _resolve_task_id(store, task_id)
    if pending is None:
        raise typer.Exit(1)

    # Show the agent's question
    console.print()
    console.print(Panel(
        Text(pending.prompt, style="white"),
        title=f"[bold yellow]{pending.workflow_name}[/bold yellow] — waiting in [cyan]{pending.state_name}[/cyan]",
        border_style="yellow",
    ))

    if len(pending.transitions) > 1:
        console.print(f"Available transitions: {', '.join(pending.transitions)}")

    if message is None:
        message = typer.prompt("Your reply")

    if to_state and to_state not in pending.transitions:
        err_console.print(
            f"[red]Error:[/red] '{to_state}' is not a valid transition. "
            f"Choose from: {', '.join(pending.transitions)}"
        )
        raise typer.Exit(1)

    # Reconstruct the workflow from stored config
    if pending.workflow_config is None:
        err_console.print(
            "[red]Error:[/red] No workflow config stored with this task. "
            "This task was likely created via the Python API and must be resumed programmatically."
        )
        raise typer.Exit(1)

    try:
        wf, raw_config = load_workflow(pending.workflow_config), pending.workflow_config
    except Exception as exc:
        err_console.print(f"[red]Error reconstructing workflow:[/red] {exc}")
        raise typer.Exit(1) from exc

    resolved_to_state = to_state or pending.transitions[0]
    asyncio.run(_resume_task(wf, raw_config, pending, message, resolved_to_state))


async def _resume_task(wf, raw_config: dict, pending, message: str, to_state: str) -> None:
    store = TaskStore()
    async with Runner([wf], store=store, workflow_configs={wf.name: raw_config}) as runner:
        event_task = asyncio.create_task(_print_events(runner))
        try:
            future = await runner.resume(pending, message, to_state)
            result = await future
        finally:
            event_task.cancel()

    _print_result(result)


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------

@app.command()
def validate(
    workflow: Path = typer.Argument(..., help="Path to workflow config file"),  # noqa: B008
) -> None:
    """Validate a workflow config file without running it."""
    if not workflow.exists():
        err_console.print(f"[red]Error:[/red] file not found: {workflow}")
        raise typer.Exit(1)
    try:
        from smagentic.fsm import AgentState, MethodState, TerminalState, UserState
        wf, _ = load_workflow_file(workflow)
        console.print(f"[green]Valid[/green] workflow '{wf.name}' with {len(wf.states)} states:")
        for name, state in wf.states.items():
            if isinstance(state, TerminalState):
                label = " [dim][terminal][/dim]"
            elif isinstance(state, UserState):
                label = " [dim][user][/dim] → " + ", ".join(state.transitions)
            elif isinstance(state, AgentState):
                label = " → " + ", ".join(state.transitions)
            elif isinstance(state, MethodState):
                label = " → " + state.to_state
            else:
                label = ""
            console.print(f"  [cyan]{name}[/cyan]{label}")
    except Exception as exc:
        err_console.print(f"[red]Invalid:[/red] {exc}")
        raise typer.Exit(1) from exc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _setup_logging(verbose: bool) -> None:
    if verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(levelname)s %(name)s: %(message)s")
    else:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


async def _print_events(runner: Runner) -> None:
    async for event in runner.events():
        console.print(
            f"  [dim]step {event.step}[/dim] "
            f"[yellow]{event.from_state}[/yellow] → "
            f"[green]{event.to_state}[/green]"
        )


def _print_result(result: TaskResult) -> None:
    console.print()
    if result.status == "success":
        console.print(Panel(
            Text(result.output, style="white"),
            title=f"[bold green]Done[/bold green] — {result.final_state} ({result.steps} steps)",
            border_style="green",
        ))
    elif result.status == "pending_input":
        console.print(Panel(
            Text(result.pending_prompt or result.output, style="white"),
            title=(
                f"[bold yellow]Waiting for input[/bold yellow] — "
                f"state: [cyan]{result.final_state}[/cyan]  "
                f"task: [dim]{result.task_id[:8]}[/dim]"
            ),
            border_style="yellow",
        ))
        console.print(
            f"[dim]Run [bold]smagentic reply {result.task_id[:8]}[/bold] to continue.[/dim]"
        )
    else:
        console.print(Panel(
            Text(result.error or "Unknown error", style="red"),
            title="[bold red]Failed[/bold red]",
            border_style="red",
        ))
        sys.exit(1)


def _resolve_task_id(store: TaskStore, task_id: str):
    """Find a pending task by full ID or unique prefix."""
    # Try exact match first
    if store.exists(task_id):
        return store.load(task_id)

    # Try prefix match
    all_pending = store.list_pending()
    matches = [p for p in all_pending if p.task_id.startswith(task_id)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        err_console.print(
            f"[red]Error:[/red] '{task_id}' matches multiple tasks: "
            + ", ".join(p.task_id[:8] for p in matches)
        )
        return None

    err_console.print(f"[red]Error:[/red] No pending task matching '{task_id}'")
    return None


if __name__ == "__main__":
    app()
