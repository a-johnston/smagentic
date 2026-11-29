import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, NoReturn

import niquests
from rich import print_json
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from smagentic.actions import Action, PendingAction, StopAction
from smagentic.store import status_from_action
from smagentic.task import FinalizedTaskStep, InitialTaskStep, Task, TaskStep

console = Console()
err_console = Console(stderr=True)

JSON = {"content-type": "application/json"}


def _make_client_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="smagentic", description="smagentic CLI")
    parser.add_argument(
        "--url",
        default=os.environ.get("SMAGENTIC_URL", "http://localhost:8000"),
        help="Server URL (default: $SMAGENTIC_URL or http://localhost:8000)",
    )
    return parser


def _fail(message: str) -> NoReturn:
    err_console.print(f"[red]{escape(message)}[/red]")
    sys.exit(1)


def _check(resp: Any) -> Any:
    """Exit with the server's error detail on an error response; else return the JSON body."""
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        _fail(f"{resp.status_code}: {detail}")
    return resp.json()


def _get(url: str) -> Any:
    return _check(niquests.get(url))


def _post(url: str, body: str = "{}") -> Any:
    return _check(niquests.post(url, data=body, headers=JSON))


def _delete(url: str) -> Any:
    return _check(niquests.delete(url))


def _get_action(url: str, task_id: str) -> Action:
    return Action.model_validate(_get(f"{url}/tasks/{task_id}"))


def handle_workflows(args) -> None:
    table = Table("Name", "Description")
    for w in _get(f"{args.url}/workflows"):
        table.add_row(w["name"], w["description"])
    console.print(table)


def handle_workflow(args) -> None:
    print_json(data=_get(f"{args.url}/workflows/{args.name}"))


def handle_tasks(args) -> None:
    table = Table("Task ID", "Workflow", "Status", "State", "Parent")
    for t in _get(f"{args.url}/tasks"):
        table.add_row(
            t["task_id"],
            t["workflow_name"],
            t["status"],
            t.get("state_name", ""),
            t.get("parent_task_id") or "",
        )
    console.print(table)


def handle_task(args) -> None:
    print_json(data=_get(f"{args.url}/tasks/{args.task_id}"))


def handle_nodes(args) -> None:
    records = _get(f"{args.url}/tasks/{args.task_id}/nodes")
    if not records:
        console.print("[dim]No containers for this task.[/dim]")
        return
    table = Table("Instance", "Role", "Environment", "Harness", "Workdir")
    for r in records:
        table.add_row(r["instance"], r["role"], r["environment"], r["harness"], r["workdir"])
    console.print(table)
    console.print(
        "[dim]For a devbox environment, look inside with `devbox attach <instance>`,"
        " or branch off a copy with `devbox fork <instance>`. A task that failed or was"
        f" cancelled keeps its containers until `smagentic release {args.task_id}`.[/dim]"
    )


def handle_cancel(args) -> None:
    _post(f"{args.url}/tasks/{args.task_id}/cancel")
    console.print(f"Cancelling {args.task_id}; its containers are kept")


def handle_release(args) -> None:
    _delete(f"{args.url}/tasks/{args.task_id}/nodes")
    console.print(f"Released the containers of {args.task_id}")


def _parse_kv(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {value!r}")
    k, _, v = value.partition("=")
    return (k, v)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {value!r}")
    return number


def _chain(step: TaskStep) -> list[TaskStep]:
    steps: list[TaskStep] = []
    current: TaskStep | None = step
    while current is not None:
        steps.append(current)
        current = current.maybe_previous
    return list(reversed(steps))


def _describe(step: FinalizedTaskStep) -> str:
    if isinstance(step, InitialTaskStep):
        return f"[bold]task[/bold] {escape(step.message)}"
    text = f"[bold]{escape(step.state_name)}[/bold] {escape(step.message)}"
    if step.produced is not None:
        text += f" [cyan]→ {escape(step.produced.name)} @ {step.produced.id[:12]}[/cyan]"
    if step.exception:
        text = f"[red]{text}[/red]"
    return text


def follow(url: str, task_id: str, interval: float = 1.0) -> Action:
    """Print each new step of a task until it waits for input or stops."""
    seen: set[str] = set()
    announced: set[str] = set()
    while True:
        action = _get_action(url, task_id)
        for step in _chain(action.task.step):
            if isinstance(step, FinalizedTaskStep) and step.step_id not in seen:
                seen.add(step.step_id)
                console.print(_describe(step))
        if isinstance(action, PendingAction):
            console.print(f"\n[bold yellow]Waiting:[/bold yellow] {escape(action.prompt)}")
            console.print(f"Transitions: {', '.join(action.transitions)}")
            console.print(f"[dim]Reply with `smagentic reply {task_id}`[/dim]")
            return action
        if isinstance(action, StopAction):
            status = status_from_action(action)
            style = "red" if status == "error" else "green"
            console.print(f"\n[bold {style}]{status}[/bold {style}]")
            return action
        step = action.task.step
        if step.step_id not in announced:
            announced.add(step.step_id)
            console.print(f"[dim]… {escape(step.state_name)}[/dim]")
        time.sleep(interval)


def _exit_for(action: Action) -> None:
    if isinstance(action, StopAction) and action.task.step.exception:
        sys.exit(1)


def handle_run(args) -> None:
    task = Task.create(
        workflow_name=args.workflow, message=args.message, context=dict(args.context or [])
    )
    body = json.dumps({"task": task.model_dump(mode="json"), "overwrite": False})
    task_id = _post(f"{args.url}/tasks", body)["task_id"]
    console.print(f"task_id: {task_id}")
    if getattr(args, "follow", False):
        _exit_for(follow(args.url, task_id, args.interval))


def _choose_transition(transitions: list[str]) -> str:
    choices = "  ".join(f"[{i + 1}] {t}" for i, t in enumerate(transitions))
    console.print(f"Transitions: {choices}")
    choice = input(f"Transition [1-{len(transitions)}]: ").strip()
    if choice in transitions:
        return choice
    try:
        idx = int(choice) - 1
        if not 0 <= idx < len(transitions):
            raise IndexError
    except ValueError, IndexError:
        _fail(f"Invalid choice: {choice!r}")
    return transitions[idx]


def handle_reply(args) -> None:
    action = _get_action(args.url, args.task_id)
    if not isinstance(action, PendingAction):
        _fail(f"Task {args.task_id!r} is not waiting for a reply ({status_from_action(action)})")
    transitions = action.transitions
    transition = args.transition
    if transition is not None and transition not in transitions:
        _fail(f"Unknown transition {transition!r}. Available: {', '.join(transitions)}")
    message = args.message
    if message is None:
        console.print(f"\n[bold]Prompt:[/bold] {escape(action.prompt)}")
        console.print(f"[dim]From {escape(action.task.step.previous.state_name)}:[/dim]")
        console.print(escape(action.task.step.previous.message))
        message = input("\nYour reply: ").strip()
    if transition is None:
        transition = transitions[0] if len(transitions) == 1 else _choose_transition(transitions)
    body = json.dumps({"transition": transition, "message": message})
    _post(f"{args.url}/tasks/{args.task_id}/reply", body)
    console.print(f"Replied → {transition}")
    if getattr(args, "follow", False):
        _exit_for(follow(args.url, args.task_id, args.interval))


def handle_host(args) -> None:
    import uvicorn

    from smagentic.server.app import create_app

    app = create_app(args.configs, db_path=args.db_path, num_workers=args.workers)
    uvicorn.run(app, host=args.host, port=args.port)


def _add_follow(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--follow", "-f", action="store_true", help="Print steps until the task waits or stops"
    )
    parser.add_argument(
        "--interval", type=float, default=1.0, help="Seconds between polls with --follow"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = _make_client_parser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    host_p = subparsers.add_parser("host", help="Run the smagentic daemon")
    host_p.add_argument("configs", nargs="+", type=Path, help="Config file paths")
    host_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    host_p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    host_p.add_argument(
        "--db-path",
        type=Path,
        default=None,
        dest="db_path",
        help="SQLite database path (default: in-memory, lost on exit)",
    )
    host_p.add_argument(
        "--workers",
        type=_positive_int,
        default=1,
        help="Steps to run at once, across tasks and spawned children (default: 1)",
    )
    host_p.set_defaults(func=handle_host)

    run_p = subparsers.add_parser("run", help="Start a workflow run")
    run_p.add_argument("workflow", help="Workflow name")
    run_p.add_argument("message", help="The task")
    run_p.add_argument(
        "--context",
        type=_parse_kv,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Context key=value (repeatable)",
    )
    _add_follow(run_p)
    run_p.set_defaults(func=handle_run)

    tasks_p = subparsers.add_parser("tasks", help="List tasks")
    tasks_p.set_defaults(func=handle_tasks)

    task_p = subparsers.add_parser("task", help="Show a task's last action as JSON")
    task_p.add_argument("task_id", help="Task ID")
    task_p.set_defaults(func=handle_task)

    reply_p = subparsers.add_parser("reply", help="Reply to a task waiting for input")
    reply_p.add_argument("task_id", help="Task ID")
    reply_p.add_argument(
        "message", nargs="?", default=None, help="Reply message (interactive if omitted)"
    )
    reply_p.add_argument("--transition", default=None, help="Next state to transition to")
    _add_follow(reply_p)
    reply_p.set_defaults(func=handle_reply)

    nodes_p = subparsers.add_parser("nodes", help="List a task's containers")
    nodes_p.add_argument("task_id", help="Task ID")
    nodes_p.set_defaults(func=handle_nodes)

    cancel_p = subparsers.add_parser("cancel", help="Stop a task; its containers are kept")
    cancel_p.add_argument("task_id", help="Task ID")
    cancel_p.set_defaults(func=handle_cancel)

    release_p = subparsers.add_parser("release", help="Remove a stopped task's containers")
    release_p.add_argument("task_id", help="Task ID")
    release_p.set_defaults(func=handle_release)

    workflows_p = subparsers.add_parser("workflows", help="List workflows")
    workflows_p.set_defaults(func=handle_workflows)

    workflow_p = subparsers.add_parser("workflow", help="Show a workflow as JSON")
    workflow_p.add_argument("name", help="Workflow name")
    workflow_p.set_defaults(func=handle_workflow)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
