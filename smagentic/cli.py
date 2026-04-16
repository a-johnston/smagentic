import argparse
import os
import sys
from pathlib import Path

import niquests
from rich import print_json
from rich.console import Console
from rich.table import Table

from smagentic.actions import Action, PendingAction
from smagentic.permissions import PermissionPrompt
from smagentic.server.routes import SubmitTaskArgs
from smagentic.task import PendingTaskStep, Task

console = Console()
err_console = Console(stderr=True)


def _make_client_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="smagentic CLI")
    parser.add_argument(
        "--url",
        default=os.environ.get("SMAGENTIC_URL", "http://localhost:8000"),
        help="Server URL (default: $SMAGENTIC_URL or http://localhost:8000)",
    )
    return parser


def handle_workflows(args) -> None:
    resp = niquests.get(f"{args.url}/workflows")
    resp.raise_for_status()
    table = Table("Name", "Description")
    for w in resp.json():
        table.add_row(w["name"], w["description"])
    console.print(table)


def handle_workflow(args) -> None:
    resp = niquests.get(f"{args.url}/workflows/{args.name}")
    resp.raise_for_status()
    print_json(data=resp.json())


def handle_tasks(args) -> None:
    resp = niquests.get(f"{args.url}/tasks")
    resp.raise_for_status()
    table = Table("Task ID", "Workflow", "Status", "Step")
    for t in resp.json():
        table.add_row(t["task_id"], t["workflow_name"], t["status"], str(t["step"]))
    console.print(table)


def handle_task(args) -> None:
    resp = niquests.get(f"{args.url}/tasks/{args.task_id}")
    resp.raise_for_status()
    print_json(data=resp.json())


def _parse_kv(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {value!r}")
    k, _, v = value.partition("=")
    return (k, v)


def _submit_task(url: str, task: Task[PendingTaskStep], overwrite: bool = False) -> None:
    submit = SubmitTaskArgs(task=task, overwrite=overwrite)
    resp = niquests.post(
        f"{url}/tasks",
        data=submit.model_dump_json(),
        headers={"content-type": "application/json"},
    )
    resp.raise_for_status()
    console.print(f"Submitted → task {task.task_id} step {task.step}")


def _handle_pending_reply(action: PendingAction, args) -> None:
    transitions = action.transitions
    message = args.message
    if message is None:
        console.print(f"\n[bold]Prompt:[/bold] {action.prompt}")
        if len(transitions) == 1:
            console.print(f"[dim]Transition: {transitions[0]} (auto-selected)[/dim]\n")
        else:
            choices = "  ".join(f"[{i + 1}] {t}" for i, t in enumerate(transitions))
            console.print(f"[dim]Transitions: {choices}[/dim]\n")
        message = input("Your reply: ").strip()

    transition = args.transition
    if transition is None:
        if len(transitions) == 1:
            transition = transitions[0]
        else:
            choices = "  ".join(f"[{i + 1}] {t}" for i, t in enumerate(transitions))
            console.print(f"Transitions: {choices}")
            choice = input(f"Transition [1-{len(transitions)}]: ").strip()
            try:
                idx = int(choice) - 1
                if idx < 0 or idx >= len(transitions):
                    raise IndexError
                transition = transitions[idx]
            except ValueError, IndexError:
                err_console.print(f"[red]Invalid choice: {choice!r}[/red]")
                sys.exit(1)
    elif transition not in transitions:
        err_console.print(f"[red]Unknown transition {transition!r}. Available: {transitions}[/red]")
        sys.exit(1)

    next_task = action.task.map_step(
        lambda step: step.finalize(message=message).next_step(transition)
    )
    _submit_task(args.url, next_task)


def handle_reply(args) -> None:
    resp = niquests.get(f"{args.url}/tasks/{args.task_id}")
    resp.raise_for_status()
    action = Action.model_validate(resp.json())

    if isinstance(action, PendingAction):
        _handle_pending_reply(action, args)
    else:
        err_console.print(
            f"[red]Task {args.task_id!r} is not actionable (got {type(action).__name__})[/red]"
        )
        sys.exit(1)


def _scratch_prefix(task_id: str) -> str:
    """Build the expanded scratch dir prefix for a task, for display abbreviation."""
    # XXX: This is more or less a hardcoded path prefix in two places now, without a clear way of
    # sharing a configured value. The problem is that while 1st party smagentic tools can support
    # a special `scratch://` scheme to be agnostic to where or how their scratch is actually set
    # up, calls through MCP are not natively scratch aware and as a result agents might prefer to
    # always use the expanded scratch path, which is less clear/convenient for the current CLI.
    # Maybe trade this hack for patching in the actual scratch path if we detect the scratch scheme
    # when calling wrapped MCP tools?
    return str(Path("~/.config/smagentic/scratch").expanduser() / task_id) + "/"


def handle_permissions(args) -> None:
    resp = niquests.get(f"{args.url}/permissions")
    resp.raise_for_status()
    raw = resp.json()
    if not raw:
        console.print("[dim]No pending permissions.[/dim]")
        return
    prompts = [PermissionPrompt.model_validate(p) for p in raw]
    table = Table("Tool Call ID", "Task ID", "Permission", "Role")
    for p in prompts:
        table.add_row(
            p.tool_call_id,
            p.task_id,
            p.request.display(_scratch_prefix(p.task_id)),
            p.role,
        )
    console.print(table)


def handle_permit(args) -> None:
    resp = niquests.get(f"{args.url}/permissions")
    resp.raise_for_status()
    prompts = [PermissionPrompt.model_validate(p) for p in resp.json()]
    prompt = next((p for p in prompts if p.tool_call_id == args.tool_call_id), None)
    if prompt is None:
        err_console.print(f"[red]Permission request {args.tool_call_id!r} not found[/red]")
        sys.exit(1)

    allowed = args.decision.lower() in ("y", "yes", "allow", "true", "1")
    response = prompt.request.respond(allowed, args.persist)
    resp = niquests.post(
        f"{args.url}/permissions/{args.tool_call_id}",
        data=response.model_dump_json(),
        headers={"content-type": "application/json"},
    )
    resp.raise_for_status()
    decision = "Allowed" if allowed else "Denied"
    suffix = " (persisted)" if args.persist else ""
    console.print(f"{decision}{suffix}: {args.tool_call_id}")


def handle_run(args) -> None:
    context = dict(args.context or [])
    step = Task.create(
        workflow_name=args.workflow,
        message=args.message,
        context=context,
    )
    submit = SubmitTaskArgs(task=step, overwrite=False)
    resp = niquests.post(
        f"{args.url}/tasks",
        data=submit.model_dump_json(),
        headers={"content-type": "application/json"},
    )
    resp.raise_for_status()
    console.print(f"task_id: {resp.json()['task_id']}")


def handle_host(args) -> None:
    import uvicorn

    from smagentic.server.app import create_app

    app = create_app(args.configs, db_path=args.db_path)
    uvicorn.run(app, host=args.host, port=args.port)


def main() -> None:
    parser = _make_client_parser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    host_p = subparsers.add_parser("host", help="Launch the smagentic server")
    host_p.add_argument("configs", nargs="+", type=Path, help="Config file paths")
    host_p.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    host_p.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    host_p.add_argument(
        "--db-path", type=Path, default=None, dest="db_path", help="SQLite database path"
    )
    host_p.set_defaults(func=handle_host)

    workflows_p = subparsers.add_parser("workflows", help="List available workflows")
    workflows_p.set_defaults(func=handle_workflows)

    workflow_p = subparsers.add_parser("workflow", help="Get workflow info")
    workflow_p.add_argument("name", help="Workflow name")
    workflow_p.set_defaults(func=handle_workflow)

    tasks_p = subparsers.add_parser("tasks", help="List all tasks")
    tasks_p.set_defaults(func=handle_tasks)

    task_p = subparsers.add_parser("task", help="Get task info")
    task_p.add_argument("task_id", help="Task ID")
    task_p.set_defaults(func=handle_task)

    run_p = subparsers.add_parser("run", help="Submit a new workflow run")
    run_p.add_argument("workflow", help="Workflow name")
    run_p.add_argument("message", help="Initial message")
    run_p.add_argument(
        "--context",
        type=_parse_kv,
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Context key=value (repeatable)",
    )
    run_p.set_defaults(func=handle_run)

    reply_p = subparsers.add_parser("reply", help="Reply to a pending task")
    reply_p.add_argument("task_id", help="Task ID")
    reply_p.add_argument(
        "message", nargs="?", default=None, help="Reply message (interactive if omitted)"
    )
    reply_p.add_argument("--transition", default=None, help="Next state to transition to")
    reply_p.set_defaults(func=handle_reply)

    permissions_p = subparsers.add_parser("permissions", help="List pending permission requests")
    permissions_p.set_defaults(func=handle_permissions)

    permit_p = subparsers.add_parser("permit", help="Resolve a pending permission request")
    permit_p.add_argument("tool_call_id", help="Tool call ID to resolve")
    permit_p.add_argument("decision", help="allow/deny (y/yes/allow/true/1 = allow)")
    permit_p.add_argument(
        "--persist", action="store_true", default=False, help="Persist decision for future matches"
    )
    permit_p.set_defaults(func=handle_permit)

    args = parser.parse_args()
    args.func(args)
