import argparse
import os
import sys
from pathlib import Path

import niquests
from rich import print_json
from rich.console import Console
from rich.table import Table

from smagentic.actions import Action, PendingAction, PermissionAction
from smagentic.server.app import create_app
from smagentic.server.routes import SubmitTaskArgs
from smagentic.task import InitialTaskStep, PendingTaskStep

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


def _submit_task(url: str, task: PendingTaskStep) -> None:
    submit = SubmitTaskArgs(task=task, overwrite=False)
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

    finalized = action.task.finalize(message=message)
    _submit_task(args.url, finalized.next_task(transition))


def _handle_permission_reply(action: PermissionAction, args) -> None:
    perm = action.permission
    kind = getattr(perm, "kind", type(perm).__name__)

    if args.message is not None:
        allowed = args.message.lower() in ("y", "yes", "allow", "true", "1")
    else:
        console.print(f"\n[bold]Permission request:[/bold] {kind}")
        console.print(f"  tool_call_id: {action.tool_call_id}")
        console.print(f"  role: {action.role}")
        choice = input("Allow? [y/N]: ").strip()
        allowed = choice.lower() in ("y", "yes")

    from smagentic.workflows.fsm.agent_state import _REENTRY_KEY, AgentReentry

    # Build the re-entry task with permission decision stashed in context
    existing_reentry = action.task.get_context().get(_REENTRY_KEY, {})
    reentry = AgentReentry.model_validate(existing_reentry)
    reentry.tool_call_id = action.tool_call_id
    reentry.allowed = allowed
    context_updates = {_REENTRY_KEY: reentry.model_dump()}
    finalized = action.task.finalize(message="", context_updates=context_updates)
    next_step = finalized.next_task(action.task.state_name)

    # Carry forward accumulated permissions with the new decision added
    perm.allowed = allowed
    acc = dict(action.task.accumulated_permissions)
    existing = acc.get(action.role)
    if existing is not None:
        existing.add_permission(perm)
    else:
        from smagentic.agents.permissions import Permissions

        acc[action.role] = Permissions(permissions=[perm])
    next_step.accumulated_permissions = acc

    _submit_task(args.url, next_step)


def handle_reply(args) -> None:
    resp = niquests.get(f"{args.url}/tasks/{args.task_id}")
    resp.raise_for_status()
    action = Action.model_validate(resp.json())

    if isinstance(action, PendingAction):
        _handle_pending_reply(action, args)
    elif isinstance(action, PermissionAction):
        _handle_permission_reply(action, args)
    else:
        err_console.print(
            f"[red]Task {args.task_id!r} is not actionable (got {type(action).__name__})[/red]"
        )
        sys.exit(1)


def handle_run(args) -> None:
    context = dict(args.context or [])
    step = InitialTaskStep.create(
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

    args = parser.parse_args()
    args.func(args)
