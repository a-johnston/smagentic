import argparse
import os
import sys  # noqa: F401
from pathlib import Path  # noqa: F401

import niquests  # noqa: F401
from rich import print_json  # noqa: F401
from rich.console import Console
from rich.table import Table  # noqa: F401

from smagentic.actions import Action, PendingAction  # noqa: F401
from smagentic.server.app import create_app  # noqa: F401
from smagentic.server.routes import SubmitTaskArgs  # noqa: F401
from smagentic.task import InitialTaskStep, PendingTaskStep  # noqa: F401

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


def main() -> None:
    parser = _make_client_parser()
    subparsers = parser.add_subparsers(dest="command", required=True)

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

    args = parser.parse_args()
    args.func(args)
