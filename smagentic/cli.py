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


def main() -> None:
    parser = _make_client_parser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    # Subcommands registered in later tasks.
    _ = subparsers
    args = parser.parse_args()
    args.func(args)
