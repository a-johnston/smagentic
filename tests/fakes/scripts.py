"""Helpers for writing fake ACP agent scripts and reading their logs."""

import json
from pathlib import Path
from typing import Any


def write_script(path: Path, turns: list[list[dict[str, Any]]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(turns))
    return path


def read_log(script: Path) -> list[dict[str, Any]]:
    log = script.with_name(script.name + ".log.json")
    return json.loads(log.read_text()) if log.exists() else []


def events(script: Path, kind: str) -> list[dict[str, Any]]:
    return [e for e in read_log(script) if e["event"] == kind]
