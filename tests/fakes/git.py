"""Synchronous git helpers for tests."""

import subprocess
from pathlib import Path

IDENTITY = ["-c", "user.name=smagentic-test", "-c", "user.email=test@smagentic.invalid"]


def git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *IDENTITY, "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def init_repo(path: Path) -> Path:
    """Create a repository at `path` with one commit on `main`."""
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-q", "-b", "main")
    commit_file(path, "README.md", "hello\n")
    return path


def commit_file(repo: Path, name: str, text: str) -> str:
    """Write and commit a file on the current branch; returns the commit id."""
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_text(text)
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", f"Update {name}")
    return git(repo, "rev-parse", "HEAD")
