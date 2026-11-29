import re

from smagentic.environments.environment import EnvironmentError

# What `git check-ref-format --branch` refuses, short of running it: control characters,
# space and ~^:?*[\, "..", "@{", a leading "-" or ".", and a trailing "/", "." or ".lock".
_BAD = re.compile(r"[\x00-\x20\x7f~^:?*\[\\]|\.\.|@\{|//|^[-./]|[/.]$|\.lock$|/\.")


def check_branch_name(name: str) -> None:
    """Raise EnvironmentError unless `name` can be a local git branch."""
    if not name or name in ("HEAD", "@") or _BAD.search(name):
        raise EnvironmentError(
            f"{name!r} is not a branch name; commit on a branch (git switch -c <name>) and pass"
            " that name"
        )
