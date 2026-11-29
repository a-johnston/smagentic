"""A git-backed fake environment: each "container" is a clone of the project under `root`, kept
(like a devbox clone) after the container is released."""

import asyncio
import sys
from itertools import count
from pathlib import Path

from pydantic import PrivateAttr

from smagentic.environments import ContainerKey, Environment, EnvironmentError
from smagentic.environments.git import check_branch_name
from smagentic.store import ContainerRecord
from smagentic.task import Revision

FAKE_AGENT = Path(__file__).parent / "acp_agent.py"
_IDENTITY = ["-c", "user.name=smagentic-fake", "-c", "user.email=fake@smagentic.invalid"]


async def _git(cwd: Path, *args: str) -> str:
    proc = await asyncio.create_subprocess_exec(
        "git",
        *_IDENTITY,
        "-C",
        str(cwd),
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    if proc.returncode != 0:
        raise EnvironmentError(stderr.decode().strip() or f"git {args[0]} failed")
    return stdout.decode().strip()


class FakeEnvironment(Environment, key="fake"):
    root: Path
    scripts: dict[str, str] = {}
    """The fake ACP agent's script path per role."""

    _counter: count = PrivateAttr(default_factory=lambda: count(1))

    def _clone(self, record: ContainerRecord) -> Path:
        return Path(record.workdir)

    async def acquire(self, key: ContainerKey, harness: str) -> ContainerRecord:
        self.root.mkdir(parents=True, exist_ok=True)
        while (self.root / (instance := f"fake-{next(self._counter)}")).exists():
            pass
        clone = self.root / instance
        await _git(self.root, "clone", "-q", str(self.project), str(clone))
        for name, value in (("user.name", "fake-agent"), ("user.email", "agent@fake.invalid")):
            await _git(clone, "config", name, value)
        return ContainerRecord(
            task_id=key.task_id,
            environment=key.environment,
            role=key.role,
            instance=instance,
            harness=harness,
            workdir=str(clone),
        )

    async def is_alive(self, record: ContainerRecord) -> bool:
        return self._clone(record).is_dir() and not self.released(record)

    def acp_command(self, record: ContainerRecord) -> list[str]:
        return [sys.executable, str(FAKE_AGENT), self.scripts[record.role]]

    async def host_address(self) -> str:
        return "127.0.0.1"

    async def is_clean(self, record: ContainerRecord) -> bool:
        return await _git(self._clone(record), "status", "--porcelain") == ""

    async def resolve(self, record: ContainerRecord, branch: str) -> str:
        try:
            return await _git(self._clone(record), "rev-parse", "--verify", f"{branch}^{{commit}}")
        except EnvironmentError:
            raise EnvironmentError(f"no branch {branch!r} in {record.instance}") from None

    def _source(self, revision: Revision) -> Path:
        """Where a revision's branch lives: the host checkout, or a (possibly released) clone."""
        return self.project if revision.source == "host" else self.root / revision.source

    async def export(self, record: ContainerRecord, branch: str) -> Revision:
        check_branch_name(branch)
        try:
            commit = await self.resolve(record, f"refs/heads/{branch}")
        except EnvironmentError:
            raise EnvironmentError(f"no branch {branch!r} in {record.instance}") from None
        return Revision(source=record.instance, name=branch, id=commit)

    async def import_revision(self, record: ContainerRecord, revision: Revision) -> str:
        # Like devbox sync (--from): a remote-tracking `host/...` name, straight from the source's
        # clone, pinned to the handed-off commit.
        where = "" if revision.source == "host" else f"{revision.source}/"
        name = f"host/{where}{revision.name}"
        clone = self._clone(record)
        await _git(
            clone,
            "fetch",
            "-q",
            str(self._source(revision)),
            f"+refs/heads/{revision.name}:refs/remotes/{name}",
        )
        try:
            await _git(clone, "update-ref", f"refs/remotes/{name}", revision.id)
        except EnvironmentError as exc:
            raise EnvironmentError(
                f"commit {revision.id[:12]} of {revision.name!r} from {revision.source} is no"
                f" longer available: {exc}"
            ) from None
        return name

    async def land(self, revision: Revision, onto: str) -> str:
        if revision.source == "host":
            raise EnvironmentError(f"{revision.name!r} is already on the host; nothing to land")
        # Like devbox land: copy the branch into a hidden ref, never a host branch.
        await _git(
            self.project,
            "fetch",
            "-q",
            str(self._source(revision)),
            f"+{revision.name}:refs/fake/{revision.source}/{revision.name}",
        )
        tip = await _git(self.project, "rev-parse", f"refs/fake/{revision.source}/{revision.name}")
        if tip != revision.id:
            raise EnvironmentError(
                f"{revision.name} is at {tip[:12]}, not the expected {revision.id[:12]}"
            )
        current = await _git(self.project, "symbolic-ref", "--short", "-q", "HEAD")
        if current != onto:
            raise EnvironmentError(f"host checkout is on {current!r}, not {onto!r}")
        if await _git(self.project, "status", "--porcelain"):
            raise EnvironmentError("host checkout has uncommitted changes")
        # Rebase in a scratch worktree so the host checkout is only touched by the fast-forward.
        worktree = self.root / f".land-{revision.source}-{next(self._counter)}"
        await _git(self.project, "worktree", "add", "-q", "--detach", str(worktree), revision.id)
        try:
            try:
                await _git(worktree, "rebase", "-q", onto)
            except EnvironmentError as exc:
                await _git(worktree, "rebase", "--abort")
                raise EnvironmentError(
                    f"{revision.name} does not rebase cleanly onto {onto}: {exc}"
                ) from exc
            commit = await _git(worktree, "rev-parse", "HEAD")
        finally:
            await _git(self.project, "worktree", "remove", "--force", str(worktree))
        await _git(self.project, "merge", "-q", "--ff-only", commit)
        return commit

    async def release(self, record: ContainerRecord) -> None:
        # Like devbox rm: the container goes, its clone stays for importing and landing.
        self._released.mkdir(parents=True, exist_ok=True)
        (self._released / record.instance).touch()

    @property
    def _released(self) -> Path:
        return self.root / ".released"

    def released(self, record: ContainerRecord) -> bool:
        return (self._released / record.instance).exists()

    def live_instances(self) -> list[str]:
        return sorted(
            path.name
            for path in self.root.glob("fake-*")
            if path.is_dir() and not (self._released / path.name).exists()
        )

    async def base(self) -> Revision:
        branch = await _git(self.project, "symbolic-ref", "--short", "HEAD")
        commit = await _git(self.project, "rev-parse", "HEAD")
        return Revision(source="host", name=branch, id=commit)
