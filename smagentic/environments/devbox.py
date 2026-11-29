import asyncio
import json
from typing import Any

from pydantic import PrivateAttr

from smagentic.environments.environment import ContainerKey, Environment, EnvironmentError
from smagentic.environments.git import check_branch_name
from smagentic.store import ContainerRecord
from smagentic.task import Revision


class DevboxEnvironment(Environment, key="devbox"):
    """Agents run in devbox containers, driven through the devbox CLI.

    Revisions move container to container: `devbox sync --from` delivers another instance's
    branch (read from its clone, which outlives the container) as `host/<short-id>/<branch>`,
    without making a host branch; `devbox sync` delivers a host branch as `host/<branch>`; and
    `devbox land` rebases a container's branch onto a host branch and fast-forwards it.
    """

    executable: str = "devbox"
    allow_root: bool = False
    no_config: bool = False
    preset: str | None = None
    """A named devbox environment preset (`--environment`) instead of the project config."""

    _host_address: str | None = PrivateAttr(default=None)

    async def _run(self, *args: str) -> str:
        """Run one devbox command (never interactively) and return its stdout."""
        try:
            proc = await asyncio.create_subprocess_exec(
                self.executable,
                *args,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            raise EnvironmentError(f"cannot run {self.executable}: {exc}") from exc
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            message = stderr.decode(errors="replace").strip()
            raise EnvironmentError(message or f"devbox {args[0]} exited with {proc.returncode}")
        return stdout.decode(errors="replace")

    async def _json(self, *args: str) -> Any:
        out = await self._run(*args)
        try:
            return json.loads(out)
        except json.JSONDecodeError as exc:
            raise EnvironmentError(f"devbox {args[0]} printed invalid JSON: {out[:200]!r}") from exc

    async def _exec(self, record: ContainerRecord, *command: str) -> str:
        return await self._run("exec", record.instance, "--", *command)

    async def acquire(self, key: ContainerKey, harness: str) -> ContainerRecord:
        args = ["new", harness, "--no-launch", "--project", str(self.project)]
        if self.allow_root:
            args.append("--allow-root")
        if self.no_config:
            args.append("--no-config")
        if self.preset is not None:
            args += ["--environment", self.preset]
        created = await self._json(*args, "--json")
        return ContainerRecord(
            task_id=key.task_id,
            environment=key.environment,
            role=key.role,
            instance=created["id"],
            harness=harness,
            workdir=created["workdir"],
        )

    async def is_alive(self, record: ContainerRecord) -> bool:
        instances = await self._json("ls", "--json")
        return any(i["id"] == record.instance and i["state"] == "running" for i in instances)

    def acp_command(self, record: ContainerRecord) -> list[str]:
        return [self.executable, "acp", record.instance]

    async def host_address(self) -> str:
        if self._host_address is None:
            self._host_address = (await self._json("host-address", "--json"))["address"]
        return self._host_address

    async def is_clean(self, record: ContainerRecord) -> bool:
        return (await self._exec(record, "git", "status", "--porcelain")).strip() == ""

    async def resolve(self, record: ContainerRecord, branch: str) -> str:
        try:
            out = await self._exec(record, "git", "rev-parse", "--verify", f"{branch}^{{commit}}")
        except EnvironmentError as exc:
            raise EnvironmentError(f"no branch {branch!r} in {record.instance}: {exc}") from None
        return out.strip()

    async def export(self, record: ContainerRecord, branch: str) -> Revision:
        # Only a local branch: importers and landing name it (`sync --from … -b`, `land`).
        check_branch_name(branch)
        try:
            commit = await self.resolve(record, f"refs/heads/{branch}")
        except EnvironmentError:
            raise EnvironmentError(
                f"no branch {branch!r} in {record.instance}; commit on a branch of your own"
                " (git switch -c <name>) and pass that name"
            ) from None
        # Nothing to copy yet: an importer reads it from this instance's clone (sync --from).
        return Revision(source=record.instance, name=branch, id=commit)

    async def import_revision(self, record: ContainerRecord, revision: Revision) -> str:
        if revision.source == "host":
            await self._run("sync", record.instance, "-b", revision.name)
            name = f"host/{revision.name}"
        else:
            await self._run("sync", record.instance, "--from", revision.source, "-b", revision.name)
            name = f"host/{revision.source.removeprefix('devbox-')}/{revision.name}"
        # Sync delivers the branch's tip now; the source may have moved on since the hand-off.
        if await self.resolve(record, name) != revision.id:
            try:
                await self._exec(record, "git", "update-ref", f"refs/remotes/{name}", revision.id)
            except EnvironmentError as exc:
                raise EnvironmentError(
                    f"commit {revision.id[:12]} of {revision.name!r} from {revision.source} is no"
                    f" longer available: {exc}"
                ) from None
        return name

    async def land(self, revision: Revision, onto: str) -> str:
        if revision.source == "host":
            raise EnvironmentError(f"{revision.name!r} is already on the host; nothing to land")
        # Only the handed-off (reviewed) commit: refuse if the branch has moved on since.
        landed = await self._json(
            "land",
            revision.source,
            revision.name,
            "--no-sync",
            "--onto",
            onto,
            "--expect",
            revision.id,
            "--json",
        )
        return landed["rebased"]

    async def release(self, record: ContainerRecord) -> None:
        await self._run("rm", record.instance)

    async def _git(self, *args: str) -> str:
        proc = await asyncio.create_subprocess_exec(
            "git",
            "-C",
            str(self.project),
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            raise EnvironmentError(stderr.decode(errors="replace").strip())
        return stdout.decode().strip()

    async def base(self) -> Revision:
        branch = await self._git("symbolic-ref", "--short", "HEAD")
        commit = await self._git("rev-parse", "HEAD")
        return Revision(source="host", name=branch, id=commit)
