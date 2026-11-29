import asyncio
import json
from typing import Any

from pydantic import PrivateAttr

from smagentic.environments.environment import ContainerKey, Environment, EnvironmentError
from smagentic.store import ContainerRecord
from smagentic.task import Revision


class DevboxEnvironment(Environment, key="devbox"):
    """Agents run in devbox containers, driven through the devbox CLI.

    Revisions move through the host checkout: `devbox fetch` exports a container's branch as a
    host branch, `devbox sync` delivers a host branch into a container as `host/<branch>`, and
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
        ref = f"refs/devbox/{record.instance}/{branch}"
        fetched = await self._json("fetch", record.instance, "--json")
        entry = next((e for e in fetched if e["ref"] == ref), None)
        if entry is None:
            raise EnvironmentError(f"no branch {branch!r} fetched from {record.instance}")
        if entry["branch"] is None:
            raise EnvironmentError(
                f"{branch!r} in {record.instance} has no commits beyond the host HEAD"
            )
        return Revision(
            source=record.instance, name=branch, id=entry["commit"], host=entry["branch"]
        )

    async def import_revision(self, record: ContainerRecord, revision: Revision) -> str:
        if revision.host is None:
            raise EnvironmentError(f"revision {revision.name!r} has not been exported to the host")
        await self._run("sync", record.instance, "-b", revision.host)
        return f"host/{revision.host}"

    async def land(self, revision: Revision, onto: str) -> str:
        landed = await self._json(
            "land", revision.source, revision.name, "--no-sync", "--onto", onto, "--json"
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
        return Revision(source="host", name=branch, id=commit, host=branch)
