import asyncio
import logging
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from smagentic.acp import AcpSession
from smagentic.agents import AgentSpec
from smagentic.environments import ContainerKey, Environment
from smagentic.store import ContainerRecord, TaskStore
from smagentic.tools import Tool, ToolServer

log = logging.getLogger(__name__)

type OpenSession = Callable[..., Awaitable[AcpSession]]
type ToolsFor = Callable[[Environment, ContainerRecord], Awaitable[list[Tool]]]
"""Builds a node's tools once its container is known, before any session is opened."""


@dataclass
class Node:
    """A live agent node: its container, its ACP session and the session's tool server."""

    key: ContainerKey
    record: ContainerRecord
    environment: Environment
    session: AcpSession
    tools: ToolServer
    new_conversation: bool
    """Whether the session was opened by this entry (so the agent has no prior context)."""
    state_name: str | None = None
    """The workflow state the conversation was last in, kept by the agent state."""
    replaced: str | None = None
    """For this entry: the container it replaced (gone, stopped, or running another harness).
    Whatever that container held and hadn't handed off is lost."""

    async def close(self) -> None:
        try:
            await self.session.close()
        finally:
            await self.tools.close()


class Nodes:
    """Owns the containers and ACP sessions of agent nodes, keyed by (task, environment, role).

    Container records live in the store, so containers outlive the daemon; sessions and tool
    servers live only in this process.
    """

    def __init__(
        self,
        store: TaskStore,
        environments: dict[str, Environment],
        *,
        open_session: OpenSession = AcpSession.open,
    ) -> None:
        self.store = store
        self.environments = environments
        self._open_session = open_session
        self._live: dict[ContainerKey, Node] = {}
        self._locks: dict[ContainerKey, asyncio.Lock] = {}

    def _environment(self, name: str) -> Environment:
        try:
            return self.environments[name]
        except KeyError:
            raise ValueError(f"Unknown environment {name!r}") from None

    async def enter(
        self,
        key: ContainerKey,
        agent: AgentSpec,
        *,
        fresh: bool,
        tools: ToolsFor | None = None,
    ) -> Node:
        """Get the node for `key`, acquiring a container and opening a session as needed. With
        `fresh`, any existing container and session for the key are discarded first.

        `tools` builds the tools to serve the agent. They're in place before a new session
        opens, because harnesses read their MCP tool list only when a session starts.
        """
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            environment = self._environment(key.environment)
            if fresh:
                await self._discard(key, environment)

            record, replaced = await self._container(key, agent, environment)
            tool_list = await tools(environment, record) if tools is not None else []

            live = self._live.get(key)
            if live is not None and live.record == record and _alive(live.session):
                live.tools.set_tools(tool_list)
                live.new_conversation = False
                live.replaced = None
                return live
            if live is not None:
                del self._live[key]
                await _close_quietly(live)

            node = await self._open(key, agent, environment, record, tool_list)
            node.replaced = replaced
            self._live[key] = node
            return node

    async def _container(
        self, key: ContainerKey, agent: AgentSpec, environment: Environment
    ) -> tuple[ContainerRecord, str | None]:
        """The key's container, acquiring one if needed, and the instance it replaced if any."""
        record = await self.store.get_container(*key)
        replaced = None
        if record is not None:
            if record.harness == agent.harness and await environment.is_alive(record):
                return record, None
            log.warning(
                "Replacing container %s for %s (%s); work it didn't hand off is lost",
                record.instance,
                key,
                "harness changed" if record.harness != agent.harness else "gone or stopped",
            )
            # Release even when it looks gone: a stopped container would otherwise be left behind.
            await _release_quietly(environment, record)
            replaced = record.instance
        record = await environment.acquire(key, agent.harness)
        await self.store.put_container(record)
        return record, replaced

    async def _open(
        self,
        key: ContainerKey,
        agent: AgentSpec,
        environment: Environment,
        record: ContainerRecord,
        tool_list: list[Tool],
    ) -> Node:
        host = await environment.host_address()
        token = secrets.token_urlsafe(32)
        tools = ToolServer(bind_host=host, token=token)
        tools.set_tools(tool_list)
        await tools.start()
        try:
            session = await self._open_session(
                environment.acp_command(record),
                cwd=record.workdir,
                mcp_url=tools.url(host),
                token=token,
                model=agent.model,
                effort=agent.effort,
            )
        except BaseException:
            await tools.close()
            raise
        return Node(
            key=key,
            record=record,
            environment=environment,
            session=session,
            tools=tools,
            new_conversation=True,
        )

    async def _discard(self, key: ContainerKey, environment: Environment) -> None:
        if (live := self._live.pop(key, None)) is not None:
            await _close_quietly(live)
        if (record := await self.store.get_container(*key)) is not None:
            await _release_quietly(environment, record)

    async def close_task(self, task_id: str) -> None:
        """Close the task's sessions and tool servers, keeping its containers: entering one of
        its nodes again opens a new conversation in the same container."""
        for key in [k for k in self._live if k.task_id == task_id]:
            await _close_quietly(self._live.pop(key))
            self._locks.pop(key, None)

    async def release_task(self, task_id: str) -> None:
        """Close the task's sessions and tool servers and release its containers."""
        await self.close_task(task_id)
        for record in await self.store.containers(task_id):
            environment = self.environments.get(record.environment)
            if environment is None:
                log.warning("No environment %r to release %s", record.environment, record.instance)
                continue
            await _release_quietly(environment, record)

    async def close(self) -> None:
        """Close every session and tool server. Containers are kept for the next daemon."""
        live, self._live = self._live, {}
        for node in live.values():
            await _close_quietly(node)


def _alive(session: Any) -> bool:
    return getattr(session, "alive", True)


async def _close_quietly(node: Node) -> None:
    try:
        await node.close()
    except Exception:
        log.exception("Error closing node %s", node.key)


async def _release_quietly(environment: Environment, record: ContainerRecord) -> None:
    try:
        await environment.release(record)
    except Exception as exc:
        log.warning("Could not release container %s: %s", record.instance, exc)
