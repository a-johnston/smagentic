import asyncio
import inspect
import logging
from abc import abstractmethod

from pydantic import Field

from smagentic.agents.session import Session
from smagentic.magic import MagicModel, NamedMagicModel
from smagentic.messages import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
    ToolResult,
)
from smagentic.providers import Provider
from smagentic.tool import Tool
from smagentic.toolbox import Toolbox, make_toolbox_tools
from smagentic.util import partition

log = logging.getLogger(__name__)


class AgentReentry(MagicModel):
    """Base message type for passing information to an agent."""


class PermissionAgentReentry(AgentReentry):
    tool_call_id: str
    allowed: bool


class Agent(NamedMagicModel, abstract=True, default="common"):
    system_prompt: str = Field(default="")
    role: str = Field(default="")

    def create_session(self) -> Session:
        return Session()

    def apply_agent_reentry(self, agent_reentry: AgentReentry) -> None:
        pass

    @abstractmethod
    async def call(
        self,
        messages: list[Message],
        *extra_tools: Tool,
        session: Session | None = None,
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        raise NotImplementedError


class CommonAgent(Agent):
    provider: Provider
    tools: list[Tool] = Field(default_factory=list)
    toolboxes: list[Toolbox] = Field(default_factory=list)

    _tool_map: dict[str, Tool] | None = None

    async def get_all_tools(self, open_set: set[str], *extra_tools: Tool) -> list[Tool]:
        return [
            *self.tools,
            *extra_tools,
            *[t for tb in self.toolboxes if tb.name in open_set for t in await tb.get_tools()],
            *make_toolbox_tools(self.toolboxes, open_set),
        ]

    async def call(
        self,
        messages: list[Message],
        *extra_tools: Tool,
        session: Session | None = None,
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        """Run the agent and return its message along with any tool calls which returns to the
        executing workflow. Normal tools are evaluated and the agent cycle runs until it either
        does not call tools or calls an exiting tool. The toolbox open set is initialised from
        default_open flags and resets on each call() invocation."""
        open_set: set[str] = {tb.name for tb in self.toolboxes if tb.default_open}

        while True:
            all_tools = await self.get_all_tools(open_set, *extra_tools)
            tool_map = {tool.name: tool for tool in all_tools}
            response = await self.provider.get_message(
                system=self.system_prompt,
                messages=messages,
                tools=all_tools,
            )
            messages.append(response)
            tool_calls = response.get_content(ToolCall)

            if tool_calls:
                results = await self._execute_tools(tool_calls, tool_map)
                exiting, normal = partition(results, ToolResult.returns_to_worfklow)
                if results:
                    messages.append(ToolMessage(tool_results=normal))
                if exiting:
                    return response, exiting
            else:
                return response, []

    async def _execute_tools(
        self, calls: list[ToolCall], tool_map: dict[str, Tool]
    ) -> list[ToolResult]:
        task_futures: list[asyncio.Future[ToolResult]] = []
        async with asyncio.TaskGroup() as group:
            for call in calls:
                task_futures.append(group.create_task(self._execute_tool(call, tool_map)))
        return [task.result() for task in task_futures]

    async def _execute_tool(self, call: ToolCall, tool_map: dict[str, Tool]) -> ToolResult:
        tool = tool_map.get(call.name)
        if tool is None:
            return ToolResult(
                tool_call=call,
                result=f"Error: unknown tool '{call.name}'",
                is_error=True,
            )
        try:
            if inspect.iscoroutinefunction(tool.handler):
                output = await tool.handler(**call.kwargs)
            else:
                output = await asyncio.to_thread(tool.get_callable(), **call.kwargs)
            return ToolResult(
                tool_call=call, result=output, return_to_workflow=tool.return_to_workflow
            )
        except Exception as exc:
            log.exception("Tool '%s' raised", call.name)
            return ToolResult(
                tool_call=call,
                result=f"Error: {exc}",
                is_error=True,
            )
