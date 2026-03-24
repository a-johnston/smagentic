import asyncio
import inspect
import logging
from collections.abc import Callable
from typing import Annotated, ClassVar

from pydantic import BeforeValidator, Field

from smagentic.magic import NamedMagicModel, get_named_submodel_resolver
from smagentic.messages import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
    ToolResult,
)
from smagentic.providers import Provider
from smagentic.tool import Tool
from smagentic.util import partition

log = logging.getLogger(__name__)


class Agent(NamedMagicModel):
    Resolver: ClassVar[Callable] = get_named_submodel_resolver("agents")

    name: str = Field(default="")
    provider: Annotated[Provider, BeforeValidator(Provider.Resolver)]
    system_prompt: str = Field(default="")
    role: str = Field(default="")
    tools: Annotated[list[Tool], BeforeValidator(Tool.Resolver)] = Field(default_factory=list)

    _tool_map: dict[str, Tool] | None = None

    async def call(
        self, messages: list[Message], *extra_tools: Tool
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        """Run the agent and return its message along with any tool calls which returns to the executing workflow.
        Normal tools are evaluated and the agent cycle runs until it either does not call tools or calls an exiting
        tool."""
        while True:
            all_tools = self.tools + list(extra_tools)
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
