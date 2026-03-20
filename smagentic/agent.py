import asyncio
import inspect
import logging
from collections.abc import Callable
from typing import Annotated, ClassVar

from pydantic import BeforeValidator, Field

from smagentic.magic import MagicModel, get_named_submodel_resolver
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

_TRANSITION_TOOL_NAME = "transition"


class Agent(MagicModel):
    Resolver: ClassVar[Callable] = get_named_submodel_resolver("agents")

    provider: Annotated[Provider, BeforeValidator(Provider.Resolver)]
    initial_prompt: str
    role: str = Field(default="")
    tools: Annotated[list[Tool], BeforeValidator(Tool.Resolver)] = Field(default_factory=list)

    _tool_map: dict[str, Tool] | None = None

    async def call(
        self, messages: list[Message], *extra_tools: Tool
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        """Run one pass, execute any tool calls, and return (response, updated_messages).

        The returned messages list includes the assistant turn and tool results
        appended to the input messages, ready for the next loop iteration.
        """
        while True:
            response = await self.provider.get_message(
                system=self.initial_prompt,
                messages=messages,
                tools=self.tools + list(extra_tools),
            )
            messages.append(response)

            if response.tool_calls:
                results = await self._execute_tools(response.tool_calls)
                exiting, normal = partition(results, ToolResult.returns_to_worfklow)
                if results:
                    messages.append(ToolMessage(tool_results=normal))
                if exiting:
                    return response, exiting
            else:
                return response, []

    def _get_tool(self, name: str) -> Tool | None:
        if not self._tool_map:
            self._tool_map = {tool.name: tool for tool in self.tools}
        return self._tool_map.get(name)

    async def _execute_tools(self, calls: list[ToolCall]) -> list[ToolResult]:
        task_futures: list[asyncio.Future[ToolResult]] = []
        async with asyncio.TaskGroup() as group:
            for call in calls:
                task_futures.append(group.create_task(self._execute_tool(call)))
        return [task.result() for task in task_futures]

    async def _execute_tool(self, call: ToolCall) -> ToolResult:
        tool = self._get_tool(call.name)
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
