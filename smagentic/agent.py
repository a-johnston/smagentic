"""Agent runner — executes an agent loop within a single state."""

from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any

from smagentic.types import (
    CompletionResponse,
    ContentBlock,
    Message,
    Tool,
    ToolResultBlock,
    ToolUseBlock,
    TransitionCall,
)
from smagentic.workflow import AgentConfig

log = logging.getLogger(__name__)

_TRANSITION_TOOL_NAME = "transition"


class Agent:
    """Single-pass LLM agent: one complete() call + tool execution.

    Does NOT own a turn loop or turn limit — callers (e.g. AgentState) drive looping.
    Accepts an explicit list of tools so the transition tool can be injected by the caller.
    """

    def __init__(self, config: AgentConfig, tools: list[Tool]) -> None:
        self._config = config
        self._tools = tools
        self._tool_index: dict[str, Tool] = {t.name: t for t in tools}

    async def run(self, messages: list[Message]) -> CompletionResponse:
        """Send one completion request and return the raw response (no tool handling)."""
        return await self._config.provider.complete(
            system=self._config.system_prompt,
            messages=messages,
            tools=self._tools,
        )

    async def run_with_history(
        self, messages: list[Message]
    ) -> tuple[CompletionResponse, list[Message]]:
        """Run one pass, execute any tool calls, and return (response, updated_messages).

        The returned messages list includes the assistant turn and tool results
        appended to the input messages, ready for the next loop iteration.
        """
        response = await self._config.provider.complete(
            system=self._config.system_prompt,
            messages=messages,
            tools=self._tools,
        )
        updated = list(messages)
        updated.append(response.message)

        tool_calls = [
            block for block in (
                response.message.content
                if isinstance(response.message.content, list)
                else []
            )
            if isinstance(block, ToolUseBlock)
        ]
        if tool_calls:
            results = await self._execute_tools(tool_calls)
            if results:
                updated.append(Message(role="user", content=results))

        return response, updated

    async def _execute_tools(self, calls: list[ToolUseBlock]) -> list[ContentBlock]:
        results: list[ContentBlock] = []
        for call in calls:
            tool = self._tool_index.get(call.name)
            if tool is None:
                results.append(ToolResultBlock(
                    tool_use_id=call.id,
                    content=f"Error: unknown tool '{call.name}'",
                    is_error=True,
                ))
                continue
            try:
                if inspect.iscoroutinefunction(tool.handler):
                    output = await tool.handler(call.input)
                else:
                    output = await asyncio.to_thread(tool.handler, call.input)
                results.append(ToolResultBlock(tool_use_id=call.id, content=str(output)))
            except Exception as exc:
                log.exception("Tool '%s' raised", call.name)
                results.append(ToolResultBlock(
                    tool_use_id=call.id,
                    content=f"Error: {exc}",
                    is_error=True,
                ))
        return results


def _make_transition_tool(allowed_states: list[str]) -> Tool:
    """Build the injected transition tool for a given state's allowed targets."""
    return Tool(
        name=_TRANSITION_TOOL_NAME,
        description=(
            "Signal that your work in this state is complete and hand off to the next state. "
            "You MUST call this when you are done."
        ),
        parameters={
            "type": "object",
            "properties": {
                "to_state": {
                    "type": "string",
                    "enum": allowed_states,
                    "description": "The state to transition to.",
                },
                "message": {
                    "type": "string",
                    "description": (
                        "The handoff message delivered to the agent in the next state, "
                        "or the final output if transitioning to a terminal state."
                    ),
                },
                "context_updates": {
                    "type": "object",
                    "description": "Optional key/value pairs to merge into the shared task context.",
                    "additionalProperties": True,
                },
            },
            "required": ["to_state", "message"],
        },
        handler=_noop_handler,  # handled specially by the runner
    )


async def _noop_handler(_args: dict[str, Any]) -> str:
    return ""


class AgentRunner:
    """Runs the agent loop for a single state invocation.

    Returns a TransitionCall when the agent calls `transition`, or raises
    on error / max-turns exceeded.
    """

    def __init__(self, config: AgentConfig, allowed_transitions: list[str]) -> None:
        self._config = config
        self._transition_tool = _make_transition_tool(allowed_transitions)
        # Merge user tools + injected transition tool (transition goes last so the
        # model always sees it but user tools are listed first)
        self._all_tools: list[Tool] = list(config.tools) + [self._transition_tool]
        self._tool_index: dict[str, Tool] = {t.name: t for t in self._all_tools}

    async def run(self, incoming_message: str) -> TransitionCall:
        """Run the agent loop starting from `incoming_message`."""
        messages: list[Message] = [Message(role="user", content=incoming_message)]

        for turn in range(self._config.max_turns):
            log.debug("Agent turn %d/%d", turn + 1, self._config.max_turns)

            response = await self._config.provider.complete(
                system=self._config.system_prompt,
                messages=messages,
                tools=self._all_tools,
            )

            messages.append(response.message)

            # Check for transition call first
            transition = self._extract_transition(response.message)
            if transition is not None:
                log.debug("Agent called transition -> %s", transition.to_state)
                return transition

            # If stop reason wasn't tool_use and we got no transition, the agent
            # finished without transitioning — that's a protocol error.
            tool_calls = self._extract_tool_calls(response.message)
            if not tool_calls:
                # No tool calls and no transition: treat the text response as
                # needing a nudge rather than immediately failing.
                if turn < self._config.max_turns - 1:
                    messages.append(Message(
                        role="user",
                        content=(
                            "You must call the `transition` tool to complete your work in this state. "
                            "Please do so now."
                        ),
                    ))
                    continue
                raise RuntimeError(
                    f"Agent did not call transition after {self._config.max_turns} turns"
                )

            # Execute tool calls and collect results
            results = await self._execute_tools(tool_calls)
            messages.append(Message(role="user", content=results))

        raise RuntimeError(f"Agent exceeded max_turns ({self._config.max_turns})")

    def _extract_transition(self, message: Message) -> TransitionCall | None:
        for block in self._iter_tool_uses(message):
            if block.name == _TRANSITION_TOOL_NAME:
                return TransitionCall(
                    to_state=block.input["to_state"],
                    message=block.input.get("message", ""),
                    context_updates=block.input.get("context_updates", {}),
                )
        return None

    def _extract_tool_calls(self, message: Message) -> list[ToolUseBlock]:
        return list(self._iter_tool_uses(message))

    def _iter_tool_uses(self, message: Message):
        if isinstance(message.content, list):
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    yield block

    async def _execute_tools(self, calls: list[ToolUseBlock]) -> list[ContentBlock]:
        """Execute tool calls in parallel, return tool result blocks."""
        results: list[ContentBlock] = []

        async def run_one(call: ToolUseBlock) -> ToolResultBlock:
            tool = self._tool_index.get(call.name)
            if tool is None:
                return ToolResultBlock(
                    tool_use_id=call.id,
                    content=f"Error: unknown tool '{call.name}'",
                    is_error=True,
                )
            try:
                if inspect.iscoroutinefunction(tool.handler):
                    output = await tool.handler(call.input)
                else:
                    output = await asyncio.to_thread(tool.handler, call.input)
                return ToolResultBlock(tool_use_id=call.id, content=str(output))
            except Exception as exc:
                log.exception("Tool '%s' raised an exception", call.name)
                return ToolResultBlock(
                    tool_use_id=call.id,
                    content=f"Error: {exc}",
                    is_error=True,
                )

        for call in calls:
            # Skip transition — it's handled upstream
            if call.name != _TRANSITION_TOOL_NAME:
                results.append(await run_one(call))
        return results
