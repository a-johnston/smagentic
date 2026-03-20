from typing import Any

from pydantic import Field

from smagentic.magic import MagicModel


class ToolCall(MagicModel):
    id: str
    name: str
    kwargs: dict[str, Any]


class ToolResult(MagicModel):
    tool_call: ToolCall
    result: Any
    is_error: bool = False
    return_to_workflow: bool = False

    def returns_to_worfklow(self) -> bool:
        return self.return_to_workflow


class Message(MagicModel, key="role"):
    pass


class UserMessage(Message):
    message: str


class AssistantMessage(Message):
    message: str
    tool_calls: list[ToolCall]
    meta: dict[str, Any] = Field(default_factory=dict)


class ToolMessage(Message):
    tool_results: list[ToolResult]
