from typing import Annotated, Any

from pydantic import Field, PlainSerializer

from smagentic.agents.permissions import Permission
from smagentic.magic import MagicModel
from smagentic.util import to_json_str


class Content(MagicModel):
    pass


class TextContent(Content):
    text: str


class ToolCall(Content):
    id: str
    name: str
    kwargs: dict[str, Any]


class PermissionPrompt(Content):
    tool_call_id: str
    title: str
    permission: Permission


class ToolResult(MagicModel):
    tool_call: ToolCall
    result: Annotated[Any, PlainSerializer(to_json_str)]
    is_error: bool = False
    return_to_workflow: bool = False

    def get_str_result(self) -> str:
        return to_json_str(self.result)

    def returns_to_worfklow(self) -> bool:
        return self.return_to_workflow


class Message(MagicModel, key="role"):
    pass


class UserMessage(Message):
    message: str


class AssistantMessage(Message):
    content: list[Content] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)

    def get_content[T: Content](self, kind: type[T]) -> list[T]:
        return [c for c in self.content if isinstance(c, kind)]


class ToolMessage(Message):
    tool_results: list[ToolResult]
