from pydantic import Field, PrivateAttr, ValidationError

from smagentic.magic import MagicModel
from smagentic.messages import AssistantMessage, TextContent, ToolCall
from smagentic.providers import Provider
from smagentic.store import TaskStore


def unpack_validation_error(exc: ValidationError) -> Exception:
    return exc.errors()[0]["ctx"]["error"]


class MockTaskStore(TaskStore):
    pass


class MockProvider(Provider):
    name: str = Field(default="mock_provider")
    model: str = Field(default="mock_model")
    responses: list[AssistantMessage] = Field(default_factory=list)
    _index: int = PrivateAttr(default=0)

    async def get_message(self, *, system, messages, tools) -> AssistantMessage:
        r = self.responses[self._index]
        self._index += 1
        return r


def make_transition_response(to_state: str, msg: str, tool_id: str = "t1") -> AssistantMessage:
    return AssistantMessage(
        content=[
            TextContent(text="done"),
            ToolCall(
                id=tool_id,
                name="transition",
                kwargs={
                    "to_state": to_state,
                    "message": msg,
                },
            ),
        ],
    )


def assert_magic_roundtrip[T: MagicModel](cls: type[T], instance: T) -> None:
    dump = instance.model_dump()
    new_instance = cls.model_validate(dump)
    assert instance == new_instance
