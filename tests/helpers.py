from pydantic import Field, PrivateAttr, ValidationError

from smagentic.agents.transport import AcpTransport
from smagentic.magic import MagicModel
from smagentic.messages import AssistantMessage, TextContent, ToolCall
from smagentic.providers import Provider
from smagentic.session import Session


def unpack_validation_error(exc: ValidationError) -> Exception:
    return exc.errors()[0]["ctx"]["error"]


class MockProvider(Provider):
    name: str = Field(default="mock_provider")
    model: str = Field(default="mock_model")
    responses: list[AssistantMessage] = Field(default_factory=list)
    tools_in_calls: list[list[str]] = Field(default_factory=list)
    _index: int = PrivateAttr(default=0)

    async def get_message(self, *, system, messages, tools) -> AssistantMessage:
        r = self.responses[self._index]
        self.tools_in_calls.append([t.name for t in tools])
        self._index += 1
        return r


def make_transition_response(to_state: str, msg: str, tool_id: str = "t1") -> AssistantMessage:
    kwargs = {"to_state": to_state, "message": msg}
    return AssistantMessage(
        content=[
            TextContent(text="done"),
            ToolCall(id=tool_id, name="transition", kwargs=kwargs),
        ],
    )


def assert_magic_roundtrip[T: MagicModel](cls: type[T], instance: T) -> None:
    dump = instance.model_dump()
    new_instance = cls.model_validate(dump)
    assert instance == new_instance


class FakeTransport(AcpTransport, key="fake"):
    """In-memory AcpTransport for testing. Pre-load responses; each run() pops one."""

    responses: list[str] = Field(default_factory=list)
    _calls: list[tuple[str, Session]] = PrivateAttr(default_factory=list)
    _closed: bool = PrivateAttr(default=False)

    async def run(self, input: str, session: Session) -> str:
        self._calls.append((input, session))
        return self.responses.pop(0) if self.responses else ""

    async def close(self) -> None:
        self._closed = True
