from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from pydantic import Field, PrivateAttr, ValidationError

from smagentic.context import AppContext
from smagentic.magic import MagicModel
from smagentic.messages import AssistantMessage, TextContent, ToolCall
from smagentic.providers import Provider
from smagentic.runner import Runner
from smagentic.store import TaskStore
from smagentic.workflows import Workflow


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


@asynccontextmanager
async def runner_in_context(
    *workflows: Workflow,
    runner: Runner | None = None,
    store: TaskStore | None = None,
) -> AsyncIterator[AppContext]:
    app_ctx = AppContext.create(*workflows, runner=runner, store=store)
    async with app_ctx.runner.start(app_ctx):
        yield app_ctx
