from pydantic import Field, PrivateAttr

from smagentic.agent import Agent
from smagentic.config import Config
from smagentic.messages import AssistantMessage
from smagentic.providers import Provider
from smagentic.runner import Runner
from smagentic.store import TaskStore
from smagentic.tool import Tool
from smagentic.workflows import Workflow


class MockTaskStore(TaskStore):
    pass


class MockProvider(Provider):
    model: str = Field(default="mock")
    responses: list[AssistantMessage] = Field(default_factory=list)
    _index: int = PrivateAttr(default=0)

    async def get_message(self, *, system, messages, tools) -> AssistantMessage:
        r = self.responses[self._index]
        self._index += 1
        return r


def get_test_config(
    agents: list[Agent],
    workflows: list[Workflow],
    tools: dict[str, Tool] | None = None,
) -> Config:
    return Config(
        runner=Runner(),
        store=MockTaskStore(),
        agents={a.name: a for a in agents},
        workflows={w.name: w for w in workflows},
        tools=tools or {},
    )
