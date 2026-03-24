from typing import Any

from pydantic import ModelWrapValidatorHandler, ValidationInfo, field_validator

from smagentic.agent import Agent
from smagentic.magic import MagicModel
from smagentic.runner import Runner
from smagentic.store import TaskStore
from smagentic.tool import Tool
from smagentic.workflows import Workflow


class Config(MagicModel):
    runner: Runner
    store: TaskStore
    agents: dict[str, Agent]
    workflows: dict[str, Workflow]
    tools: dict[str, Tool]

    def start_runner(self) -> Runner:
        return self.runner.start(self)

    @field_validator("workflows", mode="wrap")
    @classmethod
    def _checkin_workflows(
        cls, value: Any, handler: ModelWrapValidatorHandler, info: ValidationInfo
    ) -> dict[str, Workflow]:
        if isinstance(value, dict):
            for k, v in value.items():
                if isinstance(v, dict) and "name" not in v:
                    v["name"] = k
                value[k] = Workflow.model_validate(v)
            if isinstance(info.context, dict):
                info.context["workflows"] = value
        return handler(value)

    @field_validator("tools", mode="wrap")
    @classmethod
    def _checkin_tools(cls, value: Any, handler: ModelWrapValidatorHandler, info: ValidationInfo):
        if isinstance(value, dict):
            for k, v in value.items():
                if isinstance(v, dict) and "name" not in v:
                    v["name"] = k
                value[k] = Tool.model_validate(v)
            if isinstance(info.context, dict):
                info.context["tools"] = value
        return handler(value)
