import importlib
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, field_validator
from pydantic_magic import MagicModel

from smagentic.agents import AgentSpec
from smagentic.environments import Environment
from smagentic.util import load_file, merge
from smagentic.workflows import Workflow


class Config(MagicModel):
    """Top-level config: the agents (who runs), the environments (where they run) and the
    workflows that use them."""

    agents: dict[str, AgentSpec] = Field(default_factory=dict)
    environments: Annotated[
        dict[str, Environment], Environment.meta_from_key(":", update_key=True)
    ] = Field(default_factory=dict)
    workflows: Annotated[dict[str, Workflow], Workflow.meta_from_key(":", update_key=True)] = Field(
        default_factory=dict
    )

    @field_validator("agents", mode="after")
    @classmethod
    def _name_agents(cls, agents: dict[str, AgentSpec]) -> dict[str, AgentSpec]:
        for name, agent in agents.items():
            agent.name = agent.name or name
        return agents

    @classmethod
    def load(cls, path: Path) -> Self:
        """Loads a Config instance from the config at the given filepath. Supports yaml, toml, and json.
        If the top level parsed object is not a dict, a ValueError is raised. If the top level key "include"
        is present, its value should be a list of filepaths (relative to the current config file) which should
        be loaded and merged with the current config file to produce the final Config. Merging is recursive on
        dictionaries per key-value pair, replaces scalar values, and extends lists with new values. Mismatched
        types result in the later config value replacing the earlier config. If the top level key "modules"
        is present, its value should be a list of python modules which are imported prior to model validation.
        References between workflows, agents and environments are checked once the config is loaded.
        """
        raw = load_file(path)
        if not isinstance(raw, dict):
            raise ValueError(f"{path} is not a dict. Got {type(raw).__name__}")
        base = {}
        for include in raw.pop("include", []):
            base = merge(base, load_file(path.parent / Path(include)))
        raw = merge(base, raw)
        if not isinstance(raw, dict):
            raise ValueError("Bad config include: failed to merge dictionaries")
        for mod in raw.pop("modules", []):
            importlib.import_module(mod)

        config = cls.model_validate(raw)
        config.validate_references()
        return config

    def validate_references(self) -> None:
        """Check that states name known agents and environments, that states sharing a role share
        an agent and environment, and that every environment uses the same host project."""
        for workflow in self.workflows.values():
            workflow.check_references(self.agents, self.environments)
        projects = {env.project.resolve() for env in self.environments.values()}
        if len(projects) > 1:
            raise ValueError(
                f"one project per config: environments use {sorted(map(str, projects))}"
            )
