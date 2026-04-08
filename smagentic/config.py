import importlib
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field

from smagentic.agents import Agent
from smagentic.magic import MagicModel
from smagentic.providers import Provider
from smagentic.tool import Tool
from smagentic.toolboxes import Toolbox
from smagentic.util import load_file, merge
from smagentic.workflows import Workflow


class Config(MagicModel):
    """General workflow config which allows top-level definition of providers, tools, toolboxes, and agents
    to allow for those named instances to be reused through the workflow definitions.
    """

    providers: Annotated[dict[str, Provider], Provider.meta_from_key()] = Field(
        default_factory=dict
    )
    tools: Annotated[dict[str, Tool], Tool.meta_from_key()] = Field(default_factory=dict)
    toolboxes: Annotated[dict[str, Toolbox], Toolbox.meta_from_key()] = Field(default_factory=dict)
    agents: Annotated[dict[str, Agent], Agent.meta_from_key()] = Field(default_factory=dict)
    workflows: Annotated[dict[str, Workflow], Workflow.meta_from_key(":", update_key=True)] = Field(
        default_factory=dict
    )

    @classmethod
    def load(cls, path: Path) -> Self:
        """Loads a Config instance from the config at the given filepath. Supports yaml, toml, and json.
        If the top level parsed object is not a dict, a ValueError is raised. If the top level key "include"
        is present, its value should be a list of filepaths (relative to the current config file) which should
        be loaded and merged with the current config file to produce the final Config. Merging is recursive on
        dictionaries per key-value pair, replaces scalar values, and extends lists with new values. Mismatched
        types result in the later config value replacing the earlier config. If the top level key "modules"
        is present, its value should be a list of python modules which are imported prior to model validation.
        """
        raw = load_file(path)
        if not isinstance(raw, dict):
            raise ValueError(f"{path} is not a dict. Got {type(path).__name__}")
        base = {}
        for include in raw.pop("include", []):
            base = merge(base, load_file(path.parent / Path(include)))
        raw = merge(base, raw)
        if not isinstance(raw, dict):
            raise ValueError("Bad config include: failed to merge dictionaries")
        for mod in raw.pop("modules", []):
            importlib.import_module(mod)

        return cls.model_validate(raw)
