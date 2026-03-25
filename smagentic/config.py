import importlib
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field

from smagentic.agent import Agent
from smagentic.magic import MagicModel
from smagentic.providers import Provider
from smagentic.runner import Runner
from smagentic.store import TaskStore
from smagentic.tool import Tool
from smagentic.util import load_file, merge
from smagentic.workflows import Workflow


class Config(MagicModel):
    runner: Runner = Field(default_factory=Runner)
    store: TaskStore = Field(default_factory=TaskStore)
    providers: Annotated[dict[str, Provider], Provider.meta_from_key()] = Field(
        default_factory=dict
    )
    agents: Annotated[dict[str, Agent], Agent.meta_from_key()] = Field(default_factory=dict)
    tools: Annotated[dict[str, Tool], Tool.meta_from_key()] = Field(default_factory=dict)
    workflows: Annotated[dict[str, Workflow], Workflow.meta_from_key(":")] = Field(
        default_factory=dict
    )

    def get_workflow(self, key: str) -> Workflow:
        """Return a workflow by name. Workflows keyed into the workflows map can be keyed by either
        name or name with a type prefix, so this helper allows fast-matching against the given key
        with a fallback to find the workflow by name if keyed with a type prefix. A ValueError is
        raised if the given key does not match exactly one workflow instance.
        """
        if key in self.workflows:
            return self.workflows[key]
        candidates = {
            reg_key: workflow
            for reg_key, workflow in self.workflows.items()
            if ":" in reg_key and reg_key.split(":", 1)[1] == key
        }
        if not candidates:
            msg = f"Unknown workflow {key!r}. Valid names are {sorted(self.workflows)} with optional type prefixes."
            raise ValueError(msg)
        if len(candidates) > 1:
            msg = f"Multiple matching names {sorted(candidates)}: please specify type prefix."
        return next(iter(candidates.values()))

    @classmethod
    def load(cls, path: Path) -> Self:
        raw = load_file(path)
        base = {}
        for include in raw.pop("include", []):
            base = merge(base, load_file(path.parent / Path(include)))
        raw = merge(base, raw)
        if not isinstance(raw, dict):
            raise ValueError("Bad config include: failed to merge dictionaries")
        for mod in raw.pop("modules", []):
            importlib.import_module(mod)

        return cls.model_validate(raw, context={})
