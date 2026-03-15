"""Load Workflow objects from YAML / TOML config files or dicts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from smagentic.config.schema import WorkflowConfig, preprocess_providers, preprocess_tools
from smagentic.fsm import StateMachineWorkflow
from smagentic.providers.base import Provider
from smagentic.types import Tool


def load_workflow_file(path: str | Path) -> tuple[StateMachineWorkflow, dict[str, Any]]:
    """Load a StateMachineWorkflow from a YAML or TOML file.

    Returns both the StateMachineWorkflow object and the raw config dict. The raw config
    is stored alongside pending tasks so they can be reconstructed for reply.
    """
    p = Path(path)
    raw = _read_file(p)
    return load_workflow(raw), raw


def load_workflow(data: dict[str, Any]) -> StateMachineWorkflow:
    """Load a StateMachineWorkflow from a plain dict (already parsed from YAML/TOML).

    Providers and tools are parsed first and passed as Pydantic validation
    context so that state configs can reference them by name string.
    """
    # Step 1: parse providers and tools to build the context for name resolution
    providers: dict[str, Provider] = {
        name: Provider.model_validate(spec)
        for name, spec in preprocess_providers(data.get("providers", {})).items()
    }
    tools: dict[str, Tool] = {
        name: Tool.model_validate(spec)
        for name, spec in preprocess_tools(data.get("tools", {})).items()
    }

    # Step 2: validate the full config, passing context so AgentConfig field
    # validators can resolve provider/tool name strings to instances
    cfg = WorkflowConfig.model_validate(data, context={"providers": providers, "tools": tools})

    return cfg.to_workflow()


def _read_file(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        import yaml
        return yaml.safe_load(path.read_text())
    if suffix == ".toml":
        import tomllib
        return tomllib.loads(path.read_text())
    raise ValueError(f"Unsupported config format: {suffix} (expected .yaml, .yml, or .toml)")
