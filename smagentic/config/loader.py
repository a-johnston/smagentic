"""Load Workflow objects from YAML / TOML config files or dicts."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from smagentic.config.schema import WorkflowConfig
from smagentic.providers.anthropic import AnthropicProvider
from smagentic.providers.ollama import OllamaProvider
from smagentic.types import Tool
from smagentic.workflow import AgentConfig, State, Workflow


def load_workflow_file(path: str | Path) -> tuple[Workflow, dict[str, Any]]:
    """Load a Workflow from a YAML or TOML file.

    Returns both the Workflow object and the raw config dict. The raw config
    is stored alongside pending tasks so they can be reconstructed for reply.
    """
    p = Path(path)
    raw = _read_file(p)
    return load_workflow(raw), raw


def load_workflow(data: dict[str, Any]) -> Workflow:
    """Load a Workflow from a plain dict (already parsed from YAML/TOML)."""
    cfg = WorkflowConfig.model_validate(data)
    states: dict[str, State] = {}

    for state_name, state_cfg in cfg.states.items():
        agent: AgentConfig | None = None
        if state_cfg.agent is not None:
            a = state_cfg.agent
            provider = _build_provider(a.provider, a.provider_options)
            tools = [_build_tool(t) for t in a.tools]
            agent = AgentConfig(
                provider=provider,
                model=a.model,
                system_prompt=a.system_prompt,
                tools=tools,
                max_turns=a.max_turns,
            )
        states[state_name] = State(
            transitions=state_cfg.transitions,
            agent=agent,
            terminal=state_cfg.terminal,
            user=state_cfg.user,
            metadata=state_cfg.metadata,
        )

    return Workflow(
        name=cfg.name,
        states=states,
        initial_state=cfg.initial_state,
        description=cfg.description,
    )


def _read_file(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        import yaml  # type: ignore[import-untyped]
        return yaml.safe_load(path.read_text())  # type: ignore[no-any-return]
    if suffix == ".toml":
        import tomllib
        return tomllib.loads(path.read_text())  # type: ignore[no-any-return]
    raise ValueError(f"Unsupported config format: {suffix} (expected .yaml, .yml, or .toml)")


def _build_provider(name: str, options: dict[str, Any]) -> Any:
    if name == "anthropic":
        return AnthropicProvider(**options)
    if name == "ollama":
        return OllamaProvider(**options)
    # Allow dotted import path for custom providers
    return _import_dotted(name)(**options)


def _build_tool(cfg: Any) -> Tool:
    handler = _import_dotted(cfg.handler)
    return Tool(
        name=cfg.name,
        description=cfg.description,
        parameters=cfg.parameters,
        handler=handler,
    )


def _import_dotted(dotted: str) -> Any:
    """Import and return an object from a dotted Python path, e.g. 'pkg.mod.func'."""
    module_path, _, attr = dotted.rpartition(".")
    if not module_path:
        raise ValueError(f"Cannot import '{dotted}': must be a dotted path")
    mod = importlib.import_module(module_path)
    return getattr(mod, attr)
