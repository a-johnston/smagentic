from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from smagentic.agents import AgentSpec

if TYPE_CHECKING:
    from smagentic.environments import Environment
    from smagentic.store import TaskStore
    from smagentic.workflows import Workflow


@dataclass
class AppContext:
    """Application-wide context for shared configured instances. Not context-local."""

    workflows: dict[str, Workflow]
    store: TaskStore
    runner: Any
    agents: dict[str, AgentSpec] = field(default_factory=dict)
    environments: dict[str, Environment] = field(default_factory=dict)


_app_context: AppContext | None = None


def try_get_app_context() -> AppContext | None:
    return _app_context


def get_app_context() -> AppContext:
    if _app_context:
        return _app_context
    raise RuntimeError("No active AppContext")


@contextmanager
def use_app_context(ctx: AppContext) -> Generator[AppContext]:
    if not isinstance(ctx, AppContext):
        raise ValueError(ctx)
    global _app_context
    prev = _app_context
    _app_context = ctx
    try:
        yield ctx
    finally:
        _app_context = prev
