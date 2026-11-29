from smagentic.workflows.workflow import Workflow

__all__ = ["Workflow"]

# Register the built-in workflow and state types for config loading.
import smagentic.workflows.fsm  # noqa: E402, F401
