from pydantic import BaseModel


class AgentSpec(BaseModel):
    """Who runs an agent node: a harness, plus the model and effort to select in its sessions."""

    name: str = ""
    harness: str
    model: str | None = None
    effort: str | None = None
