from dataclasses import dataclass

from pydantic import Field

from smagentic.agents.permissions import Permissions


@dataclass
class Session:
    session_id: str | None = None
    messages_sent_count: int = 0
    permissions: Permissions = Field(default_factory=Permissions)
