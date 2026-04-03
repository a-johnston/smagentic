from dataclasses import dataclass, field

from smagentic.agents.permissions import Permissions


@dataclass
class Session:
    session_id: str | None = None
    messages_sent_count: int = 0
    permissions: Permissions = field(default_factory=Permissions)
