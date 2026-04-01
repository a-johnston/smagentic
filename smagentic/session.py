from dataclasses import dataclass

__all__ = ["Session"]


@dataclass
class Session:
    messages_sent_count: int = 0
    session_id: str | None = None
