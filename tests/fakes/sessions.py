"""An in-process stand-in for AcpSession.open that records what it was asked to open."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FakeSession:
    command: list[str]
    kwargs: dict[str, Any]
    alive: bool = True
    prompts: list[str] = field(default_factory=list)

    async def prompt(self, text: str) -> str:
        self.prompts.append(text)
        return ""

    async def close(self) -> None:
        self.alive = False


class FakeSessionOpener:
    def __init__(self) -> None:
        self.opened: list[FakeSession] = []

    async def __call__(self, command: list[str], **kwargs: Any) -> Any:
        session = FakeSession(command=command, kwargs=kwargs)
        self.opened.append(session)
        return session
