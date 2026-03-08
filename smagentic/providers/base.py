"""Provider protocol — any LLM backend implements this."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from smagentic.types import CompletionResponse, Message, Tool


@runtime_checkable
class Provider(Protocol):
    """Minimal interface every LLM provider must implement."""

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[Tool],
        model: str,
    ) -> CompletionResponse:
        """Send a completion request and return the response."""
        ...
