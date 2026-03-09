"""Abstract Provider base — all LLM backends extend this."""

from __future__ import annotations

from typing import TYPE_CHECKING

from smagentic.magic import MagicModel

if TYPE_CHECKING:
    from smagentic.types import CompletionResponse, Message, Tool


class Provider(MagicModel, abstract=True):
    """Base class for all LLM providers.

    Subclasses are registered by key for type dispatch (e.g. AnthropicProvider
    → key="anthropic"), so configs can use {"type": "anthropic", "model": "..."}.
    """

    model: str

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[Tool],
    ) -> CompletionResponse:
        raise NotImplementedError

    model_config = {"arbitrary_types_allowed": True}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"
