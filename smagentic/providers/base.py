"""Abstract Provider base — all LLM backends extend this."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from pydantic import Field

from smagentic.magic import RegisteredMagicModel

if TYPE_CHECKING:
    from smagentic.types import CompletionResponse, Message, Tool


class Provider(RegisteredMagicModel, abstract=True):
    """Base class for all LLM providers.

    Subclasses are auto-registered by snake-cased name (e.g. AnthropicProvider
    → "anthropic_provider", or set explicitly with key="anthropic").

    Instances are registered by `name` so they can be referenced by string
    in workflow configs:

        providers:
          anthropic:implementer:
            model: claude-opus-4-6
        states:
          implement:
            agent:
              provider: implementer   # string → Provider.get_instance("implementer")
    """

    # Auto-generated so Python API users don't need to supply a name,
    # but named providers can be looked up by string in configs.
    name: str = Field(default_factory=lambda: str(uuid.uuid4()))
    model: str

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[Tool],
    ) -> CompletionResponse:
        raise NotImplementedError

    # Convenience: allow extra kwargs so subclasses don't need to repeat this
    model_config = {"arbitrary_types_allowed": True}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, model={self.model!r})"

    # Pydantic serialization: exclude the auto-generated UUID names from dumps
    # so round-tripped configs stay clean. Named providers (non-UUID) are kept.
    def model_dump(self, **kwargs: Any) -> dict[str, Any]:
        d = super().model_dump(**kwargs)
        try:
            uuid.UUID(d.get("name", ""))
            d.pop("name", None)
        except ValueError:
            pass
        return d
