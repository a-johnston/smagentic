from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar

from smagentic.magic import MagicModel, get_named_submodel_resolver
from smagentic.messages import AssistantMessage

if TYPE_CHECKING:
    from smagentic.messages import Message
    from smagentic.tool import Tool


class Provider(MagicModel, abstract=True):
    Resolver: ClassVar[Callable] = get_named_submodel_resolver("providers")

    model: str

    async def get_message(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[Tool],
    ) -> AssistantMessage:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.model!r})"
