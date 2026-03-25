from typing import TYPE_CHECKING

from smagentic.magic import NamedMagicModel
from smagentic.messages import AssistantMessage

if TYPE_CHECKING:
    from smagentic.messages import Message
    from smagentic.tool import Tool


class Provider(NamedMagicModel, abstract=True):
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
