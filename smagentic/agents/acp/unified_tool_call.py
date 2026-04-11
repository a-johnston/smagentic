from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from acp.schema import (
        ContentToolCallContent,
        FileEditToolCallContent,
        TerminalToolCallContent,
        ToolCallLocation,
        ToolCallStart,
        ToolCallStatus,
        ToolCallUpdate,
        ToolKind,
    )


class UnifiedToolCall:
    def __init__(self, start: ToolCallStart, *updates: ToolCallUpdate):
        self._start = start
        self._updates = list(updates)

    def update(self, update: ToolCallUpdate) -> None:
        self._updates.append(update)

    @property
    def tool_call_id(self) -> str:
        return self._start.tool_call_id

    def _get_attr(self, attr: str) -> Any:
        for update in reversed(self._updates):
            if (val := getattr(update, attr)) is not None:
                return val
        return getattr(self._start, attr)

    @property
    def field_meta(self) -> dict[str, Any] | None:
        """The _meta property is reserved by ACP to allow clients and agents to attach additional
        metadata to their interactions. Implementations MUST NOT make assumptions about values at
        these keys.

        See protocol docs: [Extensibility](https://agentclientprotocol.com/protocol/extensibility)"
        """
        return self._get_attr("field_meta")

    @property
    def content(
        self,
    ) -> list[ContentToolCallContent | FileEditToolCallContent | TerminalToolCallContent] | None:
        return self._get_attr("content")

    @property
    def kind(self) -> ToolKind | None:
        return self._get_attr("kind")

    @property
    def locations(self) -> list[ToolCallLocation] | None:
        return self._get_attr("locations")

    @property
    def raw_input(self) -> Any:
        return self._get_attr("raw_input")

    @property
    def raw_output(self) -> Any:
        return self._get_attr("raw_output")

    @property
    def status(self) -> ToolCallStatus | None:
        return self._get_attr("status")

    @property
    def title(self) -> str:
        return self._get_attr("title")
