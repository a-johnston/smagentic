from acp.schema import (
    ToolCallStart,
    ToolCallUpdate,
)

from smagentic.agents.acp import UnifiedToolCall


def build[T: ToolCallStart | ToolCallUpdate](cls: type[T], **kwargs) -> T:
    if cls == ToolCallStart:
        kwargs["session_update"] = "tool_call"
    print(kwargs)
    return cls.model_validate(kwargs)


def test_update_precedence():
    start = build(
        ToolCallStart,
        title="start",
        tool_call_id="start",
        field_meta={"start": "start"},
        status="pending",
    )
    update_a = build(ToolCallUpdate, title="update_a", status="in_progress", tool_call_id="bad")
    update_b = build(ToolCallUpdate, title="update_b", field_meta={"end": "end"}, tool_call_id="b")

    unified = UnifiedToolCall(start, update_a, update_b)

    assert unified.tool_call_id == "start"  # Updates do not override tool_call_id
    assert unified.title == "update_b"
    assert unified.field_meta == {"end": "end"}
    assert unified.status == "in_progress"
