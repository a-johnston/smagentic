from smagentic.agents.permissions import ExecutePermission
from smagentic.messages import AssistantMessage, Content, PermissionPrompt


def test_permission_prompt_is_content():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    assert isinstance(prompt, Content)


def test_permission_prompt_in_assistant_message():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    msg = AssistantMessage(content=[prompt])
    found = msg.get_content(PermissionPrompt)
    assert len(found) == 1
    assert found[0].tool_call_id == "tc-1"
    assert found[0].permission.allowed is False


def test_permission_prompt_roundtrip():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    msg = AssistantMessage(content=[prompt])
    dump = msg.model_dump()
    restored = AssistantMessage.model_validate(dump)
    found = restored.get_content(PermissionPrompt)
    assert len(found) == 1
    assert found[0].tool_call_id == "tc-1"
    assert found[0].title == "Bash"
    assert isinstance(found[0].permission, ExecutePermission)
