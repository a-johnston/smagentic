from smagentic.messages import AssistantMessage, TextContent


def test_assistant_message_get_content():
    msg = AssistantMessage(content=[TextContent(text="hello")])
    found = msg.get_content(TextContent)
    assert len(found) == 1
    assert found[0].text == "hello"


def test_assistant_message_empty_content():
    msg = AssistantMessage()
    assert msg.get_content(TextContent) == []
