from smagentic.agents.session import Session


def test_session_defaults():
    s = Session()
    assert s.messages_sent_count == 0
    assert s.session_id is None


def test_session_mutable():
    s = Session()
    s.messages_sent_count = 3
    s.session_id = "abc"
    assert s.messages_sent_count == 3
    assert s.session_id == "abc"


def test_session_explicit_construction():
    s = Session(messages_sent_count=5, session_id="xyz")
    assert s.messages_sent_count == 5
    assert s.session_id == "xyz"
