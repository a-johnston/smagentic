from smagentic.task import Revision, SpawnResult
from smagentic.workflows.fsm.prompts import render_entry

START = Revision(source="fake-1", name="feat", id="abcdef1234567890" * 2 + "abcdefgh")
CHILD = Revision(source="fake-3", name="fix", id="1234567890ab" + "0" * 28)


def _headings(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("## ")]


def test_full_entry():
    text = render_entry(
        "Review the change.",
        task_message="Add hello()",
        incoming="Implemented hello()",
        start_name="host/fake-1/feat",
        start=START,
        imports=[("host/fake-3/fix", CHILD)],
        transitions=["approve", "implement"],
        spawn_results={
            "t2": SpawnResult(
                workflow_name="fixer", status="success", last_message="fixed", produced=CHILD
            )
        },
    )
    assert _headings(text) == [
        "## Task",
        "## Message",
        "## Start from",
        "## Child results",
        "## Instructions",
    ]
    assert "Add hello()" in text
    assert "Implemented hello()" in text
    assert "`host/fake-1/feat` at abcdef123456" in text
    assert "fixer (t2): success, branch `host/fake-3/fix` at 1234567890ab" in text
    assert "Review the change." in text
    assert "`transition` tool exactly once" in text
    assert "commit your work on a branch" in text
    assert "Next states: approve, implement" in text
    assert "current_state" in text


def test_empty_sections_omitted():
    text = render_entry(
        "",
        task_message="Add hello()",
        incoming="Add hello()",
        start_name=None,
        start=None,
        imports=[],
        spawn_results={},
    )
    assert _headings(text) == ["## Task", "## Instructions"]
    assert "`transition` tool exactly once" in text


def test_continuing_conversation_sends_only_whats_new():
    text = render_entry(
        "Implement it.",
        task_message="Add hello()",
        incoming="Please add a docstring",
        start_name="feat",
        start=START,
        imports=[],
        spawn_results={},
        full=False,
    )
    assert _headings(text) == ["## Message", "## Start from"]
    assert "Add hello()" not in text


def test_entry_lists_children_already_spawned_in_this_state():
    # After a restart the step runs again; its children were recorded and still run.
    text = render_entry(
        "",
        task_message="t",
        incoming="",
        start_name=None,
        start=None,
        imports=[],
        spawn_results={},
        spawned=["c1", "c2"],
    )
    assert "## Already spawned" in text
    assert "c1, c2" in text
    assert "don't spawn them again" in text


def test_entry_says_when_the_container_was_replaced():
    text = render_entry(
        "",
        task_message="t",
        incoming="m",
        start_name="feat",
        start=START,
        imports=[],
        spawn_results={},
        full=False,
        replaced="devbox-old",
    )
    assert "## Container replaced" in text
    assert "devbox-old" in text
    assert "`feat`" in text
