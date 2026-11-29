import pytest
from acp.schema import (
    SessionConfigOptionSelect,
    SessionConfigSelectGroup,
    SessionConfigSelectOption,
)

from smagentic.acp import ConfigOptionError, choose_option


def _select(id: str, category: str, values: list[tuple[str, str]], grouped: bool = False):
    options = [SessionConfigSelectOption(value=v, name=n) for v, n in values]
    return SessionConfigOptionSelect(
        id=id,
        name=id.title(),
        category=category,
        type="select",
        current_value=values[0][0],
        options=[SessionConfigSelectGroup(group="g", name="G", options=options)]
        if grouped
        else options,
    )


OPTIONS = [
    _select(
        "model-id", "model", [("claude-opus-5-5", "Opus 5.5"), ("claude-sonnet-5-5", "Sonnet")]
    ),
    _select("effort", "thought_level", [("low", "Low"), ("high", "High")], grouped=True),
]


def test_match_by_id():
    assert choose_option(OPTIONS, "model", "claude-sonnet-5-5") == ("model-id", "claude-sonnet-5-5")


def test_match_by_name():
    assert choose_option(OPTIONS, "model", "Opus 5.5") == ("model-id", "claude-opus-5-5")
    assert choose_option(OPTIONS, "thought_level", "high") == ("effort", "high")
    assert choose_option(OPTIONS, "model", "opus 5.5") == ("model-id", "claude-opus-5-5")


def test_missing_category():
    with pytest.raises(ConfigOptionError, match="harness offers no mode option"):
        choose_option(OPTIONS, "mode", "bypassPermissions")


def test_unknown_value_lists_available():
    with pytest.raises(
        ConfigOptionError, match=r"thought_level 'max' not offered; available: low, high"
    ):
        choose_option(OPTIONS, "thought_level", "max")
