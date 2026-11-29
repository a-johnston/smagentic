from acp.schema import (
    SessionConfigOptionSelect,
    SessionConfigSelectGroup,
    SessionConfigSelectOption,
)


class ConfigOptionError(ValueError):
    """A wanted session config value (model, effort) is not offered by the harness."""


def _values(option: SessionConfigOptionSelect) -> list[SessionConfigSelectOption]:
    values: list[SessionConfigSelectOption] = []
    for entry in option.options:
        if isinstance(entry, SessionConfigSelectGroup):
            values.extend(entry.options)
        else:
            values.append(entry)
    return values


def choose_option(
    options: list[SessionConfigOptionSelect], category: str, wanted: str
) -> tuple[str, str]:
    """Find the config option of `category` and the value matching `wanted`, by value id first and
    then by display name. Returns `(config_id, value)`."""
    option = next((o for o in options if o.category == category), None)
    if option is None:
        raise ConfigOptionError(f"harness offers no {category} option")
    values = _values(option)
    for matches in (
        lambda v: v.value == wanted,
        lambda v: v.name == wanted,
        lambda v: v.name.casefold() == wanted.casefold(),
    ):
        if found := next((v for v in values if matches(v)), None):
            return option.id, found.value
    available = ", ".join(v.value for v in values)
    raise ConfigOptionError(f"{category} {wanted!r} not offered; available: {available}")
