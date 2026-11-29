import json

import pytest

from smagentic.util import format_exc, get_fqn, import_from_module, load_file, merge, uuid_str


def test_merge_dict():
    m = merge(dict(a=1, b=2), dict(a=3, c=4))
    assert m == dict(a=3, b=2, c=4)


def test_merge_list():
    m = merge([1, 2, 3], [2, 3, 4])
    assert m == [1, 2, 3, 4]


def test_merge_nested():
    m = merge(dict(a=[1, 2], b=2), dict(a=[2, 3], c=3))
    assert m == dict(a=[1, 2, 3], b=2, c=3)


def test_get_and_import_fqn():
    fqn = get_fqn(get_fqn)
    assert fqn == "smagentic.util.get_fqn"
    assert import_from_module(fqn) == get_fqn


def test_import_wrong_type_error():
    expected = "Value at 'smagentic.util.get_fqn' is not an instance of int"
    with pytest.raises(ValueError, match=expected):
        import_from_module("smagentic.util.get_fqn", int)


def test_import_requires_dotted_path():
    with pytest.raises(ValueError, match="dotted path"):
        import_from_module("nodots")


def test_format_exc():
    assert format_exc(None) is None
    try:
        raise ValueError("boom")
    except ValueError as exc:
        text = format_exc(exc)
    assert text is not None and "ValueError: boom" in text


def test_uuid_str_is_unique():
    assert uuid_str() != uuid_str()


def test_load_file(tmp_path):
    (tmp_path / "a.yaml").write_text("a: 1\n")
    (tmp_path / "b.toml").write_text("b = 2\n")
    (tmp_path / "c.json").write_text(json.dumps({"c": 3}))
    assert load_file(tmp_path / "a.yaml") == {"a": 1}
    assert load_file(tmp_path / "b.toml") == {"b": 2}
    assert load_file(tmp_path / "c.json") == {"c": 3}
    (tmp_path / "d.txt").write_text("")
    with pytest.raises(ValueError, match="Can't handle"):
        load_file(tmp_path / "d.txt")
