import pytest

from smagentic.util import get_fqn, import_from_module, merge, partition


def test_partition():
    a, b = partition([1, 2, 3, 4], lambda x: x % 2 == 0)
    assert a == [2, 4]
    assert b == [1, 3]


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
