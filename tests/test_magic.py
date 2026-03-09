from typing import Annotated
from unittest import TestCase

from pydantic import ValidationError

from smagentic.magic import MagicModel, RegisteredMagicModel


def unpack_validation_error(exc: ValidationError) -> Exception:
    return exc.errors()[0]["ctx"]["error"]


class A(MagicModel, abstract=True):
    a: int


class B(A):
    b: float


class C(A):
    c: str


class Data(MagicModel):
    data: list[A]


class MagicModelTest(TestCase):
    def setUp(self):
        self.expected_b = B(a=123, b=3.14)
        self.expected_c = C(a=123, c="test")
        self.expected_data = Data(data=[self.expected_b, self.expected_c])
        self.raw_b = dict(type="b", a=123, b=3.14)
        self.raw_c = dict(type="c", a=123, c="test")
        self.raw_data = dict(data=[self.raw_b, self.raw_c])

    def test_subclass_redirect(self):
        self.assertEqual(self.expected_b, A.model_validate(self.raw_b))
        self.assertEqual(self.expected_c, A.model_validate(self.raw_c))
        self.assertEqual(self.raw_b, self.expected_b.model_dump())
        self.assertEqual(self.raw_c, self.expected_c.model_dump())

    def test_nested_resolution(self):
        self.assertEqual(self.expected_data, Data.model_validate(self.raw_data))
        self.assertEqual(self.raw_data, self.expected_data.model_dump())

    def test_base_init_error(self):
        with self.assertRaises(ValidationError) as exc_info:
            MagicModel()
        exc = unpack_validation_error(exc_info.exception)
        self.assertEqual("Meta model cannot be instantiated", str(exc))

    def test_abstract_init_error(self):
        with self.assertRaises(ValidationError) as exc_info:
            A(a=123)
        exc = unpack_validation_error(exc_info.exception)
        self.assertEqual('Abstract A has no default impl and "type" key not provided', str(exc))

    def test_unknown_key_error(self):
        with self.assertRaises(ValidationError) as exc_info:
            A.model_validate({"type": "d"})
        exc = unpack_validation_error(exc_info.exception)
        self.assertEqual('Unknown key "d" for class A. Registered keys are [b, c].', str(exc))

    def test_wrong_key_error(self):
        with self.assertRaises(ValidationError) as exc_info:
            B.model_validate({"type": "d"})
        exc = unpack_validation_error(exc_info.exception)
        self.assertEqual("Tried to instantiate B with type=d", str(exc))


class ExplicitKey(RegisteredMagicModel):
    name: str


class ExplicitKeyA(ExplicitKey):
    value: int


class ExplicitKeyB(ExplicitKey):
    value: float


class ImplicitKey(RegisteredMagicModel, instance_key="key"):
    pass


class ImplicitKeyA(ImplicitKey):
    value: int


class ImplicitKeyB(ImplicitKey):
    value: float


class ExplicitKeyCollection(MagicModel):
    values: Annotated[dict[str, ExplicitKey], ExplicitKey.mapping_keys_validator(separator=":")]


Mode = RegisteredMagicModel.Mode


class RegisteredMagicModelTest(TestCase):
    def setUp(self):
        self.a = ExplicitKeyA(name="foo", value=1)
        self.b = ExplicitKeyB(name="bar", value=2.5)

    def test_instance_registration(self):
        self.assertEqual(self.a, ExplicitKey.get_instance("foo"))
        self.assertEqual(self.b, ExplicitKey.get_instance("bar"))
        self.assertEqual(2, len(ExplicitKey.get_instances()))

    def test_instance_registration_injected_key(self):
        a = ImplicitKeyA.model_validate(dict(key="foo", value=1))
        b = ImplicitKeyB.model_validate(dict(key="bar", value=2.5))
        self.assertEqual(a, ImplicitKey.get_instance("foo"))
        self.assertEqual(b, ImplicitKey.get_instance("bar"))
        self.assertEqual(2, len(ImplicitKey.get_instances()))

    def test_dict_validator_instance_key(self):
        raw = {"values": {"foo": {"type": "a", "value": 1}, "bar": {"type": "b", "value": 2.5}}}
        expected = ExplicitKeyCollection(values={"foo": self.a, "bar": self.b})
        self.assertEqual(expected, ExplicitKeyCollection.model_validate(raw))

    def test_dict_validator_class_and_key(self):
        raw = {"values": {"a:foo": {"value": 1}, "b:bar": {"value": 2.5}}}
        expected = ExplicitKeyCollection(values={"a:foo": self.a, "b:bar": self.b})
        self.assertEqual(expected, ExplicitKeyCollection.model_validate(raw))

    def test_mode_resolution_equal_value(self):
        other_a = ExplicitKeyA(name="foo", value=1)
        self.assertEqual(self.a, other_a)
        self.assertTrue(other_a is not self.a)

        self.assertEqual((False, other_a), Mode.Ignore._resolve(other_a, self.a))
        self.assertEqual((True, other_a), Mode.Replace._resolve(other_a, self.a))
        self.assertEqual((False, self.a), Mode.Intern._resolve(other_a, self.a))
        self.assertEqual((True, other_a), Mode.Update._resolve(other_a, self.a))
        self.assertEqual((False, None), Mode.Error._resolve(other_a, self.a))

    def test_mode_resolution_unequal_value(self):
        other_a = ExplicitKeyA(name="foo", value=1)
        other_a.value = 2
        self.assertNotEqual(self.a, other_a)

        for mode in [Mode.Ignore, Mode.Replace, Mode.Intern, Mode.Error]:
            self.assertEqual((False, None), mode._resolve(other_a, self.a))
        self.assertEqual(
            (True, other_a), RegisteredMagicModel.Mode.Update._resolve(other_a, self.a)
        )
