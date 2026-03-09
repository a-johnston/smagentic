import re
from collections.abc import Mapping
from enum import Enum, auto
from inspect import getmodule, stack
from typing import Any, Self, cast

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    ValidatorFunctionWrapHandler,
    model_validator,
)
from pydantic_core import PydanticUndefinedType

__all__ = ["MagicModel", "RegisteredMagicModel"]

SUBCLS_ATTR = "_subclass_map_"
INSTANCE_REG = "_instances_"
DEFAULT_ATTR = "_default_"
ABSTRACT_ATTR = "_abstract_"
MODE_ATTR = "_mode_"
CLASS_DISCRIMINATOR_ATTR = "_key_"
INSTANCE_DISCRIMINATOR_ATTR = "_instance_key_"
DEFAULT_CLASS_DISCRIMINATOR = "type"
DEFAULT_INSTANCE_DISCRIMINATOR = "name"


def to_snake(s: str) -> str:
    """Converts a pascal or camel case string into snake case."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", s).lower()


class MagicModel(BaseModel):
    """BaseModel variant which allows a model to be validated into any of its subclasses based on a given field
    rather than a discriminated union. By default, this field is "type" but this can be changed by passing an
    argument to the base model during creation:

        class Foo(MagicModel, key='kind'):
            pass

        class Bar(Foo):
            pass

        In : Foo.model_validate(kind='bar')
        Out: Bar(kind='bar')
        In : Bar()
        Out: Bar(kind='bar')

    The identifying name can be automatically determined from the class names or explicitly provided as `key=abc`
    for child classes. This field is injected into the model and is present in the serialized dict to support
    round tripping. It is an error to explicitly construct a subclass with the wrong identifier. Any logic relying
    on subclass discrimination should construct instances with `model_validate`.

    Extensions to MagicModel, such as RegisteredMagicModel, should override get_meta_model so immediate subclasses
    to that extension will be treated as base models.
    """

    @classmethod
    def get_class_discriminator(cls) -> str:
        return getattr(cls, CLASS_DISCRIMINATOR_ATTR) or DEFAULT_CLASS_DISCRIMINATOR

    @classmethod
    def get_meta_model(cls) -> type[MagicModel]:
        return MagicModel

    @classmethod
    def get_base_model(cls: type[MagicModel]) -> type[MagicModel]:
        meta = cls.get_meta_model()
        if cls == meta:
            raise ValueError("No base for meta model")
        base = cls.mro()[-(len(meta.mro()) + 1)]
        assert issubclass(base, meta)
        return base

    @classmethod
    def is_abstract(cls) -> bool:
        return getattr(cls, ABSTRACT_ATTR) if ABSTRACT_ATTR in dir(cls) else False

    @classmethod
    def get_default_impl(cls) -> str:
        return getattr(cls, DEFAULT_ATTR, "")

    @classmethod
    def _register_subclass(cls, key: str) -> str:
        base = cls.get_base_model()
        key = key or to_snake(cls.__name__.replace(base.__name__, ""))
        if not key:
            raise ValueError(f"Cannot determine key for {cls}, explicit value required")
        subclasses = getattr(base, SUBCLS_ATTR)
        if (existing := subclasses.get(key, cls)) and cls != existing:
            raise ValueError(f"{key} ({cls}) already registered by {existing} for {base}")
        subclasses[key] = cls
        return key

    @classmethod
    def _inject_field[T](
        cls,
        name: str,
        kind: type[T],
        default: T | type[PydanticUndefinedType] = PydanticUndefinedType,
    ) -> None:
        if hasattr(cls, name):
            raise ValueError(f"{cls} already has attribute {name}")
        cls.__annotations__[name] = kind
        setattr(cls, name, Field(default=default))

    def __init_subclass__(
        cls, /, key: str = "", abstract: bool = False, default: str = "", **kwargs
    ) -> None:
        super().__init_subclass__(**kwargs)
        if cls == cls.get_meta_model():
            return
        if cls == cls.get_base_model():
            setattr(cls, SUBCLS_ATTR, {})
            setattr(cls, CLASS_DISCRIMINATOR_ATTR, key)
            setattr(cls, ABSTRACT_ATTR, abstract)
            setattr(cls, DEFAULT_ATTR, default)
        else:
            if abstract or default:
                raise ValueError(f"{cls}: Only base model classes can provide abstract/default")
            key = cls._register_subclass(key)
            discriminator = cls.get_class_discriminator()
            if not hasattr(cls, discriminator):
                cls.__annotations__[discriminator] = str
                cls._inject_field(discriminator, str, key)
            print(f"\nnew instance {key}:")
            for frame in stack():
                print(getmodule(frame.frame))

    @model_validator(mode="wrap")
    @classmethod
    def _parse_into_subclass(cls, data: Any, handler: ValidatorFunctionWrapHandler) -> Self:
        if cls == cls.get_meta_model():
            raise ValueError("Meta model cannot be instantiated")
        if not isinstance(data, dict):
            return handler(data)
        base = cls.get_base_model()
        discriminator = cls.get_class_discriminator()
        if cls == base:
            key = data.get(discriminator, cls.get_default_impl())
            if key:
                subcls = getattr(cls, SUBCLS_ATTR).get(key)
                if not subcls:
                    ok = ", ".join(sorted(getattr(cls, SUBCLS_ATTR)))
                    raise ValueError(
                        f'Unknown key "{key}" for class {cls.__name__}. Registered keys are [{ok}].'
                    )
                return subcls.model_validate(data)
            if getattr(cls, ABSTRACT_ATTR):
                raise ValueError(
                    f'Abstract {cls.__name__} has no default impl and "{discriminator}" key not provided'
                )
        else:
            field = cls.model_fields[discriminator]
            key = data.get(discriminator, field.default)
            if field.default != key:
                raise ValueError(f"Tried to instantiate {cls.__name__} with {discriminator}={key}")
        return handler(data)

    def model_dump(self, **kwargs) -> dict[str, Any]:
        return super().model_dump(serialize_as_any=True, **kwargs)

    def model_dump_json(self, **kwargs) -> str:
        return super().model_dump_json(serialize_as_any=True, **kwargs)


class RegisteredMagicModel(MagicModel):
    """Variant of MagicModel which registers named instances for a given base class. By default, the field 'name' is
    used as the registration key but this can be overridden by providing instance_key while defining the base model.

    If two instances are registered with the same key, the behavior is determined by the Mode flag."""

    class Mode(Enum):
        """Determines how to handle the case of a shared registration key between two instances. If the two instances
        are not equal, every mode besides Update will raise an error."""

        Ignore = auto()
        """Default. The new instance will be returned but not registered into the map."""

        Replace = auto()
        """The new instance will replace the old instance in the registration map and be returned."""

        Intern = auto()
        """The new instance will not be registered into the map. With model_validate, the existing instance is returned."""

        Update = auto()
        """Same as Replace but no error is raised if the values are not equal."""

        Error = auto()
        """Always error if two keys attempt to be registered."""

        def _resolve[T: RegisteredMagicModel](self, new: T, old: T | None) -> tuple[bool, T | None]:
            """Given two instances, returns a tuple indicating if the new value should be registered and which
            instance to return. Returns None instead of an instance if the resolution is rejected by the mode."""
            if old is None:
                return True, new
            if self == RegisteredMagicModel.Mode.Error:
                return False, None
            if self == RegisteredMagicModel.Mode.Update:
                return True, new
            if new != old:
                return False, None
            if self == RegisteredMagicModel.Mode.Intern:
                return False, old
            if self == RegisteredMagicModel.Mode.Replace:
                return True, new
            return False, new  # Fallthrough to default handling, Mode.Ignore

    @classmethod
    def get_instance_validator(cls, data: Any) -> BeforeValidator:
        def validator(data: Any) -> Any:
            if isinstance(data, str):
                return cls.get_instance(data)
            return data

        return BeforeValidator(validator)

    @classmethod
    def mapping_keys_validator[T: Mapping[str, Any]](
        cls, separator: str | None = None, *, full_name: bool = False, force: bool = False
    ) -> BeforeValidator:
        """
        Creates a pydantic before-validator for fields mapping a string to a RegisteredMagicModel subclass which
        allows the mapping key to be used for registering the instance and optionally also for indicating the type.

        This only affects raw dictionary data and not instantiated models. When using the key to determine type, the
        expected format is class_key{separator}instance_key. For example with separator=':', ollama:foobar would use
        the data class corresponding to 'ollama' and register the instance with key 'foobar'. If either the class or
        instance key are already present in the dictionary and their value does not match what was derived from the
        key, a ValueError is raised. If force=True is provided, the error is not raised and the key values are used.
        """

        def checked_set(d: dict, key: str, value: Any) -> None:
            if (existing := d.get(key, value)) and existing != value:
                raise ValueError(f"{key}={value} conflicts with existing value {existing}")
            d[key] = value

        def validator(data: T) -> T:
            for key, value in data.items():
                if isinstance(value, dict):
                    if separator and separator in key:
                        kind, new_key = key.split(separator, 1)
                        key = key if full_name else new_key
                        checked_set(value, cls.get_class_discriminator(), kind)
                    checked_set(value, cls.get_instance_discriminator(), key)
            return data

        return BeforeValidator(validator)

    @classmethod
    def dict_key_to_id_validator[T: Mapping[str, Any]](cls, data: T) -> T:
        """Before-validator for pydantic fields mapping a string to a RegisteredMagicModel subclass."""
        attr = cls.get_instance_discriminator()
        for key, value in data.items():
            if isinstance(value, dict):
                if (existing := value.get(attr, key)) and existing != key:
                    raise ValueError(f"Key {key} conflicts with existing value {existing}")
                value[attr] = key
        return data

    @classmethod
    def get_instances(cls) -> dict[str, Self]:
        return getattr(cls, INSTANCE_REG)

    @classmethod
    def get_instance(cls, key: str) -> Self:
        return cls.get_instances()[key]

    @classmethod
    def get_meta_model(cls) -> type[MagicModel]:
        # XXX: This is called as part of __init_subclass__ at which point the class exists but
        # hasn't been assigned to its name within the module.
        return cast(type[MagicModel], cls.mro()[-len(MagicModel.mro()) - 1])

    @classmethod
    def get_instance_discriminator(cls) -> str:
        return getattr(cls, INSTANCE_DISCRIMINATOR_ATTR)

    def get_instance_key(self) -> str:
        return getattr(self, self.get_instance_discriminator())

    @model_validator(mode="after")
    def _register_instance(self) -> Self:
        instances = self.get_instances()
        key = self.get_instance_key()
        store, ret = self._get_reg_mode()._resolve(self, instances.get(key))
        if ret is None:
            raise ValueError(f"Name {key} already registered on {self.get_base_model()}")
        if store:
            instances[key] = self
        return ret

    @classmethod
    def _get_reg_mode(cls) -> Mode:
        return getattr(cls, MODE_ATTR)

    def __init_subclass__(
        cls, /, instance_key: str = "", mode: Mode = Mode.Ignore, **kwargs
    ) -> None:
        super().__init_subclass__(**kwargs)
        if cls == cls.get_base_model():
            instance_key = instance_key or DEFAULT_INSTANCE_DISCRIMINATOR
            setattr(cls, INSTANCE_REG, {})
            setattr(cls, INSTANCE_DISCRIMINATOR_ATTR, instance_key)
            setattr(cls, MODE_ATTR, mode)
            # Optionally inject field but defer to user definition
            if instance_key not in cls.__annotations__:
                cls._inject_field(instance_key, str)
