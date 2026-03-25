from collections import defaultdict
from collections.abc import Callable
from typing import Any, Self

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    ModelWrapValidatorHandler,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    model_validator,
)

from smagentic.util import to_snake

__all__ = ["MagicModel", "NamedMagicModel"]

META_ATTR = "_meta_model_"
SUBCLS_ATTR = "_subclass_map_"
DEFAULT_ATTR = "_default_"
ABSTRACT_ATTR = "_abstract_"
CLASS_DISCRIMINATOR_ATTR = "_key_"
DEFAULT_CLASS_DISCRIMINATOR = "type"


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

    Extensions to MagicModel, such as NamedMagicModel, should provide meta=True without any other options.
    """

    def get_type_key(self) -> str:
        return getattr(self, self.get_class_discriminator())

    @classmethod
    def get_class_discriminator(cls) -> str:
        return getattr(cls, CLASS_DISCRIMINATOR_ATTR) or DEFAULT_CLASS_DISCRIMINATOR

    @classmethod
    def get_meta_model(cls) -> type[MagicModel]:
        return getattr(cls, META_ATTR, MagicModel)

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
        # NB: Only check cls and not its parents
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

    def __init_subclass__(
        cls,
        /,
        key: str = "",
        abstract: bool = False,
        default: str = "",
        meta: bool = False,
        **kwargs,
    ) -> None:
        super().__init_subclass__(**kwargs)
        if meta:
            if any((key, abstract, default)):
                raise ValueError(f"{cls}: 'meta' incompatible with key/abstract/default")
            setattr(cls, META_ATTR, cls)
            return
        if cls == cls.get_base_model():
            setattr(cls, SUBCLS_ATTR, {})
            setattr(cls, CLASS_DISCRIMINATOR_ATTR, key)
            setattr(cls, ABSTRACT_ATTR, abstract)
            setattr(cls, DEFAULT_ATTR, default)
        else:
            if any((abstract, default)):
                raise ValueError(f"{cls}: Only base model classes can provide abstract/default")
            key = cls._register_subclass(key)
            discriminator = cls.get_class_discriminator()
            if not hasattr(cls, discriminator):
                cls.__annotations__[discriminator] = str
                setattr(cls, discriminator, Field(default=key))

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


def get_named_submodel_resolver(context_key: str) -> Callable:
    """Resolves names to instances registered in the current ValidationInfo context. If the field
    value is a string, tries to resolve that name. If the value is a tuple or list, tries to resolve
    each value of the collection and returns a new collection. Otherwise, returns the original value.
    A ValueError is raise if the field contains a string value which does not match a registered name.
    """

    def _resolver(v: Any, info: ValidationInfo) -> Any:
        if isinstance(v, str):
            instances: dict[str, Any] = (info.context or {}).get(context_key, {})
            if v not in instances:
                msg = f"Unknown {info.field_name} '{v}'. Available: {sorted(instances)}"
                raise ValueError(msg)
            return instances[v]
        elif isinstance(v, (tuple, list)):
            return type(v)(_resolver(vv, info) for vv in v)
        return v

    return _resolver


class NamedMagicModel(MagicModel, meta=True):
    """Specialized MagicModel which always has a string name field. Useful mainly when validating a
    container model with an explicitly provided dict validation context. If a dict validation context
    is provided, instances are registered by name into it and strings resolve to existing instances
    if they match a registered name.
    """

    name: str

    @classmethod
    def _get_context_instance_map(cls, info: ValidationInfo) -> dict[str, Self] | None:
        # ["magic_instances"][base model class][name] -> instance
        if not isinstance(info.context, dict):
            return None
        info.context.setdefault("magic_instances", defaultdict(dict))
        return info.context["magic_instances"][cls.get_base_model()]

    @model_validator(mode="wrap")
    @classmethod
    def _resolve_or_update_instance_map(
        cls, value: Any, handler: ModelWrapValidatorHandler, info: ValidationInfo
    ) -> Self:
        instance_map = cls._get_context_instance_map(info)
        if isinstance(value, str) and instance_map is not None:
            if value not in instance_map:
                known = sorted(instance_map.keys())
                raise ValueError(f"Unknown instance key {value}; known {known}")
            return instance_map[value]
        instance = handler(value)
        if instance_map is not None:
            if instance.name in instance_map:
                msg = f"Instance key {instance.name} already exists for {instance.get_base_model().__name__}"
                raise ValueError(msg)
            instance_map[instance.name] = instance
        return instance

    @classmethod
    def populate_meta_from_dict_key(cls, kind_sep: str = ":") -> BeforeValidator:
        """Validator for dict[str, NamedMagicModel] fields which uses the string key to determine a
        name and optionally type to use when validating the NamedMagicModel instance. This only affects
        values which are themselves also dictionaries, before model validation.
        """

        def validator(value: Any, info: ValidationInfo) -> Any:
            if isinstance(value, dict):
                for name, v in value.items():
                    if isinstance(v, dict):
                        kind = ""
                        if isinstance(name, str) and kind_sep and kind_sep in name:
                            kind, name = name.split(kind_sep, 1)
                        if "name" not in v:
                            v["name"] = name
                        disc = cls.get_class_discriminator()
                        if kind and disc not in v:
                            v[disc] = kind

            return value

        return BeforeValidator(validator)
