# pydantic-magic Extraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract `smagentic/magic.py` into a standalone `pydantic-magic` package and wire smagentic to consume it as a local path dependency.

**Architecture:** Create a new git repo at `~/code/pydantic-magic/` containing a single-file module `pydantic_magic.py` (the extracted magic module with two stdlib helpers inlined) and a unittest test suite. Smagentic's `pyproject.toml` gains a `pydantic-magic` dependency resolved via `[tool.uv.sources]` to the local path. All 17 smagentic files that import from `smagentic.magic` are updated to import from `pydantic_magic`. `smagentic/magic.py` and `tests/test_magic.py` are deleted from smagentic.

**Tech Stack:** Python 3.14+, pydantic ≥2.0.0, uv (`package = true`), stdlib unittest

---

## File Map

**New repo `~/code/pydantic-magic/`:**
- Create: `pyproject.toml`
- Create: `pydantic_magic.py` — all magic logic, `to_snake` and `import_from_module` inlined
- Create: `tests/__init__.py` — empty, makes `tests` importable as a package
- Create: `tests/test_magic.py` — moved from smagentic, imports updated, helper inlined

**Smagentic repo `/Users/adam/code/smagentic/`:**
- Modify: `pyproject.toml` — add `pydantic-magic` dep + `[tool.uv.sources]`
- Delete: `smagentic/magic.py`
- Delete: `tests/test_magic.py`
- Modify (×17): all files with `from smagentic.magic import` → `from pydantic_magic import`

---

### Task 1: Scaffold the `pydantic-magic` repo

**Files:**
- Create: `~/code/pydantic-magic/pyproject.toml`

- [ ] **Step 1: Initialise git repo and write `pyproject.toml`**

```bash
git init ~/code/pydantic-magic
```

Then write `~/code/pydantic-magic/pyproject.toml`:

```toml
[project]
name = "pydantic-magic"
version = "0.1.0"
requires-python = ">=3.14"
dependencies = ["pydantic>=2.0.0"]

[tool.uv]
package = true
```

- [ ] **Step 2: Verify uv can resolve the project**

```bash
cd ~/code/pydantic-magic && uv sync
```

Expected: resolves and installs pydantic and its deps; no errors.

- [ ] **Step 3: Commit**

```bash
cd ~/code/pydantic-magic
git add pyproject.toml
git commit -m "feat: scaffold pydantic-magic package"
```

---

### Task 2: Create `pydantic_magic.py`

**Files:**
- Create: `~/code/pydantic-magic/pydantic_magic.py`

This is `smagentic/magic.py` with three changes:
1. `from smagentic.util import import_from_module, to_snake` removed; `importlib` and `re` added to stdlib imports; both functions inlined
2. `package="smagentic"` removed from the `importlib.import_module` call inside `import_from_module`
3. `DEFAULT_ATTR` added to `__all__`

- [ ] **Step 1: Write `pydantic_magic.py`**

```python
import importlib
import re
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Self, cast

from pydantic import (
    BaseModel,
    Field,
    ModelWrapValidatorHandler,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    model_validator,
)
from pydantic.config import ExtraValues

__all__ = ["MagicModel", "NamedMagicModel", "DEFAULT_ATTR"]

META_ATTR = "_meta_model_"
SUBCLS_ATTR = "_subclass_map_"
DEFAULT_ATTR = "_default_"
ABSTRACT_ATTR = "_abstract_"
CLASS_DISCRIMINATOR_ATTR = "_key_"
DEFAULT_CLASS_DISCRIMINATOR = "type"

_unspecified = object()


def to_snake(s: str) -> str:
    """Converts a pascal or camel case string into snake case."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", s).lower()


def import_from_module(fqn: str, kind: type = object) -> Any:
    """Import a value by name from a dotted module path."""
    if "." not in fqn:
        raise ValueError(f"Cannot import '{fqn}': must be a dotted path like 'pkg.mod.fn'")
    mod_path, attr = fqn.rsplit(".", 1)
    mod = importlib.import_module(mod_path)
    val = getattr(mod, attr)
    if not isinstance(val, kind):
        raise ValueError(f"Value at {fqn!r} is not an instance of {kind.__name__}")
    if callable(val) and not getattr(val, "__name__", None):
        val.__name__ = attr
    return val


MagicContextFrame = dict[type["NamedMagicModel"], dict[str, "NamedMagicModel"]]


def _is_parameterized_variant(cls: type) -> bool:
    # NB: Pydantic prevents us from using __origin__ and __pydantic_generic_metadata__ is not
    # populated by __init_subclass__, so we need to check ourselves.
    if getattr(cls, "__origin__", None):
        return True
    if getattr(cls, "__pydantic_generic_metadata__", {}).get("origin", None):
        return True
    return "[" in cls.__name__


@dataclass
class MagicInstanceContext:
    """Provides heirarchical registration and lookup for NamedMagicModels. Used by default as the
    context for MagicModel validation. Every MagicModel creates a new "frame" when validating and
    if the validated model instance has a name, it is registered in by type and name in the frame
    of the model containing it. Once registered, sub-models can then reference those named models
    by string name.
    """

    context_stack: list[MagicContextFrame] = field(default_factory=list)

    def get[T: NamedMagicModel](self, cls: type[T], key: str) -> T | None:
        for context in reversed(self.context_stack):
            if cls in context and key in context[cls]:
                return cast(T, context[cls][key])
        return None

    def put[T: NamedMagicModel](self, cls: type[T], instance: T) -> None:
        if not self.context_stack:
            return
        instance_map = self.context_stack[-1][cls]
        if (existing := instance_map.get(instance.name)) and existing != instance:
            msg = f"Key {instance.name!r} already registered in current frame for {cls.__name__}"
            raise ValueError(msg)
        instance_map[instance.name] = instance

    def get_names_for_type[T: NamedMagicModel](self, cls: type[T]) -> Iterator[str]:
        for context in self.context_stack:
            yield from context[cls]

    def _push_frame(self) -> Self:
        self.context_stack.append(defaultdict(dict))
        return self

    def _pop_frame(self) -> Self:
        self.context_stack.pop()
        return self

    @classmethod
    def get_context(cls, info: ValidationInfo) -> MagicInstanceContext | None:
        return info.context if isinstance(info.context, MagicInstanceContext) else None

    def find_registered_type(self, key: str) -> type[NamedMagicModel] | None:
        """Find the most specific type under which `key` is registered in any frame."""
        for frame in reversed(self.context_stack):
            found = (cls for cls, instances in frame.items() if key in instances)
            return max(found, key=lambda c: len(c.__mro__), default=None)
        return None

    @classmethod
    @contextmanager
    def enter_frame(cls, info: ValidationInfo) -> Iterator[MagicInstanceContext | None]:
        if context := cls.get_context(info):
            context._push_frame()
            try:
                yield context
            finally:
                context._pop_frame()
        else:
            yield None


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

    Extensions to MagicModel, such as NamedMagicModel, should provide meta=True without any other options. By default,
    model_validate will use MagicInstanceContext, which causes NamedMagicModel instances to be registered and available
    to other models nested under the same parent model. This can be disabled by providing any other context, including
    None. If the data being validated is a string starting with '%', the rest of the string between is loaded as a
    dotted path whose final part should correspond to an instance of the type being validated.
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
        index = cls.mro().index(meta)
        if index == 0:
            raise ValueError("No base for meta model")
        base = cls.mro()[index - 1]
        if not issubclass(base, MagicModel):
            raise ValueError(f"Found invalid base {base}")
        return base

    @classmethod
    def is_abstract(cls) -> bool:
        # NB: Only check cls and not its parents
        return getattr(cls, ABSTRACT_ATTR) if ABSTRACT_ATTR in dir(cls) else False

    @classmethod
    def get_default_impl(cls) -> str:
        return getattr(cls, DEFAULT_ATTR) if DEFAULT_ATTR in dir(cls) else ""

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
    def _get_subclass(cls, name: str) -> type[Self] | None:
        return cast(type[Self], getattr(cls, SUBCLS_ATTR).get(name))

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
        if _is_parameterized_variant(cls):
            return  # Quit early to avoid registering subscripted variant
        if meta:
            if any((key, abstract, default)):
                raise ValueError(f"{cls}: 'meta' incompatible with other options")
            setattr(cls, META_ATTR, cls)
            return
        setattr(cls, ABSTRACT_ATTR, abstract)
        setattr(cls, DEFAULT_ATTR, default)
        if cls == cls.get_base_model():
            setattr(cls, SUBCLS_ATTR, {})
            setattr(cls, CLASS_DISCRIMINATOR_ATTR, key)
        else:
            key = cls._register_subclass(key)
            discriminator = cls.get_class_discriminator()
            if not hasattr(cls, discriminator):
                cls.__annotations__[discriminator] = str
                setattr(cls, discriminator, Field(default=key))

    @model_validator(mode="wrap")
    @classmethod
    def _parse_into_subclass(
        cls,
        data: Any,
        handler: ValidatorFunctionWrapHandler,
        info: ValidationInfo,
    ) -> Self:
        if cls == cls.get_meta_model():
            raise ValueError("Meta model cannot be instantiated")
        if not isinstance(data, dict):
            with MagicInstanceContext.enter_frame(info):
                if isinstance(data, str) and data.startswith("%"):
                    path = data[1:]
                    data = import_from_module(path, cls).model_copy()
                    if isinstance(data, NamedMagicModel) and not data.name:
                        data.name = path.rsplit(".", 1)[1]
                return handler(data)
        base = cls.get_base_model()
        discriminator = cls.get_class_discriminator()
        key = data.get(discriminator, cls.get_default_impl())
        subcls = base._get_subclass(key)
        if subcls:
            if issubclass(subcls, cls):
                if subcls != cls:
                    return subcls.model_validate(data, context=info.context)
                # subcls == cls falls through to final handler(data)
            else:
                msg = f"Key {key!r} resolved to {subcls.__name__} which is not a subclass of {cls.__name__}"
                raise ValueError(msg)
        elif key:
            ok = sorted(
                name
                for name, subcls in getattr(base, SUBCLS_ATTR).items()
                if issubclass(subcls, cls)
            )
            msg = f"Unknown key {key!r} for class {cls.__name__} (ok: [{', '.join(ok)}])"
            raise ValueError(msg)
        elif cls.is_abstract():
            msg = f"Abstract {cls.__name__} cannot be instanced"
            raise ValueError(msg)
        with MagicInstanceContext.enter_frame(info):
            return handler(data)

    def model_dump(self, **kwargs) -> dict[str, Any]:
        return super().model_dump(serialize_as_any=True, **kwargs)

    def model_dump_json(self, **kwargs) -> str:
        return super().model_dump_json(serialize_as_any=True, **kwargs)

    @classmethod
    def model_validate(
        cls,
        obj: Any,
        *,
        strict: bool | None = None,
        extra: ExtraValues | None = None,
        from_attributes: bool | None = None,
        context: Any = _unspecified,
        by_alias: bool | None = None,
        by_name: bool | None = None,
    ) -> Self:
        if context == _unspecified:
            context = MagicInstanceContext()
        return super().model_validate(
            obj,
            strict=strict,
            extra=extra,
            from_attributes=from_attributes,
            context=context,
            by_alias=by_alias,
            by_name=by_name,
        )

    @classmethod
    def model_validate_json(
        cls,
        json_data: str | bytes | bytearray,
        *,
        strict: bool | None = None,
        extra: ExtraValues | None = None,
        context: Any = _unspecified,
        by_alias: bool | None = None,
        by_name: bool | None = None,
    ) -> Self:
        if context == _unspecified:
            context = MagicInstanceContext()
        return super().model_validate_json(
            json_data,
            strict=strict,
            extra=extra,
            context=context,
            by_alias=by_alias,
            by_name=by_name,
        )


class NamedMagicModel(MagicModel, meta=True):
    """Specialized MagicModel which always has a string name field. If validating with a
    MagicInstanceContext context, instances are registered by name into it and strings
    resolve to existing instances if they match a registered name.
    """

    name: str = Field(default="")

    @model_validator(mode="wrap")
    @classmethod
    def _resolve_or_update_instance_map(
        cls, value: Any, handler: ModelWrapValidatorHandler, info: ValidationInfo
    ) -> Self:
        magic_context = MagicInstanceContext.get_context(info)
        if isinstance(value, str) and not value.startswith("%") and magic_context:
            if instance := magic_context.get(cls, value):
                return instance
            else:
                options = sorted(set(magic_context.get_names_for_type(cls)))
                msg = f"No instance {value!r} for {cls.__name__}, valid keys are {options}"
                if found_as := magic_context.find_registered_type(value):
                    msg += f"; {value!r} is registered as {found_as.__name__}"
                raise ValueError(msg)
        # Note: This handler calls the base MagicModel wrap validator which handles the context
        # frame for this instance. After handler returns, we are back in the parent frame so the
        # call to magic_context.put only registers in the parent, if there is one. The base wrap
        # validator does not enter a new context frame when switching from a base to a concrete
        # type, so if a subclass is instanced via its base class this method will be invoked for
        # and the instance will be registered for both classes.
        instance = handler(value)
        if instance.name and magic_context:
            magic_context.put(cls, instance)
        return instance

    @classmethod
    def meta_from_key(cls, kind_sep: str = ":", update_key: bool = False) -> WrapValidator:
        """Validator for dict[str, NamedMagicModel] fields which uses the string key to determine a
        name and optionally type to use when validating the NamedMagicModel instance. This only affects
        values which are themselves also dictionaries, before model validation. If update_key is passed,
        the validated dictionary uses the validated instance name as the key of the resulting dictionary.
        A ValueError is raised if this is enabled and causes a key collision.
        """

        def validator(value: Any, handler: ModelWrapValidatorHandler, info: ValidationInfo) -> Any:
            if not isinstance(value, dict):
                return handler(value)
            new_map = {}
            for k, v in value.items():
                new_v = v
                if isinstance(k, str) and isinstance(v, dict):
                    new_v = dict(v)
                    if kind_sep and kind_sep in k:
                        kind, name = k.split(kind_sep, 1)
                    else:
                        kind, name = "", k
                    name = new_v.setdefault("name", name)
                    disc = cls.get_class_discriminator()
                    if kind and disc not in new_v:
                        new_v[disc] = kind
                new_v = cls.model_validate(new_v, context=info.context)
                if update_key and new_v.name:
                    k = new_v.name
                if k in new_map:
                    raise ValueError(f"Key {k!r} already in validated map")
                new_map[k] = new_v

            return handler(new_map)

        return WrapValidator(validator)
```

- [ ] **Step 2: Verify it imports cleanly**

```bash
cd ~/code/pydantic-magic && uv run python -c "from pydantic_magic import MagicModel, NamedMagicModel, DEFAULT_ATTR; print('ok')"
```

Expected: `ok`

- [ ] **Step 3: Commit**

```bash
cd ~/code/pydantic-magic
git add pydantic_magic.py
git commit -m "feat: add pydantic_magic module (extracted from smagentic)"
```

---

### Task 3: Create tests and verify

**Files:**
- Create: `~/code/pydantic-magic/tests/__init__.py`
- Create: `~/code/pydantic-magic/tests/test_magic.py`

The test file is `smagentic/tests/test_magic.py` with two changes:
1. `from smagentic.magic import DEFAULT_ATTR, MagicModel, NamedMagicModel` → `from pydantic_magic import DEFAULT_ATTR, MagicModel, NamedMagicModel`
2. `from tests.helpers import unpack_validation_error` removed; every call site `unpack_validation_error(exc_info.exception)` replaced with `exc_info.exception.errors()[0]["ctx"]["error"]`

- [ ] **Step 1: Create `tests/__init__.py`**

Create an empty file at `~/code/pydantic-magic/tests/__init__.py`. This makes `tests` importable as a package — required because `test_magic.py` itself is imported by the `%tests.test_magic.top_level` path resolution tests.

- [ ] **Step 2: Write `tests/test_magic.py`**

```python
from typing import Annotated
from unittest import TestCase

from pydantic import Field, ValidationError

from pydantic_magic import DEFAULT_ATTR, MagicModel, NamedMagicModel


class A(MagicModel, abstract=True):
    a: int


class B(A):
    b: float


class C(A):
    c: str


top_level = C(a=321, c="c")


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

    def test_import_path_resolution(self):
        absolute = A.model_validate("%tests.test_magic.top_level")
        self.assertEqual(top_level, absolute)
        self.assertIsNot(top_level, absolute)

    def test_nested_resolution(self):
        self.assertEqual(self.expected_data, Data.model_validate(self.raw_data))
        self.assertEqual(self.raw_data, self.expected_data.model_dump())

    def test_base_init_error(self):
        with self.assertRaises(ValidationError) as exc_info:
            MagicModel()
        exc = exc_info.exception.errors()[0]["ctx"]["error"]
        self.assertEqual("Meta model cannot be instantiated", str(exc))

    def test_abstract_init_error(self):
        with self.assertRaises(ValidationError) as exc_info:
            A(a=123)
        exc = exc_info.exception.errors()[0]["ctx"]["error"]
        expected = "Abstract A cannot be instanced"
        self.assertEqual(expected, str(exc))

    def test_init_default(self):
        setattr(A, DEFAULT_ATTR, "b")
        b = A.model_validate(dict(a=123, b=1.23))
        self.assertIsInstance(b, B)
        setattr(A, DEFAULT_ATTR, "")

    def test_unknown_key_error(self):
        with self.assertRaises(ValidationError) as exc_info:
            A.model_validate({"type": "d"})
        exc = exc_info.exception.errors()[0]["ctx"]["error"]
        self.assertEqual("Unknown key 'd' for class A (ok: [b, c])", str(exc))

    def test_wrong_key_error(self):
        with self.assertRaises(ValidationError) as exc_info:
            B.model_validate({"type": "d"})
        exc = exc_info.exception.errors()[0]["ctx"]["error"]
        self.assertEqual("Unknown key 'd' for class B (ok: [b])", str(exc))


class FooBar(NamedMagicModel, abstract=True):
    value: int


class FizzFooBar(FooBar):
    pass


class BuzzFooBar(FooBar):
    pass


class FoobarContainer(MagicModel):
    foobars: Annotated[dict[str, FooBar], FooBar.meta_from_key(update_key=True)]
    favorite: FooBar
    sub_container: FoobarContainer | None = Field(default=None)


class NoUpdateKeyFoobarContainer(MagicModel):
    foobars: Annotated[dict[str, FooBar], FooBar.meta_from_key()]


class ForwardRefContainer(MagicModel):
    # favorite appears before foobars — tests forward reference resolution
    favorite: FooBar
    foobars: Annotated[dict[str, FooBar], FooBar.meta_from_key(update_key=True)]


class BuzzOnlyContainer(MagicModel):
    foobars: Annotated[dict[str, FooBar], FooBar.meta_from_key(update_key=True)]
    favorite_buzz: BuzzFooBar


top_level_fizz = FizzFooBar(value=321)
top_level_buzz = BuzzFooBar(value=456)


class NamedMagicModelTest(TestCase):
    def test_context_registration_and_string_resolution(self):
        raw = {"foobars": {"fizz:a": {"value": 1}, "buzz:b": {"value": 2}}, "favorite": "b"}
        container = FoobarContainer.model_validate(raw)
        assert set(container.foobars.keys()) == {"a", "b"}
        a = container.foobars["a"]
        b = container.foobars["b"]
        assert a == FizzFooBar(name="a", value=1)
        assert b == BuzzFooBar(name="b", value=2)
        assert container.favorite == b

    def test_nested_models_namespaced_resolution(self):
        raw = {
            "foobars": {"fizz:a": {"value": 1}},
            "favorite": "a",
            "sub_container": {"foobars": {"fizz:a": {"value": 2}}, "favorite": "a"},
        }
        container = FoobarContainer.model_validate(raw)
        assert isinstance(container.favorite, FizzFooBar)
        assert container.favorite.value == 1
        assert container.sub_container
        assert isinstance(container.sub_container.favorite, FizzFooBar)
        assert container.sub_container.favorite.value == 2

    def test_registered_instance_name_conflict(self):
        raw = {"foobars": {"fizz:a": {"value": 1}, "a": {"type": "fizz", "value": 2}}}
        with self.assertRaises(ValidationError) as exc_info:
            NoUpdateKeyFoobarContainer.model_validate(raw)
        exc = exc_info.exception.errors()[0]["ctx"]["error"]
        expected = "Key 'a' already registered in current frame for FizzFooBar"
        self.assertEqual(str(exc), expected)

    def test_top_level_named_model_validation(self):
        raw = {"type": "fizz", "name": "standalone", "value": 42}
        instance = FooBar.model_validate(raw)
        assert isinstance(instance, FizzFooBar)
        assert instance.name == "standalone"

    def test_forward_reference_order_error(self):
        raw = {"favorite": "a", "foobars": {"fizz:a": {"value": 1}}}
        with self.assertRaises(ValidationError) as exc_info:
            ForwardRefContainer.model_validate(raw)
        exc = exc_info.exception.errors()[0]["ctx"]["error"]
        assert "valid keys are []" in str(exc)

    def test_string_reference_not_found(self):
        raw = {"foobars": {"fizz:a": {"value": 1}}, "favorite": "missing"}
        with self.assertRaises(ValidationError) as exc_info:
            FoobarContainer.model_validate(raw)
        exc = exc_info.exception.errors()[0]["ctx"]["error"]
        assert "'missing'" in str(exc)
        assert "valid keys are ['a']" in str(exc)

    def test_concrete_type_mismatch_hint(self):
        raw = {"foobars": {"fizz:a": {"value": 1}}, "favorite_buzz": "a"}
        with self.assertRaises(ValidationError) as exc_info:
            BuzzOnlyContainer.model_validate(raw)
        exc = exc_info.exception.errors()[0]["ctx"]["error"]
        assert "FizzFooBar" in str(exc)

    def test_dict_instance_name_conflict(self):
        raw = {
            "foobars": {"fizz:a": {"value": 1}, "a": {"type": "fizz", "value": 2}},
            "favorite": "a",
        }
        with self.assertRaises(ValidationError) as exc_info:
            NoUpdateKeyFoobarContainer.model_validate(raw)
        exc = exc_info.exception.errors()[0]["ctx"]["error"]
        expected = "Key 'a' already registered in current frame for FizzFooBar"
        self.assertEqual(str(exc), expected)

    def test_named_import_path_resolution(self):
        instance = FooBar.model_validate("%tests.test_magic.top_level_fizz")
        assert instance.value == top_level_fizz.value
        assert instance.name == "top_level_fizz"
        assert top_level_fizz.name == ""

        raw = {
            "foobars": {"fubar": "%tests.test_magic.top_level_fizz"},
            "favorite": "top_level_fizz",
        }
        container = FoobarContainer.model_validate(raw)
        instance = container.favorite
        assert instance.name == "top_level_fizz"
        assert container.foobars == {"top_level_fizz": instance}
        assert top_level_fizz.name == ""

    def test_named_import_invalid_path_error(self):
        with self.assertRaises(ValidationError) as exc_info:
            FizzFooBar.model_validate("%badness")
        exc = exc_info.exception.errors()[0]["ctx"]["error"]
        expected = "Cannot import 'badness': must be a dotted path like 'pkg.mod.fn'"
        assert str(exc) == expected

    def test_named_import_wrong_type_error(self):
        with self.assertRaises(ValidationError) as exc_info:
            FizzFooBar.model_validate("%tests.test_magic.top_level_buzz")
        exc = exc_info.exception.errors()[0]["ctx"]["error"]
        expected = "Value at 'tests.test_magic.top_level_buzz' is not an instance of FizzFooBar"
        assert str(exc) == expected
```

- [ ] **Step 3: Run the tests**

```bash
cd ~/code/pydantic-magic && uv run python -m unittest tests.test_magic -v
```

Expected: all tests pass, output ends with `OK`.

- [ ] **Step 4: Commit**

```bash
cd ~/code/pydantic-magic
git add tests/
git commit -m "feat: add unittest suite (moved from smagentic)"
```

---

### Task 4: Wire smagentic to `pydantic-magic`

**Files:**
- Modify: `/Users/adam/code/smagentic/pyproject.toml`

- [ ] **Step 1: Add the dependency and source override**

In `/Users/adam/code/smagentic/pyproject.toml`, add `"pydantic-magic"` to the `dependencies` list and add a `[tool.uv.sources]` section:

```toml
[project]
dependencies = [
    "aiosqlite>=0.20.0",
    "niquests>=3.0.0",
    "pydantic-magic",
    "pydantic>=2.0.0",
    "pydantic-monty>=0.0.11",
    "pyyaml>=6.0",
    "rich>=13.0.0",
]

# ... (rest of file unchanged) ...

[tool.uv.sources]
pydantic-magic = { path = "../pydantic-magic", editable = true }
```

The `[tool.uv.sources]` section goes at the end of the file, after `[dependency-groups]`.

- [ ] **Step 2: Sync and verify the dep resolves**

```bash
cd /Users/adam/code/smagentic && uv sync
```

Expected: `pydantic-magic` appears in resolved packages, no errors.

```bash
uv run python -c "import pydantic_magic; print('ok')"
```

Expected: `ok`

- [ ] **Step 3: Commit**

```bash
cd /Users/adam/code/smagentic
git add pyproject.toml
git commit -m "feat: add pydantic-magic local path dependency"
```

---

### Task 5: Replace `smagentic/magic.py` and update all import sites

**Files:**
- Delete: `smagentic/magic.py`
- Delete: `tests/test_magic.py`
- Modify (×17): all files listed below

- [ ] **Step 1: Mass-replace the import across all 17 files**

```bash
cd /Users/adam/code/smagentic
sed -i '' 's/from smagentic\.magic import/from pydantic_magic import/g' \
  smagentic/toolboxes/mcp.py \
  smagentic/toolboxes/toolbox.py \
  smagentic/permissions.py \
  smagentic/tool.py \
  smagentic/server/routes.py \
  smagentic/agents/acp/transport.py \
  smagentic/task.py \
  smagentic/workflows/fsm/states.py \
  smagentic/runner.py \
  smagentic/workflows/workflow.py \
  smagentic/store/store.py \
  smagentic/queue.py \
  smagentic/actions.py \
  smagentic/config.py \
  smagentic/agents/agent.py \
  smagentic/messages.py \
  tests/helpers.py
```

- [ ] **Step 2: Delete `smagentic/magic.py` and `tests/test_magic.py`**

```bash
cd /Users/adam/code/smagentic
rm smagentic/magic.py tests/test_magic.py
```

- [ ] **Step 3: Run the full smagentic test suite**

```bash
cd /Users/adam/code/smagentic && uv run pytest -v
```

Expected: all tests pass. If any test fails with `ModuleNotFoundError: No module named 'smagentic.magic'`, the sed replacement missed a file — grep for remaining occurrences and fix:

```bash
grep -r "smagentic\.magic" smagentic/ tests/
```

Expected: no output (all replaced).

- [ ] **Step 4: Run ruff to catch any import ordering issues**

```bash
cd /Users/adam/code/smagentic && uv run ruff check . --fix && uv run ruff format .
```

Expected: no errors; ruff may reorder the new `pydantic_magic` import within some files.

- [ ] **Step 5: Commit**

```bash
cd /Users/adam/code/smagentic
git add -u
git commit -m "feat: replace smagentic.magic with pydantic_magic package"
```
