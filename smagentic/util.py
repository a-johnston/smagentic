import dataclasses
import importlib
import json
import re
import tomllib
from collections.abc import Callable
from pathlib import Path
from traceback import format_exception
from typing import Any, overload
from uuid import uuid4

import yaml
from pydantic import BaseModel


@overload
def import_from_module(fqn: str) -> Any: ...


@overload
def import_from_module[T](fqn: str, kind: type[T]) -> T: ...


def import_from_module(fqn: str, kind: type = object) -> Any:
    """Import a value by name from a dotted module path. If the imported value is callable and does
    not have __name__ set, it is set to the module assigned name."""
    if "." not in fqn:
        raise ValueError(f"Cannot import '{fqn}': must be a dotted path like 'pkg.mod.fn'")
    mod_path, attr = fqn.rsplit(".", 1)
    mod = importlib.import_module(mod_path, package="smagentic")
    val = getattr(mod, attr)
    if not isinstance(val, kind):
        raise ValueError(f"Value at {fqn!r} is not an instance of {kind.__name__}")
    if callable(val) and not getattr(val, "__name__", None):
        val.__name__ = attr
    return val


def get_fqn(fn: Any) -> str:
    name = getattr(fn, "__name__", None)
    if not name:
        raise ValueError("Provided callable is unnamed")
    return f"{fn.__module__}.{name}"


def format_exc(exc: BaseException | None) -> str | None:
    return "\n".join(format_exception(exc, limit=5)) if exc else None


def partition[T](items: list[T], cond: Callable[[T], bool]) -> tuple[list[T], list[T]]:
    pos, neg = [], []
    for item in items:
        (pos if cond(item) else neg).append(item)
    return pos, neg


def uuid_str() -> str:
    return str(uuid4())


def merge(a: Any, b: Any) -> dict | list | None:
    if isinstance(a, dict) and isinstance(b, dict):
        return {**a, **{k: merge(a.get(k), v) or v for k, v in b.items()}}
    elif isinstance(a, list) and isinstance(b, list):
        return a + [bb for bb in b if bb not in a]
    return None


class _ExtendedJSONEncoder(json.JSONEncoder):
    def default(self, o: Any):
        if dataclasses.is_dataclass(o):
            return dataclasses.asdict(o)
        if isinstance(o, BaseModel):
            return o.model_dump_json()
        return super().default(o)


def to_json_str(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, cls=_ExtendedJSONEncoder)


def to_snake(s: str) -> str:
    """Converts a pascal or camel case string into snake case."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", s).lower()


def load_file(f: Path) -> Any:
    with f.open("rb") as fp:
        if f.name.endswith(".yaml"):
            return yaml.safe_load(fp)
        if f.name.endswith(".toml"):
            return tomllib.load(fp)
        if f.name.endswith(".json"):
            return json.load(fp)
    raise ValueError(f"Can't handle {f.name}")
