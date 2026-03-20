import importlib
from collections.abc import Callable
from typing import Any


def import_from_module(fqn: str) -> Any:
    """Accept a dotted import path string or a plain callable."""
    if "." not in fqn:
        raise ValueError(f"Cannot import '{fqn}': must be a dotted path like 'pkg.mod.fn'")
    mod_path, attr = fqn.rsplit(".", 1)
    mod = importlib.import_module(mod_path)
    val = getattr(mod, attr)
    # In the case of lambdas, use the module-assigned name
    if not hasattr(val, "__name__"):
        val.__name__ = attr
    return val


def get_callable_fqn(fn: str | Callable) -> str:
    if callable(fn):
        name = getattr(fn, "__name__", None)
        if not name:
            raise ValueError("Provided callable is unnamed")
        return f"{fn.__module__}.{name}"
    return fn


def format_exc(exc: Exception | None) -> str:
    # TODO: Format with traceback. Avoid storing the full exception so that state
    # task is ser/deser friendly
    return str(exc) if exc else ""


def partition[T](items: list[T], cond: Callable[[T], bool]) -> tuple[list[T], list[T]]:
    pos, neg = [], []
    for item in items:
        (pos if cond(item) else neg).append(item)
    return pos, neg
