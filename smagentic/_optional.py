import importlib


def available(package: str) -> bool:
    try:
        importlib.import_module(package)
        return True
    except ImportError:
        return False


def require(package: str, extra: str) -> None:
    if not available(package):
        raise ImportError(
            f"Install smagentic[{extra}] to use this feature:\n    pip install 'smagentic[{extra}]'"
        ) from None
