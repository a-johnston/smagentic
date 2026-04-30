# pydantic-magic Extraction Design

**Date:** 2026-04-30
**Status:** Approved

## Goal

Extract `smagentic/magic.py` into a standalone package called `pydantic-magic` (`pydantic_magic`) so the discriminated-union/registry pattern can be reused without depending on smagentic. Smagentic references it as a local path dependency now; switching to PyPI later requires only removing a single `[tool.uv.sources]` block.

## New Package: `pydantic-magic`

**Location:** `~/code/pydantic-magic/` — a separate git repo, sibling to smagentic.

**File layout:**
```
pydantic-magic/
  pyproject.toml
  pydantic_magic.py    # single-file module, self-contained
  tests/
    test_magic.py      # moved from smagentic, imports updated
```

**`pyproject.toml`:**
```toml
[project]
name = "pydantic-magic"
version = "0.1.0"
requires-python = ">=3.14"
dependencies = ["pydantic>=2.0.0"]

[tool.uv]
package = true
```

No dev dependency group needed — tests use stdlib `unittest` only, run with `python -m unittest discover`.

## `pydantic_magic.py` Contents

The contents of `smagentic/magic.py`, with two changes:
1. The `from smagentic.util import import_from_module, to_snake` line is removed; `to_snake` and `import_from_module` are inlined directly into the file
2. `DEFAULT_ATTR` is added to `__all__` (it is imported by the tests)

No other changes to the logic.

## `tests/test_magic.py` Contents

Copied from smagentic with two changes:
1. `from smagentic.magic import DEFAULT_ATTR, MagicModel, NamedMagicModel` → `from pydantic_magic import DEFAULT_ATTR, MagicModel, NamedMagicModel`
2. `from tests.helpers import unpack_validation_error` removed; the one-liner inlined at the call site: `exc.errors()[0]["ctx"]["error"]`

## Smagentic Changes

**`pyproject.toml`:**
- Add `"pydantic-magic"` to `dependencies`
- Add local path override (deleted when published to PyPI):
  ```toml
  [tool.uv.sources]
  pydantic-magic = { path = "../pydantic-magic", editable = true }
  ```

**`smagentic/magic.py`:** deleted.

**`tests/test_magic.py`:** deleted (now lives in pydantic-magic repo).

**17 files** — mechanical find-and-replace of `from smagentic.magic import` → `from pydantic_magic import`:

Files to update:
- `smagentic/toolboxes/mcp.py`
- `smagentic/toolboxes/toolbox.py`
- `smagentic/permissions.py`
- `smagentic/tool.py`
- `smagentic/server/routes.py`
- `smagentic/agents/acp/transport.py`
- `smagentic/task.py`
- `smagentic/workflows/fsm/states.py`
- `smagentic/runner.py`
- `smagentic/workflows/workflow.py`
- `smagentic/store/store.py`
- `smagentic/queue.py`
- `smagentic/actions.py`
- `smagentic/config.py`
- `smagentic/agents/agent.py`
- `smagentic/messages.py`
- `tests/helpers.py`

## PyPI Transition

When `pydantic-magic` is published to PyPI, remove the `[tool.uv.sources]` block from smagentic's `pyproject.toml`. The `dependencies` entry stays identical.
