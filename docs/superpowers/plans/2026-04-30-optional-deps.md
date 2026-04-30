# Optional Dependencies Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split smagentic's flat dependency list into a minimal core plus six optional extras, guarded by a central `_optional.py` helper.

**Architecture:** A new `smagentic/_optional.py` module exposes `available(package)` and `require(package, extra)`. Each optional-dep integration calls `require()` before its first use — at the top of its entry-point method for method-level guards, or at module level (before the import) where class inheritance prevents deferral. `pyproject.toml` moves the six optional packages into `[project.optional-dependencies]` groups.

**Tech Stack:** Python 3.14, `importlib` (stdlib), `uv`, `hatchling`

---

### Task 1: Create `smagentic/_optional.py`

**Files:**
- Create: `smagentic/_optional.py`

- [ ] **Step 1: Write the module**

```python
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
            f"Install smagentic[{extra}] to use this feature:\n"
            f"    pip install 'smagentic[{extra}]'"
        ) from None
```

- [ ] **Step 2: Verify it imports cleanly**

```bash
uv run python -c "from smagentic._optional import available, require; print(available('pydantic'))"
```

Expected output: `True`

- [ ] **Step 3: Commit**

```bash
git add smagentic/_optional.py
git commit -m "feat: add _optional helper for guarded optional dependencies"
```

---

### Task 2: Restructure `pyproject.toml`

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 1: Replace the `dependencies` list and add `[project.optional-dependencies]`**

Replace the entire `[project]` `dependencies` field and add the new section. The diff is:

```toml
# [project] section — replace dependencies = [...] with:
dependencies = [
    "aiosqlite>=0.20.0",
    "niquests>=3.0.0",
    "pydantic>=2.0.0",
    "pydantic-monty>=0.0.11",
    "pyyaml>=6.0",
    "rich>=13.0.0",
]

# Add this new section after [project]:
[project.optional-dependencies]
anthropic = ["anthropic>=0.40.0"]
ollama = ["ollama>=0.4.0"]
mcp = ["mcp>=1.27.0"]
acp = ["agent-client-protocol>=0.9.0"]
lsp = ["multilspy>=0.0.15"]
server = ["fastapi>=0.115.0", "uvicorn[standard]>=0.32.0"]
all = ["smagentic[anthropic,ollama,mcp,acp,lsp,server]"]
```

- [ ] **Step 2: Re-sync the dev environment with all extras**

```bash
uv sync --all-extras
```

Expected: resolves and installs all packages successfully; no errors.

- [ ] **Step 3: Verify the project metadata is valid**

```bash
uv run python -c "import smagentic"
```

Expected: no output, no error.

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml
git commit -m "feat: split optional deps into extras groups (anthropic, ollama, mcp, acp, lsp, server)"
```

---

### Task 3: Guard `smagentic/toolboxes/mcp.py`

**Files:**
- Modify: `smagentic/toolboxes/mcp.py`

`mcp.py` already imports mcp packages lazily inside methods (`connect()`, `_open_transport()`, `_extract_text()`). We just need `require()` at the entry point so the error fires before any mcp call, not deep inside one.

- [ ] **Step 1: Add the import and guard**

At the top of the file, add `from smagentic._optional import require` after the existing smagentic imports. Then add `require("mcp", "mcp")` as the first line of `connect()`:

```python
# Add to imports section (after existing smagentic imports):
from smagentic._optional import require
```

```python
# connect() becomes:
async def connect(self) -> None:
    require("mcp", "mcp")
    from mcp.client.session import ClientSession

    if self._session is not None:
        return
    # ... rest unchanged
```

- [ ] **Step 2: Run the MCP tests**

```bash
uv run pytest tests/test_mcp.py -v
```

Expected: all tests pass.

- [ ] **Step 3: Commit**

```bash
git add smagentic/toolboxes/mcp.py
git commit -m "feat: guard McpToolbox with require('mcp') at connect()"
```

---

### Task 4: Guard `smagentic/agents/acp/client.py`

**Files:**
- Modify: `smagentic/agents/acp/client.py`

`AcpClient` inherits from `acp.interfaces.Client` at class definition time, so the acp imports cannot be moved inside a method. Instead, add `require()` at module level, immediately before the acp imports. This fires when `client.py` is first imported (which only happens when ACP is actively used, not on bare `import smagentic`).

- [ ] **Step 1: Add module-level guard**

Insert at the top of `client.py`, after the stdlib imports and before the acp imports:

```python
from smagentic._optional import require

require("acp", "acp")
```

The file's top section should read:

```python
import asyncio
import contextlib
import logging
import os
from signal import Signals
from typing import Any

from smagentic._optional import require

require("acp", "acp")

from acp import (
    CreateTerminalResponse,
    # ... rest of existing acp imports unchanged
)
from acp.interfaces import (
    # ... unchanged
)
from acp.schema import (
    # ... unchanged
)
```

- [ ] **Step 2: Verify the import chain still works**

`client.py` is only imported when `AcpClient` is used at runtime (via `transport.py`, which guards it under `TYPE_CHECKING`). Confirm bare smagentic import is still clean:

```bash
uv run python -c "import smagentic; print('ok')"
```

Expected: `ok`

- [ ] **Step 3: Run the ACP tests**

```bash
uv run pytest tests/agents/acp/ -v
```

Expected: all tests pass.

- [ ] **Step 4: Commit**

```bash
git add smagentic/agents/acp/client.py
git commit -m "feat: guard AcpClient with module-level require('acp')"
```

---

### Task 5: Guard `smagentic/toolboxes/lsp.py`

**Files:**
- Modify: `smagentic/toolboxes/lsp.py`

`lsp.py` already imports multilspy lazily inside `connect()`. Just add `require()` before those imports.

- [ ] **Step 1: Add the import and guard**

Add `from smagentic._optional import require` to the imports at the top of the file, and add `require("multilspy", "lsp")` as the first line inside `connect()`, before the `if self._server is not None` check:

```python
# Add to top-level imports:
from smagentic._optional import require
```

```python
# connect() becomes:
async def connect(self) -> None:
    require("multilspy", "lsp")
    if self._server is not None:
        return

    from multilspy import LanguageServer
    from multilspy.multilspy_config import MultilspyConfig
    from multilspy.multilspy_logger import MultilspyLogger
    # ... rest unchanged
```

- [ ] **Step 2: Run LSP tests**

```bash
uv run pytest tests/ -k "lsp" -v
```

Expected: all tests pass.

- [ ] **Step 3: Commit**

```bash
git add smagentic/toolboxes/lsp.py
git commit -m "feat: guard LspToolbox with require('multilspy') at connect()"
```

---

### Task 6: Guard `smagentic/server/app.py`

**Files:**
- Modify: `smagentic/server/app.py`

`app.py` already imports `FastAPI` lazily inside `create_app()`, but imports `routes` at the top level. Since `routes.py` has `from fastapi import APIRouter, ...` at its top level, importing `routes` at module load time pulls in fastapi. Fix: move `from smagentic.server import routes` inside `create_app()` and add `require()` there.

- [ ] **Step 1: Move routes import and add guard**

Remove `from smagentic.server import routes` from the top of `app.py`. Add `require("fastapi", "server")` and the routes import inside `create_app()`:

The top of `app.py` (imports section) goes from:
```python
from smagentic.server import routes
```
to: *(that line removed entirely)*

And `create_app()` becomes:
```python
def create_app(config_paths: list[Path], db_path: Path | None = None) -> FastAPI:
    from smagentic._optional import require

    require("fastapi", "server")

    from fastapi import FastAPI
    from smagentic.server import routes

    configs = [Config.load(p) for p in config_paths]
    # ... rest unchanged
```

The `require` import lives inside `create_app()` rather than at the top of the file — this keeps the file importable even without fastapi, since the `TYPE_CHECKING` guard on `FastAPI` already follows this pattern.

- [ ] **Step 2: Run server tests**

```bash
uv run pytest tests/ -k "server or route or app" -v
```

Expected: all tests pass.

- [ ] **Step 3: Commit**

```bash
git add smagentic/server/app.py
git commit -m "feat: guard create_app() with require('fastapi') and lazy routes import"
```

---

### Task 7: Full verification

- [ ] **Step 1: Run the complete test suite**

```bash
uv run pytest -v
```

Expected: all tests pass, no import errors.

- [ ] **Step 2: Verify bare install has no optional-dep imports**

Check that importing smagentic at runtime doesn't pull in any optional package:

```bash
uv run python -c "
import sys
import smagentic
optional = {'anthropic', 'ollama', 'mcp', 'acp', 'multilspy', 'fastapi', 'uvicorn'}
loaded = optional & set(sys.modules)
print('Unexpected optional imports:', loaded or 'none')
"
```

Expected output: `Unexpected optional imports: none`

- [ ] **Step 3: Commit (if any fixup needed)**

If any fixups were made during verification, commit them now:

```bash
git add -p
git commit -m "fix: ensure no optional deps imported on bare smagentic load"
```
