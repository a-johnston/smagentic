# Optional Dependencies Design

**Date:** 2026-04-30
**Status:** Approved

## Goal

Make LLM provider, protocol, and server dependencies optional in smagentic. A bare `pip install smagentic` installs only the workflow/agent framework core. Integrations require explicit extras (e.g., `smagentic[anthropic]`). Docs and quickstarts lead with `smagentic[all]`.

## `pyproject.toml` Changes

Move from a single flat `dependencies` list to a core + extras structure.

**Core dependencies** (remain required):
```
pydantic, pyyaml, aiosqlite, rich, niquests
```

**Optional extras** (`[project.optional-dependencies]`):
```toml
anthropic = ["anthropic>=0.40.0"]
ollama    = ["ollama>=0.4.0"]
mcp       = ["mcp>=1.27.0"]
acp       = ["agent-client-protocol>=0.9.0"]
lsp       = ["multilspy>=0.0.15"]
server    = ["fastapi>=0.115.0", "uvicorn[standard]>=0.32.0"]
all       = ["smagentic[anthropic,ollama,mcp,acp,lsp,server]"]
```

The dev dependency group installs `smagentic[all]` so tests have everything available.

## `smagentic/_optional.py`

New module providing two public functions:

```python
def available(package: str) -> bool:
    """Return True if the top-level package is importable."""

def require(package: str, extra: str) -> None:
    """Raise ImportError with install instructions if package is missing."""
```

`require` calls `available` internally. Error format:

```
ImportError: Install smagentic[mcp] to use this feature:
    pip install 'smagentic[mcp]'
```

## Per-Module Changes

| File | Extra | Change required |
|---|---|---|
| `smagentic/providers/anthropic.py` | `anthropic` | None — already lazy |
| `smagentic/providers/ollama.py` | `ollama` | None — already lazy |
| `smagentic/toolboxes/mcp.py` | `mcp` | Add `require("mcp", "mcp")` at top of `connect()`, move top-level imports inside |
| `smagentic/agents/acp/client.py` | `acp` | Add `require("acp", "acp")` at first method using acp types, move top-level imports inside |
| `smagentic/toolboxes/lsp.py` | `lsp` | Add `require("multilspy", "lsp")` at top of `connect()` — imports already lazy |
| `smagentic/server/` | `server` | Add `require("fastapi", "server")` at top of `create_app()`, import routes inside |

**Pattern for files with top-level optional imports:**
1. Keep `TYPE_CHECKING` import block for static analysis
2. Remove runtime top-level imports of optional packages
3. Add `_optional.require(...)` at the entry point method
4. Move actual imports inside the method body, after the guard

## Testing

- No new tests for `_optional.py` (trivial wrappers around `importlib`)
- Existing integration tests exercise guards implicitly
- Dev environment uses `smagentic[all]` — no test changes needed
