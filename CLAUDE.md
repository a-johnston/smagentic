# smagentic — Claude Code guidance

`smagentic` is a coordinator: state-machine workflows whose agent nodes are ACP sessions of coding
harnesses in containers, handing work to each other as VCS branches.

The rewrite is in progress. See `docs/superpowers/specs/2026-11-28-smagentic-rewrite-design.md` for
the design and `docs/superpowers/plans/2026-11-28-smagentic-rewrite.md` for the plan.

## Commands

All Python tooling runs through `uv`. Never call `python`, `pytest`, `ruff`, or `ty` directly.

```bash
uv run pytest              # run tests
uv run pytest tests/foo.py # run a specific test file
uv run ruff check . --fix  # lint
uv run ruff format .       # format
uv run ty check .          # type check
uv run prek run --all-files  # all hooks (config in prek.toml)
```
