# CLAUDE.md — kaggle-data-mcp

## Project structure

- `src/kaggle_data_mcp/` — main package
  - `agent.py` — LangGraph pipeline (`run_query(question) -> dict`)
  - `server.py` — FastMCP server (tools: `query_dataset`, `list_datasets`, `get_dataset_schema`)
  - `data_config.py` — `DATASETS` dict; keys are SQLite table names
  - `__main__.py` — CLI logic (invoked via `main.py` or `python -m kaggle_data_mcp`)
- `main.py` — CLI entry point (delegates to package)
- `tests/unit/` — unit tests (pytest)
- `tests/integration/` — integration tests (pytest)

## Key conventions

- MCP tools return `str` and wrap logic in `try/except`
- Logs go to `sys.stderr` (never `sys.stdout` — MCP JSON-RPC channel)
- Use `uv` for all Python commands (`uv run`, `uv add`)
- LLM model: `claude-sonnet-4-6`

## Custom agents

Three agents live in `.claude/agents/`. Use them in sequence for non-trivial tasks:

1. **planner** — Analyzes requirements, explores the codebase, produces a step-by-step implementation plan. Start here for any multi-file or architectural change.
2. **code-builder** — Implements code following the planner's approved plan. Call after the plan is reviewed.
3. **tester** — Writes and runs tests to verify the implementation. Call after code-builder finishes.

### Workflow: planner → code-builder → tester

For any non-trivial task, run the agents in this order:
1. Call `planner` to produce a plan. Review and approve it before proceeding.
2. Pass the approved plan to `code-builder` to implement the changes.
3. Call `tester` to verify correctness and catch regressions.

You can also use agents individually for focused work (e.g., `tester` alone to add tests for existing code, or `planner` alone for design exploration).
